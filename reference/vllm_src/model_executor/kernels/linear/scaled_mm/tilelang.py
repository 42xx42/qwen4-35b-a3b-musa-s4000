# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026, Moore Threads Technology Co., Ltd.

import os
from functools import cache

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_tilelang
from vllm.utils.torch_utils import direct_register_custom_op

from .ScaledMMLinearKernel import Int8ScaledMMLinearLayerConfig
from .triton import TritonInt8ScaledMMLinearKernel


def _tilelang_dtype(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    if dtype == torch.float32:
        return "float32"
    raise ValueError(f"Unsupported TileLang scaled_mm dtype: {dtype}")


@cache
def _get_int8_scaled_mm_tilelang_kernel(
    N: int,
    K: int,
    out_dtype: str,
    bias_dtype: str,
    scale_a_is_static: bool,
    scale_b_is_static: bool,
    has_bias: bool,
):
    from vllm.model_executor.kernels.linear.scaled_mm.tilelang_kernels import (
        int8_scaled_mm_tilelang,
    )

    return int8_scaled_mm_tilelang(
        N,
        K,
        out_dtype,
        bias_dtype,
        scale_a_is_static,
        scale_b_is_static,
        has_bias,
    )


@cache
def _get_int8_scaled_mm_m1_tilelang_kernel(
    N: int,
    K: int,
    out_dtype: str,
    bias_dtype: str,
    scale_a_is_static: bool,
    scale_b_is_static: bool,
    has_bias: bool,
    block_k: int,
):
    from vllm.model_executor.kernels.linear.scaled_mm.tilelang_kernels import (
        int8_scaled_mm_m1_tilelang,
    )

    return int8_scaled_mm_m1_tilelang(
        N,
        K,
        out_dtype,
        bias_dtype,
        scale_a_is_static,
        scale_b_is_static,
        has_bias,
        block_k,
    )


def _tilelang_scaled_mm_impl(
    A: torch.Tensor,
    B: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor,
    out_dtype: torch.dtype,
    has_bias: bool,
) -> torch.Tensor:
    assert A.dtype == torch.int8
    assert B.dtype == torch.int8
    assert A.dim() == 2
    assert B.dim() == 2
    assert A.shape[1] == B.shape[0]
    # TileLang's FFI validates the physical row stride exactly.  PyTorch
    # considers a [1, K] tensor with padded leading stride contiguous, so the
    # public wrapper's ``contiguous()`` is not sufficient for M=1 decode rows.
    # Pack explicitly whenever the row stride is not K.
    if A.stride(0) != A.shape[1]:
        packed_a = torch.empty((A.shape[0], A.shape[1]), device=A.device, dtype=A.dtype)
        packed_a.copy_(A)
        A = packed_a
    if B.stride(0) != B.shape[1]:
        packed_b = torch.empty((B.shape[0], B.shape[1]), device=B.device, dtype=B.dtype)
        packed_b.copy_(B)
        B = packed_b

    scale_a = scale_a.view(-1).contiguous()
    scale_b = scale_b.view(-1).contiguous()
    bias = bias.view(-1).contiguous()
    M, K = A.shape
    N = B.shape[1]
    output = torch.empty((M, N), device=A.device, dtype=out_dtype)
    assert scale_a.numel() in (1, M)
    assert scale_b.numel() in (1, N)
    if has_bias:
        assert bias.numel() == N

    scale_a_is_static = scale_a.numel() == 1
    scale_b_is_static = scale_b.numel() == 1
    if (
        M == 1
        and current_platform.is_musa()
        and os.environ.get("VLLM_MUSA_INT8_LINEAR_M1_GEMV", "0") == "1"
    ):
        # Single-request decode avoids the regular BLOCK_M=32 padding.
        block_k = 1024 if K <= 1024 else 512
        kernel = _get_int8_scaled_mm_m1_tilelang_kernel(
            N,
            K,
            _tilelang_dtype(out_dtype),
            _tilelang_dtype(bias.dtype),
            scale_a_is_static,
            scale_b_is_static,
            has_bias,
            block_k,
        )
    else:
        kernel = _get_int8_scaled_mm_tilelang_kernel(
            N,
            K,
            _tilelang_dtype(out_dtype),
            _tilelang_dtype(bias.dtype),
            scale_a_is_static,
            scale_b_is_static,
            has_bias,
        )
    kernel(A, B, scale_a, scale_b, bias, output)
    return output


def _tilelang_scaled_mm_fake(
    A: torch.Tensor,
    B: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor,
    out_dtype: torch.dtype,
    has_bias: bool,
) -> torch.Tensor:
    return torch.empty((A.shape[0], B.shape[1]), device=A.device, dtype=out_dtype)


# Keep TileLang JIT compilation and launch behind an opaque operator boundary.
# Dynamo otherwise traces into TileLang's JIT wrapper and fails in inspect.getfile.
direct_register_custom_op(
    op_name="tilelang_scaled_mm",
    op_func=_tilelang_scaled_mm_impl,
    fake_impl=_tilelang_scaled_mm_fake,
)


def tilelang_scaled_mm(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    A = A.contiguous()
    B = B.contiguous()
    scale_a = scale_a.contiguous()
    scale_b = scale_b.contiguous()
    if bias is None:
        bias = torch.empty((1,), device=A.device, dtype=out_dtype)
        has_bias = False
    else:
        bias = bias.contiguous()
        has_bias = True

    return torch.ops.vllm.tilelang_scaled_mm(
        A, B, scale_a, scale_b, bias, out_dtype, has_bias
    )


class TileLangInt8ScaledMMLinearKernel(TritonInt8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda_alike():
            return False, "requires ROCm or CUDA."
        if not has_tilelang():
            return False, "requires tilelang."
        return True, None

    @classmethod
    def can_implement(cls, c: Int8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        w_q_name = self.layer_param_names[0]
        w_q = getattr(layer, w_q_name)
        if not w_q.is_contiguous():
            replace_parameter(
                layer,
                w_q_name,
                torch.nn.Parameter(w_q.contiguous().data, requires_grad=False),
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q, w_s, i_s, i_zp, azp_adj = self._get_layer_params(layer)

        symmetric = azp_adj is None
        x_q, x_s, x_zp = ops.scaled_int8_quant(
            x.contiguous(), i_s, i_zp, symmetric=symmetric
        )

        out = tilelang_scaled_mm(
            x_q, w_q, scale_a=x_s, scale_b=w_s, out_dtype=x.dtype, bias=bias
        )

        if azp_adj is not None:
            w_s_row = w_s.view(1, -1) if w_s.dim() > 0 else w_s
            static = i_zp is not None
            if not static and x_zp is not None:
                out -= x_s * w_s_row * (x_zp * azp_adj).to(x.dtype)
            else:
                out -= (x_s * w_s_row * azp_adj).to(x.dtype)

        return out
