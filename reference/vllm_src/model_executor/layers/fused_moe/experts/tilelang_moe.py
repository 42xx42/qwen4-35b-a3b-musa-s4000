# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026, Moore Threads Technology Co., Ltd.
"""TileLang-based MoE expert implementations for MP22 INT8 W8A8."""

import os

import tilelang
import tilelang.language as T
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.tilelang_moe_gemv import (
    invoke_grouped_int8_gemv,
    map_route_experts,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
    kInt8DynamicTokenSym,
    kInt8StaticChannelSym,
)
from vllm.platforms import current_platform

_INT8_SMALL_M_GEMV = os.environ.get("VLLM_MUSA_INT8_MOE_GEMV", "0") == "1"


logger = init_logger(__name__)

_BLOCK_M = 32
_BLOCK_N = 64
_BLOCK_K = 64


@tilelang.jit(
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def _grouped_int8_gemm(
    M: int,
    N: int,
    K: int,
    E: int,
    TOPK: int,
    PADDED: int,
    OUT_DTYPE: str,
    INPUT_IS_ROUTES: bool,
):
    """Grouped S8xS8->S32 GEMM with fused token/channel dequantization.

    Rows are grouped by expert in blocks of 32.  The result is scattered back
    to route order, so the activation and final vLLM reduction stay contiguous.
    """
    a_rows = M * TOPK if INPUT_IS_ROUTES else M

    @T.prim_func
    def main(
        A: T.Tensor((a_rows, K), "int8"),
        B: T.Tensor((E, N, K), "int8"),
        AScale: T.Tensor((a_rows, 1), "float32"),
        BScale: T.Tensor((E, N, 1), "float32"),
        SortedIds: T.Tensor((PADDED,), "int32"),
        ExpertIds: T.Tensor((PADDED // _BLOCK_M,), "int32"),
        NumPostPad: T.Tensor((1,), "int32"),
        Out: T.Tensor((M * TOPK, N), OUT_DTYPE),
    ):
        with T.Kernel(
            T.ceildiv(N, _BLOCK_N),
            PADDED // _BLOCK_M,
            threads=128,
        ) as (bx, by):
            A_shared = T.alloc_shared((_BLOCK_M, _BLOCK_K), "int8")
            B_shared = T.alloc_shared((_BLOCK_N, _BLOCK_K), "int8")
            C_local = T.alloc_fragment((_BLOCK_M, _BLOCK_N), "int32")
            C_shared = T.alloc_shared((_BLOCK_M, _BLOCK_N), OUT_DTYPE)
            T.clear(C_local)

            expert = ExpertIds[by]
            safe_expert = T.max(expert, 0)

            for ko in T.Pipelined(T.ceildiv(K, _BLOCK_K), num_stages=2):
                for i, k in T.Parallel(_BLOCK_M, _BLOCK_K):
                    route = SortedIds[by * _BLOCK_M + i]
                    input_row = route if INPUT_IS_ROUTES else route // TOPK
                    A_shared[i, k] = T.if_then_else(
                        route < M * TOPK,
                        A[input_row, ko * _BLOCK_K + k],
                        T.int8(0),
                    )
                for n, k in T.Parallel(_BLOCK_N, _BLOCK_K):
                    B_shared[n, k] = B[
                        safe_expert,
                        bx * _BLOCK_N + n,
                        ko * _BLOCK_K + k,
                    ]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)

            for i, n in T.Parallel(_BLOCK_M, _BLOCK_N):
                route = SortedIds[by * _BLOCK_M + i]
                input_row = route if INPUT_IS_ROUTES else route // TOPK
                scale = T.if_then_else(
                    route < M * TOPK,
                    AScale[input_row, 0] * BScale[safe_expert, bx * _BLOCK_N + n, 0],
                    T.float32(0),
                )
                C_shared[i, n] = T.cast(
                    T.cast(C_local[i, n], "float32") * scale,
                    OUT_DTYPE,
                )

            for i, n in T.Parallel(_BLOCK_M, _BLOCK_N):
                route = SortedIds[by * _BLOCK_M + i]
                if route < M * TOPK and expert >= 0 and by * _BLOCK_M < NumPostPad[0]:
                    Out[route, bx * _BLOCK_N + n] = C_shared[i, n]

    return main


# Decode M values are fixed by the cudagraph capture sizes and compiled during
# capture; every other M (prefill of any prompt length) uses the dynamic-M
# kernel so an unseen length does not JIT-compile (~25 s) inside a request.
_DYNAMIC_M = os.environ.get("VLLM_TILELANG_MOE_DYNAMIC_M", "1") != "0"
_STATIC_M_VALUES: frozenset[int] = frozenset()


@tilelang.jit(
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def _grouped_int8_gemm_dynamic_m(
    N: int,
    K: int,
    E: int,
    TOPK: int,
    OUT_DTYPE: str,
    INPUT_IS_ROUTES: bool,
):
    """_grouped_int8_gemm with M and the padded block count as runtime dims."""
    M = T.dynamic("m")
    NB = T.dynamic("num_blocks")
    a_rows = M * TOPK if INPUT_IS_ROUTES else M

    @T.prim_func
    def main(
        A: T.Tensor((a_rows, K), "int8"),
        B: T.Tensor((E, N, K), "int8"),
        AScale: T.Tensor((a_rows, 1), "float32"),
        BScale: T.Tensor((E, N, 1), "float32"),
        SortedIds: T.Tensor((NB * _BLOCK_M,), "int32"),
        ExpertIds: T.Tensor((NB,), "int32"),
        NumPostPad: T.Tensor((1,), "int32"),
        Out: T.Tensor((M * TOPK, N), OUT_DTYPE),
    ):
        with T.Kernel(T.ceildiv(N, _BLOCK_N), NB, threads=128) as (bx, by):
            A_shared = T.alloc_shared((_BLOCK_M, _BLOCK_K), "int8")
            B_shared = T.alloc_shared((_BLOCK_N, _BLOCK_K), "int8")
            C_local = T.alloc_fragment((_BLOCK_M, _BLOCK_N), "int32")
            C_shared = T.alloc_shared((_BLOCK_M, _BLOCK_N), OUT_DTYPE)
            T.clear(C_local)

            expert = ExpertIds[by]
            safe_expert = T.max(expert, 0)

            for ko in T.Pipelined(T.ceildiv(K, _BLOCK_K), num_stages=2):
                for i, k in T.Parallel(_BLOCK_M, _BLOCK_K):
                    route = SortedIds[by * _BLOCK_M + i]
                    input_row = route if INPUT_IS_ROUTES else route // TOPK
                    A_shared[i, k] = T.if_then_else(
                        route < M * TOPK,
                        A[input_row, ko * _BLOCK_K + k],
                        T.int8(0),
                    )
                for n, k in T.Parallel(_BLOCK_N, _BLOCK_K):
                    B_shared[n, k] = B[
                        safe_expert,
                        bx * _BLOCK_N + n,
                        ko * _BLOCK_K + k,
                    ]
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)

            for i, n in T.Parallel(_BLOCK_M, _BLOCK_N):
                route = SortedIds[by * _BLOCK_M + i]
                input_row = route if INPUT_IS_ROUTES else route // TOPK
                scale = T.if_then_else(
                    route < M * TOPK,
                    AScale[input_row, 0] * BScale[safe_expert, bx * _BLOCK_N + n, 0],
                    T.float32(0),
                )
                C_shared[i, n] = T.cast(
                    T.cast(C_local[i, n], "float32") * scale,
                    OUT_DTYPE,
                )

            for i, n in T.Parallel(_BLOCK_M, _BLOCK_N):
                route = SortedIds[by * _BLOCK_M + i]
                if route < M * TOPK and expert >= 0 and by * _BLOCK_M < NumPostPad[0]:
                    Out[route, bx * _BLOCK_N + n] = C_shared[i, n]

    return main


@tilelang.jit(
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def _grouped_fp8_gemm(
    M: int,
    N: int,
    K: int,
    E: int,
    TOPK: int,
    PADDED: int,
    OUT_DTYPE: str,
    INPUT_IS_ROUTES: bool,
    FP8_DTYPE: str,
):
    """Grouped FP8xFP8 GEMM with fused token/channel dequantization."""
    a_rows = M * TOPK if INPUT_IS_ROUTES else M

    @T.prim_func
    def main(
        A: T.Tensor((a_rows, K), FP8_DTYPE),
        B: T.Tensor((E, N, K), FP8_DTYPE),
        AScale: T.Tensor((a_rows, 1), "float32"),
        BScale: T.Tensor((E, N, 1), "float32"),
        SortedIds: T.Tensor((PADDED,), "int32"),
        ExpertIds: T.Tensor((PADDED // _BLOCK_M,), "int32"),
        NumPostPad: T.Tensor((1,), "int32"),
        Out: T.Tensor((M * TOPK, N), OUT_DTYPE),
    ):
        with T.Kernel(
            T.ceildiv(N, _BLOCK_N),
            PADDED // _BLOCK_M,
            threads=128,
        ) as (bx, by):
            A_shared = T.alloc_shared((_BLOCK_M, _BLOCK_K), FP8_DTYPE)
            B_shared = T.alloc_shared((_BLOCK_N, _BLOCK_K), FP8_DTYPE)
            C_local = T.alloc_fragment((_BLOCK_M, _BLOCK_N), "float32")
            T.clear(C_local)

            expert = ExpertIds[by]
            safe_expert = T.max(expert, 0)
            block_is_valid = expert >= 0 and by * _BLOCK_M < NumPostPad[0]

            if block_is_valid:
                for ko in T.Pipelined(T.ceildiv(K, _BLOCK_K), num_stages=2):
                    for i, k in T.Parallel(_BLOCK_M, _BLOCK_K):
                        route = SortedIds[by * _BLOCK_M + i]
                        input_row = route if INPUT_IS_ROUTES else route // TOPK
                        A_shared[i, k] = T.if_then_else(
                            route < M * TOPK,
                            A[input_row, ko * _BLOCK_K + k],
                            T.cast(0, FP8_DTYPE),
                        )
                    for n, k in T.Parallel(_BLOCK_N, _BLOCK_K):
                        B_shared[n, k] = B[
                            safe_expert,
                            bx * _BLOCK_N + n,
                            ko * _BLOCK_K + k,
                        ]
                    T.gemm(A_shared, B_shared, C_local, transpose_B=True)

                for i, n in T.Parallel(_BLOCK_M, _BLOCK_N):
                    route = SortedIds[by * _BLOCK_M + i]
                    if route < M * TOPK:
                        input_row = route if INPUT_IS_ROUTES else route // TOPK
                        scale = (
                            AScale[input_row, 0]
                            * BScale[safe_expert, bx * _BLOCK_N + n, 0]
                        )
                        Out[route, bx * _BLOCK_N + n] = T.cast(
                            C_local[i, n] * scale,
                            OUT_DTYPE,
                        )

    return main


@tilelang.jit(
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def _grouped_fp8_w2_reduce_gemm(
    M: int,
    N: int,
    K: int,
    E: int,
    TOPK: int,
    PADDED: int,
    OUT_DTYPE: str,
    FP8_DTYPE: str,
):
    """Grouped FP8 W2 GEMM with fused top-k weighting and token reduction."""

    @T.prim_func
    def main(
        A: T.Tensor((M * TOPK, K), FP8_DTYPE),
        B: T.Tensor((E, N, K), FP8_DTYPE),
        AScale: T.Tensor((M * TOPK, 1), "float32"),
        BScale: T.Tensor((E, N, 1), "float32"),
        TopkWeights: T.Tensor((M, TOPK), "float32"),
        SortedIds: T.Tensor((PADDED,), "int32"),
        ExpertIds: T.Tensor((PADDED // _BLOCK_M,), "int32"),
        NumPostPad: T.Tensor((1,), "int32"),
        Out: T.Tensor((M, N), OUT_DTYPE),
    ):
        with T.Kernel(
            T.ceildiv(N, _BLOCK_N),
            PADDED // _BLOCK_M,
            threads=128,
        ) as (bx, by):
            A_shared = T.alloc_shared((_BLOCK_M, _BLOCK_K), FP8_DTYPE)
            B_shared = T.alloc_shared((_BLOCK_N, _BLOCK_K), FP8_DTYPE)
            C_local = T.alloc_fragment((_BLOCK_M, _BLOCK_N), "float32")
            T.clear(C_local)

            expert = ExpertIds[by]
            safe_expert = T.max(expert, 0)
            block_is_valid = expert >= 0 and by * _BLOCK_M < NumPostPad[0]

            if block_is_valid:
                for ko in T.Pipelined(T.ceildiv(K, _BLOCK_K), num_stages=2):
                    for i, k in T.Parallel(_BLOCK_M, _BLOCK_K):
                        route = SortedIds[by * _BLOCK_M + i]
                        A_shared[i, k] = T.if_then_else(
                            route < M * TOPK,
                            A[route, ko * _BLOCK_K + k],
                            T.cast(0, FP8_DTYPE),
                        )
                    for n, k in T.Parallel(_BLOCK_N, _BLOCK_K):
                        B_shared[n, k] = B[
                            safe_expert,
                            bx * _BLOCK_N + n,
                            ko * _BLOCK_K + k,
                        ]
                    T.gemm(A_shared, B_shared, C_local, transpose_B=True)

                for i, n in T.Parallel(_BLOCK_M, _BLOCK_N):
                    route = SortedIds[by * _BLOCK_M + i]
                    if route < M * TOPK:
                        token = route // TOPK
                        kth = route - token * TOPK
                        scale = (
                            AScale[route, 0]
                            * BScale[safe_expert, bx * _BLOCK_N + n, 0]
                            * TopkWeights[token, kth]
                        )
                        T.atomic_add(
                            Out[token, bx * _BLOCK_N + n],
                            T.cast(C_local[i, n] * scale, OUT_DTYPE),
                        )

    return main


@tilelang.jit(
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def _silu_mul_quant_fp8(
    M: int,
    ACT_N: int,
    IN_DTYPE: str,
    FP8_DTYPE: str,
):
    """Fused SiLU-and-mul plus dynamic per-token FP8 quantization."""
    W1_N = ACT_N * 2

    @T.prim_func
    def main(
        In: T.Tensor((M, W1_N), IN_DTYPE),
        QOut: T.Tensor((M, ACT_N), FP8_DTYPE),
        Scale: T.Tensor((M, 1), "float32"),
    ):
        with T.Kernel(M, threads=256) as row:
            abs_vals = T.alloc_fragment((ACT_N,), "float32")
            absmax = T.alloc_fragment((1,), "float32")

            for n in T.Parallel(ACT_N):
                gate = T.cast(In[row, n], "float32")
                up = T.cast(In[row, n + ACT_N], "float32")
                y = (gate / (T.float32(1.0) + T.exp(-gate))) * up
                abs_vals[n] = T.abs(y)

            T.reduce_max(abs_vals, absmax, dim=0)

            scale = T.max(absmax[0], T.float32(1.0e-10)) * T.float32(1.0 / 448.0)
            Scale[row, 0] = scale

            for n in T.Parallel(ACT_N):
                gate = T.cast(In[row, n], "float32")
                up = T.cast(In[row, n + ACT_N], "float32")
                y = (gate / (T.float32(1.0) + T.exp(-gate))) * up
                q = T.max(T.min(y / scale, T.float32(448.0)), T.float32(-448.0))
                QOut[row, n] = T.cast(q, FP8_DTYPE)

    return main


class TileLangInt8Experts(mk.FusedMoEExpertsModular):
    """TileLang fused MoE experts for dynamic-token/static-channel INT8 W8A8.

    The implementation mirrors the modular flow used by TritonExperts:
    route-sort tokens, run W1 grouped GEMM, apply activation, quantize the
    activation, run W2 grouped GEMM, then let the modular finalize step apply
    top-k weights and reduce the routed outputs.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        global _STATIC_M_VALUES
        from vllm.config import get_current_vllm_config

        sizes = get_current_vllm_config().compilation_config.cudagraph_capture_sizes
        _STATIC_M_VALUES = frozenset(sizes or ())

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_musa()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (
            kInt8StaticChannelSym,
            kInt8DynamicTokenSym,
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
            or moe_parallel_config.use_batched_activation_format
        )

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return hidden_dim % _BLOCK_K == 0

    @staticmethod
    def is_supported_config(
        cls: type["TileLangInt8Experts"],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return supported, reason

        # For gated activations w1 stores gate and up projections concatenated
        # on the output dimension.  The TileLang kernel tiles both w1's output
        # dimension and the post-activation dimension.
        w1_n = moe_config.intermediate_size_per_partition * 2
        act_n = moe_config.intermediate_size_per_partition
        if w1_n % _BLOCK_N != 0:
            return False, f"kernel does not support w1 N={w1_n}"
        if act_n % _BLOCK_K != 0:
            return False, f"kernel does not support activation N={act_n}"
        return True, None

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    def supports_expert_map(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceContiguous()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        act_n = self.adjust_N_for_activation(N, activation)
        return (M, topk, N), (M * topk, act_n), (M, topk, K)

    def _check_constraints(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        a1q_scale: torch.Tensor | None,
        activation: MoEActivation,
        apply_router_weight_on_input: bool,
        N: int,
        K: int,
    ) -> None:
        assert hidden_states.dtype == torch.int8
        assert hidden_states.is_contiguous()
        assert hidden_states.dim() == 2
        assert w1.dtype == torch.int8 and w2.dtype == torch.int8
        assert w1.stride(-1) == 1, "Stride of w1 last dimension must be 1"
        assert w2.stride(-1) == 1, "Stride of w2 last dimension must be 1"
        assert a1q_scale is not None
        assert self.w1_scale is not None and self.w2_scale is not None
        assert activation == MoEActivation.SILU
        assert not apply_router_weight_on_input
        assert N % _BLOCK_N == 0
        assert K % _BLOCK_K == 0
        assert self.adjust_N_for_activation(N, activation) % _BLOCK_K == 0

    @staticmethod
    def _tilelang_output_dtype(output: torch.Tensor) -> str:
        if output.dtype == torch.bfloat16:
            return "bfloat16"
        if output.dtype == torch.float16:
            return "float16"
        raise ValueError(f"Unsupported TileLang MoE output dtype: {output.dtype}")

    def _make_expert_assignment(
        self,
        topk_ids: torch.Tensor,
        block_size_m: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_map: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        return moe_align_block_size(
            topk_ids,
            block_size_m,
            global_num_experts,
            expert_map,
            pad_sorted_ids=True,
        )

    @staticmethod
    def _invoke_grouped_int8_gemm(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        output: torch.Tensor,
        M: int,
        N: int,
        K: int,
        E: int,
        topk: int,
        padded: int,
        out_dtype: str,
        input_is_routes: bool,
    ) -> None:
        if not _DYNAMIC_M or M in _STATIC_M_VALUES:
            kernel = _grouped_int8_gemm(
                M,
                N,
                K,
                E,
                topk,
                padded,
                out_dtype,
                input_is_routes,
            )
        else:
            kernel = _grouped_int8_gemm_dynamic_m(
                N,
                K,
                E,
                topk,
                out_dtype,
                input_is_routes,
            )
        kernel(
            A,
            B,
            A_scale,
            B_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            output,
        )

    def _apply_activation_and_quant(
        self,
        activation: MoEActivation,
        activated: torch.Tensor,
        gemm1_output: torch.Tensor,
        a2_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.activation(activation, activated, gemm1_output)
        qactivated, a2q_scale = moe_kernel_quantize_input(
            activated,
            a2_scale,
            self.quant_dtype,
            self.per_act_token_quant,
            self.block_shape,
        )
        assert qactivated.dtype == torch.int8
        assert a2q_scale is not None
        return qactivated, a2q_scale

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        E, M, N, K, topk = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        act_n = self.adjust_N_for_activation(N, activation)
        self._check_constraints(
            hidden_states,
            w1,
            w2,
            a1q_scale,
            activation,
            apply_router_weight_on_input,
            N,
            K,
        )

        # Specialize only warmed graph sizes; unseen prefill lengths stay dynamic.
        if (
            _INT8_SMALL_M_GEMV
            and 0 < M <= 32
            and (not _DYNAMIC_M or M in _STATIC_M_VALUES)
        ):
            logger.info_once("MUSA INT8 small-M MoE GEMV enabled (M=%s)", M)
            routes = map_route_experts(topk_ids, expert_map)
            out_dtype = self._tilelang_output_dtype(output)
            h1 = workspace13.view(M * topk, N)
            invoke_grouped_int8_gemv(
                hidden_states,
                w1,
                a1q_scale.view(M, 1).float(),
                self.w1_scale,
                routes,
                h1,
                M,
                N,
                K,
                E,
                topk,
                out_dtype,
                False,
            )
            act = workspace2.view(M * topk, act_n)
            qact, a2q_scale = self._apply_activation_and_quant(
                activation, act, h1, a2_scale
            )
            if expert_map is not None:
                output.zero_()
            invoke_grouped_int8_gemv(
                qact,
                w2,
                a2q_scale.view(M * topk, 1).float(),
                self.w2_scale,
                routes,
                output.view(M * topk, K),
                M,
                K,
                act_n,
                E,
                topk,
                out_dtype,
                True,
            )
            return

        sorted_ids, expert_ids, num_post_pad = self._make_expert_assignment(
            topk_ids,
            _BLOCK_M,
            global_num_experts,
            E,
            expert_map,
        )
        padded = sorted_ids.numel()
        out_dtype = self._tilelang_output_dtype(output)

        h1 = workspace13.view(M * topk, N)
        self._invoke_grouped_int8_gemm(
            hidden_states,
            w1,
            a1q_scale.view(M, 1).float(),
            self.w1_scale,
            sorted_ids,
            expert_ids,
            num_post_pad,
            h1,
            M,
            N,
            K,
            E,
            topk,
            padded,
            out_dtype,
            input_is_routes=False,
        )

        act = workspace2.view(M * topk, act_n)
        qact, a2q_scale = self._apply_activation_and_quant(
            activation, act, h1, a2_scale
        )

        # In expert-parallel mode, moe_align_block_size marks non-local
        # expert blocks as -1.  The grouped GEMM skips those blocks, so clear
        # stale route output before the top-k reduction consumes it.
        if expert_map is not None:
            output.zero_()

        self._invoke_grouped_int8_gemm(
            qact,
            w2,
            a2q_scale.view(M * topk, 1).float(),
            self.w2_scale,
            sorted_ids,
            expert_ids,
            num_post_pad,
            output.view(M * topk, K),
            M,
            K,
            act_n,
            E,
            topk,
            padded,
            out_dtype,
            input_is_routes=True,
        )


class TileLangFp8Experts(TileLangInt8Experts):
    """TileLang fused MoE experts for dynamic-token/static-channel FP8 W8A8."""

    _disable_fused_silu_quant = (
        os.environ.get("VLLM_MUSA_TILELANG_FUSED_ACT_QUANT", "0") != "1"
    )
    _enable_w2_reduce = os.environ.get("VLLM_MUSA_TILELANG_FP8_W2_REDUCE", "0") == "1"

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (
            kFp8StaticChannelSym,
            kFp8DynamicTokenSym,
        )

    def _check_constraints(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        a1q_scale: torch.Tensor | None,
        activation: MoEActivation,
        apply_router_weight_on_input: bool,
        N: int,
        K: int,
    ) -> None:
        fp8_dtype = current_platform.fp8_dtype()
        assert hidden_states.dtype == fp8_dtype
        assert hidden_states.is_contiguous()
        assert hidden_states.dim() == 2
        assert w1.dtype == fp8_dtype and w2.dtype == fp8_dtype
        assert w1.stride(-1) == 1, "Stride of w1 last dimension must be 1"
        assert w2.stride(-1) == 1, "Stride of w2 last dimension must be 1"
        assert a1q_scale is not None
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.quant_config.use_fp8_w8a8
        assert self.per_act_token_quant
        assert self.per_out_ch_quant
        assert self.block_shape is None
        assert activation == MoEActivation.SILU
        assert not apply_router_weight_on_input
        assert N % _BLOCK_N == 0
        assert K % _BLOCK_K == 0
        assert self.adjust_N_for_activation(N, activation) % _BLOCK_K == 0

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        if TileLangFp8Experts._enable_w2_reduce:
            return TopKWeightAndReduceNoOP()
        return TopKWeightAndReduceContiguous()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        act_n = self.adjust_N_for_activation(N, activation)
        output_shape = (M, K) if TileLangFp8Experts._enable_w2_reduce else (M, topk, K)
        return (M, topk, N), (M * topk, act_n), output_shape

    @staticmethod
    def _tilelang_fp8_dtype() -> str:
        fp8_dtype = current_platform.fp8_dtype()
        if fp8_dtype == torch.float8_e4m3fn:
            return "float8_e4m3fn"
        if fp8_dtype == torch.float8_e4m3fnuz:
            return "float8_e4m3fnuz"
        raise ValueError(f"Unsupported TileLang MoE fp8 dtype: {fp8_dtype}")

    @staticmethod
    def _channel_scale(scale: torch.Tensor) -> torch.Tensor:
        if scale.dim() == 2:
            return scale.view(scale.size(0), scale.size(1), 1)
        return scale

    @staticmethod
    def _invoke_grouped_fp8_gemm(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        output: torch.Tensor,
        M: int,
        N: int,
        K: int,
        E: int,
        topk: int,
        padded: int,
        out_dtype: str,
        input_is_routes: bool,
    ) -> None:
        kernel = _grouped_fp8_gemm(
            M,
            N,
            K,
            E,
            topk,
            padded,
            out_dtype,
            input_is_routes,
            TileLangFp8Experts._tilelang_fp8_dtype(),
        )
        kernel(
            A,
            B,
            A_scale,
            B_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            output,
        )

    @staticmethod
    def _invoke_grouped_fp8_w2_reduce_gemm(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        output: torch.Tensor,
        M: int,
        N: int,
        K: int,
        E: int,
        topk: int,
        padded: int,
        out_dtype: str,
    ) -> None:
        kernel = _grouped_fp8_w2_reduce_gemm(
            M,
            N,
            K,
            E,
            topk,
            padded,
            out_dtype,
            TileLangFp8Experts._tilelang_fp8_dtype(),
        )
        kernel(
            A,
            B,
            A_scale,
            B_scale,
            topk_weights.float(),
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            output,
        )

    @staticmethod
    def _invoke_silu_mul_quant_fp8(
        gemm1_output: torch.Tensor,
        qactivated: torch.Tensor,
        a2q_scale: torch.Tensor,
        M: int,
        act_n: int,
    ) -> None:
        kernel = _silu_mul_quant_fp8(
            M,
            act_n,
            TileLangFp8Experts._tilelang_output_dtype(gemm1_output),
            TileLangFp8Experts._tilelang_fp8_dtype(),
        )
        kernel(gemm1_output, qactivated, a2q_scale)

    def _apply_activation_and_quant(
        self,
        activation: MoEActivation,
        activated: torch.Tensor,
        gemm1_output: torch.Tensor,
        a2_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert activation == MoEActivation.SILU
        assert a2_scale is None
        if not TileLangFp8Experts._disable_fused_silu_quant:
            qactivated = torch.empty(
                activated.shape,
                device=activated.device,
                dtype=current_platform.fp8_dtype(),
            )
            a2q_scale = torch.empty(
                (activated.size(0), 1),
                device=activated.device,
                dtype=torch.float32,
            )
            try:
                self._invoke_silu_mul_quant_fp8(
                    gemm1_output,
                    qactivated,
                    a2q_scale,
                    activated.size(0),
                    activated.size(1),
                )
                return qactivated, a2q_scale
            except Exception as e:
                TileLangFp8Experts._disable_fused_silu_quant = True
                logger.warning_once(
                    "TileLang fused SiLU+FP8 quant kernel failed to compile/run; "
                    "falling back to separate activation and quant kernels. Error: %s",
                    e,
                )

        self.activation(activation, activated, gemm1_output)
        if current_platform.is_musa():
            qactivated = torch.empty(
                activated.shape,
                device=activated.device,
                dtype=current_platform.fp8_dtype(),
            )
            a2q_scale = torch.empty(
                (activated.size(0), 1),
                device=activated.device,
                dtype=torch.float32,
            )
            torch.ops._C.dynamic_per_token_scaled_fp8_quant(
                qactivated, activated, a2q_scale, None
            )
            return qactivated, a2q_scale

        return moe_kernel_quantize_input(
            activated,
            a2_scale,
            self.quant_dtype,
            self.per_act_token_quant,
            self.block_shape,
            quantization_emulation=getattr(self, "quantization_emulation", False),
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        E, M, N, K, topk = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        act_n = self.adjust_N_for_activation(N, activation)
        self._check_constraints(
            hidden_states,
            w1,
            w2,
            a1q_scale,
            activation,
            apply_router_weight_on_input,
            N,
            K,
        )

        sorted_ids, expert_ids, num_post_pad = self._make_expert_assignment(
            topk_ids,
            _BLOCK_M,
            global_num_experts,
            E,
            expert_map,
        )
        padded = sorted_ids.numel()
        out_dtype = self._tilelang_output_dtype(output)

        h1 = workspace13.view(M * topk, N)
        self._invoke_grouped_fp8_gemm(
            hidden_states,
            w1,
            a1q_scale.view(M, 1).float(),
            self._channel_scale(self.w1_scale),
            sorted_ids,
            expert_ids,
            num_post_pad,
            h1,
            M,
            N,
            K,
            E,
            topk,
            padded,
            out_dtype,
            input_is_routes=False,
        )

        act = workspace2.view(M * topk, act_n)
        qact, a2q_scale = self._apply_activation_and_quant(
            activation, act, h1, a2_scale
        )

        if TileLangFp8Experts._enable_w2_reduce:
            output.zero_()
            self._invoke_grouped_fp8_w2_reduce_gemm(
                qact,
                w2,
                a2q_scale.view(M * topk, 1).float(),
                self._channel_scale(self.w2_scale),
                topk_weights,
                sorted_ids,
                expert_ids,
                num_post_pad,
                output.view(M, K),
                M,
                K,
                act_n,
                E,
                topk,
                padded,
                out_dtype,
            )
        else:
            # In expert-parallel mode, moe_align_block_size marks non-local
            # expert blocks as -1. The GEMM kernel skips those blocks, so the
            # route output must be zeroed before W2 or the final top-k reduce
            # would consume stale workspace values for remote experts.
            w2_out = output.view(M * topk, K)
            if expert_map is not None:
                w2_out.zero_()

            self._invoke_grouped_fp8_gemm(
                qact,
                w2,
                a2q_scale.view(M * topk, 1).float(),
                self._channel_scale(self.w2_scale),
                sorted_ids,
                expert_ids,
                num_post_pad,
                w2_out,
                M,
                K,
                act_n,
                E,
                topk,
                padded,
                out_dtype,
                input_is_routes=True,
            )
