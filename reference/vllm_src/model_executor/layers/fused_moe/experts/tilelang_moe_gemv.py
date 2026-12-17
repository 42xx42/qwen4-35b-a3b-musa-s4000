# SPDX-License-Identifier: Apache-2.0
"""Small-M INT8 grouped GEMV, ported from the validated 0.24 implementation."""

import tilelang
import tilelang.language as T
import torch

_GEMV_BLOCK_N = 64
_GEMV_BLOCK_K = 64
_VEC_TILE_K = 16


def _select_vec_tiles(N: int, K: int) -> tuple[int, int] | None:
    """GEMV1 (K=2048,N=256) → 32x16; GEMV2 (K=128,N=2048) → 64x8."""
    if K % 256 == 0 and N % 32 == 0:
        return 32, 16
    if K % 128 == 0 and N % 64 == 0:
        return 64, 8
    return None


def map_route_experts(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
) -> torch.Tensor:
    routes = topk_ids.reshape(-1).to(dtype=torch.int32).contiguous()
    if expert_map is None:
        return routes
    emap = expert_map.to(device=routes.device, dtype=torch.int32)
    return emap[routes].contiguous()


@tilelang.jit(
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def _grouped_int8_gemv(
    M: int,
    N: int,
    K: int,
    E: int,
    TOPK: int,
    OUT_DTYPE: str,
    INPUT_IS_ROUTES: bool,
):
    """One GEMV per routed token. No T.gemm / MMA warp-M=32 constraint."""
    a_rows = M * TOPK if INPUT_IS_ROUTES else M
    num_routes = M * TOPK
    BLOCK_N = _GEMV_BLOCK_N
    BLOCK_K = _GEMV_BLOCK_K

    @T.prim_func
    def main(
        A: T.Tensor((a_rows, K), "int8"),
        B: T.Tensor((E, N, K), "int8"),
        AScale: T.Tensor((a_rows, 1), "float32"),
        BScale: T.Tensor((E, N, 1), "float32"),
        RouteExperts: T.Tensor((num_routes,), "int32"),
        Out: T.Tensor((num_routes, N), OUT_DTYPE),
    ):
        with T.Kernel(
            T.ceildiv(N, BLOCK_N),
            num_routes,
            threads=128,
        ) as (bx, by):
            A_shared = T.alloc_shared((BLOCK_K,), "int8")
            B_shared = T.alloc_shared((BLOCK_N, BLOCK_K), "int8")
            acc = T.alloc_fragment((BLOCK_N,), "int32")
            T.clear(acc)

            expert = RouteExperts[by]
            safe_expert = T.max(expert, 0)
            input_row = by if INPUT_IS_ROUTES else by // TOPK

            for ko in T.serial(T.ceildiv(K, BLOCK_K)):
                for k in T.Parallel(BLOCK_K):
                    A_shared[k] = A[input_row, ko * BLOCK_K + k]
                for n, k in T.Parallel(BLOCK_N, BLOCK_K):
                    B_shared[n, k] = B[
                        safe_expert,
                        bx * BLOCK_N + n,
                        ko * BLOCK_K + k,
                    ]
                # Materialize per-element products before reduction. On MUSA,
                # accumulating directly into a fragment inside the nested
                # Parallel/serial loops leaves only one lane's partial sum
                # (1/4 of K) for small-M GEMV.
                products = T.alloc_fragment((BLOCK_N, BLOCK_K), "int32")
                for n, k in T.Parallel(BLOCK_N, BLOCK_K):
                    products[n, k] = T.cast(A_shared[k], "int32") * T.cast(
                        B_shared[n, k], "int32"
                    )
                T.reduce_sum(products, acc, dim=1, clear=False)

            for n in T.Parallel(BLOCK_N):
                if expert >= 0:
                    scale = (
                        AScale[input_row, 0] * BScale[safe_expert, bx * BLOCK_N + n, 0]
                    )
                    Out[by, bx * BLOCK_N + n] = T.cast(
                        T.cast(acc[n], "float32") * scale,
                        OUT_DTYPE,
                    )
                else:
                    Out[by, bx * BLOCK_N + n] = T.cast(T.float32(0), OUT_DTYPE)

    return main


@tilelang.jit(
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def _grouped_int8_gemv_vec(
    M: int,
    N: int,
    K: int,
    E: int,
    TOPK: int,
    OUT_DTYPE: str,
    INPUT_IS_ROUTES: bool,
    BLOCK_N: int,
    REDUCE_THREADS: int,
):
    """Split-K vectorized GEMV (tilelang-musa examples/gemv)."""
    a_rows = M * TOPK if INPUT_IS_ROUTES else M
    num_routes = M * TOPK
    TILE_K = _VEC_TILE_K
    BLOCK_K = REDUCE_THREADS * TILE_K
    n_tiles = (N + BLOCK_N - 1) // BLOCK_N

    @T.prim_func
    def main(
        A: T.Tensor((a_rows, K), "int8"),
        B: T.Tensor((E, N, K), "int8"),
        AScale: T.Tensor((a_rows, 1), "float32"),
        BScale: T.Tensor((E, N, 1), "float32"),
        RouteExperts: T.Tensor((num_routes,), "int32"),
        Out: T.Tensor((num_routes, N), OUT_DTYPE),
    ):
        with T.Kernel(
            n_tiles,
            num_routes,
            threads=(BLOCK_N, REDUCE_THREADS),
        ) as (bx, by):
            tn = T.get_thread_binding(0)
            tk = T.get_thread_binding(1)
            A_local = T.alloc_local((TILE_K,), "int8")
            B_local = T.alloc_local((TILE_K,), "int8")
            C_accum = T.alloc_local((1,), "int32")
            partials = T.alloc_shared((BLOCK_N, REDUCE_THREADS), "int32")

            expert = RouteExperts[by]
            safe_expert = T.max(expert, 0)
            input_row = by if INPUT_IS_ROUTES else by // TOPK
            n_idx = bx * BLOCK_N + tn
            T.clear(C_accum)

            for bk in T.serial(T.ceildiv(K, BLOCK_K)):
                k_base = bk * BLOCK_K + tk * TILE_K
                for k in T.vectorized(TILE_K):
                    A_local[k] = A[input_row, k_base + k]
                    B_local[k] = B[safe_expert, n_idx, k_base + k]
                for k in T.serial(TILE_K):
                    C_accum[0] = C_accum[0] + T.cast(A_local[k], "int32") * T.cast(
                        B_local[k], "int32"
                    )

            partials[tn, tk] = C_accum[0]
            T.sync_threads()

            if tk == 0:
                acc = T.alloc_local((1,), "int32")
                T.clear(acc)
                for r in T.serial(REDUCE_THREADS):
                    acc[0] = acc[0] + partials[tn, r]
                if expert >= 0:
                    scale = AScale[input_row, 0] * BScale[safe_expert, n_idx, 0]
                    Out[by, n_idx] = T.cast(
                        T.cast(acc[0], "float32") * scale,
                        OUT_DTYPE,
                    )
                else:
                    Out[by, n_idx] = T.cast(T.float32(0), OUT_DTYPE)

    return main


def invoke_grouped_int8_gemv(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    route_experts: torch.Tensor,
    output: torch.Tensor,
    M: int,
    N: int,
    K: int,
    E: int,
    topk: int,
    out_dtype: str,
    input_is_routes: bool,
) -> None:
    tiles = _select_vec_tiles(N, K)
    if tiles is not None:
        block_n, reduce_threads = tiles
        kernel = _grouped_int8_gemv_vec(
            M,
            N,
            K,
            E,
            topk,
            out_dtype,
            input_is_routes,
            block_n,
            reduce_threads,
        )
        kernel(A, B, A_scale, B_scale, route_experts, output)
        return
    kernel = _grouped_int8_gemv(M, N, K, E, topk, out_dtype, input_is_routes)
    kernel(A, B, A_scale, B_scale, route_experts, output)
