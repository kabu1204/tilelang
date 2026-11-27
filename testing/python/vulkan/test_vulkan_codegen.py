"""Tests for TileLang Vulkan (SPIR-V) target, TileOp lowering, and runtime execution."""

import numpy as np
import pytest
import torch

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
import tilelang.testing
import tilelang.vulkan.language as T


def _has_vulkan_codegen() -> bool:
    return tvm.get_global_func("target.build.vulkan", allow_missing=True) is not None


requires_vulkan_codegen = pytest.mark.skipif(
    not _has_vulkan_codegen(),
    reason="Requires TVM Vulkan codegen support (`target.build.vulkan`)",
)


def _lower_to_spirv(func, target=None) -> str:
    if target is None:
        target = determine_target("vulkan", return_object=True)
    with tvm.transform.PassContext(), target:
        artifact = tilelang.lower(func, target=target)
    src = artifact.kernel_source
    assert src and len(src) > 0
    return src


_ADRENO_750_TARGET = {
    "kind": "vulkan",
    "keys": ["adreno", "vulkan", "gpu"],
    "device": "adreno",
    "supports_float16": True,
    "supports_float32": True,
    "supports_int32": True,
    "supports_int16": True,
    "supports_int8": True,
    "supports_16bit_buffer": True,
    "supports_8bit_buffer": True,
    "supports_storage_buffer_storage_class": True,
    "max_num_threads": 256,
    "max_threads_per_block": 1024,
    "max_shared_memory_per_block": 32768,
    "thread_warp_size": 1,
}


def _tiled_gemm_kernel(M, N, K, block_M=16, block_N=16, block_K=16, dtype=T.float32, threads=64):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), dtype)
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def _transpose_kernel(M, N):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), T.float32),
        B: T.Tensor((N, M), T.float32),
    ):
        with T.Kernel(1, threads=32) as _:
            A_shared = T.alloc_shared((M, N), T.float32)
            B_shared = T.alloc_shared((N, M), T.float32)
            T.copy(A, A_shared)
            T.transpose(A_shared, B_shared)
            T.copy(B_shared, B)

    return main


def _reduce_fragment_kernel(M, N):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), T.float32),
        B: T.Tensor((M,), T.float32),
    ):
        with T.Kernel(1, threads=32) as _:
            A_local = T.alloc_fragment((M, N), T.float32)
            B_local = T.alloc_fragment((M,), T.float32)
            T.copy(A, A_local)
            T.reduce_sum(A_local, B_local, dim=1)
            T.copy(B_local, B)

    return main


def _finalize_reducer_kernel(M, K, block_K=16):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.float32),
        B: T.Tensor((M,), T.float32),
    ):
        with T.Kernel(1, threads=32) as _:
            acc = T.alloc_reducer((M,), T.float32, op="sum")
            T.reducer_init(acc)
            a_frag = T.alloc_fragment((M, block_K), T.float32)
            for ko in T.serial(T.ceildiv(K, block_K)):
                T.copy(A[0, ko * block_K], a_frag)
                for i, k in T.Parallel(M, block_K):
                    T.reducer_update(acc[i], a_frag[i, k])
            out_frag = T.alloc_fragment((M,), T.float32)
            T.finalize_reducer(acc, out_frag)
            T.copy(out_frag, B)

    return main


@requires_vulkan_codegen
def test_vulkan_target_normalization():
    target = determine_target("vulkan", return_object=True)
    assert target.kind.name == "vulkan"
    assert bool(target.attrs.get("supports_storage_buffer_storage_class", False)) is True
    assert int(target.attrs.get("max_shared_memory_per_block", 0)) > 0


@requires_vulkan_codegen
def test_vulkan_codegen_tileops():
    adreno_target = determine_target(_ADRENO_750_TARGET, return_object=True)
    for target in (None, adreno_target):
        for func in (
            _tiled_gemm_kernel(32, 32, 32),
            _tiled_gemm_kernel(16, 64, 16, block_M=16, block_N=64, block_K=16, dtype=T.float16, threads=128),
            _transpose_kernel(16, 8),
            _reduce_fragment_kernel(16, 32),
            _finalize_reducer_kernel(16, 32),
        ):
            src = _lower_to_spirv(func, target=target)
            assert "BufferBlock" not in src
            assert "OpTypeVector %half 8" not in src


@tilelang.testing.requires_vulkan
def test_vulkan_execute_gemm():
    M, N, K = 32, 32, 32
    kernel = tilelang.compile(_tiled_gemm_kernel(M, N, K), out_idx=[2], target="vulkan")
    a = torch.randn(M, K, dtype=torch.float32)
    b = torch.randn(K, N, dtype=torch.float32)
    c = kernel(a, b)
    torch.testing.assert_close(c, a @ b, rtol=1e-4, atol=1e-4)

    fp16_kernel = tilelang.compile(
        _tiled_gemm_kernel(16, 64, 16, block_M=16, block_N=64, block_K=16, dtype=T.float16, threads=128),
        out_idx=[2],
        target="vulkan",
    )
    a16 = torch.randn(16, 16, dtype=torch.float16)
    b16 = torch.randn(16, 64, dtype=torch.float16)
    c16 = fp16_kernel(a16, b16)
    torch.testing.assert_close(c16, a16 @ b16, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_vulkan
def test_vulkan_execute_transpose_and_reduce():
    M, N = 16, 32
    a = torch.randn(M, N, dtype=torch.float32)

    tr_kernel = tilelang.compile(_transpose_kernel(M, N), out_idx=[1], target="vulkan")
    torch.testing.assert_close(tr_kernel(a), a.T, rtol=1e-5, atol=1e-5)

    red_kernel = tilelang.compile(_reduce_fragment_kernel(M, N), out_idx=[1], target="vulkan")
    torch.testing.assert_close(red_kernel(a), a.sum(dim=1), rtol=1e-4, atol=1e-4)

    fin_kernel = tilelang.compile(_finalize_reducer_kernel(M, N), out_idx=[1], target="vulkan")
    torch.testing.assert_close(fin_kernel(a), a.sum(dim=1), rtol=1e-4, atol=1e-4)


@tilelang.testing.requires_vulkan
def test_vulkan_adapter_tensor_interop():
    n = T.dynamic("n")

    @T.prim_func
    def inplace_scale(A: T.Tensor((n,), T.float32)):
        with T.Kernel(T.ceildiv(n, 32), threads=32) as (bx,):
            for i in T.Parallel(32):
                if bx * 32 + i < n:
                    A[bx * 32 + i] = A[bx * 32 + i] * 2.0

    kernel = tilelang.compile(inplace_scale, target="vulkan")

    # 1. PyTorch in-place copyback
    t_in = torch.arange(48, dtype=torch.float32)
    t_ref = t_in * 2.0
    assert kernel(t_in) is None
    torch.testing.assert_close(t_in, t_ref)

    # 2. NumPy in-place copyback
    np_in = np.arange(48, dtype=np.float32)
    np_ref = np_in * 2.0
    assert kernel(np_in) is None
    np.testing.assert_allclose(np_in, np_ref)

    # 3. TVM Vulkan tensor in-place
    dev = tvm.vulkan(0)
    vk_in = tvm.runtime.tensor(np.arange(48, dtype=np.float32), dev)
    assert kernel(vk_in) is None
    np.testing.assert_allclose(vk_in.numpy(), np_ref)


def _flash_attention_gqa_kernel(
    B: int,
    Hq: int,
    Hkv: int,
    Sq: int,
    Skv: int,
    D: int,
    block_M: int,
    block_N: int,
    dtype: str,
    is_causal: bool,
    threads: int = 64,
    reuse_kv_shared: bool = True,
):
    scale = (1.0 / D) ** 0.5 * 1.44269504
    group = Hq // Hkv

    @T.prim_func
    def flashattn(
        Q: T.Tensor((B, Hq, Sq, D), dtype),
        K: T.Tensor((B, Hkv, Skv, D), dtype),
        V: T.Tensor((B, Hkv, Skv, D), dtype),
        O: T.Tensor((B, Hq, Sq, D), dtype),
    ):
        with T.Kernel(T.ceildiv(Sq, block_M), Hq, B, threads=threads) as (bx, by, bz):
            Q_s = T.alloc_shared((block_M, D), dtype)
            KV_s = T.alloc_shared((block_N, D), dtype)
            V_s = KV_s if reuse_kv_shared else T.alloc_shared((block_N, D), dtype)
            P_s = T.alloc_shared((block_M, block_N), dtype)
            acc_s = T.alloc_fragment((block_M, block_N), T.float32)
            acc_o = T.alloc_fragment((block_M, D), T.float32)
            scores_max = T.alloc_fragment((block_M,), T.float32)
            scores_max_prev = T.alloc_fragment((block_M,), T.float32)
            scores_scale = T.alloc_fragment((block_M,), T.float32)
            scores_sum = T.alloc_fragment((block_M,), T.float32)
            logsum = T.alloc_fragment((block_M,), T.float32)

            T.copy(Q[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_s)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(T.float32))

            for k in T.Pipelined(T.ceildiv(Skv, block_N), num_stages=0):
                T.copy(K[bz, by // group, k * block_N : (k + 1) * block_N, :], KV_s)
                T.clear(acc_s)
                T.gemm(Q_s, KV_s, acc_s, transpose_B=True)
                if is_causal:
                    for i, j in T.Parallel(block_M, block_N):
                        q_idx = bx * block_M + i + (Skv - Sq)
                        k_idx = k * block_N + j
                        acc_s[i, j] = T.if_then_else(q_idx >= k_idx, acc_s[i, j], -1e9)
                T.copy(scores_max, scores_max_prev)
                T.fill(scores_max, -T.infinity(T.float32))
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i in T.Parallel(block_M):
                    scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                for i in T.Parallel(block_M):
                    scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                T.reduce_sum(acc_s, scores_sum, dim=1)
                for i in T.Parallel(block_M):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                for i, j in T.Parallel(block_M, D):
                    acc_o[i, j] *= scores_scale[i]
                T.copy(acc_s, P_s)
                T.copy(V[bz, by // group, k * block_N : (k + 1) * block_N, :], V_s)
                T.gemm(P_s, V_s, acc_o)

            for i, j in T.Parallel(block_M, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O[bz, by, bx * block_M : (bx + 1) * block_M, :])

    return flashattn


def test_vulkan_gemm_tile2d_partition_invariance():
    from tilelang.vulkan.op.gemm.gemm_fma import _tile2d_partition

    for rows, threads in [(4, 64), (8, 64), (8, 128), (16, 64), (16, 128), (32, 32), (32, 64), (32, 128), (64, 64)]:
        seen_grid = set()
        for cols in (16, 32, 64, 128):
            part = _tile2d_partition(rows, cols, threads)
            assert part is not None
            tm, tn, micro_m, micro_n, vec_n, reg_m, reg_rn = part
            assert tm * tn == threads
            assert rows % tm == 0 and cols % tn == 0
            assert micro_m * tm == rows and micro_n * tn == cols
            assert micro_n % vec_n == 0 and micro_m % reg_m == 0 and (micro_n // vec_n) % reg_rn == 0
            seen_grid.add((tm, tn))
        assert len(seen_grid) == 1, f"Inconsistent M-row partition across N for rows={rows}, threads={threads}: {seen_grid}"


@requires_vulkan_codegen
def test_vulkan_codegen_flash_attention_head_dim_64_128():
    adreno_target = determine_target(_ADRENO_750_TARGET, return_object=True)
    configs = [
        (1, 8, 2, 64, 128, 64, 32, 32, "float32", True, 64, False),
        (1, 8, 2, 64, 128, 64, 32, 32, "float16", False, 64, False),
        (1, 8, 2, 64, 128, 128, 32, 32, "float16", True, 64, True),
        (1, 8, 2, 32, 128, 128, 16, 32, "float32", True, 64, True),
    ]
    for target in (None, adreno_target):
        for cfg in configs:
            src = _lower_to_spirv(_flash_attention_gqa_kernel(*cfg), target=target)
            assert "BufferBlock" not in src
            assert "OpTypeVector %half 8" not in src


@tilelang.testing.requires_vulkan
@pytest.mark.parametrize(
    ("Sq", "D", "block_M", "block_N", "dtype", "is_causal", "reuse_kv", "rtol", "atol"),
    [
        (64, 64, 32, 32, "float32", False, False, 1e-4, 1e-4),
        (64, 64, 32, 32, "float32", True, False, 1e-4, 1e-4),
        (64, 64, 32, 32, "float16", True, False, 1e-2, 1e-2),
        (64, 128, 32, 32, "float16", False, True, 1e-2, 1e-2),
        (64, 128, 32, 32, "float16", True, True, 1e-2, 1e-2),
        (32, 128, 16, 32, "float32", True, True, 1e-4, 1e-4),
    ],
)
def test_vulkan_execute_flash_attention_head_dim_64_128(
    Sq: int,
    D: int,
    block_M: int,
    block_N: int,
    dtype: str,
    is_causal: bool,
    reuse_kv: bool,
    rtol: float,
    atol: float,
):
    B, Hq, Hkv, Skv = 1, 8, 2, 128
    torch.manual_seed(0)
    tdt = getattr(torch, dtype)
    Q = torch.randn((B, Hq, Sq, D), dtype=tdt)
    K = torch.randn((B, Hkv, Skv, D), dtype=tdt)
    V = torch.randn((B, Hkv, Skv, D), dtype=tdt)

    Kg = K.repeat_interleave(Hq // Hkv, dim=1)
    Vg = V.repeat_interleave(Hq // Hkv, dim=1)
    scores = torch.einsum("bhqd,bhkd->bhqk", Q.float(), Kg.float()) / (D**0.5)
    if is_causal:
        mask = torch.tril(torch.ones((Sq, Skv), dtype=torch.bool), diagonal=Skv - Sq)
        scores = scores.masked_fill(~mask, float("-inf"))
    ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), Vg.float()).to(tdt)

    fn = _flash_attention_gqa_kernel(B, Hq, Hkv, Sq, Skv, D, block_M, block_N, dtype, is_causal, threads=64, reuse_kv_shared=reuse_kv)
    kernel = tilelang.compile(fn, out_idx=[3], target="vulkan")
    out = kernel(Q, K, V)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


if __name__ == "__main__":
    tilelang.testing.main()
