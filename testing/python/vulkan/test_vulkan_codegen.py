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


if __name__ == "__main__":
    tilelang.testing.main()
