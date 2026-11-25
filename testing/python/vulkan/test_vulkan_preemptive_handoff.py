"""Tests for tile-granularity preemptive CPU -> Vulkan GPU handoff."""

import ctypes
import math
import threading
import time

import pytest
import torch

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.handoff import (
    compile_preemptive_tile_handoff,
    inspect_kernel_grid,
    make_cpu_preemptible_prim_func,
    make_vulkan_offset_prim_func,
)
import tilelang.language as T
import tilelang.testing


def _has_vulkan_codegen() -> bool:
    return tvm.get_global_func("target.build.vulkan", allow_missing=True) is not None


requires_vulkan_codegen = pytest.mark.skipif(
    not _has_vulkan_codegen(),
    reason="Requires TVM Vulkan codegen support (`target.build.vulkan`)",
)

_ADRENO_750_TARGET = {
    "kind": "vulkan",
    "keys": ["adreno", "vulkan", "gpu"],
    "device": "adreno",
    "supports_float16": True,
    "supports_float32": True,
    "supports_int32": True,
    # Real Adreno 750 devices expose shaderInt64 (see run_adreno_rpc_elemwise_add.py / remote_device.json),
    # which dynamic-grid SPIR-V indexing uses when IndexLegalizer guards unbounded blockIdx arithmetic.
    "supports_int64": True,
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


def _lower_to_spirv(func, target=None) -> str:
    if target is None:
        target = determine_target("vulkan", return_object=True)
    with tvm.transform.PassContext(), target:
        artifact = tilelang.lower(func, target=target)
    src = artifact.kernel_source
    assert src and len(src) > 0
    return src


def _make_gemm_kernel(
    M: int,
    N: int,
    K: int,
    block_M: int = 64,
    block_N: int = 64,
    block_K: int = 32,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    threads: int = 128,
    explicit_out: bool = False,
):
    if explicit_out:

        @T.prim_func
        def gemm_explicit(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((K, N), dtype),
            C: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
                A_shared = T.alloc_shared((block_M, block_K), dtype)
                B_shared = T.alloc_shared((block_K, block_N), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_local)
                for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                    T.copy(B[ko * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[by * block_M, bx * block_N])

        return gemm_explicit

    @T.prim_func
    def gemm_returned(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype)):
        C = T.empty((M, N), dtype)
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])
        return C

    return gemm_returned


def _make_vadd_1d_kernel(N: int = 256, block_N: int = 64, threads: int = 64):
    @T.prim_func
    def vadd(A: T.Tensor((N,), "float32"), B: T.Tensor((N,), "float32")):
        C = T.empty((N,), "float32")
        with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bx:
            for i in T.Parallel(block_N):
                C[bx * block_N + i] = A[bx * block_N + i] + B[bx * block_N + i]
        return C

    return vadd


def test_cpu_volatile_scope_codegen():
    gemm = _make_gemm_kernel(256, 256, 256, dtype="float16", accum_dtype="float32")
    cpu_func = make_cpu_preemptible_prim_func(gemm)
    cpu_kernel = tilelang.compile(cpu_func, out_idx=None, target="c", execution_backend="cython")
    src = cpu_kernel.get_kernel_source()

    assert "while (1)" in src
    assert "(volatile int32_t*)preempt_flag" in src
    assert "(volatile int32_t*)completed_tile" in src
    assert "condval" not in src


@requires_vulkan_codegen
def test_handoff_ir_transforms_spirv_codegen():
    gemm = _make_gemm_kernel(256, 256, 256, dtype="float16", accum_dtype="float32")
    gemm_info = inspect_kernel_grid(gemm)
    assert gemm_info.axes == ("blockIdx.x", "blockIdx.y")
    assert gemm_info.grid_extents == (4, 4)
    assert gemm_info.total_tiles == 16
    assert gemm_info.out_indices == (2,)
    assert len(gemm_info.output_specs) == 1
    assert gemm_info.output_specs[0].mode == "row_major_2d"
    assert gemm_info.output_specs[0].tile_m == 64
    assert gemm_info.output_specs[0].tile_n == 64

    vadd = _make_vadd_1d_kernel(256, block_N=64, threads=64)
    vadd_info = inspect_kernel_grid(vadd)
    assert vadd_info.axes == ("blockIdx.x",)
    assert vadd_info.grid_extents == (4,)
    assert vadd_info.total_tiles == 4
    assert vadd_info.output_specs[0].mode == "linear_1d"
    assert vadd_info.output_specs[0].tile_n == 64

    adreno_target = tilelang.tvm.target.Target(_ADRENO_750_TARGET)
    vk_gemm_src = _lower_to_spirv(make_vulkan_offset_prim_func(gemm), target=adreno_target)
    vk_vadd_src = _lower_to_spirv(make_vulkan_offset_prim_func(vadd), target=adreno_target)
    assert "PushConstant" in vk_gemm_src
    assert "PushConstant" in vk_vadd_src


@tilelang.testing.requires_vulkan
@pytest.mark.parametrize(
    "dtype,accum_dtype,block_k,tol",
    [
        ("float32", "float32", 16, 1e-4),
        ("float16", "float32", 32, 1e-2),
        ("float16", "float16", 32, 2e-2),
    ],
)
def test_preemptive_handoff_gemm_all_split_points(dtype, accum_dtype, block_k, tol):
    M = N = K = 256
    torch_dtype = getattr(torch, dtype)
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch_dtype)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch_dtype)
    ref = (A.float() @ B.float()).to(torch_dtype)

    # Exercise both returned T.empty() kernels and explicit-output PrimFuncs.
    explicit_out = dtype == "float16" and accum_dtype == "float16"
    gemm = _make_gemm_kernel(M, N, K, block_K=block_k, dtype=dtype, accum_dtype=accum_dtype, explicit_out=explicit_out)
    executor = compile_preemptive_tile_handoff(gemm, out_idx=[2] if explicit_out else None)

    splits = [0, 1, 3, 4, 7, 8, 13, 15, 16]
    for use_prestaged in (False, True):
        if use_prestaged:
            executor.prestage(A, B)

        # Seed Vulkan output buffer with negative sentinels on prestaged path via split=0/dirty fill
        # when persistent buffer exists so partial copyback is proven never to touch CPU tiles.
        if use_prestaged:
            dirty = torch.full((M, N), -99.0, dtype=torch_dtype)
            vk_c = executor._vk_tensors[2]
            tvm.runtime._ffi_api.TVMTensorCopyFromBytes(vk_c, ctypes.c_void_p(dirty.data_ptr()), dirty.numel() * dirty.element_size())
            executor.vulkan_device.sync()

        for k in splits:
            if explicit_out:
                C_out = torch.full((M, N), -77.0, dtype=torch_dtype)
                res = executor.run(A, B, C_out, tile_split=k, use_prestaged=use_prestaged)
                assert res.output is C_out
            else:
                res = executor.run(A, B, tile_split=k, use_prestaged=use_prestaged)

            assert res.total_tiles == 16
            assert res.cpu_tiles == k
            assert res.gpu_tiles == 16 - k
            assert res.preempted is (k < 16)
            torch.testing.assert_close(res.output.float(), ref.float(), rtol=tol, atol=tol)

    # Also test 1D T.Parallel elementwise handoff across every split point.
    vadd = _make_vadd_1d_kernel(256, block_N=64, threads=64)
    vadd_exec = compile_preemptive_tile_handoff(vadd)
    x = torch.arange(256, dtype=torch.float32) * 0.25
    y = torch.arange(256, dtype=torch.float32) * -0.5
    vadd_ref = x + y
    vadd_exec.prestage(x, y)
    for use_prestaged in (False, True):
        for k in range(5):
            res_1d = vadd_exec.run(x, y, tile_split=k, use_prestaged=use_prestaged)
            assert res_1d.cpu_tiles == k
            assert res_1d.gpu_tiles == 4 - k
            torch.testing.assert_close(res_1d.output, vadd_ref, rtol=1e-6, atol=1e-6)


@tilelang.testing.requires_vulkan
def test_live_async_thread_preemption():
    M = N = K = 1024
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_K=32, dtype="float16", accum_dtype="float32")
    executor = compile_preemptive_tile_handoff(gemm)
    executor.prestage(A, B)

    # Warm up both backends cleanly on tile_split=1 so JIT/pipeline init doesn't skew timer test.
    warmup = executor.run(A, B, tile_split=1, use_prestaged=True)
    torch.testing.assert_close(warmup.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 1. Built-in preempt_after_ms timer interrupts CPU cleanly mid-flight.
    timer_res = executor.run(A, B, preempt_after_ms=10.0, use_prestaged=True)
    assert 0 < timer_res.cpu_tiles < timer_res.total_tiles
    assert timer_res.cpu_tiles + timer_res.gpu_tiles == timer_res.total_tiles
    assert timer_res.preempted is True
    torch.testing.assert_close(timer_res.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 2. External preempt_flag toggled by a background Python thread.
    ext_flag = torch.zeros((1,), dtype=torch.int32)

    def _flip_flag():
        time.sleep(0.01)
        ext_flag[0] = 1

    worker = threading.Thread(target=_flip_flag, daemon=True)
    worker.start()
    try:
        ext_res = executor.run(A, B, preempt_flag=ext_flag, use_prestaged=True)
    finally:
        worker.join(timeout=5.0)

    assert int(ext_flag[0].item()) == 1
    assert 0 < ext_res.cpu_tiles < ext_res.total_tiles
    assert ext_res.cpu_tiles + ext_res.gpu_tiles == ext_res.total_tiles
    assert ext_res.preempted is True
    torch.testing.assert_close(ext_res.output.float(), ref.float(), rtol=1e-2, atol=2e-2)


if __name__ == "__main__":
    tilelang.testing.main()
