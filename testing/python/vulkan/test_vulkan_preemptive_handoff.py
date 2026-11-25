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
    alloc_uma_tensor_pair,
    compile_preemptive_tile_handoff,
    inspect_kernel_grid,
    inspect_reduction_loop,
    make_cpu_kloop_preemptible_prim_func,
    make_cpu_preemptible_prim_func,
    make_vulkan_kloop_offset_prim_func,
    make_vulkan_offset_prim_func,
    query_vulkan_uma_support,
    sync_vulkan_uma,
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


@requires_vulkan_codegen
def test_kloop_handoff_ir_and_spirv_codegen():
    gemm = _make_gemm_kernel(64, 256, 1024, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    red_info = inspect_reduction_loop(gemm)
    assert red_info is not None
    assert red_info.num_k_steps == 32
    assert red_info.acc_shape == (64, 64)
    assert red_info.acc_dtype == "float32"
    assert red_info.acc_bytes == 64 * 64 * 4

    vadd = _make_vadd_1d_kernel(256, block_N=64, threads=64)
    assert inspect_reduction_loop(vadd) is None

    cpu_kloop_func = make_cpu_kloop_preemptible_prim_func(gemm)
    cpu_kernel = tilelang.compile(cpu_kloop_func, out_idx=None, target="c", execution_backend="cython")
    cpu_src = cpu_kernel.get_kernel_source()
    assert "while (1)" in cpu_src
    assert "(volatile int32_t*)preempt_flag" in cpu_src
    assert "(volatile int32_t*)completed_tile" in cpu_src
    assert "(volatile int32_t*)completed_k" in cpu_src

    adreno_target = tilelang.tvm.target.Target(_ADRENO_750_TARGET)
    vk_kloop_src = _lower_to_spirv(make_vulkan_kloop_offset_prim_func(gemm), target=adreno_target)
    assert "PushConstant" in vk_kloop_src


@tilelang.testing.requires_vulkan
def test_vulkan_uma_zero_copy_shared_buffers():
    uma_info = query_vulkan_uma_support(0)
    assert uma_info["available"] is True

    @T.prim_func
    def scale_add(A: T.Tensor((256,), "float32"), B: T.Tensor((256,), "float32")):
        with T.Kernel(4, threads=64) as bx:
            for i in T.Parallel(64):
                B[bx * 64 + i] = A[bx * 64 + i] * 2.5 + 1.0

    vk_kernel = tilelang.compile(scale_add, out_idx=None, target="vulkan", execution_backend="tvm_ffi")
    a_pair = alloc_uma_tensor_pair((256,), "float32", device_id=0)
    b_pair = alloc_uma_tensor_pair((256,), "float32", device_id=0)

    src = torch.arange(256, dtype=torch.float32) * 0.5 - 3.0
    a_pair.cpu_tensor.copy_(src)
    b_pair.cpu_tensor.fill_(-999.0)

    vk_kernel(a_pair.vk_tensor, b_pair.vk_tensor)
    sync_vulkan_uma(0)
    torch.testing.assert_close(b_pair.cpu_tensor, src * 2.5 + 1.0, rtol=1e-6, atol=1e-6)

    # Mutate in-place on CPU and verify second zero-copy dispatch observes the new values.
    src2 = src * -1.0 + 7.0
    a_pair.cpu_tensor.copy_(src2)
    vk_kernel(a_pair.vk_tensor, b_pair.vk_tensor)
    sync_vulkan_uma(0)
    torch.testing.assert_close(b_pair.cpu_tensor, src2 * 2.5 + 1.0, rtol=1e-6, atol=1e-6)


@tilelang.testing.requires_vulkan
@pytest.mark.parametrize(
    "dtype,accum_dtype,block_k,tol",
    [
        ("float16", "float32", 32, 1e-2),
        ("float16", "float16", 32, 2e-2),
        ("float32", "float32", 32, 1e-4),
    ],
)
def test_kloop_mid_tile_handoff_skinny_gemm(dtype, accum_dtype, block_k, tol):
    M, N, K = 64, 256, 1024
    torch_dtype = getattr(torch, dtype)
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch_dtype)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch_dtype)
    ref = (A.float() @ B.float()).to(torch_dtype)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=block_k, dtype=dtype, accum_dtype=accum_dtype)
    executor = compile_preemptive_tile_handoff(gemm, enable_kloop_handoff=True)
    assert executor.kloop_enabled is True

    splits = [(0, 0), (0, 1), (0, 17), (1, 0), (1, 15), (2, 31), (3, 19), (4, 0)]

    # Staging path (use_prestaged=True)
    executor.prestage(A, B)
    for ts, ks in splits:
        res = executor.run(A, B, tile_split=ts, k_split=ks, use_prestaged=True)
        assert res.total_tiles == 4
        assert res.total_k_steps == 32
        assert res.zero_copy_uma is False
        assert res.cpu_tiles == ts
        assert res.completed_k == ks
        assert res.gpu_tiles == 4 - ts
        assert res.preempted is (ts < 4 or ks > 0)
        torch.testing.assert_close(res.output.float(), ref.float(), rtol=tol, atol=tol)

    # UMA zero-copy path (use_uma=True)
    uma_args = executor.prepare_uma(A, B)
    for ts, ks in splits:
        uma_args[2].fill_(-77.0)
        res = executor.run(*uma_args, tile_split=ts, k_split=ks, use_uma=True)
        assert res.zero_copy_uma is True
        assert res.vk_upload_ms == 0.0
        assert res.vk_copyback_ms == 0.0
        assert res.cpu_tiles == ts
        assert res.completed_k == ks
        assert res.gpu_tiles == 4 - ts
        torch.testing.assert_close(res.output.float(), ref.float(), rtol=tol, atol=tol)


@tilelang.testing.requires_vulkan
def test_live_kloop_preemption_single_tile_gemm():
    M, N, K = 64, 64, 65536
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    executor = compile_preemptive_tile_handoff(gemm, enable_kloop_handoff=True)
    assert executor.grid_info.total_tiles == 1
    assert executor.reduction_info is not None
    assert executor.reduction_info.num_k_steps == 2048

    uma_args = executor.prepare_uma(A, B)
    warmup = executor.run(*uma_args, tile_split=0, k_split=16, use_uma=True)
    torch.testing.assert_close(warmup.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    res = executor.run(*uma_args, preempt_after_ms=2.0, use_uma=True)
    assert res.total_tiles == 1
    assert res.cpu_tiles == 0
    assert 0 < res.completed_k < 2048
    assert res.gpu_tiles == 1
    assert res.preempted is True
    assert res.zero_copy_uma is True
    assert res.vk_upload_ms == 0.0
    assert res.vk_copyback_ms == 0.0
    torch.testing.assert_close(res.output.float(), ref.float(), rtol=1e-2, atol=2e-2)


if __name__ == "__main__":
    tilelang.testing.main()
