"""Tests for tile-granularity preemptive CPU -> Vulkan GPU handoff."""

import ctypes
import importlib.util
import math
from pathlib import Path
import statistics
import threading
import time

import numpy as np
import pytest
import torch

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.handoff import (
    AdaptiveHandoffPolicy,
    HandoffCostModel,
    HandoffMonitorHandle,
    HandoffPipeline,
    HandoffRuntime,
    alloc_shared_uma_slots,
    alloc_uma_tensor_pair,
    apply_rope_reference,
    compile_preemptive_tile_handoff,
    concat_w4a16_weights,
    dequant_w4a16_reference,
    dequant_w8a16_reference,
    get_cpu_hardware_info,
    get_native_monitor_stats,
    has_native_handoff_monitor,
    has_native_handoff_pipeline,
    has_native_handoff_pool,
    inspect_kernel_grid,
    inspect_reduction_loop,
    make_cpu_kloop_preemptible_prim_func,
    make_cpu_preemptible_prim_func,
    make_decode_kv_attention_kernel,
    make_fused_qkv_rope_kv_append_kernel,
    make_fused_res_rmsnorm_kernel,
    make_fused_swiglu_kernel,
    make_rmsnorm_kernel,
    make_rope_kernel,
    make_split_kv_decode_attention_kernels,
    make_vulkan_kloop_multicore_prim_func,
    make_vulkan_kloop_offset_prim_func,
    make_vulkan_offset_prim_func,
    make_w4a16_gemm_kernel,
    make_w4a16_gemv_kernel,
    make_w8a16_gemm_kernel,
    make_w8a16_gemv_kernel,
    pack_w4a16_weights,
    pack_w8a16_weights,
    precompute_rope_tables,
    query_vulkan_uma_support,
    sync_vulkan_uma,
    warmup_native_handoff_monitor,
)
import tilelang.handoff.tile_handoff as tile_handoff_compat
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


def test_module_reexports_backwards_compatibility():
    expected = [
        "AdaptiveHandoffPolicy",
        "HandoffCostModel",
        "HandoffResult",
        "KernelGridInfo",
        "MonitorTelemetry",
        "OutputTileSpec",
        "PreemptiveTileHandoffExecutor",
        "ReductionLoopInfo",
        "compile_preemptive_tile_handoff",
        "has_native_handoff_monitor",
        "inspect_kernel_grid",
        "inspect_reduction_loop",
        "make_cpu_kloop_preemptible_prim_func",
        "make_cpu_preemptible_prim_func",
        "make_vulkan_kloop_offset_prim_func",
        "make_vulkan_offset_prim_func",
    ]
    import tilelang.handoff as handoff_pkg

    for name in expected:
        assert hasattr(tile_handoff_compat, name), f"Missing {name} on tilelang.handoff.tile_handoff"
        assert hasattr(handoff_pkg, name), f"Missing {name} on tilelang.handoff"
        assert getattr(tile_handoff_compat, name) is getattr(handoff_pkg, name)


@tilelang.testing.requires_vulkan
def test_kloop_live_progress_and_stride_codegen():
    M, N, K = 64, 256, 1024
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    cpu_stride_func = make_cpu_kloop_preemptible_prim_func(gemm, k_check_stride=4, progress_stride=4)
    cpu_kernel = tilelang.compile(cpu_stride_func, out_idx=None, target="c", execution_backend="cython")
    src = cpu_kernel.get_kernel_source()
    assert "(volatile int64_t*)progress_steps" in src
    assert "% 4" in src
    assert "condval" not in src

    executor = compile_preemptive_tile_handoff(
        gemm,
        enable_kloop_handoff=True,
        k_check_stride=4,
        progress_stride=4,
    )
    uma_args = executor.prepare_uma(A, B)
    for ts, ks in [(0, 0), (0, 5), (1, 13), (4, 0)]:
        res = executor.run(*uma_args, tile_split=ts, k_split=ks, use_uma=True)
        assert res.cpu_tiles == ts
        assert res.completed_k == ks
        assert res.gpu_tiles == 4 - ts
        torch.testing.assert_close(res.output.float(), ref.float(), rtol=1e-2, atol=2e-2)


def test_native_handoff_monitor_deadline_and_early_stop():
    assert has_native_handoff_monitor() is True

    flag = torch.zeros((1,), dtype=torch.int32, device="cpu")
    deadline_policy = AdaptiveHandoffPolicy(mode="deadline", deadline_ms=3.0, use_native_monitor=True)
    handle = HandoffMonitorHandle(
        flag_tensor=flag,
        progress_tensor=None,
        gpu_busy_flag=None,
        policy=deadline_policy,
        cost_model=None,
        total_steps=100,
        progress_stride=1,
    )
    t0 = time.perf_counter()
    while int(flag[0].item()) == 0 and (time.perf_counter() - t0) < 0.1:
        time.sleep(0.0005)
    tel = handle.stop()
    assert int(flag[0].item()) == 1
    assert tel.triggered is True
    assert tel.trigger_reason == "deadline"
    assert 1.0 <= tel.trigger_time_ms <= 20.0

    flag2 = torch.zeros((1,), dtype=torch.int32, device="cpu")
    long_policy = AdaptiveHandoffPolicy(mode="deadline", deadline_ms=500.0, use_native_monitor=True)
    handle2 = HandoffMonitorHandle(
        flag_tensor=flag2,
        progress_tensor=None,
        gpu_busy_flag=None,
        policy=long_policy,
        cost_model=None,
        total_steps=100,
        progress_stride=1,
    )
    time.sleep(0.002)
    stop_t0 = time.perf_counter()
    tel2 = handle2.stop()
    stop_ms = (time.perf_counter() - stop_t0) * 1000.0
    assert stop_ms < 25.0
    assert int(flag2[0].item()) == 0
    assert tel2.triggered is False


@tilelang.testing.requires_vulkan
def test_adaptive_cost_model_and_guards():
    M, N, K = 64, 256, 1024
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    executor = compile_preemptive_tile_handoff(gemm, enable_kloop_handoff=True)
    uma_args = executor.prepare_uma(A, B)

    model_uma = executor.calibrate(*uma_args, use_uma=True)
    assert model_uma.mode == "uma"
    assert model_uma.total_steps == 128
    assert model_uma.cpu_base_ms > 0.0
    assert model_uma.vk_fixed_ms >= 0.0
    assert model_uma.vk_full_ms > 0.0
    assert executor.get_cost_model("uma") is model_uma

    obs_model = HandoffCostModel(total_steps=128, cpu_base_ms=5.0, vk_fixed_ms=0.3, vk_full_ms=2.0, mode="uma")
    obs_model.update_gpu_observation(0.5, obs_model.vk_fixed_ms + 2.0 * obs_model.vk_full_ms * 0.5)
    assert obs_model.num_gpu_observations == 1
    assert obs_model.gpu_slowdown_ema > 1.0

    # Unit profitability checks
    synth = HandoffCostModel(total_steps=100, cpu_base_ms=20.0, vk_fixed_ms=1.0, vk_full_ms=3.0, mode="uma")
    assert synth.is_handoff_profitable(80, min_savings_ms=0.5, min_remaining_fraction=0.02) is True
    assert synth.is_handoff_profitable(1, min_savings_ms=0.5, min_remaining_fraction=0.02) is False
    assert synth.is_handoff_profitable(10, observed_rate=10.0, min_savings_ms=0.5, min_remaining_fraction=0.02) is False

    # Small-op pre-launch bypass
    small_model = HandoffCostModel(total_steps=128, cpu_base_ms=0.3, vk_fixed_ms=1.5, vk_full_ms=0.5, mode="uma")
    res_small = executor.run(
        *uma_args,
        use_uma=True,
        policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=0.2, min_cpu_ms_for_handoff=1.0),
        cost_model=small_model,
    )
    assert res_small.preempted is False
    assert res_small.trigger_reason == "bypass_small_op"
    assert res_small.monitor_polls == 0
    torch.testing.assert_close(res_small.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # Static gpu_busy bypass
    res_busy = executor.run(
        *uma_args,
        use_uma=True,
        policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=0.1),
        cost_model=model_uma,
        gpu_busy=True,
    )
    assert res_busy.preempted is False
    assert res_busy.trigger_reason == "bypass_gpu_busy"
    assert res_busy.monitor_polls == 0
    torch.testing.assert_close(res_busy.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # Live gpu_busy_flag suppression inside native monitor
    M2, N2, K2 = 64, 64, 32768
    A2 = (torch.randn((M2, K2), dtype=torch.float32) * (1.0 / math.sqrt(K2))).to(torch.float16)
    B2 = (torch.randn((K2, N2), dtype=torch.float32) * (1.0 / math.sqrt(K2))).to(torch.float16)
    ref2 = (A2.float() @ B2.float()).to(torch.float16)
    deep_gemm = _make_gemm_kernel(M2, N2, K2, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    deep_exec = compile_preemptive_tile_handoff(deep_gemm, enable_kloop_handoff=True)
    deep_uma = deep_exec.prepare_uma(A2, B2)
    deep_model = deep_exec.calibrate(*deep_uma, use_uma=True)
    busy_flag = torch.ones((1,), dtype=torch.int32, device="cpu")
    res_suppressed = deep_exec.run(
        *deep_uma,
        use_uma=True,
        policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=1.5, warmup_observe_ms=0.5, poll_interval_ms=0.5),
        cost_model=deep_model,
        gpu_busy_flag=busy_flag,
    )
    assert res_suppressed.preempted is False
    assert res_suppressed.trigger_reason == "suppressed_gpu_busy"
    assert res_suppressed.monitor_polls >= 1
    torch.testing.assert_close(res_suppressed.output.float(), ref2.float(), rtol=1e-2, atol=2e-2)


@tilelang.testing.requires_vulkan
def test_adaptive_policies_skinny_gemm_end_to_end():
    M, N, K = 64, 64, 65536
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    executor = compile_preemptive_tile_handoff(
        gemm,
        enable_kloop_handoff=True,
        k_check_stride=2,
        progress_stride=2,
    )
    uma_args = executor.prepare_uma(A, B)
    real_model = executor.calibrate(*uma_args, use_uma=True)

    # 1. Healthy uncontended CPU with slowdown policy -> completes on CPU without preemption
    res_clean = executor.run(
        *uma_args,
        use_uma=True,
        policy=AdaptiveHandoffPolicy(
            mode="slowdown",
            slowdown_threshold=1.6,
            consecutive_slow_polls=3,
            stall_threshold_ms=5.0,
            warmup_observe_ms=1.0,
            poll_interval_ms=0.5,
        ),
        cost_model=real_model,
    )
    assert res_clean.preempted is False
    assert res_clean.cpu_tiles == 1
    assert res_clean.gpu_tiles == 0
    assert res_clean.trigger_reason == "none"
    torch.testing.assert_close(res_clean.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 2. Tight SLA policy -> native monitor fires mid-K-loop and GPU finishes via UMA
    res_sla = executor.run(
        *uma_args,
        use_uma=True,
        policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=3.0, warmup_observe_ms=0.5, poll_interval_ms=0.5),
        cost_model=real_model,
    )
    assert res_sla.preempted is True
    assert res_sla.trigger_reason == "sla_violation"
    assert res_sla.cpu_tiles == 0
    assert 0 < res_sla.completed_k < 2048
    assert res_sla.vk_upload_ms == 0.0
    assert res_sla.vk_copyback_ms == 0.0
    torch.testing.assert_close(res_sla.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 3. Simulated slowdown (baseline calibrated 4x faster than actual execution)
    fast_baseline_model = HandoffCostModel(
        total_steps=real_model.total_steps,
        cpu_base_ms=max(0.5, real_model.cpu_base_ms / 4.0),
        vk_fixed_ms=real_model.vk_fixed_ms,
        vk_full_ms=real_model.vk_full_ms,
        mode="uma",
    )
    res_slow = executor.run(
        *uma_args,
        use_uma=True,
        policy=AdaptiveHandoffPolicy(
            mode="slowdown",
            slowdown_threshold=1.5,
            consecutive_slow_polls=2,
            warmup_observe_ms=0.5,
            poll_interval_ms=0.5,
        ),
        cost_model=fast_baseline_model,
    )
    assert res_slow.preempted is True
    assert res_slow.trigger_reason in ("slowdown", "stall")
    assert 0 < res_slow.completed_k < 2048
    torch.testing.assert_close(res_slow.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 4. Break-even guard suppresses handoff when Vulkan cost exceeds remaining CPU work
    slow_vk_model = HandoffCostModel(
        total_steps=real_model.total_steps,
        cpu_base_ms=real_model.cpu_base_ms,
        vk_fixed_ms=200.0,
        vk_full_ms=100.0,
        mode="uma",
    )
    res_guard = executor.run(
        *uma_args,
        use_uma=True,
        policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=1.0, warmup_observe_ms=0.5, poll_interval_ms=0.5),
        cost_model=slow_vk_model,
    )
    assert res_guard.preempted is False
    assert res_guard.trigger_reason == "suppressed_break_even"
    torch.testing.assert_close(res_guard.output.float(), ref.float(), rtol=1e-2, atol=2e-2)


def test_native_handoff_pool_and_hw_info():
    assert has_native_handoff_pool()
    hw = get_cpu_hardware_info()
    assert hw["p_cores"] >= 1
    assert hw["logical_cpus"] >= hw["p_cores"]
    ptr_fn = tvm.ffi.get_global_func("tl.handoff.get_parallel_for_ptr")
    assert int(ptr_fn()) != 0


@tilelang.testing.requires_vulkan
def test_multicore_outer_tile_gemm_preemptive_handoff():
    M, N, K = 512, 512, 512
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    executor = compile_preemptive_tile_handoff(gemm, num_cpu_threads=4)
    assert executor.num_cpu_threads == 4

    # 1. Full multi-core CPU completion
    res_full = executor.run(A, B)
    assert res_full.cpu_tiles == 64
    assert res_full.gpu_tiles == 0
    assert res_full.preempted is False
    assert res_full.num_cpu_threads == 4
    torch.testing.assert_close(res_full.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 2. Deterministic split (Staging and UMA)
    res_st = executor.run(A, B, tile_split=23)
    assert res_st.cpu_tiles == 23
    assert res_st.gpu_tiles == 41
    assert res_st.preempted is True
    torch.testing.assert_close(res_st.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    uma_args = executor.prepare_uma(A, B)
    res_uma = executor.run(*uma_args, tile_split=23, use_uma=True)
    assert res_uma.cpu_tiles == 23
    assert res_uma.gpu_tiles == 41
    assert res_uma.zero_copy_uma is True
    torch.testing.assert_close(res_uma.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 3. Runtime thread override
    res_2t = executor.run(A, B, tile_split=16, num_cpu_threads=2)
    assert res_2t.num_cpu_threads == 2
    assert res_2t.cpu_tiles == 16
    assert res_2t.gpu_tiles == 48
    torch.testing.assert_close(res_2t.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 4. Live preemption on a larger workload (hole-free drain across Staging and UMA)
    M2, N2, K2 = 1024, 1024, 1024
    scale2 = 1.0 / math.sqrt(K2)
    A2 = (torch.randn((M2, K2), dtype=torch.float32) * scale2).to(torch.float16)
    B2 = (torch.randn((K2, N2), dtype=torch.float32) * scale2).to(torch.float16)
    ref2 = (A2.float() @ B2.float()).to(torch.float16)

    gemm2 = _make_gemm_kernel(M2, N2, K2, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    ex2 = compile_preemptive_tile_handoff(gemm2, num_cpu_threads=4)
    res_live_st = ex2.run(A2, B2, preempt_after_ms=1.5)
    assert res_live_st.cpu_tiles + res_live_st.gpu_tiles == 256
    assert res_live_st.preempted is True
    torch.testing.assert_close(res_live_st.output.float(), ref2.float(), rtol=1e-2, atol=2e-2)

    uma2 = ex2.prepare_uma(A2, B2)
    res_live_uma = ex2.run(*uma2, preempt_after_ms=1.5, use_uma=True)
    assert res_live_uma.cpu_tiles + res_live_uma.gpu_tiles == 256
    assert res_live_uma.preempted is True
    torch.testing.assert_close(res_live_uma.output.float(), ref2.float(), rtol=1e-2, atol=2e-2)


@tilelang.testing.requires_vulkan
def test_multicore_kloop_mid_tile_handoff_uma_and_staging():
    M, N, K = 128, 256, 16384
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    executor = compile_preemptive_tile_handoff(
        gemm,
        enable_kloop_handoff=True,
        num_cpu_threads=4,
        k_check_stride=8,
        progress_stride=8,
    )
    assert executor.num_cpu_threads == 4

    # 1. Full multi-core CPU completion
    res_full = executor.run(A, B)
    assert res_full.cpu_tiles == 8
    assert res_full.gpu_tiles == 0
    assert res_full.partial_tiles_resumed == 0
    assert res_full.preempted is False
    torch.testing.assert_close(res_full.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 2. Deterministic single-tile mid-K split (Staging and UMA)
    res_det_st = executor.run(A, B, tile_split=1, k_split=100)
    assert res_det_st.cpu_tiles == 1
    assert res_det_st.completed_k == 100
    assert res_det_st.partial_tiles_resumed == 1
    assert res_det_st.gpu_tiles == 7
    assert res_det_st.preempted is True
    torch.testing.assert_close(res_det_st.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    uma_args = executor.prepare_uma(A, B)
    res_det_uma = executor.run(*uma_args, tile_split=1, k_split=100, use_uma=True)
    assert res_det_uma.cpu_tiles == 1
    assert res_det_uma.completed_k == 100
    assert res_det_uma.partial_tiles_resumed == 1
    assert res_det_uma.gpu_tiles == 7
    assert res_det_uma.preempted is True
    torch.testing.assert_close(res_det_uma.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 3. Live multi-slot mid-K preemption (Staging scattered copyback + UMA)
    res_live_st = executor.run(A, B, preempt_after_ms=1.5)
    assert res_live_st.cpu_tiles + res_live_st.gpu_tiles == 8
    assert res_live_st.preempted is True
    assert res_live_st.partial_tiles_resumed >= 1
    torch.testing.assert_close(res_live_st.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    res_live_uma = executor.run(*uma_args, preempt_after_ms=1.5, use_uma=True)
    assert res_live_uma.cpu_tiles + res_live_uma.gpu_tiles == 8
    assert res_live_uma.preempted is True
    assert res_live_uma.partial_tiles_resumed >= 1
    torch.testing.assert_close(res_live_uma.output.float(), ref.float(), rtol=1e-2, atol=2e-2)


@tilelang.testing.requires_vulkan
def test_multicore_adaptive_scheduler_integration():
    M, N, K = 128, 256, 16384
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    executor = compile_preemptive_tile_handoff(
        gemm,
        enable_kloop_handoff=True,
        num_cpu_threads=4,
        k_check_stride=8,
        progress_stride=8,
    )
    uma_args = executor.prepare_uma(A, B)

    # Warm once so DVFS / page faults do not skew 1-core vs 4-core calibration.
    executor.run(*uma_args, use_uma=True)
    model_1t = executor.calibrate(*uma_args, use_uma=True, num_cpu_threads=1)
    model_4t = executor.calibrate(*uma_args, use_uma=True, num_cpu_threads=4)
    assert executor.get_cost_model("uma", num_cpu_threads=4) is model_4t
    assert model_4t.cpu_base_ms < model_1t.cpu_base_ms

    res_clean = executor.run(
        *uma_args,
        use_uma=True,
        policy=AdaptiveHandoffPolicy(
            mode="slowdown",
            slowdown_threshold=1.8,
            consecutive_slow_polls=3,
            stall_threshold_ms=5.0,
            warmup_observe_ms=1.0,
            poll_interval_ms=0.5,
        ),
        cost_model=model_4t,
    )
    assert res_clean.preempted is False
    assert res_clean.num_cpu_threads == 4
    assert res_clean.cpu_tiles == 8
    torch.testing.assert_close(res_clean.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    res_sla = executor.run(
        *uma_args,
        use_uma=True,
        policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=2.0, warmup_observe_ms=0.5, poll_interval_ms=0.5),
        cost_model=model_4t,
    )
    assert res_sla.preempted is True
    assert res_sla.trigger_reason == "sla_violation"
    assert res_sla.num_cpu_threads == 4
    torch.testing.assert_close(res_sla.output.float(), ref.float(), rtol=1e-2, atol=2e-2)


@tilelang.testing.requires_vulkan
def test_multicore_auto_threads_and_validation():
    M, N, K = 64, 256, 256
    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    ex_auto = compile_preemptive_tile_handoff(gemm, num_cpu_threads="auto")
    assert 1 <= ex_auto.num_cpu_threads <= 4

    ex_clamped = compile_preemptive_tile_handoff(gemm, num_cpu_threads=16)
    assert ex_clamped.num_cpu_threads == 4

    with pytest.raises(ValueError, match="num_cpu_threads"):
        compile_preemptive_tile_handoff(gemm, num_cpu_threads=0)
    with pytest.raises(ValueError, match="cython"):
        compile_preemptive_tile_handoff(gemm, cpu_execution_backend="tvm_ffi", num_cpu_threads=4)

    A = torch.zeros((M, K), dtype=torch.float16)
    B = torch.zeros((K, N), dtype=torch.float16)
    with pytest.raises(ValueError, match="num_cpu_threads"):
        ex_clamped.run(A, B, num_cpu_threads=5)


def test_native_monitor_high_precision_deadline():
    assert has_native_handoff_monitor()
    flag = torch.zeros((1,), dtype=torch.int32, device="cpu")
    for deadline in (1.0, 2.0, 5.0):
        errs = []
        for _ in range(5):
            flag[0] = 0
            handle = HandoffMonitorHandle(
                flag_tensor=flag,
                progress_tensor=None,
                gpu_busy_flag=None,
                policy=AdaptiveHandoffPolicy(mode="deadline", deadline_ms=deadline, use_native_monitor=True),
                cost_model=None,
                total_steps=1,
                progress_stride=1,
            )
            while int(flag[0].item()) == 0:
                pass
            tel = handle.stop()
            assert tel.triggered is True
            assert tel.trigger_reason == "deadline"
            errs.append(tel.trigger_time_ms - deadline)
        assert 0.0 <= statistics.median(errs) < 0.25


@tilelang.testing.requires_vulkan
def test_vulkan_zero_work_warmup_untouched_output():
    M, N, K = 256, 256, 256
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    ex_outer = compile_preemptive_tile_handoff(gemm, num_cpu_threads=4)
    uma_args = ex_outer.prepare_uma(A, B, warmup_vulkan=False)
    assert ex_outer._vulkan_warmed_up is False
    uma_args[2].fill_(42.0)

    warmup_ms = ex_outer.warmup_vulkan(use_uma=True, force=True)
    assert warmup_ms >= 0.0
    assert ex_outer._vulkan_warmed_up is True
    assert bool((uma_args[2] == 42.0).all().item()) is True

    res = ex_outer.run(*uma_args, tile_split=4, use_uma=True)
    torch.testing.assert_close(res.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # Also verify 0-work warmup on multi-core K-loop kernel and default prepare_uma warmup.
    Mk, Nk, Kk = 128, 256, 4096
    scale_k = 1.0 / math.sqrt(Kk)
    Ak = (torch.randn((Mk, Kk), dtype=torch.float32) * scale_k).to(torch.float16)
    Bk = (torch.randn((Kk, Nk), dtype=torch.float32) * scale_k).to(torch.float16)
    ref_k = (Ak.float() @ Bk.float()).to(torch.float16)
    gk = _make_gemm_kernel(Mk, Nk, Kk, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    ex_k = compile_preemptive_tile_handoff(gk, enable_kloop_handoff=True, num_cpu_threads=4, k_check_stride=8, progress_stride=8)
    uma_k = ex_k.prepare_uma(Ak, Bk)
    assert ex_k._vulkan_warmed_up is True
    uma_k[2].fill_(17.0)
    ex_k.warmup_vulkan(use_uma=True, force=True)
    assert bool((uma_k[2] == 17.0).all().item()) is True
    res_k = ex_k.run(*uma_k, tile_split=1, k_split=32, use_uma=True)
    torch.testing.assert_close(res_k.output.float(), ref_k.float(), rtol=1e-2, atol=2e-2)


@tilelang.testing.requires_vulkan
def test_gil_free_overlapped_outer_tile_handoff_uma_and_staging():
    M, N, K = 1024, 1024, 1024
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    executor = compile_preemptive_tile_handoff(gemm, num_cpu_threads=4)
    uma_args = executor.prepare_uma(A, B)

    # 1. UMA overlapped vs sequential
    res_uma_ovl = executor.run(*uma_args, preempt_after_ms=1.5, use_uma=True, overlap_gpu=True)
    assert res_uma_ovl.preempted is True
    assert res_uma_ovl.overlapped_gpu is True
    assert res_uma_ovl.cpu_tiles + res_uma_ovl.gpu_tiles == 256
    torch.testing.assert_close(res_uma_ovl.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    res_uma_seq = executor.run(*uma_args, preempt_after_ms=1.5, use_uma=True, overlap_gpu=False)
    assert res_uma_seq.preempted is True
    assert res_uma_seq.overlapped_gpu is False
    assert res_uma_seq.cpu_tiles + res_uma_seq.gpu_tiles == 256
    torch.testing.assert_close(res_uma_seq.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 2. Staging (on-demand upload + GPU launch overlapped) and Prestaged
    res_st_ovl = executor.run(A, B, preempt_after_ms=1.5, overlap_gpu=True)
    assert res_st_ovl.preempted is True
    assert res_st_ovl.overlapped_gpu is True
    assert res_st_ovl.cpu_tiles + res_st_ovl.gpu_tiles == 256
    torch.testing.assert_close(res_st_ovl.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    executor.prestage(A, B)
    res_pre_ovl = executor.run(A, B, preempt_after_ms=1.5, use_prestaged=True, overlap_gpu=True)
    assert res_pre_ovl.preempted is True
    assert res_pre_ovl.overlapped_gpu is True
    assert res_pre_ovl.vk_upload_ms == 0.0
    assert res_pre_ovl.cpu_tiles + res_pre_ovl.gpu_tiles == 256
    torch.testing.assert_close(res_pre_ovl.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 3. GIL-free overlapped handoff under active Python GIL saturation
    stop_gil = threading.Event()

    def _gil_hog():
        acc = 0
        while not stop_gil.is_set():
            acc = (acc + sum(range(20000))) & 0xFFFF

    hog_thread = threading.Thread(target=_gil_hog, daemon=True)
    hog_thread.start()
    try:
        res_gil = executor.run(*uma_args, preempt_after_ms=1.5, use_uma=True, overlap_gpu=True)
        assert res_gil.preempted is True
        assert res_gil.overlapped_gpu is True
        assert res_gil.cpu_tiles + res_gil.gpu_tiles == 256
        torch.testing.assert_close(res_gil.output.float(), ref.float(), rtol=1e-2, atol=2e-2)
    finally:
        stop_gil.set()
        hog_thread.join(timeout=2.0)

    # 4. Fast completion before deadline -> monitor cancelled cleanly, no GPU overlap
    Mf, Nf, Kf = 256, 256, 256
    Af = torch.randn((Mf, Kf), dtype=torch.float16) * (1.0 / math.sqrt(Kf))
    Bf = torch.randn((Kf, Nf), dtype=torch.float16) * (1.0 / math.sqrt(Kf))
    ref_f = (Af.float() @ Bf.float()).to(torch.float16)
    gf = _make_gemm_kernel(Mf, Nf, Kf, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    ex_fast = compile_preemptive_tile_handoff(gf, num_cpu_threads=4)
    uma_f = ex_fast.prepare_uma(Af, Bf)
    res_fast = ex_fast.run(*uma_f, preempt_after_ms=50.0, use_uma=True, overlap_gpu=True)
    assert res_fast.preempted is False
    assert res_fast.overlapped_gpu is False
    assert res_fast.cpu_tiles == 16
    torch.testing.assert_close(res_fast.output.float(), ref_f.float(), rtol=1e-2, atol=2e-2)


@tilelang.testing.requires_vulkan
def test_gil_free_kloop_staging_preupload_overlap():
    M, N, K = 128, 256, 16384
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    executor = compile_preemptive_tile_handoff(
        gemm,
        enable_kloop_handoff=True,
        num_cpu_threads=4,
        k_check_stride=8,
        progress_stride=8,
    )
    res = executor.run(A, B, preempt_after_ms=1.5, use_uma=False, use_prestaged=False, overlap_gpu=True)
    assert res.preempted is True
    assert res.overlapped_gpu is True
    assert res.partial_tiles_resumed >= 1
    assert res.cpu_tiles + res.gpu_tiles == 8
    torch.testing.assert_close(res.output.float(), ref.float(), rtol=1e-2, atol=2e-2)


def _make_flash_attention_kernel(
    B: int,
    H: int,
    Sq: int,
    Skv: int,
    D: int,
    *,
    block_M: int = 32,
    block_N: int = 32,
    dtype: str = "float32",
    is_causal: bool = False,
    threads: int = 64,
):
    scale = (1.0 / D) ** 0.5 * 1.44269504

    @T.prim_func
    def flashattn(
        Q: T.Tensor((B, H, Sq, D), dtype),
        K: T.Tensor((B, H, Skv, D), dtype),
        V: T.Tensor((B, H, Skv, D), dtype),
    ):
        O = T.empty((B, H, Sq, D), dtype)
        with T.Kernel(T.ceildiv(Sq, block_M), H, B, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared((block_M, D), dtype)
            K_shared = T.alloc_shared((block_N, D), dtype)
            V_shared = T.alloc_shared((block_N, D), dtype)
            P_shared = T.alloc_shared((block_M, block_N), dtype)
            acc_s = T.alloc_fragment((block_M, block_N), "float32")
            acc_o = T.alloc_fragment((block_M, D), "float32")
            scores_max = T.alloc_fragment((block_M,), "float32")
            scores_max_prev = T.alloc_fragment((block_M,), "float32")
            scores_scale = T.alloc_fragment((block_M,), "float32")
            scores_sum = T.alloc_fragment((block_M,), "float32")
            logsum = T.alloc_fragment((block_M,), "float32")

            T.copy(Q[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_shared)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity("float32"))

            for k in T.Pipelined(T.ceildiv(Skv, block_N), num_stages=0):
                T.copy(K[bz, by, k * block_N : (k + 1) * block_N, :], K_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True)
                if is_causal:
                    for i, j in T.Parallel(block_M, block_N):
                        q_idx = bx * block_M + i + (Skv - Sq)
                        k_idx = k * block_N + j
                        acc_s[i, j] = T.if_then_else(q_idx >= k_idx, acc_s[i, j], -1e9)

                T.copy(scores_max, scores_max_prev)
                T.fill(scores_max, -T.infinity("float32"))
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

                T.copy(acc_s, P_shared)
                T.copy(V[bz, by, k * block_N : (k + 1) * block_N, :], V_shared)
                T.gemm(P_shared, V_shared, acc_o)

            for i, j in T.Parallel(block_M, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O[bz, by, bx * block_M : (bx + 1) * block_M, :])
        return O

    return flashattn


def _make_rmsnorm_kernel(M: int, D: int, block_M: int = 16, threads: int = 64):
    @T.prim_func
    def rmsnorm(X: T.Tensor((M, D), "float32"), W: T.Tensor((D,), "float32")):
        Y = T.empty((M, D), "float32")
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as (bx,):
            x_frag = T.alloc_fragment((block_M, D), "float32")
            sq_frag = T.alloc_fragment((block_M, D), "float32")
            sum_frag = T.alloc_fragment((block_M,), "float32")
            w_shared = T.alloc_shared((D,), "float32")
            T.copy(X[bx * block_M : (bx + 1) * block_M, :], x_frag)
            T.copy(W, w_shared)
            for i, j in T.Parallel(block_M, D):
                sq_frag[i, j] = x_frag[i, j] * x_frag[i, j]
            T.reduce_sum(sq_frag, sum_frag, dim=1)
            for i, j in T.Parallel(block_M, D):
                x_frag[i, j] = x_frag[i, j] * T.rsqrt(sum_frag[i] / float(D) + 1e-6) * w_shared[j]
            T.copy(x_frag, Y[bx * block_M : (bx + 1) * block_M, :])
        return Y

    return rmsnorm


def _make_swiglu_kernel(M: int, D: int, block_M: int = 16, threads: int = 64):
    @T.prim_func
    def swiglu(Gate: T.Tensor((M, D), "float32"), Up: T.Tensor((M, D), "float32")):
        Out = T.empty((M, D), "float32")
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as (bx,):
            g_frag = T.alloc_fragment((block_M, D), "float32")
            u_frag = T.alloc_fragment((block_M, D), "float32")
            T.copy(Gate[bx * block_M : (bx + 1) * block_M, :], g_frag)
            T.copy(Up[bx * block_M : (bx + 1) * block_M, :], u_frag)
            for i, j in T.Parallel(block_M, D):
                g = g_frag[i, j]
                g_frag[i, j] = (g / (1.0 + T.exp(-g))) * u_frag[i, j]
            T.copy(g_frag, Out[bx * block_M : (bx + 1) * block_M, :])
        return Out

    return swiglu


def _make_residual_add_kernel(M: int, D: int, block_M: int = 16, threads: int = 64):
    @T.prim_func
    def res_add(A: T.Tensor((M, D), "float32"), B: T.Tensor((M, D), "float32")):
        C = T.empty((M, D), "float32")
        with T.Kernel(T.ceildiv(M, block_M), threads=threads) as (bx,):
            for i, j in T.Parallel(block_M, D):
                C[bx * block_M + i, j] = A[bx * block_M + i, j] + B[bx * block_M + i, j]
        return C

    return res_add


def _make_split_heads_kernel(B: int, H: int, S: int, D: int, block_M: int = 32, threads: int = 64):
    @T.prim_func
    def split_heads(X: T.Tensor((B * S, H * D), "float32")):
        Y = T.empty((B, H, S, D), "float32")
        with T.Kernel(T.ceildiv(S, block_M), H, B, threads=threads) as (bx, by, bz):
            for i, j in T.Parallel(block_M, D):
                Y[bz, by, bx * block_M + i, j] = X[bz * S + bx * block_M + i, by * D + j]
        return Y

    return split_heads


def _make_merge_heads_kernel(B: int, H: int, S: int, D: int, block_M: int = 16, threads: int = 64):
    @T.prim_func
    def merge_heads(X: T.Tensor((B, H, S, D), "float32")):
        Y = T.empty((B * S, H * D), "float32")
        with T.Kernel(T.ceildiv(B * S, block_M), threads=threads) as (bx,):
            for h in T.serial(H):
                for i, j in T.Parallel(block_M, D):
                    row = bx * block_M + i
                    Y[row, h * D + j] = X[row // S, h, row % S, j]
        return Y

    return merge_heads


@requires_vulkan_codegen
def test_multistate_reduction_analysis_and_contiguous_slabs():
    fa = _make_flash_attention_kernel(1, 2, 64, 128, 32)
    grid = inspect_kernel_grid(fa)
    assert grid.total_tiles == 4
    assert grid.output_specs[0].mode == "contiguous_slabs"
    assert grid.output_specs[0].slab_dim_extent == 64
    assert grid.output_specs[0].slab_inner_elems == 32
    assert grid.output_specs[0].tile_n == 32

    red = inspect_reduction_loop(fa)
    assert red is not None
    assert red.num_k_steps == 4
    assert [s.name for s in red.state_buffers] == ["acc_o", "scores_max", "logsum"]
    assert red.state_buffers[0].shape == (32, 32)
    assert red.state_buffers[1].shape == (32,)
    assert red.state_buffers[2].shape == (32,)
    assert red.total_state_bytes == (32 * 32 + 32 + 32) * 4

    rms = _make_rmsnorm_kernel(64, 64)
    rms_grid = inspect_kernel_grid(rms)
    assert rms_grid.output_specs[0].mode == "contiguous_slabs"
    assert rms_grid.output_specs[0].tile_n == 16
    assert rms_grid.output_specs[0].slab_inner_elems == 64
    assert inspect_reduction_loop(rms) is None
    for extra_fn in (
        rms,
        _make_swiglu_kernel(64, 128),
        _make_residual_add_kernel(64, 64),
        _make_split_heads_kernel(1, 2, 64, 32),
        _make_merge_heads_kernel(1, 2, 64, 32),
    ):
        assert inspect_kernel_grid(extra_fn).output_specs[0].mode == "contiguous_slabs"

    adreno_target = tilelang.tvm.target.Target(_ADRENO_750_TARGET)
    vk_sc = _lower_to_spirv(make_vulkan_kloop_offset_prim_func(fa), target=adreno_target)
    vk_mc = _lower_to_spirv(make_vulkan_kloop_multicore_prim_func(fa, num_slots=4), target=adreno_target)
    assert "PushConstant" in vk_sc
    assert "PushConstant" in vk_mc


@tilelang.testing.requires_vulkan
@pytest.mark.parametrize("is_causal", [False, True])
def test_flash_attention_multistate_kloop_handoff(is_causal: bool):
    B, H, Sq, Skv, D = 1, 2, 64, 192, 32
    torch.manual_seed(0)
    Q = torch.randn((B, H, Sq, D), dtype=torch.float32)
    K = torch.randn((B, H, Skv, D), dtype=torch.float32)
    V = torch.randn((B, H, Skv, D), dtype=torch.float32)

    scores = torch.einsum("bhqd,bhkd->bhqk", Q, K) / math.sqrt(D)
    if is_causal:
        mask = torch.tril(torch.ones((Sq, Skv), dtype=torch.bool), diagonal=Skv - Sq)
        scores = scores.masked_fill(~mask, float("-inf"))
    ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), V)

    fa = _make_flash_attention_kernel(B, H, Sq, Skv, D, block_M=32, block_N=32, is_causal=is_causal)
    for num_threads in (1, 4):
        ex = compile_preemptive_tile_handoff(fa, enable_kloop_handoff=True, num_cpu_threads=num_threads)
        uma_args = ex.prepare_uma(Q, K, V)
        for use_uma in (False, True):
            args = uma_args if use_uma else (Q, K, V)
            for ts, ks in [(0, 0), (0, 1), (1, 3), (2, 5), (4, 0)]:
                res = ex.run(*args, tile_split=ts, k_split=ks, use_uma=use_uma)
                assert res.cpu_tiles == ts
                assert res.completed_k == ks
                assert res.gpu_tiles == 4 - ts
                assert res.partial_tiles_resumed == (1 if ks > 0 else 0)
                torch.testing.assert_close(res.output, ref, rtol=1e-4, atol=1e-4)

    # Live timer preemption on deeper FlashAttention KV sequence (UMA + multi-core).
    Skv_deep = 4096
    Kd = torch.randn((B, H, Skv_deep, D), dtype=torch.float32)
    Vd = torch.randn((B, H, Skv_deep, D), dtype=torch.float32)
    scores_d = torch.einsum("bhqd,bhkd->bhqk", Q, Kd) / math.sqrt(D)
    if is_causal:
        mask_d = torch.tril(torch.ones((Sq, Skv_deep), dtype=torch.bool), diagonal=Skv_deep - Sq)
        scores_d = scores_d.masked_fill(~mask_d, float("-inf"))
    ref_d = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores_d, dim=-1), Vd)

    fa_deep = _make_flash_attention_kernel(B, H, Sq, Skv_deep, D, block_M=32, block_N=32, is_causal=is_causal)
    ex_deep = compile_preemptive_tile_handoff(fa_deep, enable_kloop_handoff=True, num_cpu_threads=4, k_check_stride=1, progress_stride=1)
    uma_d = ex_deep.prepare_uma(Q, Kd, Vd)
    res_live = ex_deep.run(*uma_d, preempt_after_ms=0.3, use_uma=True)
    assert res_live.preempted is True
    assert res_live.cpu_tiles + res_live.gpu_tiles == 4
    torch.testing.assert_close(res_live.output, ref_d, rtol=1e-4, atol=1e-4)


@tilelang.testing.requires_vulkan
def test_handoff_runtime_hysteresis_and_recovery():
    M, N, K = 128, 128, 128
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    ex = compile_preemptive_tile_handoff(gemm, num_cpu_threads=4)
    uma_args = ex.prepare_uma(A, B)
    real_model = ex.calibrate(*uma_args, use_uma=True)

    now_sec = [0.0]
    policy = AdaptiveHandoffPolicy(
        mode="slowdown",
        slowdown_threshold=1.35,
        consecutive_slow_polls=1,
        warmup_observe_ms=0.1,
        poll_interval_ms=0.2,
        min_cpu_ms_for_handoff=0.0,
    )
    runtime = HandoffRuntime(
        policy=policy,
        sticky_enter_slowdown=1.35,
        sticky_exit_slowdown=1.20,
        sticky_enter_preemptions=1,
        min_sticky_ops=2,
        sticky_cooldown_ms=10.0,
        max_sticky_cooldown_ms=40.0,
        recovery_confirm_probes=1,
        sticky_on_deadline=True,
        clock=lambda: now_sec[0],
    )

    # 1. Healthy run stays on CPU.
    fast_cpu_model = HandoffCostModel(total_steps=real_model.total_steps, cpu_base_ms=100.0, vk_fixed_ms=1.0, vk_full_ms=1.0, mode="uma")
    r0 = runtime.run_op("op0", ex, *uma_args, use_uma=True, cost_model=fast_cpu_model)
    assert r0.start_device == "cpu" and not r0.result.preempted
    assert runtime.state == "cpu"

    # 2. Preemption transitions runtime to gpu_sticky.
    r1 = runtime.run_op("op1", ex, *uma_args, use_uma=True, preempt_after_ms=0.0)
    assert r1.result.preempted is True
    assert runtime.state == "gpu_sticky"
    torch.testing.assert_close(r1.result.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # 3. Downstream op skips CPU directly onto Vulkan (sticky_gpu).
    r2 = runtime.run_op("op2", ex, *uma_args, use_uma=True, cost_model=real_model)
    assert r2.start_device == "vulkan"
    assert r2.result.cpu_tiles == 0 and r2.result.gpu_tiles == 4
    assert r2.result.trigger_reason == "sticky_gpu"

    # 4. Second sticky op before cooldown still runs on Vulkan.
    now_sec[0] += 0.005
    r3 = runtime.run_op("op3", ex, *uma_args, use_uma=True, cost_model=real_model)
    assert r3.start_device == "vulkan"
    small_op_model = HandoffCostModel(total_steps=real_model.total_steps, cpu_base_ms=0.05, vk_fixed_ms=1.0, vk_full_ms=1.0, mode="uma")
    assert (
        runtime.peek_start_device(
            ex,
            use_uma=True,
            policy=AdaptiveHandoffPolicy(min_cpu_ms_for_handoff=10.0),
            cost_model=small_op_model,
            in_active_gpu_batch=False,
        )[0]
        == "cpu"
    )
    assert (
        runtime.peek_start_device(
            ex, use_uma=True, policy=AdaptiveHandoffPolicy(min_cpu_ms_for_handoff=10.0), cost_model=small_op_model, in_active_gpu_batch=True
        )[0]
        == "vulkan"
    )

    # 5. Once cooldown elapses and min_sticky_ops reached, probe fails -> backoff_level=1, back to gpu_sticky.
    now_sec[0] += 0.015
    tiny_base_model = HandoffCostModel(total_steps=real_model.total_steps, cpu_base_ms=0.01, vk_fixed_ms=1.0, vk_full_ms=1.0, mode="uma")
    r4 = runtime.run_op("op4_fail_probe", ex, *uma_args, use_uma=True, cost_model=tiny_base_model)
    assert r4.runtime_state_before == "cpu_probe"
    assert r4.runtime_state_after == "gpu_sticky"
    assert runtime.snapshot().backoff_level == 1

    # 6. Verify cooldown doubled to 20 ms: at +15 ms still sticky on Vulkan.
    now_sec[0] += 0.015
    assert runtime.peek_start_device(ex, use_uma=True, cost_model=real_model)[0] == "vulkan"
    r5 = runtime.run_op("op5", ex, *uma_args, use_uma=True, cost_model=real_model)
    assert r5.start_device == "vulkan"
    r6 = runtime.run_op("op6", ex, *uma_args, use_uma=True, cost_model=real_model)
    assert r6.start_device == "vulkan"

    # 7. After doubled cooldown (20ms), healthy probe recovers smoothly back to cpu!
    now_sec[0] += 0.025
    r7 = runtime.run_op("op7_healthy_probe", ex, *uma_args, use_uma=True, cost_model=fast_cpu_model)
    assert r7.runtime_state_before == "cpu_probe"
    assert r7.runtime_state_after == "cpu"
    assert runtime.snapshot().backoff_level == 0
    assert runtime.snapshot().total_recoveries == 1

    # 8. Re-enter gpu_sticky, then gpu_busy=True immediately drops sticky state to CPU.
    runtime.run_op("op8_preempt", ex, *uma_args, use_uma=True, preempt_after_ms=0.0)
    assert runtime.state == "gpu_sticky"
    r9 = runtime.run_op("op9_gpu_busy", ex, *uma_args, use_uma=True, gpu_busy=True, cost_model=fast_cpu_model)
    assert r9.start_device == "cpu"
    assert runtime.state == "cpu"


@tilelang.testing.requires_vulkan
@pytest.mark.parametrize("use_uma", [True, False])
def test_handoff_pipeline_transformer_block_uma_and_staging(use_uma: bool):
    B, H, S, D = 1, 2, 64, 32
    M = B * S
    hidden = H * D
    mlp_dim = 128
    torch.manual_seed(0)

    def _make_gemm_f32(m: int, n: int, k: int, bm: int = 32, bn: int = 32, bk: int = 32):
        @T.prim_func
        def gemm(A: T.Tensor((m, k), "float32"), W: T.Tensor((k, n), "float32")):
            C = T.empty((m, n), "float32")
            with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=64) as (bx, by):
                A_s = T.alloc_shared((bm, bk), "float32")
                W_s = T.alloc_shared((bk, bn), "float32")
                C_l = T.alloc_fragment((bm, bn), "float32")
                T.clear(C_l)
                for ko in T.Pipelined(T.ceildiv(k, bk), num_stages=0):
                    T.copy(A[by * bm, ko * bk], A_s)
                    T.copy(W[ko * bk, bx * bn], W_s)
                    T.gemm(A_s, W_s, C_l)
                T.copy(C_l, C[by * bm, bx * bn])
            return C

        return gemm

    ex_rms1 = compile_preemptive_tile_handoff(_make_rmsnorm_kernel(M, hidden), num_cpu_threads=4)
    ex_q = compile_preemptive_tile_handoff(_make_gemm_f32(M, hidden, hidden), num_cpu_threads=4)
    ex_k = compile_preemptive_tile_handoff(_make_gemm_f32(M, hidden, hidden), num_cpu_threads=4)
    ex_v = compile_preemptive_tile_handoff(_make_gemm_f32(M, hidden, hidden), num_cpu_threads=4)
    ex_split_q = compile_preemptive_tile_handoff(_make_split_heads_kernel(B, H, S, D), num_cpu_threads=4)
    ex_split_k = compile_preemptive_tile_handoff(_make_split_heads_kernel(B, H, S, D), num_cpu_threads=4)
    ex_split_v = compile_preemptive_tile_handoff(_make_split_heads_kernel(B, H, S, D), num_cpu_threads=4)
    ex_fa = compile_preemptive_tile_handoff(
        _make_flash_attention_kernel(B, H, S, S, D, block_M=32, block_N=32, is_causal=True),
        enable_kloop_handoff=True,
        num_cpu_threads=4,
    )
    ex_merge = compile_preemptive_tile_handoff(_make_merge_heads_kernel(B, H, S, D), num_cpu_threads=4)
    ex_oproj = compile_preemptive_tile_handoff(_make_gemm_f32(M, hidden, hidden), num_cpu_threads=4)
    ex_res1 = compile_preemptive_tile_handoff(_make_residual_add_kernel(M, hidden), num_cpu_threads=4)
    ex_rms2 = compile_preemptive_tile_handoff(_make_rmsnorm_kernel(M, hidden), num_cpu_threads=4)
    ex_gate = compile_preemptive_tile_handoff(_make_gemm_f32(M, mlp_dim, hidden), num_cpu_threads=4)
    ex_up = compile_preemptive_tile_handoff(_make_gemm_f32(M, mlp_dim, hidden), num_cpu_threads=4)
    ex_swiglu = compile_preemptive_tile_handoff(_make_swiglu_kernel(M, mlp_dim), num_cpu_threads=4)
    ex_down = compile_preemptive_tile_handoff(_make_gemm_f32(M, hidden, mlp_dim), num_cpu_threads=4)
    ex_res2 = compile_preemptive_tile_handoff(_make_residual_add_kernel(M, hidden), num_cpu_threads=4)

    now_sec = [0.0]
    runtime = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(
            mode="slowdown",
            slowdown_threshold=1.5,
            consecutive_slow_polls=2,
            warmup_observe_ms=0.5,
            min_cpu_ms_for_handoff=0.0,
        ),
        sticky_enter_slowdown=12.0,
        sticky_exit_slowdown=10.0,
        sticky_enter_preemptions=1,
        min_sticky_ops=3,
        sticky_cooldown_ms=20.0,
        batch_vulkan_ops=True,
        sticky_on_deadline=True,
        clock=lambda: now_sec[0],
    )
    pipe = HandoffPipeline(runtime=runtime, use_uma=use_uma)
    pipe.add_op("rmsnorm1", ex_rms1, ["x_flat", "w_norm1"], ["n1"])
    pipe.add_op("q_proj", ex_q, ["n1", "wq"], ["q_flat"])
    pipe.add_op("k_proj", ex_k, ["n1", "wk"], ["k_flat"])
    pipe.add_op("v_proj", ex_v, ["n1", "wv"], ["v_flat"])
    pipe.add_op("split_q", ex_split_q, ["q_flat"], ["q_4d"])
    pipe.add_op("split_k", ex_split_k, ["k_flat"], ["k_4d"])
    pipe.add_op("split_v", ex_split_v, ["v_flat"], ["v_4d"])
    pipe.add_op("flashattn", ex_fa, ["q_4d", "k_4d", "v_4d"], ["attn_4d"])
    pipe.add_op("merge_heads", ex_merge, ["attn_4d"], ["attn_flat"])
    pipe.add_op("o_proj", ex_oproj, ["attn_flat", "wo"], ["o_flat"])
    pipe.add_op("res1", ex_res1, ["x_flat", "o_flat"], ["h1"])
    pipe.add_op("rmsnorm2", ex_rms2, ["h1", "w_norm2"], ["n2"])
    pipe.add_op("gate_proj", ex_gate, ["n2", "w_gate"], ["gate_h"])
    pipe.add_op("up_proj", ex_up, ["n2", "w_up"], ["up_h"])
    pipe.add_op("swiglu", ex_swiglu, ["gate_h", "up_h"], ["mlp_act"])
    pipe.add_op("down_proj", ex_down, ["mlp_act", "w_down"], ["mlp_out"])
    pipe.add_op("res2", ex_res2, ["h1", "mlp_out"], ["out_flat"])
    pipe.alias("x_3d", "x_flat", (B, S, hidden))
    pipe.alias("out_3d", "out_flat", (B, S, hidden))

    x_3d = torch.randn((B, S, hidden), dtype=torch.float32) * 0.5
    weights = {
        "w_norm1": torch.randn((hidden,), dtype=torch.float32),
        "w_norm2": torch.randn((hidden,), dtype=torch.float32),
        "wq": torch.randn((hidden, hidden), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "wk": torch.randn((hidden, hidden), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "wv": torch.randn((hidden, hidden), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "wo": torch.randn((hidden, hidden), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "w_gate": torch.randn((hidden, mlp_dim), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "w_up": torch.randn((hidden, mlp_dim), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "w_down": torch.randn((mlp_dim, hidden), dtype=torch.float32) * (1.0 / math.sqrt(mlp_dim)),
    }

    if use_uma:
        slots = pipe.prepare_uma(weights)
        assert slots["x_3d"].cpu_tensor.data_ptr() == slots["x_flat"].cpu_tensor.data_ptr()
        assert slots["out_3d"].cpu_tensor.data_ptr() == slots["out_flat"].cpu_tensor.data_ptr()
        assert ex_q._uma_pairs[0].cpu_tensor.data_ptr() == slots["n1"].cpu_tensor.data_ptr()
        assert ex_fa._uma_pairs[0].cpu_tensor.data_ptr() == slots["q_4d"].cpu_tensor.data_ptr()
    else:
        slots = pipe.prepare_staging(weights)
        assert slots["out_3d"].data_ptr() == slots["out_flat"].data_ptr()

    # PyTorch reference Transformer Block
    def _ref_block(x_in_3d: torch.Tensor) -> torch.Tensor:
        x_2d = x_in_3d.reshape(M, hidden)
        n1 = x_2d * torch.rsqrt((x_2d * x_2d).mean(dim=-1, keepdim=True) + 1e-6) * weights["w_norm1"]
        q = (n1 @ weights["wq"]).reshape(B, S, H, D).permute(0, 2, 1, 3)
        k = (n1 @ weights["wk"]).reshape(B, S, H, D).permute(0, 2, 1, 3)
        v = (n1 @ weights["wv"]).reshape(B, S, H, D).permute(0, 2, 1, 3)
        sc = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(D)
        mask = torch.tril(torch.ones((S, S), dtype=torch.bool))
        sc = sc.masked_fill(~mask, float("-inf"))
        attn = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc, dim=-1), v)
        attn_flat = attn.permute(0, 2, 1, 3).reshape(M, hidden)
        h1 = x_2d + attn_flat @ weights["wo"]
        n2 = h1 * torch.rsqrt((h1 * h1).mean(dim=-1, keepdim=True) + 1e-6) * weights["w_norm2"]
        mlp = (torch.nn.functional.silu(n2 @ weights["w_gate"]) * (n2 @ weights["w_up"])) @ weights["w_down"]
        return (h1 + mlp).reshape(B, S, hidden)

    ref_out = _ref_block(x_3d)
    pipe.calibrate(warmup=2, runs=3)

    # 1. Healthy execution on CPU
    res_cpu = pipe.run({"x_3d": x_3d}, outputs=["out_3d"])
    assert res_cpu.num_cpu_only_ops == 17
    assert res_cpu.num_gpu_sticky_ops == 0
    torch.testing.assert_close(res_cpu.outputs["out_3d"], ref_out, rtol=1e-3, atol=1e-3)

    # 2. Mid-block preemption on q_proj triggers sticky GPU + batched Vulkan command buffer across downstream ops.
    res_sticky = pipe.run(
        {"x_3d": x_3d},
        outputs=["out_3d"],
        op_overrides={"q_proj": {"preempt_after_ms": 0.0}},
    )
    assert res_sticky.num_preempted_ops == 1
    assert res_sticky.num_gpu_sticky_ops == 15
    assert res_sticky.final_runtime_state == "gpu_sticky"
    if use_uma:
        assert any(r.deferred_vulkan_sync for r in res_sticky.op_records)
    torch.testing.assert_close(res_sticky.outputs["out_3d"], ref_out, rtol=1e-3, atol=1e-3)

    # 3. Cooldown elapses -> next pipeline execution probes on CPU and smoothly recovers to CPU.
    now_sec[0] += 0.050
    res_rec = pipe.run({"x_3d": x_3d}, outputs=["out_3d"])
    assert res_rec.num_cpu_probe_ops >= 1
    assert res_rec.num_cpu_only_ops == 17
    assert res_rec.final_runtime_state == "cpu"
    torch.testing.assert_close(res_rec.outputs["out_3d"], ref_out, rtol=1e-3, atol=1e-3)


def _make_gqa_flash_attention_kernel(
    B: int,
    Hq: int,
    Hkv: int,
    Sq: int,
    Skv: int,
    D: int,
    block_M: int = 32,
    block_N: int = 32,
    dtype: str = "float16",
    is_causal: bool = True,
    threads: int = 64,
):
    scale = (1.0 / D) ** 0.5 * 1.44269504
    group = Hq // Hkv

    @T.prim_func
    def flashattn(
        Q: T.Tensor((B, Hq, Sq, D), dtype),
        K: T.Tensor((B, Hkv, Skv, D), dtype),
        V: T.Tensor((B, Hkv, Skv, D), dtype),
    ):
        O = T.empty((B, Hq, Sq, D), dtype)
        with T.Kernel(T.ceildiv(Sq, block_M), Hq, B, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared((block_M, D), dtype)
            KV_shared = T.alloc_shared((block_N, D), dtype)
            P_shared = T.alloc_shared((block_M, block_N), dtype)
            acc_s = T.alloc_fragment((block_M, block_N), "float32")
            acc_o = T.alloc_fragment((block_M, D), "float32")
            scores_max = T.alloc_fragment((block_M,), "float32")
            scores_max_prev = T.alloc_fragment((block_M,), "float32")
            scores_scale = T.alloc_fragment((block_M,), "float32")
            scores_sum = T.alloc_fragment((block_M,), "float32")
            logsum = T.alloc_fragment((block_M,), "float32")

            T.copy(Q[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_shared)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity("float32"))

            for k in T.Pipelined(T.ceildiv(Skv, block_N), num_stages=0):
                T.copy(K[bz, by // group, k * block_N : (k + 1) * block_N, :], KV_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, KV_shared, acc_s, transpose_B=True)
                if is_causal:
                    for i, j in T.Parallel(block_M, block_N):
                        q_idx = bx * block_M + i + (Skv - Sq)
                        k_idx = k * block_N + j
                        acc_s[i, j] = T.if_then_else(q_idx >= k_idx, acc_s[i, j], -1e9)

                T.copy(scores_max, scores_max_prev)
                T.fill(scores_max, -T.infinity("float32"))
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

                T.copy(acc_s, P_shared)
                T.copy(V[bz, by // group, k * block_N : (k + 1) * block_N, :], KV_shared)
                T.gemm(P_shared, KV_shared, acc_o)

            for i, j in T.Parallel(block_M, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O[bz, by, bx * block_M : (bx + 1) * block_M, :])
        return O

    return flashattn


def _make_decode_kv_attention_kernel(
    B: int,
    Hq: int,
    Hkv: int,
    Sq: int,
    MaxSkv: int,
    D: int,
    block_M: int,
    block_N: int,
    dtype: str = "float16",
    threads: int = 64,
):
    scale = (1.0 / D) ** 0.5 * 1.44269504
    group = Hq // Hkv

    @T.prim_func
    def decode_attn(
        Q: T.Tensor((B, Hq, Sq, D), dtype),
        K_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        V_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        kv_len: T.int32,
    ):
        O = T.empty((B, Hq, Sq, D), dtype)
        with T.Kernel(T.ceildiv(Sq, block_M), Hq, B, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared((block_M, D), dtype)
            KV_shared = T.alloc_shared((block_N, D), dtype)
            P_shared = T.alloc_shared((block_M, block_N), dtype)
            acc_s = T.alloc_fragment((block_M, block_N), "float32")
            acc_o = T.alloc_fragment((block_M, D), "float32")
            scores_max = T.alloc_fragment((block_M,), "float32")
            scores_max_prev = T.alloc_fragment((block_M,), "float32")
            scores_scale = T.alloc_fragment((block_M,), "float32")
            scores_sum = T.alloc_fragment((block_M,), "float32")
            logsum = T.alloc_fragment((block_M,), "float32")

            T.copy(Q[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_shared)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity("float32"))

            for k in T.Pipelined(T.ceildiv(MaxSkv, block_N), num_stages=0):
                T.copy(K_cache[bz, by // group, k * block_N : (k + 1) * block_N, :], KV_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, KV_shared, acc_s, transpose_B=True)
                for i, j in T.Parallel(block_M, block_N):
                    q_pos = kv_len - Sq + bx * block_M + i
                    k_idx = k * block_N + j
                    acc_s[i, j] = T.if_then_else(k_idx <= q_pos, acc_s[i, j], -1e9)

                T.copy(scores_max, scores_max_prev)
                T.fill(scores_max, -T.infinity("float32"))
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

                T.copy(acc_s, P_shared)
                T.copy(V_cache[bz, by // group, k * block_N : (k + 1) * block_N, :], KV_shared)
                T.gemm(P_shared, KV_shared, acc_o)

            for i, j in T.Parallel(block_M, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O[bz, by, bx * block_M : (bx + 1) * block_M, :])
        return O

    return decode_attn


def _make_kv_append_kernel(B: int, Hkv: int, Sq: int, MaxSkv: int, D: int, dtype: str = "float16", threads: int = 64):
    @T.prim_func
    def kv_append(
        K_new: T.Tensor((B, Hkv, Sq, D), dtype),
        V_new: T.Tensor((B, Hkv, Sq, D), dtype),
        K_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        V_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        kv_pos: T.int32,
    ):
        with T.Kernel(Sq, Hkv, B, threads=threads) as (bx, by, bz):
            for j in T.Parallel(D):
                K_cache[bz, by, kv_pos + bx, j] = K_new[bz, by, bx, j]
                V_cache[bz, by, kv_pos + bx, j] = V_new[bz, by, bx, j]

    return kv_append


def test_resident_cpp_monitor_reuse_and_concurrency():
    assert has_native_handoff_monitor() is True
    warmup_native_handoff_monitor(1)
    s0 = get_native_monitor_stats()
    assert s0["resident_idle"] >= 1
    assert s0["active_sessions"] == 0

    flag = torch.zeros((1,), dtype=torch.int32, device="cpu")
    policy = AdaptiveHandoffPolicy(mode="deadline", deadline_ms=50.0, use_native_monitor=True)
    for _ in range(50):
        flag[0] = 0
        h = HandoffMonitorHandle(
            flag_tensor=flag,
            progress_tensor=None,
            gpu_busy_flag=None,
            policy=policy,
            cost_model=None,
            total_steps=1,
            progress_stride=1,
        )
        tel = h.stop()
        assert tel.triggered is False

    s1 = get_native_monitor_stats()
    assert s1["total_spawns"] == s0["total_spawns"]
    assert s1["total_reuses"] >= s0["total_reuses"] + 50
    assert s1["active_sessions"] == 0
    assert s1["resident_idle"] >= 1

    # Concurrent overlapping monitor sessions
    flag_a = torch.zeros((1,), dtype=torch.int32, device="cpu")
    flag_b = torch.zeros((1,), dtype=torch.int32, device="cpu")
    ha = HandoffMonitorHandle(
        flag_tensor=flag_a,
        progress_tensor=None,
        gpu_busy_flag=None,
        policy=AdaptiveHandoffPolicy(mode="deadline", deadline_ms=1.0, use_native_monitor=True),
        cost_model=None,
        total_steps=1,
        progress_stride=1,
    )
    hb = HandoffMonitorHandle(
        flag_tensor=flag_b,
        progress_tensor=None,
        gpu_busy_flag=None,
        policy=AdaptiveHandoffPolicy(mode="deadline", deadline_ms=2.0, use_native_monitor=True),
        cost_model=None,
        total_steps=1,
        progress_stride=1,
    )
    while int(flag_a[0].item()) == 0 or int(flag_b[0].item()) == 0:
        time.sleep(0.0002)
    tel_a = ha.stop()
    tel_b = hb.stop()
    assert tel_a.triggered and tel_a.trigger_reason == "deadline"
    assert tel_b.triggered and tel_b.trigger_reason == "deadline"
    assert get_native_monitor_stats()["active_sessions"] == 0

    # Deadline precision with resident worker
    fire_times = []
    for _ in range(5):
        flag[0] = 0
        h = HandoffMonitorHandle(
            flag_tensor=flag,
            progress_tensor=None,
            gpu_busy_flag=None,
            policy=AdaptiveHandoffPolicy(mode="deadline", deadline_ms=1.0, use_native_monitor=True),
            cost_model=None,
            total_steps=1,
            progress_stride=1,
        )
        while int(flag[0].item()) == 0:
            pass
        fire_times.append(h.stop().trigger_time_ms)
    med_ms = statistics.median(fire_times)
    assert 0.85 <= med_ms <= 1.6, f"Unexpected resident deadline median {med_ms:.3f} ms"


@tilelang.testing.requires_vulkan
@pytest.mark.parametrize(
    ("D", "block_M", "block_N", "dtype", "rtol", "atol"),
    [
        (64, 32, 32, "float32", 1e-4, 1e-4),
        (64, 32, 32, "float16", 2e-2, 2e-2),
        (128, 32, 32, "float16", 2e-2, 2e-2),
    ],
)
def test_flash_attention_gqa_head_dim_64_128_kloop_handoff(
    D: int,
    block_M: int,
    block_N: int,
    dtype: str,
    rtol: float,
    atol: float,
):
    B, Hq, Hkv, Sq, Skv = 1, 8, 2, 64, 192
    torch.manual_seed(0)
    tdt = getattr(torch, dtype)
    Q = torch.randn((B, Hq, Sq, D), dtype=tdt)
    K = torch.randn((B, Hkv, Skv, D), dtype=tdt)
    V = torch.randn((B, Hkv, Skv, D), dtype=tdt)

    Kg = K.repeat_interleave(Hq // Hkv, dim=1)
    Vg = V.repeat_interleave(Hq // Hkv, dim=1)
    scores = torch.einsum("bhqd,bhkd->bhqk", Q.float(), Kg.float()) / math.sqrt(D)
    mask = torch.tril(torch.ones((Sq, Skv), dtype=torch.bool), diagonal=Skv - Sq)
    ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1), Vg.float()).to(tdt)

    fa = _make_gqa_flash_attention_kernel(B, Hq, Hkv, Sq, Skv, D, block_M=block_M, block_N=block_N, dtype=dtype, is_causal=True)
    for num_threads in (1, 4):
        ex = compile_preemptive_tile_handoff(fa, enable_kloop_handoff=True, num_cpu_threads=num_threads)
        uma_args = ex.prepare_uma(Q, K, V)
        total_tiles = ex.grid_info.total_tiles
        assert total_tiles == 16
        for use_uma in (False, True):
            args = uma_args if use_uma else (Q, K, V)
            for ts, ks in [(0, 0), (1, 3), (4, 1), (total_tiles, 0)]:
                res = ex.run(*args, tile_split=ts, k_split=ks, use_uma=use_uma)
                assert res.cpu_tiles == ts
                assert res.completed_k == ks
                assert res.gpu_tiles == total_tiles - ts
                assert res.partial_tiles_resumed == (1 if ks > 0 else 0)
                torch.testing.assert_close(res.output, ref, rtol=rtol, atol=atol)

    # Live timer preemption on long sequence
    Skv_long = 2048
    Kl = torch.randn((B, Hkv, Skv_long, D), dtype=tdt)
    Vl = torch.randn((B, Hkv, Skv_long, D), dtype=tdt)
    Klg = Kl.repeat_interleave(Hq // Hkv, dim=1)
    Vlg = Vl.repeat_interleave(Hq // Hkv, dim=1)
    scores_l = torch.einsum("bhqd,bhkd->bhqk", Q.float(), Klg.float()) / math.sqrt(D)
    mask_l = torch.tril(torch.ones((Sq, Skv_long), dtype=torch.bool), diagonal=Skv_long - Sq)
    ref_l = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores_l.masked_fill(~mask_l, float("-inf")), dim=-1), Vlg.float()).to(tdt)

    fa_long = _make_gqa_flash_attention_kernel(B, Hq, Hkv, Sq, Skv_long, D, block_M=block_M, block_N=block_N, dtype=dtype, is_causal=True)
    ex_long = compile_preemptive_tile_handoff(fa_long, enable_kloop_handoff=True, num_cpu_threads=4, k_check_stride=1, progress_stride=1)
    uma_l = ex_long.prepare_uma(Q, Kl, Vl)
    res_live = ex_long.run(*uma_l, preempt_after_ms=0.4, use_uma=True)
    assert res_live.preempted is True
    assert res_live.cpu_tiles + res_live.gpu_tiles == ex_long.grid_info.total_tiles
    torch.testing.assert_close(res_live.output, ref_l, rtol=rtol, atol=atol)


@tilelang.testing.requires_vulkan
def test_llm_decode_attention_gemv_and_kv_cache_handoff():
    B, Hq, Hkv = 1, 8, 2
    torch.manual_seed(0)

    # 1. Decode Attention Sq=1 with non-block-aligned dynamic kv_len=400 inside MaxSkv=512 (D=128, fp16)
    Sq1, MaxSkv1, kv_len1, D1 = 1, 512, 400, 128
    Q1 = torch.randn((B, Hq, Sq1, D1), dtype=torch.float16)
    K1 = torch.randn((B, Hkv, MaxSkv1, D1), dtype=torch.float16)
    V1 = torch.randn((B, Hkv, MaxSkv1, D1), dtype=torch.float16)
    K1g = K1[:, :, :kv_len1, :].repeat_interleave(Hq // Hkv, dim=1)
    V1g = V1[:, :, :kv_len1, :].repeat_interleave(Hq // Hkv, dim=1)
    sc1 = torch.einsum("bhqd,bhkd->bhqk", Q1.float(), K1g.float()) / math.sqrt(D1)
    ref1 = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc1, dim=-1), V1g.float()).half()

    dec1 = _make_decode_kv_attention_kernel(B, Hq, Hkv, Sq1, MaxSkv1, D1, block_M=1, block_N=64, dtype="float16")
    ex1 = compile_preemptive_tile_handoff(dec1, enable_kloop_handoff=True, num_cpu_threads=4)
    uma1 = ex1.prepare_uma(Q1, K1, V1, kv_len1)
    for use_uma in (False, True):
        args = uma1 if use_uma else (Q1, K1, V1, kv_len1)
        for ts, ks in [(0, 0), (1, 3), (8, 0)]:
            res = ex1.run(*args, tile_split=ts, k_split=ks, use_uma=use_uma)
            torch.testing.assert_close(res.output, ref1, rtol=2e-2, atol=2e-2)

    # Live preemption at Skv=4096
    MaxSkv_long, kv_len_long = 4096, 3500
    Kl = torch.randn((B, Hkv, MaxSkv_long, D1), dtype=torch.float16)
    Vl = torch.randn((B, Hkv, MaxSkv_long, D1), dtype=torch.float16)
    Klg = Kl[:, :, :kv_len_long, :].repeat_interleave(Hq // Hkv, dim=1)
    Vlg = Vl[:, :, :kv_len_long, :].repeat_interleave(Hq // Hkv, dim=1)
    scl = torch.einsum("bhqd,bhkd->bhqk", Q1.float(), Klg.float()) / math.sqrt(D1)
    refl = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scl, dim=-1), Vlg.float()).half()

    dec_long = _make_decode_kv_attention_kernel(B, Hq, Hkv, Sq1, MaxSkv_long, D1, block_M=1, block_N=64, dtype="float16")
    ex_long = compile_preemptive_tile_handoff(dec_long, enable_kloop_handoff=True, num_cpu_threads=4, k_check_stride=1, progress_stride=1)
    uma_l = ex_long.prepare_uma(Q1, Kl, Vl, kv_len_long)
    res_l = ex_long.run(*uma_l, preempt_after_ms=0.2, use_uma=True)
    assert res_l.preempted is True
    torch.testing.assert_close(res_l.output, refl, rtol=2e-2, atol=2e-2)

    # 2. Speculative / multi-token Decode Sq=8 with causal mask and dynamic kv_len=400 (D=64, fp16)
    Sq8, D8 = 8, 64
    Q8 = torch.randn((B, Hq, Sq8, D8), dtype=torch.float16)
    K8 = torch.randn((B, Hkv, MaxSkv1, D8), dtype=torch.float16)
    V8 = torch.randn((B, Hkv, MaxSkv1, D8), dtype=torch.float16)
    K8g = K8[:, :, :kv_len1, :].repeat_interleave(Hq // Hkv, dim=1)
    V8g = V8[:, :, :kv_len1, :].repeat_interleave(Hq // Hkv, dim=1)
    sc8 = torch.einsum("bhqd,bhkd->bhqk", Q8.float(), K8g.float()) / math.sqrt(D8)
    mask8 = torch.tril(torch.ones((Sq8, kv_len1), dtype=torch.bool), diagonal=kv_len1 - Sq8)
    ref8 = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc8.masked_fill(~mask8, float("-inf")), dim=-1), V8g.float()).half()

    dec8 = _make_decode_kv_attention_kernel(B, Hq, Hkv, Sq8, MaxSkv1, D8, block_M=8, block_N=32, dtype="float16")
    ex8 = compile_preemptive_tile_handoff(dec8, enable_kloop_handoff=True, num_cpu_threads=4)
    uma8 = ex8.prepare_uma(Q8, K8, V8, kv_len1)
    for use_uma in (False, True):
        args = uma8 if use_uma else (Q8, K8, V8, kv_len1)
        for ts, ks in [(0, 0), (1, 5), (8, 0)]:
            res = ex8.run(*args, tile_split=ts, k_split=ks, use_uma=use_uma)
            torch.testing.assert_close(res.output, ref8, rtol=2e-2, atol=2e-2)

    # 3. Decode GEMV (M=1) & Skinny GEMM (M=8) fp16 K-loop handoff
    def _make_skinny_gemm(m_dim: int, n_dim: int, k_dim: int):
        @T.prim_func
        def skinny_gemm(A: T.Tensor((m_dim, k_dim), "float16"), W: T.Tensor((k_dim, n_dim), "float16")):
            C = T.empty((m_dim, n_dim), "float16")
            with T.Kernel(T.ceildiv(n_dim, 64), 1, threads=64) as (bx, by):
                A_s = T.alloc_shared((m_dim, 32), "float16")
                W_s = T.alloc_shared((32, 64), "float16")
                C_l = T.alloc_fragment((m_dim, 64), "float32")
                T.clear(C_l)
                for ko in T.Pipelined(T.ceildiv(k_dim, 32), num_stages=0):
                    T.copy(A[by * m_dim, ko * 32], A_s)
                    T.copy(W[ko * 32, bx * 64], W_s)
                    T.gemm(A_s, W_s, C_l)
                T.copy(C_l, C[by * m_dim, bx * 64])
            return C

        return skinny_gemm

    for M_dim in (1, 8):
        N_dim, K_dim = 512, 1024
        A_g = torch.randn((M_dim, K_dim), dtype=torch.float16) * 0.1
        W_g = torch.randn((K_dim, N_dim), dtype=torch.float16) * 0.1
        ref_g = (A_g.float() @ W_g.float()).half()

        ex_g = compile_preemptive_tile_handoff(_make_skinny_gemm(M_dim, N_dim, K_dim), enable_kloop_handoff=True, num_cpu_threads=4)
        uma_g = ex_g.prepare_uma(A_g, W_g)
        for use_uma in (False, True):
            args = uma_g if use_uma else (A_g, W_g)
            for ts, ks in [(0, 0), (1, 8), (8, 0)]:
                res = ex_g.run(*args, tile_split=ts, k_split=ks, use_uma=use_uma)
                torch.testing.assert_close(res.output, ref_g, rtol=2e-2, atol=2e-2)


@tilelang.testing.requires_vulkan
def test_autoregressive_decode_kv_cache_pipeline():
    B, Hq, Hkv, Sq, MaxSkv, D = 1, 4, 2, 1, 128, 64
    q_hidden = Hq * D
    kv_hidden = Hkv * D
    mlp_dim = 128
    prefill_len = 16
    torch.manual_seed(0)

    def _make_gemm_f16(m: int, n: int, k: int, bm: int = 1, bn: int = 64, bk: int = 32):
        @T.prim_func
        def gemm(A: T.Tensor((m, k), "float16"), W: T.Tensor((k, n), "float16")):
            C = T.empty((m, n), "float16")
            with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=64) as (bx, by):
                A_s = T.alloc_shared((bm, bk), "float16")
                W_s = T.alloc_shared((bk, bn), "float16")
                C_l = T.alloc_fragment((bm, bn), "float32")
                T.clear(C_l)
                for ko in T.Pipelined(T.ceildiv(k, bk), num_stages=0):
                    T.copy(A[by * bm, ko * bk], A_s)
                    T.copy(W[ko * bk, bx * bn], W_s)
                    T.gemm(A_s, W_s, C_l)
                T.copy(C_l, C[by * bm, bx * bn])
            return C

        return gemm

    def _make_rmsnorm_f16(M: int, dim: int):
        @T.prim_func
        def rmsnorm(X: T.Tensor((M, dim), "float16"), W: T.Tensor((dim,), "float16")):
            Y = T.empty((M, dim), "float16")
            with T.Kernel(M, threads=64) as (bx,):
                x_f = T.alloc_fragment((1, dim), "float32")
                sq_f = T.alloc_fragment((1, dim), "float32")
                sum_f = T.alloc_fragment((1,), "float32")
                w_s = T.alloc_shared((dim,), "float16")
                T.copy(X[bx : bx + 1, :], x_f)
                T.copy(W, w_s)
                for i, j in T.Parallel(1, dim):
                    sq_f[i, j] = x_f[i, j] * x_f[i, j]
                T.reduce_sum(sq_f, sum_f, dim=1)
                for i, j in T.Parallel(1, dim):
                    x_f[i, j] = x_f[i, j] * T.rsqrt(sum_f[i] / float(dim) + 1e-6) * T.cast(w_s[j], "float32")
                T.copy(x_f, Y[bx : bx + 1, :])
            return Y

        return rmsnorm

    def _make_swiglu_f16(M: int, dim: int):
        @T.prim_func
        def swiglu(Gate: T.Tensor((M, dim), "float16"), Up: T.Tensor((M, dim), "float16")):
            Out = T.empty((M, dim), "float16")
            with T.Kernel(M, threads=64) as (bx,):
                g_f = T.alloc_fragment((1, dim), "float32")
                u_f = T.alloc_fragment((1, dim), "float32")
                T.copy(Gate[bx : bx + 1, :], g_f)
                T.copy(Up[bx : bx + 1, :], u_f)
                for i, j in T.Parallel(1, dim):
                    g = g_f[i, j]
                    g_f[i, j] = (g / (1.0 + T.exp(-g))) * u_f[i, j]
                T.copy(g_f, Out[bx : bx + 1, :])
            return Out

        return swiglu

    def _make_res_add_f16(M: int, dim: int):
        @T.prim_func
        def res_add(A: T.Tensor((M, dim), "float16"), B_in: T.Tensor((M, dim), "float16")):
            C = T.empty((M, dim), "float16")
            with T.Kernel(M, threads=64) as (bx,):
                for j in T.Parallel(dim):
                    C[bx, j] = A[bx, j] + B_in[bx, j]
            return C

        return res_add

    def _make_split_heads_f16(H: int):
        @T.prim_func
        def split_heads(X: T.Tensor((1, H * D), "float16")):
            Y = T.empty((1, H, 1, D), "float16")
            with T.Kernel(1, H, 1, threads=64) as (bx, by, bz):
                for j in T.Parallel(D):
                    Y[bz, by, bx, j] = X[0, by * D + j]
            return Y

        return split_heads

    def _make_merge_heads_f16(H: int):
        @T.prim_func
        def merge_heads(X: T.Tensor((1, H, 1, D), "float16")):
            Y = T.empty((1, H * D), "float16")
            with T.Kernel(1, threads=64) as (bx,):
                for h in T.serial(H):
                    for j in T.Parallel(D):
                        Y[bx, h * D + j] = X[0, h, 0, j]
            return Y

        return merge_heads

    now_sec = [0.0]
    runtime = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(
            mode="slowdown",
            slowdown_threshold=1.5,
            consecutive_slow_polls=2,
            warmup_observe_ms=0.5,
            min_cpu_ms_for_handoff=0.0,
        ),
        sticky_enter_slowdown=12.0,
        sticky_exit_slowdown=10.0,
        sticky_enter_preemptions=1,
        min_sticky_ops=4,
        sticky_cooldown_ms=20.0,
        batch_vulkan_ops=True,
        sticky_on_deadline=True,
        clock=lambda: now_sec[0],
    )
    pipe = HandoffPipeline(runtime=runtime, use_uma=True)
    pipe.add_op(
        "rmsnorm1", compile_preemptive_tile_handoff(_make_rmsnorm_f16(1, q_hidden), num_cpu_threads=1), ["x_flat", "w_norm1"], ["n1"]
    )
    pipe.add_op(
        "q_proj", compile_preemptive_tile_handoff(_make_gemm_f16(1, q_hidden, q_hidden), num_cpu_threads=4), ["n1", "wq"], ["q_flat"]
    )
    pipe.add_op(
        "k_proj", compile_preemptive_tile_handoff(_make_gemm_f16(1, kv_hidden, q_hidden), num_cpu_threads=2), ["n1", "wk"], ["k_flat"]
    )
    pipe.add_op(
        "v_proj", compile_preemptive_tile_handoff(_make_gemm_f16(1, kv_hidden, q_hidden), num_cpu_threads=2), ["n1", "wv"], ["v_flat"]
    )
    pipe.add_op("split_q", compile_preemptive_tile_handoff(_make_split_heads_f16(Hq), num_cpu_threads=4), ["q_flat"], ["q_4d"])
    pipe.add_op("split_k", compile_preemptive_tile_handoff(_make_split_heads_f16(Hkv), num_cpu_threads=2), ["k_flat"], ["k_new"])
    pipe.add_op("split_v", compile_preemptive_tile_handoff(_make_split_heads_f16(Hkv), num_cpu_threads=2), ["v_flat"], ["v_new"])
    pipe.add_op(
        "kv_append",
        compile_preemptive_tile_handoff(_make_kv_append_kernel(B, Hkv, Sq, MaxSkv, D), num_cpu_threads=2),
        ["k_new", "v_new"],
        ["k_cache", "v_cache"],
    )
    pipe.add_op(
        "decode_attn",
        compile_preemptive_tile_handoff(
            _make_decode_kv_attention_kernel(B, Hq, Hkv, Sq, MaxSkv, D, block_M=1, block_N=64, dtype="float16"),
            enable_kloop_handoff=True,
            num_cpu_threads=4,
        ),
        ["q_4d", "k_cache", "v_cache"],
        ["attn_4d"],
    )
    pipe.add_op("merge_heads", compile_preemptive_tile_handoff(_make_merge_heads_f16(Hq), num_cpu_threads=1), ["attn_4d"], ["attn_flat"])
    pipe.add_op(
        "o_proj", compile_preemptive_tile_handoff(_make_gemm_f16(1, q_hidden, q_hidden), num_cpu_threads=4), ["attn_flat", "wo"], ["o_flat"]
    )
    pipe.add_op("res1", compile_preemptive_tile_handoff(_make_res_add_f16(1, q_hidden), num_cpu_threads=1), ["x_flat", "o_flat"], ["h1"])
    pipe.add_op("rmsnorm2", compile_preemptive_tile_handoff(_make_rmsnorm_f16(1, q_hidden), num_cpu_threads=1), ["h1", "w_norm2"], ["n2"])
    pipe.add_op(
        "gate_proj", compile_preemptive_tile_handoff(_make_gemm_f16(1, mlp_dim, q_hidden), num_cpu_threads=2), ["n2", "w_gate"], ["gate_h"]
    )
    pipe.add_op(
        "up_proj", compile_preemptive_tile_handoff(_make_gemm_f16(1, mlp_dim, q_hidden), num_cpu_threads=2), ["n2", "w_up"], ["up_h"]
    )
    pipe.add_op("swiglu", compile_preemptive_tile_handoff(_make_swiglu_f16(1, mlp_dim), num_cpu_threads=1), ["gate_h", "up_h"], ["mlp_act"])
    pipe.add_op(
        "down_proj",
        compile_preemptive_tile_handoff(_make_gemm_f16(1, q_hidden, mlp_dim), num_cpu_threads=4),
        ["mlp_act", "w_down"],
        ["mlp_out"],
    )
    pipe.add_op("res2", compile_preemptive_tile_handoff(_make_res_add_f16(1, q_hidden), num_cpu_threads=1), ["h1", "mlp_out"], ["out_flat"])
    pipe.alias("x_3d", "x_flat", (1, 1, q_hidden))
    pipe.alias("out_3d", "out_flat", (1, 1, q_hidden))

    weights = {
        "w_norm1": torch.randn((q_hidden,), dtype=torch.float16),
        "w_norm2": torch.randn((q_hidden,), dtype=torch.float16),
        "wq": (torch.randn((q_hidden, q_hidden), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half(),
        "wk": (torch.randn((q_hidden, kv_hidden), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half(),
        "wv": (torch.randn((q_hidden, kv_hidden), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half(),
        "wo": (torch.randn((q_hidden, q_hidden), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half(),
        "w_gate": (torch.randn((q_hidden, mlp_dim), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half(),
        "w_up": (torch.randn((q_hidden, mlp_dim), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half(),
        "w_down": (torch.randn((mlp_dim, q_hidden), dtype=torch.float32) * (1.0 / math.sqrt(mlp_dim))).half(),
    }
    pipe.prepare_uma(weights)
    pipe.calibrate(warmup=1, runs=2, scalars={"kv_pos": 0, "kv_len": prefill_len})

    # Populate persistent UMA KV-cache history AFTER calibration
    k_hist = torch.randn((B, Hkv, MaxSkv, D), dtype=torch.float16) * 0.2
    v_hist = torch.randn((B, Hkv, MaxSkv, D), dtype=torch.float16) * 0.2
    k_hist[:, :, prefill_len:, :] = 0
    v_hist[:, :, prefill_len:, :] = 0
    pipe.get_tensor("k_cache").cpu_tensor.copy_(k_hist)
    pipe.get_tensor("v_cache").cpu_tensor.copy_(v_hist)
    ref_k_cache = k_hist.clone()
    ref_v_cache = v_hist.clone()

    def _ref_decode_step(x_in: torch.Tensor, pos: int) -> torch.Tensor:
        x2 = x_in.float().reshape(1, q_hidden)
        n1 = x2 * torch.rsqrt((x2 * x2).mean(dim=-1, keepdim=True) + 1e-6) * weights["w_norm1"].float()
        q = (n1 @ weights["wq"].float()).reshape(B, 1, Hq, D).permute(0, 2, 1, 3)
        k_new = (n1 @ weights["wk"].float()).reshape(B, 1, Hkv, D).permute(0, 2, 1, 3)
        v_new = (n1 @ weights["wv"].float()).reshape(B, 1, Hkv, D).permute(0, 2, 1, 3)
        ref_k_cache[:, :, pos : pos + 1, :] = k_new.half()
        ref_v_cache[:, :, pos : pos + 1, :] = v_new.half()
        kv_len = pos + 1
        kg = ref_k_cache[:, :, :kv_len, :].float().repeat_interleave(Hq // Hkv, dim=1)
        vg = ref_v_cache[:, :, :kv_len, :].float().repeat_interleave(Hq // Hkv, dim=1)
        sc = torch.einsum("bhqd,bhkd->bhqk", q, kg) / math.sqrt(D)
        attn = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc, dim=-1), vg).permute(0, 2, 1, 3).reshape(1, q_hidden)
        h1 = x2 + attn @ weights["wo"].float()
        n2 = h1 * torch.rsqrt((h1 * h1).mean(dim=-1, keepdim=True) + 1e-6) * weights["w_norm2"].float()
        mlp = (torch.nn.functional.silu(n2 @ weights["w_gate"].float()) * (n2 @ weights["w_up"].float())) @ weights["w_down"].float()
        return (h1 + mlp).half().reshape(1, 1, q_hidden)

    # Token 0 (CPU), Token 1 (preempt q_proj -> sticky batched Vulkan), Token 2 (cooldown -> CPU recovery)
    tokens = [torch.randn((1, 1, q_hidden), dtype=torch.float16) * 0.5 for _ in range(3)]
    for step, tok in enumerate(tokens):
        pos = prefill_len + step
        ref_step = _ref_decode_step(tok, pos)
        if step == 0:
            res = pipe.run({"x_3d": tok}, outputs=["out_3d"], scalars={"kv_pos": pos, "kv_len": pos + 1})
            assert res.num_cpu_only_ops == 18
            assert res.num_gpu_sticky_ops == 0
        elif step == 1:
            res = pipe.run(
                {"x_3d": tok},
                outputs=["out_3d"],
                scalars={"kv_pos": pos, "kv_len": pos + 1},
                op_overrides={"q_proj": {"preempt_after_ms": 0.0}},
            )
            assert res.num_preempted_ops == 1
            assert res.num_gpu_sticky_ops == 16
            assert res.final_runtime_state == "gpu_sticky"
        else:
            now_sec[0] += 0.050
            res = pipe.run({"x_3d": tok}, outputs=["out_3d"], scalars={"kv_pos": pos, "kv_len": pos + 1})
            assert res.num_cpu_probe_ops >= 1
            assert res.num_cpu_only_ops == 18
            assert res.final_runtime_state == "cpu"

        torch.testing.assert_close(res.outputs["out_3d"], ref_step, rtol=2e-2, atol=2e-2)

    torch.testing.assert_close(pipe.get_tensor("k_cache").cpu_tensor, ref_k_cache, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(pipe.get_tensor("v_cache").cpu_tensor, ref_v_cache, rtol=2e-2, atol=2e-2)


@tilelang.testing.requires_vulkan
def test_handoff_runtime_batch_ema_and_sticky_slow_ops():
    M, N, K = 64, 64, 64
    torch.manual_seed(0)
    A = torch.randn((M, K), dtype=torch.float16) * 0.1
    B = torch.randn((K, N), dtype=torch.float16) * 0.1

    gemm = _make_gemm_kernel(M, N, K, block_M=32, block_N=32, block_K=32, dtype="float16", accum_dtype="float32")
    ex = compile_preemptive_tile_handoff(gemm, num_cpu_threads=4)
    tiny_model = HandoffCostModel(total_steps=ex.grid_info.total_tiles, cpu_base_ms=10.0, vk_fixed_ms=0.05, vk_full_ms=0.5, mode="uma")

    # 1. Batch-draining final op must not inflate gpu_slowdown_ema with prior deferred ops' work.
    rt_batch = HandoffRuntime(
        sticky_enter_preemptions=1,
        min_sticky_ops=10,
        sticky_cooldown_ms=100.0,
        gpu_degraded_threshold=2.0,
        batch_vulkan_ops=True,
        sticky_on_deadline=True,
    )
    pipe = HandoffPipeline(runtime=rt_batch, use_uma=True)
    pipe.add_op("g0", ex, ["x", "w"], ["h0"])
    pipe.add_op("g1", ex, ["h0", "w"], ["h1"])
    pipe.add_op("g2", ex, ["h1", "w"], ["h2"])
    pipe.add_op("g3", ex, ["h2", "w"], ["out"])
    pipe.prepare_uma({"w": B})
    pipe.calibrate(warmup=1, runs=2)

    rt_batch.run_op("g0", ex, *pipe._op_call_args(pipe._ops[0], pipe._uma_slots), use_uma=True, preempt_after_ms=0.0, cost_model=tiny_model)
    assert rt_batch.state == "gpu_sticky"
    for idx in (1, 2):
        rt_batch.run_op(
            f"g{idx}",
            ex,
            *pipe._op_call_args(pipe._ops[idx], pipe._uma_slots),
            use_uma=True,
            defer_vulkan_sync=True,
            cost_model=tiny_model,
        )
    # Force an artificial host-visible wait inside the batch before draining on g3
    r_drain = rt_batch.run_op(
        "g3",
        ex,
        *pipe._op_call_args(pipe._ops[3], pipe._uma_slots),
        use_uma=True,
        defer_vulkan_sync=False,
        cost_model=tiny_model,
    )
    assert r_drain.start_device == "vulkan"
    assert rt_batch.gpu_slowdown_ema == pytest.approx(1.0, abs=1e-6)
    assert rt_batch.state == "gpu_sticky"
    rt_batch.flush_vulkan()

    # 2. sticky_enter_slow_ops promotes to gpu_sticky after N consecutive slow non-preempted CPU ops.
    rt_slow = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(
            mode="slowdown",
            slowdown_threshold=1.35,
            min_cpu_ms_for_handoff=0.0,
            min_savings_ms=1000.0,
        ),
        sticky_enter_slowdown=1.35,
        sticky_exit_slowdown=1.20,
        sticky_enter_slow_ops=2,
        ema_alpha=1.0,
    )
    uma_args = ex.prepare_uma(A, B)
    slow_model = HandoffCostModel(total_steps=ex.grid_info.total_tiles, cpu_base_ms=0.005, vk_fixed_ms=1.0, vk_full_ms=1.0, mode="uma")
    fast_model = HandoffCostModel(total_steps=ex.grid_info.total_tiles, cpu_base_ms=100.0, vk_fixed_ms=1.0, vk_full_ms=1.0, mode="uma")

    r_s1 = rt_slow.run_op("s1", ex, *uma_args, use_uma=True, cost_model=slow_model)
    assert r_s1.start_device == "cpu" and not r_s1.result.preempted
    assert rt_slow.state == "cpu"

    r_reset = rt_slow.run_op("healthy_reset", ex, *uma_args, use_uma=True, cost_model=fast_model)
    assert r_reset.start_device == "cpu"
    assert rt_slow.state == "cpu"

    r_s2a = rt_slow.run_op("s2a", ex, *uma_args, use_uma=True, cost_model=slow_model)
    assert r_s2a.start_device == "cpu" and rt_slow.state == "cpu"
    r_s2b = rt_slow.run_op("s2b", ex, *uma_args, use_uma=True, cost_model=slow_model)
    assert r_s2b.start_device == "cpu"
    assert rt_slow.state == "gpu_sticky"

    # 3. Online GPU EMA blends smoothly from 1.0 even on the first observation (no transient spike snap).
    ema_model = HandoffCostModel(total_steps=16, cpu_base_ms=10.0, vk_fixed_ms=0.1, vk_full_ms=1.0, mode="uma")
    ema_model.update_gpu_observation(1.0, 4.1, alpha=0.3)
    assert ema_model.num_gpu_observations == 1
    assert ema_model.gpu_slowdown_ema == pytest.approx(1.9, abs=1e-6)
    ema_model.update_gpu_observation(1.0, 4.1, alpha=0.3)
    assert ema_model.num_gpu_observations == 2
    assert ema_model.gpu_slowdown_ema == pytest.approx(2.53, abs=1e-6)

    # 4. Severe-stall bypass_small_op ops promote to gpu_sticky and reject cpu_probe only when sticky_enter_slow_ops is enabled.
    Mb, Nb, Kb = 128, 128, 512
    Ab = torch.randn((Mb, Kb), dtype=torch.float16) * 0.1
    Bb = torch.randn((Kb, Nb), dtype=torch.float16) * 0.1
    gemm_bp = _make_gemm_kernel(Mb, Nb, Kb, block_M=32, block_N=32, block_K=32, dtype="float16", accum_dtype="float32")
    ex_bp = compile_preemptive_tile_handoff(gemm_bp, num_cpu_threads=1)
    uma_bp = ex_bp.prepare_uma(Ab, Bb)
    bypass_policy = AdaptiveHandoffPolicy(
        mode="slowdown",
        slowdown_threshold=1.35,
        min_cpu_ms_for_handoff=0.5,
        min_savings_ms=1000.0,
    )
    bypass_model = HandoffCostModel(total_steps=ex_bp.grid_info.total_tiles, cpu_base_ms=0.05, vk_fixed_ms=0.1, vk_full_ms=0.5, mode="uma")

    rt_disabled = HandoffRuntime(policy=bypass_policy, sticky_enter_slow_ops=None, ema_alpha=1.0)
    for idx in range(3):
        rec = rt_disabled.run_op(f"bp_dis_{idx}", ex_bp, *uma_bp, use_uma=True, cost_model=bypass_model)
        assert rec.result.trigger_reason == "bypass_small_op"
    assert rt_disabled.state == "cpu"

    rt_bp = HandoffRuntime(
        policy=bypass_policy,
        sticky_enter_slowdown=1.35,
        sticky_exit_slowdown=1.20,
        sticky_enter_slow_ops=2,
        min_sticky_ops=0,
        sticky_cooldown_ms=0.0,
        max_sticky_cooldown_ms=10.0,
        ema_alpha=1.0,
    )
    rb0 = rt_bp.run_op("bp_0", ex_bp, *uma_bp, use_uma=True, cost_model=bypass_model)
    assert rb0.result.trigger_reason == "bypass_small_op"
    assert rb0.result.cpu_ms >= 0.15
    assert rt_bp.state == "cpu"

    rb1 = rt_bp.run_op("bp_1", ex_bp, *uma_bp, use_uma=True, cost_model=bypass_model)
    assert rb1.result.trigger_reason == "bypass_small_op"
    assert rb1.result.cpu_ms >= 0.15
    assert rt_bp.state == "gpu_sticky"

    rb_probe = rt_bp.run_op("bp_probe", ex_bp, *uma_bp, use_uma=True, cost_model=bypass_model)
    assert rb_probe.result.trigger_reason == "bypass_small_op"
    assert rb_probe.runtime_state_before == "cpu_probe"
    assert rb_probe.runtime_state_after == "gpu_sticky"
    assert rt_bp.state == "gpu_sticky"


def test_monitor_handle_context_manager_and_exception_cleanup():
    assert has_native_handoff_monitor() is True
    warmup_native_handoff_monitor(1)
    assert get_native_monitor_stats()["active_sessions"] == 0

    flag = torch.zeros((1,), dtype=torch.int32, device="cpu")
    policy = AdaptiveHandoffPolicy(mode="deadline", deadline_ms=50.0, use_native_monitor=True)

    with HandoffMonitorHandle(
        flag_tensor=flag,
        progress_tensor=None,
        gpu_busy_flag=None,
        policy=policy,
        cost_model=None,
        total_steps=1,
        progress_stride=1,
    ) as handle:
        assert get_native_monitor_stats()["active_sessions"] == 1
        assert handle.telemetry is None

    assert get_native_monitor_stats()["active_sessions"] == 0
    assert handle.telemetry is not None
    assert handle.telemetry.triggered is False

    with (
        pytest.raises(RuntimeError, match="boom"),
        HandoffMonitorHandle(
            flag_tensor=flag,
            progress_tensor=None,
            gpu_busy_flag=None,
            policy=policy,
            cost_model=None,
            total_steps=1,
            progress_stride=1,
        ) as err_handle,
    ):
        assert get_native_monitor_stats()["active_sessions"] == 1
        raise RuntimeError("boom")

    assert get_native_monitor_stats()["active_sessions"] == 0
    assert err_handle.telemetry is not None
    assert err_handle.telemetry.triggered is False


@tilelang.testing.requires_vulkan
def test_shared_executor_uma_pipeline_fast_path_and_dynamic_scalars():
    M, N = 64, 64
    block_M, block_N = 32, 32

    @T.prim_func
    def scaled_add(
        X: T.Tensor((M, N), "float16"),
        W: T.Tensor((M, N), "float16"),
        scale: T.float32,
    ):
        Y = T.empty((M, N), "float16")
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=64) as (bx, by):
            for i, j in T.Parallel(block_M, block_N):
                Y[by * block_M + i, bx * block_N + j] = X[by * block_M + i, bx * block_N + j] + T.cast(
                    T.cast(W[by * block_M + i, bx * block_N + j], "float32") * scale,
                    "float16",
                )
        return Y

    torch.manual_seed(0)
    x0 = torch.randn((M, N), dtype=torch.float16) * 0.25
    w0 = torch.randn((M, N), dtype=torch.float16) * 0.25
    w1 = torch.randn((M, N), dtype=torch.float16) * 0.25
    w2 = torch.randn((M, N), dtype=torch.float16) * 0.25

    shared_ex = compile_preemptive_tile_handoff(scaled_add, num_cpu_threads=2)
    rt = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(mode="slowdown", min_cpu_ms_for_handoff=0.0),
        sticky_on_deadline=True,
        min_sticky_ops=1,
        sticky_cooldown_ms=5000.0,
        max_sticky_cooldown_ms=5000.0,
        batch_vulkan_ops=True,
    )
    pipe = HandoffPipeline(rt, use_uma=True)
    pipe.add_op("s0", shared_ex, ["x0", "w0"], ["x1"], scalars={"scale": 1.0})
    pipe.add_op("s1", shared_ex, ["x1", "w1"], ["x2"], scalars={"scale": 2.0})
    pipe.add_op("s2", shared_ex, ["x2", "w2"], ["x3"], scalars={"scale": 0.5})

    pipe.prepare_uma({"x0": x0, "w0": w0, "w1": w1, "w2": w2})
    pipe.calibrate(warmup=1, runs=2)

    res_cpu = pipe.run(outputs=["x3"])
    assert res_cpu.num_cpu_only_ops == 3
    ref_cpu = x0 + (w0.float() * 1.0).half() + (w1.float() * 2.0).half() + (w2.float() * 0.5).half()
    torch.testing.assert_close(res_cpu.outputs["x3"], ref_cpu, rtol=1e-2, atol=1e-2)

    res_vk = pipe.run(
        outputs=["x3"],
        op_overrides={
            "s0": {"preempt_after_ms": 0.0, "scalars": {"scale": 1.5}},
            "s2": {"scalars": {"scale": 0.25}},
        },
    )
    assert res_vk.num_preempted_ops == 1
    assert res_vk.num_gpu_sticky_ops == 2
    assert res_vk.final_runtime_state == "gpu_sticky"
    ref_vk = x0 + (w0.float() * 1.5).half() + (w1.float() * 2.0).half() + (w2.float() * 0.25).half()
    torch.testing.assert_close(res_vk.outputs["x3"], ref_vk, rtol=1e-2, atol=1e-2)

    rt.reset()
    res_global = pipe.run(outputs=["x3"], scalars={"scale": 3.0})
    assert res_global.num_cpu_only_ops == 3
    ref_global = x0 + (w0.float() * 3.0).half() + (w1.float() * 3.0).half() + (w2.float() * 3.0).half()
    torch.testing.assert_close(res_global.outputs["x3"], ref_global, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_vulkan
def test_executor_control_scratchpad_reentrancy_and_external_output():
    M, N, K = 128, 128, 128
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=32, block_N=32, block_K=32, dtype="float16", accum_dtype="float32")
    ex = compile_preemptive_tile_handoff(gemm, num_cpu_threads=2)
    uma_args = ex.prepare_uma(A, B)

    # Repeated CPU runs reuse the cached control scratchpad cleanly.
    for _ in range(3):
        uma_args[2].zero_()
        res_cpu = ex.run(*uma_args, use_uma=True)
        assert res_cpu.cpu_tiles == ex.grid_info.total_tiles
        assert res_cpu.gpu_tiles == 0
        torch.testing.assert_close(res_cpu.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # Explicit external preempt_flag triggers immediate handoff without corrupting cached scratchpad.
    ext_flag = torch.tensor([1], dtype=torch.int32)
    uma_args[2].zero_()
    res_flag = ex.run(*uma_args, preempt_flag=ext_flag, use_uma=True)
    assert res_flag.cpu_tiles == 0
    assert res_flag.gpu_tiles == ex.grid_info.total_tiles
    assert res_flag.trigger_reason == "external_flag"
    torch.testing.assert_close(res_flag.output.float(), ref.float(), rtol=1e-2, atol=2e-2)

    # Re-entrant scratchpad acquisition leaves cached ownership intact while serving nested calls.
    held_ctrl, owns = ex._acquire_control_scratchpad()
    assert owns is True
    assert ex._scratch_in_use is True
    try:
        uma_args[2].zero_()
        res_re = ex.run(*uma_args, use_uma=True)
        assert ex._scratch_in_use is True
        assert res_re.cpu_tiles == ex.grid_info.total_tiles
        torch.testing.assert_close(res_re.output.float(), ref.float(), rtol=1e-2, atol=2e-2)
    finally:
        ex._release_control_scratchpad(owns)
    assert ex._scratch_in_use is False
    assert held_ctrl is ex._control_scratchpad

    # Fallback path with external non-UMA CPU tensors copies output back accurately.
    ext_out = torch.empty((M, N), dtype=torch.float16)
    res_ext = ex.run(A, B, ext_out, tile_split=4, use_uma=True)
    assert res_ext.output.data_ptr() == ext_out.data_ptr()
    torch.testing.assert_close(ext_out.float(), ref.float(), rtol=1e-2, atol=2e-2)

    res_in_only = ex.run(A, B, tile_split=4, use_uma=True)
    torch.testing.assert_close(res_in_only.output.float(), ref.float(), rtol=1e-2, atol=2e-2)


@tilelang.testing.requires_vulkan
def test_w4a16_and_w8a16_quantized_gemm_and_kloop_handoff():
    torch.manual_seed(0)
    M, N, K, group_size = 16, 128, 128, 32
    A = (torch.randn((M, K), dtype=torch.float32) / math.sqrt(K)).half()
    W = torch.randn((K, N), dtype=torch.float16) * 0.5
    bias = torch.randn((N,), dtype=torch.float16) * 0.05

    # W4A16 biased prefill + K-loop handoff
    qw4, sc4 = pack_w4a16_weights(W, group_size=group_size)
    assert qw4.shape == (K // 8, N) and qw4.dtype == torch.uint32
    assert sc4.shape == (K // group_size, N) and sc4.dtype == torch.float16
    ref4 = (A.float() @ dequant_w4a16_reference(qw4, sc4, group_size).float() + bias.float()).half()

    ex4 = compile_preemptive_tile_handoff(
        make_w4a16_gemm_kernel(M, N, K, block_M=16, block_N=64, block_K=32, group_size=group_size, has_bias=True),
        enable_kloop_handoff=True,
        num_cpu_threads=2,
    )
    uma4 = ex4.prepare_uma(A, qw4, sc4, bias)
    for kw in ({"tile_split": 2}, {"start_device": "vulkan"}, {"tile_split": 1, "k_split": 2}):
        uma4[-1].zero_()
        res = ex4.run(*uma4, use_uma=True, **kw)
        assert (res.output.float() - ref4.float()).abs().max().item() < 2e-2

    # W4A16 decode M=1, block_M=1
    A1 = (torch.randn((1, K), dtype=torch.float32) / math.sqrt(K)).half()
    ref1 = (A1.float() @ dequant_w4a16_reference(qw4, sc4, group_size).float()).half()
    ex1 = compile_preemptive_tile_handoff(
        make_w4a16_gemm_kernel(1, N, K, block_M=1, block_N=64, block_K=32, group_size=group_size, has_bias=False),
        enable_kloop_handoff=True,
        num_cpu_threads=2,
    )
    uma1 = ex1.prepare_uma(A1, qw4, sc4)
    for kw in ({"tile_split": 2}, {"start_device": "vulkan"}, {"tile_split": 1, "k_split": 2}):
        uma1[-1].zero_()
        res = ex1.run(*uma1, use_uma=True, **kw)
        assert (res.output.float() - ref1.float()).abs().max().item() < 2e-2

    # W8A16 biased prefill + K-loop handoff
    qw8, sc8 = pack_w8a16_weights(W, group_size=group_size)
    assert qw8.shape == (K, N) and qw8.dtype == torch.int8
    ref8 = (A.float() @ dequant_w8a16_reference(qw8, sc8, group_size).float() + bias.float()).half()
    ex8 = compile_preemptive_tile_handoff(
        make_w8a16_gemm_kernel(M, N, K, block_M=16, block_N=64, block_K=32, group_size=group_size, has_bias=True),
        enable_kloop_handoff=True,
        num_cpu_threads=2,
    )
    uma8 = ex8.prepare_uma(A, qw8, sc8, bias)
    for kw in ({"tile_split": 2}, {"start_device": "vulkan"}, {"tile_split": 1, "k_split": 2}):
        uma8[-1].zero_()
        res = ex8.run(*uma8, use_uma=True, **kw)
        assert (res.output.float() - ref8.float()).abs().max().item() < 2e-2


@tilelang.testing.requires_vulkan
def test_rope_kernel_cpu_vulkan_and_dynamic_pos_offset():
    torch.manual_seed(0)
    B, H, S, D, MaxPos = 1, 4, 3, 64, 64
    cos_t, sin_t = precompute_rope_tables(MaxPos, D, rope_theta=1000000.0, dtype="float32")
    assert cos_t.shape == (MaxPos, D // 2) and cos_t.dtype == torch.float32
    x = torch.randn((B, H, S, D), dtype=torch.float16)

    ex = compile_preemptive_tile_handoff(make_rope_kernel(B, H, S, D, max_seq_len=MaxPos), num_cpu_threads=2)
    pipe = HandoffPipeline(HandoffRuntime(), use_uma=True)
    pipe.add_op("rope", ex, ["x", "cos", "sin"], ["y"], scalars={"pos_offset": 0})
    pipe.prepare_uma({"x": x, "cos": cos_t, "sin": sin_t})
    pipe.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0})

    for pos in (0, 19):
        ref = apply_rope_reference(x, cos_t, sin_t, pos_offset=pos)
        for ov in ({"tile_split": ex.grid_info.total_tiles}, {"start_device": "vulkan"}):
            res = pipe.run(outputs=["y"], scalars={"pos_offset": pos}, op_overrides={"rope": ov})
            torch.testing.assert_close(res.outputs["y"].float(), ref.float(), rtol=5e-3, atol=5e-3)
    pipe.close()


@tilelang.testing.requires_vulkan
def test_native_cpp_pipeline_runner_parity_and_lifecycle():
    assert has_native_handoff_pipeline() is True
    M, N = 64, 64
    block_M, block_N = 32, 32

    @T.prim_func
    def scaled_add(X: T.Tensor((M, N), "float16"), W: T.Tensor((M, N), "float16"), scale: T.float32):
        Y = T.empty((M, N), "float16")
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=64) as (bx, by):
            for i, j in T.Parallel(block_M, block_N):
                Y[by * block_M + i, bx * block_N + j] = X[by * block_M + i, bx * block_N + j] + T.cast(
                    T.cast(W[by * block_M + i, bx * block_N + j], "float32") * scale,
                    "float16",
                )
        return Y

    torch.manual_seed(0)
    x0 = torch.randn((M, N), dtype=torch.float16) * 0.25
    w0 = torch.randn((M, N), dtype=torch.float16) * 0.25
    w1 = torch.randn((M, N), dtype=torch.float16) * 0.25
    w2 = torch.randn((M, N), dtype=torch.float16) * 0.25

    shared_ex = compile_preemptive_tile_handoff(scaled_add, num_cpu_threads=2)

    def _make_pipe(native_flag: bool | str):
        rt = HandoffRuntime(
            policy=AdaptiveHandoffPolicy(mode="slowdown", min_cpu_ms_for_handoff=0.0),
            sticky_on_deadline=True,
            min_sticky_ops=1,
            sticky_cooldown_ms=5000.0,
            max_sticky_cooldown_ms=5000.0,
            batch_vulkan_ops=True,
        )
        pipe = HandoffPipeline(rt, use_uma=True, use_native_runner=native_flag)
        pipe.add_op("s0", shared_ex, ["x0", "w0"], ["x1"], scalars={"scale": 1.0})
        pipe.add_op("s1", shared_ex, ["x1", "w1"], ["x2"], scalars={"scale": 2.0})
        pipe.add_op("s2", shared_ex, ["x2", "w2"], ["x3"], scalars={"scale": 0.5})
        pipe.prepare_uma({"w0": w0, "w1": w1, "w2": w2})
        return rt, pipe

    # Verify lazy calibration before input copy does not overwrite caller inputs on C++ runner.
    fresh_ex = compile_preemptive_tile_handoff(scaled_add, num_cpu_threads=2)
    lazy_pipe = HandoffPipeline(HandoffRuntime(), use_uma=True, use_native_runner=True)
    lazy_pipe.add_op("s0", fresh_ex, ["x0", "w0"], ["x1"], scalars={"scale": 1.5})
    lazy_pipe.prepare_uma({"w0": w0})
    res_lazy = lazy_pipe.run(inputs={"x0": x0}, outputs=["x1"])
    ref_lazy = x0 + (w0.float() * 1.5).half()
    torch.testing.assert_close(res_lazy.outputs["x1"], ref_lazy, rtol=1e-2, atol=1e-2)
    lazy_pipe.close()

    rt_py, pipe_py = _make_pipe(False)
    rt_cpp, pipe_cpp = _make_pipe(True)
    pipe_py.calibrate(warmup=1, runs=2)
    pipe_cpp.calibrate(warmup=1, runs=2)

    for step_inputs, kwargs in [
        ({"x0": x0}, {"outputs": ["x3"]}),
        (
            {"x0": x0},
            {
                "outputs": ["x3"],
                "op_overrides": {
                    "s0": {"preempt_after_ms": 0.0, "scalars": {"scale": 1.5}},
                    "s2": {"scalars": {"scale": 0.25}},
                },
            },
        ),
        ({"x0": x0 * 0.5}, {"outputs": ["x3"], "scalars": {"scale": -1.25}}),
    ]:
        r_py = pipe_py.run(inputs=step_inputs, **kwargs)
        r_cpp = pipe_cpp.run(inputs=step_inputs, **kwargs)
        assert r_cpp.num_cpu_only_ops == r_py.num_cpu_only_ops
        assert r_cpp.num_preempted_ops == r_py.num_preempted_ops
        assert r_cpp.num_gpu_sticky_ops == r_py.num_gpu_sticky_ops
        assert r_cpp.final_runtime_state == r_py.final_runtime_state
        assert len(r_cpp.op_records) == len(r_py.op_records)
        torch.testing.assert_close(r_cpp.outputs["x3"], r_py.outputs["x3"], rtol=1e-2, atol=1e-2)

    r_norec = pipe_cpp.run(inputs={"x0": x0}, outputs=["x3"], return_op_records=False)
    assert r_norec.op_records == []
    assert r_norec.final_runtime_state == "gpu_sticky"
    assert r_norec.num_gpu_sticky_ops == 3

    # Auto fallback when use_native_monitor=False; explicit True must fail loudly on unsupported overrides.
    rt_cpp.reset()
    auto_pipe = HandoffPipeline(rt_cpp, use_uma=True, use_native_runner="auto")
    auto_pipe.add_op("s0", shared_ex, ["x0", "w0"], ["x1"], scalars={"scale": 1.0})
    auto_pipe.prepare_uma({"x0": x0, "w0": w0})
    assert auto_pipe._can_use_native_runner(AdaptiveHandoffPolicy(use_native_monitor=False), None) is False
    assert auto_pipe._can_use_native_runner(None, {"s0": {"cost_model": HandoffCostModel(4, 1.0, 0.2, 0.5, "uma")}}) is False

    with pytest.raises(ValueError):
        pipe_cpp.run(outputs=["x3"], op_overrides={"s0": {"cost_model": HandoffCostModel(4, 1.0, 0.2, 0.5, "uma")}})
    with pytest.raises(ValueError):
        pipe_cpp.run(outputs=["x3"], policy=AdaptiveHandoffPolicy(use_native_monitor=False))

    pipe_cpp.close()
    assert pipe_cpp._native_pipeline_id is None
    pipe_py.close()
    auto_pipe.close()


@tilelang.testing.requires_vulkan
def test_gguf_loader_roundtrip_q4_0_and_bpe_tokenizer(tmp_path: Path):
    loader_path = Path(__file__).resolve().parents[3] / "benchmark" / "handoff" / "gguf_loader.py"
    spec = importlib.util.spec_from_file_location("tl_test_gguf_loader", loader_path)
    assert spec is not None and spec.loader is not None
    gguf_mod = importlib.util.module_from_spec(spec)
    sys_modules_key = "tl_test_gguf_loader"
    import sys

    sys.modules[sys_modules_key] = gguf_mod
    try:
        spec.loader.exec_module(gguf_mod)
    finally:
        sys.modules.pop(sys_modules_key, None)

    torch.manual_seed(0)
    K, N = 64, 64
    w_q4_src = np.random.RandomState(0).normal(0.0, 0.4, size=(N, K)).astype(np.float32)
    w_q8_src = np.random.RandomState(1).normal(0.0, 0.4, size=(N, K)).astype(np.float32)
    norm_f32 = np.linspace(0.5, 1.5, num=K, dtype=np.float32)
    bias_f16 = np.linspace(-0.1, 0.1, num=N, dtype=np.float16)

    tokens = [
        "<|endoftext|>",
        "H",
        "e",
        "l",
        "o",
        "He",
        "llo",
        "Hel",
        "lo",
        "Hello",
        "Ġworld",
        "Ġ",
        "w",
        "r",
        "d",
        "wor",
        "ld",
        "world",
        "1",
        "7",
        "2",
        "5",
    ]
    merges = ["H e", "l o", "He l", "Hel lo", "Ġ w", "o r", "l d", "wor ld", "Ġ world"]
    token_types = [3] + [1] * (len(tokens) - 1)
    emb_q4 = np.random.RandomState(2).normal(0.0, 0.3, size=(4, K)).astype(np.float32)
    emb_f16 = np.random.RandomState(3).normal(0.0, 0.3, size=(4, K)).astype(np.float16)
    gguf_path = tmp_path / "synthetic_qwen2.gguf"
    gguf_mod.write_synthetic_gguf(
        gguf_path,
        metadata={
            "general.architecture": "qwen2",
            "general.quantization_version": 2,
            "qwen2.embedding_length": K,
            "qwen2.feed_forward_length": 128,
            "qwen2.block_count": 1,
            "qwen2.attention.head_count": 2,
            "qwen2.attention.head_count_kv": 1,
            "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen2.rope.freq_base": 1000000.0,
            "qwen2.context_length": 512,
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.merges": merges,
            "tokenizer.ggml.token_type": token_types,
            "tokenizer.ggml.bos_token_id": 0,
            "tokenizer.ggml.eos_token_id": 0,
        },
        tensors={
            "blk.0.attn_q.weight": {"data": w_q4_src, "ggml_type": "Q4_0"},
            "blk.0.ffn_gate.weight": {"data": w_q8_src, "ggml_type": "Q8_0"},
            "output_norm.weight": {"data": norm_f32, "ggml_type": "F32"},
            "blk.0.attn_q.bias": {"data": bias_f16, "ggml_type": "F16"},
            "token_embd.weight": {"data": emb_q4, "ggml_type": "Q4_0"},
            "token_embd_f16.weight": {"data": emb_f16, "ggml_type": "F16"},
        },
    )

    with gguf_mod.GGUFFile(gguf_path) as gf:
        assert gf.version == 3
        cfg = gf.extract_model_config()
        assert cfg["architecture"] == "qwen2"
        assert cfg["hidden_size"] == K and cfg["intermediate_size"] == 128 and cfg["num_hidden_layers"] == 1
        assert cfg["num_attention_heads"] == 2 and cfg["num_key_value_heads"] == 1 and cfg["head_dim"] == 32

        torch.testing.assert_close(gf.load_tensor_f32("output_norm.weight"), torch.from_numpy(norm_f32))
        torch.testing.assert_close(gf.load_tensor_f16("blk.0.attn_q.bias"), torch.from_numpy(bias_f16))
        assert (gf.load_tensor_f32("blk.0.ffn_gate.weight").numpy() - w_q8_src).__abs__().max() < 1e-2

        # Bit-exact repacking between GGUF Q4_0 loader and load_tensor_f32
        deq_direct = gf.load_tensor_f32("blk.0.attn_q.weight").half().T.contiguous()
        qw, sc = gf.load_linear_w4a16("blk.0.attn_q.weight", group_size=32)
        deq_repacked = dequant_w4a16_reference(qw, sc, group_size=32)
        torch.testing.assert_close(deq_repacked, deq_direct, rtol=0.0, atol=0.0)

        # Bit-exact repacking between GGUF Q8_0 loader and load_tensor_f32
        deq_q8_direct = gf.load_tensor_f32("blk.0.ffn_gate.weight").half().T.contiguous()
        qw8, sc8 = gf.load_linear_w8a16("blk.0.ffn_gate.weight", group_size=32)
        deq_q8_repacked = dequant_w8a16_reference(qw8, sc8, group_size=32)
        torch.testing.assert_close(deq_q8_repacked, deq_q8_direct, rtol=0.0, atol=0.0)

        # Row-wise embedding lookup matches full tensor dequantization across Q4_0 / Q8_0 / F16
        full_emb_q4 = gf.load_tensor_f16("token_embd.weight")
        torch.testing.assert_close(gf.lookup_embedding_f16([3, 1, 2], "token_embd.weight"), full_emb_q4[[3, 1, 2]])
        full_emb_q8 = gf.load_tensor_f16("blk.0.ffn_gate.weight")
        torch.testing.assert_close(gf.lookup_embedding_f16([0, 7, 63], "blk.0.ffn_gate.weight"), full_emb_q8[[0, 7, 63]])
        torch.testing.assert_close(gf.lookup_embedding_f16([2, 0], "token_embd_f16.weight"), torch.from_numpy(emb_f16[[2, 0]]))

        tok = gguf_mod.SimpleBPETokenizer.from_gguf(gf)
        encoded = tok.encode("Hello world", add_bos=True)
        assert encoded[0] == 0
        assert "Hello world" in tok.decode(encoded, skip_special_tokens=True)
        assert tok.encode("17") == [tok.token_to_id["1"], tok.token_to_id["7"]]
        assert 0 in tok.stop_token_ids

        # Execute repacked Q4_0 weights on Vulkan + CPU W4A16 handoff kernel
        A = torch.randn((16, K), dtype=torch.float16) * 0.25
        bias_t = gf.load_tensor_f16("blk.0.attn_q.bias")
        ref = (A.float() @ deq_repacked.float() + bias_t.float()).half()
        ex = compile_preemptive_tile_handoff(
            make_w4a16_gemm_kernel(16, N, K, block_M=16, block_N=32, block_K=32, group_size=32, has_bias=True),
            num_cpu_threads=2,
        )
        uma = ex.prepare_uma(A, qw, sc, bias_t)
        res_vk = ex.run(*uma, use_uma=True, start_device="vulkan")
        assert (res_vk.output.float() - ref.float()).abs().max().item() < 2e-2


@tilelang.testing.requires_vulkan
def test_w4a16_and_w8a16_gemv_kernels_and_kloop_handoff():
    torch.manual_seed(0)
    K, N1, N2, group_size = 512, 64, 64, 32
    A = (torch.randn((1, K), dtype=torch.float32) / math.sqrt(K)).half()
    W1 = torch.randn((K, N1), dtype=torch.float16) * 0.4
    W2 = torch.randn((K, N2), dtype=torch.float16) * 0.4
    qw1, sc1 = pack_w4a16_weights(W1, group_size=group_size)
    qw2, sc2 = pack_w4a16_weights(W2, group_size=group_size)
    qw_cat, sc_cat = concat_w4a16_weights([(qw1, sc1), (qw2, sc2)])
    N = N1 + N2
    bias = torch.randn((N,), dtype=torch.float16) * 0.05
    ref4 = (A.float() @ dequant_w4a16_reference(qw_cat, sc_cat, group_size).float() + bias.float()).half()

    for kt, bN, out_dt in [(4, 32, "float16"), (1, 16, "float32"), (8, 16, "float16")]:
        ex = compile_preemptive_tile_handoff(
            make_w4a16_gemv_kernel(N, K, block_N=bN, k_threads=kt, group_size=group_size, out_dtype=out_dt, has_bias=True),
            enable_kloop_handoff=True,
            num_cpu_threads=4,
        )
        uma = ex.prepare_uma(A, qw_cat, sc_cat, bias)
        for kw in (
            {"tile_split": ex.grid_info.total_tiles},
            {"start_device": "vulkan"},
            {"tile_split": 1, "k_split": ex.reduction_info.num_k_steps // 2},
            {"preempt_after_ms": 0.0},
        ):
            res = ex.run(*uma, use_uma=True, **kw)
            assert str(res.output.dtype).removeprefix("torch.") == out_dt
            assert (res.output.float() - ref4.float()).abs().max().item() < 2e-2

    # W8A16 GEMV (unbiased, out_dtype=float32) across CPU, Vulkan, and K-split
    qw8, sc8 = pack_w8a16_weights(W1, group_size=group_size)
    ref8 = A.float() @ dequant_w8a16_reference(qw8, sc8, group_size).float()
    ex8 = compile_preemptive_tile_handoff(
        make_w8a16_gemv_kernel(N1, K, k_threads=4, group_size=group_size, out_dtype="float32", has_bias=False),
        enable_kloop_handoff=True,
        num_cpu_threads=4,
    )
    uma8 = ex8.prepare_uma(A, qw8, sc8)
    for kw in ({"tile_split": ex8.grid_info.total_tiles}, {"start_device": "vulkan"}, {"tile_split": 1, "k_split": 2}):
        res8 = ex8.run(*uma8, use_uma=True, **kw)
        assert res8.output.dtype == torch.float32
        assert (res8.output - ref8).abs().max().item() < 2e-2


@tilelang.testing.requires_vulkan
def test_fused_llm_ops_cpu_vulkan_and_handoff():
    torch.manual_seed(0)

    # 1. RMSNorm + Fused Residual+RMSNorm
    M, D = 4, 192
    x = torch.randn((M, D), dtype=torch.float16) * 0.4
    delta = torch.randn((M, D), dtype=torch.float16) * 0.4
    w = torch.randn((D,), dtype=torch.float16) + 1.0
    ref_res = (x.float() + delta.float()).half()
    ref_norm = (ref_res.float() * torch.rsqrt(ref_res.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).half()

    ex_rms = compile_preemptive_tile_handoff(make_rmsnorm_kernel(M, D), num_cpu_threads=2)
    uma_rms = ex_rms.prepare_uma(ref_res, w)
    for kw in ({"tile_split": ex_rms.grid_info.total_tiles}, {"start_device": "vulkan"}):
        assert (ex_rms.run(*uma_rms, use_uma=True, **kw).output.float() - ref_norm.float()).abs().max().item() < 2e-3

    ex_rr = compile_preemptive_tile_handoff(make_fused_res_rmsnorm_kernel(M, D), num_cpu_threads=2)
    assert len(ex_rr.grid_info.out_indices) == 2
    uma_rr = ex_rr.prepare_uma(x, delta, w)
    for kw in ({"tile_split": ex_rr.grid_info.total_tiles}, {"start_device": "vulkan"}, {"tile_split": 2}):
        res_rr = ex_rr.run(*uma_rr, use_uma=True, **kw)
        assert (res_rr.outputs[0].float() - ref_res.float()).abs().max().item() < 1e-3
        assert (res_rr.outputs[1].float() - ref_norm.float()).abs().max().item() < 2e-3

    # 2. Fused QKV split + RoPE + KV-append + Fused SwiGLU
    B, Hq, Hkv, S, MaxSkv, head_dim = 1, 6, 2, 3, 64, 64
    pos_offset = 17
    cos_t, sin_t = precompute_rope_tables(MaxSkv, head_dim)
    qkv = torch.randn((B * S, (Hq + 2 * Hkv) * head_dim), dtype=torch.float16)
    ex_qrk = compile_preemptive_tile_handoff(make_fused_qkv_rope_kv_append_kernel(B, Hq, Hkv, S, MaxSkv, head_dim), num_cpu_threads=2)
    assert len(ex_qrk.grid_info.out_indices) == 3
    uma_qrk = ex_qrk.prepare_uma(qkv, cos_t, sin_t, pos_offset)
    q_ref = apply_rope_reference(qkv[:, : Hq * head_dim].view(B, S, Hq, head_dim).transpose(1, 2).contiguous(), cos_t, sin_t, pos_offset)
    k_ref = apply_rope_reference(
        qkv[:, Hq * head_dim : (Hq + Hkv) * head_dim].view(B, S, Hkv, head_dim).transpose(1, 2).contiguous(),
        cos_t,
        sin_t,
        pos_offset,
    )
    v_ref = qkv[:, (Hq + Hkv) * head_dim :].view(B, S, Hkv, head_dim).transpose(1, 2).contiguous()
    for kw in ({"tile_split": ex_qrk.grid_info.total_tiles}, {"start_device": "vulkan"}, {"tile_split": 5}):
        res_qrk = ex_qrk.run(*uma_qrk, use_uma=True, **kw)
        assert (res_qrk.outputs[0].float() - q_ref.float()).abs().max().item() < 5e-3
        assert (res_qrk.outputs[1][:, :, pos_offset : pos_offset + S, :].float() - k_ref.float()).abs().max().item() < 5e-3
        assert (res_qrk.outputs[2][:, :, pos_offset : pos_offset + S, :].float() - v_ref.float()).abs().max().item() < 1e-4

    I = 128
    gu = torch.randn((M, 2 * I), dtype=torch.float16) * 0.5
    ref_swi = (torch.nn.functional.silu(gu[:, :I].float()) * gu[:, I:].float()).half()
    ex_swi = compile_preemptive_tile_handoff(make_fused_swiglu_kernel(M, I, bm=2, bn=64), num_cpu_threads=2)
    uma_swi = ex_swi.prepare_uma(gu)
    for kw in ({"tile_split": ex_swi.grid_info.total_tiles}, {"start_device": "vulkan"}):
        assert (ex_swi.run(*uma_swi, use_uma=True, **kw).output.float() - ref_swi.float()).abs().max().item() < 2e-3

    # 3. Early-skip causal KV attention for chunked Prefill (Sq=16 at kv_len=48) & Decode (Sq=1) including K-loop split
    MaxSkv_a = 128
    K_cache = torch.randn((B, Hkv, MaxSkv_a, head_dim), dtype=torch.float16) * 0.2
    V_cache = torch.randn((B, Hkv, MaxSkv_a, head_dim), dtype=torch.float16) * 0.2
    for Sq_a, bm_a, bn_a, kv_len_a in [(16, 16, 32, 48), (1, 1, 32, 49)]:
        Q_a = torch.randn((B, Hq, Sq_a, head_dim), dtype=torch.float16) * 0.2
        Kg = K_cache[:, :, :kv_len_a, :].repeat_interleave(Hq // Hkv, dim=1)
        Vg = V_cache[:, :, :kv_len_a, :].repeat_interleave(Hq // Hkv, dim=1)
        qp = torch.arange(kv_len_a - Sq_a, kv_len_a)[:, None]
        kp = torch.arange(0, kv_len_a)[None, :]
        sc = torch.einsum("bhqd,bhkd->bhqk", Q_a.float(), Kg.float()) / math.sqrt(head_dim)
        sc = sc.masked_fill(kp > qp, float("-inf"))
        ref_att = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc, dim=-1), Vg.float()).half()

        ex_att = compile_preemptive_tile_handoff(
            make_decode_kv_attention_kernel(B, Hq, Hkv, Sq_a, MaxSkv_a, head_dim, block_M=bm_a, block_N=bn_a),
            enable_kloop_handoff=True,
            num_cpu_threads=2,
        )
        uma_att = ex_att.prepare_uma(Q_a, K_cache, V_cache, kv_len_a)
        for kw in ({"tile_split": ex_att.grid_info.total_tiles}, {"start_device": "vulkan"}, {"tile_split": 1, "k_split": 1}):
            res_att = ex_att.run(*uma_att, use_uma=True, **kw)
            assert (res_att.output.float() - ref_att.float()).abs().max().item() < 2e-2


@tilelang.testing.requires_vulkan
def test_cross_pipeline_shared_uma_slots_and_kv_handoff():
    torch.manual_seed(0)
    B, Hq, Hkv, D, MaxSkv = 1, 4, 2, 64, 64
    S_pre = 8
    cos_t, sin_t = precompute_rope_tables(MaxSkv, D)

    ex_qkv_pre = compile_preemptive_tile_handoff(make_fused_qkv_rope_kv_append_kernel(B, Hq, Hkv, S_pre, MaxSkv, D), num_cpu_threads=2)
    ex_att_pre = compile_preemptive_tile_handoff(
        make_decode_kv_attention_kernel(B, Hq, Hkv, S_pre, MaxSkv, D, block_M=S_pre, block_N=16),
        enable_kloop_handoff=True,
        num_cpu_threads=2,
    )
    ex_qkv_dec = compile_preemptive_tile_handoff(make_fused_qkv_rope_kv_append_kernel(B, Hq, Hkv, 1, MaxSkv, D), num_cpu_threads=2)
    ex_att_dec = compile_preemptive_tile_handoff(
        make_decode_kv_attention_kernel(B, Hq, Hkv, 1, MaxSkv, D, block_M=1, block_N=16),
        enable_kloop_handoff=True,
        num_cpu_threads=2,
    )

    shared_pool = alloc_shared_uma_slots(
        {
            "cos": cos_t,
            "sin": sin_t,
            "k_cache": torch.zeros((B, Hkv, MaxSkv, D), dtype=torch.float16),
            "v_cache": torch.zeros((B, Hkv, MaxSkv, D), dtype=torch.float16),
        }
    )

    for use_native in (False, True):
        rt = HandoffRuntime(
            batch_vulkan_ops=True,
            sticky_on_deadline=True,
            min_sticky_ops=1,
            sticky_cooldown_ms=1000.0,
            max_sticky_cooldown_ms=1000.0,
        )
        pipe_pre = HandoffPipeline(rt, use_uma=True, use_native_runner=use_native)
        pipe_pre.add_op("qkv", ex_qkv_pre, ["qkv_in", "cos", "sin"], ["q_rot", "k_cache", "v_cache"], scalars={"pos_offset": 0})
        pipe_pre.add_op("attn", ex_att_pre, ["q_rot", "k_cache", "v_cache"], ["attn_out"], scalars={"kv_len": S_pre})

        pipe_dec = HandoffPipeline(rt, use_uma=True, use_native_runner=use_native)
        pipe_dec.add_op("qkv", ex_qkv_dec, ["qkv_in", "cos", "sin"], ["q_rot", "k_cache", "v_cache"], scalars={"pos_offset": S_pre})
        pipe_dec.add_op("attn", ex_att_dec, ["q_rot", "k_cache", "v_cache"], ["attn_out"], scalars={"kv_len": S_pre + 1})
        pipe_dec.alias("attn_flat", "attn_out", (1, Hq * D))

        # Validation checks on prepare_uma(shared_slots=...) and export_uma_slots()
        with pytest.raises(RuntimeError):
            pipe_pre.export_uma_slots()
        with pytest.raises(KeyError):
            pipe_dec.prepare_uma(shared_slots={**shared_pool, "nonexistent_slot": shared_pool["cos"]})
        with pytest.raises(ValueError):
            pipe_dec.prepare_uma(shared_slots={"attn_flat": shared_pool["cos"]})
        with pytest.raises(ValueError):
            bad_pair = alloc_uma_tensor_pair((1, 4), "float16")
            pipe_dec.prepare_uma(shared_slots={"k_cache": bad_pair})
        with pytest.raises(TypeError):
            pipe_dec.prepare_uma(shared_slots={"k_cache": cos_t})  # type: ignore[dict-item]

        pipe_pre.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)
        exported = pipe_pre.export_uma_slots(["cos", "sin", "k_cache", "v_cache"])
        pipe_dec.prepare_uma(shared_slots=exported)

        assert pipe_pre.get_tensor("k_cache").cpu_tensor.data_ptr() == shared_pool["k_cache"].cpu_tensor.data_ptr()
        assert pipe_dec.get_tensor("k_cache").cpu_tensor.data_ptr() == pipe_pre.get_tensor("k_cache").cpu_tensor.data_ptr()
        assert pipe_dec.get_tensor("v_cache").cpu_tensor.data_ptr() == pipe_pre.get_tensor("v_cache").cpu_tensor.data_ptr()

        cal_models = pipe_pre.calibrate(warmup=1, runs=1, scalars={"pos_offset": 0, "kv_len": S_pre}, unique_executors=True)
        assert set(cal_models.keys()) == {"qkv", "attn"}
        pipe_dec.calibrate(warmup=1, runs=1, scalars={"pos_offset": 0, "kv_len": 1}, unique_executors=True)

        shared_pool["k_cache"].cpu_tensor.zero_()
        shared_pool["v_cache"].cpu_tensor.zero_()
        rt.reset()

        qkv_pre = torch.randn((S_pre, (Hq + 2 * Hkv) * D), dtype=torch.float16) * 0.25
        qkv_dec = torch.randn((1, (Hq + 2 * Hkv) * D), dtype=torch.float16) * 0.25

        # Prefill runs on Vulkan via preemption and writes directly into shared_pool KV cache; Decode continues seamlessly on Vulkan/CPU.
        res_pre = pipe_pre.run(
            {"qkv_in": qkv_pre},
            outputs=["attn_out"],
            scalars={"pos_offset": 0, "kv_len": S_pre},
            op_overrides={"qkv": {"preempt_after_ms": 0.0}},
        )
        res_dec = pipe_dec.run(
            {"qkv_in": qkv_dec},
            outputs=["attn_flat"],
            scalars={"pos_offset": S_pre, "kv_len": S_pre + 1},
        )

        # Exact PyTorch reference across the concatenated S_pre + 1 sequence
        qkv_all = torch.cat([qkv_pre, qkv_dec], dim=0)
        q_all = apply_rope_reference(qkv_all[:, : Hq * D].view(1, S_pre + 1, Hq, D).transpose(1, 2).contiguous(), cos_t, sin_t, 0)
        k_all = apply_rope_reference(
            qkv_all[:, Hq * D : (Hq + Hkv) * D].view(1, S_pre + 1, Hkv, D).transpose(1, 2).contiguous(), cos_t, sin_t, 0
        )
        v_all = qkv_all[:, (Hq + Hkv) * D :].view(1, S_pre + 1, Hkv, D).transpose(1, 2).contiguous()
        kg = k_all.repeat_interleave(Hq // Hkv, dim=1)
        vg = v_all.repeat_interleave(Hq // Hkv, dim=1)
        mask = torch.tril(torch.ones((S_pre + 1, S_pre + 1), dtype=torch.bool))
        sc_ref = torch.einsum("bhqd,bhkd->bhqk", q_all.float(), kg.float()) / math.sqrt(D)
        att_ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc_ref.masked_fill(~mask, float("-inf")), dim=-1), vg.float()).half()

        torch.testing.assert_close(res_pre.outputs["attn_out"], att_ref[:, :, :S_pre, :], rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(res_dec.outputs["attn_flat"], att_ref[:, :, S_pre:, :].reshape(1, Hq * D), rtol=2e-2, atol=2e-2)

        pipe_pre.close()
        pipe_dec.close()


@tilelang.testing.requires_vulkan
def test_subms_op_does_not_poison_runtime_gpu_ema():
    assert has_native_handoff_pipeline() is True
    M = N = K = 64
    torch.manual_seed(0)
    A = torch.randn((M, K), dtype=torch.float16) * 0.25
    B = torch.randn((K, N), dtype=torch.float16) * 0.25

    ex = compile_preemptive_tile_handoff(
        _make_gemm_kernel(M, N, K, block_M=32, block_N=32, block_K=32, dtype="float16", accum_dtype="float32"),
        num_cpu_threads=2,
    )
    eff_threads = ex._resolve_active_threads(None)
    uma_args = ex.prepare_uma(A, B)

    def _reset_subms_model() -> HandoffCostModel:
        m = HandoffCostModel(
            total_steps=ex.total_steps,
            cpu_base_ms=10.0,
            vk_fixed_ms=0.0,
            vk_full_ms=0.12,
            mode="uma",
        )
        ex._cost_models[("uma", eff_threads)] = m
        return m

    # Warm up Vulkan once before timing assertions.
    _reset_subms_model()
    ex.run(*uma_args, use_uma=True, start_device="vulkan")

    # 1. Default min_gpu_ema_vk_ms=2.0 ignores sub-threshold op (vk_full_ms=0.12) in both Python and C++ NativePipeline.
    model_py_default = _reset_subms_model()
    rt_py_default = HandoffRuntime(batch_vulkan_ops=True)
    assert rt_py_default.min_gpu_ema_vk_ms == pytest.approx(2.0)
    rt_py_default.run_op("gemm", ex, *uma_args, use_uma=True, start_device="vulkan")
    assert model_py_default.num_gpu_observations == 0
    assert rt_py_default.gpu_slowdown_ema == pytest.approx(1.0)

    model_cpp_default = _reset_subms_model()
    rt_cpp_default = HandoffRuntime(batch_vulkan_ops=True)
    pipe_cpp_default = HandoffPipeline(rt_cpp_default, use_uma=True, use_native_runner=True)
    pipe_cpp_default.add_op("gemm", ex, ["A", "B"], ["C"])
    pipe_cpp_default.prepare_uma({"A": A, "B": B})
    pipe_cpp_default.run(outputs=["C"], op_overrides={"gemm": {"start_device": "vulkan"}})
    assert model_cpp_default.num_gpu_observations == 0
    assert rt_cpp_default.gpu_slowdown_ema == pytest.approx(1.0)
    pipe_cpp_default.close()

    # 2. Lowering min_gpu_ema_vk_ms=0.05 enables online GPU EMA updates for vk_full_ms=0.12 on both paths.
    model_py_low = _reset_subms_model()
    rt_py_low = HandoffRuntime(batch_vulkan_ops=True, min_gpu_ema_vk_ms=0.05)
    rt_py_low.run_op("gemm", ex, *uma_args, use_uma=True, start_device="vulkan")
    assert model_py_low.num_gpu_observations >= 1
    assert rt_py_low.gpu_slowdown_ema == pytest.approx(model_py_low.gpu_slowdown_ema)

    model_cpp_low = _reset_subms_model()
    rt_cpp_low = HandoffRuntime(batch_vulkan_ops=True, min_gpu_ema_vk_ms=0.05)
    pipe_cpp_low = HandoffPipeline(rt_cpp_low, use_uma=True, use_native_runner=True)
    pipe_cpp_low.add_op("gemm", ex, ["A", "B"], ["C"])
    pipe_cpp_low.prepare_uma({"A": A, "B": B})
    pipe_cpp_low.run(outputs=["C"], op_overrides={"gemm": {"start_device": "vulkan"}})
    assert model_cpp_low.num_gpu_observations >= 1
    assert rt_cpp_low.gpu_slowdown_ema == pytest.approx(model_cpp_low.gpu_slowdown_ema)
    pipe_cpp_low.close()


def _load_gpu_interference_module():
    mod_path = Path(__file__).resolve().parents[3] / "benchmark" / "handoff" / "gpu_interference.py"
    spec = importlib.util.spec_from_file_location("tilelang_handoff_gpu_interference", str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@tilelang.testing.requires_vulkan
def test_uma_batched_calibration_subms_and_single_tile():
    torch.manual_seed(0)
    ex_rms = compile_preemptive_tile_handoff(make_rmsnorm_kernel(1, 896), num_cpu_threads=1)
    x_rms = torch.randn((1, 896), dtype=torch.float16) * 0.25
    w_rms = torch.ones((896,), dtype=torch.float16)
    uma_rms = ex_rms.prepare_uma(x_rms, w_rms)
    m_rms = ex_rms.calibrate(*uma_rms, use_uma=True, warmup=2, runs=3)
    assert 0.002 <= m_rms.vk_full_ms < 0.5
    assert m_rms.vk_fixed_ms >= 0.0

    N, K, group_size = 896, 896, 32
    A = (torch.randn((1, K), dtype=torch.float32) / math.sqrt(K)).half()
    W = torch.randn((K, N), dtype=torch.float16) * 0.25
    qw, sc = pack_w4a16_weights(W, group_size=group_size)
    ex_gemv = compile_preemptive_tile_handoff(
        make_w4a16_gemv_kernel(N, K, group_size=group_size, has_bias=False),
        enable_kloop_handoff=True,
        num_cpu_threads=4,
    )
    uma_gemv = ex_gemv.prepare_uma(A, qw, sc)
    m_gemv = ex_gemv.calibrate(*uma_gemv, use_uma=True, warmup=2, runs=3)
    assert 0.002 <= m_gemv.vk_full_ms < 0.5
    assert m_gemv.vk_fixed_ms >= 0.0

    rt = HandoffRuntime(batch_vulkan_ops=True)
    pipe = HandoffPipeline(rt, use_uma=True, use_native_runner=True)
    cur = "x"
    for i in range(8):
        nxt = f"h{i}"
        pipe.add_op(f"g{i}", ex_gemv, [cur, "qw", "sc"], [nxt])
        cur = nxt
    pipe.prepare_uma({"x": A, "qw": qw, "sc": sc})
    models = pipe.calibrate(warmup=1, runs=2, unique_executors=True)
    assert 0.1 <= pipe._vk_batch_scale <= 4.0
    assert 0.1 <= pipe._cpu_batch_scale <= 4.0
    scaled_vk_ms = sum(models[op.name].vk_full_ms for op in pipe._ops) * pipe._vk_batch_scale
    assert 0.01 < scaled_vk_ms < 5.0
    pipe.close()


@tilelang.testing.requires_vulkan
@pytest.mark.parametrize("use_native", [False, True])
def test_batch_gpu_ema_degradation_backoff_and_recovery_parity(use_native: bool):
    M, N, K = 256, 256, 2048
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    ex = compile_preemptive_tile_handoff(gemm, num_cpu_threads=4)
    eff_threads = ex._resolve_active_threads(None)

    def _set_model(*, cpu_base_ms: float, vk_fixed_ms: float, vk_full_ms: float) -> HandoffCostModel:
        m = HandoffCostModel(
            total_steps=ex.total_steps,
            cpu_base_ms=cpu_base_ms,
            vk_fixed_ms=vk_fixed_ms,
            vk_full_ms=vk_full_ms,
            mode="uma",
        )
        ex._cost_models[("uma", eff_threads)] = m
        return m

    rt = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(mode="slowdown", min_cpu_ms_for_handoff=0.0, slowdown_threshold=1.5),
        gpu_degraded_threshold=2.0,
        gpu_recovery_threshold=1.4,
        gpu_cooldown_ms=100.0,
        max_gpu_cooldown_ms=400.0,
        gpu_ema_alpha=1.0,
        min_gpu_ema_vk_ms=0.5,
        min_sticky_ops=100,
        sticky_cooldown_ms=5000.0,
        max_sticky_cooldown_ms=5000.0,
        sticky_on_deadline=True,
        batch_vulkan_ops=True,
    )
    pipe = HandoffPipeline(rt, use_uma=True, use_native_runner=use_native)
    for i in range(8):
        pipe.add_op(f"op{i}", ex, ["x", "w"], [f"h{i}"])
    pipe.prepare_uma({"x": A, "w": B})
    pipe.reset_batch_scales()

    # Warm up Vulkan once so pipeline compilation doesn't skew timing.
    _set_model(cpu_base_ms=50.0, vk_fixed_ms=0.05, vk_full_ms=0.10)
    ex.run(*pipe._prepared_uma_args[0], use_uma=True, start_device="vulkan")

    # 1. Batch execution exceeds expected time (7 * 0.10ms = 0.70ms << actual ~3-5ms) -> degrades GPU & drops to CPU.
    r1 = pipe.run(outputs=["h7"], op_overrides={"op0": {"preempt_after_ms": 0.0}}, return_op_records=True)
    assert r1.final_gpu_state == "degraded"
    assert r1.final_runtime_state == "cpu"
    assert r1.num_gpu_degradations == 1
    assert rt.gpu_slowdown_ema >= 2.0
    assert rt._gpu_backoff_level == 0

    # 2. During GPU cooldown, all ops run on CPU with bypass_gpu_degraded and still update cpu_slowdown_ema.
    r2 = pipe.run(outputs=["h7"], return_op_records=True)
    assert r2.final_gpu_state == "degraded"
    assert r2.num_cpu_only_ops == 8
    assert r2.num_gpu_sticky_ops == 0
    assert all(rec.result.trigger_reason == "bypass_gpu_degraded" for rec in r2.op_records)

    # 3. After cooldown (100ms), bounded probe drains mid-pipeline (at op5, projected=5*0.10=0.50 >= 0.50), fails -> backoff=1 (200ms).
    time.sleep(0.115)
    r3 = pipe.run(outputs=["h7"], op_overrides={"op0": {"preempt_after_ms": 0.0}}, return_op_records=True)
    assert r3.num_gpu_probes == 1
    assert r3.num_gpu_recoveries == 0
    assert r3.final_gpu_state == "degraded"
    assert r3.final_runtime_state == "cpu"
    assert rt._gpu_backoff_level == 1
    assert r3.num_gpu_sticky_ops == 5
    assert r3.num_cpu_only_ops == 2
    assert [rec.result.trigger_reason for rec in r3.op_records[6:]] == ["bypass_gpu_degraded"] * 2

    # 4. At +75ms (<< doubled 200ms cooldown even including CPU run), GPU remains quarantined.
    time.sleep(0.075)
    r4 = pipe.run(outputs=["h7"], return_op_records=False)
    assert r4.final_gpu_state == "degraded"
    assert r4.num_gpu_sticky_ops == 0
    assert r4.num_cpu_only_ops == 8

    # 5. After doubled cooldown (>200ms) with healthy GPU speed relative to model, probe succeeds and restores gpu_sticky!
    time.sleep(0.145)
    _set_model(cpu_base_ms=50.0, vk_fixed_ms=0.05, vk_full_ms=20.0)
    r5 = pipe.run(outputs=["h7"], op_overrides={"op0": {"preempt_after_ms": 0.0}}, return_op_records=True)
    assert r5.num_gpu_probes == 1
    assert r5.num_gpu_recoveries == 1
    assert r5.final_gpu_state == "healthy"
    assert r5.final_runtime_state == "gpu_sticky"
    assert rt._gpu_backoff_level == 0
    assert r5.num_gpu_sticky_ops == 7
    pipe.close()


@tilelang.testing.requires_vulkan
@pytest.mark.parametrize("use_native", [False, True])
def test_cost_aware_dual_contention_arbitration_parity(use_native: bool):
    M, N, K = 256, 256, 2048
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    ex = compile_preemptive_tile_handoff(gemm, num_cpu_threads=4)
    eff_threads = ex._resolve_active_threads(None)

    def _run_case(fallback_mode: str, *, cpu_base_ms: float) -> tuple[str, str, float]:
        ex._cost_models[("uma", eff_threads)] = HandoffCostModel(
            total_steps=ex.total_steps,
            cpu_base_ms=cpu_base_ms,
            vk_fixed_ms=0.05,
            vk_full_ms=0.10,
            mode="uma",
        )
        rt = HandoffRuntime(
            policy=AdaptiveHandoffPolicy(mode="slowdown", min_cpu_ms_for_handoff=0.0),
            gpu_degraded_threshold=2.0,
            gpu_ema_alpha=1.0,
            min_gpu_ema_vk_ms=0.25,
            gpu_fallback_mode=fallback_mode,  # type: ignore[arg-type]
            min_sticky_ops=100,
            sticky_cooldown_ms=5000.0,
            max_sticky_cooldown_ms=5000.0,
            sticky_on_deadline=True,
            batch_vulkan_ops=True,
        )
        pipe = HandoffPipeline(rt, use_uma=True, use_native_runner=use_native)
        for i in range(4):
            pipe.add_op(f"op{i}", ex, ["x", "w"], [f"h{i}"])
        pipe.prepare_uma({"x": A, "w": B})
        pipe.reset_batch_scales()
        res = pipe.run(outputs=["h3"], op_overrides={"op0": {"preempt_after_ms": 0.0}}, return_op_records=False)
        pipe.close()
        return res.final_gpu_state, res.final_runtime_state, res.gpu_slowdown_ema

    # Warm up Vulkan once
    ex.prepare_uma(A, B)
    ex.warmup_vulkan(use_uma=True)

    # Case A (Decode-like: contended GPU > contended CPU) -> both threshold and cost_aware fall back to CPU.
    for fb_mode in ("threshold", "cost_aware"):
        g_state, r_state, g_ema = _run_case(fb_mode, cpu_base_ms=0.3)
        assert g_ema >= 2.0
        assert g_state == "degraded"
        assert r_state == "cpu"

    # Case B (Prefill-like: contended GPU << contended CPU despite high gpu_slowdown_ema) -> cost_aware stays on GPU.
    t_g_state, t_r_state, t_ema = _run_case("threshold", cpu_base_ms=500.0)
    c_g_state, c_r_state, c_ema = _run_case("cost_aware", cpu_base_ms=500.0)
    assert t_ema >= 2.0 and c_ema >= 2.0
    assert t_g_state == "degraded" and t_r_state == "cpu"
    assert c_g_state == "healthy" and c_r_state == "gpu_sticky"


@tilelang.testing.requires_vulkan
def test_real_gpu_interference_closed_loop_fallback():
    gi = _load_gpu_interference_module()
    torch.manual_seed(0)
    M, N, K, group_size = 64, 1024, 2048, 32
    A = (torch.randn((M, K), dtype=torch.float32) / math.sqrt(K)).half()
    W = torch.randn((K, N), dtype=torch.float16) * 0.25
    qw, sc = pack_w4a16_weights(W, group_size=group_size)
    ex = compile_preemptive_tile_handoff(
        make_w4a16_gemm_kernel(M, N, K, block_M=32, block_N=64, block_K=32, group_size=group_size, has_bias=False),
        num_cpu_threads=4,
    )

    rt = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(mode="slowdown", min_cpu_ms_for_handoff=0.0),
        gpu_degraded_threshold=2.2,
        gpu_recovery_threshold=1.75,
        gpu_cooldown_ms=80.0,
        max_gpu_cooldown_ms=500.0,
        gpu_ema_alpha=0.6,
        min_gpu_ema_vk_ms=2.0,
        min_sticky_ops=100,
        sticky_cooldown_ms=5000.0,
        max_sticky_cooldown_ms=5000.0,
        sticky_on_deadline=True,
        batch_vulkan_ops=True,
    )
    pipe = HandoffPipeline(rt, use_uma=True, use_native_runner=True)
    for i in range(16):
        pipe.add_op(f"gemm{i}", ex, ["x", "qw", "sc"], [f"y{i}"])
    pipe.prepare_uma({"x": A, "qw": qw, "sc": sc})
    pipe.calibrate(warmup=1, runs=2, unique_executors=True)

    ref_y = (A.float() @ dequant_w4a16_reference(qw, sc, group_size).float()).half()

    # 1. Idle GPU: sticky Vulkan runs stay healthy.
    r_idle = pipe.run(outputs=["y15"], op_overrides={"gemm0": {"preempt_after_ms": 0.0}}, return_op_records=False)
    assert r_idle.final_gpu_state == "healthy"
    assert r_idle.final_runtime_state == "gpu_sticky"
    torch.testing.assert_close(r_idle.outputs["y15"].float(), ref_y.float(), rtol=2e-2, atol=2e-2)

    # 2. Real background GPU contention (no gpu_busy_flag oracle) drives closed-loop degradation.
    load_ctx = (
        gi.RealMPSGpuLoad(num_workers=2, dim=4096, iters_per_sync=4, start_active=False)
        if gi.has_mps_gpu()
        else gi.RealVulkanGpuLoad(num_workers=2, dim=2048, iters_per_sync=3, start_active=False)
    )
    with load_ctx as gpu_load:
        gpu_load.set_active(True, settle_s=0.08)
        degraded = False
        for _ in range(8):
            r_load = pipe.run(outputs=["y15"], return_op_records=False)
            if r_load.final_gpu_state == "degraded":
                degraded = True
                break
        assert degraded is True, f"Expected GPU degradation under real load, got gpu_ema={rt.gpu_slowdown_ema:.2f}"
        assert rt.state == "cpu"

        r_cpu_fb = pipe.run(outputs=["y15"], return_op_records=False)
        assert r_cpu_fb.num_cpu_only_ops == 16
        assert r_cpu_fb.num_gpu_sticky_ops == 0
        torch.testing.assert_close(r_cpu_fb.outputs["y15"].float(), ref_y.float(), rtol=2e-2, atol=2e-2)

        # 3. Stop interference and let cooldown expire -> probe recovers back to healthy GPU.
        gpu_load.set_active(False, settle_s=0.12)
        r_rec = pipe.run(outputs=["y15"], op_overrides={"gemm0": {"preempt_after_ms": 0.0}}, return_op_records=False)
        assert r_rec.final_gpu_state == "healthy"
        assert r_rec.num_gpu_recoveries >= 1
        torch.testing.assert_close(r_rec.outputs["y15"].float(), ref_y.float(), rtol=2e-2, atol=2e-2)

    pipe.close()


def _load_bench_handoff_module(filename: str, mod_name: str):
    bench_dir = Path(__file__).resolve().parents[3] / "benchmark" / "handoff"
    mod_path = bench_dir / filename
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


@tilelang.testing.requires_vulkan
def test_gemv_loop_interchange_large_n_schedule_and_parity():
    torch.manual_seed(0)
    # 1. Large-N schedule auto-selects (block_N=128, k_threads=2) -> total_tiles=256, num_k_steps=2.
    N_lg, K_lg, group_size = 32768, 128, 32
    A_lg = (torch.randn((1, K_lg), dtype=torch.float32) * 0.1).half()
    W_lg = (torch.randn((K_lg, N_lg), dtype=torch.float32) * 0.2).half()
    bias_lg = (torch.randn((N_lg,), dtype=torch.float32) * 0.05).half()

    qw8, sc8 = pack_w8a16_weights(W_lg, group_size=group_size)
    ref8 = A_lg.float() @ dequant_w8a16_reference(qw8, sc8, group_size).float()
    ex8 = compile_preemptive_tile_handoff(
        make_w8a16_gemv_kernel(N_lg, K_lg, group_size=group_size, out_dtype="float32", has_bias=False),
        enable_kloop_handoff=True,
        num_cpu_threads=4,
    )
    assert ex8.grid_info.total_tiles == N_lg // 128
    assert ex8.reduction_info is not None and ex8.reduction_info.num_k_steps == 2
    uma8 = ex8.prepare_uma(A_lg, qw8, sc8)
    for kw in (
        {"tile_split": ex8.grid_info.total_tiles},
        {"start_device": "vulkan"},
        {"tile_split": ex8.grid_info.total_tiles // 2},
        {"tile_split": 1, "k_split": 1},
    ):
        r8 = ex8.run(*uma8, use_uma=True, **kw)
        assert r8.output.dtype == torch.float32
        assert (r8.output - ref8).abs().max().item() < 2e-2

    qw4, sc4 = pack_w4a16_weights(W_lg, group_size=group_size)
    ref4 = (A_lg.float() @ dequant_w4a16_reference(qw4, sc4, group_size).float() + bias_lg.float()).half()
    ex4 = compile_preemptive_tile_handoff(
        make_w4a16_gemv_kernel(N_lg, K_lg, group_size=group_size, out_dtype="float16", has_bias=True),
        enable_kloop_handoff=True,
        num_cpu_threads=4,
    )
    assert ex4.grid_info.total_tiles == N_lg // 128
    uma4 = ex4.prepare_uma(A_lg, qw4, sc4, bias_lg)
    for kw in (
        {"tile_split": ex4.grid_info.total_tiles},
        {"start_device": "vulkan"},
        {"tile_split": ex4.grid_info.total_tiles // 2},
        {"tile_split": 1, "k_split": 1},
    ):
        r4 = ex4.run(*uma4, use_uma=True, **kw)
        assert r4.output.dtype == torch.float16
        assert (r4.output.float() - ref4.float()).abs().max().item() < 2e-2

    # 2. Cover resolved_kt == 1 paths with has_bias={True, False} for both W8A16 and W4A16.
    N_sm, K_sm = 64, 64
    A_sm = (torch.randn((1, K_sm), dtype=torch.float32) * 0.1).half()
    W_sm = (torch.randn((K_sm, N_sm), dtype=torch.float32) * 0.2).half()
    bias_sm = (torch.randn((N_sm,), dtype=torch.float32) * 0.05).half()
    qw8_s, sc8_s = pack_w8a16_weights(W_sm, group_size=group_size)
    qw4_s, sc4_s = pack_w4a16_weights(W_sm, group_size=group_size)
    ref8_b = (A_sm.float() @ dequant_w8a16_reference(qw8_s, sc8_s, group_size).float() + bias_sm.float()).float()
    ref4_nb = (A_sm.float() @ dequant_w4a16_reference(qw4_s, sc4_s, group_size).float()).half()

    ex8_kt1 = compile_preemptive_tile_handoff(
        make_w8a16_gemv_kernel(N_sm, K_sm, block_N=32, k_threads=1, group_size=group_size, out_dtype="float32", has_bias=True),
        enable_kloop_handoff=True,
        num_cpu_threads=2,
    )
    uma8_s = ex8_kt1.prepare_uma(A_sm, qw8_s, sc8_s, bias_sm)
    for kw in ({"tile_split": 2}, {"start_device": "vulkan"}, {"tile_split": 0, "k_split": 1}):
        assert (ex8_kt1.run(*uma8_s, use_uma=True, **kw).output - ref8_b).abs().max().item() < 2e-2

    ex4_kt1 = compile_preemptive_tile_handoff(
        make_w4a16_gemv_kernel(N_sm, K_sm, block_N=32, k_threads=1, group_size=group_size, out_dtype="float16", has_bias=False),
        enable_kloop_handoff=True,
        num_cpu_threads=2,
    )
    uma4_s = ex4_kt1.prepare_uma(A_sm, qw4_s, sc4_s)
    for kw in ({"tile_split": 2}, {"start_device": "vulkan"}, {"tile_split": 0, "k_split": 1}):
        assert (ex4_kt1.run(*uma4_s, use_uma=True, **kw).output.float() - ref4_nb.float()).abs().max().item() < 2e-2


@tilelang.testing.requires_vulkan
def test_split_kv_decode_attention_cpu_vulkan_and_handoff():
    torch.manual_seed(0)
    B, MaxSkv = 1, 256
    for Hq, Hkv, D, num_splits in [(8, 2, 64, 4), (12, 2, 128, 8)]:
        Q = torch.randn((B, Hq, 1, D), dtype=torch.float16) * 0.25
        Kc = torch.randn((B, Hkv, MaxSkv, D), dtype=torch.float16) * 0.25
        Vc = torch.randn((B, Hkv, MaxSkv, D), dtype=torch.float16) * 0.25
        s1_fn, s2_fn = make_split_kv_decode_attention_kernels(B, Hq, Hkv, MaxSkv, D, num_splits=num_splits, block_N=64, dtype="float16")
        ex_s1 = compile_preemptive_tile_handoff(s1_fn, enable_kloop_handoff=False, num_cpu_threads=4)
        ex_s2 = compile_preemptive_tile_handoff(s2_fn, enable_kloop_handoff=False, num_cpu_threads=2)

        po = torch.zeros((B, Hq, num_splits, D), dtype=torch.float32)
        pl = torch.zeros((B, Hq, num_splits), dtype=torch.float32)
        u1 = ex_s1.prepare_uma(Q, Kc, Vc, po, pl, 1)
        u2 = ex_s2.prepare_uma(ex_s1._uma_pairs[3], ex_s1._uma_pairs[4])

        for kv_len in (1, 65, 192, 256):
            Kg = Kc[:, :, :kv_len, :].repeat_interleave(Hq // Hkv, dim=1)
            Vg = Vc[:, :, :kv_len, :].repeat_interleave(Hq // Hkv, dim=1)
            scores = torch.einsum("bhqd,bhkd->bhqk", Q.float(), Kg.float()) / math.sqrt(D)
            ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), Vg.float()).half()

            a1 = [*u1[:-1], kv_len]
            for s1_kw, s2_kw in (
                ({"tile_split": ex_s1.grid_info.total_tiles}, {"tile_split": ex_s2.grid_info.total_tiles}),
                ({"start_device": "vulkan"}, {"start_device": "vulkan"}),
                ({"tile_split": ex_s1.grid_info.total_tiles // 2}, {"tile_split": ex_s2.grid_info.total_tiles // 2}),
            ):
                ex_s1.run(*a1, use_uma=True, **s1_kw)
                out = ex_s2.run(*u2, use_uma=True, **s2_kw).output
                assert (out.float() - ref.float()).abs().max().item() < 2e-2


@tilelang.testing.requires_vulkan
def test_multislot_kv_cache_zero_cross_request_contamination():
    torch.manual_seed(0)
    B, Hq, Hkv, D, MaxSkv, num_slots, num_splits = 1, 4, 2, 64, 256, 3, 4
    cos_t, sin_t = precompute_rope_tables(MaxSkv, D)

    ex_qrk = compile_preemptive_tile_handoff(
        make_fused_qkv_rope_kv_append_kernel(B, Hq, Hkv, 1, MaxSkv, D, num_kv_slots=num_slots),
        num_cpu_threads=2,
    )
    ex_att_single = compile_preemptive_tile_handoff(
        make_decode_kv_attention_kernel(B, Hq, Hkv, 1, MaxSkv, D, block_M=1, block_N=64, num_kv_slots=num_slots),
        enable_kloop_handoff="auto",
        num_cpu_threads=2,
    )
    s1_fn, s2_fn = make_split_kv_decode_attention_kernels(B, Hq, Hkv, MaxSkv, D, num_splits=num_splits, block_N=64, num_kv_slots=num_slots)
    ex_s1 = compile_preemptive_tile_handoff(s1_fn, enable_kloop_handoff=False, num_cpu_threads=4)
    ex_s2 = compile_preemptive_tile_handoff(s2_fn, enable_kloop_handoff=False, num_cpu_threads=2)

    pool = alloc_shared_uma_slots(
        {
            "cos": cos_t,
            "sin": sin_t,
            "k_cache": torch.zeros((num_slots, Hkv, MaxSkv, D), dtype=torch.float16),
            "v_cache": torch.zeros((num_slots, Hkv, MaxSkv, D), dtype=torch.float16),
        }
    )

    rt = HandoffRuntime(batch_vulkan_ops=True, sticky_on_deadline=True, min_sticky_ops=1)
    pipe_single = HandoffPipeline(rt, use_uma=True, use_native_runner=True)
    pipe_single.add_op("qrk", ex_qrk, ["qkv_in", "cos", "sin"], ["q_rot", "k_cache", "v_cache"], scalars={"pos_offset": 0, "kv_slot": 0})
    pipe_single.add_op("att", ex_att_single, ["q_rot", "k_cache", "v_cache"], ["att_out"], scalars={"kv_len": 1, "kv_slot": 0})
    pipe_single.prepare_uma(shared_slots=pool, ignore_unused_shared=True)

    pipe_split = HandoffPipeline(rt, use_uma=True, use_native_runner=True)
    pipe_split.add_op("qrk", ex_qrk, ["qkv_in", "cos", "sin"], ["q_rot", "k_cache", "v_cache"], scalars={"pos_offset": 0, "kv_slot": 0})
    pipe_split.add_op("att_s1", ex_s1, ["q_rot", "k_cache", "v_cache"], ["po", "pl"], scalars={"kv_len": 1, "kv_slot": 0})
    pipe_split.add_op("att_s2", ex_s2, ["po", "pl"], ["att_out"])
    pipe_split.prepare_uma(shared_slots=pool, ignore_unused_shared=True)

    slot_lengths = {0: 4, 1: 6, 2: 2}
    qkv_seq = {
        slot: [torch.randn((1, (Hq + 2 * Hkv) * D), dtype=torch.float16) * 0.25 for _ in range(n)] for slot, n in slot_lengths.items()
    }
    interleaved_events = [
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (1, 2),
        (0, 2),
        (1, 3),
        (2, 1),
        (0, 3),
        (1, 4),
        (1, 5),
    ]

    # Build independent per-slot PyTorch references.
    ref_k = {s: torch.zeros((1, Hkv, MaxSkv, D), dtype=torch.float16) for s in slot_lengths}
    ref_v = {s: torch.zeros((1, Hkv, MaxSkv, D), dtype=torch.float16) for s in slot_lengths}
    ref_outs: dict[tuple[int, int], torch.Tensor] = {}
    for slot, pos in interleaved_events:
        qkv = qkv_seq[slot][pos]
        q_raw = qkv[:, : Hq * D].view(1, 1, Hq, D).transpose(1, 2).contiguous()
        k_raw = qkv[:, Hq * D : (Hq + Hkv) * D].view(1, 1, Hkv, D).transpose(1, 2).contiguous()
        v_raw = qkv[:, (Hq + Hkv) * D :].view(1, 1, Hkv, D).transpose(1, 2).contiguous()
        q_rot = apply_rope_reference(q_raw, cos_t, sin_t, pos_offset=pos)
        k_rot = apply_rope_reference(k_raw, cos_t, sin_t, pos_offset=pos)
        ref_k[slot][:, :, pos : pos + 1, :] = k_rot
        ref_v[slot][:, :, pos : pos + 1, :] = v_raw
        kg = ref_k[slot][:, :, : pos + 1, :].repeat_interleave(Hq // Hkv, dim=1)
        vg = ref_v[slot][:, :, : pos + 1, :].repeat_interleave(Hq // Hkv, dim=1)
        sc = torch.einsum("bhqd,bhkd->bhqk", q_rot.float(), kg.float()) / math.sqrt(D)
        ref_outs[(slot, pos)] = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc, dim=-1), vg.float()).half()

    for pipe in (pipe_single, pipe_split):
        for mode in ("cpu", "vulkan"):
            rt.reset()
            pool["k_cache"].cpu_tensor.zero_()
            pool["v_cache"].cpu_tensor.zero_()
            ov = (
                {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe._ops}
                if mode == "cpu"
                else {op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe._ops) - 1} for i, op in enumerate(pipe._ops)}
            )
            for slot, pos in interleaved_events:
                res = pipe.run(
                    {"qkv_in": qkv_seq[slot][pos]},
                    outputs=["att_out"],
                    scalars={"pos_offset": pos, "kv_len": pos + 1, "kv_slot": slot},
                    op_overrides=ov,
                    return_op_records=False,
                )
                assert (res.outputs["att_out"].float() - ref_outs[(slot, pos)].float()).abs().max().item() < 2e-2

    pipe_single.close()
    pipe_split.close()


@tilelang.testing.requires_vulkan
@pytest.mark.parametrize("lm_head_quant", ["w8a16", "w4a16"])
def test_unified_pipeline_with_lm_head_and_recalibrate_batch_scales(lm_head_quant: str):
    qwen2_mod = _load_bench_handoff_module("qwen2_runner.py", "tl_test_qwen2_runner")
    step9_mod = _load_bench_handoff_module("bench_step9_w4a16_llm_and_cpp_pipeline.py", "tl_test_step9_ref")
    torch.manual_seed(0)

    num_layers, H, I, Hq, Hkv, D, V, MaxSkv = 2, 256, 512, 4, 2, 64, 256, 128
    weights, ref_layers = qwen2_mod.generate_synthetic_qwen2_weights(
        num_layers,
        hidden_size=H,
        intermediate_size=I,
        num_heads=Hq,
        num_kv_heads=Hkv,
        head_dim=D,
        vocab_size=V,
        lm_head_quant=lm_head_quant,
        include_lm_head=True,
        include_fp_ref=True,
    )
    runner = qwen2_mod.UnifiedHandoffQwen2Runner(
        num_layers=num_layers,
        hidden_size=H,
        intermediate_size=I,
        num_heads=Hq,
        num_kv_heads=Hkv,
        head_dim=D,
        vocab_size=V,
        max_seq_len=MaxSkv,
        lm_head_quant=lm_head_quant,
        use_split_kv=True,
        split_kv_splits=4,
    )
    pool = runner.alloc_shared_pool(weights)
    rt = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(mode="slowdown", min_cpu_ms_for_handoff=0.15),
        batch_vulkan_ops=True,
        enable_batch_gpu_ema=False,
        sticky_on_deadline=True,
        min_sticky_ops=1,
    )
    pipe_dec = runner.build_pipeline(rt, seq_len=1, is_decode=True, include_lm_head=True, use_native_runner=True)
    assert pipe_dec._ops[-1].name == "lm_head"
    pipe_dec.prepare_uma(shared_slots=pool, ignore_unused_shared=True)
    pipe_dec.calibrate(warmup=1, runs=1, scalars={"pos_offset": 0, "kv_len": 8}, unique_executors=True)
    vk_s, cpu_s = pipe_dec.calibrate_batch_scales(warmup=1, runs=2, scalars={"pos_offset": 31, "kv_len": 32})
    assert 0.1 <= vk_s <= 4.0 and 0.1 <= cpu_s <= 4.0

    x0 = torch.randn((1, H), dtype=torch.float16) * 0.25
    x1 = torch.randn((1, H), dtype=torch.float16) * 0.25
    k_ref = [torch.zeros((1, Hkv, MaxSkv, D), dtype=torch.float16) for _ in range(num_layers)]
    v_ref = [torch.zeros((1, Hkv, MaxSkv, D), dtype=torch.float16) for _ in range(num_layers)]
    lm_w = ref_layers[-1]["lm_head_w"].float()
    h0 = step9_mod._pytorch_qwen2_reference(
        x0,
        ref_layers,
        runner.cos_t,
        runner.sin_t,
        k_ref,
        v_ref,
        num_layers=num_layers,
        num_heads=Hq,
        num_kv_heads=Hkv,
        head_dim=D,
        pos_offset=0,
    )
    l0_ref = h0.float() @ lm_w
    h1 = step9_mod._pytorch_qwen2_reference(
        x1,
        ref_layers,
        runner.cos_t,
        runner.sin_t,
        k_ref,
        v_ref,
        num_layers=num_layers,
        num_heads=Hq,
        num_kv_heads=Hkv,
        head_dim=D,
        pos_offset=1,
    )
    l1_ref = h1.float() @ lm_w

    for mode in ("cpu", "vulkan"):
        rt.reset()
        runner.zero_kv_caches(pool, num_layers)
        r0 = runner.run_decode_step(pipe_dec, x0, pos=0, mode=mode)
        l0_got = r0.outputs["logits"].clone()
        r1 = runner.run_decode_step(pipe_dec, x1, pos=1, mode=mode)
        l1_got = r1.outputs["logits"].clone()
        assert r0.num_gpu_degradations == 0 and r1.num_gpu_degradations == 0
        for got, ref in ((l0_got, l0_ref), (l1_got, l1_ref)):
            assert (got.float() - ref).abs().max().item() < 5e-2
            assert step9_mod._cosine_similarity(got, ref) > 0.999

    pipe_dec.close()


def test_gguf_loader_q6_k_dequantization(tmp_path: Path):
    import struct

    gguf_mod = _load_bench_handoff_module("gguf_loader.py", "tl_test_gguf_q6k_loader")
    assert gguf_mod._tensor_nbytes(gguf_mod.GGML_TYPE_Q6_K, (256, 2)) == 420

    rng = np.random.RandomState(42)
    n_rows, K = 2, 256
    blocks_bytes = bytearray()
    ref_rows = np.zeros((n_rows, K), dtype=np.float32)

    for r in range(n_rows):
        ql = rng.randint(0, 256, size=128, dtype=np.uint8)
        qh = rng.randint(0, 256, size=64, dtype=np.uint8)
        scales = rng.randint(-120, 121, size=16, dtype=np.int8)
        d_f16 = np.float16(0.03125 * (r + 1))
        d_val = float(np.float32(d_f16))

        blocks_bytes += ql.tobytes()
        blocks_bytes += qh.tobytes()
        blocks_bytes += scales.tobytes()
        blocks_bytes += d_f16.tobytes()

        # Scalar GGML dequantize_row_q6_K reference.
        for half in range(2):
            n_base = half * 128
            ql_h = ql[half * 64 : (half + 1) * 64]
            qh_h = qh[half * 32 : (half + 1) * 32]
            sc_h = scales[half * 8 : (half + 1) * 8]
            for l_idx in range(32):
                is_idx = l_idx // 16
                q1 = int((ql_h[l_idx] & 0xF) | (((qh_h[l_idx] >> 0) & 3) << 4)) - 32
                q2 = int((ql_h[l_idx + 32] & 0xF) | (((qh_h[l_idx] >> 2) & 3) << 4)) - 32
                q3 = int((ql_h[l_idx] >> 4) | (((qh_h[l_idx] >> 4) & 3) << 4)) - 32
                q4 = int((ql_h[l_idx + 32] >> 4) | (((qh_h[l_idx] >> 6) & 3) << 4)) - 32
                ref_rows[r, n_base + l_idx + 0] = d_val * float(sc_h[is_idx + 0]) * float(q1)
                ref_rows[r, n_base + l_idx + 32] = d_val * float(sc_h[is_idx + 2]) * float(q2)
                ref_rows[r, n_base + l_idx + 64] = d_val * float(sc_h[is_idx + 4]) * float(q3)
                ref_rows[r, n_base + l_idx + 96] = d_val * float(sc_h[is_idx + 6]) * float(q4)

    gguf_path = tmp_path / "test_q6k.gguf"
    align = 32
    header = bytearray()
    header += struct.pack("<IIQQ", gguf_mod.GGUF_MAGIC, 3, 1, 1)
    header += gguf_mod._pack_gguf_str("general.alignment")
    header += struct.pack("<II", gguf_mod._GGUF_TYPE_INT32, align)
    header += gguf_mod._pack_gguf_str("token_embd.weight")
    header += struct.pack("<IQQIQ", 2, K, n_rows, gguf_mod.GGML_TYPE_Q6_K, 0)
    pad = gguf_mod._align_up(len(header), align) - len(header)
    with open(gguf_path, "wb") as f:
        f.write(header)
        if pad:
            f.write(b"\x00" * pad)
        f.write(blocks_bytes)

    with gguf_mod.GGUFFile(gguf_path) as gf:
        got_f32 = gf.load_tensor_f32("token_embd.weight").numpy()
        np.testing.assert_allclose(got_f32, ref_rows, atol=1e-6, rtol=1e-6)
        got_emb = gf.lookup_embedding_f16([1, 0], "token_embd.weight").numpy()
        np.testing.assert_allclose(got_emb, ref_rows[[1, 0]].astype(np.float16), atol=2e-3, rtol=2e-3)


def test_gguf_loader_q4_k_and_q5_k_dequantization(tmp_path: Path):
    import struct

    gguf_mod = _load_bench_handoff_module("gguf_loader.py", "tl_test_gguf_q4k_q5k_loader")
    qwen2_mod = _load_bench_handoff_module("qwen2_runner.py", "tl_test_qwen2_q4k_runner")

    assert gguf_mod._tensor_nbytes(gguf_mod.GGML_TYPE_Q4_K, (256, 3)) == 432
    assert gguf_mod._tensor_nbytes(gguf_mod.GGML_TYPE_Q5_K, (256, 3)) == 528
    with pytest.raises(ValueError, match="divisible by 256"):
        gguf_mod._tensor_nbytes(gguf_mod.GGML_TYPE_Q4_K, (128, 2))
    with pytest.raises(ValueError, match="divisible by 256"):
        gguf_mod._tensor_nbytes(gguf_mod.GGML_TYPE_Q5_K, (128, 2))

    def _get_scale_min_k4_scalar(j: int, q: np.ndarray) -> tuple[int, int]:
        if j < 4:
            return int(q[j] & 63), int(q[j + 4] & 63)
        d = int((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4))
        m = int((q[j + 4] >> 4) | ((q[j] >> 6) << 4))
        return d, m

    rng = np.random.RandomState(123)
    n_rows, K = 3, 512  # 2 super-blocks per row
    blocks_per_row = K // 256

    q4k_bytes = bytearray()
    q4k_ref = np.zeros((n_rows, K), dtype=np.float32)
    q5k_bytes = bytearray()
    q5k_ref = np.zeros((n_rows, K), dtype=np.float32)

    for r in range(n_rows):
        for b in range(blocks_per_row):
            # --- Q4_K block ---
            d_f16 = np.float16(0.015625 * (r + b + 1))
            dmin_f16 = np.float16(0.0078125 * (r + 2 * b + 1))
            scales = rng.randint(0, 256, size=12, dtype=np.uint8)
            qs = rng.randint(0, 256, size=128, dtype=np.uint8)
            q4k_bytes += d_f16.tobytes() + dmin_f16.tobytes() + scales.tobytes() + qs.tobytes()

            d_val = float(np.float32(d_f16))
            dmin_val = float(np.float32(dmin_f16))
            base = b * 256
            for chunk in range(4):
                sc0, m0 = _get_scale_min_k4_scalar(chunk * 2, scales)
                sc1, m1 = _get_scale_min_k4_scalar(chunk * 2 + 1, scales)
                d1, min1 = d_val * sc0, dmin_val * m0
                d2, min2 = d_val * sc1, dmin_val * m1
                q_chunk = qs[chunk * 32 : (chunk + 1) * 32]
                for l_idx in range(32):
                    q4k_ref[r, base + chunk * 64 + l_idx] = d1 * float(q_chunk[l_idx] & 0x0F) - min1
                    q4k_ref[r, base + chunk * 64 + 32 + l_idx] = d2 * float(q_chunk[l_idx] >> 4) - min2

            # --- Q5_K block ---
            d5_f16 = np.float16(0.0125 * (r + b + 1))
            dmin5_f16 = np.float16(0.00625 * (r + 2 * b + 1))
            scales5 = rng.randint(0, 256, size=12, dtype=np.uint8)
            qh5 = rng.randint(0, 256, size=32, dtype=np.uint8)
            qs5 = rng.randint(0, 256, size=128, dtype=np.uint8)
            q5k_bytes += d5_f16.tobytes() + dmin5_f16.tobytes() + scales5.tobytes() + qh5.tobytes() + qs5.tobytes()

            d5_val = float(np.float32(d5_f16))
            dmin5_val = float(np.float32(dmin5_f16))
            u1, u2 = 1, 2
            for chunk in range(4):
                sc0, m0 = _get_scale_min_k4_scalar(chunk * 2, scales5)
                sc1, m1 = _get_scale_min_k4_scalar(chunk * 2 + 1, scales5)
                d1, min1 = d5_val * sc0, dmin5_val * m0
                d2, min2 = d5_val * sc1, dmin5_val * m1
                q_chunk = qs5[chunk * 32 : (chunk + 1) * 32]
                for l_idx in range(32):
                    ql0 = int(q_chunk[l_idx] & 0x0F) + (16 if (int(qh5[l_idx]) & u1) else 0)
                    ql1 = int(q_chunk[l_idx] >> 4) + (16 if (int(qh5[l_idx]) & u2) else 0)
                    q5k_ref[r, base + chunk * 64 + l_idx] = d1 * float(ql0) - min1
                    q5k_ref[r, base + chunk * 64 + 32 + l_idx] = d2 * float(ql1) - min2
                u1 <<= 2
                u2 <<= 2

    gguf_path = tmp_path / "test_q4k_q5k.gguf"
    align = 32
    off_q4k = 0
    off_q5k = gguf_mod._align_up(len(q4k_bytes), align)
    header = bytearray()
    header += struct.pack("<IIQQ", gguf_mod.GGUF_MAGIC, 3, 2, 1)
    header += gguf_mod._pack_gguf_str("general.alignment")
    header += struct.pack("<II", gguf_mod._GGUF_TYPE_INT32, align)
    header += gguf_mod._pack_gguf_str("w_q4k.weight")
    header += struct.pack("<IQQIQ", 2, K, n_rows, gguf_mod.GGML_TYPE_Q4_K, off_q4k)
    header += gguf_mod._pack_gguf_str("w_q5k.weight")
    header += struct.pack("<IQQIQ", 2, K, n_rows, gguf_mod.GGML_TYPE_Q5_K, off_q5k)
    pad = gguf_mod._align_up(len(header), align) - len(header)
    with open(gguf_path, "wb") as f:
        f.write(header)
        if pad:
            f.write(b"\x00" * pad)
        f.write(q4k_bytes)
        if off_q5k > len(q4k_bytes):
            f.write(b"\x00" * (off_q5k - len(q4k_bytes)))
        f.write(q5k_bytes)

    with gguf_mod.GGUFFile(gguf_path) as gf:
        np.testing.assert_allclose(gf.load_tensor_f32("w_q4k.weight").numpy(), q4k_ref, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(gf.load_tensor_f32("w_q5k.weight").numpy(), q5k_ref, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(
            gf.lookup_embedding_f16([2, 0], "w_q4k.weight").numpy(),
            q4k_ref[[2, 0]].astype(np.float16),
            atol=2e-3,
            rtol=2e-3,
        )
        np.testing.assert_allclose(
            gf.lookup_embedding_f16([1, 2], "w_q5k.weight").numpy(),
            q5k_ref[[1, 2]].astype(np.float16),
            atol=2e-3,
            rtol=2e-3,
        )

    # Synthetic Q4_K / Q5_K round-trip through write_synthetic_gguf + load_qwen2_weights_from_gguf.
    H, I, Hq, Hkv, D, V = 256, 256, 4, 2, 64, 32
    KVH = Hkv * D
    torch.manual_seed(7)
    w_q = (torch.randn((H, H), dtype=torch.float32) * 0.05).numpy()
    w_k = (torch.randn((KVH, H), dtype=torch.float32) * 0.05).numpy()
    w_v = (torch.randn((KVH, H), dtype=torch.float32) * 0.05).numpy()
    w_o = (torch.randn((H, H), dtype=torch.float32) * 0.05).numpy()
    w_g = (torch.randn((I, H), dtype=torch.float32) * 0.05).numpy()
    w_u = (torch.randn((I, H), dtype=torch.float32) * 0.05).numpy()
    w_d = (torch.randn((H, I), dtype=torch.float32) * 0.05).numpy()
    w_emb = (torch.randn((V, H), dtype=torch.float32) * 0.05).numpy()

    synth_path = tmp_path / "synth_q4km.gguf"
    gguf_mod.write_synthetic_gguf(
        synth_path,
        metadata={
            "general.architecture": "qwen2",
            "qwen2.vocab_size": V,
            "qwen2.embedding_length": H,
            "qwen2.feed_forward_length": I,
            "qwen2.block_count": 1,
            "qwen2.attention.head_count": Hq,
            "qwen2.attention.head_count_kv": Hkv,
            "qwen2.attention.key_length": D,
            "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen2.rope.freq_base": 1000000.0,
        },
        tensors={
            "token_embd.weight": {"data": w_emb, "ggml_type": "Q4_K"},
            "output_norm.weight": np.ones((H,), dtype=np.float16),
            "blk.0.attn_norm.weight": np.ones((H,), dtype=np.float16),
            "blk.0.ffn_norm.weight": np.ones((H,), dtype=np.float16),
            "blk.0.attn_q.weight": {"data": w_q, "ggml_type": "Q4_K"},
            "blk.0.attn_k.weight": {"data": w_k, "ggml_type": "Q4_K"},
            "blk.0.attn_v.weight": {"data": w_v, "ggml_type": "Q5_K"},
            "blk.0.attn_output.weight": {"data": w_o, "ggml_type": "Q4_K"},
            "blk.0.ffn_gate.weight": {"data": w_g, "ggml_type": "Q4_K"},
            "blk.0.ffn_up.weight": {"data": w_u, "ggml_type": "Q4_K"},
            "blk.0.ffn_down.weight": {"data": w_d, "ggml_type": "Q5_K"},
        },
    )
    with gguf_mod.GGUFFile(synth_path) as gf:
        # Check reconstruction accuracy of Q4_K / Q5_K encoders & decoders.
        q_deq = gf.load_tensor_f32("blk.0.attn_q.weight").numpy()
        v_deq = gf.load_tensor_f32("blk.0.attn_v.weight").numpy()
        cos_q = float(np.dot(q_deq.ravel(), w_q.ravel()) / (np.linalg.norm(q_deq) * np.linalg.norm(w_q)))
        cos_v = float(np.dot(v_deq.ravel(), w_v.ravel()) / (np.linalg.norm(v_deq) * np.linalg.norm(w_v)))
        assert cos_q > 0.995
        assert cos_v > 0.998

        weights, resolved_lm, cfg = qwen2_mod.load_qwen2_weights_from_gguf(gf, lm_head_quant="auto")
        assert resolved_lm == "w4a16"
        assert cfg["hidden_size"] == H
        assert weights["l0_qkv_qw"].shape == (H // 8, H + 2 * KVH)
        assert weights["l0_down_qw"].shape == (I // 8, H)
        assert weights["lm_qw"].shape == (H // 8, V)


@tilelang.testing.requires_vulkan
@pytest.mark.parametrize("use_native", [False, True])
def test_handoff_runtime_multiprofile_isolation_and_parity(use_native: bool):
    M, N, K = 256, 256, 2048
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16)
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16)

    gemm = _make_gemm_kernel(M, N, K, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    ex_dec = compile_preemptive_tile_handoff(gemm, num_cpu_threads=4)
    ex_pre = compile_preemptive_tile_handoff(gemm, num_cpu_threads=4)
    eff_threads = ex_dec._resolve_active_threads(None)

    # Low GPU-advantage (decode-like: batch CPU 0.90ms vs VK 0.65ms -> 1.38x < 6.0) vs
    # high GPU-advantage (prefill-like: batch CPU 180ms vs VK 0.65ms -> 277x >= 6.0).
    # Both use vk_full_ms=0.10ms so 6 real GEMMs (~1.3-5ms) exceed 2.0x slowdown:
    # decode triggers cost_aware fallback (>0.90ms) while prefill stays healthy (<<180ms).
    ex_dec._cost_models[("uma", eff_threads)] = HandoffCostModel(
        total_steps=ex_dec.total_steps,
        cpu_base_ms=0.15,
        vk_fixed_ms=0.05,
        vk_full_ms=0.10,
        mode="uma",
    )
    ex_pre._cost_models[("uma", eff_threads)] = HandoffCostModel(
        total_steps=ex_pre.total_steps,
        cpu_base_ms=30.0,
        vk_fixed_ms=0.05,
        vk_full_ms=0.10,
        mode="uma",
    )

    # 1. Explicit named profiles on ONE shared HandoffRuntime: decode degrades while prefill stays healthy.
    rt = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(mode="slowdown", min_cpu_ms_for_handoff=0.0, slowdown_threshold=1.5),
        gpu_fallback_mode="cost_aware",
        gpu_degraded_threshold=2.0,
        gpu_recovery_threshold=1.4,
        gpu_cooldown_ms=2000.0,
        max_gpu_cooldown_ms=4000.0,
        gpu_ema_alpha=1.0,
        min_gpu_ema_vk_ms=0.5,
        min_sticky_ops=100,
        sticky_cooldown_ms=5000.0,
        max_sticky_cooldown_ms=5000.0,
        batch_vulkan_ops=True,
    )
    pipe_dec = HandoffPipeline(rt, use_uma=True, use_native_runner=use_native, profile="decode")
    pipe_pre = HandoffPipeline(rt, use_uma=True, use_native_runner=use_native, profile="prefill")
    for i in range(6):
        pipe_dec.add_op(f"d{i}", ex_dec, ["x", "w"], [f"dh{i}"])
        pipe_pre.add_op(f"p{i}", ex_pre, ["x", "w"], [f"ph{i}"])
    pipe_dec.prepare_uma({"x": A, "w": B})
    pipe_pre.prepare_uma({"x": A, "w": B})
    pipe_dec.reset_batch_scales()
    pipe_pre.reset_batch_scales()

    # Warm up Vulkan once.
    ex_dec.run(*pipe_dec._prepared_uma_args[0], use_uma=True, start_device="vulkan")

    rt._enter_gpu_sticky(increment_backoff=False, profile="decode")
    rt._enter_gpu_sticky(increment_backoff=False, profile="prefill")

    r_dec1 = pipe_dec.run(outputs=["dh5"], return_op_records=True)
    assert r_dec1.profile == "decode"
    assert r_dec1.final_gpu_state == "degraded"
    assert r_dec1.final_runtime_state == "cpu"
    assert r_dec1.num_gpu_degradations == 1

    # Prefill on the SAME HandoffRuntime must NOT be poisoned by decode's degradation!
    r_pre1 = pipe_pre.run(outputs=["ph5"], return_op_records=True)
    assert r_pre1.profile == "prefill"
    assert r_pre1.final_gpu_state == "healthy"
    assert r_pre1.final_runtime_state == "gpu_sticky"
    assert r_pre1.num_gpu_sticky_ops == 6
    assert r_pre1.num_gpu_degradations == 0

    # Decode stays quarantined on CPU while prefill keeps running on Vulkan.
    r_dec2 = pipe_dec.run(outputs=["dh5"], return_op_records=True)
    assert r_dec2.final_gpu_state == "degraded"
    assert r_dec2.num_cpu_only_ops == 6
    assert r_dec2.num_gpu_sticky_ops == 0
    assert all(rec.profile == "decode" for rec in r_dec2.op_records)
    assert all(rec.result.trigger_reason == "bypass_gpu_degraded" for rec in r_dec2.op_records)

    snaps = rt.snapshots()
    assert snaps["decode"].gpu_state == "degraded"
    assert snaps["prefill"].gpu_state == "healthy"
    assert snaps["prefill"].state == "gpu_sticky"

    # Selective reset only clears "decode", preserving "prefill".
    rt.reset(profile="decode")
    assert rt.snapshot("decode").gpu_state == "healthy"
    assert rt.snapshot("decode").state == "cpu"
    assert rt.snapshot("prefill").state == "gpu_sticky"

    # 2. Automatic compute-intensity bucketing (auto_profile=True) without manual profile names.
    rt_auto = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(mode="slowdown", min_cpu_ms_for_handoff=0.0, slowdown_threshold=1.5),
        gpu_fallback_mode="cost_aware",
        gpu_degraded_threshold=2.0,
        gpu_ema_alpha=1.0,
        min_gpu_ema_vk_ms=0.5,
        min_sticky_ops=100,
        sticky_cooldown_ms=5000.0,
        max_sticky_cooldown_ms=5000.0,
        batch_vulkan_ops=True,
        auto_profile=True,
        auto_profile_speedup_threshold=6.0,
    )
    pipe_dec.profile = None
    pipe_pre.profile = None
    pipe_dec.runtime = rt_auto
    pipe_pre.runtime = rt_auto
    assert pipe_dec.resolve_profile() == "auto_low"
    assert pipe_pre.resolve_profile() == "auto_high"

    rt_auto._enter_gpu_sticky(increment_backoff=False, profile="auto_low")
    rt_auto._enter_gpu_sticky(increment_backoff=False, profile="auto_high")

    ra_dec = pipe_dec.run(outputs=["dh5"], return_op_records=False)
    ra_pre = pipe_pre.run(outputs=["ph5"], return_op_records=False)
    assert ra_dec.profile == "auto_low" and ra_dec.final_gpu_state == "degraded"
    assert ra_pre.profile == "auto_high" and ra_pre.final_gpu_state == "healthy"
    assert ra_pre.num_gpu_sticky_ops == 6

    # 3. Mixed-profile single pipeline: Vulkan sync must NOT defer across profile boundary.
    rt_mix = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(mode="slowdown", min_cpu_ms_for_handoff=0.0, slowdown_threshold=1.5),
        gpu_fallback_mode="cost_aware",
        gpu_degraded_threshold=2.0,
        gpu_ema_alpha=1.0,
        min_gpu_ema_vk_ms=0.5,
        min_sticky_ops=100,
        sticky_cooldown_ms=5000.0,
        max_sticky_cooldown_ms=5000.0,
        batch_vulkan_ops=True,
    )
    pipe_mix = HandoffPipeline(rt_mix, use_uma=True, use_native_runner=use_native)
    for i in range(6):
        pipe_mix.add_op(f"md{i}", ex_dec, ["x", "w"], [f"mh{i}"], profile="decode")
    for i in range(2):
        pipe_mix.add_op(f"mp{i}", ex_pre, ["x", "w"], [f"mph{i}"], profile="prefill")
    pipe_mix.prepare_uma({"x": A, "w": B})
    pipe_mix.reset_batch_scales()
    rt_mix._enter_gpu_sticky(increment_backoff=False, profile="decode")
    rt_mix._enter_gpu_sticky(increment_backoff=False, profile="prefill")

    rm = pipe_mix.run(outputs=["mh5", "mph1"], return_op_records=True)
    # Op 5 (last decode op) must flush before op 6 (first prefill op).
    assert rm.op_records[5].profile == "decode"
    assert rm.op_records[5].deferred_vulkan_sync is False
    assert rm.op_records[6].profile == "prefill"
    assert rm.op_records[6].start_device == "vulkan"
    assert rm.op_records[7].profile == "prefill"
    assert rt_mix.snapshot("decode").gpu_state == "degraded"
    assert rt_mix.snapshot("prefill").gpu_state == "healthy"
    assert rt_mix.snapshot("prefill").state == "gpu_sticky"

    pipe_dec.close()
    pipe_pre.close()
    pipe_mix.close()


if __name__ == "__main__":
    tilelang.testing.main()
