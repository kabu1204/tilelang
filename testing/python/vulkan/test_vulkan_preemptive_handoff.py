"""Tests for tile-granularity preemptive CPU -> Vulkan GPU handoff."""

import ctypes
import math
import statistics
import threading
import time

import pytest
import torch

import tilelang
from tilelang import tvm
from tilelang.backend.target import determine_target
from tilelang.handoff import (
    AdaptiveHandoffPolicy,
    HandoffCostModel,
    HandoffMonitorHandle,
    alloc_uma_tensor_pair,
    compile_preemptive_tile_handoff,
    get_cpu_hardware_info,
    has_native_handoff_monitor,
    has_native_handoff_pool,
    inspect_kernel_grid,
    inspect_reduction_loop,
    make_cpu_kloop_preemptible_prim_func,
    make_cpu_preemptible_prim_func,
    make_vulkan_kloop_offset_prim_func,
    make_vulkan_offset_prim_func,
    query_vulkan_uma_support,
    sync_vulkan_uma,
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

    model_uma.update_gpu_observation(0.5, model_uma.vk_fixed_ms + 2.0 * model_uma.vk_full_ms * 0.5)
    assert model_uma.num_gpu_observations == 1
    assert model_uma.gpu_slowdown_ema > 1.0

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


if __name__ == "__main__":
    tilelang.testing.main()
