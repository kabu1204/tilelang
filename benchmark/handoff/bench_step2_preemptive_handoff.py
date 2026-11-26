"""Step 2 benchmark: 2048x2048x2048 preemptive CPU -> Vulkan GPU handoff."""

from __future__ import annotations

import ctypes
import math
import statistics
import time

import torch

import tilelang
from tilelang import tvm
from tilelang.handoff import compile_preemptive_tile_handoff
import tilelang.language as T


def make_gemm(M: int, N: int, K: int, block_M: int = 64, block_N: int = 64, block_K: int = 32, accum_dtype: str = "float16"):
    @T.prim_func
    def gemm(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16"), C: T.Tensor((M, N), "float16")):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), "float16")
            B_s = T.alloc_shared((block_K, block_N), "float16")
            C_l = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_l)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_s)
                T.copy(B[ko * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, C[by * block_M, bx * block_N])

    return gemm


def bench_median(fn, warmup: int = 1, runs: int = 3):
    out = None
    for _ in range(warmup):
        out = fn()
    items = [fn() for _ in range(runs)]
    return items, out


def run_suite(accum_dtype: str) -> None:
    M = N = K = 2048
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    C = torch.empty((M, N), dtype=torch.float16).contiguous()
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm_fn = make_gemm(M, N, K, accum_dtype=accum_dtype)
    raw_cpu = tilelang.compile(gemm_fn, out_idx=None, target="c", execution_backend="cython")
    raw_vk = tilelang.compile(gemm_fn, out_idx=None, target="vulkan", execution_backend="tvm_ffi")
    executor = compile_preemptive_tile_handoff(gemm_fn, out_idx=[2])

    dev = tvm.vulkan(0)
    vk_A = tvm.runtime.empty((M, K), "float16", dev)
    vk_B = tvm.runtime.empty((K, N), "float16", dev)
    vk_C = tvm.runtime.empty((M, N), "float16", dev)
    tvm.runtime._ffi_api.TVMTensorCopyFromBytes(vk_A, ctypes.c_void_p(A.data_ptr()), A.numel() * 2)
    tvm.runtime._ffi_api.TVMTensorCopyFromBytes(vk_B, ctypes.c_void_p(B.data_ptr()), B.numel() * 2)
    dev.sync()

    print(f"\n==================== 2048x2048x2048 (G=1024 tiles) accum={accum_dtype} ====================")

    # 1. Baseline overhead comparison
    def _run_raw_cpu():
        t0 = time.perf_counter()
        raw_cpu(A, B, C)
        return (time.perf_counter() - t0) * 1000.0

    def _run_raw_vk_kernel():
        t0 = time.perf_counter()
        raw_vk(vk_A, vk_B, vk_C)
        dev.sync()
        return (time.perf_counter() - t0) * 1000.0

    def _run_raw_vk_e2e():
        t0 = time.perf_counter()
        raw_vk(vk_A, vk_B, vk_C)
        dev.sync()
        tvm.runtime._ffi_api.TVMTensorCopyToBytes(vk_C, ctypes.c_void_p(C.data_ptr()), C.numel() * 2)
        dev.sync()
        return (time.perf_counter() - t0) * 1000.0

    executor.prestage(A, B, C)

    raw_cpu_ms = statistics.median(bench_median(_run_raw_cpu, warmup=1, runs=3)[0])
    pre_cpu_runs, _ = bench_median(lambda: executor.run(A, B, C, tile_split=1024, use_prestaged=True), warmup=1, runs=3)
    pre_cpu_ms = statistics.median(r.total_ms for r in pre_cpu_runs)

    raw_vk_k_ms = statistics.median(bench_median(_run_raw_vk_kernel, warmup=2, runs=5)[0])
    raw_vk_e2e_ms = statistics.median(bench_median(_run_raw_vk_e2e, warmup=1, runs=3)[0])
    off_vk_runs, _ = bench_median(lambda: executor.run(A, B, C, tile_split=0, use_prestaged=True), warmup=2, runs=5)
    off_vk_k_ms = statistics.median(r.vk_kernel_ms for r in off_vk_runs)
    off_vk_cb_ms = statistics.median(r.vk_copyback_ms for r in off_vk_runs)
    off_vk_e2e_ms = statistics.median(r.total_ms for r in off_vk_runs)

    print(
        f"Baseline CPU: raw={raw_cpu_ms:.3f} ms vs preemptible(k=1024)={pre_cpu_ms:.3f} ms "
        f"({(pre_cpu_ms - raw_cpu_ms) / raw_cpu_ms * 100:+.2f}%)"
    )
    print(
        f"Baseline VK : raw_kernel={raw_vk_k_ms:.3f} ms (e2e={raw_vk_e2e_ms:.3f} ms) vs "
        f"offset(k=0)_kernel={off_vk_k_ms:.3f} ms cb={off_vk_cb_ms:.3f} ms e2e={off_vk_e2e_ms:.3f} ms"
    )

    # 2. Deterministic split sweep
    splits = [0, 128, 256, 270, 512, 768, 896, 1024]
    for use_prestaged in (True, False):
        print(f"\n--- Deterministic split sweep (use_prestaged={use_prestaged}) ---")
        print(f"{'split':>6} {'gpu':>5} {'cpu_ms':>9} {'upload_ms':>10} {'vk_ms':>9} {'cb_ms':>9} {'total_ms':>9} {'max_err':>9}")
        for k in splits:
            runs_data, last_res = bench_median(
                lambda k=k, p=use_prestaged: executor.run(A, B, C, tile_split=k, use_prestaged=p),
                warmup=1,
                runs=3,
            )
            err = torch.max(torch.abs(last_res.output.float() - ref.float())).item()
            print(
                f"{k:6d} {1024 - k:5d} "
                f"{statistics.median(r.cpu_ms for r in runs_data):9.3f} "
                f"{statistics.median(r.vk_upload_ms for r in runs_data):10.3f} "
                f"{statistics.median(r.vk_kernel_ms for r in runs_data):9.3f} "
                f"{statistics.median(r.vk_copyback_ms for r in runs_data):9.3f} "
                f"{statistics.median(r.total_ms for r in runs_data):9.3f} "
                f"{err:9.5f}"
            )

    # 3. Live async timer preemption sweep
    print("\n--- Live async timer preemption sweep (use_prestaged=True) ---")
    print(f"{'budget_ms':>9} {'cpu_tiles':>10} {'gpu_tiles':>10} {'cpu_ms':>9} {'vk_ms':>9} {'cb_ms':>9} {'total_ms':>9} {'max_err':>9}")
    for budget_ms in (5.0, 15.0, 30.0, 60.0):
        res = executor.run(A, B, C, preempt_after_ms=budget_ms, use_prestaged=True)
        err = torch.max(torch.abs(res.output.float() - ref.float())).item()
        print(
            f"{budget_ms:9.1f} {res.cpu_tiles:10d} {res.gpu_tiles:10d} "
            f"{res.cpu_ms:9.3f} {res.vk_kernel_ms:9.3f} {res.vk_copyback_ms:9.3f} {res.total_ms:9.3f} {err:9.5f}"
        )


def main() -> None:
    if not tvm.vulkan(0).exist:
        raise RuntimeError("Vulkan device not found")
    for accum in ("float16", "float32"):
        run_suite(accum)


if __name__ == "__main__":
    main()
