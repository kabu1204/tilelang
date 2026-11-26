"""Step 3 benchmark: K-loop mid-tile handoff, Vulkan UMA zero-copy, and CPU burst tail latency."""

from __future__ import annotations

import math
import os
import random
import statistics
import threading
import time

import numpy as np
import torch

from tilelang.handoff import compile_preemptive_tile_handoff, query_vulkan_uma_support
import tilelang.language as T


def make_gemm(M: int, N: int, K: int, block_M: int = 64, block_N: int = 64, block_K: int = 32, accum_dtype: str = "float32"):
    @T.prim_func
    def gemm(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16")):
        C = T.empty((M, N), "float16")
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
        return C

    return gemm


def bench_median(fn, warmup: int = 1, runs: int = 3):
    out = None
    for _ in range(warmup):
        out = fn()
    items = [fn() for _ in range(runs)]
    return items, out


def part1_uma_vs_staging_2048():
    M = N = K = 2048
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    C = torch.empty((M, N), dtype=torch.float16).contiguous()
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm_fn = make_gemm(M, N, K, accum_dtype="float32")
    ex = compile_preemptive_tile_handoff(gemm_fn, enable_kloop_handoff=False)
    ex.prestage(A, B)
    uma_args = ex.prepare_uma(A, B)

    print("\n=== 1. 2048x2048x2048 Handoff Overhead: Staging vs UMA Zero-Copy (accum=float32) ===")
    splits = [0, 128, 270, 512, 896, 1024]
    print(f"{'mode':>12} {'split':>6} {'cpu_ms':>9} {'up_ms':>8} {'vk_ms':>9} {'cb_ms':>8} {'total_ms':>9} {'max_err':>9}")
    for mode in ("ondemand", "prestaged", "uma"):
        for k in splits:
            if mode == "ondemand":
                runs, last_r = bench_median(lambda k=k: ex.run(A, B, C, tile_split=k, use_prestaged=False))
            elif mode == "prestaged":
                runs, last_r = bench_median(lambda k=k: ex.run(A, B, C, tile_split=k, use_prestaged=True))
            else:
                runs, last_r = bench_median(lambda k=k: ex.run(*uma_args, tile_split=k, use_uma=True))
            err = (last_r.output.float() - ref.float()).abs().max().item()
            print(
                f"{mode:>12} {k:6d} "
                f"{statistics.median(r.cpu_ms for r in runs):9.3f} "
                f"{statistics.median(r.vk_upload_ms for r in runs):8.3f} "
                f"{statistics.median(r.vk_kernel_ms for r in runs):9.3f} "
                f"{statistics.median(r.vk_copyback_ms for r in runs):8.3f} "
                f"{statistics.median(r.total_ms for r in runs):9.3f} "
                f"{err:9.5f}"
            )


def part2_skinny_decode_gemm():
    M, N, K = 64, 128, 65536
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm_fn = make_gemm(M, N, K, accum_dtype="float32")
    ex_tile = compile_preemptive_tile_handoff(gemm_fn, enable_kloop_handoff=False)
    ex_kloop = compile_preemptive_tile_handoff(gemm_fn, enable_kloop_handoff=True)

    uma_tile = ex_tile.prepare_uma(A, B)
    uma_kloop = ex_kloop.prepare_uma(A, B)

    print("\n=== 2. Skinny / Decode GEMM (64x128x65536, G=2, Kt=2048) Deterministic Mid-Tile K-Splits (UMA) ===")
    print(
        f"{'(t,k)':>10} {'cpu_t':>6} {'comp_k':>7} {'gpu_t':>6} {'cpu_ms':>8} {'up_ms':>7} {'vk_ms':>8} {'cb_ms':>7} {'total_ms':>9} {'max_err':>9}"
    )
    for ts, ks in [(0, 0), (0, 512), (0, 1024), (1, 700), (1, 1500), (2, 0)]:
        runs, last_r = bench_median(lambda ts=ts, ks=ks: ex_kloop.run(*uma_kloop, tile_split=ts, k_split=ks, use_uma=True))
        err = (last_r.output.float() - ref.float()).abs().max().item()
        print(
            f"{f'({ts},{ks})':>10} {last_r.cpu_tiles:6d} {last_r.completed_k:7d} {last_r.gpu_tiles:6d} "
            f"{statistics.median(r.cpu_ms for r in runs):8.3f} "
            f"{statistics.median(r.vk_upload_ms for r in runs):7.3f} "
            f"{statistics.median(r.vk_kernel_ms for r in runs):8.3f} "
            f"{statistics.median(r.vk_copyback_ms for r in runs):7.3f} "
            f"{statistics.median(r.total_ms for r in runs):9.3f} "
            f"{err:9.5f}"
        )

    # Warm up before live preemption comparison
    ex_tile.run(*uma_tile, tile_split=1, use_uma=True)
    ex_kloop.run(*uma_kloop, tile_split=0, k_split=16, use_uma=True)

    r_step2 = ex_tile.run(*uma_tile, preempt_after_ms=2.0, use_uma=True)
    r_step3 = ex_kloop.run(*uma_kloop, preempt_after_ms=2.0, use_uma=True)
    e_step2 = (r_step2.output.float() - ref.float()).abs().max().item()
    e_step3 = (r_step3.output.float() - ref.float()).abs().max().item()
    print("\n--- Live Preemption on Decode GEMM (preempt_after_ms=2.0, use_uma=True) ---")
    print(
        f"Step 2 Outer-Tile-Only: cpu_tiles={r_step2.cpu_tiles}/{r_step2.total_tiles}, "
        f"cpu_ms={r_step2.cpu_ms:.3f}, vk_ms={r_step2.vk_kernel_ms:.3f}, total_ms={r_step2.total_ms:.3f}, max_err={e_step2:.5f}"
    )
    print(
        f"Step 3 Tile + K-Loop  : cpu_tiles={r_step3.cpu_tiles}/{r_step3.total_tiles}, comp_k={r_step3.completed_k}/{r_step3.total_k_steps}, "
        f"cpu_ms={r_step3.cpu_ms:.3f}, vk_ms={r_step3.vk_kernel_ms:.3f}, total_ms={r_step3.total_ms:.3f}, max_err={e_step3:.5f}"
    )


def _cpu_contention_worker(burst_active: threading.Event, stop_flag: threading.Event) -> None:
    x = torch.randn((384, 384), dtype=torch.float32)
    y = torch.randn((384, 384), dtype=torch.float32)
    out = torch.empty((384, 384), dtype=torch.float32)
    while not stop_flag.is_set():
        burst_active.wait(timeout=0.05)
        while burst_active.is_set() and not stop_flag.is_set():
            # torch.mm releases the Python GIL in C++/Accelerate so it models OS-level CPU/memory
            # contention without starving Python threading.Timer delivery inside this process.
            torch.mm(x, y, out=out)


def _run_burst_trials(fn, n_trials: int, burst_mask: list[bool], ref: torch.Tensor):
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    burst_active = threading.Event()
    stop_flag = threading.Event()
    n_burners = max(4, min(10, os.cpu_count() or 4))
    threads = [threading.Thread(target=_cpu_contention_worker, args=(burst_active, stop_flag), daemon=True) for _ in range(n_burners)]
    for t in threads:
        t.start()

    latencies: list[float] = []
    cpu_times: list[float] = []
    max_err = 0.0
    cpu_tiles_list: list[int] = []
    comp_k_list: list[int] = []
    try:
        for i in range(n_trials):
            burst_timer: threading.Timer | None = None
            if burst_mask[i]:
                burst_active.set()
                burst_timer = threading.Timer(0.035, burst_active.clear)
                burst_timer.daemon = True
                burst_timer.start()
            else:
                burst_active.clear()

            res = fn()
            burst_active.clear()
            if burst_timer is not None:
                burst_timer.cancel()

            latencies.append(res.total_ms)
            cpu_times.append(res.cpu_ms)
            cpu_tiles_list.append(res.cpu_tiles)
            comp_k_list.append(res.completed_k)
            err = (res.output.float() - ref.float()).abs().max().item()
            max_err = max(max_err, err)
            time.sleep(0.002)
    finally:
        burst_active.clear()
        stop_flag.set()
        for t in threads:
            t.join(timeout=1.0)
        torch.set_num_threads(prev_threads)

    arr = np.array(latencies, dtype=np.float64)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "avg_cpu_tiles": float(np.mean(cpu_tiles_list)),
        "avg_comp_k": float(np.mean(comp_k_list)),
        "max_err": max_err,
    }


def part3_foreground_interference_tail_latency():
    M, N, K = 64, 256, 32768
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    C = torch.empty((M, N), dtype=torch.float16).contiguous()
    ref = (A.float() @ B.float()).to(torch.float16)

    gemm_fn = make_gemm(M, N, K, accum_dtype="float32")
    ex_tile = compile_preemptive_tile_handoff(gemm_fn, enable_kloop_handoff=False)
    ex_kloop = compile_preemptive_tile_handoff(gemm_fn, enable_kloop_handoff=True)
    uma_kloop = ex_kloop.prepare_uma(A, B)

    # Warm up all executors prior to trials.
    ex_tile.run(A, B, C, tile_split=4, use_prestaged=False)
    ex_tile.run(A, B, C, tile_split=1, use_prestaged=False)
    ex_kloop.run(A, B, C, tile_split=0, k_split=16, use_prestaged=False)
    ex_kloop.run(*uma_kloop, tile_split=0, k_split=16, use_uma=True)

    n_trials = 30
    rng = random.Random(42)
    burst_mask = [rng.random() < 0.35 for _ in range(n_trials)]

    modes = [
        ("Pure CPU (bursts)", lambda: ex_tile.run(A, B, C, tile_split=4)),
        ("Step 2 Tile (Staging)", lambda: ex_tile.run(A, B, C, preempt_after_ms=3.0, use_prestaged=False)),
        ("Step 3 K-Loop (Staging)", lambda: ex_kloop.run(A, B, C, preempt_after_ms=3.0, use_prestaged=False)),
        ("Step 3 K-Loop + UMA", lambda: ex_kloop.run(*uma_kloop, preempt_after_ms=3.0, use_uma=True)),
    ]

    print(
        f"\n=== 3. Foreground CPU Interference Tail Latency (64x256x32768, G=4, Kt=1024, "
        f"{n_trials} trials, {sum(burst_mask)} bursts, SLA=3.0 ms) ==="
    )
    print(f"{'Mode':>25} {'P50(ms)':>8} {'P90(ms)':>8} {'P95(ms)':>8} {'P99(ms)':>8} {'Max(ms)':>8} {'AvgT':>6} {'AvgK':>6} {'max_err':>8}")
    for label, fn in modes:
        stats = _run_burst_trials(fn, n_trials, burst_mask, ref)
        print(
            f"{label:>25} {stats['p50']:8.2f} {stats['p90']:8.2f} {stats['p95']:8.2f} "
            f"{stats['p99']:8.2f} {stats['max']:8.2f} {stats['avg_cpu_tiles']:6.2f} "
            f"{stats['avg_comp_k']:6.1f} {stats['max_err']:8.5f}"
        )


def main():
    print("Vulkan UMA capability:", query_vulkan_uma_support(0))
    part1_uma_vs_staging_2048()
    part2_skinny_decode_gemm()
    part3_foreground_interference_tail_latency()


if __name__ == "__main__":
    main()
