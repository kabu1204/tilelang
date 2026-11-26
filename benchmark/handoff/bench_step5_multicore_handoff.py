"""Step 5 benchmark: multi-core CPU work-stealing and preemptive CPU -> Vulkan handoff."""

from __future__ import annotations

import math
import multiprocessing
import statistics
import time

import torch

from tilelang.handoff import (
    AdaptiveHandoffPolicy,
    compile_preemptive_tile_handoff,
    get_cpu_hardware_info,
)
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


def _make_inputs(M: int, N: int, K: int):
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    return A, B


def _mp_pcore_burner(active_evt, stop_evt) -> None:
    torch.set_num_threads(1)
    x = torch.randn((512, 512), dtype=torch.float32)
    y = torch.randn((512, 512), dtype=torch.float32)
    out = torch.empty((512, 512), dtype=torch.float32)
    while not stop_evt.is_set():
        active_evt.wait(timeout=0.05)
        while active_evt.is_set() and not stop_evt.is_set():
            torch.mm(x, y, out=out)


def scenario1_and_2_gemm2048():
    M = N = K = 2048
    flops = 2.0 * M * N * K
    A, B = _make_inputs(M, N, K)
    gemm_fn = make_gemm(M, N, K)

    hw = get_cpu_hardware_info()
    p_cores = max(1, int(hw.get("p_cores", 4)))
    max_t = p_cores
    thread_counts = sorted({t for t in (1, 2, 4, p_cores) if t <= max_t})

    ex = compile_preemptive_tile_handoff(gemm_fn, num_cpu_threads=max_t)
    ex.prestage(A, B)
    uma_args = ex.prepare_uma(A, B)

    # Vulkan-only reference via UMA
    ex.run(*uma_args, tile_split=0, use_uma=True)
    vk_ref_res = ex.run(*uma_args, tile_split=0, use_uma=True)
    ref_vk = vk_ref_res.output.clone()

    print(
        f"\n=== 1. Multi-Core CPU GEMM Scaling (2048^3, G=1024 tiles) | "
        f"hw={hw['logical_cpus']} CPUs ({hw['p_cores']}P + {hw['e_cores']}E) ==="
    )
    print(f"{'Threads':>8} {'cpu_ms':>9} {'total_ms':>9} {'GFLOPS':>9} {'Speedup':>8} {'max_err_vs_vk':>14}")
    base_ms = None
    for t in thread_counts:
        ex.run(*uma_args, use_uma=True, num_cpu_threads=t)
        samples = [ex.run(*uma_args, use_uma=True, num_cpu_threads=t) for _ in range(3)]
        cpu_med = statistics.median(r.cpu_ms for r in samples)
        tot_med = statistics.median(r.total_ms for r in samples)
        if base_ms is None:
            base_ms = cpu_med
        gflops = flops / (cpu_med * 1e-3) / 1e9
        speedup = base_ms / cpu_med
        err = max((r.output.float() - ref_vk.float()).abs().max().item() for r in samples)
        print(f"{t:8d} {cpu_med:9.2f} {tot_med:9.2f} {gflops:9.1f} {speedup:7.2f}x {err:14.5f}")

    handoff_threads = min(4, max_t)
    print(f"\n=== 2. Multi-Core Outer-Tile Preemptive Handoff (2048^3, num_cpu_threads={handoff_threads}, UMA vs Staging) ===")
    print(f"{'Mode':>10} {'Condition':>18} {'cpu_t':>6} {'gpu_t':>6} {'cpu_ms':>8} {'vk_ms':>8} {'total_ms':>9} {'max_err':>9}")

    for mode_label, use_uma, args_to_pass in [("UMA", True, uma_args), ("Staging", False, (A, B))]:
        configs = [
            ("CPU-only", {"tile_split": 1024}),
            ("Vulkan-only", {"tile_split": 0}),
            ("Preempt 2ms", {"preempt_after_ms": 2.0}),
            ("Preempt 5ms", {"preempt_after_ms": 5.0}),
            ("Preempt 10ms", {"preempt_after_ms": 10.0}),
        ]
        for cond, kw in configs:
            ex.run(*args_to_pass, use_uma=use_uma, use_prestaged=False, num_cpu_threads=handoff_threads, **kw)
            runs = [ex.run(*args_to_pass, use_uma=use_uma, use_prestaged=False, num_cpu_threads=handoff_threads, **kw) for _ in range(3)]
            cpu_t = int(statistics.median(r.cpu_tiles for r in runs))
            gpu_t = int(statistics.median(r.gpu_tiles for r in runs))
            c_ms = statistics.median(r.cpu_ms for r in runs)
            vk_ms = statistics.median(r.vk_upload_ms + r.vk_kernel_ms + r.vk_copyback_ms for r in runs)
            t_ms = statistics.median(r.total_ms for r in runs)
            err = max((r.output.float() - ref_vk.float()).abs().max().item() for r in runs)
            print(f"{mode_label:>10} {cond:>18} {cpu_t:6d} {gpu_t:6d} {c_ms:8.2f} {vk_ms:8.2f} {t_ms:9.2f} {err:9.5f}")


def scenario3_multicore_kloop_contention():
    M, N, K = 128, 256, 32768
    A, B = _make_inputs(M, N, K)
    ref = (A.float() @ B.float()).to(torch.float16)
    gemm_fn = make_gemm(M, N, K)

    ex = compile_preemptive_tile_handoff(
        gemm_fn,
        enable_kloop_handoff=True,
        num_cpu_threads=4,
        k_check_stride=8,
        progress_stride=8,
    )
    uma_args = ex.prepare_uma(A, B)
    ex.run(*uma_args, use_uma=True)
    model_4t = ex.calibrate(*uma_args, use_uma=True, warmup=2, runs=3, num_cpu_threads=4)

    hw = get_cpu_hardware_info()
    p_cores = max(4, int(hw.get("p_cores", 8)))
    print(
        f"\n=== 3. Multi-Core K-Loop Mid-Tile Handoff Under P-Core Contention (128x256x32768, G=8 tiles, 4 threads, UMA) | "
        f"calibrated 4T cpu={model_4t.cpu_base_ms:.2f}ms vk={model_4t.vk_fixed_ms + model_4t.vk_full_ms:.2f}ms ==="
    )

    ctx = multiprocessing.get_context("spawn")
    active_evt = ctx.Event()
    stop_evt = ctx.Event()
    burners = [ctx.Process(target=_mp_pcore_burner, args=(active_evt, stop_evt), daemon=True) for _ in range(p_cores + 4)]
    for p in burners:
        p.start()

    try:
        # Let burner processes finish Python/PyTorch startup before starting timed runs.
        active_evt.set()
        time.sleep(1.0)
        active_evt.clear()
        time.sleep(0.1)

        configs = [
            ("Clean: CPU 1-core", False, {"num_cpu_threads": 1}),
            ("Clean: CPU 4-core", False, {"num_cpu_threads": 4}),
            ("Clean: Vulkan UMA", False, {"tile_split": 0, "num_cpu_threads": 4}),
            ("Busy: CPU 4-core", True, {"num_cpu_threads": 4}),
            ("Busy: Preempt 3ms", True, {"preempt_after_ms": 3.0, "num_cpu_threads": 4}),
            (
                "Busy: Adaptive Slow",
                True,
                {
                    "num_cpu_threads": 4,
                    "policy": AdaptiveHandoffPolicy(
                        mode="slowdown",
                        slowdown_threshold=1.35,
                        consecutive_slow_polls=2,
                        warmup_observe_ms=0.5,
                        poll_interval_ms=0.5,
                    ),
                    "cost_model": model_4t,
                },
            ),
            (
                "Busy: Adaptive SLA",
                True,
                {
                    "num_cpu_threads": 4,
                    "policy": AdaptiveHandoffPolicy(
                        mode="sla",
                        sla_ms=max(4.0, model_4t.cpu_base_ms * 1.1),
                        warmup_observe_ms=0.5,
                        poll_interval_ms=0.5,
                    ),
                    "cost_model": model_4t,
                },
            ),
        ]

        print(f"{'Scenario':>22} {'cpu_t':>6} {'resumed':>7} {'sum_k':>7} {'reason':>15} {'total_ms':>9} {'max_err':>9}")
        for label, use_busy, kw in configs:
            ex.run(*uma_args, use_uma=True, **kw)
            runs = []
            for _ in range(3):
                if use_busy:
                    active_evt.set()
                    time.sleep(0.005)
                r = ex.run(*uma_args, use_uma=True, **kw)
                if use_busy:
                    active_evt.clear()
                    time.sleep(0.01)
                runs.append(r)
            cpu_t = int(statistics.median(r.cpu_tiles for r in runs))
            resumed = int(statistics.median(r.partial_tiles_resumed for r in runs))
            sum_k = int(statistics.median(r.completed_k for r in runs))
            t_ms = statistics.median(r.total_ms for r in runs)
            err = max((r.output.float() - ref.float()).abs().max().item() for r in runs)
            print(f"{label:>22} {cpu_t:6d} {resumed:7d} {sum_k:7d} {runs[-1].trigger_reason:>15} {t_ms:9.2f} {err:9.5f}")
    finally:
        active_evt.clear()
        stop_evt.set()
        for p in burners:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()


def main():
    scenario1_and_2_gemm2048()
    scenario3_multicore_kloop_contention()


if __name__ == "__main__":
    main()
