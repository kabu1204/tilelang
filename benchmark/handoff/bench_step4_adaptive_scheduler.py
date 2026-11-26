"""Step 4 benchmark: native C++ watchdog, adaptive online scheduler, and safety guards."""

from __future__ import annotations

import math
import os
import random
import statistics
import threading
import time

import numpy as np
import torch

import tilelang
from tilelang import tvm
from tilelang.handoff import (
    AdaptiveHandoffPolicy,
    compile_preemptive_tile_handoff,
    has_native_handoff_monitor,
    query_vulkan_uma_support,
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
    ref = (A.float() @ B.float()).to(torch.float16)
    return A, B, ref


def scenario1_uncontended_overhead():
    M, N, K = 64, 256, 32768
    A, B, ref = _make_inputs(M, N, K)
    gemm_fn = make_gemm(M, N, K, accum_dtype="float32")
    ex = compile_preemptive_tile_handoff(gemm_fn, enable_kloop_handoff=True, k_check_stride=2, progress_stride=2)
    uma_args = ex.prepare_uma(A, B)
    # One full CPU pass warms dyld/pages before calibration on the very first op of the process.
    ex.run(*uma_args, tile_split=4, use_uma=True)
    model = ex.calibrate(*uma_args, use_uma=True, warmup=3, runs=3)

    print(
        f"\n=== 1. Uncontended Decode GEMM (64x256x32768, UMA) | "
        f"calibrated cpu={model.cpu_base_ms:.2f}ms vk_fixed={model.vk_fixed_ms:.2f}ms vk_full={model.vk_full_ms:.2f}ms ==="
    )
    configs = [
        ("Pure CPU", lambda: ex.run(*uma_args, tile_split=4, use_uma=True)),
        (
            "Adaptive Slowdown",
            lambda: ex.run(*uma_args, use_uma=True, policy=AdaptiveHandoffPolicy(mode="slowdown"), cost_model=model),
        ),
        (
            "Adaptive SLA (28ms)",
            lambda: ex.run(*uma_args, use_uma=True, policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=28.0), cost_model=model),
        ),
        (
            "Adaptive SLA (15ms)",
            lambda: ex.run(*uma_args, use_uma=True, policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=15.0), cost_model=model),
        ),
        ("Static Timer (3.0ms)", lambda: ex.run(*uma_args, preempt_after_ms=3.0, use_uma=True)),
    ]
    print(f"{'Policy':>22} {'preempt%':>9} {'cpu_ms':>8} {'vk_ms':>8} {'total_ms':>9} {'polls':>6} {'reason':>16} {'max_err':>8}")
    for label, fn in configs:
        fn()
        fn()
        runs = [fn() for _ in range(5)]
        pre_pct = 100.0 * sum(1 for r in runs if r.preempted) / len(runs)
        err = max((r.output.float() - ref.float()).abs().max().item() for r in runs)
        print(
            f"{label:>22} {pre_pct:8.1f}% "
            f"{statistics.median(r.cpu_ms for r in runs):8.2f} "
            f"{statistics.median(r.vk_kernel_ms for r in runs):8.2f} "
            f"{statistics.median(r.total_ms for r in runs):9.2f} "
            f"{statistics.median(r.monitor_polls for r in runs):6.1f} "
            f"{runs[-1].trigger_reason:>16} {err:8.5f}"
        )


def _cpu_burner_worker(burst_active: threading.Event, stop_flag: threading.Event) -> None:
    x = torch.randn((384, 384), dtype=torch.float32)
    y = torch.randn((384, 384), dtype=torch.float32)
    out = torch.empty((384, 384), dtype=torch.float32)
    while not stop_flag.is_set():
        burst_active.wait(timeout=0.05)
        while burst_active.is_set() and not stop_flag.is_set():
            torch.mm(x, y, out=out)


def _gil_spinner_worker(gil_active: threading.Event, stop_flag: threading.Event) -> None:
    acc = 0
    while not stop_flag.is_set():
        gil_active.wait(timeout=0.05)
        while gil_active.is_set() and not stop_flag.is_set():
            for i in range(50000):
                acc = (acc + i) & 0xFFFF


def scenario2_bursty_interference_and_gil_timer():
    M, N, K = 64, 256, 32768
    A, B, ref = _make_inputs(M, N, K)
    gemm_fn = make_gemm(M, N, K, accum_dtype="float32")
    ex = compile_preemptive_tile_handoff(gemm_fn, enable_kloop_handoff=True)
    uma_args = ex.prepare_uma(A, B)
    model = ex.calibrate(*uma_args, use_uma=True)

    # Warmup
    ex.run(*uma_args, tile_split=0, k_split=16, use_uma=True)

    print("\n=== 2a. Timer Wakeup Jitter Under GIL + CPU Contention (preempt_after_ms=3.0, UMA) ===")
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    burst_active = threading.Event()
    gil_active = threading.Event()
    stop_flag = threading.Event()
    n_burners = max(12, 2 * (os.cpu_count() or 6))
    workers = [threading.Thread(target=_cpu_burner_worker, args=(burst_active, stop_flag), daemon=True) for _ in range(n_burners)]
    workers.append(threading.Thread(target=_gil_spinner_worker, args=(gil_active, stop_flag), daemon=True))
    for w in workers:
        w.start()

    try:
        for label, use_native in [("Py threading.Timer", False), ("Native C++ Monitor", True)]:
            cpu_times = []
            tot_times = []
            for _ in range(8):
                burst_active.set()
                gil_active.set()
                r = ex.run(*uma_args, preempt_after_ms=3.0, use_uma=True, use_native_timer=use_native)
                gil_active.clear()
                burst_active.clear()
                cpu_times.append(r.cpu_ms)
                tot_times.append(r.total_ms)
                time.sleep(0.002)
            c_arr = np.array(cpu_times)
            t_arr = np.array(tot_times)
            print(
                f"{label:>22}: cpu_ms P50={np.percentile(c_arr, 50):6.2f} P95={np.percentile(c_arr, 95):6.2f} Max={np.max(c_arr):6.2f} | "
                f"total_ms P50={np.percentile(t_arr, 50):6.2f} P95={np.percentile(t_arr, 95):6.2f} Max={np.max(t_arr):6.2f}"
            )
    finally:
        gil_active.clear()
        burst_active.clear()
        stop_flag.set()
        for w in workers:
            w.join(timeout=1.0)
        torch.set_num_threads(prev_threads)

    # 2b. Bursty OS CPU oversubscription trials
    n_trials = 30
    rng = random.Random(42)
    burst_mask = [rng.random() < 0.35 for _ in range(n_trials)]

    modes = [
        ("Pure CPU (bursts)", lambda: ex.run(*uma_args, tile_split=4, use_uma=True)),
        ("Py Timer (3ms, UMA)", lambda: ex.run(*uma_args, preempt_after_ms=3.0, use_uma=True, use_native_timer=False)),
        ("Native Timer (3ms, UMA)", lambda: ex.run(*uma_args, preempt_after_ms=3.0, use_uma=True, use_native_timer=True)),
        (
            "Adaptive Slowdown (UMA)",
            lambda: ex.run(
                *uma_args,
                use_uma=True,
                policy=AdaptiveHandoffPolicy(mode="slowdown", slowdown_threshold=1.35, consecutive_slow_polls=2),
                cost_model=model,
            ),
        ),
        (
            "Adaptive SLA (15ms, UMA)",
            lambda: ex.run(
                *uma_args,
                use_uma=True,
                policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=15.0),
                cost_model=model,
            ),
        ),
    ]

    print(
        f"\n=== 2b. Oversubscribed Bursty CPU Interference (64x256x32768, {n_trials} trials, "
        f"{sum(burst_mask)} bursts, {n_burners} burner threads) ==="
    )
    print(f"{'Mode':>26} {'P50(ms)':>8} {'P90(ms)':>8} {'P95(ms)':>8} {'P99(ms)':>8} {'Max(ms)':>8} {'Pre%':>6} {'max_err':>8}")

    for label, fn in modes:
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        ba = threading.Event()
        sf = threading.Event()
        ts = [threading.Thread(target=_cpu_burner_worker, args=(ba, sf), daemon=True) for _ in range(n_burners)]
        for t in ts:
            t.start()

        lats = []
        pre_cnt = 0
        max_err = 0.0
        try:
            for b in burst_mask:
                bt = None
                if b:
                    ba.set()
                    bt = threading.Timer(0.06, ba.clear)
                    bt.daemon = True
                    bt.start()
                else:
                    ba.clear()
                res = fn()
                ba.clear()
                if bt is not None:
                    bt.cancel()
                lats.append(res.total_ms)
                pre_cnt += int(res.preempted)
                max_err = max(max_err, (res.output.float() - ref.float()).abs().max().item())
                time.sleep(0.002)
        finally:
            ba.clear()
            sf.set()
            for t in ts:
                t.join(timeout=1.0)
            torch.set_num_threads(prev_threads)

        arr = np.array(lats, dtype=np.float64)
        print(
            f"{label:>26} {np.percentile(arr, 50):8.2f} {np.percentile(arr, 90):8.2f} "
            f"{np.percentile(arr, 95):8.2f} {np.percentile(arr, 99):8.2f} {np.max(arr):8.2f} "
            f"{100.0 * pre_cnt / n_trials:5.1f}% {max_err:8.5f}"
        )


def scenario3_breakeven_and_small_op_guards():
    # 3a. Small GEMM (256^3)
    Ms = Ns = Ks = 256
    As, Bs, refs = _make_inputs(Ms, Ns, Ks)
    small_gemm = make_gemm(Ms, Ns, Ks, accum_dtype="float32")
    ex_small = compile_preemptive_tile_handoff(small_gemm, enable_kloop_handoff=True)
    uma_small = ex_small.prepare_uma(As, Bs)
    small_model = ex_small.calibrate(*uma_small, use_uma=True)

    print(
        f"\n=== 3a. Small-Op Bypass Guard (256^3, cpu_base={small_model.cpu_base_ms:.2f}ms, vk_fixed={small_model.vk_fixed_ms:.2f}ms) ==="
    )
    for label, fn in [
        ("Pure CPU", lambda: ex_small.run(*uma_small, tile_split=16, use_uma=True)),
        ("Static Timer (0.05ms)", lambda: ex_small.run(*uma_small, preempt_after_ms=0.05, use_uma=True)),
        (
            "Adaptive SLA (0.2ms)",
            lambda: ex_small.run(
                *uma_small,
                use_uma=True,
                policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=0.2, min_cpu_ms_for_handoff=1.0),
                cost_model=small_model,
            ),
        ),
    ]:
        fn()
        runs = [fn() for _ in range(5)]
        err = max((r.output.float() - refs.float()).abs().max().item() for r in runs)
        print(
            f"{label:>24}: total_ms={statistics.median(r.total_ms for r in runs):6.2f} "
            f"preempted={runs[-1].preempted} reason={runs[-1].trigger_reason} max_err={err:.5f}"
        )

    # 3b. Late preemption protection near completion on 64x256x32768
    M, N, K = 64, 256, 32768
    A, B, ref = _make_inputs(M, N, K)
    ex = compile_preemptive_tile_handoff(make_gemm(M, N, K), enable_kloop_handoff=True)
    uma_args = ex.prepare_uma(A, B)
    model = ex.calibrate(*uma_args, use_uma=True)

    late_ms = max(1.0, model.cpu_base_ms * 0.94)
    print(f"\n=== 3b. Late Preemption Break-Even Guard (triggering at ~94% = {late_ms:.2f}ms) ===")
    r_static = ex.run(*uma_args, preempt_after_ms=late_ms, use_uma=True)
    r_guard = ex.run(
        *uma_args,
        use_uma=True,
        policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=late_ms + 0.2, warmup_observe_ms=late_ms, poll_interval_ms=0.5, min_savings_ms=1.0),
        cost_model=model,
    )
    for label, r in [("Static Late Timer", r_static), ("Adaptive Break-Even", r_guard)]:
        err = (r.output.float() - ref.float()).abs().max().item()
        print(
            f"{label:>22}: cpu={r.cpu_ms:6.2f}ms vk={r.vk_kernel_ms:5.2f}ms total={r.total_ms:6.2f}ms "
            f"preempted={r.preempted} reason={r.trigger_reason} max_err={err:.5f}"
        )


def scenario4_gpu_busy_avoidance():
    M, N, K = 64, 256, 32768
    A, B, ref = _make_inputs(M, N, K)
    ex = compile_preemptive_tile_handoff(make_gemm(M, N, K), enable_kloop_handoff=True)
    uma_args = ex.prepare_uma(A, B)
    model = ex.calibrate(*uma_args, use_uma=True)

    # Background Vulkan 2048^3 workload holding the GPU queue busy on a separate thread
    @T.prim_func
    def bg_gemm(
        bg_A: T.Tensor((2048, 2048), "float16"),
        bg_B: T.Tensor((2048, 2048), "float16"),
        bg_C: T.Tensor((2048, 2048), "float16"),
    ):
        with T.Kernel(T.ceildiv(2048, 64), T.ceildiv(2048, 64), threads=128) as (bx, by):
            A_s = T.alloc_shared((64, 32), "float16")
            B_s = T.alloc_shared((32, 64), "float16")
            C_l = T.alloc_fragment((64, 64), "float32")
            T.clear(C_l)
            for ko in T.Pipelined(T.ceildiv(2048, 32), num_stages=0):
                T.copy(bg_A[by * 64, ko * 32], A_s)
                T.copy(bg_B[ko * 32, bx * 64], B_s)
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, bg_C[by * 64, bx * 64])

    bg_vk = tilelang.compile(bg_gemm, out_idx=None, target="vulkan", execution_backend="tvm_ffi")
    vk_dev = tvm.vulkan(0)
    bg_a = tvm.runtime.empty((2048, 2048), "float16", vk_dev)
    bg_b = tvm.runtime.empty((2048, 2048), "float16", vk_dev)
    bg_c = tvm.runtime.empty((2048, 2048), "float16", vk_dev)

    vk_active = threading.Event()
    vk_stop = threading.Event()
    vk_ready = threading.Event()
    bg_errors: list[BaseException] = []

    def _vulkan_contention_worker() -> None:
        try:
            bg_vk(bg_a, bg_b, bg_c)
            vk_dev.sync()
            vk_ready.set()
            while not vk_stop.is_set():
                vk_active.wait(timeout=0.05)
                while vk_active.is_set() and not vk_stop.is_set():
                    for _ in range(3):
                        bg_vk(bg_a, bg_b, bg_c)
                    vk_dev.sync()
        except BaseException as exc:  # pragma: no cover - diagnostic fallback
            bg_errors.append(exc)
            vk_ready.set()

    bg_thread = threading.Thread(target=_vulkan_contention_worker, daemon=True)
    bg_thread.start()
    vk_ready.wait(timeout=5.0)

    busy_flag = torch.ones((1,), dtype=torch.int32, device="cpu")
    print("\n=== 4. GPU-Busy Avoidance Guard (concurrent 2048^3 Vulkan queue contention, gpu_busy_flag[0]=1) ===")
    try:
        vk_active.set()
        time.sleep(0.005)
        r_blind = ex.run(*uma_args, preempt_after_ms=3.0, use_uma=True)
        r_guarded = ex.run(
            *uma_args,
            use_uma=True,
            policy=AdaptiveHandoffPolicy(mode="sla", sla_ms=5.0, warmup_observe_ms=0.5, poll_interval_ms=0.5),
            cost_model=model,
            gpu_busy_flag=busy_flag,
        )
    finally:
        vk_active.clear()
        vk_stop.set()
        bg_thread.join(timeout=5.0)

    if bg_errors:
        print(f"  [note] background Vulkan thread exited with: {bg_errors[0]!r}")

    for label, r in [("Blind Timer (3ms)", r_blind), ("Adaptive GPU-Busy Guard", r_guarded)]:
        err = (r.output.float() - ref.float()).abs().max().item()
        print(
            f"{label:>24}: cpu={r.cpu_ms:6.2f}ms vk={r.vk_kernel_ms:5.2f}ms total={r.total_ms:6.2f}ms "
            f"preempted={r.preempted} reason={r.trigger_reason} max_err={err:.5f}"
        )


def main():
    print("Vulkan UMA capability:", query_vulkan_uma_support(0))
    print("Native C++ handoff monitor:", has_native_handoff_monitor())
    scenario1_uncontended_overhead()
    scenario2_bursty_interference_and_gil_timer()
    scenario3_breakeven_and_small_op_guards()
    scenario4_gpu_busy_avoidance()


if __name__ == "__main__":
    main()
