"""Step 11 benchmark: closed-loop CPU/GPU handoff scheduling under real concurrent GPU interference."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import torch

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bench_step8_llm_decode_and_resident_monitor import _percentile  # noqa: E402
from bench_step10_w4a16_decode_opt_and_gguf import (  # noqa: E402
    _DEFAULT_QWEN25_05B_CACHE,
    OptimizedHandoffQwen2Runner,
    _format_chatml_prompt,
    _generate_fused_qwen2_weights,
    download_qwen25_05b_gguf,
)
from gguf_loader import GGUFFile, SimpleBPETokenizer  # noqa: E402
from gpu_interference import RealMPSGpuLoad, RealOSCpuLoad, RealVulkanGpuLoad, has_mps_gpu  # noqa: E402
import tilelang.language as T  # noqa: E402
from tilelang.handoff import (  # noqa: E402
    AdaptiveHandoffPolicy,
    GpuFallbackMode,
    HandoffPipeline,
    HandoffRuntime,
    alloc_shared_uma_slots,
    compile_preemptive_tile_handoff,
    concat_w4a16_weights,
    make_w8a16_gemv_kernel,
)


def _make_qwen_runtime(
    *,
    enable_batch_gpu_ema: bool = True,
    enable_gpu_recovery: bool = True,
    gpu_fallback_mode: GpuFallbackMode = "cost_aware",
    gpu_degraded_threshold: float = 2.2,
    gpu_recovery_threshold: float = 1.6,
    gpu_cooldown_ms: float = 120.0,
    max_gpu_cooldown_ms: float = 1000.0,
    gpu_ema_alpha: float = 0.5,
    min_gpu_ema_vk_ms: float = 2.0,
) -> HandoffRuntime:
    policy = AdaptiveHandoffPolicy(
        mode="slowdown",
        slowdown_threshold=1.35,
        consecutive_slow_polls=1,
        warmup_observe_ms=0.15,
        poll_interval_ms=0.15,
        min_savings_ms=0.0,
        min_cpu_ms_for_handoff=0.15,
    )
    return HandoffRuntime(
        policy=policy,
        sticky_enter_preemptions=1,
        sticky_enter_slowdown=1.35,
        sticky_exit_slowdown=1.20,
        sticky_enter_slow_ops=4,
        min_sticky_ops=24,
        sticky_cooldown_ms=60.0,
        max_sticky_cooldown_ms=250.0,
        batch_vulkan_ops=True,
        enable_batch_gpu_ema=enable_batch_gpu_ema,
        enable_gpu_recovery=enable_gpu_recovery,
        gpu_fallback_mode=gpu_fallback_mode,
        gpu_degraded_threshold=gpu_degraded_threshold,
        gpu_recovery_threshold=gpu_recovery_threshold,
        gpu_cooldown_ms=gpu_cooldown_ms,
        max_gpu_cooldown_ms=max_gpu_cooldown_ms,
        gpu_ema_alpha=gpu_ema_alpha,
        min_gpu_ema_vk_ms=min_gpu_ema_vk_ms,
    )


def _make_heavy_fp16_gemm(M: int = 64, N: int = 256, K: int = 32768):
    block_M, block_N, block_K = 32, 64, 32

    @T.prim_func
    def heavy_gemm(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16")):
        C = T.empty((M, N), "float16")
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=64) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), "float16")
            B_s = T.alloc_shared((block_K, block_N), "float16")
            C_l = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(C_l)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_s)
                T.copy(B[ko * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, C[by * block_M, bx * block_N])
        return C

    return heavy_gemm


def _bench_pipe_latencies(
    pipe: HandoffPipeline,
    inputs: dict[str, torch.Tensor],
    scalars: dict[str, Any],
    *,
    warmup: int,
    runs: int,
    mode: str,
) -> tuple[float, float]:
    """Run ``pipe`` sequentially in CPU-only or Vulkan-batched mode and return ``(p50_ms, p95_ms)``."""
    if mode == "cpu":
        ov = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe._ops}
    elif mode == "vulkan":
        ov = {op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe._ops) - 1} for i, op in enumerate(pipe._ops)}
    else:
        ov = None

    for _i in range(warmup + runs):
        pipe.run(
            inputs,
            outputs=["out_flat"],
            scalars={**scalars, "kv_len": max(1, scalars.get("kv_len", 1))},
            op_overrides=ov,
            return_op_records=False,
        )
    # Run measured iterations cleanly with fixed scalars (resetting runtime so mode doesn't drift).
    lat_ms: list[float] = []
    for _ in range(runs):
        pipe.runtime.reset()
        t0 = time.perf_counter()
        pipe.run(inputs, outputs=["out_flat"], scalars=scalars, op_overrides=ov, return_op_records=False)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    return _percentile(lat_ms, 50), _percentile(lat_ms, 95)


def scenario1_calibration_and_contention_matrix(
    runner: OptimizedHandoffQwen2Runner,
    shared_pool: dict[str, Any],
    *,
    skip_vulkan_bg: bool = False,
) -> dict[str, Any]:
    """Measure batched calibration accuracy and build the real CPU/GPU hardware contention matrix."""
    print("\n=== 1. Calibration Accuracy & Real Hardware Contention Matrix (24L Qwen2.5-0.5B) ===")
    torch.manual_seed(0)
    H = runner.hidden_size
    x_dec = (torch.randn((1, H), dtype=torch.float32) * 0.1).half()
    x_pre = (torch.randn((64, H), dtype=torch.float32) * 0.1).half()

    rt_dec = _make_qwen_runtime()
    rt_pre = _make_qwen_runtime()
    pipe_dec = runner.build_pipeline(rt_dec, seq_len=1, is_decode=True, use_native_runner=True)
    pipe_pre = runner.build_pipeline(rt_pre, seq_len=64, is_decode=False, use_native_runner=True)
    pipe_dec.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)
    pipe_pre.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)

    models_dec = pipe_dec.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": 16}, unique_executors=True)
    models_pre = pipe_pre.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": 64}, unique_executors=True)

    calibration_summary: dict[str, Any] = {}
    print(
        f"  {'Workload':>20} {'vk_scale':>9} {'pred_vk':>9} {'act_vk':>9} {'vk_err':>8} {'cpu_scale':>10} {'pred_cpu':>9} {'act_cpu':>9} {'cpu_err':>8}"
    )
    for wlabel, pipe, models, inp, sc, warm, iters in [
        ("Decode(24L,S=1)", pipe_dec, models_dec, {"x_in": x_dec}, {"pos_offset": 8, "kv_len": 16}, 3, 10),
        ("Prefill(24L,S=64)", pipe_pre, models_pre, {"x_in": x_pre}, {"pos_offset": 0, "kv_len": 64}, 1, 3),
    ]:
        fixed_vk = max((m.vk_fixed_ms for m in models.values()), default=0.0)
        pred_vk = fixed_vk + sum(m.vk_full_ms for m in models.values()) * pipe._vk_batch_scale
        pred_cpu = sum(m.cpu_base_ms for m in models.values()) * pipe._cpu_batch_scale
        act_vk, _ = _bench_pipe_latencies(pipe, inp, sc, warmup=warm, runs=iters, mode="vulkan")
        act_cpu, _ = _bench_pipe_latencies(pipe, inp, sc, warmup=warm, runs=iters, mode="cpu")
        vk_err = (pred_vk - act_vk) / max(0.01, act_vk) * 100.0
        cpu_err = (pred_cpu - act_cpu) / max(0.01, act_cpu) * 100.0
        calibration_summary[wlabel] = {
            "vk_batch_scale": pipe._vk_batch_scale,
            "cpu_batch_scale": pipe._cpu_batch_scale,
            "pred_vk_ms": pred_vk,
            "act_vk_ms": act_vk,
            "vk_err_pct": vk_err,
            "pred_cpu_ms": pred_cpu,
            "act_cpu_ms": act_cpu,
            "cpu_err_pct": cpu_err,
        }
        print(
            f"  {wlabel:>20} {pipe._vk_batch_scale:>9.3f} {pred_vk:>9.2f} {act_vk:>9.2f} {vk_err:>+7.1f}%"
            f" {pipe._cpu_batch_scale:>10.3f} {pred_cpu:>9.2f} {act_cpu:>9.2f} {cpu_err:>+7.1f}%"
        )

    regimes: list[tuple[str, Any]] = [("Idle", None)]
    if has_mps_gpu():
        regimes.extend(
            [
                ("MPS 1x2048", lambda: RealMPSGpuLoad(num_workers=1, dim=2048, iters_per_sync=4)),
                ("MPS 1x4096", lambda: RealMPSGpuLoad(num_workers=1, dim=4096, iters_per_sync=4)),
                ("MPS 2x4096", lambda: RealMPSGpuLoad(num_workers=2, dim=4096, iters_per_sync=4)),
            ]
        )
    if not skip_vulkan_bg:
        regimes.append(("Vulkan 2x2048", lambda: RealVulkanGpuLoad(num_workers=2, dim=2048, iters_per_sync=3)))
    if has_mps_gpu():

        class _DualLoad:
            def __init__(self):
                self._cpu = RealOSCpuLoad(burst_on_ms=25.0, burst_off_ms=5.0)
                self._gpu = RealMPSGpuLoad(num_workers=2, dim=4096, iters_per_sync=4)

            def __enter__(self):
                self._cpu.__enter__()
                self._gpu.__enter__()
                time.sleep(0.08)
                return self

            def __exit__(self, *exc):
                self._gpu.__exit__(*exc)
                self._cpu.__exit__(*exc)

        regimes.append(("Dual (OS+MPS2x4096)", _DualLoad))
    else:

        class _DualVkLoad:
            def __init__(self):
                self._cpu = RealOSCpuLoad(burst_on_ms=25.0, burst_off_ms=5.0)
                self._gpu = RealVulkanGpuLoad(num_workers=2, dim=2048, iters_per_sync=3)

            def __enter__(self):
                self._cpu.__enter__()
                self._gpu.__enter__()
                time.sleep(0.08)
                return self

            def __exit__(self, *exc):
                self._gpu.__exit__(*exc)
                self._cpu.__exit__(*exc)

        if not skip_vulkan_bg:
            regimes.append(("Dual (OS+VK2x2048)", _DualVkLoad))

    print(f"\n  {'Regime':>22} {'Dec CPU':>9} {'Dec VK':>9} {'Dec Best':>9} {'Pre CPU':>9} {'Pre VK':>9} {'Pre Best':>9}")
    matrix_rows: list[dict[str, Any]] = []
    for rname, loader_cls in regimes:
        if loader_cls is None:
            dec_cpu, _ = _bench_pipe_latencies(pipe_dec, {"x_in": x_dec}, {"pos_offset": 8, "kv_len": 16}, warmup=2, runs=8, mode="cpu")
            dec_vk, _ = _bench_pipe_latencies(pipe_dec, {"x_in": x_dec}, {"pos_offset": 8, "kv_len": 16}, warmup=2, runs=8, mode="vulkan")
            pre_cpu, _ = _bench_pipe_latencies(pipe_pre, {"x_in": x_pre}, {"pos_offset": 0, "kv_len": 64}, warmup=1, runs=2, mode="cpu")
            pre_vk, _ = _bench_pipe_latencies(pipe_pre, {"x_in": x_pre}, {"pos_offset": 0, "kv_len": 64}, warmup=1, runs=2, mode="vulkan")
        else:
            with loader_cls():
                time.sleep(0.08)
                dec_cpu, _ = _bench_pipe_latencies(pipe_dec, {"x_in": x_dec}, {"pos_offset": 8, "kv_len": 16}, warmup=1, runs=6, mode="cpu")
                dec_vk, _ = _bench_pipe_latencies(
                    pipe_dec, {"x_in": x_dec}, {"pos_offset": 8, "kv_len": 16}, warmup=1, runs=6, mode="vulkan"
                )
                pre_cpu, _ = _bench_pipe_latencies(pipe_pre, {"x_in": x_pre}, {"pos_offset": 0, "kv_len": 64}, warmup=1, runs=2, mode="cpu")
                pre_vk, _ = _bench_pipe_latencies(
                    pipe_pre, {"x_in": x_pre}, {"pos_offset": 0, "kv_len": 64}, warmup=1, runs=2, mode="vulkan"
                )
        dec_best = "CPU" if dec_cpu < dec_vk else "Vulkan"
        pre_best = "CPU" if pre_cpu < pre_vk else "Vulkan"
        matrix_rows.append(
            {
                "regime": rname,
                "decode_cpu_ms": dec_cpu,
                "decode_vk_ms": dec_vk,
                "decode_winner": dec_best,
                "prefill_cpu_ms": pre_cpu,
                "prefill_vk_ms": pre_vk,
                "prefill_winner": pre_best,
            }
        )
        print(f"  {rname:>22} {dec_cpu:>9.2f} {dec_vk:>9.2f} {dec_best:>9} {pre_cpu:>9.2f} {pre_vk:>9.2f} {pre_best:>9}")

    pipe_dec.close()
    pipe_pre.close()
    return {"calibration": calibration_summary, "contention_matrix": matrix_rows}


def scenario2_single_op_heavy_gemm_timeline() -> dict[str, Any]:
    """Single-op heavy FP16 K-loop GEMM (64x256x32768) across OS CPU -> Real GPU -> OS CPU recovery."""
    print("\n=== 2. Single-Op Heavy FP16 K-Loop GEMM (64x256x32768) 3-Phase Live Timeline ===")
    M, N, K = 64, 256, 32768
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).half()
    B = (torch.randn((K, N), dtype=torch.float32) * scale).half()
    ref = (A.float() @ B.float()).half()

    ex = compile_preemptive_tile_handoff(
        _make_heavy_fp16_gemm(M, N, K),
        enable_kloop_handoff=True,
        num_cpu_threads=4,
        k_check_stride=8,
        progress_stride=8,
    )

    gpu_cls = (
        (lambda: RealMPSGpuLoad(num_workers=2, dim=4096, iters_per_sync=4, start_active=False))
        if has_mps_gpu()
        else (lambda: RealVulkanGpuLoad(num_workers=2, dim=2048, iters_per_sync=3, start_active=False))
    )

    def _run_mode(mode_name: str, *, enable_recovery: bool = True) -> dict[str, Any]:
        is_baseline = mode_name in ("Pure CPU", "Pure Vulkan", "Static Timer (2ms)")
        policy = AdaptiveHandoffPolicy(
            mode="slowdown",
            slowdown_threshold=1.35,
            consecutive_slow_polls=1,
            warmup_observe_ms=0.3,
            poll_interval_ms=0.3,
            min_savings_ms=0.0,
            min_cpu_ms_for_handoff=0.0,
        )
        rt = HandoffRuntime(
            policy=policy,
            sticky_enter_preemptions=10**9 if is_baseline else 1,
            sticky_enter_slowdown=1.35,
            sticky_exit_slowdown=1.20,
            min_sticky_ops=4,
            sticky_cooldown_ms=100.0,
            max_sticky_cooldown_ms=400.0,
            gpu_degraded_threshold=2.2,
            gpu_recovery_threshold=1.7,
            gpu_cooldown_ms=120.0,
            max_gpu_cooldown_ms=800.0,
            gpu_ema_alpha=0.5,
            min_gpu_ema_vk_ms=1.0,
            enable_batch_gpu_ema=not is_baseline,
            enable_gpu_recovery=(not is_baseline) and enable_recovery,
            batch_vulkan_ops=True,
        )
        pipe = HandoffPipeline(rt, use_uma=True, use_native_runner=True)
        pipe.add_op("heavy", ex, ["a", "b"], ["c"])
        pipe.prepare_uma({"a": A, "b": B})
        pipe.calibrate(warmup=1, runs=2)

        phase_lats: dict[str, list[float]] = {"P1_os_cpu": [], "P2_real_gpu": [], "P3_recovery_os": []}
        max_err = 0.0

        with RealOSCpuLoad(burst_on_ms=25.0, burst_off_ms=5.0, start_active=False) as cpu_load, gpu_cls() as gpu_load:
            for step in range(24):
                if step == 0:
                    gpu_load.set_active(False, settle_s=0.0)
                    cpu_load.set_active(True, settle_s=0.06)
                    ph = "P1_os_cpu"
                elif step == 8:
                    cpu_load.set_active(False, settle_s=0.0)
                    gpu_load.set_active(True, settle_s=0.08)
                    ph = "P2_real_gpu"
                elif step == 16:
                    gpu_load.set_active(False, settle_s=0.0)
                    cpu_load.set_active(True, settle_s=0.08)
                    ph = "P3_recovery_os"
                elif step < 8:
                    ph = "P1_os_cpu"
                elif step < 16:
                    ph = "P2_real_gpu"
                else:
                    ph = "P3_recovery_os"

                ov = None
                if mode_name == "Pure CPU":
                    ov = {"heavy": {"tile_split": ex.grid_info.total_tiles}}
                elif mode_name == "Pure Vulkan":
                    ov = {"heavy": {"start_device": "vulkan"}}
                elif mode_name == "Static Timer (2ms)":
                    ov = {"heavy": {"preempt_after_ms": 2.0}}

                t0 = time.perf_counter()
                res = pipe.run(outputs=["c"], op_overrides=ov, return_op_records=False)
                phase_lats[ph].append((time.perf_counter() - t0) * 1000.0)
                err = float((res.outputs["c"].float() - ref.float()).abs().max().item())
                max_err = max(max_err, err)

        snap = rt.snapshot()
        pipe.close()
        all_lats = phase_lats["P1_os_cpu"] + phase_lats["P2_real_gpu"] + phase_lats["P3_recovery_os"]
        return {
            "mode": mode_name,
            "p1_p50_ms": _percentile(phase_lats["P1_os_cpu"], 50),
            "p2_p50_ms": _percentile(phase_lats["P2_real_gpu"], 50),
            "p3_p50_ms": _percentile(phase_lats["P3_recovery_os"], 50),
            "overall_p50_ms": _percentile(all_lats, 50),
            "overall_p95_ms": _percentile(all_lats, 95),
            "mean_ms": statistics.mean(all_lats),
            "gpu_degradations": snap.total_gpu_degradations,
            "gpu_probes": snap.total_gpu_probes,
            "gpu_recoveries": snap.total_gpu_recoveries,
            "max_err": max_err,
        }

    rows = [
        _run_mode("Pure CPU"),
        _run_mode("Pure Vulkan"),
        _run_mode("Static Timer (2ms)"),
        _run_mode("Adaptive (No GPU Recovery)", enable_recovery=False),
        _run_mode("Adaptive (Full)", enable_recovery=True),
    ]
    print(
        f"  {'Policy':>28} {'P1(OS)':>9} {'P2(GPU)':>9} {'P3(Rec)':>9} {'P50':>8} {'P95':>8} {'Mean':>8} {'Deg':>4} {'Prb':>4} {'Rec':>4} {'max_err':>9}"
    )
    for r in rows:
        print(
            f"  {r['mode']:>28} {r['p1_p50_ms']:>9.2f} {r['p2_p50_ms']:>9.2f} {r['p3_p50_ms']:>9.2f}"
            f" {r['overall_p50_ms']:>8.2f} {r['overall_p95_ms']:>8.2f} {r['mean_ms']:>8.2f}"
            f" {r['gpu_degradations']:>4} {r['gpu_probes']:>4} {r['gpu_recoveries']:>4} {r['max_err']:>9.5f}"
        )
    return {"modes": rows}


def scenario3_5phase_decode_timeline(
    runner: OptimizedHandoffQwen2Runner,
    shared_pool: dict[str, Any],
) -> dict[str, Any]:
    """Flagship Scenario: 24L Qwen2.5-0.5B Decode (120 tokens) across 5 live contention phases."""
    print("\n=== 3. 24L Qwen2.5-0.5B Decode 5-Phase Live Dynamic Interference Timeline (120 tokens) ===")
    torch.manual_seed(0)
    H = runner.hidden_size
    x_in = (torch.randn((1, H), dtype=torch.float32) * 0.1).half()

    gpu_cls = (
        (lambda: RealMPSGpuLoad(num_workers=2, dim=4096, iters_per_sync=4, start_active=False))
        if has_mps_gpu()
        else (lambda: RealVulkanGpuLoad(num_workers=2, dim=2048, iters_per_sync=3, start_active=False))
    )

    phases = [
        (0, 20, "P1_Idle", False, False),
        (20, 45, "P2_OS_CPU", True, False),
        (45, 75, "P3_Real_GPU", False, True),
        (75, 100, "P4_GPU_Off_OS_CPU", True, False),
        (100, 120, "P5_Idle_Return", False, False),
    ]

    def _phase_for(tok: int) -> tuple[str, bool, bool]:
        for lo, hi, pname, c_on, g_on in phases:
            if lo <= tok < hi:
                return pname, c_on, g_on
        raise AssertionError(tok)

    configs: list[tuple[str, str, dict[str, Any]]] = [
        ("Pure CPU", "cpu", {"enable_batch_gpu_ema": False, "enable_gpu_recovery": False}),
        ("Pure Vulkan", "vulkan", {"enable_batch_gpu_ema": False, "enable_gpu_recovery": False}),
        ("Adaptive (No Batch GPU EMA)", "adaptive", {"enable_batch_gpu_ema": False, "enable_gpu_recovery": False}),
        ("Adaptive (No GPU Recovery)", "adaptive", {"enable_batch_gpu_ema": True, "enable_gpu_recovery": False}),
        ("Adaptive Full", "adaptive", {"enable_batch_gpu_ema": True, "enable_gpu_recovery": True, "gpu_fallback_mode": "cost_aware"}),
    ]

    ref_out: torch.Tensor | None = None
    mode_results: list[dict[str, Any]] = []

    print(
        f"  {'Mode':>28} {'P1_Idl':>7} {'P2_CPU':>7} {'P3_GPU':>7} {'P4_Rec':>7} {'P5_Idl':>7}"
        f" {'P50':>7} {'P95':>7} {'Mean':>7} {'Deg':>4} {'Prb':>4} {'Rec':>4}"
    )

    for label, kind, rt_kw in configs:
        rt = _make_qwen_runtime(**rt_kw)
        if kind in ("cpu", "vulkan"):
            rt.sticky_enter_preemptions = 10**9
        pipe = runner.build_pipeline(rt, seq_len=1, is_decode=True, use_native_runner=True)
        pipe.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)
        pipe.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": 16}, unique_executors=True)
        runner.zero_kv_caches(shared_pool, runner.num_layers)
        # Warmup one run so native/VK JIT paths are warm.
        pipe.run({"x_in": x_in}, outputs=["out_flat"], scalars={"pos_offset": 0, "kv_len": 1}, return_op_records=False)
        runner.zero_kv_caches(shared_pool, runner.num_layers)
        rt.reset()

        ov = None
        if kind == "cpu":
            ov = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe._ops}
        elif kind == "vulkan":
            ov = {op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe._ops) - 1} for i, op in enumerate(pipe._ops)}

        timeline: list[dict[str, Any]] = []
        by_phase: dict[str, list[float]] = {p[2]: [] for p in phases}
        prev_c, prev_g = False, False
        final_out = None

        with RealOSCpuLoad(burst_on_ms=25.0, burst_off_ms=5.0, start_active=False) as cpu_load, gpu_cls() as gpu_load:
            for tok in range(120):
                pname, want_c, want_g = _phase_for(tok)
                if want_c != prev_c or want_g != prev_g:
                    cpu_load.set_active(want_c, settle_s=0.0)
                    gpu_load.set_active(want_g, settle_s=0.0)
                    time.sleep(0.06)
                    prev_c, prev_g = want_c, want_g

                t0 = time.perf_counter()
                res = pipe.run(
                    {"x_in": x_in},
                    outputs=["out_flat"],
                    scalars={"pos_offset": tok, "kv_len": tok + 1},
                    op_overrides=ov,
                    return_op_records=False,
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                snap = rt.snapshot()
                by_phase[pname].append(lat_ms)
                timeline.append(
                    {
                        "token": tok,
                        "phase": pname,
                        "lat_ms": round(lat_ms, 3),
                        "state": snap.state,
                        "gpu_state": snap.gpu_state,
                        "cpu_ema": round(snap.cpu_slowdown_ema, 3),
                        "gpu_ema": round(snap.gpu_slowdown_ema, 3),
                    }
                )
                if tok == 119:
                    final_out = res.outputs["out_flat"].clone()

        if ref_out is None:
            ref_out = final_out
        max_diff = (
            float((final_out.float() - ref_out.float()).abs().max().item()) if (final_out is not None and ref_out is not None) else 0.0
        )
        snap = rt.snapshot()
        all_lats = [item["lat_ms"] for item in timeline]
        p_stats = {pname: _percentile(vals, 50) for pname, vals in by_phase.items()}
        entry = {
            "mode": label,
            "phase_p50_ms": p_stats,
            "overall_p50_ms": _percentile(all_lats, 50),
            "overall_p95_ms": _percentile(all_lats, 95),
            "overall_mean_ms": statistics.mean(all_lats),
            "gpu_degradations": snap.total_gpu_degradations,
            "gpu_probes": snap.total_gpu_probes,
            "gpu_recoveries": snap.total_gpu_recoveries,
            "max_diff_vs_cpu": max_diff,
            "timeline": timeline,
        }
        mode_results.append(entry)
        print(
            f"  {label:>28} {p_stats['P1_Idle']:>7.2f} {p_stats['P2_OS_CPU']:>7.2f} {p_stats['P3_Real_GPU']:>7.2f}"
            f" {p_stats['P4_GPU_Off_OS_CPU']:>7.2f} {p_stats['P5_Idle_Return']:>7.2f}"
            f" {entry['overall_p50_ms']:>7.2f} {entry['overall_p95_ms']:>7.2f} {entry['overall_mean_ms']:>7.2f}"
            f" {snap.total_gpu_degradations:>4} {snap.total_gpu_probes:>4} {snap.total_gpu_recoveries:>4}"
        )
        pipe.close()

    return {"phases": [p[2] for p in phases], "modes": mode_results}


def scenario4_cross_process_vulkan_contention(
    runner: OptimizedHandoffQwen2Runner,
    shared_pool: dict[str, Any],
) -> dict[str, Any]:
    """Scenario 4: 24L Qwen2.5 Decode under cross-process Vulkan compute contention."""
    print("\n=== 4. Cross-Process Vulkan Compute Contention (24L Decode, 80 tokens, 3 Phases) ===")
    torch.manual_seed(0)
    x_in = (torch.randn((1, runner.hidden_size), dtype=torch.float32) * 0.1).half()

    configs: list[tuple[str, str, dict[str, Any]]] = [
        ("Pure CPU", "cpu", {"enable_batch_gpu_ema": False, "enable_gpu_recovery": False}),
        ("Pure Vulkan", "vulkan", {"enable_batch_gpu_ema": False, "enable_gpu_recovery": False}),
        ("Adaptive (No Batch GPU EMA)", "adaptive", {"enable_batch_gpu_ema": False, "enable_gpu_recovery": False}),
        (
            "Adaptive Full",
            "adaptive",
            {"enable_batch_gpu_ema": True, "enable_gpu_recovery": True, "gpu_fallback_mode": "cost_aware", "gpu_cooldown_ms": 220.0},
        ),
    ]
    rows: list[dict[str, Any]] = []
    print(f"  {'Mode':>28} {'P1(OS)':>8} {'P2(VK2x)':>9} {'P3(Rec)':>8} {'P50':>8} {'P95':>8} {'Mean':>8} {'Deg':>4} {'Prb':>4} {'Rec':>4}")
    for label, kind, rt_kw in configs:
        rt = _make_qwen_runtime(**rt_kw)
        rt.min_sticky_ops = 48
        if kind in ("cpu", "vulkan"):
            rt.sticky_enter_preemptions = 10**9
        pipe = runner.build_pipeline(rt, seq_len=1, is_decode=True, use_native_runner=True)
        pipe.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)
        pipe.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": 16}, unique_executors=True)
        runner.zero_kv_caches(shared_pool, runner.num_layers)
        rt.reset()
        ov = None
        if kind == "cpu":
            ov = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe._ops}
        elif kind == "vulkan":
            ov = {op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe._ops) - 1} for i, op in enumerate(pipe._ops)}

        by_phase: dict[str, list[float]] = {"P1_OS": [], "P2_VK_Load": [], "P3_OS_Rec": []}
        with (
            RealOSCpuLoad(burst_on_ms=25.0, burst_off_ms=5.0, start_active=False) as cpu_load,
            RealVulkanGpuLoad(num_workers=2, dim=2048, iters_per_sync=3, start_active=False) as vk_load,
        ):
            for tok in range(80):
                if tok == 0:
                    vk_load.set_active(False, settle_s=0.0)
                    cpu_load.set_active(True, settle_s=0.06)
                    ph = "P1_OS"
                elif tok == 20:
                    cpu_load.set_active(False, settle_s=0.0)
                    vk_load.set_active(True, settle_s=0.08)
                    ph = "P2_VK_Load"
                elif tok == 50:
                    vk_load.set_active(False, settle_s=0.0)
                    cpu_load.set_active(True, settle_s=0.08)
                    ph = "P3_OS_Rec"
                elif tok < 20:
                    ph = "P1_OS"
                elif tok < 50:
                    ph = "P2_VK_Load"
                else:
                    ph = "P3_OS_Rec"
                t0 = time.perf_counter()
                pipe.run(
                    {"x_in": x_in},
                    outputs=["out_flat"],
                    scalars={"pos_offset": tok, "kv_len": tok + 1},
                    op_overrides=ov,
                    return_op_records=False,
                )
                by_phase[ph].append((time.perf_counter() - t0) * 1000.0)
        all_lats = by_phase["P1_OS"] + by_phase["P2_VK_Load"] + by_phase["P3_OS_Rec"]
        snap = rt.snapshot()
        row = {
            "mode": label,
            "p1_ms": _percentile(by_phase["P1_OS"], 50),
            "p2_ms": _percentile(by_phase["P2_VK_Load"], 50),
            "p3_ms": _percentile(by_phase["P3_OS_Rec"], 50),
            "p50_ms": _percentile(all_lats, 50),
            "p95_ms": _percentile(all_lats, 95),
            "mean_ms": statistics.mean(all_lats),
            "gpu_degradations": snap.total_gpu_degradations,
            "gpu_probes": snap.total_gpu_probes,
            "gpu_recoveries": snap.total_gpu_recoveries,
        }
        rows.append(row)
        print(
            f"  {label:>28} {row['p1_ms']:>8.2f} {row['p2_ms']:>9.2f} {row['p3_ms']:>8.2f}"
            f" {row['p50_ms']:>8.2f} {row['p95_ms']:>8.2f} {row['mean_ms']:>8.2f}"
            f" {snap.total_gpu_degradations:>4} {snap.total_gpu_probes:>4} {snap.total_gpu_recoveries:>4}"
        )
        pipe.close()
    return {"modes": rows}


def scenario5_dual_contention_ablation(
    runner: OptimizedHandoffQwen2Runner,
    shared_pool: dict[str, Any],
) -> dict[str, Any]:
    """Scenario 5: Dual Contention (Real OS CPU + Real MPS 2x4096) threshold vs cost_aware ablation."""
    print("\n=== 5. Dual Contention (OS CPU + Real GPU) Arbitration: threshold vs cost_aware ===")
    torch.manual_seed(0)
    H = runner.hidden_size
    x_dec = (torch.randn((1, H), dtype=torch.float32) * 0.1).half()
    x_pre = (torch.randn((64, H), dtype=torch.float32) * 0.1).half()

    gpu_cls = (
        (lambda: RealMPSGpuLoad(num_workers=2, dim=4096, iters_per_sync=4, start_active=True))
        if has_mps_gpu()
        else (lambda: RealVulkanGpuLoad(num_workers=2, dim=2048, iters_per_sync=3, start_active=True))
    )

    configs: list[tuple[str, str, dict[str, Any]]] = [
        ("Pure CPU", "cpu", {"enable_batch_gpu_ema": False, "enable_gpu_recovery": False}),
        ("Pure Vulkan", "vulkan", {"enable_batch_gpu_ema": False, "enable_gpu_recovery": False}),
        ("Adaptive (No Batch GPU EMA)", "adaptive", {"enable_batch_gpu_ema": False, "enable_gpu_recovery": False}),
        (
            "Adaptive (threshold)",
            "adaptive",
            {"enable_batch_gpu_ema": True, "enable_gpu_recovery": False, "gpu_fallback_mode": "threshold", "gpu_degraded_threshold": 2.2},
        ),
        (
            "Adaptive (cost_aware)",
            "adaptive",
            {"enable_batch_gpu_ema": True, "enable_gpu_recovery": False, "gpu_fallback_mode": "cost_aware", "gpu_degraded_threshold": 2.2},
        ),
    ]

    dual_cpu_workers = max(2, (os.cpu_count() or 4) // 2)

    def _run_workload(is_decode: bool, seq_len: int, n_runs: int) -> list[dict[str, Any]]:
        wrows: list[dict[str, Any]] = []
        inp = {"x_in": x_dec if is_decode else x_pre}
        for label, kind, rt_kw in configs:
            rt = _make_qwen_runtime(**rt_kw)
            if kind in ("cpu", "vulkan"):
                rt.sticky_enter_preemptions = 10**9
            pipe = runner.build_pipeline(rt, seq_len=seq_len, is_decode=is_decode, use_native_runner=True)
            pipe.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)
            pipe.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": max(16, seq_len)}, unique_executors=True)
            runner.zero_kv_caches(shared_pool, runner.num_layers)
            rt.reset()
            ov = None
            if kind == "cpu":
                ov = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe._ops}
            elif kind == "vulkan":
                ov = {op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe._ops) - 1} for i, op in enumerate(pipe._ops)}

            lats: list[float] = []
            with RealOSCpuLoad(num_workers=dual_cpu_workers, burst_on_ms=15.0, burst_off_ms=10.0, start_active=True), gpu_cls():
                time.sleep(0.08)
                for step in range(n_runs):
                    sc = {"pos_offset": step, "kv_len": step + 1} if is_decode else {"pos_offset": 0, "kv_len": 64}
                    t0 = time.perf_counter()
                    pipe.run(inp, outputs=["out_flat"], scalars=sc, op_overrides=ov, return_op_records=False)
                    lats.append((time.perf_counter() - t0) * 1000.0)
            snap = rt.snapshot()
            wrows.append(
                {
                    "mode": label,
                    "p50_ms": _percentile(lats, 50),
                    "p95_ms": _percentile(lats, 95),
                    "mean_ms": statistics.mean(lats),
                    "final_state": snap.state,
                    "final_gpu_state": snap.gpu_state,
                    "gpu_ema": snap.gpu_slowdown_ema,
                    "cpu_ema": snap.cpu_slowdown_ema,
                }
            )
            pipe.close()
        return wrows

    dec_rows = _run_workload(True, 1, 20)
    pre_rows = _run_workload(False, 64, 8)
    print(f"  {'Mode':>28} {'Dec P50':>9} {'Dec State':>10} {'Dec GState':>10} {'Pre P50':>9} {'Pre State':>10} {'Pre GState':>10}")
    for d, p in zip(dec_rows, pre_rows):
        print(
            f"  {d['mode']:>28} {d['p50_ms']:>9.2f} {d['final_state']:>10} {d['final_gpu_state']:>10}"
            f" {p['p50_ms']:>9.2f} {p['final_state']:>10} {p['final_gpu_state']:>10}"
        )
    return {"decode": dec_rows, "prefill": pre_rows}


def scenario6_real_gguf_dynamic_interference(
    gguf_path: str | Path,
    prompt: str,
    max_new_tokens: int,
    *,
    raw_prompt: bool = False,
) -> dict[str, Any]:
    """Scenario 6: End-to-end Qwen2.5-0.5B-Instruct-Q4_0 GGUF generation under Phase A (OS CPU) -> Phase B (Real GPU)."""
    gguf_file = Path(gguf_path)
    t_load0 = time.perf_counter()
    with GGUFFile(gguf_file) as gguf:
        cfg = gguf.extract_model_config()
        tok = SimpleBPETokenizer.from_gguf(gguf)
        num_layers = int(cfg["num_hidden_layers"])
        H = int(cfg["hidden_size"])
        I = int(cfg["intermediate_size"])
        Hq = int(cfg["num_attention_heads"])
        Hkv = int(cfg["num_key_value_heads"])
        D = int(cfg["head_dim"])
        KVH = Hkv * D
        MaxSkv = min(1024, int(cfg["max_position_embeddings"]))
        vocab_size = int(cfg["vocab_size"])

        runner = OptimizedHandoffQwen2Runner(
            num_layers=num_layers,
            hidden_size=H,
            intermediate_size=I,
            num_heads=Hq,
            num_kv_heads=Hkv,
            head_dim=D,
            group_size=32,
            max_seq_len=MaxSkv,
            rope_theta=float(cfg["rope_theta"]),
            rms_norm_eps=float(cfg["rms_norm_eps"]),
        )
        fused_weights: dict[str, torch.Tensor] = {}
        for layer in range(num_layers):
            bp = f"blk.{layer}"
            p = f"l{layer}"
            fused_weights[f"{p}_norm1"] = gguf.load_tensor_f16(f"{bp}.attn_norm.weight")
            fused_weights[f"{p}_norm2"] = gguf.load_tensor_f16(f"{bp}.ffn_norm.weight")
            q_pair = gguf.load_linear_w4a16(f"{bp}.attn_q.weight")
            k_pair = gguf.load_linear_w4a16(f"{bp}.attn_k.weight")
            v_pair = gguf.load_linear_w4a16(f"{bp}.attn_v.weight")
            fused_weights[f"{p}_qkv_qw"], fused_weights[f"{p}_qkv_sc"] = concat_w4a16_weights([q_pair, k_pair, v_pair])

            bq = (
                gguf.load_tensor_f16(f"{bp}.attn_q.bias") if f"{bp}.attn_q.bias" in gguf.tensors else torch.zeros((H,), dtype=torch.float16)
            )
            bk = (
                gguf.load_tensor_f16(f"{bp}.attn_k.bias")
                if f"{bp}.attn_k.bias" in gguf.tensors
                else torch.zeros((KVH,), dtype=torch.float16)
            )
            bv = (
                gguf.load_tensor_f16(f"{bp}.attn_v.bias")
                if f"{bp}.attn_v.bias" in gguf.tensors
                else torch.zeros((KVH,), dtype=torch.float16)
            )
            fused_weights[f"{p}_bqkv"] = torch.cat([bq, bk, bv], dim=0).contiguous()

            fused_weights[f"{p}_o_qw"], fused_weights[f"{p}_o_sc"] = gguf.load_linear_w4a16(f"{bp}.attn_output.weight")
            g_pair = gguf.load_linear_w4a16(f"{bp}.ffn_gate.weight")
            u_pair = gguf.load_linear_w4a16(f"{bp}.ffn_up.weight")
            fused_weights[f"{p}_gu_qw"], fused_weights[f"{p}_gu_sc"] = concat_w4a16_weights([g_pair, u_pair])
            fused_weights[f"{p}_down_qw"], fused_weights[f"{p}_down_sc"] = gguf.load_linear_w4a16(f"{bp}.ffn_down.weight")

        fused_weights["final_norm_w"] = gguf.load_tensor_f16("output_norm.weight")
        lm_name = "output.weight" if "output.weight" in gguf.tensors else "token_embd.weight"
        lm_qw, lm_sc = gguf.load_linear_w8a16(lm_name, group_size=32)

        formatted_prompt = _format_chatml_prompt(prompt, tok, raw_prompt)
        prompt_ids = tok.encode(formatted_prompt, add_bos=False)
        prompt_embs = gguf.lookup_embedding_f16(prompt_ids, "token_embd.weight")
        load_ms = (time.perf_counter() - t_load0) * 1000.0

        shared_pool = runner.alloc_shared_pool(fused_weights)
        lm_pool = alloc_shared_uma_slots({"lm_qw": lm_qw, "lm_sc": lm_sc})
        ex_lm = compile_preemptive_tile_handoff(
            make_w8a16_gemv_kernel(vocab_size, H, group_size=32, out_dtype="float32"),
            enable_kloop_handoff=True,
            num_cpu_threads=4,
            k_check_stride=2,
            progress_stride=2,
        )

        # Build bucket pipelines once against a shared primary runtime, then swap/calibrate cleanly per mode.
        rt_init = _make_qwen_runtime()
        pipe_p32 = runner.build_pipeline(rt_init, seq_len=32, is_decode=False, use_native_runner=True)
        pipe_dec = runner.build_pipeline(rt_init, seq_len=1, is_decode=True, use_native_runner=True)
        bucket_pipes = {32: pipe_p32, 1: pipe_dec}
        for b, pipe in bucket_pipes.items():
            pipe.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)
            pipe.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": b}, unique_executors=True)
        lm_uma_args = ex_lm.prepare_uma(pipe_dec.get_tensor("out_flat"), lm_pool["lm_qw"], lm_pool["lm_sc"])
        ex_lm.calibrate(*lm_uma_args, use_uma=True, warmup=1, runs=2)

        vk_ov_dec = {
            op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe_dec._ops) - 1} for i, op in enumerate(pipe_dec._ops)
        }
        cpu_ov_dec = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe_dec._ops}
        stop_ids = tok.stop_token_ids
        gpu_cls = (
            (lambda: RealMPSGpuLoad(num_workers=2, dim=4096, iters_per_sync=4, start_active=False))
            if has_mps_gpu()
            else (lambda: RealVulkanGpuLoad(num_workers=2, dim=2048, iters_per_sync=3, start_active=False))
        )

        def _run_gen(mode_label: str, mode_kind: str, *, enable_batch_gpu_ema: bool = True) -> dict[str, Any]:
            is_base = mode_kind in ("cpu", "vulkan")
            rt = _make_qwen_runtime(
                enable_batch_gpu_ema=(not is_base) and enable_batch_gpu_ema,
                enable_gpu_recovery=not is_base,
                gpu_fallback_mode="cost_aware",
            )
            if is_base:
                rt.sticky_enter_preemptions = 10**9
            pipe_p32.runtime = rt
            pipe_dec.runtime = rt
            runner.zero_kv_caches(shared_pool, num_layers)

            gen_ids: list[int] = []
            phase_a_ms: list[float] = []
            phase_b_ms: list[float] = []
            e2e_ms: list[float] = []

            with RealOSCpuLoad(burst_on_ms=25.0, burst_off_ms=5.0, start_active=False) as cpu_load, gpu_cls() as gpu_load:
                # Phase A: OS CPU Load ON during Prefill + tokens 0..15.
                gpu_load.set_active(False, settle_s=0.0)
                cpu_load.set_active(True, settle_s=0.08)

                last_h, prefill_ms, pos = runner.prefill_sequence(bucket_pipes, prompt_embs, start_pos=0, mode=mode_kind)
                pipe_dec.get_tensor("out_flat").cpu_tensor.copy_(last_h)

                for step in range(max_new_tokens):
                    if step == 16:
                        cpu_load.set_active(False, settle_s=0.0)
                        gpu_load.set_active(True, settle_s=0.08)

                    t_step0 = time.perf_counter()
                    if mode_kind == "cpu":
                        lm_res = ex_lm.run(*lm_uma_args, use_uma=True, tile_split=ex_lm.grid_info.total_tiles)
                    elif mode_kind == "vulkan":
                        lm_res = ex_lm.run(*lm_uma_args, use_uma=True, start_device="vulkan")
                    else:
                        lm_res = rt.run_op("lm_head", ex_lm, *lm_uma_args, use_uma=True).result

                    next_id = int(torch.argmax(lm_res.output).item())
                    if next_id in stop_ids:
                        step_dt = (time.perf_counter() - t_step0) * 1000.0
                        e2e_ms.append(step_dt)
                        break
                    gen_ids.append(next_id)
                    if step + 1 >= max_new_tokens:
                        step_dt = (time.perf_counter() - t_step0) * 1000.0
                        e2e_ms.append(step_dt)
                        break

                    x_tok = gguf.lookup_embedding_f16([next_id], "token_embd.weight")
                    pipe_dec.run(
                        {"x_in": x_tok},
                        outputs=["out_flat"],
                        scalars={"pos_offset": pos, "kv_len": pos + 1},
                        op_overrides=cpu_ov_dec if mode_kind == "cpu" else (vk_ov_dec if mode_kind == "vulkan" else None),
                        return_op_records=False,
                    )
                    pos += 1
                    step_dt = (time.perf_counter() - t_step0) * 1000.0
                    e2e_ms.append(step_dt)
                    if step < 16:
                        phase_a_ms.append(step_dt)
                    else:
                        phase_b_ms.append(step_dt)

            snap = rt.snapshot()
            total_gen_s = max(1e-6, sum(e2e_ms) / 1000.0)
            return {
                "mode": mode_label,
                "ids": gen_ids,
                "text": tok.decode(gen_ids, skip_special_tokens=True),
                "prefill_ms": prefill_ms,
                "phase_a_p50_ms": _percentile(phase_a_ms, 50) if phase_a_ms else 0.0,
                "phase_b_p50_ms": _percentile(phase_b_ms, 50) if phase_b_ms else 0.0,
                "e2e_p50_ms": _percentile(e2e_ms, 50),
                "e2e_p95_ms": _percentile(e2e_ms, 95),
                "e2e_tok_s": len(e2e_ms) / total_gen_s,
                "gpu_degradations": snap.total_gpu_degradations,
                "gpu_probes": snap.total_gpu_probes,
                "gpu_recoveries": snap.total_gpu_recoveries,
            }

        print(
            f"\n=== 6. Real GGUF Dynamic Interference ({gguf_file.name}, H={H}, L={num_layers}, V={vocab_size}, load={load_ms:.0f}ms) ==="
        )
        print(f"Prompt ({len(prompt_ids)} tok): {prompt!r}")

        modes_run = [
            _run_gen("Pure CPU", "cpu"),
            _run_gen("Pure Vulkan", "vulkan"),
            _run_gen("Adaptive (No Batch GPU EMA)", "adaptive", enable_batch_gpu_ema=False),
            _run_gen("Adaptive Full (cost_aware)", "adaptive", enable_batch_gpu_ema=True),
        ]
        ref_ids = modes_run[0]["ids"]
        print(
            f"  {'Mode':>30} {'TTFT':>8} {'PhA(OS)':>8} {'PhB(GPU)':>9} {'E2E P50':>8} {'E2E P95':>8} {'tok/s':>7} {'Deg':>4} {'Prb':>4} {'Rec':>4} {'Match':>6}"
        )
        for m in modes_run:
            exact = m["ids"] == ref_ids
            m["exact_match_vs_cpu"] = exact
            print(
                f"  {m['mode']:>30} {m['prefill_ms']:>8.1f} {m['phase_a_p50_ms']:>8.2f} {m['phase_b_p50_ms']:>9.2f}"
                f" {m['e2e_p50_ms']:>8.2f} {m['e2e_p95_ms']:>8.2f} {m['e2e_tok_s']:>7.2f}"
                f" {m['gpu_degradations']:>4} {m['gpu_probes']:>4} {m['gpu_recoveries']:>4} {str(exact):>6}"
            )
            assert exact, f"Token mismatch between {m['mode']} and Pure CPU baseline!"
        print(f"Generated ({len(ref_ids)} tok): {modes_run[-1]['text']!r}")

        pipe_p32.close()
        pipe_dec.close()
        return {"prompt": prompt, "num_prompt_tokens": len(prompt_ids), "modes": modes_run}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 11 benchmark: closed-loop CPU/GPU handoff under real concurrent GPU interference")
    parser.add_argument("--gguf", type=str, default=None, help="Path to local Qwen2.5-0.5B-Instruct Q4_0 GGUF file")
    parser.add_argument("--download-qwen25-05b", action="store_true", help="Download Qwen2.5-0.5B-Instruct Q4_0 GGUF if missing")
    parser.add_argument("--prompt", type=str, default="Explain what GPU contention is in two concise sentences.")
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--save-json", type=str, default=None, help="Write structured benchmark results to JSON")
    parser.add_argument("--skip-vulkan-bg", action="store_true", help="Skip cross-process background Vulkan contention scenarios")
    parser.add_argument("--gguf-only", action="store_true", help="Only run Scenario 6 (requires --gguf or --download-qwen25-05b)")
    args = parser.parse_args()

    results: dict[str, Any] = {}

    if not args.gguf_only:
        torch.manual_seed(0)
        runner = OptimizedHandoffQwen2Runner(num_layers=24, max_seq_len=512)
        fused_weights, _ = _generate_fused_qwen2_weights(24)
        shared_pool = runner.alloc_shared_pool(fused_weights)

        results["scenario1"] = scenario1_calibration_and_contention_matrix(runner, shared_pool, skip_vulkan_bg=args.skip_vulkan_bg)
        results["scenario2"] = scenario2_single_op_heavy_gemm_timeline()
        results["scenario3"] = scenario3_5phase_decode_timeline(runner, shared_pool)
        if not args.skip_vulkan_bg:
            results["scenario4"] = scenario4_cross_process_vulkan_contention(runner, shared_pool)
        results["scenario5"] = scenario5_dual_contention_ablation(runner, shared_pool)

    gguf_path = args.gguf
    if gguf_path is None and args.download_qwen25_05b:
        gguf_path = str(download_qwen25_05b_gguf())
    elif gguf_path is None and args.gguf_only:
        if _DEFAULT_QWEN25_05B_CACHE.is_file():
            gguf_path = str(_DEFAULT_QWEN25_05B_CACHE)
        else:
            raise SystemExit("--gguf-only requires --gguf PATH or --download-qwen25-05b")

    if gguf_path is not None:
        results["scenario6"] = scenario6_real_gguf_dynamic_interference(
            gguf_path,
            args.prompt,
            args.max_new_tokens,
            raw_prompt=args.raw_prompt,
        )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved Step 11 JSON results to {out_path}")


if __name__ == "__main__":
    main()
