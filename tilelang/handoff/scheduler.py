"""Adaptive cost model, preemption policies, and native C++ monitor wrapper."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Literal

from tilelang import tvm

MonitorMode = Literal["slowdown", "sla", "cost_optimal", "deadline"]
ExecutionMode = Literal["uma", "prestaged", "ondemand"]


@dataclass
class HandoffCostModel:
    """Calibrated CPU/Vulkan latency model with online GPU slowdown EMA adaptation."""

    total_steps: int
    cpu_base_ms: float
    vk_fixed_ms: float
    vk_full_ms: float
    mode: ExecutionMode
    gpu_slowdown_ema: float = 1.0
    num_gpu_observations: int = 0

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        self.cpu_base_ms = max(0.001, float(self.cpu_base_ms))
        self.vk_fixed_ms = max(0.0, float(self.vk_fixed_ms))
        self.vk_full_ms = max(0.0, float(self.vk_full_ms))
        self.gpu_slowdown_ema = max(0.5, min(10.0, float(self.gpu_slowdown_ema)))

    @property
    def cpu_rate_steps_per_ms(self) -> float:
        """Baseline healthy CPU throughput in logical steps per millisecond."""
        return float(self.total_steps) / self.cpu_base_ms

    def estimate_cpu_remaining_ms(
        self,
        remaining_steps: int,
        observed_rate: float | None = None,
    ) -> float:
        """Estimate remaining CPU execution time in milliseconds."""
        if remaining_steps <= 0:
            return 0.0
        rate = self.cpu_rate_steps_per_ms if observed_rate is None else float(observed_rate)
        if rate <= 1e-9:
            return 1e9
        return float(remaining_steps) / rate

    def estimate_vk_remaining_ms(
        self,
        remaining_fraction: float,
        gpu_penalty_ms: float = 0.0,
    ) -> float:
        """Estimate remaining Vulkan end-to-end handoff latency (upload + compute + copyback)."""
        if remaining_fraction <= 0.0:
            return 0.0
        rem_frac = min(1.0, max(0.0, float(remaining_fraction)))
        return self.vk_fixed_ms + self.vk_full_ms * rem_frac * self.gpu_slowdown_ema + max(0.0, float(gpu_penalty_ms))

    def is_handoff_profitable(
        self,
        remaining_steps: int,
        observed_rate: float | None = None,
        min_savings_ms: float = 0.5,
        min_remaining_fraction: float = 0.02,
        gpu_penalty_ms: float = 0.0,
    ) -> bool:
        """Return whether preempting to Vulkan is expected to beat finishing on CPU."""
        if remaining_steps <= 0:
            return False
        rem_frac = float(remaining_steps) / float(self.total_steps)
        if rem_frac < min_remaining_fraction:
            return False
        cpu_rem = self.estimate_cpu_remaining_ms(remaining_steps, observed_rate=observed_rate)
        vk_rem = self.estimate_vk_remaining_ms(rem_frac, gpu_penalty_ms=gpu_penalty_ms)
        return cpu_rem > (vk_rem + min_savings_ms)

    def update_gpu_observation(
        self,
        remaining_fraction: float,
        observed_vk_total_ms: float,
        alpha: float = 0.3,
    ) -> None:
        """Update online GPU slowdown EMA from an observed Vulkan continuation."""
        if remaining_fraction < 0.1 or self.vk_full_ms <= 0.1:
            return
        expected_var = self.vk_full_ms * min(1.0, float(remaining_fraction))
        actual_var = max(0.05, float(observed_vk_total_ms) - self.vk_fixed_ms)
        ratio = max(0.5, min(10.0, actual_var / expected_var))
        a = min(1.0, max(0.0, float(alpha)))
        self.gpu_slowdown_ema = max(0.5, min(10.0, a * ratio + (1.0 - a) * self.gpu_slowdown_ema))
        self.num_gpu_observations += 1


@dataclass
class AdaptiveHandoffPolicy:
    """Configuration for online interference detection and break-even handoff control."""

    mode: MonitorMode = "slowdown"
    sla_ms: float | None = None
    deadline_ms: float | None = None
    poll_interval_ms: float = 0.5
    warmup_observe_ms: float = 1.0
    window_ms: float = 1.5
    slowdown_threshold: float = 1.35
    consecutive_slow_polls: int = 2
    stall_threshold_ms: float = 2.0
    min_savings_ms: float = 0.5
    min_remaining_fraction: float = 0.02
    min_cpu_ms_for_handoff: float = 1.0
    gpu_busy_penalty_ms: float = 1e6
    enable_online_gpu_ema: bool = True
    use_native_monitor: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("slowdown", "sla", "cost_optimal", "deadline"):
            raise ValueError(f"Unsupported policy mode {self.mode!r}")
        if self.poll_interval_ms <= 0.0:
            raise ValueError(f"poll_interval_ms must be > 0, got {self.poll_interval_ms}")
        if self.warmup_observe_ms < 0.0:
            raise ValueError(f"warmup_observe_ms must be >= 0, got {self.warmup_observe_ms}")
        if self.window_ms <= 0.0:
            raise ValueError(f"window_ms must be > 0, got {self.window_ms}")
        if self.slowdown_threshold <= 1.0:
            raise ValueError(f"slowdown_threshold must be > 1.0, got {self.slowdown_threshold}")
        if self.consecutive_slow_polls < 1:
            raise ValueError(f"consecutive_slow_polls must be >= 1, got {self.consecutive_slow_polls}")
        if self.stall_threshold_ms <= 0.0:
            raise ValueError(f"stall_threshold_ms must be > 0, got {self.stall_threshold_ms}")
        if not (0.0 <= self.min_remaining_fraction <= 1.0):
            raise ValueError(f"min_remaining_fraction must be in [0, 1], got {self.min_remaining_fraction}")
        if self.mode == "sla" and (self.sla_ms is None or self.sla_ms <= 0.0):
            raise ValueError(f"mode='sla' requires positive sla_ms, got {self.sla_ms!r}")
        if self.mode == "deadline" and self.deadline_ms is None:
            raise ValueError("mode='deadline' requires deadline_ms")


@dataclass
class MonitorTelemetry:
    """Summary diagnostics emitted by a native or Python handoff monitor session."""

    triggered: bool = False
    trigger_reason: str = "none"
    trigger_time_ms: float = 0.0
    observed_rate: float = 0.0
    peak_slowdown: float = 1.0
    est_cpu_rem_ms: float = 0.0
    est_vk_rem_ms: float = 0.0
    poll_count: int = 0
    overlapped_gpu: bool = False
    inputs_uploaded: bool = False
    frozen_tail: int = -1
    vk_upload_ms: float = 0.0
    vk_kernel_ms: float = 0.0
    overlap_error: str = ""


_NATIVE_MONITOR_FNS_RESOLVED = False
_NATIVE_START_MONITOR_FN: Any = None
_NATIVE_STOP_MONITOR_FN: Any = None
_NATIVE_WARMUP_MONITOR_FN: Any = None
_NATIVE_MONITOR_STATS_FN: Any = None

_NATIVE_POOL_FNS_RESOLVED = False
_NATIVE_PARALLEL_FOR_PTR_FN: Any = None
_NATIVE_CPU_HW_INFO_FN: Any = None


def _resolve_native_monitor_fns() -> tuple[Any, Any, Any, Any]:
    global _NATIVE_MONITOR_FNS_RESOLVED
    global _NATIVE_START_MONITOR_FN
    global _NATIVE_STOP_MONITOR_FN
    global _NATIVE_WARMUP_MONITOR_FN
    global _NATIVE_MONITOR_STATS_FN
    if not _NATIVE_MONITOR_FNS_RESOLVED:
        _NATIVE_START_MONITOR_FN = tvm.ffi.get_global_func("tl.handoff.start_monitor", allow_missing=True)
        _NATIVE_STOP_MONITOR_FN = tvm.ffi.get_global_func("tl.handoff.stop_monitor", allow_missing=True)
        _NATIVE_WARMUP_MONITOR_FN = tvm.ffi.get_global_func("tl.handoff.warmup_monitor", allow_missing=True)
        _NATIVE_MONITOR_STATS_FN = tvm.ffi.get_global_func("tl.handoff.monitor_stats", allow_missing=True)
        _NATIVE_MONITOR_FNS_RESOLVED = True
    return (
        _NATIVE_START_MONITOR_FN,
        _NATIVE_STOP_MONITOR_FN,
        _NATIVE_WARMUP_MONITOR_FN,
        _NATIVE_MONITOR_STATS_FN,
    )


def has_native_handoff_monitor() -> bool:
    """Return True if the GIL-free C++ ``tl.handoff.start_monitor`` runtime is loaded."""
    start_fn, stop_fn, _, _ = _resolve_native_monitor_fns()
    return start_fn is not None and stop_fn is not None


def warmup_native_handoff_monitor(count: int = 1) -> int:
    """Pre-spawn resident C++ monitor worker thread(s) and return idle count."""
    _, _, warmup_fn, _ = _resolve_native_monitor_fns()
    if warmup_fn is None:
        return 0
    return int(warmup_fn(int(count)))


def get_native_monitor_stats() -> dict[str, int]:
    """Return resident C++ monitor pool statistics (idle, active, spawns, reuses)."""
    _, _, _, stats_fn = _resolve_native_monitor_fns()
    if stats_fn is None:
        return {"resident_idle": 0, "active_sessions": 0, "total_spawns": 0, "total_reuses": 0}
    raw = stats_fn()
    return {str(k): int(v) for k, v in raw.items()}


def _resolve_native_pool_fns() -> tuple[Any, Any]:
    global _NATIVE_POOL_FNS_RESOLVED
    global _NATIVE_PARALLEL_FOR_PTR_FN
    global _NATIVE_CPU_HW_INFO_FN
    if not _NATIVE_POOL_FNS_RESOLVED:
        _NATIVE_PARALLEL_FOR_PTR_FN = tvm.ffi.get_global_func("tl.handoff.get_parallel_for_ptr", allow_missing=True)
        _NATIVE_CPU_HW_INFO_FN = tvm.ffi.get_global_func("tl.handoff.cpu_hardware_info", allow_missing=True)
        _NATIVE_POOL_FNS_RESOLVED = True
    return _NATIVE_PARALLEL_FOR_PTR_FN, _NATIVE_CPU_HW_INFO_FN


def has_native_handoff_pool() -> bool:
    """Return True if the C++17 persistent worker pool runtime is loaded."""
    ptr_fn, hw_fn = _resolve_native_pool_fns()
    return ptr_fn is not None and hw_fn is not None


def get_handoff_parallel_for_ptr() -> int:
    """Return raw C function pointer ``TLHandoffParallelFor`` as an integer address."""
    fn, _ = _resolve_native_pool_fns()
    if fn is None:
        raise RuntimeError("Native handoff thread pool (tl.handoff.get_parallel_for_ptr) is not available; rebuild libtilelang")
    ptr = int(fn())
    if ptr == 0:
        raise RuntimeError("tl.handoff.get_parallel_for_ptr returned null function pointer")
    return ptr


def get_cpu_hardware_info() -> dict[str, int]:
    """Return CPU topology dictionary ``{'logical_cpus', 'p_cores', 'e_cores'}``."""
    _, fn = _resolve_native_pool_fns()
    if fn is not None:
        raw = fn()
        return {str(k): int(v) for k, v in raw.items()}
    logical = max(1, int(os.cpu_count() or 1))
    return {"logical_cpus": logical, "p_cores": logical, "e_cores": 0}


class _PythonFallbackMonitor:
    """Pure-Python fallback monitor mirroring ``src/runtime/handoff_monitor.cc``."""

    def __init__(
        self,
        flag_tensor: Any,
        progress_tensor: Any | None,
        gpu_busy_flag: Any | None,
        policy: AdaptiveHandoffPolicy,
        cost_model: HandoffCostModel | None,
        total_steps: int,
        progress_stride: int,
        gpu_slowdown_ema_override: float | None = None,
    ) -> None:
        self._flag_tensor = flag_tensor
        self._progress_tensor = progress_tensor
        self._gpu_busy_flag = gpu_busy_flag
        self._policy = policy
        self._cost_model = cost_model
        self._total_steps = max(1, int(total_steps))
        self._progress_stride = max(1, int(progress_stride))
        self._gpu_slowdown_ema_override = float(gpu_slowdown_ema_override) if gpu_slowdown_ema_override is not None else None
        self._stop_event = threading.Event()
        self._telemetry = MonitorTelemetry()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> MonitorTelemetry:
        self._stop_event.set()
        self._thread.join(timeout=5.0)
        return self._telemetry

    def _read_progress(self) -> int:
        if self._progress_tensor is None:
            return 0
        return int(self._progress_tensor[0].item())

    def _run(self) -> None:
        p = self._policy
        t0 = time.perf_counter()

        if p.mode == "deadline":
            deadline_ms = float(p.deadline_ms or 0.0)
            if deadline_ms <= 0.0:
                self._flag_tensor[0] = 1
                self._telemetry.triggered = True
                self._telemetry.trigger_reason = "deadline"
                self._telemetry.trigger_time_ms = (time.perf_counter() - t0) * 1000.0
                return
            if not self._stop_event.wait(deadline_ms / 1000.0):
                self._flag_tensor[0] = 1
                self._telemetry.triggered = True
                self._telemetry.trigger_reason = "deadline"
                self._telemetry.trigger_time_ms = (time.perf_counter() - t0) * 1000.0
            return

        assert self._cost_model is not None
        cm = self._cost_model
        cpu_rate_base = cm.cpu_rate_steps_per_ms
        eff_step_ms = (float(self._progress_stride) / cpu_rate_base) if cpu_rate_base > 0.0 else 0.0
        eff_stall_ms = max(p.stall_threshold_ms, p.slowdown_threshold * eff_step_ms * 1.25)

        last_prog = self._read_progress()
        last_change_ms = 0.0
        seen_progress = last_prog > 0
        rate_ref_ms = 0.0
        rate_ref_prog = last_prog
        ewma_rate = cpu_rate_base
        slow_streak = 0
        suppression_reason = ""

        self._telemetry.observed_rate = cpu_rate_base
        self._telemetry.peak_slowdown = 1.0
        if last_prog >= self._total_steps:
            return

        poll_sec = max(0.0001, p.poll_interval_ms / 1000.0)
        next_tick = t0 + poll_sec
        while not self._stop_event.is_set():
            wait_sec = max(0.0, next_tick - time.perf_counter())
            if self._stop_event.wait(wait_sec):
                break
            now = time.perf_counter()
            next_tick += poll_sec
            if next_tick < now:
                next_tick = now + poll_sec

            elapsed_ms = (now - t0) * 1000.0
            self._telemetry.poll_count += 1
            cur_prog = self._read_progress()
            if cur_prog >= self._total_steps:
                break
            if cur_prog > last_prog:
                last_prog = cur_prog
                last_change_ms = elapsed_ms

            rem_steps = max(0, self._total_steps - cur_prog)
            rem_frac = float(rem_steps) / float(self._total_steps)
            stall_ms = elapsed_ms - last_change_ms

            cur_rate = ewma_rate
            rate_updated = False
            if not seen_progress:
                if cur_prog > 0:
                    seen_progress = True
                    rate_ref_ms = elapsed_ms
                    rate_ref_prog = cur_prog
            elif cur_prog > rate_ref_prog and (elapsed_ms - rate_ref_ms) >= 0.4 * p.poll_interval_ms:
                dt = elapsed_ms - rate_ref_ms
                dp = cur_prog - rate_ref_prog
                inst_rate = float(dp) / dt
                ewma_rate = 0.45 * inst_rate + 0.55 * ewma_rate
                cur_rate = ewma_rate
                rate_ref_ms = elapsed_ms
                rate_ref_prog = cur_prog
                rate_updated = True

            if not rate_updated and stall_ms >= max(p.poll_interval_ms * 1.5, eff_step_ms * p.slowdown_threshold):
                cap_rate = max(1.0, float(self._progress_stride)) / max(stall_ms, 1e-3)
                cur_rate = min(ewma_rate, cap_rate)

            slowdown_ratio = (cpu_rate_base / cur_rate) if (cpu_rate_base > 0.0 and cur_rate > 0.0) else 1.0
            self._telemetry.observed_rate = cur_rate
            if seen_progress or stall_ms >= eff_stall_ms:
                self._telemetry.peak_slowdown = max(self._telemetry.peak_slowdown, slowdown_ratio)

            gpu_busy = self._gpu_busy_flag is not None and int(self._gpu_busy_flag[0].item()) != 0
            gpu_penalty = p.gpu_busy_penalty_ms if gpu_busy else 0.0
            if self._gpu_slowdown_ema_override is not None:
                if rem_frac <= 0.0:
                    vk_rem_ms = 0.0
                else:
                    vk_rem_ms = (
                        cm.vk_fixed_ms
                        + cm.vk_full_ms * min(1.0, max(0.0, float(rem_frac))) * self._gpu_slowdown_ema_override
                        + max(0.0, float(gpu_penalty))
                    )
            else:
                vk_rem_ms = cm.estimate_vk_remaining_ms(rem_frac, gpu_penalty_ms=gpu_penalty)
            cpu_rem_ms = cm.estimate_cpu_remaining_ms(rem_steps, observed_rate=cur_rate)
            self._telemetry.est_cpu_rem_ms = cpu_rem_ms
            self._telemetry.est_vk_rem_ms = vk_rem_ms

            if elapsed_ms < p.warmup_observe_ms and not (p.mode == "cost_optimal" and p.warmup_observe_ms <= 0.0):
                continue

            profitable = rem_frac >= p.min_remaining_fraction and cpu_rem_ms > (vk_rem_ms + p.min_savings_ms)
            is_stall = stall_ms >= eff_stall_ms
            is_slow = seen_progress and slowdown_ratio >= p.slowdown_threshold
            slow_streak = (slow_streak + 1) if (is_slow or is_stall) else 0

            want = False
            reason = ""
            if p.mode == "slowdown":
                if is_stall:
                    want, reason = True, "stall"
                elif slow_streak >= p.consecutive_slow_polls:
                    want, reason = True, "slowdown"
            elif p.mode == "sla":
                if p.sla_ms is not None and (elapsed_ms + cpu_rem_ms) > p.sla_ms:
                    want, reason = True, "sla_violation"
                elif is_stall:
                    want, reason = True, "stall"
                elif slow_streak >= p.consecutive_slow_polls:
                    want, reason = True, "slowdown"
            elif p.mode == "cost_optimal":
                want, reason = True, "cost_optimal"

            if want:
                if profitable:
                    self._flag_tensor[0] = 1
                    self._telemetry.triggered = True
                    self._telemetry.trigger_reason = reason
                    self._telemetry.trigger_time_ms = elapsed_ms
                    break
                suppression_reason = "suppressed_gpu_busy" if gpu_busy else "suppressed_break_even"

        if not self._telemetry.triggered and suppression_reason:
            self._telemetry.trigger_reason = suppression_reason


class HandoffMonitorHandle:
    """RAII-style handle managing either a native C++ or Python fallback monitor session."""

    def __init__(
        self,
        flag_tensor: Any,
        progress_tensor: Any | None,
        gpu_busy_flag: Any | None,
        policy: AdaptiveHandoffPolicy,
        cost_model: HandoffCostModel | None,
        total_steps: int,
        progress_stride: int,
        overlap_config: dict[str, Any] | None = None,
        keepalive_refs: tuple[Any, ...] = (),
        gpu_slowdown_ema_override: float | None = None,
    ) -> None:
        self._native_session_id: int | None = None
        self._py_monitor: _PythonFallbackMonitor | None = None
        self._stopped = False
        self.telemetry: MonitorTelemetry | None = None

        # Keep strong references to tensors whose raw data_ptr() is observed by C++.
        self._keepalive = (flag_tensor, progress_tensor, gpu_busy_flag, overlap_config, *keepalive_refs)

        if policy.use_native_monitor:
            start_fn, stop_fn, _, _ = _resolve_native_monitor_fns()
        else:
            start_fn, stop_fn = None, None
        self._stop_fn = stop_fn

        if start_fn is not None and stop_fn is not None:
            flag_ptr = int(flag_tensor.data_ptr())
            prog_ptr = int(progress_tensor.data_ptr()) if progress_tensor is not None else 0
            prog_elem_bytes = int(progress_tensor.element_size()) if progress_tensor is not None else 0
            busy_ptr = int(gpu_busy_flag.data_ptr()) if gpu_busy_flag is not None else 0
            cpu_rate = float(cost_model.cpu_rate_steps_per_ms) if cost_model is not None else 1.0
            vk_fixed = float(cost_model.vk_fixed_ms) if cost_model is not None else 0.0
            vk_full = float(cost_model.vk_full_ms) if cost_model is not None else 0.0
            gpu_ema = (
                float(gpu_slowdown_ema_override)
                if gpu_slowdown_ema_override is not None
                else (float(cost_model.gpu_slowdown_ema) if cost_model is not None else 1.0)
            )

            call_args = [
                flag_ptr,
                prog_ptr,
                prog_elem_bytes,
                busy_ptr,
                str(policy.mode),
                int(total_steps),
                int(progress_stride),
                float(policy.deadline_ms if policy.deadline_ms is not None else -1.0),
                float(policy.sla_ms if policy.sla_ms is not None else -1.0),
                float(policy.poll_interval_ms),
                float(policy.warmup_observe_ms),
                float(policy.window_ms),
                cpu_rate,
                vk_fixed,
                vk_full,
                gpu_ema,
                float(policy.gpu_busy_penalty_ms),
                float(policy.slowdown_threshold),
                int(policy.consecutive_slow_polls),
                float(policy.stall_threshold_ms),
                float(policy.min_savings_ms),
                float(policy.min_remaining_fraction),
            ]
            if overlap_config is not None:
                call_args.append(overlap_config)
            self._native_session_id = int(start_fn(*call_args))
        else:
            self._py_monitor = _PythonFallbackMonitor(
                flag_tensor=flag_tensor,
                progress_tensor=progress_tensor,
                gpu_busy_flag=gpu_busy_flag,
                policy=policy,
                cost_model=cost_model,
                total_steps=total_steps,
                progress_stride=progress_stride,
                gpu_slowdown_ema_override=gpu_slowdown_ema_override,
            )
            self._py_monitor.start()

    def __enter__(self) -> HandoffMonitorHandle:
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.stop()

    def __del__(self) -> None:
        if not getattr(self, "_stopped", True):
            with suppress(Exception):
                self.stop()

    def stop(self) -> MonitorTelemetry:
        """Stop the background monitor and collect telemetry before releasing tensor refs."""
        if self._stopped:
            return MonitorTelemetry()
        self._stopped = True
        try:
            if self._native_session_id is not None:
                assert self._stop_fn is not None
                session_id = self._native_session_id
                self._native_session_id = None
                raw = self._stop_fn(session_id)
                telemetry = MonitorTelemetry(
                    triggered=bool(raw["triggered"]),
                    trigger_reason=str(raw["trigger_reason"]),
                    trigger_time_ms=float(raw["trigger_time_ms"]),
                    observed_rate=float(raw["observed_rate"]),
                    peak_slowdown=float(raw["peak_slowdown"]),
                    est_cpu_rem_ms=float(raw["est_cpu_rem_ms"]),
                    est_vk_rem_ms=float(raw["est_vk_rem_ms"]),
                    poll_count=int(raw["poll_count"]),
                    overlapped_gpu=bool(raw.get("overlapped_gpu", False)),
                    inputs_uploaded=bool(raw.get("inputs_uploaded", False)),
                    frozen_tail=int(raw.get("frozen_tail", -1)),
                    vk_upload_ms=float(raw.get("vk_upload_ms", 0.0)),
                    vk_kernel_ms=float(raw.get("vk_kernel_ms", 0.0)),
                    overlap_error=str(raw.get("overlap_error", "")),
                )
                self.telemetry = telemetry
                return telemetry
            if self._py_monitor is not None:
                telemetry = self._py_monitor.stop()
                self.telemetry = telemetry
                return telemetry
            return MonitorTelemetry()
        finally:
            self._keepalive = ()
