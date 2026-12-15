"""Cross-operator sticky/hysteresis handoff runtime and persistent UMA pipeline."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
import math
import struct
import time
from typing import Any, Literal

from tilelang import tvm

from .executor import HandoffResult, PreemptiveTileHandoffExecutor
from .scheduler import (
    AdaptiveHandoffPolicy,
    ExecutionMode,
    HandoffCostModel,
    has_native_handoff_monitor,
    warmup_native_handoff_monitor,
)
from .uma import UMABufferPair, alloc_uma_tensor_pair, sync_vulkan_uma

DevicePreference = Literal["cpu", "gpu_sticky", "cpu_probe"]
GpuHealthState = Literal["healthy", "degraded", "probe"]
GpuFallbackMode = Literal["threshold", "cost_aware"]
DEFAULT_PROFILE = "default"

_NATIVE_PIPELINE_FNS_RESOLVED = False
_CREATE_PIPELINE_FN: Any = None
_UPDATE_PIPELINE_COST_FN: Any = None
_RUN_PIPELINE_FN: Any = None
_DESTROY_PIPELINE_FN: Any = None
_BENCHMARK_PIPELINE_FN_RESOLVED = False
_BENCHMARK_PIPELINE_FN: Any = None

_NATIVE_SUPPORTED_OVERRIDE_KEYS = frozenset(
    {
        "tile_split",
        "k_split",
        "preempt_after_ms",
        "start_device",
        "trigger_reason_override",
        "defer_vulkan_sync",
        "overlap_gpu",
        "policy",
        "scalars",
        "profile",
    }
)


def _resolve_native_pipeline_fns() -> tuple[Any, Any, Any, Any]:
    global _NATIVE_PIPELINE_FNS_RESOLVED
    global _CREATE_PIPELINE_FN
    global _UPDATE_PIPELINE_COST_FN
    global _RUN_PIPELINE_FN
    global _DESTROY_PIPELINE_FN
    if not _NATIVE_PIPELINE_FNS_RESOLVED:
        _CREATE_PIPELINE_FN = tvm.ffi.get_global_func("tl.handoff.create_pipeline", allow_missing=True)
        _UPDATE_PIPELINE_COST_FN = tvm.ffi.get_global_func("tl.handoff.update_pipeline_op_cost", allow_missing=True)
        _RUN_PIPELINE_FN = tvm.ffi.get_global_func("tl.handoff.run_pipeline", allow_missing=True)
        _DESTROY_PIPELINE_FN = tvm.ffi.get_global_func("tl.handoff.destroy_pipeline", allow_missing=True)
        _NATIVE_PIPELINE_FNS_RESOLVED = True
    return _CREATE_PIPELINE_FN, _UPDATE_PIPELINE_COST_FN, _RUN_PIPELINE_FN, _DESTROY_PIPELINE_FN


def _resolve_native_benchmark_fn() -> Any:
    global _BENCHMARK_PIPELINE_FN_RESOLVED
    global _BENCHMARK_PIPELINE_FN
    if not _BENCHMARK_PIPELINE_FN_RESOLVED:
        _BENCHMARK_PIPELINE_FN = tvm.ffi.get_global_func("tl.handoff.benchmark_pipeline_backends", allow_missing=True)
        _BENCHMARK_PIPELINE_FN_RESOLVED = True
    return _BENCHMARK_PIPELINE_FN


def has_native_handoff_pipeline() -> bool:
    """Return whether the native C++ pipeline runner FFI entry points are registered."""
    create_fn, update_fn, run_fn, destroy_fn = _resolve_native_pipeline_fns()
    return all(fn is not None for fn in (create_fn, update_fn, run_fn, destroy_fn))


def _u64_to_i64(val: int) -> int:
    u = int(val) & 0xFFFFFFFFFFFFFFFF
    return u - (1 << 64) if u >= (1 << 63) else u


def _encode_scalar_i64(dtype: str, val: Any) -> int:
    if dtype in ("float32", "float16"):
        return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])
    if dtype == "float64":
        return int(struct.unpack("<q", struct.pack("<d", float(val)))[0])
    if dtype == "bool":
        return 1 if bool(val) else 0
    return _u64_to_i64(int(val))


def _normalize_vk_scalar(dtype: str, val: Any) -> Any:
    if dtype in ("float16", "float32", "float64"):
        return float(val)
    if dtype == "bool":
        return bool(val)
    return int(val)


def _policy_to_dict(policy: AdaptiveHandoffPolicy) -> dict[str, Any]:
    return {
        "mode": policy.mode,
        "sla_ms": policy.sla_ms,
        "deadline_ms": policy.deadline_ms,
        "poll_interval_ms": float(policy.poll_interval_ms),
        "warmup_observe_ms": float(policy.warmup_observe_ms),
        "window_ms": float(policy.window_ms),
        "slowdown_threshold": float(policy.slowdown_threshold),
        "consecutive_slow_polls": int(policy.consecutive_slow_polls),
        "stall_threshold_ms": float(policy.stall_threshold_ms),
        "min_savings_ms": float(policy.min_savings_ms),
        "min_remaining_fraction": float(policy.min_remaining_fraction),
        "min_cpu_ms_for_handoff": float(policy.min_cpu_ms_for_handoff),
        "gpu_busy_penalty_ms": float(policy.gpu_busy_penalty_ms),
        "enable_online_gpu_ema": bool(policy.enable_online_gpu_ema),
        "use_native_monitor": bool(policy.use_native_monitor),
    }


@dataclass
class WorkloadProfileState:
    """Per-workload-profile CPU hysteresis and GPU health state inside :class:`HandoffRuntime`."""

    state: DevicePreference = "cpu"
    gpu_state: GpuHealthState = "healthy"
    cpu_slowdown_ema: float = 1.0
    gpu_slowdown_ema: float = 1.0
    consecutive_preemptions: int = 0
    consecutive_slow_ops: int = 0
    sticky_ops_done: int = 0
    sticky_enter_ts: float = 0.0
    backoff_level: int = 0
    healthy_probe_streak: int = 0
    gpu_degraded_ts: float = 0.0
    gpu_backoff_level: int = 0
    total_ops_executed: int = 0
    total_gpu_sticky_ops: int = 0
    total_preemptions: int = 0
    total_recoveries: int = 0
    total_gpu_degradations: int = 0
    total_gpu_recoveries: int = 0
    total_gpu_probes: int = 0


def _serialize_profile_state(ps: WorkloadProfileState) -> dict[str, Any]:
    return {
        "state": ps.state,
        "gpu_state": ps.gpu_state,
        "cpu_slowdown_ema": float(ps.cpu_slowdown_ema),
        "gpu_slowdown_ema": float(ps.gpu_slowdown_ema),
        "consecutive_preemptions": int(ps.consecutive_preemptions),
        "consecutive_slow_ops": int(ps.consecutive_slow_ops),
        "sticky_ops_done": int(ps.sticky_ops_done),
        "sticky_enter_ts": float(ps.sticky_enter_ts),
        "backoff_level": int(ps.backoff_level),
        "healthy_probe_streak": int(ps.healthy_probe_streak),
        "gpu_degraded_ts": float(ps.gpu_degraded_ts),
        "gpu_backoff_level": int(ps.gpu_backoff_level),
        "total_ops_executed": int(ps.total_ops_executed),
        "total_gpu_sticky_ops": int(ps.total_gpu_sticky_ops),
        "total_preemptions": int(ps.total_preemptions),
        "total_recoveries": int(ps.total_recoveries),
        "total_gpu_degradations": int(ps.total_gpu_degradations),
        "total_gpu_recoveries": int(ps.total_gpu_recoveries),
        "total_gpu_probes": int(ps.total_gpu_probes),
    }


def _apply_serialized_profile_state(ps: WorkloadProfileState, raw: Mapping[str, Any]) -> None:
    ps.state = str(raw["state"])  # type: ignore[assignment]
    ps.gpu_state = str(raw["gpu_state"])  # type: ignore[assignment]
    ps.cpu_slowdown_ema = float(raw["cpu_slowdown_ema"])
    ps.gpu_slowdown_ema = float(raw["gpu_slowdown_ema"])
    ps.consecutive_preemptions = int(raw["consecutive_preemptions"])
    ps.consecutive_slow_ops = int(raw["consecutive_slow_ops"])
    ps.sticky_ops_done = int(raw["sticky_ops_done"])
    ps.sticky_enter_ts = float(raw["sticky_enter_ts"])
    ps.backoff_level = int(raw["backoff_level"])
    ps.healthy_probe_streak = int(raw["healthy_probe_streak"])
    ps.gpu_degraded_ts = float(raw["gpu_degraded_ts"])
    ps.gpu_backoff_level = int(raw["gpu_backoff_level"])
    ps.total_ops_executed = int(raw["total_ops_executed"])
    ps.total_gpu_sticky_ops = int(raw["total_gpu_sticky_ops"])
    ps.total_preemptions = int(raw["total_preemptions"])
    ps.total_recoveries = int(raw["total_recoveries"])
    ps.total_gpu_degradations = int(raw["total_gpu_degradations"])
    ps.total_gpu_recoveries = int(raw["total_gpu_recoveries"])
    ps.total_gpu_probes = int(raw["total_gpu_probes"])


@dataclass(frozen=True)
class RuntimeSnapshot:
    """Point-in-time health and state summary of :class:`HandoffRuntime`."""

    state: DevicePreference
    cpu_slowdown_ema: float
    gpu_slowdown_ema: float
    sticky_ops_done: int
    backoff_level: int
    pending_vulkan_sync: bool
    total_ops_executed: int
    total_gpu_sticky_ops: int
    total_preemptions: int
    total_recoveries: int
    gpu_state: GpuHealthState = "healthy"
    gpu_backoff_level: int = 0
    total_gpu_degradations: int = 0
    total_gpu_recoveries: int = 0
    total_gpu_probes: int = 0
    profile: str = DEFAULT_PROFILE


@dataclass
class PipelineOpSpec:
    """Registered operator node inside a :class:`HandoffPipeline`."""

    name: str
    executor: PreemptiveTileHandoffExecutor
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    scalars: dict[int, Any] = field(default_factory=dict)
    policy: AdaptiveHandoffPolicy | None = None
    in_buf_indices: tuple[int, ...] = ()
    out_indices: tuple[int, ...] = ()
    scalar_name_to_idx: dict[str, int] = field(default_factory=dict)
    n_params: int = 0
    profile: str | None = None


@dataclass
class PipelineOpRecord:
    """Execution telemetry record for a single operator inside a pipeline or runtime."""

    name: str
    result: HandoffResult
    runtime_state_before: DevicePreference
    runtime_state_after: DevicePreference
    start_device: Literal["cpu", "vulkan"]
    deferred_vulkan_sync: bool
    profile: str = DEFAULT_PROFILE


@dataclass
class PipelineResult:
    """End-to-end execution result and telemetry for :class:`HandoffPipeline`."""

    outputs: dict[str, Any]
    op_records: list[PipelineOpRecord]
    total_ms: float
    vulkan_flush_ms: float
    num_cpu_only_ops: int
    num_preempted_ops: int
    num_gpu_sticky_ops: int
    num_cpu_probe_ops: int
    final_runtime_state: DevicePreference
    cpu_slowdown_ema: float
    gpu_slowdown_ema: float
    final_gpu_state: GpuHealthState = "healthy"
    num_gpu_degradations: int = 0
    num_gpu_recoveries: int = 0
    num_gpu_probes: int = 0
    profile: str = DEFAULT_PROFILE


class HandoffRuntime:
    """Cross-operator adaptive runtime with Schmitt-trigger sticky hysteresis, recovery backoff, and workload profiles."""

    def __init__(
        self,
        policy: AdaptiveHandoffPolicy | None = None,
        *,
        vulkan_device_id: int = 0,
        sticky_enter_slowdown: float = 1.35,
        sticky_exit_slowdown: float = 1.20,
        sticky_enter_preemptions: int = 1,
        min_sticky_ops: int = 2,
        sticky_cooldown_ms: float = 15.0,
        max_sticky_cooldown_ms: float = 100.0,
        recovery_confirm_probes: int = 1,
        ema_alpha: float = 0.35,
        gpu_degraded_threshold: float = 2.5,
        gpu_recovery_threshold: float | None = None,
        gpu_cooldown_ms: float = 200.0,
        max_gpu_cooldown_ms: float = 2000.0,
        gpu_ema_alpha: float = 0.3,
        min_gpu_ema_vk_ms: float = 2.0,
        enable_batch_gpu_ema: bool = True,
        enable_gpu_recovery: bool = True,
        gpu_fallback_mode: GpuFallbackMode = "threshold",
        max_vulkan_batch_expected_ms: float | None = None,
        batch_vulkan_ops: bool = True,
        sticky_on_deadline: bool = False,
        sticky_enter_slow_ops: int | None = None,
        auto_profile: bool = False,
        auto_profile_speedup_threshold: float = 5.0,
        auto_profile_op_vk_ms_threshold: float = 0.15,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if sticky_enter_slowdown <= 1.0:
            raise ValueError(f"sticky_enter_slowdown must be > 1.0, got {sticky_enter_slowdown}")
        if sticky_exit_slowdown < 1.0 or sticky_exit_slowdown >= sticky_enter_slowdown:
            raise ValueError(
                f"sticky_exit_slowdown must satisfy 1.0 <= sticky_exit_slowdown < sticky_enter_slowdown "
                f"({sticky_enter_slowdown}), got {sticky_exit_slowdown}"
            )
        if sticky_enter_preemptions < 1:
            raise ValueError(f"sticky_enter_preemptions must be >= 1, got {sticky_enter_preemptions}")
        if min_sticky_ops < 0:
            raise ValueError(f"min_sticky_ops must be >= 0, got {min_sticky_ops}")
        if sticky_cooldown_ms < 0.0:
            raise ValueError(f"sticky_cooldown_ms must be >= 0, got {sticky_cooldown_ms}")
        if max_sticky_cooldown_ms < sticky_cooldown_ms:
            raise ValueError(f"max_sticky_cooldown_ms ({max_sticky_cooldown_ms}) must be >= sticky_cooldown_ms ({sticky_cooldown_ms})")
        if recovery_confirm_probes < 1:
            raise ValueError(f"recovery_confirm_probes must be >= 1, got {recovery_confirm_probes}")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if gpu_degraded_threshold < 1.0:
            raise ValueError(f"gpu_degraded_threshold must be >= 1.0, got {gpu_degraded_threshold}")
        resolved_gpu_recovery = (
            min(1.8, 1.0 + 0.5 * (float(gpu_degraded_threshold) - 1.0)) if gpu_recovery_threshold is None else float(gpu_recovery_threshold)
        )
        if (
            resolved_gpu_recovery < 1.0
            or resolved_gpu_recovery > gpu_degraded_threshold
            or (gpu_degraded_threshold > 1.0 and resolved_gpu_recovery >= gpu_degraded_threshold)
        ):
            raise ValueError(
                f"gpu_recovery_threshold must satisfy 1.0 <= gpu_recovery_threshold < gpu_degraded_threshold "
                f"({gpu_degraded_threshold}), got {resolved_gpu_recovery}"
            )
        if gpu_cooldown_ms < 0.0:
            raise ValueError(f"gpu_cooldown_ms must be >= 0, got {gpu_cooldown_ms}")
        if max_gpu_cooldown_ms < gpu_cooldown_ms:
            raise ValueError(f"max_gpu_cooldown_ms ({max_gpu_cooldown_ms}) must be >= gpu_cooldown_ms ({gpu_cooldown_ms})")
        if not (0.0 < gpu_ema_alpha <= 1.0):
            raise ValueError(f"gpu_ema_alpha must be in (0, 1], got {gpu_ema_alpha}")
        if min_gpu_ema_vk_ms < 0.0:
            raise ValueError(f"min_gpu_ema_vk_ms must be >= 0, got {min_gpu_ema_vk_ms}")
        if gpu_fallback_mode not in ("threshold", "cost_aware"):
            raise ValueError(f"gpu_fallback_mode must be 'threshold' or 'cost_aware', got {gpu_fallback_mode!r}")
        if max_vulkan_batch_expected_ms is not None and max_vulkan_batch_expected_ms <= 0.0:
            raise ValueError(f"max_vulkan_batch_expected_ms must be > 0 or None, got {max_vulkan_batch_expected_ms}")
        if sticky_enter_slow_ops is not None and sticky_enter_slow_ops < 1:
            raise ValueError(f"sticky_enter_slow_ops must be >= 1 or None, got {sticky_enter_slow_ops}")
        if auto_profile_speedup_threshold <= 1.0:
            raise ValueError(f"auto_profile_speedup_threshold must be > 1.0, got {auto_profile_speedup_threshold}")
        if auto_profile_op_vk_ms_threshold <= 0.0:
            raise ValueError(f"auto_profile_op_vk_ms_threshold must be > 0.0, got {auto_profile_op_vk_ms_threshold}")

        self.policy = policy if policy is not None else AdaptiveHandoffPolicy()
        self.vulkan_device_id = int(vulkan_device_id)
        self.sticky_enter_slowdown = float(sticky_enter_slowdown)
        self.sticky_exit_slowdown = float(sticky_exit_slowdown)
        self.sticky_enter_preemptions = int(sticky_enter_preemptions)
        self.min_sticky_ops = int(min_sticky_ops)
        self.sticky_cooldown_ms = float(sticky_cooldown_ms)
        self.max_sticky_cooldown_ms = float(max_sticky_cooldown_ms)
        self.recovery_confirm_probes = int(recovery_confirm_probes)
        self.ema_alpha = float(ema_alpha)
        self.gpu_degraded_threshold = float(gpu_degraded_threshold)
        self.gpu_recovery_threshold = float(resolved_gpu_recovery)
        self.gpu_cooldown_ms = float(gpu_cooldown_ms)
        self.max_gpu_cooldown_ms = float(max_gpu_cooldown_ms)
        self.gpu_ema_alpha = float(gpu_ema_alpha)
        self.min_gpu_ema_vk_ms = float(min_gpu_ema_vk_ms)
        self.enable_batch_gpu_ema = bool(enable_batch_gpu_ema)
        self.enable_gpu_recovery = bool(enable_gpu_recovery)
        self.gpu_fallback_mode: GpuFallbackMode = gpu_fallback_mode
        self.max_vulkan_batch_expected_ms: float | None = (
            float(max_vulkan_batch_expected_ms) if max_vulkan_batch_expected_ms is not None else None
        )
        self.batch_vulkan_ops = bool(batch_vulkan_ops)
        self.sticky_on_deadline = bool(sticky_on_deadline)
        self.sticky_enter_slow_ops: int | None = int(sticky_enter_slow_ops) if sticky_enter_slow_ops is not None else None
        self.auto_profile: bool = bool(auto_profile)
        self.auto_profile_speedup_threshold: float = float(auto_profile_speedup_threshold)
        self.auto_profile_op_vk_ms_threshold: float = float(auto_profile_op_vk_ms_threshold)
        self._clock: Callable[[], float] = clock if clock is not None else time.perf_counter

        self._profiles: dict[str, WorkloadProfileState] = {DEFAULT_PROFILE: WorkloadProfileState()}
        self._pending_vulkan_sync: bool = False
        self._vk_batch_profile: str = DEFAULT_PROFILE

        self._vk_batch_start_perf: float = 0.0
        self._vk_batch_expected_var_ms: float = 0.0
        self._vk_batch_expected_cpu_ms: float = 0.0
        self._vk_batch_fixed_ms: float = 0.0
        self._vk_batch_op_count: int = 0
        self._vk_batch_valid: bool = False
        self._active_vk_batch_scale: float = 1.0
        self._active_cpu_batch_scale: float = 1.0

    @property
    def _default_ps(self) -> WorkloadProfileState:
        return self._profiles[DEFAULT_PROFILE]

    @property
    def profile_names(self) -> tuple[str, ...]:
        """Return names of all workload profiles tracked by this runtime."""
        return tuple(self._profiles.keys())

    def get_profile_state(self, profile: str = DEFAULT_PROFILE) -> WorkloadProfileState:
        """Return (creating on demand) the mutable :class:`WorkloadProfileState` for ``profile``."""
        if not isinstance(profile, str) or not profile:
            raise ValueError(f"profile must be a non-empty string, got {profile!r}")
        ps = self._profiles.get(profile)
        if ps is None:
            ps = WorkloadProfileState()
            self._profiles[profile] = ps
        return ps

    def classify_workload_profile(self, cpu_ms: float, vk_ms: float, *, num_ops: int = 1) -> str:
        """Classify a workload into ``'auto_high'`` or ``'auto_low'`` from GPU advantage and per-op compute density."""
        speedup = float(cpu_ms) / max(0.05, float(vk_ms))
        if speedup >= self.auto_profile_speedup_threshold:
            return "auto_high"
        if num_ops >= 2 and (float(vk_ms) / float(num_ops)) >= self.auto_profile_op_vk_ms_threshold:
            return "auto_high"
        return "auto_low"

    def resolve_profile_name(
        self,
        profile: str | None = None,
        *,
        cpu_ms: float | None = None,
        vk_ms: float | None = None,
    ) -> str:
        """Resolve an explicit or automatic workload profile name."""
        if profile is not None and profile != "auto":
            if not isinstance(profile, str) or not profile:
                raise ValueError(f"profile must be a non-empty string or None, got {profile!r}")
            return profile
        if (profile == "auto" or self.auto_profile) and cpu_ms is not None and vk_ms is not None and cpu_ms > 0.0 and vk_ms > 0.0:
            return self.classify_workload_profile(cpu_ms, vk_ms)
        return DEFAULT_PROFILE

    # Backward-compatible attribute proxies for the default profile.
    @property
    def state(self) -> DevicePreference:
        return self._default_ps.state

    @state.setter
    def state(self, val: DevicePreference) -> None:
        self._default_ps.state = val

    @property
    def gpu_state(self) -> GpuHealthState:
        return self._default_ps.gpu_state

    @gpu_state.setter
    def gpu_state(self, val: GpuHealthState) -> None:
        self._default_ps.gpu_state = val

    @property
    def cpu_slowdown_ema(self) -> float:
        return self._default_ps.cpu_slowdown_ema

    @cpu_slowdown_ema.setter
    def cpu_slowdown_ema(self, val: float) -> None:
        self._default_ps.cpu_slowdown_ema = val

    @property
    def gpu_slowdown_ema(self) -> float:
        return self._default_ps.gpu_slowdown_ema

    @gpu_slowdown_ema.setter
    def gpu_slowdown_ema(self, val: float) -> None:
        self._default_ps.gpu_slowdown_ema = val

    @property
    def _consecutive_preemptions(self) -> int:
        return self._default_ps.consecutive_preemptions

    @_consecutive_preemptions.setter
    def _consecutive_preemptions(self, val: int) -> None:
        self._default_ps.consecutive_preemptions = val

    @property
    def _consecutive_slow_ops(self) -> int:
        return self._default_ps.consecutive_slow_ops

    @_consecutive_slow_ops.setter
    def _consecutive_slow_ops(self, val: int) -> None:
        self._default_ps.consecutive_slow_ops = val

    @property
    def _sticky_ops_done(self) -> int:
        return self._default_ps.sticky_ops_done

    @_sticky_ops_done.setter
    def _sticky_ops_done(self, val: int) -> None:
        self._default_ps.sticky_ops_done = val

    @property
    def _sticky_enter_ts(self) -> float:
        return self._default_ps.sticky_enter_ts

    @_sticky_enter_ts.setter
    def _sticky_enter_ts(self, val: float) -> None:
        self._default_ps.sticky_enter_ts = val

    @property
    def _backoff_level(self) -> int:
        return self._default_ps.backoff_level

    @_backoff_level.setter
    def _backoff_level(self, val: int) -> None:
        self._default_ps.backoff_level = val

    @property
    def _healthy_probe_streak(self) -> int:
        return self._default_ps.healthy_probe_streak

    @_healthy_probe_streak.setter
    def _healthy_probe_streak(self, val: int) -> None:
        self._default_ps.healthy_probe_streak = val

    @property
    def _gpu_degraded_ts(self) -> float:
        return self._default_ps.gpu_degraded_ts

    @_gpu_degraded_ts.setter
    def _gpu_degraded_ts(self, val: float) -> None:
        self._default_ps.gpu_degraded_ts = val

    @property
    def _gpu_backoff_level(self) -> int:
        return self._default_ps.gpu_backoff_level

    @_gpu_backoff_level.setter
    def _gpu_backoff_level(self, val: int) -> None:
        self._default_ps.gpu_backoff_level = val

    @property
    def _total_ops_executed(self) -> int:
        return self._default_ps.total_ops_executed

    @_total_ops_executed.setter
    def _total_ops_executed(self, val: int) -> None:
        self._default_ps.total_ops_executed = val

    @property
    def _total_gpu_sticky_ops(self) -> int:
        return self._default_ps.total_gpu_sticky_ops

    @_total_gpu_sticky_ops.setter
    def _total_gpu_sticky_ops(self, val: int) -> None:
        self._default_ps.total_gpu_sticky_ops = val

    @property
    def _total_preemptions(self) -> int:
        return self._default_ps.total_preemptions

    @_total_preemptions.setter
    def _total_preemptions(self, val: int) -> None:
        self._default_ps.total_preemptions = val

    @property
    def _total_recoveries(self) -> int:
        return self._default_ps.total_recoveries

    @_total_recoveries.setter
    def _total_recoveries(self, val: int) -> None:
        self._default_ps.total_recoveries = val

    @property
    def _total_gpu_degradations(self) -> int:
        return self._default_ps.total_gpu_degradations

    @_total_gpu_degradations.setter
    def _total_gpu_degradations(self, val: int) -> None:
        self._default_ps.total_gpu_degradations = val

    @property
    def _total_gpu_recoveries(self) -> int:
        return self._default_ps.total_gpu_recoveries

    @_total_gpu_recoveries.setter
    def _total_gpu_recoveries(self, val: int) -> None:
        self._default_ps.total_gpu_recoveries = val

    @property
    def _total_gpu_probes(self) -> int:
        return self._default_ps.total_gpu_probes

    @_total_gpu_probes.setter
    def _total_gpu_probes(self, val: int) -> None:
        self._default_ps.total_gpu_probes = val

    def _effective_cooldown_ms(self, ps: WorkloadProfileState | None = None) -> float:
        p = self._default_ps if ps is None else ps
        if self.sticky_cooldown_ms <= 0.0:
            return 0.0
        return min(self.max_sticky_cooldown_ms, self.sticky_cooldown_ms * (2**p.backoff_level))

    def _effective_gpu_cooldown_ms(self, ps: WorkloadProfileState | None = None) -> float:
        p = self._default_ps if ps is None else ps
        if self.gpu_cooldown_ms <= 0.0:
            return 0.0
        return min(self.max_gpu_cooldown_ms, self.gpu_cooldown_ms * (2**p.gpu_backoff_level))

    def _gpu_cooldown_ready_for_probe(
        self,
        now_s: float | None = None,
        *,
        ps: WorkloadProfileState | None = None,
    ) -> bool:
        p = self._default_ps if ps is None else ps
        cur = self._clock() if now_s is None else now_s
        elapsed_ms = (cur - p.gpu_degraded_ts) * 1000.0
        return elapsed_ms >= self._effective_gpu_cooldown_ms(p)

    def _clear_vk_batch(self) -> None:
        self._vk_batch_start_perf = 0.0
        self._vk_batch_expected_var_ms = 0.0
        self._vk_batch_expected_cpu_ms = 0.0
        self._vk_batch_fixed_ms = 0.0
        self._vk_batch_op_count = 0
        self._vk_batch_valid = False

    def _enter_gpu_degraded(
        self,
        now_s: float,
        *,
        increment_backoff: bool,
        ps: WorkloadProfileState | None = None,
    ) -> None:
        p = self._default_ps if ps is None else ps
        if p.gpu_state != "degraded" and not increment_backoff:
            p.total_gpu_degradations += 1
        p.gpu_state = "degraded"
        p.gpu_backoff_level = (p.gpu_backoff_level + 1) if increment_backoff else 0
        p.gpu_degraded_ts = now_s
        p.state = "cpu"
        p.sticky_ops_done = 0
        p.healthy_probe_streak = 0
        p.consecutive_slow_ops = 0
        p.consecutive_preemptions = 0

    def _apply_gpu_observation(
        self,
        expected_var_ms: float,
        fixed_ms: float,
        expected_cpu_ms: float,
        actual_ms: float,
        *,
        now_s: float,
        gpu_busy_now: bool,
        ps: WorkloadProfileState | None = None,
    ) -> bool:
        p = self._default_ps if ps is None else ps
        if gpu_busy_now or expected_var_ms < self.min_gpu_ema_vk_ms or expected_var_ms <= 0.1:
            return False
        actual_var = max(0.05, float(actual_ms) - float(fixed_ms))
        obs_ratio = max(0.5, min(10.0, actual_var / float(expected_var_ms)))
        est_cpu_ms = float(expected_cpu_ms) * max(1.0, p.cpu_slowdown_ema)

        if p.gpu_state == "probe":
            p.total_gpu_probes += 1
            recovered = obs_ratio <= self.gpu_recovery_threshold
            if not recovered and self.gpu_fallback_mode == "cost_aware" and expected_cpu_ms > 0.0:
                recovered = (float(fixed_ms) + float(expected_var_ms) * obs_ratio) < est_cpu_ms * 0.85
            if recovered:
                p.gpu_slowdown_ema = obs_ratio
                p.gpu_state = "healthy"
                p.gpu_backoff_level = 0
                p.total_gpu_recoveries += 1
            else:
                p.gpu_slowdown_ema = max(0.5, min(10.0, max(obs_ratio, self.gpu_degraded_threshold)))
                self._enter_gpu_degraded(now_s, increment_backoff=True, ps=p)
            return True

        a = self.gpu_ema_alpha
        p.gpu_slowdown_ema = max(0.5, min(10.0, a * obs_ratio + (1.0 - a) * p.gpu_slowdown_ema))
        gpu_worse = (
            True
            if (self.gpu_fallback_mode != "cost_aware" or expected_cpu_ms <= 0.0)
            else ((float(fixed_ms) + float(expected_var_ms) * p.gpu_slowdown_ema) >= est_cpu_ms)
        )
        if p.gpu_slowdown_ema >= self.gpu_degraded_threshold and gpu_worse:
            self._enter_gpu_degraded(now_s, increment_backoff=False, ps=p)
        return True

    def _accumulate_vk_batch_op(
        self,
        cost_model: HandoffCostModel | None,
        *,
        start_perf: float,
        enable_ema: bool,
        gpu_busy_now: bool,
        profile: str = DEFAULT_PROFILE,
    ) -> None:
        if self._vk_batch_op_count == 0:
            self._vk_batch_start_perf = start_perf
            self._vk_batch_expected_var_ms = 0.0
            self._vk_batch_expected_cpu_ms = 0.0
            self._vk_batch_fixed_ms = 0.0
            self._vk_batch_valid = True
            self._vk_batch_profile = profile
        self._vk_batch_op_count += 1
        if cost_model is None or not enable_ema or gpu_busy_now:
            self._vk_batch_valid = False
        else:
            self._vk_batch_expected_var_ms += float(cost_model.vk_full_ms)
            self._vk_batch_expected_cpu_ms += float(cost_model.cpu_base_ms)
            self._vk_batch_fixed_ms = max(self._vk_batch_fixed_ms, float(cost_model.vk_fixed_ms))

    def _finish_vk_batch(
        self,
        *,
        end_perf: float,
        now_s: float,
        update_gpu_ema: bool = True,
        gpu_busy_now: bool = False,
    ) -> bool:
        start_perf = self._vk_batch_start_perf
        exp_var = self._vk_batch_expected_var_ms
        exp_cpu = self._vk_batch_expected_cpu_ms
        fixed = self._vk_batch_fixed_ms
        op_count = self._vk_batch_op_count
        valid = self._vk_batch_valid
        batch_profile = self._vk_batch_profile
        self._clear_vk_batch()
        if op_count >= 2:
            exp_var *= self._active_vk_batch_scale
            exp_cpu *= self._active_cpu_batch_scale
        if update_gpu_ema and self.enable_batch_gpu_ema and valid and op_count > 0:
            actual_batch_ms = max(0.0, (end_perf - start_perf) * 1000.0)
            return self._apply_gpu_observation(
                exp_var,
                fixed,
                exp_cpu,
                actual_batch_ms,
                now_s=now_s,
                gpu_busy_now=gpu_busy_now,
                ps=self.get_profile_state(batch_profile),
            )
        return False

    def flush_vulkan(self, *, update_gpu_ema: bool = True) -> float:
        """Flush any deferred Vulkan command buffer on the UMA stream so outputs are CPU-coherent."""
        if not self._pending_vulkan_sync:
            return 0.0
        t0 = time.perf_counter()
        sync_vulkan_uma(self.vulkan_device_id)
        t_end = time.perf_counter()
        self._pending_vulkan_sync = False
        self._finish_vk_batch(end_perf=t_end, now_s=self._clock(), update_gpu_ema=update_gpu_ema)
        return (t_end - t0) * 1000.0

    def reset(self, profile: str | None = None) -> None:
        """Flush pending GPU work and reset health EMAs, hysteresis state, and counters.

        When ``profile`` is ``None``, all profiles are reset and non-default profiles are cleared.
        When ``profile`` is specified, only that workload profile is reset.
        """
        if profile is None:
            self.flush_vulkan(update_gpu_ema=False)
            self._clear_vk_batch()
            self._profiles = {DEFAULT_PROFILE: WorkloadProfileState()}
            self._vk_batch_profile = DEFAULT_PROFILE
            self._active_vk_batch_scale = 1.0
            self._active_cpu_batch_scale = 1.0
            return
        if not isinstance(profile, str) or not profile:
            raise ValueError(f"profile must be a non-empty string or None, got {profile!r}")
        if self._pending_vulkan_sync and self._vk_batch_profile == profile:
            self.flush_vulkan(update_gpu_ema=False)
        self._profiles[profile] = WorkloadProfileState()

    def snapshot(self, profile: str | None = None) -> RuntimeSnapshot:
        """Return an immutable snapshot of current runtime state for ``profile`` (default: ``'default'``)."""
        pname = DEFAULT_PROFILE if profile is None else profile
        ps = self._profiles.get(pname)
        if ps is None:
            ps = WorkloadProfileState()
        return RuntimeSnapshot(
            state=ps.state,
            cpu_slowdown_ema=ps.cpu_slowdown_ema,
            gpu_slowdown_ema=ps.gpu_slowdown_ema,
            sticky_ops_done=ps.sticky_ops_done,
            backoff_level=ps.backoff_level,
            pending_vulkan_sync=(self._pending_vulkan_sync and self._vk_batch_profile == pname),
            total_ops_executed=ps.total_ops_executed,
            total_gpu_sticky_ops=ps.total_gpu_sticky_ops,
            total_preemptions=ps.total_preemptions,
            total_recoveries=ps.total_recoveries,
            gpu_state=ps.gpu_state,
            gpu_backoff_level=ps.gpu_backoff_level,
            total_gpu_degradations=ps.total_gpu_degradations,
            total_gpu_recoveries=ps.total_gpu_recoveries,
            total_gpu_probes=ps.total_gpu_probes,
            profile=pname,
        )

    def snapshots(self) -> dict[str, RuntimeSnapshot]:
        """Return immutable snapshots for every tracked workload profile."""
        return {pname: self.snapshot(pname) for pname in self._profiles}

    def _cooldown_ready_for_probe(
        self,
        ops_done: int | None = None,
        *,
        ps: WorkloadProfileState | None = None,
    ) -> bool:
        p = self._default_ps if ps is None else ps
        done = p.sticky_ops_done if ops_done is None else ops_done
        if done < self.min_sticky_ops:
            return False
        elapsed_ms = (self._clock() - p.sticky_enter_ts) * 1000.0
        return elapsed_ms >= self._effective_cooldown_ms(p)

    def _can_use_gpu(
        self,
        executor: PreemptiveTileHandoffExecutor,
        gpu_busy_now: bool,
        *,
        ps: WorkloadProfileState | None = None,
    ) -> bool:
        p = self._default_ps if ps is None else ps
        if gpu_busy_now or not executor.vulkan_device.exist or p.gpu_state == "degraded":
            return False
        if p.gpu_state == "probe":
            return True
        return self.gpu_fallback_mode == "cost_aware" or p.gpu_slowdown_ema < self.gpu_degraded_threshold

    def _enter_gpu_sticky(
        self,
        *,
        increment_backoff: bool,
        profile: str | None = None,
        ps: WorkloadProfileState | None = None,
    ) -> None:
        if ps is not None:
            p = ps
        elif profile is not None:
            p = self.get_profile_state(profile)
        else:
            p = self._default_ps
        p.state = "gpu_sticky"
        p.sticky_ops_done = 0
        p.healthy_probe_streak = 0
        p.consecutive_slow_ops = 0
        if increment_backoff:
            p.backoff_level += 1
        else:
            p.backoff_level = 0
        p.sticky_enter_ts = self._clock()

    def _should_keep_small_op_on_cpu(
        self,
        policy: AdaptiveHandoffPolicy,
        cost_model: HandoffCostModel | None,
        *,
        use_uma: bool,
        in_active_gpu_batch: bool,
        ps: WorkloadProfileState | None = None,
    ) -> bool:
        p = self._default_ps if ps is None else ps
        if use_uma and self.batch_vulkan_ops and in_active_gpu_batch:
            return False
        if cost_model is None:
            return False
        eff_cpu_ms = cost_model.cpu_base_ms * max(1.0, p.cpu_slowdown_ema)
        vk_ms = cost_model.estimate_vk_remaining_ms(1.0)
        return cost_model.cpu_base_ms < policy.min_cpu_ms_for_handoff and eff_cpu_ms <= vk_ms

    def peek_start_device(
        self,
        executor: PreemptiveTileHandoffExecutor,
        *,
        use_uma: bool = True,
        gpu_busy: bool = False,
        policy: AdaptiveHandoffPolicy | None = None,
        cost_model: HandoffCostModel | None = None,
        in_active_gpu_batch: bool = False,
        profile: str | None = None,
    ) -> tuple[Literal["cpu", "vulkan"], str | None]:
        """Preview the start device for ``executor`` without mutating runtime state."""
        eff_policy = policy if policy is not None else self.policy
        prof_name = self.resolve_profile_name(
            profile,
            cpu_ms=cost_model.cpu_base_ms if cost_model is not None else None,
            vk_ms=(cost_model.vk_fixed_ms + cost_model.vk_full_ms) if cost_model is not None else None,
        )
        ps = self._profiles.get(prof_name)
        if ps is None:
            ps = WorkloadProfileState()
        if not self._can_use_gpu(executor, gpu_busy, ps=ps):
            return "cpu", None
        if ps.state == "gpu_sticky":
            if self._cooldown_ready_for_probe(ps=ps):
                return "cpu", None
            if ps.gpu_state != "probe" and self._should_keep_small_op_on_cpu(
                eff_policy,
                cost_model,
                use_uma=use_uma,
                in_active_gpu_batch=in_active_gpu_batch,
                ps=ps,
            ):
                return "cpu", None
            return "vulkan", "sticky_gpu"
        return "cpu", None

    def run_op(
        self,
        name: str,
        executor: PreemptiveTileHandoffExecutor,
        *args: Any,
        use_uma: bool = True,
        use_prestaged: bool = False,
        policy: AdaptiveHandoffPolicy | None = None,
        cost_model: HandoffCostModel | None = None,
        gpu_busy: bool = False,
        gpu_busy_flag: Any = None,
        num_cpu_threads: int | None = None,
        overlap_gpu: bool = True,
        defer_vulkan_sync: bool = False,
        profile: str | None = None,
        **run_kwargs: Any,
    ) -> PipelineOpRecord:
        """Execute a single operator through the cross-op hysteresis runtime and update EMAs."""
        eff_policy = policy if policy is not None else self.policy
        exec_mode: ExecutionMode = "uma" if use_uma else ("prestaged" if use_prestaged else "ondemand")
        active_model = cost_model if cost_model is not None else executor.get_cost_model(exec_mode, num_cpu_threads)
        gpu_busy_now = gpu_busy or (gpu_busy_flag is not None and int(gpu_busy_flag[0].item()) != 0)
        prof_name = self.resolve_profile_name(
            profile,
            cpu_ms=active_model.cpu_base_ms if active_model is not None else None,
            vk_ms=(active_model.vk_fixed_ms + active_model.vk_full_ms) if active_model is not None else None,
        )
        if self._pending_vulkan_sync and self._vk_batch_profile != prof_name:
            self.flush_vulkan(update_gpu_ema=not gpu_busy_now)
        ps = self.get_profile_state(prof_name)

        has_manual_override = (
            any(run_kwargs.get(k) is not None for k in ("tile_split", "k_split", "preempt_after_ms", "start_device"))
            if run_kwargs
            else False
        )
        now_s = self._clock()

        if not gpu_busy_now:
            if ps.gpu_state == "degraded" and self.enable_gpu_recovery and self._gpu_cooldown_ready_for_probe(now_s, ps=ps):
                ps.gpu_state = "probe"
            elif ps.gpu_state == "healthy" and self.gpu_fallback_mode == "threshold" and ps.gpu_slowdown_ema >= self.gpu_degraded_threshold:
                self._enter_gpu_degraded(now_s, increment_backoff=False, ps=ps)

        if not has_manual_override:
            if gpu_busy_now or ps.gpu_state == "degraded":
                if ps.state != "cpu":
                    ps.state = "cpu"
                    ps.sticky_ops_done = 0
                    ps.healthy_probe_streak = 0
                    ps.consecutive_slow_ops = 0
            elif ps.state == "gpu_sticky" and self._cooldown_ready_for_probe(ps=ps):
                ps.state = "cpu_probe"

        state_before = ps.state

        if active_model is not None and eff_policy.enable_online_gpu_ema and ps.gpu_state != "probe":
            active_model.gpu_slowdown_ema = max(0.5, min(10.0, ps.gpu_slowdown_ema))

        if has_manual_override:
            forward_kwargs = dict(run_kwargs)
            start_dev: Literal["cpu", "vulkan"] = forward_kwargs.pop("start_device", "cpu")
            reason_override: str | None = forward_kwargs.pop("trigger_reason_override", None)
        else:
            forward_kwargs = dict(run_kwargs) if run_kwargs else None
            start_dev, reason_override = self.peek_start_device(
                executor,
                use_uma=use_uma,
                gpu_busy=gpu_busy_now,
                policy=eff_policy,
                cost_model=active_model,
                in_active_gpu_batch=bool(self._pending_vulkan_sync or defer_vulkan_sync),
                profile=prof_name,
            )

        if start_dev == "cpu" and self._pending_vulkan_sync:
            self.flush_vulkan(update_gpu_ema=not gpu_busy_now)

        if forward_kwargs is not None and (
            forward_kwargs.get("preempt_after_ms") is not None
            or forward_kwargs.get("tile_split") is not None
            or forward_kwargs.get("k_split") is not None
        ):
            exec_policy = None
        else:
            exec_policy = eff_policy

        had_pending_batch = self._pending_vulkan_sync
        want_defer = bool(defer_vulkan_sync and start_dev == "vulkan" and use_uma and self.batch_vulkan_ops)
        gpu_quarantined = (not has_manual_override) and (ps.gpu_state == "degraded")
        monitor_gpu_ema_override = 1.0 if ps.gpu_state == "probe" else None

        t_op_perf = time.perf_counter()
        if forward_kwargs is None:
            result = executor.run(
                *args,
                use_prestaged=use_prestaged,
                use_uma=use_uma,
                policy=exec_policy,
                cost_model=active_model,
                gpu_busy=gpu_busy,
                gpu_busy_flag=gpu_busy_flag,
                num_cpu_threads=num_cpu_threads,
                overlap_gpu=overlap_gpu,
                start_device=start_dev,
                defer_sync=want_defer,
                trigger_reason_override=reason_override,
                update_gpu_ema=False,
                gpu_quarantined=gpu_quarantined,
                monitor_gpu_ema_override=monitor_gpu_ema_override,
            )
        else:
            result = executor.run(
                *args,
                use_prestaged=use_prestaged,
                use_uma=use_uma,
                policy=exec_policy,
                cost_model=active_model,
                gpu_busy=gpu_busy,
                gpu_busy_flag=gpu_busy_flag,
                num_cpu_threads=num_cpu_threads,
                overlap_gpu=overlap_gpu,
                start_device=start_dev,
                defer_sync=want_defer,
                trigger_reason_override=reason_override,
                update_gpu_ema=False,
                gpu_quarantined=gpu_quarantined,
                monitor_gpu_ema_override=monitor_gpu_ema_override,
                **forward_kwargs,
            )

        ps.total_ops_executed += 1

        if start_dev == "vulkan":
            ps.sticky_ops_done += 1
            ps.total_gpu_sticky_ops += 1
            if result.deferred_vulkan_sync:
                self._accumulate_vk_batch_op(
                    active_model,
                    start_perf=t_op_perf,
                    enable_ema=bool(eff_policy.enable_online_gpu_ema),
                    gpu_busy_now=gpu_busy_now,
                    profile=prof_name,
                )
                self._pending_vulkan_sync = True
            elif had_pending_batch:
                self._accumulate_vk_batch_op(
                    active_model,
                    start_perf=t_op_perf,
                    enable_ema=bool(eff_policy.enable_online_gpu_ema),
                    gpu_busy_now=gpu_busy_now,
                    profile=prof_name,
                )
                self._pending_vulkan_sync = False
                self._finish_vk_batch(
                    end_perf=time.perf_counter(),
                    now_s=self._clock(),
                    update_gpu_ema=True,
                    gpu_busy_now=gpu_busy_now,
                )
            else:
                self._pending_vulkan_sync = False
                self._clear_vk_batch()
                if active_model is not None and eff_policy.enable_online_gpu_ema and not gpu_busy_now:
                    vk_tot = float(result.vk_upload_ms + result.vk_kernel_ms + result.vk_copyback_ms)
                    if self._apply_gpu_observation(
                        active_model.vk_full_ms,
                        active_model.vk_fixed_ms,
                        active_model.cpu_base_ms,
                        vk_tot,
                        now_s=self._clock(),
                        gpu_busy_now=gpu_busy_now,
                        ps=ps,
                    ):
                        active_model.gpu_slowdown_ema = ps.gpu_slowdown_ema
                        active_model.num_gpu_observations += 1
        else:
            if result.preempted:
                self._pending_vulkan_sync = False
                self._clear_vk_batch()
            congested_reasons = ("slowdown", "stall", "sla_violation") + (("deadline",) if self.sticky_on_deadline else ())
            preempted_for_congestion = result.preempted and result.trigger_reason in congested_reasons

            obs_cpu_slow: float | None = None
            small_op_stalled = False
            if preempted_for_congestion:
                obs_cpu_slow = max(float(result.peak_slowdown), self.sticky_enter_slowdown)
            elif not result.preempted and active_model is not None and active_model.cpu_base_ms > 0.0 and not gpu_busy_now:
                if result.trigger_reason != "bypass_small_op":
                    obs_cpu_slow = max(1.0, float(result.cpu_ms) / active_model.cpu_base_ms)
                elif self.sticky_enter_slow_ops is not None:
                    stall_floor_ms = max(0.15, active_model.cpu_base_ms * self.sticky_enter_slowdown)
                    if float(result.cpu_ms) >= stall_floor_ms:
                        obs_cpu_slow = max(1.0, float(result.cpu_ms) / active_model.cpu_base_ms)
                        small_op_stalled = True
                    else:
                        obs_cpu_slow = 1.0

            if obs_cpu_slow is not None:
                ps.cpu_slowdown_ema = max(
                    1.0,
                    min(20.0, self.ema_alpha * obs_cpu_slow + (1.0 - self.ema_alpha) * ps.cpu_slowdown_ema),
                )

            if (
                result.preempted
                and active_model is not None
                and exec_policy is not None
                and eff_policy.enable_online_gpu_ema
                and not gpu_busy_now
            ):
                done_steps = result.cpu_tiles * max(1, result.total_k_steps) + result.completed_k
                rem_frac = max(0.0, float(active_model.total_steps - done_steps) / float(max(1, active_model.total_steps)))
                expected_vk_ms = active_model.vk_full_ms * min(1.0, rem_frac)
                expected_cpu_ms = active_model.cpu_base_ms * min(1.0, rem_frac)
                vk_tot = float(result.vk_upload_ms + result.vk_kernel_ms + result.vk_copyback_ms)
                if self._apply_gpu_observation(
                    expected_vk_ms,
                    active_model.vk_fixed_ms,
                    expected_cpu_ms,
                    vk_tot,
                    now_s=self._clock(),
                    gpu_busy_now=gpu_busy_now,
                    ps=ps,
                ):
                    active_model.gpu_slowdown_ema = ps.gpu_slowdown_ema
                    active_model.num_gpu_observations += 1

            if preempted_for_congestion:
                ps.total_preemptions += 1

            if state_before == "cpu_probe":
                if result.trigger_reason == "bypass_small_op" and self.sticky_enter_slow_ops is None:
                    pass
                elif (
                    preempted_for_congestion or small_op_stalled or (obs_cpu_slow is not None and obs_cpu_slow > self.sticky_exit_slowdown)
                ):
                    if self._can_use_gpu(executor, gpu_busy_now, ps=ps):
                        self._enter_gpu_sticky(increment_backoff=True, ps=ps)
                    else:
                        ps.backoff_level += 1
                        ps.sticky_ops_done = 0
                        ps.healthy_probe_streak = 0
                        ps.sticky_enter_ts = self._clock()
                        ps.state = "cpu"
                else:
                    ps.healthy_probe_streak += 1
                    needed_probes = (
                        max(self.recovery_confirm_probes, self.sticky_enter_slow_ops)
                        if (result.trigger_reason == "bypass_small_op" and self.sticky_enter_slow_ops is not None)
                        else self.recovery_confirm_probes
                    )
                    if ps.healthy_probe_streak >= needed_probes:
                        ps.state = "cpu"
                        ps.backoff_level = 0
                        ps.consecutive_preemptions = 0
                        ps.consecutive_slow_ops = 0
                        ps.sticky_ops_done = 0
                        ps.healthy_probe_streak = 0
                        ps.total_recoveries += 1
            elif state_before == "cpu":
                if preempted_for_congestion:
                    ps.consecutive_preemptions += 1
                    ps.consecutive_slow_ops = 0
                    if ps.consecutive_preemptions >= self.sticky_enter_preemptions and self._can_use_gpu(executor, gpu_busy_now, ps=ps):
                        self._enter_gpu_sticky(increment_backoff=False, ps=ps)
                elif not result.preempted and (result.trigger_reason != "bypass_small_op" or self.sticky_enter_slow_ops is not None):
                    if result.trigger_reason != "bypass_small_op":
                        ps.consecutive_preemptions = 0
                    if self.sticky_enter_slow_ops is not None and obs_cpu_slow is not None:
                        if obs_cpu_slow >= self.sticky_enter_slowdown:
                            ps.consecutive_slow_ops += 1
                            if (
                                ps.consecutive_slow_ops >= self.sticky_enter_slow_ops
                                and ps.cpu_slowdown_ema >= self.sticky_enter_slowdown
                                and self._can_use_gpu(executor, gpu_busy_now, ps=ps)
                            ):
                                self._enter_gpu_sticky(increment_backoff=False, ps=ps)
                        else:
                            ps.consecutive_slow_ops = 0

        return PipelineOpRecord(
            name=name,
            result=result,
            runtime_state_before=state_before,
            runtime_state_after=ps.state,
            start_device=start_dev,
            deferred_vulkan_sync=result.deferred_vulkan_sync,
            profile=prof_name,
        )


class HandoffPipeline:
    """Multi-operator pipeline sharing persistent UMA buffers and a :class:`HandoffRuntime`."""

    def __init__(
        self,
        runtime: HandoffRuntime | None = None,
        *,
        use_uma: bool = True,
        vulkan_device_id: int = 0,
        use_native_runner: bool | Literal["auto"] = "auto",
        profile: str | None = None,
    ) -> None:
        if use_native_runner not in ("auto", True, False):
            raise ValueError(f"use_native_runner must be 'auto', True, or False, got {use_native_runner!r}")
        if profile is not None and (not isinstance(profile, str) or not profile):
            raise ValueError(f"profile must be a non-empty string or None, got {profile!r}")
        self.runtime = runtime if runtime is not None else HandoffRuntime(vulkan_device_id=vulkan_device_id)
        self.use_uma = bool(use_uma)
        self.vulkan_device_id = int(vulkan_device_id)
        self.use_native_runner: bool | Literal["auto"] = use_native_runner
        self.profile: str | None = profile

        self._ops: list[PipelineOpSpec] = []
        self._op_names: set[str] = set()
        self._tensor_meta: dict[str, tuple[tuple[int, ...], str]] = {}
        self._aliases: dict[str, tuple[str, tuple[int, ...]]] = {}
        self._produced_order: list[str] = []
        self._produced_set: set[str] = set()
        self._consumed_roots: set[str] = set()

        self._uma_slots: dict[str, UMABufferPair] = {}
        self._shared_slot_names: set[str] = set()
        self._cpu_slots: dict[str, Any] = {}
        self._prepared_uma_args: list[list[Any]] = []
        self._prepared_staging_args: list[list[Any]] = []
        self._prepared_op_bindings: list[dict[int, Any]] = []
        self._uma_prepared: bool = False
        self._staging_prepared: bool = False
        self._native_pipeline_id: int | None = None
        self._native_cost_cache: list[tuple[float, float, float, float, int] | None] = []
        self._native_rt_cfg_sig: tuple[Any, ...] | None = None
        self._vk_batch_scale: float = 1.0
        self._cpu_batch_scale: float = 1.0

    def reset_batch_scales(self) -> None:
        """Reset pipeline-level batch calibration scale factors back to 1.0."""
        self._vk_batch_scale = 1.0
        self._cpu_batch_scale = 1.0

    def _runtime_config_signature(self) -> tuple[Any, ...]:
        rt = self.runtime
        return (
            int(rt.vulkan_device_id),
            float(rt.sticky_enter_slowdown),
            float(rt.sticky_exit_slowdown),
            int(rt.sticky_enter_preemptions),
            int(rt.min_sticky_ops),
            float(rt.sticky_cooldown_ms),
            float(rt.max_sticky_cooldown_ms),
            int(rt.recovery_confirm_probes),
            float(rt.ema_alpha),
            float(rt.gpu_degraded_threshold),
            float(rt.gpu_recovery_threshold),
            float(rt.gpu_cooldown_ms),
            float(rt.max_gpu_cooldown_ms),
            float(rt.gpu_ema_alpha),
            float(rt.min_gpu_ema_vk_ms),
            bool(rt.enable_batch_gpu_ema),
            bool(rt.enable_gpu_recovery),
            str(rt.gpu_fallback_mode),
            rt.max_vulkan_batch_expected_ms,
            bool(rt.batch_vulkan_ops),
            bool(rt.sticky_on_deadline),
            rt.sticky_enter_slow_ops,
        )

    def _destroy_native_pipeline(self) -> None:
        if self._native_pipeline_id is not None:
            pid = self._native_pipeline_id
            self._native_pipeline_id = None
            self._native_cost_cache = []
            self._native_rt_cfg_sig = None
            _, _, _, destroy_fn = _resolve_native_pipeline_fns()
            if destroy_fn is not None:
                destroy_fn(pid)

    def close(self) -> None:
        """Release any native C++ pipeline handle associated with this pipeline."""
        self._destroy_native_pipeline()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()

    def _resolve_root(self, name: str) -> str:
        cur = name
        while cur in self._aliases:
            cur = self._aliases[cur][0]
        return cur

    def _register_tensor_meta(self, name: str, shape: tuple[int, ...], dtype: str) -> None:
        existing = self._tensor_meta.get(name)
        if existing is not None:
            if existing != (shape, dtype):
                raise ValueError(f"Tensor {name!r} shape/dtype mismatch: previously {existing}, now {(shape, dtype)}")
            return
        self._tensor_meta[name] = (shape, dtype)

    @staticmethod
    def _normalize_scalars(
        executor: PreemptiveTileHandoffExecutor,
        scalars: dict[int | str, Any] | None,
    ) -> dict[int, Any]:
        if not scalars:
            return {}
        name_to_idx = executor._scalar_name_to_idx
        param_specs = executor._param_specs
        out: dict[int, Any] = {}
        for key, val in scalars.items():
            if isinstance(key, int):
                idx = key
            elif isinstance(key, str) and key in name_to_idx:
                idx = name_to_idx[key]
            else:
                raise ValueError(f"Unknown scalar parameter key {key!r}")
            if idx < 0 or idx >= len(param_specs) or not param_specs[idx].is_scalar:
                raise ValueError(f"Parameter {key!r} (index {idx}) is not a scalar parameter")
            out[idx] = val
        return out

    def add_op(
        self,
        name: str,
        executor: PreemptiveTileHandoffExecutor,
        inputs: Sequence[str],
        outputs: Sequence[str] | None = None,
        *,
        scalars: dict[int | str, Any] | None = None,
        policy: AdaptiveHandoffPolicy | None = None,
        profile: str | None = None,
    ) -> HandoffPipeline:
        """Append an operator stage to the pipeline, binding named input and output slots."""
        if name in self._op_names:
            raise ValueError(f"Duplicate pipeline operator name: {name!r}")
        if executor.vulkan_device_id != self.vulkan_device_id:
            raise ValueError(f"Executor {name!r} targets vulkan:{executor.vulkan_device_id}, expected vulkan:{self.vulkan_device_id}")
        if profile is not None and (not isinstance(profile, str) or not profile):
            raise ValueError(f"profile must be a non-empty string or None, got {profile!r}")

        in_buf_indices = executor._in_buf_indices
        out_indices = tuple(executor.grid_info.out_indices)
        if len(inputs) != len(in_buf_indices):
            raise ValueError(f"Op {name!r} expects {len(in_buf_indices)} buffer inputs, got {len(inputs)}")
        resolved_outputs = tuple(f"{name}_out_{i}" for i in range(len(out_indices))) if outputs is None else tuple(outputs)
        if len(resolved_outputs) != len(out_indices):
            raise ValueError(f"Op {name!r} expects {len(out_indices)} outputs, got {len(resolved_outputs)}")

        for tname, param_idx in zip(inputs, in_buf_indices):
            ps = executor._param_specs[param_idx]
            self._register_tensor_meta(tname, ps.shape, ps.dtype)
            self._consumed_roots.add(self._resolve_root(tname))

        for tname, param_idx in zip(resolved_outputs, out_indices):
            ps = executor._param_specs[param_idx]
            self._register_tensor_meta(tname, ps.shape, ps.dtype)
            if tname not in self._produced_set:
                self._produced_set.add(tname)
                self._produced_order.append(tname)

        norm_scalars = self._normalize_scalars(executor, scalars)
        self._ops.append(
            PipelineOpSpec(
                name=name,
                executor=executor,
                inputs=tuple(inputs),
                outputs=resolved_outputs,
                scalars=norm_scalars,
                policy=policy,
                in_buf_indices=in_buf_indices,
                out_indices=out_indices,
                scalar_name_to_idx=dict(executor._scalar_name_to_idx),
                n_params=executor._n_total_params,
                profile=profile,
            )
        )
        self._op_names.add(name)
        self._destroy_native_pipeline()
        self._prepared_uma_args = []
        self._prepared_staging_args = []
        self._prepared_op_bindings = []
        self._uma_prepared = False
        self._staging_prepared = False
        self.reset_batch_scales()
        return self

    def alias(self, alias_name: str, source_name: str, shape: Sequence[int]) -> HandoffPipeline:
        """Define a zero-copy reshaped view ``alias_name`` over tensor slot ``source_name``."""
        if alias_name in self._aliases:
            raise ValueError(f"Alias {alias_name!r} is already defined")
        root_name = self._resolve_root(source_name)
        if root_name not in self._tensor_meta:
            raise ValueError(f"Cannot create alias {alias_name!r} from unknown tensor {source_name!r}")
        root_shape, root_dtype = self._tensor_meta[root_name]
        new_shape = tuple(int(d) for d in shape)
        if any(d <= 0 for d in new_shape):
            raise ValueError(f"Alias {alias_name!r} dimensions must be positive, got {new_shape}")
        if math.prod(new_shape) != math.prod(root_shape):
            raise ValueError(
                f"Alias {alias_name!r} shape {new_shape} ({math.prod(new_shape)} elems) does not match "
                f"{source_name!r} shape {root_shape} ({math.prod(root_shape)} elems)"
            )
        self._register_tensor_meta(alias_name, new_shape, root_dtype)
        self._aliases[alias_name] = (root_name, new_shape)
        self._destroy_native_pipeline()
        self._prepared_uma_args = []
        self._prepared_staging_args = []
        self._prepared_op_bindings = []
        self._uma_prepared = False
        self._staging_prepared = False
        self.reset_batch_scales()
        return self

    @classmethod
    def _resolve_op_scalar_overrides(
        cls,
        op: PipelineOpSpec,
        global_scalars: dict[str, Any] | None,
        op_scalars: dict[int | str, Any] | None,
    ) -> dict[int, Any]:
        resolved: dict[int, Any] = {}
        if global_scalars:
            name_to_idx = op.scalar_name_to_idx or op.executor._scalar_name_to_idx
            for pname, val in global_scalars.items():
                idx = name_to_idx.get(pname)
                if idx is not None:
                    resolved[idx] = val
        if op_scalars:
            resolved.update(cls._normalize_scalars(op.executor, op_scalars))
        return resolved

    def _op_param_slots(
        self,
        op: PipelineOpSpec,
        slot_map: dict[str, Any],
        scalar_overrides: dict[int, Any] | None = None,
    ) -> dict[int, Any]:
        in_buf_indices = op.in_buf_indices or op.executor._in_buf_indices
        out_indices = op.out_indices or op.executor.grid_info.out_indices
        bindings: dict[int, Any] = {}
        for tname, idx in zip(op.inputs, in_buf_indices):
            bindings[idx] = slot_map[tname]
        for tname, idx in zip(op.outputs, out_indices):
            bindings[idx] = slot_map[tname]
        for idx, val in op.scalars.items():
            bindings[idx] = val
        if scalar_overrides:
            for idx, val in scalar_overrides.items():
                bindings[idx] = val
        return bindings

    def _op_call_args(
        self,
        op: PipelineOpSpec,
        slot_map: dict[str, Any],
        scalar_overrides: dict[int, Any] | None = None,
    ) -> list[Any]:
        bindings = self._op_param_slots(op, slot_map, scalar_overrides=scalar_overrides)
        return [bindings.get(ps.idx, ps.default_scalar) if ps.is_scalar else bindings[ps.idx] for ps in op.executor._param_specs]

    @staticmethod
    def _copy_if_needed(dst_tensor: Any, src_tensor: Any) -> None:
        src_raw = src_tensor.cpu_tensor if isinstance(src_tensor, UMABufferPair) else src_tensor
        if dst_tensor.data_ptr() != src_raw.data_ptr():
            dst_tensor.copy_(src_raw)

    def prepare_uma(
        self,
        initial_tensors: dict[str, Any] | None = None,
        *,
        shared_slots: Mapping[str, UMABufferPair] | None = None,
        ignore_unused_shared: bool = False,
        warmup_vulkan: bool = True,
    ) -> dict[str, UMABufferPair]:
        """Allocate persistent UMA slots once (or bind external ``shared_slots``) zero-copy across all ops."""
        if not self._ops:
            raise RuntimeError("Cannot prepare an empty HandoffPipeline")

        bound_shared: set[str] = set()
        if shared_slots:
            for name, pair in shared_slots.items():
                if name not in self._tensor_meta:
                    if ignore_unused_shared:
                        continue
                    raise KeyError(f"Unknown pipeline tensor {name!r} in shared_slots")
                if name in self._aliases:
                    raise ValueError(f"Cannot bind shared UMA slot to alias {name!r}; bind root slot {self._resolve_root(name)!r} instead")
                if not isinstance(pair, UMABufferPair):
                    raise TypeError(f"Expected UMABufferPair for shared slot {name!r}, got {type(pair)}")
                expected_shape, expected_dtype = self._tensor_meta[name]
                if pair.device_id != self.vulkan_device_id:
                    raise ValueError(f"Shared UMA slot {name!r} targets vulkan:{pair.device_id}, expected vulkan:{self.vulkan_device_id}")
                if pair.shape != expected_shape or pair.dtype != expected_dtype:
                    raise ValueError(
                        f"Shared UMA slot {name!r} mismatch: expected shape={expected_shape}, dtype={expected_dtype}; "
                        f"got shape={pair.shape}, dtype={pair.dtype}"
                    )
                self._uma_slots[name] = pair
                bound_shared.add(name)
        self._shared_slot_names = bound_shared

        for name, (shape, dtype) in self._tensor_meta.items():
            if name in self._aliases or name in bound_shared:
                continue
            existing = self._uma_slots.get(name)
            if existing is None or existing.shape != shape or existing.dtype != dtype:
                self._uma_slots[name] = alloc_uma_tensor_pair(shape, dtype, device_id=self.vulkan_device_id)

        for alias_name, (root_name, alias_shape) in self._aliases.items():
            self._uma_slots[alias_name] = self._uma_slots[root_name].view(alias_shape)

        if initial_tensors:
            for name, src in initial_tensors.items():
                if name not in self._uma_slots:
                    raise KeyError(f"Unknown pipeline tensor {name!r}")
                self._copy_if_needed(self._uma_slots[name].cpu_tensor, src)

        self._destroy_native_pipeline()
        prepared_args: list[list[Any]] = []
        prepared_bindings: list[dict[int, Any]] = []
        for op in self._ops:
            bindings = self._op_param_slots(op, self._uma_slots)
            op.executor.bind_uma(bindings, warmup_vulkan=warmup_vulkan)
            prepared_bindings.append(bindings)
            prepared_args.append(
                [bindings.get(ps.idx, ps.default_scalar) if ps.is_scalar else bindings[ps.idx] for ps in op.executor._param_specs]
            )

        if has_native_handoff_monitor():
            warmup_native_handoff_monitor()

        self._prepared_uma_args = prepared_args
        self._prepared_op_bindings = prepared_bindings
        self._uma_prepared = True
        self.reset_batch_scales()
        return dict(self._uma_slots)

    def export_uma_slots(
        self,
        names: Sequence[str] | None = None,
        *,
        include_aliases: bool = False,
    ) -> dict[str, UMABufferPair]:
        """Return prepared UMA buffer pairs so downstream pipelines can share them via ``shared_slots``."""
        if not self._uma_prepared:
            raise RuntimeError("Cannot export UMA slots before prepare_uma() has been called")
        if names is None:
            return {name: pair for name, pair in self._uma_slots.items() if include_aliases or name not in self._aliases}
        exported: dict[str, UMABufferPair] = {}
        for name in names:
            if name not in self._uma_slots:
                raise KeyError(f"Unknown or unprepared UMA tensor slot {name!r}")
            exported[name] = self._uma_slots[name]
        return exported

    def prepare_staging(
        self,
        initial_tensors: dict[str, Any] | None = None,
        *,
        warmup_vulkan: bool = False,
    ) -> dict[str, Any]:
        """Allocate host tensor slots (and views) for ``use_uma=False`` staging execution."""
        import torch

        if not self._ops:
            raise RuntimeError("Cannot prepare an empty HandoffPipeline")

        for name, (shape, dtype) in self._tensor_meta.items():
            if name in self._aliases:
                continue
            torch_dtype = getattr(torch, dtype)
            existing = self._cpu_slots.get(name)
            if existing is None or tuple(existing.shape) != shape or existing.dtype != torch_dtype:
                self._cpu_slots[name] = torch.empty(shape, dtype=torch_dtype, device="cpu")

        for alias_name, (root_name, alias_shape) in self._aliases.items():
            self._cpu_slots[alias_name] = self._cpu_slots[root_name].view(*alias_shape)

        if initial_tensors:
            for name, src in initial_tensors.items():
                if name not in self._cpu_slots:
                    raise KeyError(f"Unknown pipeline tensor {name!r}")
                self._copy_if_needed(self._cpu_slots[name], src)

        prepared_args = [self._op_call_args(op, self._cpu_slots) for op in self._ops]
        if warmup_vulkan:
            for op, call_args in zip(self._ops, prepared_args):
                op.executor.warmup_vulkan(*call_args, use_uma=False)

        if has_native_handoff_monitor():
            warmup_native_handoff_monitor()

        self._prepared_staging_args = prepared_args
        self._staging_prepared = True
        self.reset_batch_scales()
        return dict(self._cpu_slots)

    def get_tensor(self, name: str) -> Any:
        """Return the bound :class:`UMABufferPair` (UMA) or ``torch.Tensor`` (staging) for ``name``."""
        if self.use_uma:
            if name not in self._uma_slots:
                raise KeyError(f"Unknown or unprepared UMA tensor slot {name!r}")
            return self._uma_slots[name]
        if name not in self._cpu_slots:
            raise KeyError(f"Unknown or unprepared staging tensor slot {name!r}")
        return self._cpu_slots[name]

    def calibrate_batch_scales(
        self,
        *,
        warmup: int = 1,
        runs: int = 2,
        num_cpu_threads: int | None = None,
        scalars: dict[str, Any] | None = None,
    ) -> tuple[float, float]:
        """Calibrate pipeline-level ``vk_batch_scale`` and ``cpu_batch_scale`` over persistent UMA ops."""
        self.reset_batch_scales()
        if not (self.use_uma and len(self._ops) >= 2 and all(op.executor.vulkan_device.exist for op in self._ops)):
            return self._vk_batch_scale, self._cpu_batch_scale

        if not self._uma_prepared:
            self.prepare_uma()
        cached_args = self._prepared_uma_args

        models: dict[str, HandoffCostModel] = {}
        seen_executors: dict[int, HandoffCostModel] = {}
        for idx, op in enumerate(self._ops):
            eid = id(op.executor)
            if eid in seen_executors:
                models[op.name] = seen_executors[eid]
                continue
            eff_threads = op.executor._resolve_active_threads(num_cpu_threads)
            model = op.executor.get_cost_model("uma", eff_threads)
            if model is None:
                call_args = cached_args[idx]
                if scalars:
                    scalar_overrides = self._resolve_op_scalar_overrides(op, scalars, None)
                    if scalar_overrides:
                        call_args = list(call_args)
                        for s_idx, s_val in scalar_overrides.items():
                            call_args[s_idx] = s_val
                model = op.executor.calibrate(
                    *call_args,
                    use_uma=True,
                    warmup=warmup,
                    runs=runs,
                    num_cpu_threads=num_cpu_threads,
                )
            models[op.name] = model
            seen_executors[eid] = model

        raw_sum_vk = sum(models[op.name].vk_full_ms for op in self._ops)
        raw_fixed_vk = max((models[op.name].vk_fixed_ms for op in self._ops), default=0.0)
        raw_sum_cpu = sum(models[op.name].cpu_base_ms for op in self._ops)
        n_warm = 1 if warmup > 0 else 0
        n_runs = max(1, min(3, int(runs)))
        bench_fn = _resolve_native_benchmark_fn()
        if self._can_use_native_runner(None, None) and bench_fn is not None:
            pid = self._ensure_native_pipeline(num_cpu_threads, scalars=scalars)
            bres = bench_fn(
                pid,
                {
                    "scalars": dict(scalars) if scalars else None,
                    "num_cpu_threads": int(num_cpu_threads) if num_cpu_threads is not None else 0,
                    "warmup": n_warm,
                    "runs": n_runs,
                },
            )
            vk_batch_ms = float(bres["vk_batch_ms"])
            cpu_batch_ms = float(bres["cpu_batch_ms"])
        else:
            import statistics as _stats

            resolved_args: list[tuple[PipelineOpSpec, list[Any]]] = []
            for idx, op in enumerate(self._ops):
                call_args = cached_args[idx]
                if scalars:
                    scalar_overrides = self._resolve_op_scalar_overrides(op, scalars, None)
                    if scalar_overrides:
                        call_args = list(call_args)
                        for s_idx, s_val in scalar_overrides.items():
                            call_args[s_idx] = s_val
                resolved_args.append((op, call_args))

            def _run_py_vk() -> float:
                t0 = time.perf_counter()
                n_ops = len(resolved_args)
                for i, (op, cargs) in enumerate(resolved_args):
                    op.executor.run(
                        *cargs,
                        use_uma=True,
                        start_device="vulkan",
                        defer_sync=(i < n_ops - 1),
                        update_gpu_ema=False,
                    )
                return (time.perf_counter() - t0) * 1000.0

            def _run_py_cpu() -> float:
                t0 = time.perf_counter()
                for op, cargs in resolved_args:
                    op.executor.run(
                        *cargs,
                        use_uma=True,
                        tile_split=op.executor.grid_info.total_tiles,
                        num_cpu_threads=num_cpu_threads,
                        update_gpu_ema=False,
                    )
                return (time.perf_counter() - t0) * 1000.0

            for _ in range(n_warm):
                _run_py_vk()
            vk_batch_ms = _stats.median(_run_py_vk() for _ in range(n_runs))
            for _ in range(n_warm):
                _run_py_cpu()
            cpu_batch_ms = _stats.median(_run_py_cpu() for _ in range(n_runs))

        if raw_sum_vk > 0.1 and vk_batch_ms > 0.05:
            self._vk_batch_scale = max(0.1, min(4.0, max(0.05, vk_batch_ms - raw_fixed_vk) / raw_sum_vk))
        if raw_sum_cpu > 0.1 and cpu_batch_ms > 0.05:
            self._cpu_batch_scale = max(0.1, min(4.0, cpu_batch_ms / raw_sum_cpu))
        return self._vk_batch_scale, self._cpu_batch_scale

    def calibrate(
        self,
        *,
        warmup: int = 1,
        runs: int = 2,
        num_cpu_threads: int | None = None,
        scalars: dict[str, Any] | None = None,
        unique_executors: bool = False,
        calibrate_batch_scales: bool = True,
    ) -> dict[str, HandoffCostModel]:
        """Calibrate every operator in the pipeline on its bound persistent buffers."""
        self.reset_batch_scales()
        if self.use_uma:
            if not self._uma_prepared:
                self.prepare_uma()
            cached_args = self._prepared_uma_args
        else:
            if not self._staging_prepared:
                self.prepare_staging()
            cached_args = self._prepared_staging_args

        models: dict[str, HandoffCostModel] = {}
        seen_executors: dict[int, HandoffCostModel] = {}
        for idx, op in enumerate(self._ops):
            eid = id(op.executor)
            if unique_executors and eid in seen_executors:
                models[op.name] = seen_executors[eid]
                continue
            call_args = cached_args[idx]
            if scalars:
                scalar_overrides = self._resolve_op_scalar_overrides(op, scalars, None)
                if scalar_overrides:
                    call_args = list(call_args)
                    for s_idx, s_val in scalar_overrides.items():
                        call_args[s_idx] = s_val
            model = op.executor.calibrate(
                *call_args,
                use_uma=self.use_uma,
                warmup=warmup,
                runs=runs,
                num_cpu_threads=num_cpu_threads,
            )
            models[op.name] = model
            if unique_executors:
                seen_executors[eid] = model

        if calibrate_batch_scales:
            self.calibrate_batch_scales(
                warmup=warmup,
                runs=runs,
                num_cpu_threads=num_cpu_threads,
                scalars=scalars,
            )

        return models

    def _default_output_names(self) -> tuple[str, ...]:
        terminal = [tname for tname in self._produced_order if self._resolve_root(tname) not in self._consumed_roots]
        if terminal:
            return tuple(terminal)
        return self._ops[-1].outputs

    def resolve_profile(
        self,
        *,
        num_cpu_threads: int | None = None,
        profile: str | None = None,
    ) -> str:
        """Resolve this pipeline's effective workload profile name (explicit, auto-classified, or ``'default'``)."""
        if profile is not None and profile != "auto":
            if not isinstance(profile, str) or not profile:
                raise ValueError(f"profile must be a non-empty string or None, got {profile!r}")
            return profile
        if self.profile is not None and self.profile != "auto":
            return self.profile
        if profile == "auto" or self.profile == "auto" or self.runtime.auto_profile:
            exec_mode: ExecutionMode = "uma" if self.use_uma else "ondemand"
            raw_sum_cpu = 0.0
            raw_sum_vk = 0.0
            raw_fixed_vk = 0.0
            calibrated_ops = 0
            for op in self._ops:
                eff_threads = op.executor._resolve_active_threads(num_cpu_threads)
                model = op.executor.get_cost_model(exec_mode, eff_threads)
                if model is not None:
                    raw_sum_cpu += float(model.cpu_base_ms)
                    raw_sum_vk += float(model.vk_full_ms)
                    raw_fixed_vk = max(raw_fixed_vk, float(model.vk_fixed_ms))
                    calibrated_ops += 1
            if calibrated_ops > 0 and raw_sum_cpu > 0.0 and (raw_sum_vk > 0.0 or raw_fixed_vk > 0.0):
                scale_cpu = self._cpu_batch_scale if len(self._ops) >= 2 else 1.0
                scale_vk = self._vk_batch_scale if len(self._ops) >= 2 else 1.0
                est_cpu = raw_sum_cpu * scale_cpu
                est_vk = raw_fixed_vk + raw_sum_vk * scale_vk
                return self.runtime.classify_workload_profile(est_cpu, est_vk, num_ops=len(self._ops))
        return DEFAULT_PROFILE

    def _resolve_op_profiles(
        self,
        *,
        num_cpu_threads: int | None,
        run_profile: str | None,
        op_overrides: dict[str, dict[str, Any]] | None,
    ) -> tuple[str, list[str], bool]:
        pipeline_profile = self.resolve_profile(num_cpu_threads=num_cpu_threads, profile=run_profile)
        overrides = op_overrides or {}
        exec_mode: ExecutionMode = "uma" if self.use_uma else "ondemand"
        op_profiles: list[str] = []
        has_mixed = False
        for op in self._ops:
            ov = overrides.get(op.name)
            raw_p = ov.get("profile") if (ov is not None and ov.get("profile") is not None) else op.profile
            if raw_p is None:
                resolved = pipeline_profile
            elif raw_p == "auto":
                eff_threads = op.executor._resolve_active_threads(num_cpu_threads)
                model = op.executor.get_cost_model(exec_mode, eff_threads)
                resolved = self.runtime.resolve_profile_name(
                    "auto",
                    cpu_ms=model.cpu_base_ms if model is not None else None,
                    vk_ms=(model.vk_fixed_ms + model.vk_full_ms) if model is not None else None,
                )
            else:
                if not isinstance(raw_p, str) or not raw_p:
                    raise ValueError(f"Op {op.name!r} profile must be a non-empty string or None, got {raw_p!r}")
                resolved = raw_p
            if resolved != pipeline_profile:
                has_mixed = True
            op_profiles.append(resolved)
        return pipeline_profile, op_profiles, has_mixed

    def _should_defer_sync_for_op(
        self,
        idx: int,
        *,
        gpu_busy_now: bool,
        op_overrides: dict[str, dict[str, Any]],
        num_cpu_threads: int | None = None,
        cur_profile: str = DEFAULT_PROFILE,
        next_profile: str | None = None,
    ) -> bool:
        if not (self.use_uma and self.runtime.batch_vulkan_ops):
            return False
        if idx + 1 >= len(self._ops):
            return False
        if next_profile is not None and next_profile != cur_profile:
            return False
        ps = self.runtime.get_profile_state(cur_profile)
        if ps.state != "gpu_sticky":
            return False
        next_op = self._ops[idx + 1]
        if not self.runtime._can_use_gpu(next_op.executor, gpu_busy_now, ps=ps):
            return False
        next_ov = op_overrides.get(next_op.name, {})
        if any(next_ov.get(k) is not None for k in ("tile_split", "k_split", "preempt_after_ms", "start_device")):
            return False
        if self.runtime._cooldown_ready_for_probe(ops_done=ps.sticky_ops_done + 1, ps=ps):
            return False
        cur_op = self._ops[idx]
        cur_model = cur_op.executor.get_cost_model("uma" if self.use_uma else "ondemand", num_cpu_threads)
        if cur_model is not None:
            projected_var = (self.runtime._vk_batch_expected_var_ms + float(cur_model.vk_full_ms)) * self._vk_batch_scale
            if ps.gpu_state == "probe" and projected_var >= self.runtime.min_gpu_ema_vk_ms:
                return False
            if self.runtime.max_vulkan_batch_expected_ms is not None and projected_var >= self.runtime.max_vulkan_batch_expected_ms:
                return False
        return True

    def _can_use_native_runner(
        self,
        policy: AdaptiveHandoffPolicy | None,
        op_overrides: dict[str, dict[str, Any]] | None,
    ) -> bool:
        if self.use_native_runner is False:
            return False
        if not self.use_uma:
            if self.use_native_runner is True:
                raise ValueError("use_native_runner=True requires use_uma=True")
            return False
        if self.runtime._clock is not time.perf_counter:
            if self.use_native_runner is True:
                raise ValueError("use_native_runner=True is incompatible with a custom runtime clock")
            return False
        if not has_native_handoff_pipeline():
            if self.use_native_runner is True:
                raise RuntimeError("Native handoff pipeline C++ runner is not built/registered")
            return False
        if not self.runtime.policy.use_native_monitor or (policy is not None and not policy.use_native_monitor):
            if self.use_native_runner is True:
                raise ValueError("use_native_runner=True requires use_native_monitor=True")
            return False
        for op in self._ops:
            if op.policy is not None and not op.policy.use_native_monitor:
                if self.use_native_runner is True:
                    raise ValueError(f"use_native_runner=True requires use_native_monitor=True on op {op.name!r}")
                return False
            if op.executor._get_cpu_call_argv_ptr() == 0:
                if self.use_native_runner is True:
                    raise RuntimeError(f"Op {op.name!r} CPU kernel does not expose call_argv")
                return False
        if op_overrides:
            for op_name, ov in op_overrides.items():
                unsupported = set(ov.keys()) - _NATIVE_SUPPORTED_OVERRIDE_KEYS
                if unsupported:
                    if self.use_native_runner is True:
                        raise ValueError(f"use_native_runner=True does not support override key(s) {sorted(unsupported)} on op {op_name!r}")
                    return False
                ov_pol = ov.get("policy")
                if ov_pol is not None and not ov_pol.use_native_monitor:
                    if self.use_native_runner is True:
                        raise ValueError(f"use_native_runner=True requires use_native_monitor=True on override policy for {op_name!r}")
                    return False
        return True

    def _ensure_native_pipeline(
        self,
        num_cpu_threads: int | None,
        *,
        scalars: dict[str, Any] | None = None,
        op_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> int:
        create_fn, update_fn, _, _ = _resolve_native_pipeline_fns()
        rt = self.runtime
        overrides = op_overrides or {}

        # Match Python's lazy calibration semantics cleanly before copying caller inputs or launching C++.
        for idx, op in enumerate(self._ops):
            ex = op.executor
            eff_threads = ex._resolve_active_threads(num_cpu_threads)
            if ex.get_cost_model("uma", eff_threads) is None:
                ov = overrides.get(op.name, {})
                has_split_or_vk = ov.get("start_device") == "vulkan" or any(
                    ov.get(k) is not None for k in ("tile_split", "k_split", "preempt_after_ms")
                )
                if not has_split_or_vk:
                    call_args = self._prepared_uma_args[idx]
                    op_scalars = ov.get("scalars")
                    if scalars or op_scalars:
                        scalar_overrides = self._resolve_op_scalar_overrides(op, scalars, op_scalars)
                        if scalar_overrides:
                            call_args = list(call_args)
                            for s_idx, s_val in scalar_overrides.items():
                                call_args[s_idx] = s_val
                    ex.calibrate(*call_args, use_uma=True, num_cpu_threads=eff_threads)

        rt_sig = self._runtime_config_signature()
        if self._native_pipeline_id is not None and self._native_rt_cfg_sig != rt_sig:
            self._destroy_native_pipeline()

        if self._native_pipeline_id is None:
            rt_cfg = {
                "vulkan_device_id": int(rt.vulkan_device_id),
                "sticky_enter_slowdown": float(rt.sticky_enter_slowdown),
                "sticky_exit_slowdown": float(rt.sticky_exit_slowdown),
                "sticky_enter_preemptions": int(rt.sticky_enter_preemptions),
                "min_sticky_ops": int(rt.min_sticky_ops),
                "sticky_cooldown_ms": float(rt.sticky_cooldown_ms),
                "max_sticky_cooldown_ms": float(rt.max_sticky_cooldown_ms),
                "recovery_confirm_probes": int(rt.recovery_confirm_probes),
                "ema_alpha": float(rt.ema_alpha),
                "gpu_degraded_threshold": float(rt.gpu_degraded_threshold),
                "gpu_recovery_threshold": float(rt.gpu_recovery_threshold),
                "gpu_cooldown_ms": float(rt.gpu_cooldown_ms),
                "max_gpu_cooldown_ms": float(rt.max_gpu_cooldown_ms),
                "gpu_ema_alpha": float(rt.gpu_ema_alpha),
                "min_gpu_ema_vk_ms": float(rt.min_gpu_ema_vk_ms),
                "enable_batch_gpu_ema": bool(rt.enable_batch_gpu_ema),
                "enable_gpu_recovery": bool(rt.enable_gpu_recovery),
                "gpu_fallback_mode": str(rt.gpu_fallback_mode),
                "max_vulkan_batch_expected_ms": rt.max_vulkan_batch_expected_ms,
                "batch_vulkan_ops": bool(rt.batch_vulkan_ops),
                "sticky_on_deadline": bool(rt.sticky_on_deadline),
                "sticky_enter_slow_ops": rt.sticky_enter_slow_ops,
            }
            ops_spec: list[dict[str, Any]] = []
            cost_cache: list[tuple[float, float, float, float, int] | None] = []
            for idx, op in enumerate(self._ops):
                ex = op.executor
                cached_args = self._prepared_uma_args[idx]
                bindings = self._prepared_op_bindings[idx]
                eff_threads = ex._resolve_active_threads(num_cpu_threads)
                model = ex.get_cost_model("uma", eff_threads)
                cpu_param_vals = [
                    (
                        _encode_scalar_i64(ps.dtype, cached_args[ps.idx])
                        if ps.is_scalar
                        else _u64_to_i64(bindings[ps.idx].cpu_tensor.data_ptr())
                    )
                    for ps in ex._param_specs
                ]
                vk_base_args = [
                    _normalize_vk_scalar(ps.dtype, cached_args[ps.idx]) if ps.is_scalar else bindings[ps.idx].vk_tensor
                    for ps in ex._param_specs
                ]
                mc_kloop = bool(ex.kloop_enabled and ex._multicore_enabled)
                rm_uma = ex._resume_meta_uma if mc_kloop else None
                cost_dict = None
                if model is not None:
                    cost_dict = {
                        "total_steps": int(model.total_steps),
                        "cpu_base_ms": float(model.cpu_base_ms),
                        "vk_fixed_ms": float(model.vk_fixed_ms),
                        "vk_full_ms": float(model.vk_full_ms),
                        "gpu_slowdown_ema": float(model.gpu_slowdown_ema),
                        "num_gpu_observations": int(model.num_gpu_observations),
                    }
                    cost_cache.append(
                        (
                            model.cpu_base_ms,
                            model.vk_fixed_ms,
                            model.vk_full_ms,
                            model.gpu_slowdown_ema,
                            model.num_gpu_observations,
                        )
                    )
                else:
                    cost_cache.append(None)

                ops_spec.append(
                    {
                        "name": op.name,
                        "cpu_call_argv_ptr": _u64_to_i64(ex._get_cpu_call_argv_ptr()),
                        "parallel_for_ptr": _u64_to_i64(ex._parallel_for_ptr),
                        "vk_fn": ex._get_vk_ffi_func() if ex.vulkan_device.exist else None,
                        "multicore_enabled": bool(ex._multicore_enabled),
                        "kloop_enabled": bool(ex.kloop_enabled),
                        "default_num_cpu_threads": int(ex.num_cpu_threads),
                        "total_tiles": int(ex.grid_info.total_tiles),
                        "total_steps": int(ex.total_steps),
                        "progress_stride": int(ex.progress_stride),
                        "num_k_steps": int(ex.reduction_info.num_k_steps) if ex.reduction_info is not None else 1,
                        "cpu_param_vals": cpu_param_vals,
                        "vk_base_args": vk_base_args,
                        "param_is_scalar": [1 if ps.is_scalar else 0 for ps in ex._param_specs],
                        "param_dtypes": [ps.dtype for ps in ex._param_specs],
                        "scalar_name_to_idx": {k: int(v) for k, v in ex._scalar_name_to_idx.items()},
                        "partial_cpu_addrs": (
                            [_u64_to_i64(p.cpu_tensor.data_ptr()) for p in ex._partial_states_uma] if ex.kloop_enabled else []
                        ),
                        "partial_vks": ([p.vk_tensor for p in ex._partial_states_uma] if ex.kloop_enabled else []),
                        "resume_meta_cpu_addr": _u64_to_i64(rm_uma.cpu_tensor.data_ptr()) if rm_uma is not None else 0,
                        "resume_meta_vk": rm_uma.vk_tensor if rm_uma is not None else None,
                        "default_policy": _policy_to_dict(op.policy) if op.policy is not None else None,
                        "cost_model": cost_dict,
                    }
                )
            self._native_pipeline_id = int(create_fn({"runtime_config": rt_cfg, "ops": ops_spec}))
            self._native_cost_cache = cost_cache
            self._native_rt_cfg_sig = rt_sig
        else:
            for idx, op in enumerate(self._ops):
                ex = op.executor
                eff_threads = ex._resolve_active_threads(num_cpu_threads)
                model = ex.get_cost_model("uma", eff_threads)
                if model is not None:
                    sig = (
                        model.cpu_base_ms,
                        model.vk_fixed_ms,
                        model.vk_full_ms,
                        model.gpu_slowdown_ema,
                        model.num_gpu_observations,
                    )
                    if self._native_cost_cache[idx] != sig:
                        update_fn(
                            self._native_pipeline_id,
                            idx,
                            float(model.cpu_base_ms),
                            float(model.vk_fixed_ms),
                            float(model.vk_full_ms),
                            float(model.gpu_slowdown_ema),
                            int(model.num_gpu_observations),
                        )
                        self._native_cost_cache[idx] = sig

        return self._native_pipeline_id

    def _run_native(
        self,
        *,
        pipeline_id: int,
        outputs: Sequence[str] | None,
        gpu_busy: bool,
        gpu_busy_flag: Any,
        num_cpu_threads: int | None,
        overlap_gpu: bool,
        policy: AdaptiveHandoffPolicy | None,
        op_overrides: dict[str, dict[str, Any]] | None,
        scalars: dict[str, Any] | None,
        profile: str | None,
        return_op_records: bool,
        t_total0: float,
    ) -> PipelineResult:
        _, _, run_fn, _ = _resolve_native_pipeline_fns()
        rt = self.runtime

        pipeline_profile, op_profiles, has_mixed_profiles = self._resolve_op_profiles(
            num_cpu_threads=num_cpu_threads,
            run_profile=profile,
            op_overrides=op_overrides,
        )
        touched_profiles: list[str] = [pipeline_profile]
        if has_mixed_profiles:
            seen_p = {pipeline_profile}
            for pname in op_profiles:
                if pname not in seen_p:
                    seen_p.add(pname)
                    touched_profiles.append(pname)

        serialized_overrides: dict[str, Any] | None = None
        if op_overrides:
            op_by_name = {op.name: op for op in self._ops}
            serialized_overrides = {}
            for op_name, ov in op_overrides.items():
                ov_copy = dict(ov)
                ov_copy.pop("profile", None)
                if not ov_copy:
                    continue
                if "policy" in ov_copy and ov_copy["policy"] is not None:
                    ov_copy["policy"] = _policy_to_dict(ov_copy["policy"])
                raw_scalars = ov.get("scalars")
                if raw_scalars:
                    op_obj = op_by_name[op_name]
                    norm_map: dict[str, Any] = {}
                    for k, v in raw_scalars.items():
                        s_name = op_obj.executor._param_specs[k].name if isinstance(k, int) else str(k)
                        norm_map[s_name] = v
                    ov_copy["scalars"] = norm_map
                serialized_overrides[op_name] = ov_copy
            if not serialized_overrides:
                serialized_overrides = None

        primary_ps = rt.get_profile_state(pipeline_profile)
        profiles_payload = {pname: _serialize_profile_state(rt.get_profile_state(pname)) for pname in touched_profiles}

        run_cfg = {
            "now_ts": float(rt._clock()),
            "default_profile": pipeline_profile,
            "profiles": profiles_payload,
            "op_profiles": op_profiles if has_mixed_profiles else None,
            "state": primary_ps.state,
            "gpu_state": primary_ps.gpu_state,
            "cpu_slowdown_ema": float(primary_ps.cpu_slowdown_ema),
            "gpu_slowdown_ema": float(primary_ps.gpu_slowdown_ema),
            "consecutive_preemptions": int(primary_ps.consecutive_preemptions),
            "consecutive_slow_ops": int(primary_ps.consecutive_slow_ops),
            "sticky_ops_done": int(primary_ps.sticky_ops_done),
            "sticky_enter_ts": float(primary_ps.sticky_enter_ts),
            "backoff_level": int(primary_ps.backoff_level),
            "healthy_probe_streak": int(primary_ps.healthy_probe_streak),
            "gpu_degraded_ts": float(primary_ps.gpu_degraded_ts),
            "gpu_backoff_level": int(primary_ps.gpu_backoff_level),
            "pending_vulkan_sync": bool(rt._pending_vulkan_sync),
            "total_ops_executed": int(primary_ps.total_ops_executed),
            "total_gpu_sticky_ops": int(primary_ps.total_gpu_sticky_ops),
            "total_preemptions": int(primary_ps.total_preemptions),
            "total_recoveries": int(primary_ps.total_recoveries),
            "total_gpu_degradations": int(primary_ps.total_gpu_degradations),
            "total_gpu_recoveries": int(primary_ps.total_gpu_recoveries),
            "total_gpu_probes": int(primary_ps.total_gpu_probes),
            "gpu_busy": bool(gpu_busy),
            "gpu_busy_flag_addr": _u64_to_i64(gpu_busy_flag.data_ptr()) if gpu_busy_flag is not None else 0,
            "num_cpu_threads": int(num_cpu_threads) if num_cpu_threads is not None else 0,
            "overlap_gpu": bool(overlap_gpu),
            "return_op_records": bool(return_op_records),
            "vk_batch_scale": float(self._vk_batch_scale),
            "cpu_batch_scale": float(self._cpu_batch_scale),
            "runtime_policy": _policy_to_dict(rt.policy),
            "call_policy": _policy_to_dict(policy) if policy is not None else None,
            "scalars": dict(scalars) if scalars else None,
            "op_overrides": serialized_overrides,
        }

        deg0 = sum(rt.get_profile_state(pname).total_gpu_degradations for pname in touched_profiles)
        rec0 = sum(rt.get_profile_state(pname).total_gpu_recoveries for pname in touched_profiles)
        prb0 = sum(rt.get_profile_state(pname).total_gpu_probes for pname in touched_profiles)
        native_res = run_fn(pipeline_id, run_cfg)

        rt._pending_vulkan_sync = bool(native_res["pending_vulkan_sync"])
        if "profiles" in native_res and native_res["profiles"] is not None:
            raw_profiles = native_res["profiles"]
            for pname in touched_profiles:
                if pname in raw_profiles:
                    _apply_serialized_profile_state(rt.get_profile_state(pname), raw_profiles[pname])
        else:
            _apply_serialized_profile_state(primary_ps, native_res)

        op_emas = native_res["op_gpu_emas"]
        op_obs = native_res["op_gpu_obs"]
        for idx, op in enumerate(self._ops):
            eff_threads = op.executor._resolve_active_threads(num_cpu_threads)
            model = op.executor.get_cost_model("uma", eff_threads)
            if model is not None:
                model.gpu_slowdown_ema = float(op_emas[idx])
                model.num_gpu_observations = int(op_obs[idx])
                self._native_cost_cache[idx] = (
                    model.cpu_base_ms,
                    model.vk_fixed_ms,
                    model.vk_full_ms,
                    model.gpu_slowdown_ema,
                    model.num_gpu_observations,
                )

        records: list[PipelineOpRecord] = []
        if return_op_records:
            raw_records = native_res["records"]
            for idx, (op, r) in enumerate(zip(self._ops, raw_records)):
                op_outputs = [self._uma_slots[out_name].cpu_tensor for out_name in op.outputs]
                h_res = HandoffResult(
                    outputs=op_outputs,
                    cpu_tiles=int(r["cpu_tiles"]),
                    gpu_tiles=int(r["gpu_tiles"]),
                    total_tiles=int(r["total_tiles"]),
                    preempted=bool(r["preempted"]),
                    cpu_ms=float(r["cpu_ms"]),
                    vk_upload_ms=0.0,
                    vk_kernel_ms=float(r["vk_kernel_ms"]),
                    vk_copyback_ms=0.0,
                    total_ms=float(r["total_ms"]),
                    completed_k=int(r["completed_k"]),
                    total_k_steps=int(r["total_k_steps"]),
                    zero_copy_uma=True,
                    trigger_reason=str(r["trigger_reason"]),
                    trigger_time_ms=float(r["trigger_time_ms"]),
                    observed_cpu_rate=float(r["observed_cpu_rate"]),
                    peak_slowdown=float(r["peak_slowdown"]),
                    est_cpu_rem_ms=float(r["est_cpu_rem_ms"]),
                    est_vk_rem_ms=float(r["est_vk_rem_ms"]),
                    monitor_polls=int(r["monitor_polls"]),
                    num_cpu_threads=int(r["num_cpu_threads"]),
                    partial_tiles_resumed=int(r["partial_tiles_resumed"]),
                    overlapped_gpu=bool(r["overlapped_gpu"]),
                    start_device=str(r["start_device"]),
                    deferred_vulkan_sync=bool(r["deferred_vulkan_sync"]),
                )
                records.append(
                    PipelineOpRecord(
                        name=str(r["name"]),
                        result=h_res,
                        runtime_state_before=str(r["state_before"]),
                        runtime_state_after=str(r["state_after"]),
                        start_device=str(r["start_device"]),
                        deferred_vulkan_sync=bool(r["deferred_vulkan_sync"]),
                        profile=str(r["profile"]) if "profile" in r else op_profiles[idx],
                    )
                )

        out_names = tuple(outputs) if outputs is not None else self._default_output_names()
        collected_outputs = {name: self._uma_slots[name].cpu_tensor for name in out_names}
        deg1 = sum(rt.get_profile_state(pname).total_gpu_degradations for pname in touched_profiles)
        rec1 = sum(rt.get_profile_state(pname).total_gpu_recoveries for pname in touched_profiles)
        prb1 = sum(rt.get_profile_state(pname).total_gpu_probes for pname in touched_profiles)
        return PipelineResult(
            outputs=collected_outputs,
            op_records=records,
            total_ms=(time.perf_counter() - t_total0) * 1000.0,
            vulkan_flush_ms=float(native_res["vulkan_flush_ms"]),
            num_cpu_only_ops=int(native_res["num_cpu_only_ops"]),
            num_preempted_ops=int(native_res["num_preempted_ops"]),
            num_gpu_sticky_ops=int(native_res["num_gpu_sticky_ops"]),
            num_cpu_probe_ops=int(native_res["num_cpu_probe_ops"]),
            final_runtime_state=primary_ps.state,
            cpu_slowdown_ema=primary_ps.cpu_slowdown_ema,
            gpu_slowdown_ema=primary_ps.gpu_slowdown_ema,
            final_gpu_state=primary_ps.gpu_state,
            num_gpu_degradations=deg1 - deg0,
            num_gpu_recoveries=rec1 - rec0,
            num_gpu_probes=prb1 - prb0,
            profile=pipeline_profile,
        )

    def run(
        self,
        inputs: dict[str, Any] | None = None,
        *,
        outputs: Sequence[str] | None = None,
        gpu_busy: bool = False,
        gpu_busy_flag: Any = None,
        num_cpu_threads: int | None = None,
        overlap_gpu: bool = True,
        policy: AdaptiveHandoffPolicy | None = None,
        op_overrides: dict[str, dict[str, Any]] | None = None,
        scalars: dict[str, Any] | None = None,
        profile: str | None = None,
        return_op_records: bool = True,
    ) -> PipelineResult:
        """Execute all pipeline operators in sequence and return CPU-coherent outputs."""
        if not self._ops:
            raise RuntimeError("Cannot run an empty HandoffPipeline")

        t_total0 = time.perf_counter()
        use_native = self._can_use_native_runner(policy, op_overrides)
        if use_native:
            if not self._uma_prepared:
                self.prepare_uma()
            pipeline_id = self._ensure_native_pipeline(
                num_cpu_threads,
                scalars=scalars,
                op_overrides=op_overrides,
            )
            if inputs:
                for name, src in inputs.items():
                    if name not in self._uma_slots:
                        raise KeyError(f"Unknown pipeline input {name!r}")
                    self._copy_if_needed(self._uma_slots[name].cpu_tensor, src)
            if self.runtime._pending_vulkan_sync:
                self.runtime.flush_vulkan(update_gpu_ema=not gpu_busy)
            return self._run_native(
                pipeline_id=pipeline_id,
                outputs=outputs,
                gpu_busy=gpu_busy,
                gpu_busy_flag=gpu_busy_flag,
                num_cpu_threads=num_cpu_threads,
                overlap_gpu=overlap_gpu,
                policy=policy,
                op_overrides=op_overrides,
                scalars=scalars,
                profile=profile,
                return_op_records=return_op_records,
                t_total0=t_total0,
            )

        if self.use_uma:
            if not self._uma_prepared:
                self.prepare_uma()
            cached_args = self._prepared_uma_args
            if inputs:
                for name, src in inputs.items():
                    if name not in self._uma_slots:
                        raise KeyError(f"Unknown pipeline input {name!r}")
                    self._copy_if_needed(self._uma_slots[name].cpu_tensor, src)
        else:
            if not self._staging_prepared:
                self.prepare_staging()
            cached_args = self._prepared_staging_args
            if inputs:
                for name, src in inputs.items():
                    if name not in self._cpu_slots:
                        raise KeyError(f"Unknown pipeline input {name!r}")
                    self._copy_if_needed(self._cpu_slots[name], src)

        overrides = op_overrides or {}
        pipeline_profile, op_profiles, has_mixed_profiles = self._resolve_op_profiles(
            num_cpu_threads=num_cpu_threads,
            run_profile=profile,
            op_overrides=overrides,
        )
        touched_profiles: list[str] = [pipeline_profile]
        if has_mixed_profiles:
            seen_p = {pipeline_profile}
            for pname in op_profiles:
                if pname not in seen_p:
                    seen_p.add(pname)
                    touched_profiles.append(pname)

        records: list[PipelineOpRecord] = []
        flush_ms = 0.0
        deg0 = sum(self.runtime.get_profile_state(pname).total_gpu_degradations for pname in touched_profiles)
        rec0 = sum(self.runtime.get_profile_state(pname).total_gpu_recoveries for pname in touched_profiles)
        prb0 = sum(self.runtime.get_profile_state(pname).total_gpu_probes for pname in touched_profiles)
        had_exception = False
        prev_vk_scale = self.runtime._active_vk_batch_scale
        prev_cpu_scale = self.runtime._active_cpu_batch_scale
        self.runtime._active_vk_batch_scale = self._vk_batch_scale
        self.runtime._active_cpu_batch_scale = self._cpu_batch_scale

        try:
            for idx, op in enumerate(self._ops):
                cur_gpu_busy = gpu_busy or (gpu_busy_flag is not None and int(gpu_busy_flag[0].item()) != 0)
                cur_prof = op_profiles[idx]
                next_prof = op_profiles[idx + 1] if idx + 1 < len(self._ops) else None
                if not overrides and not scalars:
                    defer_sync = self._should_defer_sync_for_op(
                        idx,
                        gpu_busy_now=cur_gpu_busy,
                        op_overrides=overrides,
                        num_cpu_threads=num_cpu_threads,
                        cur_profile=cur_prof,
                        next_profile=next_prof,
                    )
                    rec = self.runtime.run_op(
                        op.name,
                        op.executor,
                        *cached_args[idx],
                        use_uma=self.use_uma,
                        policy=policy if policy is not None else op.policy,
                        gpu_busy=gpu_busy,
                        gpu_busy_flag=gpu_busy_flag,
                        num_cpu_threads=num_cpu_threads,
                        overlap_gpu=overlap_gpu,
                        defer_vulkan_sync=defer_sync,
                        profile=cur_prof,
                    )
                else:
                    ov = dict(overrides.get(op.name, {})) if overrides else {}
                    ov.pop("profile", None)
                    op_policy = ov.pop("policy", policy if policy is not None else op.policy)
                    op_scalars = ov.pop("scalars", None)
                    defer_sync = ov.pop(
                        "defer_vulkan_sync",
                        self._should_defer_sync_for_op(
                            idx,
                            gpu_busy_now=cur_gpu_busy,
                            op_overrides=overrides,
                            num_cpu_threads=num_cpu_threads,
                            cur_profile=cur_prof,
                            next_profile=next_prof,
                        ),
                    )
                    call_args = cached_args[idx]
                    if scalars or op_scalars:
                        scalar_overrides = self._resolve_op_scalar_overrides(op, scalars, op_scalars)
                        if scalar_overrides:
                            call_args = list(call_args)
                            for s_idx, s_val in scalar_overrides.items():
                                call_args[s_idx] = s_val
                    rec = self.runtime.run_op(
                        op.name,
                        op.executor,
                        *call_args,
                        use_uma=self.use_uma,
                        policy=op_policy,
                        gpu_busy=gpu_busy,
                        gpu_busy_flag=gpu_busy_flag,
                        num_cpu_threads=num_cpu_threads,
                        overlap_gpu=overlap_gpu,
                        defer_vulkan_sync=defer_sync,
                        profile=cur_prof,
                        **ov,
                    )
                records.append(rec)
        except BaseException:
            had_exception = True
            raise
        finally:
            end_gpu_busy = gpu_busy or (gpu_busy_flag is not None and int(gpu_busy_flag[0].item()) != 0)
            flush_ms = self.runtime.flush_vulkan(update_gpu_ema=(not had_exception and not end_gpu_busy))
            self.runtime._active_vk_batch_scale = prev_vk_scale
            self.runtime._active_cpu_batch_scale = prev_cpu_scale

        out_names = tuple(outputs) if outputs is not None else self._default_output_names()
        collected_outputs: dict[str, Any] = {}
        for name in out_names:
            if self.use_uma:
                collected_outputs[name] = self._uma_slots[name].cpu_tensor
            else:
                collected_outputs[name] = self._cpu_slots[name]

        num_cpu_only = sum(1 for r in records if r.start_device == "cpu" and not r.result.preempted)
        num_preempted = sum(1 for r in records if r.start_device == "cpu" and r.result.preempted)
        num_sticky = sum(1 for r in records if r.start_device == "vulkan")
        num_probes = sum(1 for r in records if r.runtime_state_before == "cpu_probe")

        primary_ps = self.runtime.get_profile_state(pipeline_profile)
        deg1 = sum(self.runtime.get_profile_state(pname).total_gpu_degradations for pname in touched_profiles)
        rec1 = sum(self.runtime.get_profile_state(pname).total_gpu_recoveries for pname in touched_profiles)
        prb1 = sum(self.runtime.get_profile_state(pname).total_gpu_probes for pname in touched_profiles)

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return PipelineResult(
            outputs=collected_outputs,
            op_records=records if return_op_records else [],
            total_ms=total_ms,
            vulkan_flush_ms=flush_ms,
            num_cpu_only_ops=num_cpu_only,
            num_preempted_ops=num_preempted,
            num_gpu_sticky_ops=num_sticky,
            num_cpu_probe_ops=num_probes,
            final_runtime_state=primary_ps.state,
            cpu_slowdown_ema=primary_ps.cpu_slowdown_ema,
            gpu_slowdown_ema=primary_ps.gpu_slowdown_ema,
            final_gpu_state=primary_ps.gpu_state,
            num_gpu_degradations=deg1 - deg0,
            num_gpu_recoveries=rec1 - rec0,
            num_gpu_probes=prb1 - prb0,
            profile=pipeline_profile,
        )
