"""Cross-operator sticky/hysteresis handoff runtime and persistent UMA pipeline."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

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


@dataclass
class PipelineOpRecord:
    """Execution telemetry record for a single operator inside a pipeline or runtime."""

    name: str
    result: HandoffResult
    runtime_state_before: DevicePreference
    runtime_state_after: DevicePreference
    start_device: Literal["cpu", "vulkan"]
    deferred_vulkan_sync: bool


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


class HandoffRuntime:
    """Cross-operator adaptive runtime with Schmitt-trigger sticky hysteresis and recovery backoff."""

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
        batch_vulkan_ops: bool = True,
        sticky_on_deadline: bool = False,
        sticky_enter_slow_ops: int | None = None,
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
        if sticky_enter_slow_ops is not None and sticky_enter_slow_ops < 1:
            raise ValueError(f"sticky_enter_slow_ops must be >= 1 or None, got {sticky_enter_slow_ops}")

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
        self.batch_vulkan_ops = bool(batch_vulkan_ops)
        self.sticky_on_deadline = bool(sticky_on_deadline)
        self.sticky_enter_slow_ops: int | None = int(sticky_enter_slow_ops) if sticky_enter_slow_ops is not None else None
        self._clock: Callable[[], float] = clock if clock is not None else time.perf_counter

        self.state: DevicePreference = "cpu"
        self.cpu_slowdown_ema: float = 1.0
        self.gpu_slowdown_ema: float = 1.0
        self._consecutive_preemptions: int = 0
        self._consecutive_slow_ops: int = 0
        self._sticky_ops_done: int = 0
        self._sticky_enter_ts: float = 0.0
        self._backoff_level: int = 0
        self._healthy_probe_streak: int = 0
        self._pending_vulkan_sync: bool = False

        self._total_ops_executed: int = 0
        self._total_gpu_sticky_ops: int = 0
        self._total_preemptions: int = 0
        self._total_recoveries: int = 0

    def _effective_cooldown_ms(self) -> float:
        if self.sticky_cooldown_ms <= 0.0:
            return 0.0
        return min(self.max_sticky_cooldown_ms, self.sticky_cooldown_ms * (2**self._backoff_level))

    def flush_vulkan(self) -> float:
        """Flush any deferred Vulkan command buffer on the UMA stream so outputs are CPU-coherent."""
        if not self._pending_vulkan_sync:
            return 0.0
        t0 = time.perf_counter()
        sync_vulkan_uma(self.vulkan_device_id)
        self._pending_vulkan_sync = False
        return (time.perf_counter() - t0) * 1000.0

    def reset(self) -> None:
        """Flush pending GPU work and reset all health EMAs, hysteresis state, and counters."""
        self.flush_vulkan()
        self.state = "cpu"
        self.cpu_slowdown_ema = 1.0
        self.gpu_slowdown_ema = 1.0
        self._consecutive_preemptions = 0
        self._consecutive_slow_ops = 0
        self._sticky_ops_done = 0
        self._sticky_enter_ts = 0.0
        self._backoff_level = 0
        self._healthy_probe_streak = 0
        self._total_ops_executed = 0
        self._total_gpu_sticky_ops = 0
        self._total_preemptions = 0
        self._total_recoveries = 0

    def snapshot(self) -> RuntimeSnapshot:
        """Return an immutable snapshot of current runtime state and telemetry."""
        return RuntimeSnapshot(
            state=self.state,
            cpu_slowdown_ema=self.cpu_slowdown_ema,
            gpu_slowdown_ema=self.gpu_slowdown_ema,
            sticky_ops_done=self._sticky_ops_done,
            backoff_level=self._backoff_level,
            pending_vulkan_sync=self._pending_vulkan_sync,
            total_ops_executed=self._total_ops_executed,
            total_gpu_sticky_ops=self._total_gpu_sticky_ops,
            total_preemptions=self._total_preemptions,
            total_recoveries=self._total_recoveries,
        )

    def _cooldown_ready_for_probe(self, ops_done: int | None = None) -> bool:
        done = self._sticky_ops_done if ops_done is None else ops_done
        if done < self.min_sticky_ops:
            return False
        elapsed_ms = (self._clock() - self._sticky_enter_ts) * 1000.0
        return elapsed_ms >= self._effective_cooldown_ms()

    def _can_use_gpu(self, executor: PreemptiveTileHandoffExecutor, gpu_busy_now: bool) -> bool:
        return not gpu_busy_now and self.gpu_slowdown_ema < self.gpu_degraded_threshold and executor.vulkan_device.exist

    def _enter_gpu_sticky(self, *, increment_backoff: bool) -> None:
        self.state = "gpu_sticky"
        self._sticky_ops_done = 0
        self._healthy_probe_streak = 0
        self._consecutive_slow_ops = 0
        if increment_backoff:
            self._backoff_level += 1
        else:
            self._backoff_level = 0
        self._sticky_enter_ts = self._clock()

    def _should_keep_small_op_on_cpu(
        self,
        policy: AdaptiveHandoffPolicy,
        cost_model: HandoffCostModel | None,
        *,
        use_uma: bool,
        in_active_gpu_batch: bool,
    ) -> bool:
        if use_uma and self.batch_vulkan_ops and in_active_gpu_batch:
            return False
        if cost_model is None:
            return False
        eff_cpu_ms = cost_model.cpu_base_ms * max(1.0, self.cpu_slowdown_ema)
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
    ) -> tuple[Literal["cpu", "vulkan"], str | None]:
        """Preview the start device for ``executor`` without mutating runtime state."""
        eff_policy = policy if policy is not None else self.policy
        if not self._can_use_gpu(executor, gpu_busy):
            return "cpu", None
        if self.state == "gpu_sticky":
            if self._cooldown_ready_for_probe():
                return "cpu", None
            if self._should_keep_small_op_on_cpu(
                eff_policy,
                cost_model,
                use_uma=use_uma,
                in_active_gpu_batch=in_active_gpu_batch,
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
        **run_kwargs: Any,
    ) -> PipelineOpRecord:
        """Execute a single operator through the cross-op hysteresis runtime and update EMAs."""
        eff_policy = policy if policy is not None else self.policy
        exec_mode: ExecutionMode = "uma" if use_uma else ("prestaged" if use_prestaged else "ondemand")
        active_model = cost_model if cost_model is not None else executor.get_cost_model(exec_mode, num_cpu_threads)
        gpu_busy_now = gpu_busy or (gpu_busy_flag is not None and int(gpu_busy_flag[0].item()) != 0)

        has_manual_override = (
            any(run_kwargs.get(k) is not None for k in ("tile_split", "k_split", "preempt_after_ms", "start_device"))
            if run_kwargs
            else False
        )

        if not has_manual_override:
            if gpu_busy_now or self.gpu_slowdown_ema >= self.gpu_degraded_threshold:
                if self.state != "cpu":
                    self.state = "cpu"
                    self._sticky_ops_done = 0
                    self._healthy_probe_streak = 0
                    self._consecutive_slow_ops = 0
            elif self.state == "gpu_sticky" and self._cooldown_ready_for_probe():
                self.state = "cpu_probe"

        state_before = self.state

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
            )

        if start_dev == "cpu" and self._pending_vulkan_sync:
            self.flush_vulkan()

        if active_model is not None and eff_policy.enable_online_gpu_ema:
            active_model.gpu_slowdown_ema = max(0.5, min(10.0, self.gpu_slowdown_ema))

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
                update_gpu_ema=not (start_dev == "vulkan" and had_pending_batch),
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
                update_gpu_ema=not (start_dev == "vulkan" and had_pending_batch),
                **forward_kwargs,
            )

        if result.deferred_vulkan_sync:
            self._pending_vulkan_sync = True
        elif start_dev == "vulkan" or result.preempted:
            self._pending_vulkan_sync = False

        self._total_ops_executed += 1

        if start_dev == "vulkan":
            self._sticky_ops_done += 1
            self._total_gpu_sticky_ops += 1
            if not result.deferred_vulkan_sync and not had_pending_batch and active_model is not None and not gpu_busy_now:
                self.gpu_slowdown_ema = active_model.gpu_slowdown_ema
        else:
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
                self.cpu_slowdown_ema = max(
                    1.0,
                    min(20.0, self.ema_alpha * obs_cpu_slow + (1.0 - self.ema_alpha) * self.cpu_slowdown_ema),
                )

            if result.preempted and active_model is not None and not gpu_busy_now:
                self.gpu_slowdown_ema = active_model.gpu_slowdown_ema

            if preempted_for_congestion:
                self._total_preemptions += 1

            if state_before == "cpu_probe":
                if result.trigger_reason == "bypass_small_op" and self.sticky_enter_slow_ops is None:
                    pass
                elif (
                    preempted_for_congestion or small_op_stalled or (obs_cpu_slow is not None and obs_cpu_slow > self.sticky_exit_slowdown)
                ):
                    if self._can_use_gpu(executor, gpu_busy_now):
                        self._enter_gpu_sticky(increment_backoff=True)
                    else:
                        self._backoff_level += 1
                        self._sticky_ops_done = 0
                        self._healthy_probe_streak = 0
                        self._sticky_enter_ts = self._clock()
                        self.state = "cpu"
                else:
                    self._healthy_probe_streak += 1
                    needed_probes = (
                        max(self.recovery_confirm_probes, self.sticky_enter_slow_ops)
                        if (result.trigger_reason == "bypass_small_op" and self.sticky_enter_slow_ops is not None)
                        else self.recovery_confirm_probes
                    )
                    if self._healthy_probe_streak >= needed_probes:
                        self.state = "cpu"
                        self._backoff_level = 0
                        self._consecutive_preemptions = 0
                        self._consecutive_slow_ops = 0
                        self._sticky_ops_done = 0
                        self._healthy_probe_streak = 0
                        self._total_recoveries += 1
            elif state_before == "cpu":
                if preempted_for_congestion:
                    self._consecutive_preemptions += 1
                    self._consecutive_slow_ops = 0
                    if self._consecutive_preemptions >= self.sticky_enter_preemptions and self._can_use_gpu(executor, gpu_busy_now):
                        self._enter_gpu_sticky(increment_backoff=False)
                elif not result.preempted and (result.trigger_reason != "bypass_small_op" or self.sticky_enter_slow_ops is not None):
                    if result.trigger_reason != "bypass_small_op":
                        self._consecutive_preemptions = 0
                    if self.sticky_enter_slow_ops is not None and obs_cpu_slow is not None:
                        if obs_cpu_slow >= self.sticky_enter_slowdown:
                            self._consecutive_slow_ops += 1
                            if (
                                self._consecutive_slow_ops >= self.sticky_enter_slow_ops
                                and self.cpu_slowdown_ema >= self.sticky_enter_slowdown
                                and self._can_use_gpu(executor, gpu_busy_now)
                            ):
                                self._enter_gpu_sticky(increment_backoff=False)
                        else:
                            self._consecutive_slow_ops = 0

        return PipelineOpRecord(
            name=name,
            result=result,
            runtime_state_before=state_before,
            runtime_state_after=self.state,
            start_device=start_dev,
            deferred_vulkan_sync=result.deferred_vulkan_sync,
        )


class HandoffPipeline:
    """Multi-operator pipeline sharing persistent UMA buffers and a :class:`HandoffRuntime`."""

    def __init__(
        self,
        runtime: HandoffRuntime | None = None,
        *,
        use_uma: bool = True,
        vulkan_device_id: int = 0,
    ) -> None:
        self.runtime = runtime if runtime is not None else HandoffRuntime(vulkan_device_id=vulkan_device_id)
        self.use_uma = bool(use_uma)
        self.vulkan_device_id = int(vulkan_device_id)

        self._ops: list[PipelineOpSpec] = []
        self._op_names: set[str] = set()
        self._tensor_meta: dict[str, tuple[tuple[int, ...], str]] = {}
        self._aliases: dict[str, tuple[str, tuple[int, ...]]] = {}
        self._produced_order: list[str] = []
        self._produced_set: set[str] = set()
        self._consumed_roots: set[str] = set()

        self._uma_slots: dict[str, UMABufferPair] = {}
        self._cpu_slots: dict[str, Any] = {}
        self._prepared_uma_args: list[list[Any]] = []
        self._prepared_staging_args: list[list[Any]] = []
        self._uma_prepared: bool = False
        self._staging_prepared: bool = False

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
    ) -> HandoffPipeline:
        """Append an operator stage to the pipeline, binding named input and output slots."""
        if name in self._op_names:
            raise ValueError(f"Duplicate pipeline operator name: {name!r}")
        if executor.vulkan_device_id != self.vulkan_device_id:
            raise ValueError(f"Executor {name!r} targets vulkan:{executor.vulkan_device_id}, expected vulkan:{self.vulkan_device_id}")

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
            )
        )
        self._op_names.add(name)
        self._prepared_uma_args = []
        self._prepared_staging_args = []
        self._uma_prepared = False
        self._staging_prepared = False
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
        self._prepared_uma_args = []
        self._prepared_staging_args = []
        self._uma_prepared = False
        self._staging_prepared = False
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
        warmup_vulkan: bool = True,
    ) -> dict[str, UMABufferPair]:
        """Allocate persistent UMA slots once and bind them zero-copy across all ops."""
        if not self._ops:
            raise RuntimeError("Cannot prepare an empty HandoffPipeline")

        for name, (shape, dtype) in self._tensor_meta.items():
            if name in self._aliases:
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

        prepared_args: list[list[Any]] = []
        for op in self._ops:
            bindings = self._op_param_slots(op, self._uma_slots)
            op.executor.bind_uma(bindings, warmup_vulkan=warmup_vulkan)
            prepared_args.append(
                [bindings.get(ps.idx, ps.default_scalar) if ps.is_scalar else bindings[ps.idx] for ps in op.executor._param_specs]
            )

        if has_native_handoff_monitor():
            warmup_native_handoff_monitor()

        self._prepared_uma_args = prepared_args
        self._uma_prepared = True
        return dict(self._uma_slots)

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

    def calibrate(
        self,
        *,
        warmup: int = 1,
        runs: int = 2,
        num_cpu_threads: int | None = None,
        scalars: dict[str, Any] | None = None,
    ) -> dict[str, HandoffCostModel]:
        """Calibrate every operator in the pipeline on its bound persistent buffers."""
        if self.use_uma:
            if not self._uma_prepared:
                self.prepare_uma()
            cached_args = self._prepared_uma_args
        else:
            if not self._staging_prepared:
                self.prepare_staging()
            cached_args = self._prepared_staging_args

        models: dict[str, HandoffCostModel] = {}
        for idx, op in enumerate(self._ops):
            call_args = cached_args[idx]
            if scalars:
                scalar_overrides = self._resolve_op_scalar_overrides(op, scalars, None)
                if scalar_overrides:
                    call_args = list(call_args)
                    for s_idx, s_val in scalar_overrides.items():
                        call_args[s_idx] = s_val
            models[op.name] = op.executor.calibrate(
                *call_args,
                use_uma=self.use_uma,
                warmup=warmup,
                runs=runs,
                num_cpu_threads=num_cpu_threads,
            )
        return models

    def _default_output_names(self) -> tuple[str, ...]:
        terminal = [tname for tname in self._produced_order if self._resolve_root(tname) not in self._consumed_roots]
        if terminal:
            return tuple(terminal)
        return self._ops[-1].outputs

    def _should_defer_sync_for_op(
        self,
        idx: int,
        *,
        gpu_busy_now: bool,
        op_overrides: dict[str, dict[str, Any]],
    ) -> bool:
        if not (self.use_uma and self.runtime.batch_vulkan_ops):
            return False
        if idx + 1 >= len(self._ops):
            return False
        if gpu_busy_now or self.runtime.gpu_slowdown_ema >= self.runtime.gpu_degraded_threshold:
            return False
        if self.runtime.state != "gpu_sticky":
            return False
        next_op = self._ops[idx + 1]
        if not next_op.executor.vulkan_device.exist:
            return False
        next_ov = op_overrides.get(next_op.name, {})
        if any(next_ov.get(k) is not None for k in ("tile_split", "k_split", "preempt_after_ms", "start_device")):
            return False
        return not self.runtime._cooldown_ready_for_probe(ops_done=self.runtime._sticky_ops_done + 1)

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
    ) -> PipelineResult:
        """Execute all pipeline operators in sequence and return CPU-coherent outputs."""
        if not self._ops:
            raise RuntimeError("Cannot run an empty HandoffPipeline")

        t_total0 = time.perf_counter()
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
        gpu_busy_now = gpu_busy or (gpu_busy_flag is not None and int(gpu_busy_flag[0].item()) != 0)
        records: list[PipelineOpRecord] = []
        flush_ms = 0.0

        try:
            for idx, op in enumerate(self._ops):
                if not overrides and not scalars:
                    defer_sync = self._should_defer_sync_for_op(idx, gpu_busy_now=gpu_busy_now, op_overrides=overrides)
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
                    )
                else:
                    ov = dict(overrides.get(op.name, {})) if overrides else {}
                    op_policy = ov.pop("policy", policy if policy is not None else op.policy)
                    op_scalars = ov.pop("scalars", None)
                    defer_sync = ov.pop(
                        "defer_vulkan_sync",
                        self._should_defer_sync_for_op(idx, gpu_busy_now=gpu_busy_now, op_overrides=overrides),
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
                        **ov,
                    )
                records.append(rec)
        finally:
            flush_ms = self.runtime.flush_vulkan()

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

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return PipelineResult(
            outputs=collected_outputs,
            op_records=records,
            total_ms=total_ms,
            vulkan_flush_ms=flush_ms,
            num_cpu_only_ops=num_cpu_only,
            num_preempted_ops=num_preempted,
            num_gpu_sticky_ops=num_sticky,
            num_cpu_probe_ops=num_probes,
            final_runtime_state=self.runtime.state,
            cpu_slowdown_ema=self.runtime.cpu_slowdown_ema,
            gpu_slowdown_ema=self.runtime.gpu_slowdown_ema,
        )
