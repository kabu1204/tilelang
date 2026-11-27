"""Runtime executor and compilation entrypoint for preemptive CPU -> Vulkan handoff."""

from __future__ import annotations

import statistics
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import tilelang
from tilelang import tvm
from tilelang.engine.lower import extrac_params
from tilelang.engine.param import KernelParam
from tilelang.jit.kernel import JITKernel
from tvm import tirx

from .analysis import (
    KernelGridInfo,
    OutputTileSpec,
    ReductionLoopInfo,
    StateBufferSpec,
    TargetLike,
    _to_int_shape,
    inspect_kernel_grid,
    inspect_reduction_loop,
)
from .copyback import (
    copy_host_to_vulkan,
    copyback_output_tail,
    copyback_scattered_tiles,
    slab_elem_range,
)
from .scheduler import (
    AdaptiveHandoffPolicy,
    ExecutionMode,
    HandoffCostModel,
    HandoffMonitorHandle,
    MonitorTelemetry,
    get_cpu_hardware_info,
    get_handoff_parallel_for_ptr,
    has_native_handoff_monitor,
    has_native_handoff_pool,
    warmup_native_handoff_monitor,
)
from .transforms import (
    make_cpu_kloop_multicore_preemptible_prim_func,
    make_cpu_kloop_preemptible_prim_func,
    make_cpu_multicore_preemptible_prim_func,
    make_cpu_preemptible_prim_func,
    make_vulkan_kloop_multicore_prim_func,
    make_vulkan_kloop_offset_prim_func,
    make_vulkan_offset_prim_func,
)
from .uma import UMABufferPair, alloc_uma_tensor_pair, sync_vulkan_uma


@dataclass(frozen=True)
class _ParamSpec:
    idx: int
    name: str
    is_scalar: bool
    is_output: bool
    shape: tuple[int, ...]
    dtype: str
    default_scalar: Any


@dataclass
class _ControlScratchpad:
    flag: Any
    completed: Any
    next_tile: Any = None
    completed_k: Any = None
    progress: Any = None
    worker_state: Any = None


@dataclass
class HandoffResult:
    """Execution summary and outputs produced by :class:`PreemptiveTileHandoffExecutor`."""

    outputs: list[Any]
    cpu_tiles: int
    gpu_tiles: int
    total_tiles: int
    preempted: bool
    cpu_ms: float
    vk_upload_ms: float
    vk_kernel_ms: float
    vk_copyback_ms: float
    total_ms: float
    completed_k: int = 0
    total_k_steps: int = 1
    zero_copy_uma: bool = False
    trigger_reason: str = "none"
    trigger_time_ms: float = 0.0
    observed_cpu_rate: float = 0.0
    peak_slowdown: float = 1.0
    est_cpu_rem_ms: float = 0.0
    est_vk_rem_ms: float = 0.0
    monitor_polls: int = 0
    num_cpu_threads: int = 1
    partial_tiles_resumed: int = 0
    overlapped_gpu: bool = False
    start_device: Literal["cpu", "vulkan"] = "cpu"
    deferred_vulkan_sync: bool = False

    @property
    def output(self) -> Any:
        """Return the sole output tensor directly, or a tuple for multi-output kernels."""
        if len(self.outputs) == 1:
            return self.outputs[0]
        return tuple(self.outputs)


_NEXT_TILE_MASK = 0x3FFFFFFF


class PreemptiveTileHandoffExecutor:
    """Runtime orchestrator that starts on CPU and hands off remaining tiles (and K-steps) to Vulkan."""

    def __init__(
        self,
        orig_func: tirx.PrimFunc,
        grid_info: KernelGridInfo,
        cpu_kernel: JITKernel,
        vulkan_kernel: JITKernel,
        vulkan_device_id: int = 0,
        reduction_info: ReductionLoopInfo | None = None,
        kloop_enabled: bool = False,
        k_check_stride: int = 1,
        progress_stride: int = 1,
        num_cpu_threads: int = 1,
    ) -> None:
        self.orig_func = orig_func
        self.grid_info = grid_info
        self.cpu_kernel = cpu_kernel
        self.vulkan_kernel = vulkan_kernel
        self.vulkan_device_id = vulkan_device_id
        self.vulkan_device = tvm.vulkan(vulkan_device_id)
        self.reduction_info = reduction_info
        self.kloop_enabled = bool(kloop_enabled)
        if self.kloop_enabled and self.reduction_info is None:
            raise ValueError("kloop_enabled=True requires a non-None reduction_info")
        self.k_check_stride = max(1, int(k_check_stride))
        self.progress_stride = max(1, int(progress_stride))
        self.num_cpu_threads = max(1, int(num_cpu_threads))
        self._multicore_enabled = self.num_cpu_threads > 1
        self._parallel_for_ptr = get_handoff_parallel_for_ptr() if self._multicore_enabled else 0

        k_steps = self.reduction_info.num_k_steps if (self.kloop_enabled and self.reduction_info is not None) else 1
        self.total_steps = grid_info.total_tiles * k_steps

        self._orig_params: list[KernelParam] = extrac_params(orig_func)
        self._out_idx_set: set[int] = set(grid_info.out_indices)
        self._out_spec_by_idx: dict[int, OutputTileSpec] = {spec.param_idx: spec for spec in grid_info.output_specs}
        param_specs: list[_ParamSpec] = []
        for idx, kparam in enumerate(self._orig_params):
            pname = str(orig_func.params[idx].name)
            if kparam.is_scalar():
                dtype_str = str(kparam.dtype)
                param_specs.append(
                    _ParamSpec(
                        idx=idx,
                        name=pname,
                        is_scalar=True,
                        is_output=False,
                        shape=(),
                        dtype=dtype_str,
                        default_scalar=0.0 if "float" in dtype_str else 0,
                    )
                )
            else:
                buf = orig_func.buffer_map[orig_func.params[idx]]
                param_specs.append(
                    _ParamSpec(
                        idx=idx,
                        name=pname,
                        is_scalar=False,
                        is_output=idx in self._out_idx_set,
                        shape=_to_int_shape(buf.shape),
                        dtype=str(buf.dtype),
                        default_scalar=None,
                    )
                )
        self._param_specs: tuple[_ParamSpec, ...] = tuple(param_specs)
        self._in_buf_indices: tuple[int, ...] = tuple(ps.idx for ps in self._param_specs if not ps.is_scalar and not ps.is_output)
        self._scalar_name_to_idx: dict[str, int] = {ps.name: ps.idx for ps in self._param_specs if ps.is_scalar}
        self._n_total_params: int = len(self._param_specs)
        self._n_input_params: int = self._n_total_params - len(grid_info.out_indices)

        self._vk_tensors: dict[int, Any] = {}
        self._band_staging: dict[tuple[tuple[int, ...], str], Any] = {}
        self._prestaged: bool = False
        self._partial_states_cpu: list[Any] = []
        self._partial_states_vk: list[Any] = []
        self._resume_meta_cpu: Any = None
        self._resume_meta_vk: Any = None
        self._uma_pairs: dict[int, UMABufferPair] = {}
        self._uma_full_args: list[Any] | None = None
        self._partial_states_uma: list[UMABufferPair] = []
        self._resume_meta_uma: UMABufferPair | None = None
        self._uma_prepared: bool = False
        self._kloop_uma_ready: bool = False
        self._vulkan_warmed_up: bool = False
        self._vk_ffi_fn: Any = None
        self._cpu_call_argv_ptr: int | None = None
        self._cost_models: dict[tuple[ExecutionMode, int], HandoffCostModel] = {}
        self._control_scratchpad: _ControlScratchpad | None = None
        self._scratch_in_use: bool = False

    @property
    def _partial_acc_cpu(self) -> Any:
        return self._partial_states_cpu[0] if self._partial_states_cpu else None

    @property
    def _partial_acc_vk(self) -> Any:
        return self._partial_states_vk[0] if self._partial_states_vk else None

    @property
    def _partial_acc_uma(self) -> UMABufferPair | None:
        return self._partial_states_uma[0] if self._partial_states_uma else None

    def _state_specs(self) -> tuple[StateBufferSpec, ...]:
        if not self.kloop_enabled or self.reduction_info is None:
            return ()
        return self.reduction_info.state_buffers

    def _state_slot_shape(self, spec: StateBufferSpec) -> tuple[int, ...]:
        return (self.num_cpu_threads, *spec.shape) if self._multicore_enabled else spec.shape

    def _state_total_bytes(self, spec: StateBufferSpec) -> int:
        slots = self.num_cpu_threads if self._multicore_enabled else 1
        return slots * spec.nbytes

    def _validate_uma_pair(self, param_idx: int, pair: UMABufferPair) -> None:
        if not isinstance(pair, UMABufferPair):
            raise TypeError(f"Expected UMABufferPair at parameter index {param_idx}, got {type(pair)}")
        ps = self._param_specs[param_idx]
        if pair.shape != ps.shape or pair.dtype != ps.dtype:
            raise ValueError(
                f"UMABufferPair mismatch for parameter {param_idx} ({ps.name}): "
                f"expected shape={ps.shape}, dtype={ps.dtype}; got shape={pair.shape}, dtype={pair.dtype}"
            )
        if pair.device_id != self.vulkan_device_id:
            raise ValueError(
                f"UMABufferPair device_id mismatch for parameter {param_idx}: expected {self.vulkan_device_id}, got {pair.device_id}"
            )

    def _get_vk_ffi_func(self) -> Any:
        """Return and cache the raw C++ ``tvm.ffi.Function`` entry point for ``self.vulkan_kernel``."""
        if self._vk_ffi_fn is not None:
            return self._vk_ffi_fn
        adapter = getattr(self.vulkan_kernel, "adapter", None)
        if adapter is not None and hasattr(adapter, "_get_executable"):
            exe = adapter._get_executable()
            mod = exe.jit() if hasattr(exe, "jit") else exe
            fn = mod.get_function("main") if hasattr(mod, "get_function") else mod["main"]
        else:
            fn = self.vulkan_kernel
        self._vk_ffi_fn = fn
        return fn

    def _get_cpu_call_argv_ptr(self) -> int:
        """Return and cache the C symbol address of ``call_argv(const uint64_t*)`` for ``self.cpu_kernel``."""
        if self._cpu_call_argv_ptr is not None:
            return self._cpu_call_argv_ptr
        ptr = 0
        adapter = getattr(self.cpu_kernel, "adapter", None)
        lib = getattr(adapter, "lib", None) if adapter is not None else None
        if lib is not None and hasattr(lib, "call_argv"):
            import ctypes

            ptr = int(ctypes.cast(lib.call_argv, ctypes.c_void_p).value or 0)
        self._cpu_call_argv_ptr = ptr
        return ptr

    def _ensure_kloop_uma_buffers(self) -> None:
        if not self.kloop_enabled or self._kloop_uma_ready:
            return
        if not self._partial_states_uma:
            for spec in self._state_specs():
                self._partial_states_uma.append(
                    alloc_uma_tensor_pair(
                        self._state_slot_shape(spec),
                        spec.dtype,
                        device_id=self.vulkan_device_id,
                    )
                )
        if self._multicore_enabled and self._resume_meta_uma is None:
            self._resume_meta_uma = alloc_uma_tensor_pair(
                (self.num_cpu_threads, 3),
                "int32",
                device_id=self.vulkan_device_id,
            )
        self._kloop_uma_ready = True

    def _ensure_uma_buffers(self) -> None:
        """Allocate UMA shared buffer pairs once per kernel parameter layout without overwriting inputs."""
        for ps in self._param_specs:
            if ps.is_scalar:
                continue
            pair = self._uma_pairs.get(ps.idx)
            if pair is None or pair.shape != ps.shape or pair.dtype != ps.dtype:
                self._uma_pairs[ps.idx] = alloc_uma_tensor_pair(ps.shape, ps.dtype, device_id=self.vulkan_device_id)
        self._ensure_kloop_uma_buffers()

    def warmup_vulkan(self, *args: Any, use_uma: bool | None = None, force: bool = False) -> float:
        """Pre-compile the Vulkan compute pipeline via a 0-work guarded dispatch without touching outputs."""
        if self._vulkan_warmed_up and not force:
            return 0.0
        if not self.vulkan_device.exist:
            raise RuntimeError(f"Vulkan device {self.vulkan_device_id} is not available for warmup")

        target_uma = self._uma_prepared if use_uma is None else bool(use_uma)
        scalar_vals: dict[int, Any] = {}
        if args:
            call_args = self._prepare_uma_run_args(args)[0] if target_uma else self._unpack_call_args(args)[0]
            for ps in self._param_specs:
                if ps.is_scalar:
                    scalar_vals[ps.idx] = call_args[ps.idx]

        if target_uma:
            self._ensure_uma_buffers()
            vk_map = {idx: pair.vk_tensor for idx, pair in self._uma_pairs.items()}
            partial_vks = [pair.vk_tensor for pair in self._partial_states_uma]
            resume_vk = self._resume_meta_uma.vk_tensor if self._resume_meta_uma is not None else None
        else:
            self._ensure_vk_tensors(())
            self._ensure_partial_acc_staging()
            vk_map = self._vk_tensors
            partial_vks = list(self._partial_states_vk)
            resume_vk = self._resume_meta_vk

        vk_call_args = [scalar_vals.get(ps.idx, ps.default_scalar) if ps.is_scalar else vk_map[ps.idx] for ps in self._param_specs]

        total_tiles = self.grid_info.total_tiles
        t0 = time.perf_counter()
        self._invoke_vulkan_kernel(
            vk_call_args,
            partial_vks,
            resume_vk,
            cpu_tiles=total_tiles,
            tail_start=total_tiles,
            gpu_tiles=1,
            completed_k=0,
            num_resume=0,
        )

        if target_uma:
            sync_vulkan_uma(self.vulkan_device_id)
        else:
            self.vulkan_device.sync()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if has_native_handoff_monitor():
            warmup_native_handoff_monitor()
        self._vulkan_warmed_up = True
        return elapsed_ms

    def _resolve_active_threads(self, num_cpu_threads: int | None) -> int:
        if num_cpu_threads is None:
            return self.num_cpu_threads
        if isinstance(num_cpu_threads, bool) or not isinstance(num_cpu_threads, int):
            raise ValueError(f"num_cpu_threads must be int or None, got {num_cpu_threads!r}")
        if not self._multicore_enabled:
            if num_cpu_threads != 1:
                raise ValueError(
                    "Executor was compiled with num_cpu_threads=1; pass num_cpu_threads>1 to compile_preemptive_tile_handoff()"
                )
            return 1
        if num_cpu_threads < 1 or num_cpu_threads > self.num_cpu_threads:
            raise ValueError(f"num_cpu_threads must be in [1, {self.num_cpu_threads}], got {num_cpu_threads}")
        return num_cpu_threads

    def _unpack_call_args(self, args: tuple[Any, ...]) -> tuple[list[Any], list[Any]]:
        """Accept either full params ``(inputs + outputs)`` or input-only arguments."""
        import torch

        n_total = self._n_total_params
        n_inputs = self._n_input_params

        if len(args) == n_total:
            full_args = list(args)
        elif len(args) == n_inputs:
            full_args = [None] * n_total
            in_cursor = 0
            for ps in self._param_specs:
                if ps.is_output:
                    spec = self._out_spec_by_idx[ps.idx]
                    torch_dtype = getattr(torch, spec.dtype)
                    full_args[ps.idx] = torch.empty(spec.shape, dtype=torch_dtype, device="cpu")
                else:
                    full_args[ps.idx] = args[in_cursor]
                    in_cursor += 1
        else:
            raise ValueError(f"Expected {n_inputs} input args (or {n_total} full args including outputs), got {len(args)}")

        for ps in self._param_specs:
            if not ps.is_scalar:
                tensor = full_args[ps.idx]
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(f"Buffer argument at index {ps.idx} must be a torch.Tensor, got {type(tensor)}")
                if tensor.device.type != "cpu":
                    raise ValueError(f"Expected CPU torch.Tensor at argument index {ps.idx}, got device {tensor.device}")
                if not tensor.is_contiguous():
                    raise ValueError(f"Buffer argument at index {ps.idx} must be contiguous")

        outputs = [full_args[idx] for idx in self.grid_info.out_indices]
        return full_args, outputs

    @staticmethod
    def _validate_int32_flag(tensor: Any, name: str) -> None:
        import torch

        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32 or tensor.numel() < 1:
            raise ValueError(f"{name} must be a CPU torch.int32 Tensor with at least 1 element")
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError(f"{name} must be a contiguous CPU tensor")

    def _ensure_vk_tensors(self, full_args: Sequence[Any]) -> None:
        """Allocate persistent Vulkan ``TVMTensor`` buffers once per parameter layout."""
        for ps in self._param_specs:
            if ps.is_scalar:
                continue
            existing = self._vk_tensors.get(ps.idx)
            if existing is not None and tuple(existing.shape) == ps.shape and str(existing.dtype) == ps.dtype:
                continue
            self._vk_tensors[ps.idx] = tvm.runtime.empty(ps.shape, ps.dtype, self.vulkan_device)

    def _ensure_partial_acc_staging(self) -> None:
        """Allocate persistent host + Vulkan partial-accumulator (and resume-table) scratchpads."""
        import torch

        if not self.kloop_enabled:
            return
        specs = self._state_specs()
        if len(self._partial_states_cpu) != len(specs):
            self._partial_states_cpu = [
                torch.zeros(self._state_slot_shape(spec), dtype=getattr(torch, spec.dtype), device="cpu") for spec in specs
            ]
        if len(self._partial_states_vk) != len(specs):
            self._partial_states_vk = [tvm.runtime.empty(self._state_slot_shape(spec), spec.dtype, self.vulkan_device) for spec in specs]
        if self._multicore_enabled:
            if self._resume_meta_cpu is None:
                self._resume_meta_cpu = torch.zeros((self.num_cpu_threads, 3), dtype=torch.int32, device="cpu")
            if self._resume_meta_vk is None:
                self._resume_meta_vk = tvm.runtime.empty((self.num_cpu_threads, 3), "int32", self.vulkan_device)

    def _upload_partial_states_to_vulkan(self) -> None:
        """Copy all loop-carried partial state buffers from host staging into Vulkan."""
        for spec, cpu_buf, vk_buf in zip(self._state_specs(), self._partial_states_cpu, self._partial_states_vk):
            copy_host_to_vulkan(vk_buf, cpu_buf, nbytes=self._state_total_bytes(spec))

    def _upload_inputs_to_vulkan(self, full_args: Sequence[Any]) -> float:
        """Upload all non-output tensor arguments from host memory to Vulkan device buffers."""
        t0 = time.perf_counter()
        self._ensure_vk_tensors(full_args)
        self._ensure_partial_acc_staging()
        for idx in self._in_buf_indices:
            copy_host_to_vulkan(self._vk_tensors[idx], full_args[idx])
        self.vulkan_device.sync()
        return (time.perf_counter() - t0) * 1000.0

    def prestage(self, *args: Any, warmup_vulkan: bool = True) -> float:
        """Pre-allocate Vulkan buffers and upload input tensors ahead of preemptive handoff."""
        if not self.vulkan_device.exist:
            raise RuntimeError("Vulkan device is not available for prestaging")
        full_args, _ = self._unpack_call_args(args)
        upload_ms = self._upload_inputs_to_vulkan(full_args)
        self._prestaged = True
        if warmup_vulkan and not self._vulkan_warmed_up:
            self.warmup_vulkan(*full_args, use_uma=False)
        return upload_ms

    def bind_uma(
        self,
        bindings: dict[int, Any] | Sequence[Any],
        *,
        warmup_vulkan: bool = True,
    ) -> list[Any]:
        """Bind external ``UMABufferPair`` tensors by parameter index or positional order without copying."""
        if not self.vulkan_device.exist:
            raise RuntimeError(f"Vulkan device {self.vulkan_device_id} is not available for UMA binding")

        n_total = self._n_total_params
        n_inputs = self._n_input_params
        if isinstance(bindings, dict):
            items = list(bindings.items())
        elif len(bindings) == n_total:
            items = list(enumerate(bindings))
        elif len(bindings) == n_inputs:
            items = list(zip((ps.idx for ps in self._param_specs if not ps.is_output), bindings))
        else:
            raise ValueError(f"Expected dict, {n_inputs} input bindings, or {n_total} full bindings; got {len(bindings)}")

        scalar_vals: dict[int, Any] = {}
        for idx, val in items:
            if idx < 0 or idx >= n_total:
                raise ValueError(f"Parameter index {idx} out of range [0, {n_total})")
            ps = self._param_specs[idx]
            if ps.is_scalar:
                scalar_vals[idx] = val
            elif val is not None:
                self._validate_uma_pair(idx, val)
                self._uma_pairs[idx] = val

        self._ensure_uma_buffers()
        uma_full_args: list[Any] = [
            scalar_vals.get(ps.idx, ps.default_scalar) if ps.is_scalar else self._uma_pairs[ps.idx].cpu_tensor for ps in self._param_specs
        ]

        self._uma_full_args = uma_full_args
        self._uma_prepared = True
        if warmup_vulkan and not self._vulkan_warmed_up:
            self.warmup_vulkan(use_uma=True)
        return list(uma_full_args)

    def _normalize_uma_or_tensor_args(self, args: tuple[Any, ...]) -> tuple[list[Any], dict[int, UMABufferPair]]:
        """Unwrap ``UMABufferPair`` arguments and record zero-copy parameter bindings."""
        n_total = self._n_total_params
        n_inputs = self._n_input_params
        if len(args) == n_total:
            param_indices = list(range(n_total))
        elif len(args) == n_inputs:
            param_indices = [ps.idx for ps in self._param_specs if not ps.is_output]
        else:
            raise ValueError(f"Expected {n_inputs} input args (or {n_total} full args including outputs), got {len(args)}")

        raw_args: list[Any] = []
        bound_pairs: dict[int, UMABufferPair] = {}
        for idx, arg in zip(param_indices, args):
            if isinstance(arg, UMABufferPair):
                if self._param_specs[idx].is_scalar:
                    raise TypeError(f"Expected scalar argument at index {idx}, got UMABufferPair")
                self._validate_uma_pair(idx, arg)
                bound_pairs[idx] = arg
                raw_args.append(arg.cpu_tensor)
            else:
                raw_args.append(arg)
        return raw_args, bound_pairs

    def prepare_uma(self, *args: Any, warmup_vulkan: bool = True) -> list[Any]:
        """Allocate zero-copy Vulkan UMA shared buffers and populate input tensors.

        Returns the full list of CPU-mapped ``torch.Tensor`` (and scalar) arguments backed
        directly by shared physical memory so subsequent ``executor.run(*uma_args, use_uma=True)``
        calls run with zero upload or copyback DMA.
        """
        if not self.vulkan_device.exist:
            raise RuntimeError(f"Vulkan device {self.vulkan_device_id} is not available for UMA allocation")
        raw_args, bound_pairs = self._normalize_uma_or_tensor_args(args)
        for idx, pair in bound_pairs.items():
            self._uma_pairs[idx] = pair
        full_args, _ = self._unpack_call_args(tuple(raw_args))
        self._ensure_uma_buffers()
        uma_full_args: list[Any] = [None] * self._n_total_params

        for ps in self._param_specs:
            if ps.is_scalar:
                uma_full_args[ps.idx] = full_args[ps.idx]
                continue
            pair = self._uma_pairs[ps.idx]
            if not ps.is_output and pair.cpu_tensor.data_ptr() != full_args[ps.idx].data_ptr():
                pair.cpu_tensor.copy_(full_args[ps.idx])
            uma_full_args[ps.idx] = pair.cpu_tensor

        self._uma_full_args = uma_full_args
        self._uma_prepared = True
        if warmup_vulkan and not self._vulkan_warmed_up:
            self.warmup_vulkan(use_uma=True)
        return list(uma_full_args)

    def _get_band_staging(self, shape: tuple[int, int], torch_dtype: Any) -> Any:
        import torch

        key = (shape, str(torch_dtype))
        buf = self._band_staging.get(key)
        if buf is None:
            buf = torch.empty(shape, dtype=torch_dtype, device="cpu")
            self._band_staging[key] = buf
        return buf

    @staticmethod
    def _slab_elem_range(spec: OutputTileSpec, pid: int) -> tuple[int, int]:
        return slab_elem_range(spec, pid)

    def _copyback_output_tail(
        self,
        spec: OutputTileSpec,
        cpu_tensor: Any,
        vk_tensor: Any,
        k: int,
        total_tiles: int,
    ) -> None:
        """Copy only GPU-written regions ``[k, total_tiles)`` back to ``cpu_tensor``."""
        copyback_output_tail(
            spec=spec,
            cpu_tensor=cpu_tensor,
            vk_tensor=vk_tensor,
            k=k,
            total_tiles=total_tiles,
            get_band_staging=self._get_band_staging,
        )

    def _copyback_scattered_tiles(
        self,
        spec: OutputTileSpec,
        cpu_tensor: Any,
        vk_tensor: Any,
        resume_pids: Sequence[int],
        tail_start: int,
        total_tiles: int,
    ) -> None:
        """Copy scattered GPU-resumed tiles and contiguous tail back without clobbering CPU tiles."""
        copyback_scattered_tiles(
            spec=spec,
            cpu_tensor=cpu_tensor,
            vk_tensor=vk_tensor,
            resume_pids=resume_pids,
            tail_start=tail_start,
            total_tiles=total_tiles,
            get_band_staging=self._get_band_staging,
        )

    def _resolve_kloop_schedule(
        self,
        total_tiles: int,
        tile_split: int | None,
        k_split: int | None,
    ) -> tuple[int, int, int]:
        """Resolve ``(cpu_tile_end, k_split_tile, k_split_step)`` for K-loop handoff."""
        assert self.reduction_info is not None
        num_k = self.reduction_info.num_k_steps
        if k_split is None:
            return (total_tiles if tile_split is None else int(tile_split)), -1, num_k

        k_val = int(k_split)
        if k_val < 0 or k_val > num_k:
            raise ValueError(f"k_split must be in [0, {num_k}], got {k_split}")

        split_tile = 0 if tile_split is None else int(tile_split)
        if k_val == 0:
            return split_tile, -1, num_k
        if k_val == num_k:
            return min(total_tiles, split_tile + 1), -1, num_k
        if split_tile >= total_tiles:
            raise ValueError(f"k_split={k_val} requires tile_split < {total_tiles}, got tile_split={split_tile}")
        return split_tile + 1, split_tile, k_val

    def _prepare_uma_run_args(self, args: tuple[Any, ...]) -> tuple[list[Any], list[Any], list[tuple[int, Any]]]:
        """Resolve UMA full arguments; only external non-UMA output buffers trigger host copyback."""
        if not args:
            if not self._uma_prepared or self._uma_full_args is None:
                raise RuntimeError("use_uma=True with no positional args requires calling prepare_uma(...) first")
            full_args = list(self._uma_full_args)
            outputs = [full_args[idx] for idx in self.grid_info.out_indices]
            return full_args, outputs, []

        if len(args) == self._n_total_params:
            fast_args: list[Any] | None = [None] * self._n_total_params
            for ps in self._param_specs:
                arg = args[ps.idx]
                if ps.is_scalar:
                    fast_args[ps.idx] = arg
                    continue
                pair = self._uma_pairs.get(ps.idx)
                if isinstance(arg, UMABufferPair):
                    if arg is not pair:
                        if arg.shape != ps.shape or arg.dtype != ps.dtype or arg.device_id != self.vulkan_device_id:
                            self._validate_uma_pair(ps.idx, arg)
                        self._uma_pairs[ps.idx] = arg
                    fast_args[ps.idx] = arg.cpu_tensor
                elif self._uma_prepared and pair is not None and arg is pair.cpu_tensor:
                    fast_args[ps.idx] = arg
                else:
                    fast_args = None
                    break

            if fast_args is not None:
                if self.kloop_enabled and not self._kloop_uma_ready:
                    self._ensure_kloop_uma_buffers()
                self._uma_full_args = fast_args
                self._uma_prepared = True
                outputs = [fast_args[idx] for idx in self.grid_info.out_indices]
                return fast_args, outputs, []

        if not self.vulkan_device.exist:
            raise RuntimeError(f"Vulkan device {self.vulkan_device_id} is not available for UMA allocation")
        raw_args, bound_pairs = self._normalize_uma_or_tensor_args(args)
        for idx, pair in bound_pairs.items():
            self._uma_pairs[idx] = pair
        caller_args, caller_outputs = self._unpack_call_args(tuple(raw_args))
        self._ensure_uma_buffers()

        uma_full_args: list[Any] = [None] * self._n_total_params
        external_outputs: list[tuple[int, Any]] = []
        for ps in self._param_specs:
            if ps.is_scalar:
                uma_full_args[ps.idx] = caller_args[ps.idx]
                continue
            pair = self._uma_pairs[ps.idx]
            caller_tensor = caller_args[ps.idx]
            if ps.is_output:
                if caller_tensor.data_ptr() != pair.cpu_tensor.data_ptr():
                    external_outputs.append((ps.idx, caller_tensor))
            elif pair.cpu_tensor.data_ptr() != caller_tensor.data_ptr():
                pair.cpu_tensor.copy_(caller_tensor)
            uma_full_args[ps.idx] = pair.cpu_tensor

        self._uma_full_args = uma_full_args
        self._uma_prepared = True
        if not self._vulkan_warmed_up:
            self.warmup_vulkan(use_uma=True)
        outputs = caller_outputs if external_outputs else [uma_full_args[idx] for idx in self.grid_info.out_indices]
        return uma_full_args, outputs, external_outputs

    def _make_control_scratchpad(self) -> _ControlScratchpad:
        import torch

        return _ControlScratchpad(
            flag=torch.zeros((1,), dtype=torch.int32, device="cpu"),
            completed=torch.zeros((1,), dtype=torch.int32, device="cpu"),
            next_tile=torch.zeros((1,), dtype=torch.int32, device="cpu") if self._multicore_enabled else None,
            completed_k=(
                torch.zeros((1,), dtype=torch.int32, device="cpu") if (self.kloop_enabled and not self._multicore_enabled) else None
            ),
            progress=torch.zeros((1,), dtype=torch.int64, device="cpu") if self.kloop_enabled else None,
            worker_state=(
                torch.empty((self.num_cpu_threads, 2), dtype=torch.int32, device="cpu")
                if (self.kloop_enabled and self._multicore_enabled)
                else None
            ),
        )

    def _acquire_control_scratchpad(self, *, reset_flag: bool = True) -> tuple[_ControlScratchpad, bool]:
        """Acquire the cached per-executor CPU control scratchpad (or allocate on reentrant overlap)."""
        if self._scratch_in_use:
            ctrl = self._make_control_scratchpad()
            if ctrl.worker_state is not None:
                ctrl.worker_state[:, 0] = -1
                ctrl.worker_state[:, 1] = 0
            return ctrl, False

        if self._control_scratchpad is None:
            ctrl = self._make_control_scratchpad()
            if ctrl.worker_state is not None:
                ctrl.worker_state[:, 0] = -1
                ctrl.worker_state[:, 1] = 0
            self._control_scratchpad = ctrl
        else:
            ctrl = self._control_scratchpad
            if reset_flag:
                ctrl.flag.zero_()
            ctrl.completed.zero_()
            if ctrl.next_tile is not None:
                ctrl.next_tile.zero_()
            if ctrl.completed_k is not None:
                ctrl.completed_k.zero_()
            if ctrl.progress is not None:
                ctrl.progress.zero_()
            if ctrl.worker_state is not None:
                ctrl.worker_state[:, 0] = -1
                ctrl.worker_state[:, 1] = 0

        self._scratch_in_use = True
        return ctrl, True

    def _release_control_scratchpad(self, owns_scratch: bool) -> None:
        if owns_scratch:
            self._scratch_in_use = False

    def _invoke_cpu_kernel(
        self,
        full_args: Sequence[Any],
        partial_cpus: Sequence[Any],
        ctrl: _ControlScratchpad,
        flag_tensor: Any,
        cpu_tile_end: int,
        k_split_tile: int,
        k_split_step: int,
        active_threads: int,
    ) -> None:
        if self.kloop_enabled and self._multicore_enabled:
            self.cpu_kernel(
                *full_args,
                *partial_cpus,
                ctrl.worker_state,
                cpu_tile_end,
                k_split_tile,
                k_split_step,
                ctrl.next_tile,
                flag_tensor,
                ctrl.progress,
                0,
                active_threads,
                self._parallel_for_ptr,
            )
        elif self.kloop_enabled:
            self.cpu_kernel(
                *full_args,
                *partial_cpus,
                0,
                cpu_tile_end,
                k_split_tile,
                k_split_step,
                flag_tensor,
                ctrl.completed,
                ctrl.completed_k,
                ctrl.progress,
            )
        elif self._multicore_enabled:
            self.cpu_kernel(
                *full_args,
                cpu_tile_end,
                ctrl.next_tile,
                flag_tensor,
                ctrl.completed,
                0,
                active_threads,
                self._parallel_for_ptr,
            )
        else:
            self.cpu_kernel(*full_args, 0, cpu_tile_end, flag_tensor, ctrl.completed)

    def _run_cpu_slice(
        self,
        full_args: Sequence[Any],
        cpu_tile_end: int,
        k_split_tile: int,
        k_split_step: int,
        use_uma: bool,
        active_threads: int,
    ) -> float:
        partial_cpus: Sequence[Any] = ()
        if self.kloop_enabled:
            if use_uma:
                assert len(self._partial_states_uma) == len(self._state_specs())
                partial_cpus = [pair.cpu_tensor for pair in self._partial_states_uma]
            else:
                self._ensure_partial_acc_staging()
                partial_cpus = self._partial_states_cpu

        ctrl, owns_scratch = self._acquire_control_scratchpad(reset_flag=True)
        try:
            t0 = time.perf_counter()
            self._invoke_cpu_kernel(
                full_args=full_args,
                partial_cpus=partial_cpus,
                ctrl=ctrl,
                flag_tensor=ctrl.flag,
                cpu_tile_end=cpu_tile_end,
                k_split_tile=k_split_tile,
                k_split_step=k_split_step,
                active_threads=active_threads,
            )
            return (time.perf_counter() - t0) * 1000.0
        finally:
            self._release_control_scratchpad(owns_scratch)

    def _invoke_vulkan_kernel(
        self,
        vk_call_args: Sequence[Any],
        partial_vks: Sequence[Any],
        resume_vk: Any,
        *,
        cpu_tiles: int,
        tail_start: int,
        gpu_tiles: int,
        completed_k: int,
        num_resume: int,
    ) -> None:
        fn = self._get_vk_ffi_func()
        if self.kloop_enabled and self._multicore_enabled:
            fn(*vk_call_args, *partial_vks, resume_vk, num_resume, tail_start, gpu_tiles)
        elif self.kloop_enabled:
            fn(*vk_call_args, *partial_vks, cpu_tiles, gpu_tiles, completed_k)
        else:
            fn(*vk_call_args, cpu_tiles, gpu_tiles)

    def _dispatch_vulkan_continuation(
        self,
        full_args: Sequence[Any],
        *,
        interrupted: Sequence[tuple[int, int, int]],
        tail_start: int,
        cpu_tiles: int,
        completed_k: int,
        partial_tiles_resumed: int,
        mode: ExecutionMode,
        defer_sync: bool = False,
        inputs_already_uploaded: bool = False,
        pre_upload_ms: float = 0.0,
    ) -> tuple[float, float, float, bool]:
        """Dispatch Vulkan continuation work and return ``(up_ms, kern_ms, cb_ms, deferred)``."""
        total_tiles = self.grid_info.total_tiles
        mc_kloop = self._multicore_enabled and self.kloop_enabled
        num_resume = len(interrupted)
        gpu_tiles = (num_resume + max(0, total_tiles - tail_start)) if mc_kloop else max(0, total_tiles - cpu_tiles)
        if gpu_tiles <= 0:
            return 0.0, 0.0, 0.0, False

        if mode == "uma":
            partial_vks = [pair.vk_tensor for pair in self._partial_states_uma]
            vk_call_args = [full_args[ps.idx] if ps.is_scalar else self._uma_pairs[ps.idx].vk_tensor for ps in self._param_specs]
            resume_vk = self._resume_meta_uma.vk_tensor if mc_kloop else None
            t_vk0 = time.perf_counter()
            if mc_kloop:
                assert len(partial_vks) == len(self._state_specs()) and self._resume_meta_uma is not None
                for row_idx, (pid, k_val, slot_id) in enumerate(interrupted):
                    self._resume_meta_uma.cpu_tensor[row_idx, 0] = pid
                    self._resume_meta_uma.cpu_tensor[row_idx, 1] = k_val
                    self._resume_meta_uma.cpu_tensor[row_idx, 2] = slot_id
            elif self.kloop_enabled:
                assert len(partial_vks) == len(self._state_specs())

            self._invoke_vulkan_kernel(
                vk_call_args,
                partial_vks,
                resume_vk,
                cpu_tiles=cpu_tiles,
                tail_start=tail_start,
                gpu_tiles=gpu_tiles,
                completed_k=completed_k,
                num_resume=num_resume,
            )
            if not defer_sync:
                sync_vulkan_uma(self.vulkan_device_id)
            vk_kernel_ms = (time.perf_counter() - t_vk0) * 1000.0
            self._vulkan_warmed_up = True
            return 0.0, vk_kernel_ms, 0.0, bool(defer_sync)

        vk_upload_ms = 0.0
        if inputs_already_uploaded:
            vk_upload_ms = pre_upload_ms
            self._ensure_vk_tensors(full_args)
            self._ensure_partial_acc_staging()
        elif mode == "ondemand":
            vk_upload_ms = self._upload_inputs_to_vulkan(full_args)
        else:
            self._ensure_vk_tensors(full_args)
            self._ensure_partial_acc_staging()

        if mc_kloop and num_resume > 0:
            t_up0 = time.perf_counter()
            for row_idx, (pid, k_val, slot_id) in enumerate(interrupted):
                self._resume_meta_cpu[row_idx, 0] = pid
                self._resume_meta_cpu[row_idx, 1] = k_val
                self._resume_meta_cpu[row_idx, 2] = slot_id
            copy_host_to_vulkan(
                self._resume_meta_vk,
                self._resume_meta_cpu,
                nbytes=int(self._resume_meta_cpu.numel() * 4),
            )
            if partial_tiles_resumed > 0:
                self._upload_partial_states_to_vulkan()
            self.vulkan_device.sync()
            vk_upload_ms += (time.perf_counter() - t_up0) * 1000.0
        elif self.kloop_enabled and not mc_kloop and completed_k > 0:
            t_up0 = time.perf_counter()
            self._upload_partial_states_to_vulkan()
            self.vulkan_device.sync()
            vk_upload_ms += (time.perf_counter() - t_up0) * 1000.0

        partial_vks = list(self._partial_states_vk)
        vk_call_args = [full_args[ps.idx] if ps.is_scalar else self._vk_tensors[ps.idx] for ps in self._param_specs]
        resume_vk = self._resume_meta_vk if mc_kloop else None

        t_vk0 = time.perf_counter()
        self._invoke_vulkan_kernel(
            vk_call_args,
            partial_vks,
            resume_vk,
            cpu_tiles=cpu_tiles,
            tail_start=tail_start,
            gpu_tiles=gpu_tiles,
            completed_k=completed_k,
            num_resume=num_resume,
        )
        self.vulkan_device.sync()
        vk_kernel_ms = (time.perf_counter() - t_vk0) * 1000.0
        self._vulkan_warmed_up = True

        resume_pids = [pid for pid, _, _ in interrupted]
        t_cb0 = time.perf_counter()
        for spec in self.grid_info.output_specs:
            if mc_kloop:
                copyback_scattered_tiles(
                    spec=spec,
                    cpu_tensor=full_args[spec.param_idx],
                    vk_tensor=self._vk_tensors[spec.param_idx],
                    resume_pids=resume_pids,
                    tail_start=tail_start,
                    total_tiles=total_tiles,
                    get_band_staging=self._get_band_staging,
                )
            else:
                copyback_output_tail(
                    spec=spec,
                    cpu_tensor=full_args[spec.param_idx],
                    vk_tensor=self._vk_tensors[spec.param_idx],
                    k=cpu_tiles,
                    total_tiles=total_tiles,
                    get_band_staging=self._get_band_staging,
                )
        self.vulkan_device.sync()
        vk_copyback_ms = (time.perf_counter() - t_cb0) * 1000.0
        return vk_upload_ms, vk_kernel_ms, vk_copyback_ms, False

    def _dispatch_vulkan_slice(
        self,
        full_args: Sequence[Any],
        cpu_tiles: int,
        completed_k: int,
        mode: ExecutionMode,
        *,
        defer_sync: bool = False,
    ) -> tuple[float, float, float, bool]:
        """Dispatch Vulkan slice ``[cpu_tiles, total_tiles)`` and return ``(up_ms, kern_ms, cb_ms, deferred)``."""
        total_tiles = self.grid_info.total_tiles
        mc_kloop = self._multicore_enabled and self.kloop_enabled
        num_resume = 1 if (mc_kloop and completed_k > 0) else 0
        tail_start = total_tiles if num_resume > 0 else cpu_tiles
        interrupted = [(cpu_tiles, completed_k, 0)] if num_resume > 0 else []
        return self._dispatch_vulkan_continuation(
            full_args,
            interrupted=interrupted,
            tail_start=tail_start,
            cpu_tiles=cpu_tiles,
            completed_k=completed_k,
            partial_tiles_resumed=num_resume,
            mode=mode,
            defer_sync=defer_sync,
        )

    def _run_vk_slice(
        self,
        full_args: Sequence[Any],
        cpu_tiles: int,
        completed_k: int,
        mode: ExecutionMode,
    ) -> float:
        up_ms, kern_ms, cb_ms, _ = self._dispatch_vulkan_slice(full_args, cpu_tiles, completed_k, mode, defer_sync=False)
        return up_ms + kern_ms + cb_ms

    def calibrate(
        self,
        *args: Any,
        use_uma: bool = False,
        use_prestaged: bool = False,
        warmup: int = 2,
        runs: int = 3,
        cpu_sample_tiles: int | None = None,
        cpu_sample_k: int | None = None,
        num_cpu_threads: int | None = None,
    ) -> HandoffCostModel:
        """Calibrate healthy CPU throughput and Vulkan fixed/variable latencies."""
        if use_uma and use_prestaged:
            raise ValueError("use_uma and use_prestaged are mutually exclusive")
        if not self.vulkan_device.exist:
            raise RuntimeError(f"Vulkan device {self.vulkan_device_id} is not available for calibration")

        active_threads = self._resolve_active_threads(num_cpu_threads)
        mode: ExecutionMode = "uma" if use_uma else ("prestaged" if use_prestaged else "ondemand")
        if use_uma:
            call_args, _, _ = self._prepare_uma_run_args(args)
        else:
            if not args:
                raise ValueError("calibrate() requires tensor arguments when use_uma=False")
            call_args, _ = self._unpack_call_args(args)
            if use_prestaged:
                self.prestage(*call_args)

        total_tiles = self.grid_info.total_tiles
        num_k = self.reduction_info.num_k_steps if (self.kloop_enabled and self.reduction_info is not None) else 1
        total_steps = self.total_steps

        if cpu_sample_k is not None:
            if not self.kloop_enabled:
                raise ValueError("cpu_sample_k requires enable_kloop_handoff=True")
            ts = 0 if cpu_sample_tiles is None else min(total_tiles - 1, max(0, int(cpu_sample_tiles)))
            ks = min(num_k, max(1, int(cpu_sample_k)))
            cpu_end, k_tile, k_step = self._resolve_kloop_schedule(total_tiles, ts, ks)
            sample_steps = ts * num_k + ks
        elif cpu_sample_tiles is not None:
            ts = min(total_tiles, max(1, int(cpu_sample_tiles)))
            cpu_end, k_tile, k_step = (ts, -1, num_k)
            sample_steps = ts * num_k
        elif total_tiles > 32:
            if active_threads > 1:
                base_ts = max(active_threads * 4, total_tiles // 16)
                ts = min(total_tiles, ((base_ts + active_threads - 1) // active_threads) * active_threads)
            else:
                ts = min(total_tiles, max(8, total_tiles // 16))
            cpu_end, k_tile, k_step = (ts, -1, num_k)
            sample_steps = ts * num_k
        elif self.kloop_enabled and total_steps > 1024 and num_k > 256:
            n_cal_tiles = min(total_tiles, active_threads) if self._multicore_enabled else 1
            ks = min(num_k, max(256, num_k // 4))
            if self._multicore_enabled:
                cpu_end, k_tile, k_step = (n_cal_tiles, -2, ks)
            else:
                cpu_end, k_tile, k_step = self._resolve_kloop_schedule(total_tiles, 0, ks)
            sample_steps = n_cal_tiles * ks
        else:
            cpu_end, k_tile, k_step = (total_tiles, -1, num_k)
            sample_steps = total_steps

        n_warmup = max(0, int(warmup))
        n_runs = max(1, int(runs))

        min_tile = max(0, total_tiles - 1)
        min_k = (num_k - 1) if (self.kloop_enabled and num_k > 1) else 0
        min_frac = (1.0 / float(total_steps)) if (self.kloop_enabled and num_k > 1) else (1.0 / float(total_tiles))

        # Calibrate Vulkan first and CPU second so CPU DVFS and UMA cache residency
        # are already warmed up for the caller's subsequent CPU execution.
        for _ in range(n_warmup):
            self._run_vk_slice(call_args, 0, 0, mode)
        vk_full_samples = [self._run_vk_slice(call_args, 0, 0, mode) for _ in range(n_runs)]
        vk_total_full = statistics.median(vk_full_samples)

        if mode == "uma" and vk_total_full < 50.0:
            batch_count = 16 if vk_total_full < 0.5 else (8 if vk_total_full < 2.0 else (4 if vk_total_full < 10.0 else 2))
            vk_call_args = [call_args[ps.idx] if ps.is_scalar else self._uma_pairs[ps.idx].vk_tensor for ps in self._param_specs]
            partial_vks = [pair.vk_tensor for pair in self._partial_states_uma]
            mc_kloop = self._multicore_enabled and self.kloop_enabled
            resume_vk = self._resume_meta_uma.vk_tensor if mc_kloop else None

            def _run_vk_batched(count: int) -> float:
                t0 = time.perf_counter()
                for _ in range(count):
                    self._invoke_vulkan_kernel(
                        vk_call_args,
                        partial_vks,
                        resume_vk,
                        cpu_tiles=0,
                        tail_start=0,
                        gpu_tiles=total_tiles,
                        completed_k=0,
                        num_resume=0,
                    )
                sync_vulkan_uma(self.vulkan_device_id)
                return (time.perf_counter() - t0) * 1000.0

            if n_warmup > 0:
                _run_vk_batched(batch_count)
            t_single = statistics.median(_run_vk_batched(1) for _ in range(n_runs))
            t_batch = statistics.median(_run_vk_batched(batch_count) for _ in range(n_runs))
            vk_var = (
                max(0.002, (t_batch - t_single) / float(batch_count - 1))
                if t_batch > t_single
                else max(0.002, t_batch / float(batch_count))
            )
            vk_fixed = max(0.0, vk_total_full - vk_var)
        elif min_frac < 0.99:
            for _ in range(n_warmup):
                self._run_vk_slice(call_args, min_tile, min_k, mode)
            vk_min_samples = [self._run_vk_slice(call_args, min_tile, min_k, mode) for _ in range(n_runs)]
            vk_total_min = statistics.median(vk_min_samples)
            vk_var = max(0.05, (vk_total_full - vk_total_min) / max(1e-6, 1.0 - min_frac))
            vk_fixed = max(0.0, vk_total_full - vk_var)
        else:
            vk_fixed = min(0.5, vk_total_full * 0.25)
            vk_var = max(0.0, vk_total_full - vk_fixed)

        for _ in range(n_warmup):
            self._run_cpu_slice(call_args, cpu_end, k_tile, k_step, use_uma=use_uma, active_threads=active_threads)
        cpu_samples = [
            self._run_cpu_slice(call_args, cpu_end, k_tile, k_step, use_uma=use_uma, active_threads=active_threads) for _ in range(n_runs)
        ]
        cpu_base_ms = statistics.median(cpu_samples) * (float(total_steps) / float(max(1, sample_steps)))

        model = HandoffCostModel(
            total_steps=total_steps,
            cpu_base_ms=cpu_base_ms,
            vk_fixed_ms=vk_fixed,
            vk_full_ms=vk_var,
            mode=mode,
        )
        self._cost_models[(mode, active_threads)] = model
        return model

    def get_cost_model(self, mode: ExecutionMode = "uma", num_cpu_threads: int | None = None) -> HandoffCostModel | None:
        """Return cached cost model for ``(mode, num_cpu_threads)``, or ``None`` if not calibrated yet."""
        active_threads = self._resolve_active_threads(num_cpu_threads)
        return self._cost_models.get((mode, active_threads))

    def _collect_staging_upload_spec(
        self,
        full_args: Sequence[Any],
    ) -> tuple[list[Any], list[int], list[int]]:
        upload_vk_tensors: list[Any] = []
        upload_host_addrs: list[int] = []
        upload_nbytes: list[int] = []
        for idx in self._in_buf_indices:
            t = full_args[idx]
            upload_vk_tensors.append(self._vk_tensors[idx])
            upload_host_addrs.append(int(t.data_ptr()))
            upload_nbytes.append(int(t.numel() * t.element_size()))
        return upload_vk_tensors, upload_host_addrs, upload_nbytes

    def _build_native_overlap_config(
        self,
        full_args: Sequence[Any],
        next_tile_tensor: Any,
        cpu_tile_end: int,
        use_uma: bool,
        use_prestaged: bool,
        overlap_gpu: bool,
    ) -> tuple[dict[str, Any] | None, tuple[Any, ...]]:
        """Build zero-GIL C++ monitor overlap metadata and strong keepalive refs."""
        if next_tile_tensor is None or not self._multicore_enabled:
            return None, ()

        total_tiles = self.grid_info.total_tiles
        cfg: dict[str, Any] = {
            "mode": "none",
            "next_tile_addr": int(next_tile_tensor.data_ptr()),
            "cpu_tile_end": int(cpu_tile_end),
            "total_tiles": int(total_tiles),
            "vulkan_device_id": int(self.vulkan_device_id),
        }
        keepalive: list[Any] = [next_tile_tensor, *full_args]

        if not overlap_gpu or not self.vulkan_device.exist:
            return cfg, tuple(keepalive)

        if not self.kloop_enabled:
            if not self._vulkan_warmed_up:
                self.warmup_vulkan(*full_args, use_uma=use_uma)
            if use_uma:
                vk_base_args = [full_args[ps.idx] if ps.is_scalar else self._uma_pairs[ps.idx].vk_tensor for ps in self._param_specs]
                cfg["mode"] = "outer_uma"
                cfg["vk_fn"] = self._get_vk_ffi_func()
                cfg["vk_base_args"] = vk_base_args
                keepalive.extend(self._uma_pairs.values())
                keepalive.extend(vk_base_args)
            else:
                self._ensure_vk_tensors(full_args)
                vk_base_args = [full_args[ps.idx] if ps.is_scalar else self._vk_tensors[ps.idx] for ps in self._param_specs]
                cfg["mode"] = "outer_staging"
                cfg["vk_fn"] = self._get_vk_ffi_func()
                cfg["vk_base_args"] = vk_base_args
                keepalive.extend(self._vk_tensors.values())
                keepalive.extend(vk_base_args)
                if not use_prestaged:
                    upload_vk_tensors, upload_host_addrs, upload_nbytes = self._collect_staging_upload_spec(full_args)
                    cfg["upload_vk_tensors"] = upload_vk_tensors
                    cfg["upload_host_addrs"] = upload_host_addrs
                    cfg["upload_nbytes"] = upload_nbytes
            return cfg, tuple(keepalive)

        # Multi-core K-loop mode: Staging pre-uploads inputs immediately in C++
        # concurrently with CPU checkpoint drain.
        if not use_uma and not use_prestaged:
            self._ensure_vk_tensors(full_args)
            self._ensure_partial_acc_staging()
            upload_vk_tensors, upload_host_addrs, upload_nbytes = self._collect_staging_upload_spec(full_args)
            cfg["mode"] = "kloop_staging_upload"
            cfg["upload_vk_tensors"] = upload_vk_tensors
            cfg["upload_host_addrs"] = upload_host_addrs
            cfg["upload_nbytes"] = upload_nbytes
            keepalive.extend(self._vk_tensors.values())
            keepalive.extend(upload_vk_tensors)

        return cfg, tuple(keepalive)

    def run(
        self,
        *args: Any,
        tile_split: int | None = None,
        k_split: int | None = None,
        preempt_after_ms: float | None = None,
        preempt_flag: Any = None,
        use_prestaged: bool = False,
        use_uma: bool = False,
        policy: AdaptiveHandoffPolicy | None = None,
        cost_model: HandoffCostModel | None = None,
        gpu_busy: bool = False,
        gpu_busy_flag: Any = None,
        use_native_timer: bool = True,
        num_cpu_threads: int | None = None,
        overlap_gpu: bool = True,
        start_device: Literal["cpu", "vulkan"] = "cpu",
        defer_sync: bool = False,
        trigger_reason_override: str | None = None,
        update_gpu_ema: bool = True,
        gpu_quarantined: bool = False,
        monitor_gpu_ema_override: float | None = None,
    ) -> HandoffResult:
        """Execute tiles ``[0, ...)`` on CPU until preempted or split, or directly on Vulkan."""
        t_total0 = time.perf_counter()
        total_tiles = self.grid_info.total_tiles
        active_threads = self._resolve_active_threads(num_cpu_threads)

        if start_device not in ("cpu", "vulkan"):
            raise ValueError(f"start_device must be 'cpu' or 'vulkan', got {start_device!r}")
        if use_uma and use_prestaged:
            raise ValueError("use_uma and use_prestaged are mutually exclusive")
        if preempt_after_ms is not None and policy is not None:
            raise ValueError("preempt_after_ms and policy are mutually exclusive")
        if k_split is not None and not self.kloop_enabled:
            raise ValueError("k_split requires enable_kloop_handoff=True during compile_preemptive_tile_handoff")
        if tile_split is not None and (tile_split < 0 or tile_split > total_tiles):
            raise ValueError(f"tile_split must be in [0, {total_tiles}], got {tile_split}")
        if start_device == "vulkan" and (tile_split not in (None, 0) or k_split not in (None, 0)):
            raise ValueError("start_device='vulkan' cannot be combined with non-zero tile_split or k_split")
        if use_prestaged and not self._prestaged:
            raise RuntimeError("use_prestaged=True requires calling executor.prestage(...) first")

        if preempt_flag is not None:
            self._validate_int32_flag(preempt_flag, "preempt_flag")
        if gpu_busy_flag is not None:
            self._validate_int32_flag(gpu_busy_flag, "gpu_busy_flag")

        exec_mode: ExecutionMode = "uma" if use_uma else ("prestaged" if use_prestaged else "ondemand")
        external_outputs: list[tuple[int, Any]] = []
        if use_uma:
            full_args, outputs, external_outputs = self._prepare_uma_run_args(args)
        else:
            full_args, outputs = self._unpack_call_args(args)

        total_k_steps = self.reduction_info.num_k_steps if (self.kloop_enabled and self.reduction_info is not None) else 1

        if start_device == "vulkan":
            if not self.vulkan_device.exist:
                raise RuntimeError(f"Vulkan device {self.vulkan_device_id} is not available for start_device='vulkan'")
            active_model = cost_model if cost_model is not None else self._cost_models.get((exec_mode, active_threads))
            want_defer = bool(defer_sync and use_uma and not external_outputs)
            vk_upload_ms, vk_kernel_ms, vk_copyback_ms, deferred_vulkan_sync = self._dispatch_vulkan_slice(
                full_args,
                cpu_tiles=0,
                completed_k=0,
                mode=exec_mode,
                defer_sync=want_defer,
            )
            gpu_busy_now = gpu_busy or (gpu_busy_flag is not None and int(gpu_busy_flag[0].item()) != 0)
            if (
                update_gpu_ema
                and not deferred_vulkan_sync
                and policy is not None
                and active_model is not None
                and policy.enable_online_gpu_ema
                and not gpu_busy_now
            ):
                active_model.update_gpu_observation(1.0, vk_upload_ms + vk_kernel_ms + vk_copyback_ms)
            for idx, ext_out in external_outputs:
                ext_out.copy_(full_args[idx])
            total_ms = (time.perf_counter() - t_total0) * 1000.0
            return HandoffResult(
                outputs=outputs,
                cpu_tiles=0,
                gpu_tiles=total_tiles,
                total_tiles=total_tiles,
                preempted=False,
                cpu_ms=0.0,
                vk_upload_ms=vk_upload_ms,
                vk_kernel_ms=vk_kernel_ms,
                vk_copyback_ms=vk_copyback_ms,
                total_ms=total_ms,
                completed_k=0,
                total_k_steps=total_k_steps,
                zero_copy_uma=bool(use_uma),
                trigger_reason=trigger_reason_override or "direct_vulkan",
                trigger_time_ms=0.0,
                observed_cpu_rate=0.0,
                peak_slowdown=1.0,
                est_cpu_rem_ms=0.0,
                est_vk_rem_ms=0.0,
                monitor_polls=0,
                num_cpu_threads=active_threads,
                partial_tiles_resumed=0,
                overlapped_gpu=False,
                start_device="vulkan",
                deferred_vulkan_sync=deferred_vulkan_sync,
            )

        active_model = None
        bypass_reason: str | None = None
        if policy is not None:
            if cost_model is not None:
                active_model = cost_model
            else:
                active_model = self._cost_models.get((exec_mode, active_threads))
                if active_model is None:
                    active_model = self.calibrate(
                        *full_args,
                        use_uma=use_uma,
                        use_prestaged=use_prestaged,
                        num_cpu_threads=active_threads,
                    )

            if policy.mode != "deadline" and tile_split is None and k_split is None:
                if gpu_busy and policy.gpu_busy_penalty_ms >= 1e5:
                    bypass_reason = "bypass_gpu_busy"
                elif gpu_quarantined:
                    bypass_reason = "bypass_gpu_degraded"
                elif (
                    active_model.cpu_base_ms < policy.min_cpu_ms_for_handoff
                    and active_model.cpu_base_ms <= active_model.vk_fixed_ms + policy.min_savings_ms
                ):
                    bypass_reason = "bypass_small_op"

        ctrl, owns_scratch = self._acquire_control_scratchpad(reset_flag=preempt_flag is None)
        telemetry: MonitorTelemetry | None = None
        interrupted: list[tuple[int, int, int]] = []
        partial_tiles_resumed = 0
        tail_start = 0
        try:
            flag_tensor = preempt_flag if preempt_flag is not None else ctrl.flag
            partial_cpus: Sequence[Any] = ()
            if self.kloop_enabled:
                cpu_tile_end, k_split_tile, k_split_step = self._resolve_kloop_schedule(total_tiles, tile_split, k_split)
                if use_uma:
                    assert len(self._partial_states_uma) == len(self._state_specs())
                    partial_cpus = [pair.cpu_tensor for pair in self._partial_states_uma]
                else:
                    self._ensure_partial_acc_staging()
                    partial_cpus = self._partial_states_cpu
                live_progress_tensor = ctrl.progress
                live_progress_stride = self.progress_stride
            else:
                cpu_tile_end = total_tiles if tile_split is None else int(tile_split)
                k_split_tile, k_split_step = -1, 1
                live_progress_tensor = ctrl.completed
                live_progress_stride = 1

            monitor_handle: HandoffMonitorHandle | None = None
            py_timer: threading.Timer | None = None
            py_timer_fired = False

            def _trip_preempt() -> None:
                nonlocal py_timer_fired
                py_timer_fired = True
                flag_tensor[0] = 1

            t_cpu0 = time.perf_counter()
            t_cpu_done = t_cpu0
            if cpu_tile_end > 0:
                try:
                    if policy is not None and bypass_reason is None:
                        if policy.mode == "deadline" and (policy.deadline_ms is None or policy.deadline_ms <= 0.0):
                            flag_tensor[0] = 1
                            telemetry = MonitorTelemetry(triggered=True, trigger_reason="deadline", trigger_time_ms=0.0)
                        else:
                            overlap_cfg, keepalive_refs = (
                                self._build_native_overlap_config(
                                    full_args=full_args,
                                    next_tile_tensor=ctrl.next_tile,
                                    cpu_tile_end=cpu_tile_end,
                                    use_uma=use_uma,
                                    use_prestaged=use_prestaged,
                                    overlap_gpu=overlap_gpu,
                                )
                                if policy.use_native_monitor
                                else (None, ())
                            )
                            monitor_handle = HandoffMonitorHandle(
                                flag_tensor=flag_tensor,
                                progress_tensor=live_progress_tensor,
                                gpu_busy_flag=gpu_busy_flag,
                                policy=policy,
                                cost_model=active_model,
                                total_steps=self.total_steps,
                                progress_stride=live_progress_stride,
                                overlap_config=overlap_cfg,
                                keepalive_refs=keepalive_refs,
                                gpu_slowdown_ema_override=monitor_gpu_ema_override,
                            )
                    elif preempt_after_ms is not None:
                        if preempt_after_ms <= 0.0:
                            flag_tensor[0] = 1
                            telemetry = MonitorTelemetry(triggered=True, trigger_reason="deadline", trigger_time_ms=0.0)
                        elif use_native_timer and has_native_handoff_monitor():
                            deadline_policy = AdaptiveHandoffPolicy(
                                mode="deadline",
                                deadline_ms=float(preempt_after_ms),
                                use_native_monitor=True,
                            )
                            overlap_cfg, keepalive_refs = self._build_native_overlap_config(
                                full_args=full_args,
                                next_tile_tensor=ctrl.next_tile,
                                cpu_tile_end=cpu_tile_end,
                                use_uma=use_uma,
                                use_prestaged=use_prestaged,
                                overlap_gpu=overlap_gpu,
                            )
                            monitor_handle = HandoffMonitorHandle(
                                flag_tensor=flag_tensor,
                                progress_tensor=None,
                                gpu_busy_flag=None,
                                policy=deadline_policy,
                                cost_model=None,
                                total_steps=self.total_steps,
                                progress_stride=1,
                                overlap_config=overlap_cfg,
                                keepalive_refs=keepalive_refs,
                            )
                        else:
                            py_timer = threading.Timer(preempt_after_ms / 1000.0, _trip_preempt)
                            py_timer.daemon = True
                            py_timer.start()

                    if int(flag_tensor[0].item()) == 0:
                        t_cpu0 = time.perf_counter()
                        self._invoke_cpu_kernel(
                            full_args=full_args,
                            partial_cpus=partial_cpus,
                            ctrl=ctrl,
                            flag_tensor=flag_tensor,
                            cpu_tile_end=cpu_tile_end,
                            k_split_tile=k_split_tile,
                            k_split_step=k_split_step,
                            active_threads=active_threads,
                        )
                        t_cpu_done = time.perf_counter()
                    else:
                        t_cpu_done = t_cpu0
                finally:
                    if monitor_handle is not None:
                        telemetry = monitor_handle.stop()
                    if py_timer is not None:
                        py_timer.cancel()
                        if py_timer_fired and telemetry is None:
                            telemetry = MonitorTelemetry(
                                triggered=True,
                                trigger_reason="deadline",
                                trigger_time_ms=float(preempt_after_ms or 0.0),
                            )
            cpu_ms = (t_cpu_done - t_cpu0) * 1000.0

            if telemetry is not None and telemetry.overlap_error:
                raise RuntimeError(f"Overlapped GPU execution failed: {telemetry.overlap_error}")

            if self.kloop_enabled and self._multicore_enabled:
                assert ctrl.next_tile is not None and ctrl.worker_state is not None
                if telemetry is not None and telemetry.frozen_tail >= 0:
                    tail_start = telemetry.frozen_tail
                else:
                    tail_start = min(int(ctrl.next_tile[0].item()) & _NEXT_TILE_MASK, cpu_tile_end)
                for tid in range(active_threads):
                    w_pid = int(ctrl.worker_state[tid, 0].item())
                    w_k = int(ctrl.worker_state[tid, 1].item())
                    if w_pid >= 0:
                        interrupted.append((w_pid, w_k, tid))
                interrupted.sort(key=lambda item: item[0])
                num_resume = len(interrupted)
                cpu_tiles = max(0, tail_start - num_resume)
                tail_tiles = max(0, total_tiles - tail_start)
                gpu_tiles = num_resume + tail_tiles
                completed_k = sum(k_val for _, k_val, _ in interrupted)
                partial_tiles_resumed = sum(1 for _, k_val, _ in interrupted if k_val > 0)
                preempted = gpu_tiles > 0
            else:
                if self._multicore_enabled:
                    assert ctrl.next_tile is not None
                    if telemetry is not None and telemetry.frozen_tail >= 0:
                        cpu_tiles = telemetry.frozen_tail
                    else:
                        cpu_tiles = min(int(ctrl.next_tile[0].item()) & _NEXT_TILE_MASK, cpu_tile_end)
                else:
                    cpu_tiles = int(ctrl.completed[0].item())
                completed_k = int(ctrl.completed_k[0].item()) if ctrl.completed_k is not None else 0
                if self.kloop_enabled and completed_k > 0:
                    partial_tiles_resumed = 1
                gpu_tiles = max(0, total_tiles - cpu_tiles)
                preempted = cpu_tiles < total_tiles or completed_k > 0
        finally:
            self._release_control_scratchpad(owns_scratch)

        vk_upload_ms = 0.0
        vk_kernel_ms = 0.0
        vk_copyback_ms = 0.0
        used_overlap = bool(telemetry is not None and (telemetry.overlapped_gpu or telemetry.inputs_uploaded))

        if gpu_tiles > 0:
            if not self.vulkan_device.exist:
                raise RuntimeError(f"Vulkan device {self.vulkan_device_id} is not available for handoff of {gpu_tiles} remaining tiles")

            if telemetry is not None and telemetry.overlapped_gpu:
                vk_upload_ms = telemetry.vk_upload_ms
                vk_kernel_ms = telemetry.vk_kernel_ms
                if not use_uma:
                    t_cb0 = time.perf_counter()
                    for spec in self.grid_info.output_specs:
                        copyback_output_tail(
                            spec=spec,
                            cpu_tensor=full_args[spec.param_idx],
                            vk_tensor=self._vk_tensors[spec.param_idx],
                            k=cpu_tiles,
                            total_tiles=total_tiles,
                            get_band_staging=self._get_band_staging,
                        )
                    self.vulkan_device.sync()
                    vk_copyback_ms = (time.perf_counter() - t_cb0) * 1000.0
            else:
                vk_upload_ms, vk_kernel_ms, vk_copyback_ms, _ = self._dispatch_vulkan_continuation(
                    full_args,
                    interrupted=interrupted,
                    tail_start=tail_start,
                    cpu_tiles=cpu_tiles,
                    completed_k=completed_k,
                    partial_tiles_resumed=partial_tiles_resumed,
                    mode=exec_mode,
                    defer_sync=False,
                    inputs_already_uploaded=bool(telemetry is not None and telemetry.inputs_uploaded),
                    pre_upload_ms=telemetry.vk_upload_ms if telemetry is not None else 0.0,
                )

            gpu_busy_now = gpu_busy or (gpu_busy_flag is not None and int(gpu_busy_flag[0].item()) != 0)
            if update_gpu_ema and policy is not None and active_model is not None and policy.enable_online_gpu_ema and not gpu_busy_now:
                done_steps = cpu_tiles * total_k_steps + completed_k
                rem_frac = max(0.0, float(self.total_steps - done_steps)) / float(self.total_steps)
                active_model.update_gpu_observation(rem_frac, vk_upload_ms + vk_kernel_ms + vk_copyback_ms)

        for idx, ext_out in external_outputs:
            ext_out.copy_(full_args[idx])

        if trigger_reason_override is not None:
            trigger_reason = trigger_reason_override
        elif bypass_reason is not None:
            trigger_reason = bypass_reason
        elif telemetry is not None:
            trigger_reason = telemetry.trigger_reason
        elif preempt_flag is not None and preempted:
            trigger_reason = "external_flag"
        elif (tile_split is not None or k_split is not None) and preempted:
            trigger_reason = "manual_split"
        else:
            trigger_reason = "none"

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return HandoffResult(
            outputs=outputs,
            cpu_tiles=cpu_tiles,
            gpu_tiles=gpu_tiles,
            total_tiles=total_tiles,
            preempted=preempted,
            cpu_ms=cpu_ms,
            vk_upload_ms=vk_upload_ms,
            vk_kernel_ms=vk_kernel_ms,
            vk_copyback_ms=vk_copyback_ms,
            total_ms=total_ms,
            completed_k=completed_k,
            total_k_steps=total_k_steps,
            zero_copy_uma=bool(use_uma),
            trigger_reason=trigger_reason,
            trigger_time_ms=telemetry.trigger_time_ms if telemetry is not None else 0.0,
            observed_cpu_rate=telemetry.observed_rate if telemetry is not None else 0.0,
            peak_slowdown=telemetry.peak_slowdown if telemetry is not None else 1.0,
            est_cpu_rem_ms=telemetry.est_cpu_rem_ms if telemetry is not None else 0.0,
            est_vk_rem_ms=telemetry.est_vk_rem_ms if telemetry is not None else 0.0,
            monitor_polls=telemetry.poll_count if telemetry is not None else 0,
            num_cpu_threads=active_threads,
            partial_tiles_resumed=partial_tiles_resumed,
            overlapped_gpu=used_overlap,
            start_device="cpu",
            deferred_vulkan_sync=False,
        )


def compile_preemptive_tile_handoff(
    func: tirx.PrimFunc,
    out_idx: Sequence[int] | int | None = None,
    cpu_target: TargetLike = "c",
    cpu_execution_backend: Literal["auto", "tvm_ffi", "cython"] = "cython",
    cpu_compile_flags: list[str] | str | None = None,
    vulkan_target: TargetLike = "vulkan",
    vulkan_pass_configs: dict[str, Any] | None = None,
    vulkan_device_id: int = 0,
    enable_kloop_handoff: bool | Literal["auto"] = False,
    k_check_stride: int = 1,
    progress_stride: int = 1,
    num_cpu_threads: int | Literal["auto"] = 1,
) -> PreemptiveTileHandoffExecutor:
    """Compile a single-source ``T.Kernel`` PrimFunc into a preemptible CPU + Vulkan handoff executor."""
    grid_info = inspect_kernel_grid(func, out_idx=out_idx)
    reduction_info = inspect_reduction_loop(func)

    if num_cpu_threads == "auto":
        hw_info = get_cpu_hardware_info()
        resolved_threads = max(1, min(int(hw_info.get("p_cores", 1)), grid_info.total_tiles))
    elif isinstance(num_cpu_threads, int) and not isinstance(num_cpu_threads, bool):
        if num_cpu_threads < 1:
            raise ValueError(f"num_cpu_threads must be >= 1 or 'auto', got {num_cpu_threads!r}")
        resolved_threads = max(1, min(num_cpu_threads, grid_info.total_tiles))
    else:
        raise ValueError(f"num_cpu_threads must be int >= 1 or 'auto', got {num_cpu_threads!r}")

    if resolved_threads > 1:
        if cpu_execution_backend == "tvm_ffi":
            raise ValueError("Multi-core CPU handoff requires cpu_execution_backend='cython' (got 'tvm_ffi')")
        if not has_native_handoff_pool():
            raise RuntimeError("Multi-core CPU handoff requires the native tl.handoff thread pool in libtilelang; rebuild C++ first")

    if enable_kloop_handoff == "auto":
        use_kloop = reduction_info is not None and grid_info.total_tiles <= 64
    elif isinstance(enable_kloop_handoff, bool):
        use_kloop = enable_kloop_handoff
    else:
        raise ValueError(f"enable_kloop_handoff must be bool or 'auto', got {enable_kloop_handoff!r}")

    if use_kloop:
        if reduction_info is None:
            raise ValueError("enable_kloop_handoff=True requested, but no interruptible K-reduction loop was found")
        if resolved_threads > 1:
            cpu_func = make_cpu_kloop_multicore_preemptible_prim_func(
                func,
                num_slots=resolved_threads,
                k_check_stride=k_check_stride,
                progress_stride=progress_stride,
            )
            vk_func = make_vulkan_kloop_multicore_prim_func(func, num_slots=resolved_threads)
        else:
            cpu_func = make_cpu_kloop_preemptible_prim_func(
                func,
                k_check_stride=k_check_stride,
                progress_stride=progress_stride,
            )
            vk_func = make_vulkan_kloop_offset_prim_func(func)
    else:
        if resolved_threads > 1:
            cpu_func = make_cpu_multicore_preemptible_prim_func(func)
        else:
            cpu_func = make_cpu_preemptible_prim_func(func)
        vk_func = make_vulkan_offset_prim_func(func)

    cpu_kernel = tilelang.compile(
        cpu_func,
        out_idx=None,
        target=cpu_target,
        execution_backend=cpu_execution_backend,
        compile_flags=cpu_compile_flags,
    )
    vk_kernel = tilelang.compile(
        vk_func,
        out_idx=None,
        target=vulkan_target,
        execution_backend="tvm_ffi",
        pass_configs=vulkan_pass_configs,
    )
    return PreemptiveTileHandoffExecutor(
        orig_func=func,
        grid_info=grid_info,
        cpu_kernel=cpu_kernel,
        vulkan_kernel=vk_kernel,
        vulkan_device_id=vulkan_device_id,
        reduction_info=reduction_info,
        kloop_enabled=use_kloop,
        k_check_stride=k_check_stride,
        progress_stride=progress_stride,
        num_cpu_threads=resolved_threads,
    )
