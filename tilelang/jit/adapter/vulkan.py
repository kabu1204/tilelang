"""Adapter for running TileLang kernels on Vulkan via TVM's Vulkan runtime."""

from __future__ import annotations

import sys
from typing import Any, Callable
from tilelang import tvm
from tvm import runtime, tirx
from tvm.runtime._tensor import Tensor as TVMTensor
from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter
from tilelang.jit.adapter.utils import is_vulkan_target

_VULKAN_COMPILE_ARGS: dict[str, Any] = {}
if sys.platform == "darwin":
    _VULKAN_COMPILE_ARGS["options"] = ["-x", "c++", "-std=c++17", "-ffreestanding"]


def get_vulkan_export_args(target) -> dict | None:
    """Return export_library compile args for a Vulkan target on macOS, else None."""
    if sys.platform == "darwin" and is_vulkan_target(target):
        return _VULKAN_COMPILE_ARGS
    return None


class VulkanKernelAdapter(TVMFFIKernelAdapter):
    """Thin subclass that executes against Vulkan-resident TVM tensors only."""

    def _make_executable(self) -> runtime.Executable:
        if self.rt_mod is None:
            raise RuntimeError("Cannot create TVM FFI executable without a runtime module.")
        executable = runtime.Executable(self.rt_mod)
        if _VULKAN_COMPILE_ARGS:
            # Precompile jit module with Vulkan-specific arguments.
            executable.jit(**_VULKAN_COMPILE_ARGS)
        return executable

    @staticmethod
    def _as_vulkan_tensor(value: Any, dev) -> TVMTensor:
        if not isinstance(value, TVMTensor):
            raise TypeError(
                "Vulkan kernels accept only TVM tensors for buffer arguments. "
                f"Got {type(value).__name__}."
            )
        if value.device != dev:
            raise ValueError(
                "Vulkan kernels require TVM tensors on the Vulkan device. "
                f"Got {value.device}, expected {dev}."
            )
        return value

    @staticmethod
    def _resolve_symbolic_dim(symbolic_dim: tirx.Var, dynamic_symbolic_map, bound_args: list[Any]) -> int:
        for key, (ref_id, ref_tensor_idx, ref_shape_idx, stride_scale) in dynamic_symbolic_map.items():
            if str(symbolic_dim) != str(key):
                continue
            if ref_id == 2:
                return int(bound_args[ref_tensor_idx])
            ref_tensor = bound_args[ref_tensor_idx]
            if ref_id == 0:
                return int(ref_tensor.shape[ref_shape_idx])
            if ref_id == 1:
                return int(ref_tensor.strides[ref_shape_idx]) * stride_scale
        raise ValueError(f"Unable to resolve symbolic dimension {symbolic_dim}.")

    def _convert_torch_func(self) -> Callable[..., Any]:
        dev = tvm.vulkan(0)

        param_dtype_strs = [str(p.dtype) for p in self.params]
        param_shapes: list[list[int | tirx.Var]] = []
        for param in self.params:
            native_shape: list[int | tirx.Var] = []
            for dim in param.shape:
                if isinstance(dim, tirx.IntImm):
                    native_shape.append(int(dim))
                else:
                    native_shape.append(dim)
            param_shapes.append(native_shape)

        dynamic_symbolic_map = self.dynamic_symbolic_map
        if dynamic_symbolic_map is None:
            dynamic_symbolic_map = self._process_dynamic_symbolic()
            self.dynamic_symbolic_map = dynamic_symbolic_map

        executable = self._get_executable()
        result_idx = self.result_idx
        all_params = self.params

        def func(*inputs: Any):
            expected_inputs = len(all_params) - len(result_idx)
            if len(inputs) != expected_inputs:
                raise ValueError(f"Kernel expected {expected_inputs} inputs, but {len(inputs)} were provided.")

            ins_idx: int = 0
            bound_args: list[Any] = []

            for i in range(len(all_params)):
                if i in result_idx:
                    bound_args.append(None)
                    continue
                value = inputs[ins_idx]
                ins_idx += 1
                bound_args.append(value if all_params[i].is_scalar() else self._as_vulkan_tensor(value, dev))

            for i in range(len(all_params)):
                if i not in result_idx:
                    continue
                shape: list[int] = []
                for s in param_shapes[i]:
                    if isinstance(s, tirx.Var):
                        shape.append(self._resolve_symbolic_dim(s, dynamic_symbolic_map, bound_args))
                    else:
                        shape.append(int(s))
                bound_args[i] = tvm.runtime.empty(shape, param_dtype_strs[i], dev)

            executable(*bound_args)

            results = [bound_args[idx] for idx in result_idx]

            if len(results) == 1:
                return results[0]
            return results

        return func
