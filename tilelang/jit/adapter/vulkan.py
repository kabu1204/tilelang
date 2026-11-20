"""Adapter for running TileLang kernels on Vulkan via TVM's Vulkan runtime."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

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
    """Adapter that executes Vulkan kernels with TVM, PyTorch, or NumPy tensors."""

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
        if value.device != dev:
            raise ValueError(f"Vulkan kernels require TVM tensors on the Vulkan device. Got {value.device}, expected {dev}.")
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
                # A contiguous TVMTensor reports ``strides is None``; fall back to
                # the row-major stride implied by the shape.
                if ref_tensor.strides is not None:
                    return int(ref_tensor.strides[ref_shape_idx]) * stride_scale
                return math.prod(int(d) for d in ref_tensor.shape[ref_shape_idx + 1 :]) * stride_scale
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

            # Pair each provided input with its parameter index, then decide the
            # tensor flavor from the buffer (non-scalar) arguments only.
            buffer_args: list[tuple[int, Any]] = []
            ins_idx: int = 0
            for i in range(len(all_params)):
                if i in result_idx:
                    continue
                value = inputs[ins_idx]
                ins_idx += 1
                if not all_params[i].is_scalar():
                    buffer_args.append((i, value))

            flavor = "tvm"
            torch_device = None
            if any(isinstance(value, TVMTensor) for _, value in buffer_args):
                flavor = "tvm"
            elif any(isinstance(value, torch.Tensor) for _, value in buffer_args):
                flavor = "torch"
                torch_device = next(value.device for _, value in buffer_args if isinstance(value, torch.Tensor))
            elif any(isinstance(value, np.ndarray) for _, value in buffer_args):
                flavor = "numpy"

            bound_args: list[Any] = [None] * len(all_params)
            copyback_torch: list[tuple[int, torch.Tensor, TVMTensor]] = []
            copyback_numpy: list[tuple[int, np.ndarray, TVMTensor]] = []

            ins_idx = 0
            for i in range(len(all_params)):
                if i in result_idx:
                    continue
                value = inputs[ins_idx]
                ins_idx += 1
                if all_params[i].is_scalar():
                    bound_args[i] = value
                elif isinstance(value, TVMTensor):
                    bound_args[i] = self._as_vulkan_tensor(value, dev)
                elif isinstance(value, torch.Tensor):
                    np_arr = np.ascontiguousarray(value.detach().cpu().numpy())
                    vk_tensor = tvm.runtime.tensor(np_arr, dev)
                    bound_args[i] = vk_tensor
                    copyback_torch.append((i, value, vk_tensor))
                elif isinstance(value, np.ndarray):
                    np_arr = np.ascontiguousarray(value)
                    vk_tensor = tvm.runtime.tensor(np_arr, dev)
                    bound_args[i] = vk_tensor
                    if value.flags.writeable:
                        copyback_numpy.append((i, value, vk_tensor))
                else:
                    raise TypeError(
                        "Vulkan kernels accept TVM tensors, numpy arrays, or torch tensors for buffer "
                        f"arguments. Got {type(value).__name__}."
                    )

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

            for param_idx, value, vk_tensor in copyback_torch:
                if param_idx in result_idx:
                    continue
                value.copy_(torch.from_numpy(vk_tensor.numpy()).to(value.device))
            for param_idx, value, vk_tensor in copyback_numpy:
                if param_idx in result_idx:
                    continue
                value[...] = vk_tensor.numpy()

            if len(result_idx) == 0:
                return None

            if flavor == "torch":
                results = [torch.from_numpy(bound_args[idx].numpy()).to(torch_device) for idx in result_idx]
            elif flavor == "numpy":
                results = [bound_args[idx].numpy() for idx in result_idx]
            else:
                results = [bound_args[idx] for idx in result_idx]

            if len(results) == 1:
                return results[0]
            return results

        return func
