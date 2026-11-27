"""Zero-copy Vulkan UMA (Unified Memory Architecture) shared buffer helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from tilelang import tvm

_TORCH_TO_STR = None
_UMA_FNS_RESOLVED = False
_QUERY_UMA_FN: Any = None
_ALLOC_UMA_FN: Any = None
_SYNC_UMA_FN: Any = None


def _resolve_uma_fns() -> tuple[Any, Any, Any]:
    global _UMA_FNS_RESOLVED
    global _QUERY_UMA_FN
    global _ALLOC_UMA_FN
    global _SYNC_UMA_FN
    if not _UMA_FNS_RESOLVED:
        _QUERY_UMA_FN = tvm.ffi.get_global_func("tl.vulkan.query_uma_support", allow_missing=True)
        _ALLOC_UMA_FN = tvm.ffi.get_global_func("tl.vulkan.alloc_uma_shared_tensors", allow_missing=True)
        _SYNC_UMA_FN = tvm.ffi.get_global_func("tl.vulkan.sync_uma", allow_missing=True)
        _UMA_FNS_RESOLVED = True
    return _QUERY_UMA_FN, _ALLOC_UMA_FN, _SYNC_UMA_FN


def _to_dtype_str(dtype: Any) -> str:
    global _TORCH_TO_STR
    if isinstance(dtype, str):
        return dtype
    if _TORCH_TO_STR is None:
        import torch

        _TORCH_TO_STR = {
            torch.bool: "bool",
            torch.int8: "int8",
            torch.uint8: "uint8",
            torch.int16: "int16",
            torch.int32: "int32",
            torch.int64: "int64",
            torch.float16: "float16",
            torch.bfloat16: "bfloat16",
            torch.float32: "float32",
            torch.float64: "float64",
        }
        for _name in ("uint16", "uint32", "uint64"):
            if hasattr(torch, _name):
                _TORCH_TO_STR[getattr(torch, _name)] = _name
    return _TORCH_TO_STR.get(dtype, str(dtype).removeprefix("torch."))


@dataclass
class UMABufferPair:
    """Coherent CPU + Vulkan zero-copy view pair backed by a single mapped ``VkDeviceMemory``."""

    cpu_tensor: Any
    vk_tensor: Any
    _cpu_tvm_tensor: Any
    shape: tuple[int, ...]
    dtype: str
    device_id: int = 0
    _owner: UMABufferPair | None = None

    def view(self, shape: Sequence[int]) -> UMABufferPair:
        """Return a zero-copy reshaped view sharing the underlying physical UMA storage."""
        new_shape = tuple(int(dim) for dim in shape)
        if any(dim <= 0 for dim in new_shape):
            raise ValueError(f"UMA view dimensions must all be positive, got {new_shape}")
        if math.prod(new_shape) != math.prod(self.shape):
            raise ValueError(
                f"Cannot view UMA tensor of shape {self.shape} ({math.prod(self.shape)} elems) "
                f"as {new_shape} ({math.prod(new_shape)} elems)"
            )
        cpu_view = self.cpu_tensor.view(*new_shape)
        vk_view = self.vk_tensor._create_view(new_shape, self.dtype, 0)
        return UMABufferPair(
            cpu_tensor=cpu_view,
            vk_tensor=vk_view,
            _cpu_tvm_tensor=self._cpu_tvm_tensor,
            shape=new_shape,
            dtype=self.dtype,
            device_id=self.device_id,
            _owner=self._owner or self,
        )


def query_vulkan_uma_support(device_id: int = 0) -> dict[str, Any]:
    """Query whether Vulkan device ``device_id`` supports coherent zero-copy UMA buffers."""
    fn, _, _ = _resolve_uma_fns()
    if fn is None or not tvm.vulkan(device_id).exist:
        return {
            "available": False,
            "is_device_local": False,
            "is_host_cached": False,
            "memory_type_index": -1,
            "property_flags": 0,
        }
    info = fn(int(device_id))
    return {
        "available": bool(info["available"]),
        "is_device_local": bool(info["is_device_local"]),
        "is_host_cached": bool(info["is_host_cached"]),
        "memory_type_index": int(info["memory_type_index"]),
        "property_flags": int(info["property_flags"]),
    }


def alloc_uma_tensor_pair(
    shape: Sequence[int],
    dtype: Any,
    device_id: int = 0,
) -> UMABufferPair:
    """Allocate a zero-copy ``(torch.Tensor, Vulkan TVMTensor)`` pair sharing physical UMA memory."""
    import torch

    _, fn, _ = _resolve_uma_fns()
    if fn is None:
        raise RuntimeError("TileLang was built without Vulkan UMA runtime support (tl.vulkan.alloc_uma_shared_tensors missing)")

    norm_shape = tuple(int(dim) for dim in shape)
    dtype_str = _to_dtype_str(dtype)
    cpu_tvm, vk_tvm = fn(tvm.ffi.Shape(norm_shape), dtype_str, int(device_id))
    cpu_torch = torch.from_dlpack(cpu_tvm)
    return UMABufferPair(
        cpu_tensor=cpu_torch,
        vk_tensor=vk_tvm,
        _cpu_tvm_tensor=cpu_tvm,
        shape=norm_shape,
        dtype=dtype_str,
        device_id=int(device_id),
    )


def uma_from_cpu_tensor(tensor: Any, device_id: int = 0) -> UMABufferPair:
    """Create a UMA buffer pair initialized with the contents of CPU tensor ``tensor``."""
    import torch

    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError("uma_from_cpu_tensor expects a contiguous CPU torch.Tensor")
    pair = alloc_uma_tensor_pair(tensor.shape, tensor.dtype, device_id=device_id)
    if tensor.numel() > 0:
        pair.cpu_tensor.copy_(tensor)
    return pair


def alloc_shared_uma_slots(
    tensors: Mapping[str, Any],
    *,
    device_id: int = 0,
) -> dict[str, UMABufferPair]:
    """Allocate or reuse persistent UMA slots from a mapping of tensors or ``UMABufferPair``s."""
    dev_id = int(device_id)
    slots: dict[str, UMABufferPair] = {}
    for name, val in tensors.items():
        if isinstance(val, UMABufferPair):
            if val.device_id != dev_id:
                raise ValueError(f"UMABufferPair {name!r} targets vulkan:{val.device_id}, expected vulkan:{dev_id}")
            slots[name] = val
        else:
            slots[name] = uma_from_cpu_tensor(val, device_id=dev_id)
    return slots


def sync_vulkan_uma(device_id: int = 0) -> None:
    """Synchronize Vulkan queue and insert a compute/transfer -> host visibility barrier."""
    _, _, fn = _resolve_uma_fns()
    if fn is None:
        tvm.vulkan(device_id).sync()
        return
    fn(int(device_id))
