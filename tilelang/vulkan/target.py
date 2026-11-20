from __future__ import annotations

from tvm.target import Target

from tilelang.backend.target import TargetLike, register_target_detector, register_target_normalizer


def _target_ffi_api():
    from tilelang import _ffi_api

    return _ffi_api


def check_vulkan_availability() -> bool:
    try:
        import tvm

        if tvm.get_global_func("target.build.vulkan", allow_missing=True) is None:
            return False
        return bool(tvm.vulkan(0).exist)
    except Exception:
        return False


_VK_API_VERSION_1_1 = (1 << 22) | (1 << 12)
_SPIRV_VERSION_1_3 = 0x10300


def _vulkan_target_config() -> dict[str, object]:
    return {
        "kind": "vulkan",
        "keys": ["vulkan", "gpu"],
        "supports_storage_buffer_storage_class": True,
        "vulkan_api_version": _VK_API_VERSION_1_1,
        "max_spirv_version": _SPIRV_VERSION_1_3,
        "supports_float32": True,
        "supports_int32": True,
        "max_threads_per_block": 256,
        "max_num_threads": 256,
        "max_shared_memory_per_block": 32768,
        "thread_warp_size": 1,
    }


def _detect_vulkan_target() -> Target | None:
    if check_vulkan_availability():
        return Target({"kind": "vulkan", "from_device": 0})
    return None


def normalize_vulkan_target(target: TargetLike) -> Target | None:
    if isinstance(target, Target):
        if target.kind.name == "vulkan":
            return target
        return None
    if isinstance(target, dict):
        if target.get("kind") != "vulkan":
            return None
        return Target(target)
    if isinstance(target, str) and target.strip() == "vulkan":
        detected = _detect_vulkan_target()
        if detected is not None:
            return detected
        return Target(_vulkan_target_config())
    return None


def target_is_vulkan(target: Target) -> bool:
    return _target_ffi_api().TargetIsVulkan(target)


register_target_detector("vulkan", _detect_vulkan_target, override=True)
register_target_normalizer("vulkan", normalize_vulkan_target, override=True)
