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


def _vulkan_target_config() -> dict[str, object]:
    return {"kind": "vulkan", "keys": ["vulkan", "gpu"]}


def _detect_vulkan_target() -> Target | None:
    if check_vulkan_availability():
        return Target("vulkan -from_device=0")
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
    if target.strip() != "vulkan":
        return None
    return Target(_vulkan_target_config())


def target_is_vulkan(target: Target) -> bool:
    return _target_ffi_api().TargetIsVulkan(target)


register_target_detector("vulkan", _detect_vulkan_target, override=True)
register_target_normalizer("vulkan", normalize_vulkan_target, override=True)
