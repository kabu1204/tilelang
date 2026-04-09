from __future__ import annotations

import os

from tvm.target import Target

from tilelang.backend.target import TargetLike, register_target_normalizer


def check_vulkan_availability() -> bool:
    try:
        return os.environ.get("VULKAN_SDK") is not None
    except Exception:
        return False


def _vulkan_target_config() -> dict[str, object]:
    return {"kind": "vulkan", "keys": ["vulkan", "gpu"]}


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


register_target_normalizer("vulkan", normalize_vulkan_target, override=True)
