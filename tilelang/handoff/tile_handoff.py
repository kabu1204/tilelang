"""Backwards-compatible re-export module for preemptive CPU -> Vulkan handoff."""

from __future__ import annotations

from . import *  # noqa: F403
from . import __all__ as _PKG_ALL
from .analysis import TargetLike as TargetLike

__all__ = sorted({*_PKG_ALL, "TargetLike"})
