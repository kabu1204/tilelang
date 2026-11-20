"""Vulkan GEMM op registrations."""

from __future__ import annotations

from tilelang.tileop.gemm.registry import register_gemm_impl
from .gemm_fma import GEMM_INST_VULKAN_FMA, GemmVulkanFMA


register_gemm_impl("vulkan.fma", GEMM_INST_VULKAN_FMA, lambda target: target.kind.name == "vulkan", GemmVulkanFMA)
