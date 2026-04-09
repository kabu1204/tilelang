"""Vulkan backend manifest."""

from tilelang.backend.device_codegen import DeviceCodegen
from tilelang.backend.host_codegen import STANDARD_HOST_CODEGENS
from tilelang.backend.module import BackendModule, register_backend
from tilelang.backend.pass_pipeline import PassPipeline

from . import codegen, execution_backend, pipeline

BACKEND = register_backend(
    BackendModule(
        name="vulkan",
        target_kinds=("vulkan",),
        pipelines={"vulkan": PassPipeline("vulkan", pipeline.VulkanPassPipelineBody)},
        device_codegens={
            "vulkan": DeviceCodegen(
                "vulkan",
                build=codegen.build_vulkan,
                build_without_compile=codegen.build_vulkan,
            )
        },
        execution_backends=execution_backend.EXECUTION_BACKENDS,
        host_codegens=STANDARD_HOST_CODEGENS,
    )
)
