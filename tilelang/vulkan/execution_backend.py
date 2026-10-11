from __future__ import annotations

from tilelang.backend.execution_backend import ExecutionBackendSpec


# Vulkan kernels run through TVM's Vulkan runtime via the tvm_ffi adapter
# (see tilelang/jit/adapter/vulkan.py for the Vulkan-resident tensor
# handling). Host codegen emits the launcher; the SPIR-V module is compiled
# by TVM's `target.build.vulkan`.
EXECUTION_BACKENDS = [
    ExecutionBackendSpec("tvm_ffi", enable_host_codegen=True, enable_device_compile=True),
]
