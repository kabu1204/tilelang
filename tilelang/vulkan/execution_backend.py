from __future__ import annotations

from tilelang.backend.execution_backend import ExecutionBackendSpec


# Stage 0 Vulkan support is codegen-only: no execution backend can run the
# generated SPIR-V through compile/jit yet. The placeholder spec keeps
# `tilelang.lower(..., target="vulkan")` resolvable, while any concrete
# execution backend request (e.g. the "tvm_ffi" default of tilelang.compile)
# is rejected with the allowed-backends error.
EXECUTION_BACKENDS = [
    ExecutionBackendSpec("codegen_only"),
]
