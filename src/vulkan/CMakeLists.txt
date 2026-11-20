# Vulkan backend: source files and build configuration.
#
# Vulkan target helpers are pure C++ and are always built so they can be used
# for cross-compilation on hosts without a Vulkan SDK. The Vulkan runtime and
# SPIR-V codegen live in TVM and are gated there by USE_VULKAN.
file(GLOB TILE_LANG_VULKAN_ALWAYS_SRCS
  src/vulkan/target_utils.cc
  src/vulkan/op/*.cc
  src/vulkan/transform/*.cc
)
list(APPEND TILE_LANG_SRCS ${TILE_LANG_VULKAN_ALWAYS_SRCS})

if(NOT USE_VULKAN)
  return()
endif()

message(STATUS "Building TileLang with TVM Vulkan backend support")
