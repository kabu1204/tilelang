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

find_package(Vulkan QUIET)
set(_tilelang_vulkan_includes "")
set(_tilelang_vulkan_libs "")
if(Vulkan_FOUND)
  if(DEFINED Vulkan_INCLUDE_DIRS)
    list(APPEND _tilelang_vulkan_includes ${Vulkan_INCLUDE_DIRS})
  elseif(DEFINED Vulkan_INCLUDE_DIR)
    list(APPEND _tilelang_vulkan_includes ${Vulkan_INCLUDE_DIR})
  endif()
  if(DEFINED Vulkan_LIBRARIES)
    list(APPEND _tilelang_vulkan_libs ${Vulkan_LIBRARIES})
  elseif(DEFINED Vulkan_LIBRARY)
    list(APPEND _tilelang_vulkan_libs ${Vulkan_LIBRARY})
  endif()
endif()
if(NOT _tilelang_vulkan_includes AND DEFINED ENV{VULKAN_SDK} AND NOT "$ENV{VULKAN_SDK}" STREQUAL "")
  list(APPEND _tilelang_vulkan_includes "$ENV{VULKAN_SDK}/include")
endif()
if(NOT _tilelang_vulkan_libs AND DEFINED ENV{VULKAN_SDK} AND NOT "$ENV{VULKAN_SDK}" STREQUAL "")
  if(APPLE)
    list(APPEND _tilelang_vulkan_libs "$ENV{VULKAN_SDK}/lib/libvulkan.dylib")
  elseif(WIN32)
    list(APPEND _tilelang_vulkan_libs "$ENV{VULKAN_SDK}/Lib/vulkan-1.lib")
  else()
    list(APPEND _tilelang_vulkan_libs "$ENV{VULKAN_SDK}/lib/libvulkan.so")
  endif()
endif()

if(_tilelang_vulkan_includes AND _tilelang_vulkan_libs)
  list(APPEND TILE_LANG_INCLUDES ${_tilelang_vulkan_includes} "${TVM_SOURCE}/src/runtime/vulkan")
  list(APPEND TILE_LANG_SRCS src/vulkan/uma_buffer.cc)
  list(APPEND TILELANG_ACTIVE_BACKEND_STUB_LINK ${_tilelang_vulkan_libs})
endif()
