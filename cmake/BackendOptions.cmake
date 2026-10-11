# Resolve each backend independently. Linux builds include ROCm and Ascend by
# default: vendored/local headers and runtime stubs avoid a build-time dependency
# on either SDK. CUDA still needs a toolkit, while macOS defaults to Metal.
# Vulkan is opt-in via USE_VULKAN (env or -D), and auto-enables only when CUDA
# is unavailable or explicitly disabled and a Vulkan SDK is found.
function(tilelang_check_vulkan_available OUT_VAR)
  set(_available OFF)
  find_package(Vulkan QUIET)
  if(Vulkan_FOUND)
    set(_available ON)
  elseif(DEFINED ENV{VULKAN_SDK} AND NOT "$ENV{VULKAN_SDK}" STREQUAL "")
    set(_vulkan_sdk "$ENV{VULKAN_SDK}")
    if(EXISTS "${_vulkan_sdk}/include/vulkan/vulkan.h" AND
       (EXISTS "${_vulkan_sdk}/lib/libvulkan.dylib" OR
        EXISTS "${_vulkan_sdk}/lib/libvulkan.so" OR
        EXISTS "${_vulkan_sdk}/Lib/vulkan-1.lib"))
      set(_available ON)
    endif()
  endif()
  set(${OUT_VAR} ${_available} PARENT_SCOPE)
endfunction()

tilelang_check_vulkan_available(TILELANG_VULKAN_SDK_AVAILABLE)

set(TILELANG_BACKENDS CUDA ROCM METAL LLVM ASCEND VULKAN)

set(TILELANG_BACKEND_DOC_CUDA "Enable CUDA backend (ON/OFF/or CUDA SDK path)")
set(TILELANG_BACKEND_DOC_ROCM "Enable ROCm backend (ON/OFF/or ROCm SDK path)")
set(TILELANG_BACKEND_DOC_METAL "Enable Metal backend")
set(TILELANG_BACKEND_DOC_LLVM "Enable LLVM backend")
set(TILELANG_BACKEND_DOC_ASCEND "Enable Ascend backend")
set(TILELANG_BACKEND_DOC_VULKAN "Enable Vulkan backend (ON/OFF/or Vulkan SDK path)")

foreach(BACKEND IN LISTS TILELANG_BACKENDS)
  set(_backend_var "USE_${BACKEND}")
  set(_doc "${TILELANG_BACKEND_DOC_${BACKEND}}")
  set(_default OFF)
  if(BACKEND STREQUAL "CUDA" AND NOT APPLE AND TILELANG_CUDA_TOOLKIT_AVAILABLE)
    set(_default ON)
  elseif(BACKEND STREQUAL "METAL" AND APPLE)
    set(_default ON)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
         (BACKEND STREQUAL "ROCM" OR BACKEND STREQUAL "ASCEND"))
    set(_default ON)
  elseif(BACKEND STREQUAL "VULKAN" AND NOT APPLE AND
         TILELANG_VULKAN_SDK_AVAILABLE AND NOT USE_CUDA)
    # CUDA was already resolved above (it precedes VULKAN in TILELANG_BACKENDS).
    # When it is off -- no toolkit detected, or explicitly disabled -- fall back
    # to Vulkan if a Vulkan SDK is available. Metal owns the Apple default.
    set(_default ON)
    set(_vulkan_auto_default ON)
  endif()

  # CMake variables (including cached values and -D arguments) take precedence
  # over environment variables. Environment variables initialize a fresh cache.
  if(DEFINED ${_backend_var})
    set(_default "${${_backend_var}}")
  elseif(DEFINED ENV{${_backend_var}})
    set(_default "$ENV{${_backend_var}}")
  endif()
  if(_vulkan_auto_default AND _default AND NOT DEFINED ${_backend_var} AND NOT DEFINED ENV{${_backend_var}})
    message(STATUS "CUDA unavailable or disabled; enabling Vulkan backend by default (Vulkan SDK found).")
  endif()
  # STRING preserves SDK paths as well as ON/OFF values.
  set(${_backend_var} "${_default}" CACHE STRING "${_doc}")

  # TVM's config.cmake redefines USE_* options later. Save the resolved value
  # so the caller can restore it after including that configuration.
  set(TILELANG_OPTION_${_backend_var} "${${_backend_var}}")
endforeach()
