/*!
 * \file tl/vulkan/target_utils.cc
 * \brief Vulkan target attribute helpers.
 */

#include "vulkan/target_utils.h"

#include <tvm/ffi/reflection/registry.h>

#include "dlpack/dlpack.h"

namespace tvm {
namespace tl {

bool TargetIsVulkan(Target target) {
  return target.defined() && target->GetTargetDeviceType() == kDLVulkan;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.TargetIsVulkan",
                        [](Target target) { return TargetIsVulkan(target); });
}

} // namespace tl
} // namespace tvm
