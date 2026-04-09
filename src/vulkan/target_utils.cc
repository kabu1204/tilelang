/*!
 * \file tl/vulkan/target_utils.cc
 * \brief Vulkan target attribute helpers.
 */

#include "vulkan/target_utils.h"

#include "dlpack/dlpack.h"

namespace tvm {
namespace tl {

bool TargetIsVulkan(Target target) {
  return target->GetTargetDeviceType() == kDLVulkan;
}

} // namespace tl
} // namespace tvm
