/*!
 * \file tl/vulkan/op/transpose.cc
 * \brief Vulkan implementation for tl.transpose lowering.
 */

#include "backend/common/op/transpose.h"

#include "vulkan/target_utils.h"

namespace tvm {
namespace tl {

namespace {

bool MatchVulkanTransposeTarget(Target target) {
  return TargetIsVulkan(target);
}

bool RegisterVulkanTranspose() {
  RegisterTransposeImpl(TransposeImpl{
      "vulkan.Transpose",
      MatchVulkanTransposeTarget,
      backend::Transpose::Lower,
  });
  return true;
}

const bool vulkan_transpose_registered = RegisterVulkanTranspose();

} // namespace

} // namespace tl
} // namespace tvm
