/*!
 * \file tl/vulkan/op/fill.cc
 * \brief Vulkan implementation for tl.fill lowering.
 */

#include "backend/common/op/fill.h"

#include "vulkan/target_utils.h"

namespace tvm {
namespace tl {

namespace {

bool MatchVulkanFillTarget(Target target) { return TargetIsVulkan(target); }

bool RegisterVulkanFill() {
  RegisterFillImpl(FillImpl{
      "vulkan.Fill",
      MatchVulkanFillTarget,
      backend::Fill::Lower,
  });
  return true;
}

const bool vulkan_fill_registered = RegisterVulkanFill();

} // namespace

} // namespace tl
} // namespace tvm
