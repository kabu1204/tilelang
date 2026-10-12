/*!
 * \file tl/vulkan/op/copy.cc
 * \brief Vulkan implementation for tl.copy lowering.
 */

#include "op/copy.h"

#include "vulkan/target_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace vulkan {

struct Copy {
  static LayoutMap InferLayout(const CopyNode &op,
                               const LayoutInferArgs &layout_args,
                               InferLevel level) {
    return op.InferSIMTLayout(layout_args, level);
  }

  static Stmt Lower(const CopyNode &op, const LowerArgs &lower_args,
                    arith::Analyzer *analyzer) {
    return LowerNormalCopy(op, lower_args, analyzer);
  }
};

} // namespace vulkan

namespace {

bool MatchVulkanCopyTarget(Target target) { return TargetIsVulkan(target); }

bool RegisterVulkanCopy() {
  RegisterCopyImpl(CopyImpl{
      "vulkan.Copy",
      MatchVulkanCopyTarget,
      100,
      vulkan::Copy::InferLayout,
      vulkan::Copy::Lower,
  });
  return true;
}

const bool vulkan_copy_registered = RegisterVulkanCopy();

} // namespace

} // namespace tl
} // namespace tvm
