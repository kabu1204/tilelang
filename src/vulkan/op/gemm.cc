/*!
 * \file tl/vulkan/op/gemm.cc
 * \brief Vulkan implementation for tl.gemm instruction selection.
 */

#include "op/gemm.h"
#include "support/check.h"

#include <tvm/runtime/logging.h>

#include "vulkan/target_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace vulkan {

namespace {

constexpr const char *kVulkanFMA = "vulkan.fma";

} // namespace

struct Gemm {
  static String SelectInst(const GemmNode &op, int block_size, Target target) {
    (void)block_size;
    if (op.isWgmma_ || op.isTcgen05_) {
      LOG(FATAL) << "Explicit CUDA GEMM instructions are not available for "
                    "Vulkan target "
                 << target->str();
    }
    return kVulkanFMA;
  }

  static std::pair<int, int>
  ComputeWarpPartition(const GemmWarpPolicyNode &policy, int M, int N,
                       int block_size, Target target, String gemm_inst) {
    (void)M;
    (void)N;
    (void)block_size;
    (void)target;
    (void)gemm_inst;
    policy.m_warp = 1;
    policy.n_warp = 1;
    return {1, 1};
  }

  static bool ReuseExistingSharedLayout(String gemm_inst) {
    (void)gemm_inst;
    return false;
  }
};

} // namespace vulkan

namespace {

bool MatchVulkanGemmTarget(Target target) { return TargetIsVulkan(target); }

bool RegisterVulkanGemm() {
  RegisterGemmImpl(GemmImpl{
      "vulkan.Gemm",
      MatchVulkanGemmTarget,
      vulkan::Gemm::SelectInst,
      vulkan::Gemm::ComputeWarpPartition,
      vulkan::Gemm::ReuseExistingSharedLayout,
  });
  return true;
}

const bool vulkan_gemm_registered = RegisterVulkanGemm();

} // namespace

} // namespace tl
} // namespace tvm
