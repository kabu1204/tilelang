/*!
 * \file tl/vulkan/target_utils.h
 * \brief Vulkan target attribute helpers.
 */

#ifndef TVM_TL_VULKAN_TARGET_UTILS_H_
#define TVM_TL_VULKAN_TARGET_UTILS_H_

#include <tvm/target/target.h>

namespace tvm {
namespace tl {

bool TargetIsVulkan(Target target);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_VULKAN_TARGET_UTILS_H_
