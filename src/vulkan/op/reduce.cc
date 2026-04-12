/*!
 * \file tl/vulkan/op/reduce.cc
 * \brief Vulkan implementation for tl.reduce cross-thread lowering.
 *
 * SPIR-V codegen cannot call the extern tl::AllReduce C++ template, so the
 * cross-thread butterfly reduction is emitted inline: each step stores the
 * per-thread value into a shared-memory workspace, synchronizes, and then
 * combines with the XOR partner. This is a temporary workaround until a
 * native SPIR-V group-operation lowering exists.
 */

#include "backend/common/op/reduce.h"

#include "vulkan/target_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace vulkan {

struct Reduce : backend::ReduceLowerer<Reduce> {
  static bool AllReduceNeedsWorkspace(int, int, Target) { return false; }

  static bool SupportsFp16Bf16NanReduce(Target) { return false; }

  static int GetPreferredVectorizedSize(const ReduceOpNode &, Target) {
    return 1;
  }

  static std::string MakeBatchAllReduce(std::string, int, int, PrimExpr,
                                        PrimExpr, int, int, Target) {
    LOG(FATAL) << "tl.reduce: batched AllReduce is not supported on Vulkan";
    return "";
  }

  static std::string MakeScalarAllReduce(std::string, int, int, PrimExpr,
                                         PrimExpr, Target) {
    LOG(FATAL) << "tl.reduce: extern AllReduce is not supported on Vulkan";
    return "";
  }

  // Emit the cross-thread butterfly reduce inline through a shared-memory
  // workspace instead of calling an extern tl::AllReduce template.
  static void EmitScalarThreadReduce(const ReduceOpNode &op,
                                     const LowerArgs &lower_args,
                                     int reducing_threads, int scale,
                                     PrimExpr thread_offset, PrimExpr,
                                     const Buffer &clear_buffer,
                                     const Array<PrimExpr> &red_indices,
                                     Array<Stmt> *stmts) {
    int ws_size =
        static_cast<int>(*as_const_int(lower_args.thread_bounds->extent));
    Buffer workspace = lower_args.add_workspace(ws_size, clear_buffer->dtype);
    PrimExpr tid = lower_args.thread_index - thread_offset;
    auto sync_shared = []() {
      return Evaluate(Call(DataType::Int(32), builtin::tvm_storage_sync(),
                           {StringImm("shared")}));
    };
    for (int offset = reducing_threads / 2; offset >= scale; offset /= 2) {
      stmts->push_back(sync_shared());
      stmts->push_back(BufferStore(
          workspace, BufferLoad(clear_buffer, red_indices), {tid}));
      stmts->push_back(sync_shared());
      PrimExpr partner = BufferLoad(workspace, {tid ^ PrimExpr(offset)});
      stmts->push_back(BufferStore(
          clear_buffer,
          backend::reduce::MakeReduce(op, 1, BufferLoad(clear_buffer, red_indices),
                                      partner),
          red_indices));
    }
  }
};

} // namespace vulkan

namespace {

bool MatchVulkanReduceTarget(Target target) { return TargetIsVulkan(target); }

bool RegisterVulkanReduce() {
  RegisterReduceImpl(ReduceImpl{
      "vulkan.Reduce",
      MatchVulkanReduceTarget,
      vulkan::Reduce::Lower,
  });
  return true;
}

const bool vulkan_reduce_registered = RegisterVulkanReduce();

} // namespace

} // namespace tl
} // namespace tvm
