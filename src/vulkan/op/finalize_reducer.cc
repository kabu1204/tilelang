/*!
 * \file tl/vulkan/op/finalize_reducer.cc
 * \brief Vulkan implementation for tl.finalize_reducer AllReduce lowering.
 *
 * SPIR-V codegen cannot call the extern tl::AllReduce C++ template, so the
 * cross-thread butterfly is emitted inline: each participant stores its partial
 * value into a shared-memory workspace, synchronizes, and then combines with
 * the XOR partner. This mirrors src/vulkan/op/reduce.cc and is a temporary
 * workaround until a native SPIR-V group-operation lowering exists.
 */

#include "backend/common/op/finalize_reducer.h"
#include "vulkan/target_utils.h"

#include <tvm/tirx/builtin.h>

#include <cstdint>

namespace tvm {
namespace tl {

using namespace tirx;

namespace vulkan {

struct FinalizeReducer : backend::FinalizeReducerLowerer<FinalizeReducer> {
  static void EmitStep(const FinalizeReducerOpNode &op,
                       const LowerArgs &lower_args, const Buffer &buffer,
                       const Fragment &layout, const Array<PrimExpr> &indices_0,
                       int reducing_threads, int scale, int64_t,
                       Array<Stmt> *step_stmts) {
    PrimExpr tid = lower_args.thread_index - lower_args.thread_bounds->min;
    auto sync_shared = []() {
      return Evaluate(Call(DataType::Int(32), builtin::tvm_storage_sync(),
                           {StringImm("shared")}));
    };

    int ws_size =
        static_cast<int>(*as_const_int(lower_args.thread_bounds->extent));
    Buffer workspace = lower_args.add_workspace(ws_size, buffer->dtype);

    Array<Stmt> butterfly_stmts;
    for (int offset = reducing_threads / 2; offset >= scale; offset /= 2) {
      butterfly_stmts.push_back(sync_shared());
      butterfly_stmts.push_back(
          BufferStore(workspace, BufferLoad(buffer, indices_0), {tid}));
      butterfly_stmts.push_back(sync_shared());
      PrimExpr partner = BufferLoad(workspace, {tid ^ PrimExpr(offset)});
      butterfly_stmts.push_back(BufferStore(
          buffer,
          ReducerV2Combine(op.op, BufferLoad(buffer, indices_0), partner),
          indices_0));
    }
    // A step whose participants are all at or below `scale` needs no
    // communication, and SeqStmt cannot represent an empty body.
    if (butterfly_stmts.empty()) {
      return;
    }

    Stmt body = SeqStmt(butterfly_stmts);
    for (int i = layout->OutputDim() - 1; i >= 0; --i) {
      body = For(indices_0[i].as<Var>().value(), 0, layout->OutputShape()[i],
                 ForKind::kParallel, body);
    }
    step_stmts->push_back(body);
  }
};

} // namespace vulkan

namespace {

bool MatchVulkanFinalizeReducerTarget(Target target) {
  return TargetIsVulkan(target);
}

bool RegisterVulkanFinalizeReducer() {
  RegisterFinalizeReducerImpl(FinalizeReducerImpl{
      "vulkan.FinalizeReducer",
      MatchVulkanFinalizeReducerTarget,
      vulkan::FinalizeReducer::Lower,
  });
  return true;
}

const bool vulkan_finalize_reducer_registered = RegisterVulkanFinalizeReducer();

} // namespace

} // namespace tl
} // namespace tvm
