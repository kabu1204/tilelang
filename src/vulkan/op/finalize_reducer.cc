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

#include "backend/common/op/reduce.h"
#include "op/reducer.h"
#include "support/check.h"
#include "vulkan/target_utils.h"

#include <tvm/tirx/builtin.h>

#include <string>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace vulkan {

Stmt LowerFinalizeReducer(const FinalizeReducerOpNode &op,
                          const LowerArgs &lower_args, arith::Analyzer *) {
  auto buffer = lower_args.buffer_remap[op.reducer];
  auto opt_layout = lower_args.layout_map.Get(op.reducer);
  ICHECK(opt_layout);
  ICHECK(opt_layout->as<Fragment>());
  auto layout = opt_layout->as<Fragment>().value();
  Array<PrimExpr> indices_0;
  indices_0.reserve(layout->OutputDim());
  for (int i = 0; i < layout->OutputDim(); ++i) {
    indices_0.push_back(Var("__finred_" + std::to_string(i)));
  }

  // Collective steps: explicit narrow plan when present, otherwise the legacy
  // wide plan (one participant-extent step derived from the storage layout's
  // replicate extent).
  std::vector<std::pair<int, int>> steps;
  if (op.explicit_plan) {
    for (size_t i = 0; i + 1 < op.plan_steps.size(); i += 2) {
      steps.emplace_back(static_cast<int>(op.plan_steps[i]->value),
                         static_cast<int>(op.plan_steps[i + 1]->value));
    }
  } else {
    const int64_t *p_extent = as_const_int(layout->ReplicateExtent());
    ICHECK(p_extent);
    int extent = *p_extent;
    ICHECK(extent == 1 ||
           extent == *as_const_int(lower_args.thread_bounds->extent))
        << "Illegal finalize_reducer: extent=" << extent
        << "; T.thread_bounds=" << lower_args.thread_bounds;
    if (extent > 1) {
      steps.emplace_back(extent, 1);
    }
  }

  int64_t layout_batch_size = 1;
  for (int i = 0; i < layout->OutputDim(); ++i) {
    const int64_t *p = as_const_int(layout->OutputShape()[i]);
    if (p == nullptr) {
      layout_batch_size = -1;
      break;
    }
    layout_batch_size *= *p;
  }

  int64_t effective_batch = static_cast<int64_t>(op.batch);
  if (effective_batch > 1 && layout_batch_size > 0) {
    ICHECK_LE(effective_batch, layout_batch_size)
        << "finalize_reducer: batch (" << effective_batch
        << ") exceeds total output elements (" << layout_batch_size << ")";
    ICHECK_EQ(layout_batch_size % effective_batch, 0)
        << "finalize_reducer: batch (" << effective_batch
        << ") must evenly divide total output elements (" << layout_batch_size
        << ")";
  }

  PrimExpr tid = lower_args.thread_index - lower_args.thread_bounds->min;
  auto sync_shared = []() {
    return Evaluate(Call(DataType::Int(32), builtin::tvm_storage_sync(),
                         {StringImm("shared")}));
  };

  Array<Stmt> step_stmts;
  for (const auto &[reducing_threads, scale] : steps) {
    backend::reduce::CheckAllReduceWidth(reducing_threads, scale,
                                         "tl.finalize_reducer");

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
      continue;
    }

    Stmt body = SeqStmt(butterfly_stmts);
    for (int i = layout->OutputDim() - 1; i >= 0; --i) {
      body = For(indices_0[i].as<Var>().value(), 0, layout->OutputShape()[i],
                 ForKind::kParallel, body);
    }
    step_stmts.push_back(body);
  }

  // Optional logical seed: after the collective every physical slot holds the
  // final combined value (replicas are equal), so combining the seed uniformly
  // into each slot applies it exactly once per logical output.
  if (op.seed.defined()) {
    Stmt body = BufferStore(
        buffer,
        ReducerV2Combine(op.op, BufferLoad(buffer, indices_0), op.seed.value()),
        indices_0);
    for (int i = layout->OutputDim() - 1; i >= 0; --i) {
      body = For(indices_0[i].as<Var>().value(), 0, layout->OutputShape()[i],
                 ForKind::kParallel, body);
    }
    step_stmts.push_back(body);
  }

  if (step_stmts.empty()) {
    return Evaluate(0);
  }
  return step_stmts.size() == 1 ? step_stmts[0] : SeqStmt(step_stmts);
}

} // namespace vulkan

namespace {

bool MatchVulkanFinalizeReducerTarget(Target target) {
  return TargetIsVulkan(target);
}

bool RegisterVulkanFinalizeReducer() {
  RegisterFinalizeReducerImpl(FinalizeReducerImpl{
      "vulkan.FinalizeReducer",
      MatchVulkanFinalizeReducerTarget,
      vulkan::LowerFinalizeReducer,
  });
  return true;
}

const bool vulkan_finalize_reducer_registered = RegisterVulkanFinalizeReducer();

} // namespace

} // namespace tl
} // namespace tvm
