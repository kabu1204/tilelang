/*!
 * \file tl/cpu/transform/lower_cpu_memory_scopes.cc
 * \brief Rewrite GPU-style memory scopes and syncs for serial CPU execution.
 *
 * Single-source kernels written with SIMT idioms allocate buffers in
 * "shared", "shared.dyn", or "local.fragment" and synchronize workgroups via
 * tvm_storage_sync("shared" | "shared.dyn"). On CPU there are no SIMT threads
 * or hardware shared memory, so this pass lowers those allocations to plain
 * "local" buffers and drops the workgroup barriers before LayoutInference and
 * LowerTileOp run.
 */

#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/ir/type.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>
#include <utility>

#include "op/builtin.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace cpu {

namespace {

const PointerTypeNode *GetRemappablePtrType(const Var &var) {
  const auto *ptr_type = var->type_annotation.as<PointerTypeNode>();
  if (ptr_type == nullptr) {
    return nullptr;
  }
  const String &scope = ptr_type->storage_scope;
  if (scope == "shared" || scope == "shared.dyn" || scope == "local.fragment") {
    return ptr_type;
  }
  return nullptr;
}

bool IsSharedStorageSync(const CallNode *call) {
  if (call == nullptr || !call->op.same_as(builtin::tvm_storage_sync()) ||
      call->args.size() != 1) {
    return false;
  }
  const auto *scope = call->args[0].as<StringImmNode>();
  return scope != nullptr &&
         (scope->value == "shared" || scope->value == "shared.dyn");
}

class CPUMemoryScopeRewriter : public StmtExprMutator {
public:
  static Stmt Rewrite(Stmt body) {
    CPUMemoryScopeRewriter rewriter;
    return rewriter(std::move(body));
  }

private:
  Var RemapVar(const Var &var) {
    const auto *ptr_type = GetRemappablePtrType(var);
    if (ptr_type == nullptr) {
      return var;
    }
    auto it = var_cache_.find(var);
    if (it != var_cache_.end()) {
      return it->second;
    }
    Var new_var(var->name_hint, PointerType(ptr_type->element_type, "local"),
                var->span);
    var_cache_.emplace(var, new_var);
    return new_var;
  }

  Buffer RemapBuffer(const Buffer &buffer) {
    if (!buffer.defined() || GetRemappablePtrType(buffer->data) == nullptr) {
      return buffer;
    }
    auto it = buffer_cache_.find(buffer);
    if (it != buffer_cache_.end()) {
      return it->second;
    }
    Buffer new_buffer(RemapVar(buffer->data), buffer->dtype, buffer->shape,
                      buffer->strides, buffer->elem_offset, buffer->name,
                      buffer->data_alignment, buffer->offset_factor,
                      buffer->buffer_type, buffer->axis_separators,
                      buffer->span);
    buffer_cache_.emplace(buffer, new_buffer);
    return new_buffer;
  }

  BufferRegion RemapRegion(const BufferRegion &region) {
    Buffer buffer = RemapBuffer(region->buffer);
    if (buffer.same_as(region->buffer)) {
      return region;
    }
    return BufferRegion(buffer, region->region);
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    return RemapVar(GetRef<Var>(op));
  }

  Stmt VisitStmt_(const AllocBufferNode *op) final {
    Buffer buffer = RemapBuffer(op->buffer);
    if (buffer.same_as(op->buffer)) {
      return GetRef<Stmt>(op);
    }
    return AllocBuffer(buffer, op->annotations, op->span);
  }

  Stmt VisitStmt_(const DeclBufferNode *op) final {
    Buffer buffer = RemapBuffer(op->buffer);
    if (buffer.same_as(op->buffer)) {
      return GetRef<Stmt>(op);
    }
    return DeclBuffer(buffer, op->span);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    Buffer buffer = RemapBuffer(load->buffer);
    if (buffer.same_as(load->buffer)) {
      return load;
    }
    return BufferLoad(buffer, load->indices, load->predicate, load->span);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto store = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    Buffer buffer = RemapBuffer(store->buffer);
    if (buffer.same_as(store->buffer)) {
      return store;
    }
    return BufferStore(buffer, store->value, store->indices, store->predicate,
                       store->span);
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    SBlock block = GetRef<SBlock>(op);
    auto *writer = block.CopyOnWrite();

    Array<Buffer> alloc_buffers;
    alloc_buffers.reserve(writer->alloc_buffers.size());
    for (const Buffer &buffer : writer->alloc_buffers) {
      alloc_buffers.push_back(RemapBuffer(buffer));
    }
    writer->alloc_buffers = std::move(alloc_buffers);

    Array<BufferRegion> reads;
    reads.reserve(writer->reads.size());
    for (const BufferRegion &region : writer->reads) {
      reads.push_back(RemapRegion(region));
    }
    writer->reads = std::move(reads);

    Array<BufferRegion> writes;
    writes.reserve(writer->writes.size());
    for (const BufferRegion &region : writer->writes) {
      writes.push_back(RemapRegion(region));
    }
    writer->writes = std::move(writes);

    Array<MatchBufferRegion> match_buffers;
    match_buffers.reserve(writer->match_buffers.size());
    for (const MatchBufferRegion &match : writer->match_buffers) {
      match_buffers.push_back(MatchBufferRegion(RemapBuffer(match->buffer),
                                                RemapRegion(match->source)));
    }
    writer->match_buffers = std::move(match_buffers);

    auto remap_var_map_attr = [&](const char *key) {
      if (auto opt = writer->annotations.Get(key)) {
        if (auto old_map = opt.value().as<Map<Var, PrimExpr>>()) {
          Map<Var, PrimExpr> new_map;
          for (const auto &[var, val] : old_map.value()) {
            new_map.Set(RemapVar(var), val);
          }
          writer->annotations.Set(key, std::move(new_map));
        }
      }
    };
    remap_var_map_attr(attr::kSafeValueMap);
    remap_var_map_attr(attr::kLocalVarInit);

    return StmtExprMutator::VisitStmt_(block.get());
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    if (IsSharedStorageSync(op->value.as<CallNode>())) {
      return Evaluate(IntImm(DataType::Int(32), 0), op->span);
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (IsSharedStorageSync(op)) {
      return IntImm(op->dtype, 0, op->span);
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  std::unordered_map<Var, Var, ObjectPtrHash, ObjectPtrEqual> var_cache_;
  std::unordered_map<Buffer, Buffer, ObjectPtrHash, ObjectPtrEqual>
      buffer_cache_;
};

PrimFunc LowerCPUMemoryScopesImpl(PrimFunc func) {
  if (!func.defined() || !func->body.defined()) {
    return func;
  }
  func.CopyOnWrite()->body =
      CPUMemoryScopeRewriter::Rewrite(std::move(func->body));
  return func;
}

} // namespace
} // namespace cpu

namespace transform {

tvm::transform::Pass LowerCPUMemoryScopes() {
  auto pass_func = [](PrimFunc f, const IRModule &m,
                      const tvm::transform::PassContext &ctx) {
    return tl::cpu::LowerCPUMemoryScopesImpl(std::move(f));
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.cpu.transform.LowerCPUMemoryScopes", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cpu.transform.LowerCPUMemoryScopes",
                        LowerCPUMemoryScopes);
}

} // namespace transform
} // namespace tl
} // namespace tvm
