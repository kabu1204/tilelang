/*!
 * \file tl/vulkan/transform/lower_shared_dyn.cc
 * \brief Rewrite "shared.dyn" buffers and synchronization scopes to "shared".
 *
 * SPIR-V codegen represents workgroup shared variables
 * (StorageClassWorkgroup) as strongly-typed arrays, so it cannot byte-merge
 * several allocations into a single uint8 `buf_dyn_shmem` buffer addressed
 * through handle-typed Bind aliases the way MergeSharedMemoryAllocations does
 * for CUDA/HIP. CodeGenSPIRV also only accepts tvm_storage_sync("shared").
 *
 * This pass therefore maps every "shared.dyn" buffer Var to a distinct
 * "shared" Var (keeping each allocation separate) and rewrites the matching
 * synchronization scope. It runs after buffer flattening, so the buffers are
 * already fully materialized and can simply be re-typed in place.
 */

#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/cast.h>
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

#include "support/check.h"

namespace tvm {
namespace tl {
namespace vulkan {

using namespace tirx;
using namespace ffi;

namespace {

class LowerSharedDynRewriter : public StmtExprMutator {
public:
  static Stmt Rewrite(Stmt body) {
    LowerSharedDynRewriter rewriter;
    return rewriter(std::move(body));
  }

private:
  static const PointerTypeNode *GetSharedDynPtr(const Var &var) {
    const auto *ptr_type = var->type_annotation.as<PointerTypeNode>();
    if (ptr_type == nullptr || ptr_type->storage_scope != "shared.dyn") {
      return nullptr;
    }
    return ptr_type;
  }

  /*! \brief Map a "shared.dyn" data Var onto a fresh "shared" Var. */
  Var RemapVar(const Var &var) {
    const auto *ptr_type = GetSharedDynPtr(var);
    if (ptr_type == nullptr) {
      return var;
    }
    auto it = var_cache_.find(var);
    if (it != var_cache_.end()) {
      return it->second;
    }
    Var new_var(var->name_hint, PointerType(ptr_type->element_type, "shared"),
                var->span);
    var_cache_.emplace(var, new_var);
    return new_var;
  }

  /*! \brief Map a Buffer whose data Var is "shared.dyn" onto its clone. */
  Buffer RemapBuffer(const Buffer &buffer) {
    if (!buffer.defined() || GetSharedDynPtr(buffer->data) == nullptr) {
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

    return StmtExprMutator::VisitStmt_(block.get());
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::tvm_storage_sync()) && op->args.size() == 1) {
      const auto *scope = op->args[0].as<StringImmNode>();
      if (scope != nullptr && scope->value == "shared.dyn") {
        return Call(op->dtype, op->op, {StringImm("shared")}, op->annotations,
                    op->span);
      }
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  std::unordered_map<Var, Var, ObjectPtrHash, ObjectPtrEqual> var_cache_;
  std::unordered_map<Buffer, Buffer, ObjectPtrHash, ObjectPtrEqual>
      buffer_cache_;
};

/*!
 * \brief Rewrite every "shared.dyn" buffer and sync scope of a PrimFunc.
 */
PrimFunc LowerSharedDyn(PrimFunc func) {
  func.CopyOnWrite()->body =
      LowerSharedDynRewriter::Rewrite(std::move(func->body));
  return func;
}

} // namespace

namespace transform {

tvm::transform::Pass LowerSharedDyn() {
  auto pass_func = [](PrimFunc f, IRModule m, tvm::transform::PassContext ctx) {
    return tl::vulkan::LowerSharedDyn(std::move(f));
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.vulkan.transform.LowerSharedDyn", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.vulkan.transform.LowerSharedDyn", LowerSharedDyn);
}

} // namespace transform

} // namespace vulkan
} // namespace tl
} // namespace tvm
