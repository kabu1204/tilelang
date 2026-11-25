/*!
 * \file tl/vulkan/uma_buffer.cc
 * \brief Zero-copy Vulkan UMA (Unified Memory Architecture) shared buffer
 * runtime helpers.
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/container/shape.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/tensor.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vulkan_buffer.h"
#include "vulkan_common.h"
#include "vulkan_device_api.h"
#include "vulkan_stream.h"

namespace tvm {
namespace tl {
namespace vulkan_uma {

namespace {

inline void CheckVkCall(VkResult err, const char *op_name) {
  TVM_FFI_CHECK_EQ(err, VK_SUCCESS, RuntimeError)
      << "Vulkan error during " << op_name << ", code=" << err << ": "
      << tvm::runtime::vulkan::VKGetErrorString(err);
}

bool DeviceExists(int device_id) {
  if (device_id < 0) {
    return false;
  }
  auto *api = tvm::runtime::vulkan::VulkanDeviceAPI::Global();
  ffi::Any exist_rv;
  api->GetAttr(DLDevice{kDLVulkan, device_id}, tvm::runtime::kExist, &exist_rv);
  return exist_rv.cast<bool>();
}

bool SelectUMAMemoryType(const tvm::runtime::vulkan::VulkanDevice &device,
                         size_t alloc_bytes, VkBufferUsageFlags usage,
                         uint32_t *out_mtype,
                         VkMemoryPropertyFlags *out_flags) {
  VkBufferCreateInfo buf_info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  buf_info.size = alloc_bytes;
  buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  buf_info.usage = usage;

  VkBuffer probe_buf = VK_NULL_HANDLE;
  CheckVkCall(vkCreateBuffer(device, &buf_info, nullptr, &probe_buf),
              "vkCreateBuffer");

  VkMemoryRequirements mem_req{};
  vkGetBufferMemoryRequirements(device, probe_buf, &mem_req);
  vkDestroyBuffer(device, probe_buf, nullptr);

  VkPhysicalDeviceMemoryProperties prop{};
  vkGetPhysicalDeviceMemoryProperties(device, &prop);

  const VkMemoryPropertyFlags required_flags =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

  int best_rank = -1;
  uint32_t best_index = 0;
  VkMemoryPropertyFlags best_flags = 0;

  for (uint32_t k = 0; k < prop.memoryTypeCount; ++k) {
    if ((mem_req.memoryTypeBits & (1u << k)) == 0) {
      continue;
    }
    const VkMemoryType ty = prop.memoryTypes[k];
    if ((ty.propertyFlags & required_flags) != required_flags) {
      continue;
    }
    if (prop.memoryHeaps[ty.heapIndex].size < alloc_bytes) {
      continue;
    }
    int rank = 0;
    if (ty.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
      rank += 4;
    }
    if (ty.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
      rank += 2;
    }
    if (rank > best_rank) {
      best_rank = rank;
      best_index = k;
      best_flags = ty.propertyFlags;
    }
  }

  if (best_rank < 0) {
    return false;
  }
  *out_mtype = best_index;
  *out_flags = best_flags;
  return true;
}

struct UMASharedStorage {
  int device_id{0};
  tvm::runtime::vulkan::VulkanBuffer vk_buf;
  void *host_addr{nullptr};
  size_t alloc_bytes{0};
  std::vector<int64_t> shape;
  DLDataType dtype{};

  UMASharedStorage(int dev_id, const tvm::runtime::vulkan::VulkanDevice &device,
                   size_t bytes, VkBufferUsageFlags usage, uint32_t mtype_idx,
                   std::vector<int64_t> shp, DLDataType dt)
      : device_id(dev_id), vk_buf(device, bytes, usage, mtype_idx),
        alloc_bytes(bytes), shape(std::move(shp)), dtype(dt) {
    CheckVkCall(
        vkMapMemory(device, vk_buf.memory, 0, alloc_bytes, 0, &host_addr),
        "vkMapMemory");
  }

  ~UMASharedStorage() {
    if (host_addr != nullptr && vk_buf.device_ != VK_NULL_HANDLE) {
      tvm::runtime::vulkan::VulkanDeviceAPI::Global()->StreamSync(
          DLDevice{kDLVulkan, device_id}, nullptr);
      vkUnmapMemory(vk_buf.device_, vk_buf.memory);
      host_addr = nullptr;
    }
  }

  UMASharedStorage(const UMASharedStorage &) = delete;
  UMASharedStorage &operator=(const UMASharedStorage &) = delete;
};

struct UMADLManagedContext {
  std::shared_ptr<UMASharedStorage> storage;
  DLManagedTensor tensor{};

  static void Deleter(DLManagedTensor *self) {
    delete static_cast<UMADLManagedContext *>(self->manager_ctx);
  }
};

tvm::runtime::Tensor
WrapStorageAsDLPackTensor(const std::shared_ptr<UMASharedStorage> &storage,
                          DLDevice dev, void *data) {
  auto *ctx = new UMADLManagedContext();
  ctx->storage = storage;
  ctx->tensor.dl_tensor.data = data;
  ctx->tensor.dl_tensor.device = dev;
  ctx->tensor.dl_tensor.ndim = static_cast<int32_t>(storage->shape.size());
  ctx->tensor.dl_tensor.dtype = storage->dtype;
  ctx->tensor.dl_tensor.shape =
      storage->shape.empty() ? nullptr : storage->shape.data();
  ctx->tensor.dl_tensor.strides = nullptr;
  ctx->tensor.dl_tensor.byte_offset = 0;
  ctx->tensor.manager_ctx = ctx;
  ctx->tensor.deleter = UMADLManagedContext::Deleter;
  return tvm::runtime::Tensor(tvm::ffi::Tensor::FromDLPack(
      &ctx->tensor, /*require_alignment=*/0, /*require_contiguous=*/true));
}

ffi::Map<ffi::String, ffi::Any> QueryUMASupport(int device_id) {
  ffi::Map<ffi::String, ffi::Any> out;
  out.Set("available", false);
  out.Set("is_device_local", false);
  out.Set("is_host_cached", false);
  out.Set("memory_type_index", int64_t(-1));
  out.Set("property_flags", int64_t(0));

  try {
    if (!DeviceExists(device_id)) {
      return out;
    }
    auto *api = tvm::runtime::vulkan::VulkanDeviceAPI::Global();
    const auto &device = api->device(static_cast<size_t>(device_id));
    if (!device.SupportsCompute()) {
      return out;
    }
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    uint32_t mtype_idx = 0;
    VkMemoryPropertyFlags flags = 0;
    if (!SelectUMAMemoryType(device, /*alloc_bytes=*/64, usage, &mtype_idx,
                             &flags)) {
      return out;
    }
    out.Set("available", true);
    out.Set("is_device_local",
            (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0);
    out.Set("is_host_cached",
            (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0);
    out.Set("memory_type_index", int64_t(mtype_idx));
    out.Set("property_flags", int64_t(flags));
    return out;
  } catch (const std::exception &) {
    return out;
  }
}

ffi::Array<tvm::runtime::Tensor>
AllocUMASharedTensors(ffi::Shape shape, DLDataType dtype, int device_id) {
  TVM_FFI_CHECK(DeviceExists(device_id), RuntimeError)
      << "Vulkan device " << device_id << " does not exist";
  auto *api = tvm::runtime::vulkan::VulkanDeviceAPI::Global();
  const auto &device = api->device(static_cast<size_t>(device_id));
  TVM_FFI_CHECK(device.SupportsCompute(), RuntimeError)
      << "Vulkan device " << device_id << " does not support compute";

  const size_t nbytes =
      ffi::GetDataSize(static_cast<size_t>(shape.Product()), dtype);
  const size_t alloc_bytes =
      std::max<size_t>(((nbytes + 63) / 64) * 64, size_t(64));

  const VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  uint32_t mtype_idx = 0;
  VkMemoryPropertyFlags flags = 0;
  TVM_FFI_CHECK(
      SelectUMAMemoryType(device, alloc_bytes, usage, &mtype_idx, &flags),
      RuntimeError)
      << "Vulkan device " << device_id
      << " has no HOST_VISIBLE | HOST_COHERENT memory type for storage "
         "buffers";

  std::vector<int64_t> vec_shape(shape.begin(), shape.end());
  auto storage = std::make_shared<UMASharedStorage>(
      device_id, device, alloc_bytes, usage, mtype_idx, std::move(vec_shape),
      dtype);

  tvm::runtime::Tensor cpu_tensor = WrapStorageAsDLPackTensor(
      storage, DLDevice{kDLCPU, 0}, storage->host_addr);
  tvm::runtime::Tensor vk_tensor = WrapStorageAsDLPackTensor(
      storage, DLDevice{kDLVulkan, device_id}, &storage->vk_buf);

  return ffi::Array<tvm::runtime::Tensor>{std::move(cpu_tensor),
                                          std::move(vk_tensor)};
}

void SyncUMA(int device_id) {
  TVM_FFI_CHECK(DeviceExists(device_id), RuntimeError)
      << "Vulkan device " << device_id << " does not exist";
  auto *api = tvm::runtime::vulkan::VulkanDeviceAPI::Global();
  auto &device = api->device(static_cast<size_t>(device_id));
  auto &stream = device.ThreadLocalStream();

  stream.Launch([](tvm::runtime::vulkan::VulkanStreamState *state) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.pNext = nullptr;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
    vkCmdPipelineBarrier(
        state->cmd_buffer_,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
  });
  stream.Synchronize();
}

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("tl.vulkan.query_uma_support", QueryUMASupport)
      .def("tl.vulkan.alloc_uma_shared_tensors", AllocUMASharedTensors)
      .def("tl.vulkan.sync_uma", SyncUMA);
}

} // namespace vulkan_uma
} // namespace tl
} // namespace tvm
