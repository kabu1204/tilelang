/*!
 * \file runtime/handoff_internal.h
 * \brief Internal C++ declarations shared between the preemptive handoff
 *        monitor and native pipeline runner.
 */

#ifndef TILELANG_RUNTIME_HANDOFF_INTERNAL_H_
#define TILELANG_RUNTIME_HANDOFF_INTERNAL_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <thread>

namespace tvm {
namespace tl {
namespace handoff {

constexpr int32_t kNextTileStopBit = 0x40000000;
constexpr int32_t kNextTileMask = 0x3FFFFFFF;

inline void CpuRelax() {
#if defined(__aarch64__) || defined(_M_ARM64)
  asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
  __builtin_ia32_pause();
#else
  std::this_thread::yield();
#endif
}

inline int32_t LoadVolatileInt32(const volatile int32_t *ptr) {
#if defined(__GNUC__) || defined(__clang__)
  return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#else
  int32_t val = *ptr;
  std::atomic_thread_fence(std::memory_order_acquire);
  return val;
#endif
}

inline int64_t LoadVolatileInt64(const volatile int64_t *ptr) {
#if defined(__GNUC__) || defined(__clang__)
  return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#else
  int64_t val = *ptr;
  std::atomic_thread_fence(std::memory_order_acquire);
  return val;
#endif
}

inline void StoreVolatileInt32(volatile int32_t *ptr, int32_t val) {
#if defined(__GNUC__) || defined(__clang__)
  __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#else
  std::atomic_thread_fence(std::memory_order_release);
  *ptr = val;
#endif
}

inline int32_t AtomicFreezeNextTile(int32_t *ptr, int32_t cpu_tile_end) {
#if defined(__GNUC__) || defined(__clang__)
  const int32_t prev =
      __atomic_fetch_or(ptr, kNextTileStopBit, __ATOMIC_ACQ_REL);
  return std::min(prev & kNextTileMask, cpu_tile_end);
#else
  auto *atom = reinterpret_cast<std::atomic<int32_t> *>(ptr);
  const int32_t prev =
      atom->fetch_or(kNextTileStopBit, std::memory_order_acq_rel);
  return std::min(prev & kNextTileMask, cpu_tile_end);
#endif
}

struct MonitorConfig {
  volatile int32_t *flag_ptr{nullptr};
  const volatile void *progress_ptr{nullptr};
  int32_t progress_elem_bytes{0};
  const volatile int32_t *gpu_busy_ptr{nullptr};
  std::string mode{"slowdown"};
  int64_t total_steps{1};
  int64_t progress_stride{1};
  double deadline_ms{0.0};
  double sla_ms{0.0};
  double poll_interval_ms{0.5};
  double warmup_observe_ms{1.0};
  double window_ms{1.5};
  double cpu_rate_base{1.0};
  double vk_fixed_ms{0.0};
  double vk_full_ms{0.0};
  double gpu_slowdown_ema{1.0};
  double gpu_busy_penalty_ms{1e6};
  double slowdown_threshold{1.35};
  int32_t consecutive_slow_polls{2};
  double stall_threshold_ms{2.0};
  double min_savings_ms{0.5};
  double min_remaining_fraction{0.02};

  // Optional zero-GIL C++ overlap dispatch config.
  int32_t *next_tile_ptr{nullptr};
  int32_t cpu_tile_end{0};
  int32_t total_tiles{0};
  int32_t vulkan_device_id{0};
  std::string overlap_mode{"none"};
  ffi::Function vk_fn{nullptr};
  ffi::Array<ffi::Any> vk_base_args;
  ffi::Array<ffi::Any> upload_vk_tensors;
  ffi::Array<int64_t> upload_host_addrs;
  ffi::Array<int64_t> upload_nbytes;
};

struct MonitorTelemetry {
  bool triggered{false};
  std::string trigger_reason{"none"};
  double trigger_time_ms{0.0};
  double observed_rate{0.0};
  double peak_slowdown{1.0};
  double est_cpu_rem_ms{0.0};
  double est_vk_rem_ms{0.0};
  int64_t poll_count{0};
  bool overlapped_gpu{false};
  bool inputs_uploaded{false};
  int32_t frozen_tail{-1};
  double vk_upload_ms{0.0};
  double vk_kernel_ms{0.0};
  std::string overlap_error;
};

void SyncVulkanUMA(int32_t device_id);
int64_t StartMonitorSession(MonitorConfig cfg);
MonitorTelemetry StopMonitorSession(int64_t session_id);
int64_t WarmupMonitorPool(int32_t count);

} // namespace handoff
} // namespace tl
} // namespace tvm

#endif // TILELANG_RUNTIME_HANDOFF_INTERNAL_H_
