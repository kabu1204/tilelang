/*!
 * \file runtime/handoff_pool.cc
 * \brief Persistent C++17 worker pool and CPU topology query for handoff.
 */

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/reflection/registry.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

namespace tvm {
namespace tl {
namespace handoff {

extern "C" {
using TLHandoffTaskFn = void (*)(int32_t, void *);
}

namespace {

inline void SetWorkerThreadQoS() {
#if defined(__APPLE__)
  // Run worker threads at USER_INITIATED (preferring P-cores) while staying
  // strictly below the USER_INTERACTIVE watchdog in handoff_monitor.cc.
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
}

#if defined(__APPLE__)
inline int64_t ReadSysctlInt64(const char *name) {
  int32_t val32 = 0;
  size_t len = sizeof(val32);
  if (sysctlbyname(name, &val32, &len, nullptr, 0) == 0 &&
      len == sizeof(val32)) {
    return static_cast<int64_t>(val32);
  }
  int64_t val64 = 0;
  len = sizeof(val64);
  if (sysctlbyname(name, &val64, &len, nullptr, 0) == 0 &&
      len == sizeof(val64)) {
    return val64;
  }
  return 0;
}
#endif

class HandoffThreadPool {
public:
  HandoffThreadPool() = default;
  ~HandoffThreadPool() = default;

  HandoffThreadPool(const HandoffThreadPool &) = delete;
  HandoffThreadPool &operator=(const HandoffThreadPool &) = delete;

  void Run(int32_t num_threads, TLHandoffTaskFn task_fn, void *ctx) {
    if (task_fn == nullptr) {
      return;
    }
    if (num_threads <= 1) {
      task_fn(0, ctx);
      return;
    }

    std::unique_lock<std::mutex> dispatch_lock(dispatch_mu_, std::try_to_lock);
    if (!dispatch_lock.owns_lock()) {
      // Pool is busy in another concurrent call; execute reentrantly via
      // transient std::thread workers to avoid deadlocks.
      std::vector<std::thread> transient;
      transient.reserve(static_cast<size_t>(num_threads - 1));
      for (int32_t tid = 1; tid < num_threads; ++tid) {
        transient.emplace_back([task_fn, tid, ctx]() {
          SetWorkerThreadQoS();
          task_fn(tid, ctx);
        });
      }
      task_fn(0, ctx);
      for (auto &t : transient) {
        if (t.joinable()) {
          t.join();
        }
      }
      return;
    }

    {
      std::lock_guard<std::mutex> lock(wake_mu_);
      const size_t needed_workers = static_cast<size_t>(num_threads - 1);
      const uint64_t init_gen = generation_;
      while (workers_.size() < needed_workers) {
        const int32_t worker_tid = static_cast<int32_t>(workers_.size() + 1);
        workers_.emplace_back(&HandoffThreadPool::WorkerLoop_, this, worker_tid,
                              init_gen);
      }
      current_task_ = task_fn;
      current_ctx_ = ctx;
      active_threads_ = num_threads;
      remaining_.store(num_threads - 1, std::memory_order_release);
      ++generation_;
    }
    wake_cv_.notify_all();

    task_fn(0, ctx);

    for (int spin = 0; spin < 200; ++spin) {
      if (remaining_.load(std::memory_order_acquire) == 0) {
        return;
      }
      std::this_thread::yield();
    }
    if (remaining_.load(std::memory_order_acquire) != 0) {
      std::unique_lock<std::mutex> dlock(done_mu_);
      done_cv_.wait(dlock, [this]() {
        return remaining_.load(std::memory_order_acquire) == 0;
      });
    }
  }

private:
  void WorkerLoop_(int32_t worker_tid, uint64_t init_gen) {
    SetWorkerThreadQoS();
    uint64_t seen_gen = init_gen;
    while (true) {
      TLHandoffTaskFn task = nullptr;
      void *ctx = nullptr;
      {
        std::unique_lock<std::mutex> lock(wake_mu_);
        wake_cv_.wait(lock, [this, seen_gen]() {
          return shutdown_ || generation_ != seen_gen;
        });
        if (shutdown_) {
          return;
        }
        seen_gen = generation_;
        if (worker_tid < active_threads_) {
          task = current_task_;
          ctx = current_ctx_;
        }
      }

      if (task != nullptr) {
        task(worker_tid, ctx);
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> dlock(done_mu_);
          done_cv_.notify_one();
        }
      }
    }
  }

  std::mutex dispatch_mu_;
  std::mutex wake_mu_;
  std::condition_variable wake_cv_;
  std::mutex done_mu_;
  std::condition_variable done_cv_;

  std::vector<std::thread> workers_;
  TLHandoffTaskFn current_task_{nullptr};
  void *current_ctx_{nullptr};
  int32_t active_threads_{0};
  uint64_t generation_{0};
  bool shutdown_{false};
  std::atomic<int32_t> remaining_{0};
};

HandoffThreadPool &GetHandoffThreadPool() {
  static auto *pool = new HandoffThreadPool();
  return *pool;
}

} // namespace

extern "C" void TLHandoffParallelFor(int32_t num_threads,
                                     TLHandoffTaskFn task_fn, void *ctx) {
  GetHandoffThreadPool().Run(num_threads, task_fn, ctx);
}

namespace {

int64_t GetParallelForPtr() {
  return static_cast<int64_t>(
      reinterpret_cast<uintptr_t>(&TLHandoffParallelFor));
}

ffi::Map<ffi::String, int64_t> GetCpuHardwareInfo() {
  int64_t logical_cpus = 0;
  int64_t p_cores = 0;
  int64_t e_cores = 0;

#if defined(__APPLE__)
  logical_cpus = ReadSysctlInt64("hw.ncpu");
  p_cores = ReadSysctlInt64("hw.perflevel0.physicalcpu");
  e_cores = ReadSysctlInt64("hw.perflevel1.physicalcpu");
#endif

  if (logical_cpus <= 0) {
    logical_cpus = std::max<int64_t>(
        1, static_cast<int64_t>(std::thread::hardware_concurrency()));
  }
  if (p_cores <= 0) {
    p_cores = logical_cpus;
  }
  if (e_cores < 0) {
    e_cores = 0;
  }

  ffi::Map<ffi::String, int64_t> info;
  info.Set("logical_cpus", logical_cpus);
  info.Set("p_cores", p_cores);
  info.Set("e_cores", e_cores);
  return info;
}

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("tl.handoff.get_parallel_for_ptr", GetParallelForPtr)
      .def("tl.handoff.cpu_hardware_info", GetCpuHardwareInfo);
}

} // namespace handoff
} // namespace tl
} // namespace tvm
