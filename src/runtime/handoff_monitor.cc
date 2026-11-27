/*!
 * \file runtime/handoff_monitor.cc
 * \brief GIL-free native C++ monitor/watchdog with precise timing and C++ GPU
 *        overlap launch for adaptive CPU->Vulkan handoff.
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/device_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace tvm {
namespace tl {
namespace handoff {

namespace {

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

const ffi::Function &GetCopyFromBytesFn() {
  static const auto *fn = new ffi::Function(
      ffi::Function::GetGlobalRequired("runtime.TVMTensorCopyFromBytes"));
  return *fn;
}

const std::optional<ffi::Function> &GetSyncUmaFn() {
  static const auto *fn = new std::optional<ffi::Function>(
      ffi::Function::GetGlobal("tl.vulkan.sync_uma"));
  return *fn;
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

class ResidentMonitorWorker {
public:
  ResidentMonitorWorker() = default;

  ~ResidentMonitorWorker() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_requested_.store(true, std::memory_order_release);
      shutdown_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  ResidentMonitorWorker(const ResidentMonitorWorker &) = delete;
  ResidentMonitorWorker &operator=(const ResidentMonitorWorker &) = delete;

  void EnsureStarted(bool wait_ready = false) {
    std::unique_lock<std::mutex> lock(mu_);
    if (!started_) {
      started_ = true;
      worker_ = std::thread(&ResidentMonitorWorker::WorkerLoop_, this);
    }
    if (wait_ready) {
      done_cv_.wait(lock, [this]() { return ready_ || shutdown_; });
    }
  }

  void Arm(MonitorConfig cfg) {
    EnsureStarted(false);
    {
      std::lock_guard<std::mutex> lock(mu_);
      cfg_ = std::move(cfg);
      telemetry_ = MonitorTelemetry{};
      arm_tp_ = Clock::now();
      stop_requested_.store(false, std::memory_order_release);
      worker_done_.store(false, std::memory_order_release);
      done_ = false;
      ++generation_;
    }
    cv_.notify_one();
  }

  MonitorTelemetry StopAndCollect() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_requested_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    for (int spin = 0; spin < 200; ++spin) {
      if (worker_done_.load(std::memory_order_acquire)) {
        break;
      }
      CpuRelax();
    }
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this]() { return done_; });
    MonitorTelemetry out = std::move(telemetry_);
    telemetry_ = MonitorTelemetry{};
    // Release TVM FFI/Vulkan handles and raw pointers while the worker sits
    // idle.
    cfg_ = MonitorConfig{};
    return out;
  }

private:
  using Clock = std::chrono::steady_clock;

  int64_t ReadProgress_() const {
    if (cfg_.progress_ptr == nullptr || cfg_.progress_elem_bytes == 0) {
      return 0;
    }
    if (cfg_.progress_elem_bytes == 8) {
      return LoadVolatileInt64(
          static_cast<const volatile int64_t *>(cfg_.progress_ptr));
    }
    return static_cast<int64_t>(LoadVolatileInt32(
        static_cast<const volatile int32_t *>(cfg_.progress_ptr)));
  }

  // Hybrid sleep + microsecond tail-spin that eliminates macOS XNU timer
  // coalescing overshoot while remaining cancellable by StopAndCollect().
  bool WaitUntilPrecise_(std::unique_lock<std::mutex> &lock,
                         Clock::time_point target_tp) {
    constexpr auto kSpinWindow = std::chrono::microseconds(200);
    while (!stop_requested_.load(std::memory_order_acquire)) {
      const auto now = Clock::now();
      if (now >= target_tp) {
        return false;
      }
      const auto rem = target_tp - now;
      if (rem <= kSpinWindow) {
        lock.unlock();
        while (!stop_requested_.load(std::memory_order_acquire) &&
               Clock::now() < target_tp) {
          CpuRelax();
        }
        lock.lock();
        return stop_requested_.load(std::memory_order_acquire);
      }
      const auto sleep_dur =
          std::chrono::duration_cast<Clock::duration>(rem * 65 / 100);
      if (sleep_dur.count() <= 0) {
        continue;
      }
      if (cv_.wait_until(lock, now + sleep_dur, [this]() {
            return stop_requested_.load(std::memory_order_acquire);
          })) {
        return true;
      }
    }
    return true;
  }

  void OnPreemptTriggered_(double trigger_ms, const std::string &reason) {
    int32_t frozen_tail = -1;
    if (cfg_.next_tile_ptr != nullptr) {
      frozen_tail = AtomicFreezeNextTile(cfg_.next_tile_ptr, cfg_.cpu_tile_end);
      telemetry_.frozen_tail = frozen_tail;
    }
    StoreVolatileInt32(cfg_.flag_ptr, 1);
    telemetry_.triggered = true;
    telemetry_.trigger_reason = reason;
    telemetry_.trigger_time_ms = trigger_ms;

    if (cfg_.overlap_mode == "none") {
      return;
    }

    try {
      const DLDevice vk_dev{kDLVulkan, cfg_.vulkan_device_id};
      const bool do_upload = (cfg_.overlap_mode == "outer_staging" ||
                              cfg_.overlap_mode == "kloop_staging_upload") &&
                             !cfg_.upload_vk_tensors.empty();
      const bool do_outer_vk = (cfg_.overlap_mode == "outer_uma" ||
                                cfg_.overlap_mode == "outer_staging");

      if (cfg_.overlap_mode == "kloop_staging_upload" &&
          stop_requested_.load(std::memory_order_acquire) &&
          cfg_.next_tile_ptr != nullptr &&
          cfg_.cpu_tile_end >= cfg_.total_tiles &&
          frozen_tail >= cfg_.total_tiles) {
        return;
      }

      if (do_outer_vk) {
        const int32_t tail_start = (frozen_tail >= 0) ? frozen_tail : 0;
        if (tail_start >= cfg_.total_tiles) {
          return;
        }
      }

      if (do_upload) {
        const auto t_up0 = Clock::now();
        const auto &copy_fn = GetCopyFromBytesFn();
        const size_t n = cfg_.upload_vk_tensors.size();
        for (size_t i = 0; i < n; ++i) {
          const int64_t nbytes = cfg_.upload_nbytes[i];
          if (nbytes <= 0) {
            continue;
          }
          const ffi::Any vk_tensor_any = cfg_.upload_vk_tensors[i];
          void *host_ptr = reinterpret_cast<void *>(
              static_cast<uintptr_t>(cfg_.upload_host_addrs[i]));
          copy_fn(vk_tensor_any, host_ptr, nbytes);
        }
        tvm::runtime::DeviceAPI::Get(vk_dev)->StreamSync(vk_dev, nullptr);
        telemetry_.vk_upload_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t_up0)
                .count();
        telemetry_.inputs_uploaded = true;
      }

      if (do_outer_vk) {
        const int32_t tail_start = (frozen_tail >= 0) ? frozen_tail : 0;
        const int32_t gpu_tiles =
            std::max<int32_t>(0, cfg_.total_tiles - tail_start);
        if (gpu_tiles > 0 && cfg_.vk_fn.defined()) {
          const auto t_vk0 = Clock::now();
          std::vector<ffi::Any> hold_args;
          hold_args.reserve(cfg_.vk_base_args.size() + 2);
          for (size_t i = 0; i < cfg_.vk_base_args.size(); ++i) {
            hold_args.push_back(cfg_.vk_base_args[i]);
          }
          hold_args.emplace_back(static_cast<int64_t>(tail_start));
          hold_args.emplace_back(static_cast<int64_t>(gpu_tiles));

          std::vector<ffi::AnyView> arg_views;
          arg_views.reserve(hold_args.size());
          for (const auto &arg : hold_args) {
            arg_views.emplace_back(arg);
          }

          ffi::Any rv;
          cfg_.vk_fn.CallPacked(
              ffi::PackedArgs(arg_views.data(),
                              static_cast<int32_t>(arg_views.size())),
              &rv);

          if (cfg_.overlap_mode == "outer_uma") {
            if (const auto &sync_uma = GetSyncUmaFn()) {
              (*sync_uma)(cfg_.vulkan_device_id);
            } else {
              tvm::runtime::DeviceAPI::Get(vk_dev)->StreamSync(vk_dev, nullptr);
            }
          } else {
            tvm::runtime::DeviceAPI::Get(vk_dev)->StreamSync(vk_dev, nullptr);
          }
          telemetry_.vk_kernel_ms =
              std::chrono::duration<double, std::milli>(Clock::now() - t_vk0)
                  .count();
          telemetry_.overlapped_gpu = true;
        }
      }
    } catch (const std::exception &e) {
      telemetry_.overlap_error = e.what();
    }
  }

  void WorkerLoop_() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    {
      std::lock_guard<std::mutex> lock(mu_);
      ready_ = true;
    }
    done_cv_.notify_all();

    uint64_t seen_gen = 0;
    std::unique_lock<std::mutex> lock(mu_);
    while (true) {
      cv_.wait(lock, [this, seen_gen]() {
        return shutdown_ || generation_ != seen_gen;
      });
      if (shutdown_) {
        return;
      }
      seen_gen = generation_;
      const auto start_tp = arm_tp_;
      lock.unlock();

      if (!stop_requested_.load(std::memory_order_acquire)) {
        RunSession_(start_tp);
      }

      lock.lock();
      done_ = true;
      worker_done_.store(true, std::memory_order_release);
      done_cv_.notify_one();
    }
  }

  void RunSession_(Clock::time_point start_tp) {
    auto elapsed_ms_since_start = [&start_tp]() -> double {
      return std::chrono::duration<double, std::milli>(Clock::now() - start_tp)
          .count();
    };

    if (cfg_.mode == "deadline") {
      if (cfg_.deadline_ms <= 0.0) {
        OnPreemptTriggered_(elapsed_ms_since_start(), "deadline");
        return;
      }
      const auto deadline_tp =
          start_tp +
          std::chrono::duration_cast<Clock::duration>(
              std::chrono::duration<double, std::milli>(cfg_.deadline_ms));
      bool cancelled = false;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cancelled = WaitUntilPrecise_(lock, deadline_tp);
      }
      if (!cancelled) {
        OnPreemptTriggered_(elapsed_ms_since_start(), "deadline");
      }
      return;
    }

    const double effective_step_ms =
        (cfg_.cpu_rate_base > 0.0)
            ? (static_cast<double>(cfg_.progress_stride) / cfg_.cpu_rate_base)
            : 0.0;
    const double effective_stall_ms =
        std::max(cfg_.stall_threshold_ms,
                 cfg_.slowdown_threshold * effective_step_ms * 1.25);

    int64_t last_progress = ReadProgress_();
    double last_progress_change_ms = 0.0;
    bool seen_progress = (last_progress > 0);
    double rate_ref_ms = 0.0;
    int64_t rate_ref_prog = last_progress;
    double ewma_rate = cfg_.cpu_rate_base;
    int32_t slow_streak = 0;
    std::string suppression_reason;
    std::string pending_trigger_reason;
    double pending_trigger_ms = 0.0;

    telemetry_.observed_rate = cfg_.cpu_rate_base;
    telemetry_.peak_slowdown = 1.0;

    if (last_progress >= cfg_.total_steps) {
      return;
    }

    const auto poll_dur = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double, std::milli>(cfg_.poll_interval_ms));
    auto next_tick = start_tp + poll_dur;

    std::unique_lock<std::mutex> lock(mu_);
    while (!stop_requested_.load(std::memory_order_acquire)) {
      if (WaitUntilPrecise_(lock, next_tick)) {
        break;
      }
      const auto now = Clock::now();
      next_tick += poll_dur;
      if (next_tick < now) {
        next_tick = now + poll_dur;
      }

      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(now - start_tp).count();
      ++telemetry_.poll_count;

      const int64_t cur_prog = ReadProgress_();
      if (cur_prog >= cfg_.total_steps) {
        break;
      }
      if (cur_prog > last_progress) {
        last_progress = cur_prog;
        last_progress_change_ms = elapsed_ms;
      }

      const int64_t rem_steps =
          std::max<int64_t>(0, cfg_.total_steps - cur_prog);
      const double rem_frac = static_cast<double>(rem_steps) /
                              static_cast<double>(cfg_.total_steps);
      const double stall_ms = elapsed_ms - last_progress_change_ms;

      double cur_rate = ewma_rate;
      bool rate_updated = false;
      if (!seen_progress) {
        if (cur_prog > 0) {
          // Anchor rate estimation after kernel entry so wrapper overhead is
          // excluded from CPU throughput measurements.
          seen_progress = true;
          rate_ref_ms = elapsed_ms;
          rate_ref_prog = cur_prog;
        }
      } else if (cur_prog > rate_ref_prog &&
                 (elapsed_ms - rate_ref_ms) >= 0.4 * cfg_.poll_interval_ms) {
        const double dt = elapsed_ms - rate_ref_ms;
        const int64_t dp = cur_prog - rate_ref_prog;
        const double inst_rate = static_cast<double>(dp) / dt;
        ewma_rate = 0.45 * inst_rate + 0.55 * ewma_rate;
        cur_rate = ewma_rate;
        rate_ref_ms = elapsed_ms;
        rate_ref_prog = cur_prog;
        rate_updated = true;
      }

      if (!rate_updated &&
          stall_ms >= std::max(cfg_.poll_interval_ms * 1.5,
                               effective_step_ms * cfg_.slowdown_threshold)) {
        const double cap_rate =
            std::max(1.0, static_cast<double>(cfg_.progress_stride)) /
            std::max(stall_ms, 1e-3);
        cur_rate = std::min(ewma_rate, cap_rate);
      }

      const double slowdown_ratio = (cfg_.cpu_rate_base > 0.0 && cur_rate > 0.0)
                                        ? (cfg_.cpu_rate_base / cur_rate)
                                        : 1.0;
      telemetry_.observed_rate = cur_rate;
      if (seen_progress || stall_ms >= effective_stall_ms) {
        telemetry_.peak_slowdown =
            std::max(telemetry_.peak_slowdown, slowdown_ratio);
      }

      const bool gpu_busy = (cfg_.gpu_busy_ptr != nullptr &&
                             LoadVolatileInt32(cfg_.gpu_busy_ptr) != 0);
      const double vk_rem_ms =
          cfg_.vk_fixed_ms +
          cfg_.vk_full_ms * rem_frac * cfg_.gpu_slowdown_ema +
          (gpu_busy ? cfg_.gpu_busy_penalty_ms : 0.0);
      const double cpu_rem_ms =
          (cur_rate > 1e-9) ? (static_cast<double>(rem_steps) / cur_rate) : 1e9;
      telemetry_.est_cpu_rem_ms = cpu_rem_ms;
      telemetry_.est_vk_rem_ms = vk_rem_ms;

      if (elapsed_ms < cfg_.warmup_observe_ms &&
          !(cfg_.mode == "cost_optimal" && cfg_.warmup_observe_ms <= 0.0)) {
        continue;
      }

      const bool profitable = (rem_frac >= cfg_.min_remaining_fraction) &&
                              (cpu_rem_ms > vk_rem_ms + cfg_.min_savings_ms);

      const bool is_stall = (stall_ms >= effective_stall_ms);
      const bool is_slow =
          seen_progress && (slowdown_ratio >= cfg_.slowdown_threshold);
      if (is_slow || is_stall) {
        ++slow_streak;
      } else {
        slow_streak = 0;
      }

      bool policy_wants_preempt = false;
      std::string candidate_reason;
      if (cfg_.mode == "slowdown") {
        if (is_stall) {
          policy_wants_preempt = true;
          candidate_reason = "stall";
        } else if (slow_streak >= cfg_.consecutive_slow_polls) {
          policy_wants_preempt = true;
          candidate_reason = "slowdown";
        }
      } else if (cfg_.mode == "sla") {
        if (cfg_.sla_ms > 0.0 && (elapsed_ms + cpu_rem_ms) > cfg_.sla_ms) {
          policy_wants_preempt = true;
          candidate_reason = "sla_violation";
        } else if (is_stall) {
          policy_wants_preempt = true;
          candidate_reason = "stall";
        } else if (slow_streak >= cfg_.consecutive_slow_polls) {
          policy_wants_preempt = true;
          candidate_reason = "slowdown";
        }
      } else if (cfg_.mode == "cost_optimal") {
        policy_wants_preempt = true;
        candidate_reason = "cost_optimal";
      }

      if (policy_wants_preempt) {
        if (profitable) {
          pending_trigger_reason = candidate_reason;
          pending_trigger_ms = elapsed_ms;
          break;
        }
        suppression_reason =
            gpu_busy ? "suppressed_gpu_busy" : "suppressed_break_even";
      }
    }
    lock.unlock();

    if (!pending_trigger_reason.empty()) {
      OnPreemptTriggered_(pending_trigger_ms, pending_trigger_reason);
    } else if (!telemetry_.triggered && !suppression_reason.empty()) {
      telemetry_.trigger_reason = suppression_reason;
    }
  }

  MonitorConfig cfg_;
  MonitorTelemetry telemetry_;
  Clock::time_point arm_tp_{};
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> worker_done_{false};
  uint64_t generation_{0};
  bool started_{false};
  bool ready_{false};
  bool done_{true};
  bool shutdown_{false};
  std::thread worker_;
};

constexpr size_t kMaxIdleMonitorWorkers = 4;

struct MonitorRegistry {
  std::mutex mu;
  int64_t next_id{1};
  std::vector<std::unique_ptr<ResidentMonitorWorker>> idle_workers;
  std::unordered_map<int64_t, std::unique_ptr<ResidentMonitorWorker>>
      active_sessions;
  int64_t total_spawns{0};
  int64_t total_reuses{0};
};

MonitorRegistry &GetMonitorRegistry() {
  static auto *registry = new MonitorRegistry();
  return *registry;
}

void ParseOverlapConfig(const ffi::Map<ffi::String, ffi::Any> &overlap_map,
                        MonitorConfig *cfg) {
  if (auto opt_mode = overlap_map.Get(ffi::String("mode"))) {
    cfg->overlap_mode = std::string(opt_mode->cast<ffi::String>());
  }
  TVM_FFI_CHECK(cfg->overlap_mode == "none" ||
                    cfg->overlap_mode == "outer_uma" ||
                    cfg->overlap_mode == "outer_staging" ||
                    cfg->overlap_mode == "kloop_staging_upload",
                ValueError)
      << "Invalid handoff overlap mode: " << cfg->overlap_mode;

  if (auto opt_next = overlap_map.Get(ffi::String("next_tile_addr"))) {
    const int64_t addr = opt_next->cast<int64_t>();
    cfg->next_tile_ptr =
        addr != 0 ? reinterpret_cast<int32_t *>(static_cast<uintptr_t>(addr))
                  : nullptr;
  }
  if (auto opt_end = overlap_map.Get(ffi::String("cpu_tile_end"))) {
    cfg->cpu_tile_end = opt_end->cast<int32_t>();
  }
  if (auto opt_tot = overlap_map.Get(ffi::String("total_tiles"))) {
    cfg->total_tiles = opt_tot->cast<int32_t>();
  }
  if (auto opt_dev = overlap_map.Get(ffi::String("vulkan_device_id"))) {
    cfg->vulkan_device_id = opt_dev->cast<int32_t>();
  }
  if (auto opt_fn = overlap_map.Get(ffi::String("vk_fn"))) {
    if (auto opt_real = opt_fn->try_cast<ffi::Function>()) {
      cfg->vk_fn = *opt_real;
    }
  }
  if (auto opt_args = overlap_map.Get(ffi::String("vk_base_args"))) {
    cfg->vk_base_args = opt_args->cast<ffi::Array<ffi::Any>>();
  }
  if (auto opt_vk = overlap_map.Get(ffi::String("upload_vk_tensors"))) {
    cfg->upload_vk_tensors = opt_vk->cast<ffi::Array<ffi::Any>>();
  }
  if (auto opt_addrs = overlap_map.Get(ffi::String("upload_host_addrs"))) {
    cfg->upload_host_addrs = opt_addrs->cast<ffi::Array<int64_t>>();
  }
  if (auto opt_bytes = overlap_map.Get(ffi::String("upload_nbytes"))) {
    cfg->upload_nbytes = opt_bytes->cast<ffi::Array<int64_t>>();
  }

  TVM_FFI_CHECK_EQ(cfg->upload_vk_tensors.size(), cfg->upload_host_addrs.size(),
                   ValueError)
      << "upload_vk_tensors and upload_host_addrs length mismatch";
  TVM_FFI_CHECK_EQ(cfg->upload_vk_tensors.size(), cfg->upload_nbytes.size(),
                   ValueError)
      << "upload_vk_tensors and upload_nbytes length mismatch";
}

int64_t StartMonitorPacked(const ffi::PackedArgs &args) {
  TVM_FFI_CHECK(args.size() == 22 || args.size() == 23, ValueError)
      << "tl.handoff.start_monitor expects 22 or 23 arguments, got "
      << args.size();

  const int64_t flag_addr = args[0].cast<int64_t>();
  const int64_t progress_addr = args[1].cast<int64_t>();
  const int32_t progress_elem_bytes = args[2].cast<int32_t>();
  const int64_t gpu_busy_addr = args[3].cast<int64_t>();
  const std::string mode = std::string(args[4].cast<ffi::String>());
  const int64_t total_steps = args[5].cast<int64_t>();
  const int64_t progress_stride = args[6].cast<int64_t>();
  const double deadline_ms = args[7].cast<double>();
  const double sla_ms = args[8].cast<double>();
  const double poll_interval_ms = args[9].cast<double>();
  const double warmup_observe_ms = args[10].cast<double>();
  const double window_ms = args[11].cast<double>();
  const double cpu_rate_base = args[12].cast<double>();
  const double vk_fixed_ms = args[13].cast<double>();
  const double vk_full_ms = args[14].cast<double>();
  const double gpu_slowdown_ema = args[15].cast<double>();
  const double gpu_busy_penalty_ms = args[16].cast<double>();
  const double slowdown_threshold = args[17].cast<double>();
  const int32_t consecutive_slow_polls = args[18].cast<int32_t>();
  const double stall_threshold_ms = args[19].cast<double>();
  const double min_savings_ms = args[20].cast<double>();
  const double min_remaining_fraction = args[21].cast<double>();

  TVM_FFI_CHECK(flag_addr != 0, ValueError)
      << "tl.handoff.start_monitor requires a non-null preempt_flag pointer";
  TVM_FFI_CHECK(mode == "deadline" || mode == "slowdown" || mode == "sla" ||
                    mode == "cost_optimal",
                ValueError)
      << "Invalid handoff monitor mode: " << mode;
  TVM_FFI_CHECK(progress_elem_bytes == 0 || progress_elem_bytes == 4 ||
                    progress_elem_bytes == 8,
                ValueError)
      << "progress_elem_bytes must be 0, 4, or 8, got " << progress_elem_bytes;
  if (mode != "deadline") {
    TVM_FFI_CHECK(progress_addr != 0 &&
                      (progress_elem_bytes == 4 || progress_elem_bytes == 8),
                  ValueError)
        << "Adaptive handoff mode '" << mode
        << "' requires a valid progress pointer and 4/8-byte element width";
    TVM_FFI_CHECK(total_steps > 0, ValueError)
        << "total_steps must be positive, got " << total_steps;
  }

  MonitorConfig cfg;
  cfg.flag_ptr =
      reinterpret_cast<volatile int32_t *>(static_cast<uintptr_t>(flag_addr));
  cfg.progress_ptr = progress_addr != 0
                         ? reinterpret_cast<const volatile void *>(
                               static_cast<uintptr_t>(progress_addr))
                         : nullptr;
  cfg.progress_elem_bytes = progress_elem_bytes;
  cfg.gpu_busy_ptr = gpu_busy_addr != 0
                         ? reinterpret_cast<const volatile int32_t *>(
                               static_cast<uintptr_t>(gpu_busy_addr))
                         : nullptr;
  cfg.mode = mode;
  cfg.total_steps = std::max<int64_t>(1, total_steps);
  cfg.progress_stride = std::max<int64_t>(1, progress_stride);
  cfg.deadline_ms = deadline_ms;
  cfg.sla_ms = sla_ms;
  cfg.poll_interval_ms = std::max(0.1, poll_interval_ms);
  cfg.warmup_observe_ms = std::max(0.0, warmup_observe_ms);
  cfg.window_ms = std::max(cfg.poll_interval_ms, window_ms);
  cfg.cpu_rate_base = std::max(0.0, cpu_rate_base);
  cfg.vk_fixed_ms = std::max(0.0, vk_fixed_ms);
  cfg.vk_full_ms = std::max(0.0, vk_full_ms);
  cfg.gpu_slowdown_ema = std::max(0.1, gpu_slowdown_ema);
  cfg.gpu_busy_penalty_ms = std::max(0.0, gpu_busy_penalty_ms);
  cfg.slowdown_threshold = std::max(1.01, slowdown_threshold);
  cfg.consecutive_slow_polls = std::max<int32_t>(1, consecutive_slow_polls);
  cfg.stall_threshold_ms = std::max(0.1, stall_threshold_ms);
  cfg.min_savings_ms = min_savings_ms;
  cfg.min_remaining_fraction = std::clamp(min_remaining_fraction, 0.0, 1.0);

  if (args.size() == 23 &&
      args[22].type_index() != ffi::TypeIndex::kTVMFFINone) {
    ParseOverlapConfig(args[22].cast<ffi::Map<ffi::String, ffi::Any>>(), &cfg);
  }

  auto &registry = GetMonitorRegistry();
  std::unique_ptr<ResidentMonitorWorker> worker;
  int64_t session_id = 0;
  bool reused = false;
  {
    std::lock_guard<std::mutex> lock(registry.mu);
    session_id = registry.next_id++;
    if (!registry.idle_workers.empty()) {
      worker = std::move(registry.idle_workers.back());
      registry.idle_workers.pop_back();
      ++registry.total_reuses;
      reused = true;
    } else {
      ++registry.total_spawns;
    }
  }
  if (!reused) {
    worker = std::make_unique<ResidentMonitorWorker>();
  }
  worker->Arm(std::move(cfg));
  {
    std::lock_guard<std::mutex> lock(registry.mu);
    registry.active_sessions.emplace(session_id, std::move(worker));
  }
  return session_id;
}

ffi::Map<ffi::String, ffi::Any> StopMonitor(int64_t session_id) {
  std::unique_ptr<ResidentMonitorWorker> worker;
  {
    auto &registry = GetMonitorRegistry();
    std::lock_guard<std::mutex> lock(registry.mu);
    auto it = registry.active_sessions.find(session_id);
    TVM_FFI_CHECK(it != registry.active_sessions.end(), ValueError)
        << "Unknown handoff monitor session_id: " << session_id;
    worker = std::move(it->second);
    registry.active_sessions.erase(it);
  }

  const MonitorTelemetry t = worker->StopAndCollect();
  {
    auto &registry = GetMonitorRegistry();
    std::lock_guard<std::mutex> lock(registry.mu);
    if (registry.idle_workers.size() < kMaxIdleMonitorWorkers) {
      registry.idle_workers.push_back(std::move(worker));
    }
  }
  // Drop any worker beyond kMaxIdleMonitorWorkers outside registry.mu so
  // ~ResidentMonitorWorker() (worker_.join()) never stalls other callers.
  ffi::Map<ffi::String, ffi::Any> out;
  out.Set("triggered", t.triggered);
  out.Set("trigger_reason", ffi::String(t.trigger_reason));
  out.Set("trigger_time_ms", t.trigger_time_ms);
  out.Set("observed_rate", t.observed_rate);
  out.Set("peak_slowdown", t.peak_slowdown);
  out.Set("est_cpu_rem_ms", t.est_cpu_rem_ms);
  out.Set("est_vk_rem_ms", t.est_vk_rem_ms);
  out.Set("poll_count", t.poll_count);
  out.Set("overlapped_gpu", t.overlapped_gpu);
  out.Set("inputs_uploaded", t.inputs_uploaded);
  out.Set("frozen_tail", static_cast<int64_t>(t.frozen_tail));
  out.Set("vk_upload_ms", t.vk_upload_ms);
  out.Set("vk_kernel_ms", t.vk_kernel_ms);
  out.Set("overlap_error", ffi::String(t.overlap_error));
  return out;
}

int64_t WarmupMonitor(int32_t count) {
  const size_t target = static_cast<size_t>(std::clamp<int32_t>(
      count, 1, static_cast<int32_t>(kMaxIdleMonitorWorkers)));
  auto &registry = GetMonitorRegistry();
  size_t needed = 0;
  {
    std::lock_guard<std::mutex> lock(registry.mu);
    const size_t current =
        registry.idle_workers.size() + registry.active_sessions.size();
    if (current >= target) {
      return static_cast<int64_t>(registry.idle_workers.size());
    }
    needed = target - current;
  }

  std::vector<std::unique_ptr<ResidentMonitorWorker>> created;
  created.reserve(needed);
  for (size_t i = 0; i < needed; ++i) {
    auto worker = std::make_unique<ResidentMonitorWorker>();
    worker->EnsureStarted(true);
    created.push_back(std::move(worker));
  }

  std::lock_guard<std::mutex> lock(registry.mu);
  for (auto &worker : created) {
    if (registry.idle_workers.size() < kMaxIdleMonitorWorkers) {
      registry.idle_workers.push_back(std::move(worker));
      ++registry.total_spawns;
    }
  }
  return static_cast<int64_t>(registry.idle_workers.size());
}

ffi::Map<ffi::String, int64_t> GetMonitorStats() {
  auto &registry = GetMonitorRegistry();
  std::lock_guard<std::mutex> lock(registry.mu);
  ffi::Map<ffi::String, int64_t> stats;
  stats.Set("resident_idle",
            static_cast<int64_t>(registry.idle_workers.size()));
  stats.Set("active_sessions",
            static_cast<int64_t>(registry.active_sessions.size()));
  stats.Set("total_spawns", registry.total_spawns);
  stats.Set("total_reuses", registry.total_reuses);
  return stats;
}

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def_packed("tl.handoff.start_monitor",
                  [](ffi::PackedArgs args, ffi::Any *ret) {
                    *ret = StartMonitorPacked(args);
                  })
      .def("tl.handoff.stop_monitor", StopMonitor)
      .def("tl.handoff.warmup_monitor", WarmupMonitor)
      .def("tl.handoff.monitor_stats", GetMonitorStats);
}

} // namespace handoff
} // namespace tl
} // namespace tvm
