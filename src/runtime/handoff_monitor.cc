/*!
 * \file runtime/handoff_monitor.cc
 * \brief GIL-free native C++ monitor/watchdog for adaptive CPU->Vulkan handoff.
 */

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/reflection/registry.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace tvm {
namespace tl {
namespace handoff {

namespace {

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
};

class MonitorSession {
public:
  explicit MonitorSession(MonitorConfig cfg) : cfg_(std::move(cfg)) {}

  ~MonitorSession() { Stop(); }

  MonitorSession(const MonitorSession &) = delete;
  MonitorSession &operator=(const MonitorSession &) = delete;

  void Start() { worker_ = std::thread(&MonitorSession::Run_, this); }

  MonitorTelemetry Stop() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_requested_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
    return telemetry_;
  }

private:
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

  void Run_() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    using Clock = std::chrono::steady_clock;
    const auto start_tp = Clock::now();
    auto elapsed_ms_since_start = [&start_tp]() -> double {
      return std::chrono::duration<double, std::milli>(Clock::now() - start_tp)
          .count();
    };

    if (cfg_.mode == "deadline") {
      if (cfg_.deadline_ms <= 0.0) {
        StoreVolatileInt32(cfg_.flag_ptr, 1);
        telemetry_.triggered = true;
        telemetry_.trigger_reason = "deadline";
        telemetry_.trigger_time_ms = elapsed_ms_since_start();
        return;
      }
      const auto deadline_tp =
          start_tp +
          std::chrono::duration_cast<Clock::duration>(
              std::chrono::duration<double, std::milli>(cfg_.deadline_ms));
      std::unique_lock<std::mutex> lock(mu_);
      if (!cv_.wait_until(lock, deadline_tp,
                          [this] { return stop_requested_; })) {
        StoreVolatileInt32(cfg_.flag_ptr, 1);
        telemetry_.triggered = true;
        telemetry_.trigger_reason = "deadline";
        telemetry_.trigger_time_ms = elapsed_ms_since_start();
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

    telemetry_.observed_rate = cfg_.cpu_rate_base;
    telemetry_.peak_slowdown = 1.0;

    if (last_progress >= cfg_.total_steps) {
      return;
    }

    const auto poll_dur = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double, std::milli>(cfg_.poll_interval_ms));
    auto next_tick = start_tp + poll_dur;

    std::unique_lock<std::mutex> lock(mu_);
    while (!stop_requested_) {
      if (cv_.wait_until(lock, next_tick, [this] { return stop_requested_; })) {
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
          StoreVolatileInt32(cfg_.flag_ptr, 1);
          telemetry_.triggered = true;
          telemetry_.trigger_reason = candidate_reason;
          telemetry_.trigger_time_ms = elapsed_ms;
          break;
        }
        suppression_reason =
            gpu_busy ? "suppressed_gpu_busy" : "suppressed_break_even";
      }
    }

    if (!telemetry_.triggered && !suppression_reason.empty()) {
      telemetry_.trigger_reason = suppression_reason;
    }
  }

  MonitorConfig cfg_;
  MonitorTelemetry telemetry_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_requested_{false};
  std::thread worker_;
};

struct MonitorRegistry {
  std::mutex mu;
  int64_t next_id{1};
  std::unordered_map<int64_t, std::unique_ptr<MonitorSession>> sessions;
};

MonitorRegistry &GetMonitorRegistry() {
  static auto *registry = new MonitorRegistry();
  return *registry;
}

int64_t StartMonitorPacked(const ffi::PackedArgs &args) {
  TVM_FFI_CHECK_EQ(args.size(), 22, ValueError)
      << "tl.handoff.start_monitor expects 22 arguments, got " << args.size();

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

  auto session = std::make_unique<MonitorSession>(std::move(cfg));
  session->Start();

  auto &registry = GetMonitorRegistry();
  std::lock_guard<std::mutex> lock(registry.mu);
  const int64_t session_id = registry.next_id++;
  registry.sessions.emplace(session_id, std::move(session));
  return session_id;
}

ffi::Map<ffi::String, ffi::Any> StopMonitor(int64_t session_id) {
  std::unique_ptr<MonitorSession> session;
  {
    auto &registry = GetMonitorRegistry();
    std::lock_guard<std::mutex> lock(registry.mu);
    auto it = registry.sessions.find(session_id);
    TVM_FFI_CHECK(it != registry.sessions.end(), ValueError)
        << "Unknown handoff monitor session_id: " << session_id;
    session = std::move(it->second);
    registry.sessions.erase(it);
  }

  const MonitorTelemetry t = session->Stop();
  ffi::Map<ffi::String, ffi::Any> out;
  out.Set("triggered", t.triggered);
  out.Set("trigger_reason", ffi::String(t.trigger_reason));
  out.Set("trigger_time_ms", t.trigger_time_ms);
  out.Set("observed_rate", t.observed_rate);
  out.Set("peak_slowdown", t.peak_slowdown);
  out.Set("est_cpu_rem_ms", t.est_cpu_rem_ms);
  out.Set("est_vk_rem_ms", t.est_vk_rem_ms);
  out.Set("poll_count", t.poll_count);
  return out;
}

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def_packed("tl.handoff.start_monitor",
                  [](ffi::PackedArgs args, ffi::Any *ret) {
                    *ret = StartMonitorPacked(args);
                  })
      .def("tl.handoff.stop_monitor", StopMonitor);
}

} // namespace handoff
} // namespace tl
} // namespace tvm
