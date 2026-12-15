/*!
 * \file runtime/handoff_pipeline.cc
 * \brief Native C++ UMA pipeline runner eliminating Python dispatch overhead.
 */

#include "handoff_internal.h"

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {
namespace handoff {

namespace {

using Clock = std::chrono::steady_clock;
using CpuArgvFn = int32_t (*)(const uint64_t *);

struct PolicyConfig {
  std::string mode{"slowdown"};
  double sla_ms{0.0};
  double deadline_ms{0.0};
  double poll_interval_ms{0.5};
  double warmup_observe_ms{1.0};
  double window_ms{1.5};
  double slowdown_threshold{1.35};
  int32_t consecutive_slow_polls{2};
  double stall_threshold_ms{2.0};
  double min_savings_ms{0.5};
  double min_remaining_fraction{0.02};
  double min_cpu_ms_for_handoff{1.0};
  double gpu_busy_penalty_ms{1e6};
  bool enable_online_gpu_ema{true};
  bool use_native_monitor{true};
};

PolicyConfig ParsePolicyMap(const ffi::Map<ffi::String, ffi::Any> &m) {
  PolicyConfig p;
  if (auto opt = m.Get(ffi::String("mode"))) {
    p.mode = std::string(opt->cast<ffi::String>());
  }
  if (auto opt = m.Get(ffi::String("sla_ms"))) {
    if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
      p.sla_ms = opt->cast<double>();
    }
  }
  if (auto opt = m.Get(ffi::String("deadline_ms"))) {
    if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
      p.deadline_ms = opt->cast<double>();
    }
  }
  if (auto opt = m.Get(ffi::String("poll_interval_ms"))) {
    p.poll_interval_ms = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("warmup_observe_ms"))) {
    p.warmup_observe_ms = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("window_ms"))) {
    p.window_ms = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("slowdown_threshold"))) {
    p.slowdown_threshold = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("consecutive_slow_polls"))) {
    p.consecutive_slow_polls = opt->cast<int32_t>();
  }
  if (auto opt = m.Get(ffi::String("stall_threshold_ms"))) {
    p.stall_threshold_ms = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("min_savings_ms"))) {
    p.min_savings_ms = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("min_remaining_fraction"))) {
    p.min_remaining_fraction = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("min_cpu_ms_for_handoff"))) {
    p.min_cpu_ms_for_handoff = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("gpu_busy_penalty_ms"))) {
    p.gpu_busy_penalty_ms = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("enable_online_gpu_ema"))) {
    p.enable_online_gpu_ema = opt->cast<bool>();
  }
  if (auto opt = m.Get(ffi::String("use_native_monitor"))) {
    p.use_native_monitor = opt->cast<bool>();
  }
  return p;
}

struct CostModelState {
  bool calibrated{false};
  int64_t total_steps{1};
  double cpu_base_ms{1.0};
  double vk_fixed_ms{0.0};
  double vk_full_ms{0.0};
  double gpu_slowdown_ema{1.0};
  int64_t num_gpu_observations{0};

  double CpuRateStepsPerMs() const {
    return static_cast<double>(total_steps) / std::max(0.001, cpu_base_ms);
  }

  double EstimateVkRemainingMs(double remaining_fraction,
                               double gpu_penalty_ms = 0.0) const {
    if (remaining_fraction <= 0.0) {
      return 0.0;
    }
    const double rem_frac = std::clamp(remaining_fraction, 0.0, 1.0);
    return vk_fixed_ms + vk_full_ms * rem_frac * gpu_slowdown_ema +
           std::max(0.0, gpu_penalty_ms);
  }

  void UpdateGpuObservation(double remaining_fraction,
                            double observed_vk_total_ms, double alpha = 0.3) {
    if (remaining_fraction < 0.1 || vk_full_ms <= 0.1) {
      return;
    }
    const double expected_var = vk_full_ms * std::min(1.0, remaining_fraction);
    const double actual_var =
        std::max(0.05, observed_vk_total_ms - vk_fixed_ms);
    const double ratio = std::clamp(actual_var / expected_var, 0.5, 10.0);
    const double a = std::clamp(alpha, 0.0, 1.0);
    gpu_slowdown_ema =
        std::clamp(a * ratio + (1.0 - a) * gpu_slowdown_ema, 0.5, 10.0);
    ++num_gpu_observations;
  }
};

struct ControlBuffers {
  int32_t flag{0};
  int32_t completed{0};
  int32_t next_tile{0};
  int32_t completed_k{0};
  int64_t progress{0};
  std::vector<int32_t> worker_state;
};

struct NativeOp {
  std::string name;
  CpuArgvFn cpu_argv_fn{nullptr};
  uintptr_t parallel_for_ptr{0};
  ffi::Function vk_fn{nullptr};
  bool vk_available{false};
  bool multicore_enabled{false};
  bool kloop_enabled{false};
  int32_t default_num_cpu_threads{1};
  int32_t total_tiles{1};
  int64_t total_steps{1};
  int64_t progress_stride{1};
  int32_t num_k_steps{1};
  int32_t n_orig_params{0};
  int32_t n_states{0};

  std::vector<uint8_t> param_is_scalar;
  std::vector<std::string> param_dtypes;
  std::unordered_map<std::string, int32_t> scalar_name_to_idx;

  // ABI index offsets into cpu_argv for dynamically updated control arguments.
  int32_t cpu_tile_end_idx{-1};
  int32_t k_split_tile_idx{-1};
  int32_t k_split_step_idx{-1};
  int32_t active_threads_idx{-1};

  std::vector<uint64_t> cpu_argv;
  std::vector<ffi::Any> vk_base_args;
  std::vector<ffi::Any> partial_vks;
  ffi::Any resume_meta_vk;
  int32_t *resume_meta_host_ptr{nullptr};
  std::vector<ffi::Any> vk_call_hold;
  std::vector<ffi::AnyView> vk_arg_views;

  bool has_default_policy{false};
  PolicyConfig default_policy;
  CostModelState cost;
  ControlBuffers ctrl;
};

struct RuntimeConfig {
  int32_t vulkan_device_id{0};
  double sticky_enter_slowdown{1.35};
  double sticky_exit_slowdown{1.20};
  int64_t sticky_enter_preemptions{1};
  int64_t min_sticky_ops{2};
  double sticky_cooldown_ms{15.0};
  double max_sticky_cooldown_ms{100.0};
  int64_t recovery_confirm_probes{1};
  double ema_alpha{0.35};
  double gpu_degraded_threshold{2.5};
  double gpu_recovery_threshold{1.75};
  double gpu_cooldown_ms{200.0};
  double max_gpu_cooldown_ms{2000.0};
  double gpu_ema_alpha{0.3};
  double min_gpu_ema_vk_ms{2.0};
  bool enable_batch_gpu_ema{true};
  bool enable_gpu_recovery{true};
  std::string gpu_fallback_mode{"threshold"};
  bool has_max_vulkan_batch_expected_ms{false};
  double max_vulkan_batch_expected_ms{0.0};
  bool batch_vulkan_ops{true};
  bool sticky_on_deadline{false};
  bool has_sticky_enter_slow_ops{false};
  int64_t sticky_enter_slow_ops{0};
};

struct RuntimeState {
  std::string state{"cpu"};
  std::string gpu_state{"healthy"};
  double cpu_slowdown_ema{1.0};
  double gpu_slowdown_ema{1.0};
  int64_t consecutive_preemptions{0};
  int64_t consecutive_slow_ops{0};
  int64_t sticky_ops_done{0};
  double sticky_enter_ts{0.0};
  int64_t backoff_level{0};
  int64_t healthy_probe_streak{0};
  double gpu_degraded_ts{0.0};
  int64_t gpu_backoff_level{0};
  int64_t total_ops_executed{0};
  int64_t total_gpu_sticky_ops{0};
  int64_t total_preemptions{0};
  int64_t total_recoveries{0};
  int64_t total_gpu_degradations{0};
  int64_t total_gpu_recoveries{0};
  int64_t total_gpu_probes{0};
};

RuntimeState ParseRuntimeStateMap(const ffi::Map<ffi::String, ffi::Any> &m) {
  RuntimeState rt;
  if (auto opt = m.Get(ffi::String("state"))) {
    rt.state = std::string(opt->cast<ffi::String>());
  }
  if (auto opt = m.Get(ffi::String("gpu_state"))) {
    rt.gpu_state = std::string(opt->cast<ffi::String>());
  }
  if (auto opt = m.Get(ffi::String("cpu_slowdown_ema"))) {
    rt.cpu_slowdown_ema = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("gpu_slowdown_ema"))) {
    rt.gpu_slowdown_ema = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("consecutive_preemptions"))) {
    rt.consecutive_preemptions = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("consecutive_slow_ops"))) {
    rt.consecutive_slow_ops = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("sticky_ops_done"))) {
    rt.sticky_ops_done = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("sticky_enter_ts"))) {
    rt.sticky_enter_ts = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("backoff_level"))) {
    rt.backoff_level = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("healthy_probe_streak"))) {
    rt.healthy_probe_streak = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("gpu_degraded_ts"))) {
    rt.gpu_degraded_ts = opt->cast<double>();
  }
  if (auto opt = m.Get(ffi::String("gpu_backoff_level"))) {
    rt.gpu_backoff_level = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("total_ops_executed"))) {
    rt.total_ops_executed = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("total_gpu_sticky_ops"))) {
    rt.total_gpu_sticky_ops = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("total_preemptions"))) {
    rt.total_preemptions = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("total_recoveries"))) {
    rt.total_recoveries = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("total_gpu_degradations"))) {
    rt.total_gpu_degradations = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("total_gpu_recoveries"))) {
    rt.total_gpu_recoveries = opt->cast<int64_t>();
  }
  if (auto opt = m.Get(ffi::String("total_gpu_probes"))) {
    rt.total_gpu_probes = opt->cast<int64_t>();
  }
  return rt;
}

ffi::Map<ffi::String, ffi::Any> SerializeRuntimeState(const RuntimeState &rt) {
  ffi::Map<ffi::String, ffi::Any> out;
  out.Set("state", ffi::String(rt.state));
  out.Set("gpu_state", ffi::String(rt.gpu_state));
  out.Set("cpu_slowdown_ema", rt.cpu_slowdown_ema);
  out.Set("gpu_slowdown_ema", rt.gpu_slowdown_ema);
  out.Set("consecutive_preemptions", rt.consecutive_preemptions);
  out.Set("consecutive_slow_ops", rt.consecutive_slow_ops);
  out.Set("sticky_ops_done", rt.sticky_ops_done);
  out.Set("sticky_enter_ts", rt.sticky_enter_ts);
  out.Set("backoff_level", rt.backoff_level);
  out.Set("healthy_probe_streak", rt.healthy_probe_streak);
  out.Set("gpu_degraded_ts", rt.gpu_degraded_ts);
  out.Set("gpu_backoff_level", rt.gpu_backoff_level);
  out.Set("total_ops_executed", rt.total_ops_executed);
  out.Set("total_gpu_sticky_ops", rt.total_gpu_sticky_ops);
  out.Set("total_preemptions", rt.total_preemptions);
  out.Set("total_recoveries", rt.total_recoveries);
  out.Set("total_gpu_degradations", rt.total_gpu_degradations);
  out.Set("total_gpu_recoveries", rt.total_gpu_recoveries);
  out.Set("total_gpu_probes", rt.total_gpu_probes);
  return out;
}

struct VkBatchAccum {
  Clock::time_point start_tp{};
  double expected_var_ms{0.0};
  double expected_cpu_ms{0.0};
  double fixed_ms{0.0};
  int64_t op_count{0};
  bool valid{false};

  void Clear() {
    start_tp = Clock::time_point{};
    expected_var_ms = 0.0;
    expected_cpu_ms = 0.0;
    fixed_ms = 0.0;
    op_count = 0;
    valid = false;
  }
};

struct OpOverride {
  bool present{false};
  bool has_tile_split{false};
  int32_t tile_split{0};
  bool has_k_split{false};
  int32_t k_split{0};
  bool has_preempt_after_ms{false};
  double preempt_after_ms{0.0};
  bool has_start_device{false};
  std::string start_device;
  bool has_trigger_reason_override{false};
  std::string trigger_reason_override;
  bool has_defer_vulkan_sync{false};
  bool defer_vulkan_sync{false};
  bool has_overlap_gpu{false};
  bool overlap_gpu{true};
  bool has_policy{false};
  PolicyConfig policy;
  std::vector<std::pair<int32_t, ffi::Any>> scalars;

  bool HasManualOverride() const {
    return has_tile_split || has_k_split || has_preempt_after_ms ||
           has_start_device;
  }
};

struct InterruptedWorker {
  int32_t pid;
  int32_t k_val;
  int32_t slot_id;
};

struct SavedScalar {
  int32_t op_idx;
  int32_t param_idx;
  uint64_t cpu_u64;
  ffi::Any vk_val;
};

inline void EncodeScalarValue(const std::string &dtype, const ffi::Any &val,
                              uint64_t *out_cpu_u64, ffi::Any *out_vk_any) {
  if (dtype == "float32" || dtype == "float16") {
    double dv = 0.0;
    if (auto opt_i = val.try_cast<int64_t>()) {
      dv = static_cast<double>(*opt_i);
    } else {
      dv = val.cast<double>();
    }
    const float fv = static_cast<float>(dv);
    uint32_t u = 0;
    std::memcpy(&u, &fv, sizeof(u));
    *out_cpu_u64 = static_cast<uint64_t>(u);
    *out_vk_any = ffi::Any(dv);
    return;
  }
  if (dtype == "float64") {
    double dv = 0.0;
    if (auto opt_i = val.try_cast<int64_t>()) {
      dv = static_cast<double>(*opt_i);
    } else {
      dv = val.cast<double>();
    }
    uint64_t u = 0;
    std::memcpy(&u, &dv, sizeof(u));
    *out_cpu_u64 = u;
    *out_vk_any = ffi::Any(dv);
    return;
  }
  if (dtype == "bool") {
    bool bv = false;
    if (auto opt_b = val.try_cast<bool>()) {
      bv = *opt_b;
    } else if (auto opt_i = val.try_cast<int64_t>()) {
      bv = (*opt_i != 0);
    } else {
      bv = (val.cast<double>() != 0.0);
    }
    *out_cpu_u64 = bv ? 1ULL : 0ULL;
    *out_vk_any = ffi::Any(bv);
    return;
  }
  int64_t iv = 0;
  if (auto opt_i = val.try_cast<int64_t>()) {
    iv = *opt_i;
  } else if (auto opt_b = val.try_cast<bool>()) {
    iv = *opt_b ? 1 : 0;
  } else {
    iv = static_cast<int64_t>(val.cast<double>());
  }
  *out_cpu_u64 = static_cast<uint64_t>(iv);
  *out_vk_any = ffi::Any(iv);
}

inline double EffectiveCooldownMs(const RuntimeConfig &cfg,
                                  const RuntimeState &rt) {
  if (cfg.sticky_cooldown_ms <= 0.0) {
    return 0.0;
  }
  const int exp = static_cast<int>(std::min<int64_t>(rt.backoff_level, 60));
  return std::min(cfg.max_sticky_cooldown_ms,
                  std::ldexp(cfg.sticky_cooldown_ms, exp));
}

inline bool CooldownReadyForProbe(const RuntimeConfig &cfg,
                                  const RuntimeState &rt, double now_s,
                                  int64_t ops_done) {
  if (ops_done < cfg.min_sticky_ops) {
    return false;
  }
  const double elapsed_ms = (now_s - rt.sticky_enter_ts) * 1000.0;
  return elapsed_ms >= EffectiveCooldownMs(cfg, rt);
}

inline double EffectiveGpuCooldownMs(const RuntimeConfig &cfg,
                                     const RuntimeState &rt) {
  if (cfg.gpu_cooldown_ms <= 0.0) {
    return 0.0;
  }
  const int exp = static_cast<int>(std::min<int64_t>(rt.gpu_backoff_level, 60));
  return std::min(cfg.max_gpu_cooldown_ms,
                  std::ldexp(cfg.gpu_cooldown_ms, exp));
}

inline bool GpuCooldownReadyForProbe(const RuntimeConfig &cfg,
                                     const RuntimeState &rt, double now_s) {
  const double elapsed_ms = (now_s - rt.gpu_degraded_ts) * 1000.0;
  return elapsed_ms >= EffectiveGpuCooldownMs(cfg, rt);
}

inline bool CanUseGpu(const RuntimeConfig &cfg, const RuntimeState &rt,
                      const NativeOp &op, bool gpu_busy_now) {
  if (gpu_busy_now || !op.vk_available || rt.gpu_state == "degraded") {
    return false;
  }
  if (rt.gpu_state == "probe") {
    return true;
  }
  return cfg.gpu_fallback_mode == "cost_aware" ||
         rt.gpu_slowdown_ema < cfg.gpu_degraded_threshold;
}

inline void EnterGpuDegraded(RuntimeState *rt, double now_s,
                             bool increment_backoff) {
  if (rt->gpu_state != "degraded" && !increment_backoff) {
    ++rt->total_gpu_degradations;
  }
  rt->gpu_state = "degraded";
  rt->gpu_backoff_level = increment_backoff ? (rt->gpu_backoff_level + 1) : 0;
  rt->gpu_degraded_ts = now_s;
  rt->state = "cpu";
  rt->sticky_ops_done = 0;
  rt->healthy_probe_streak = 0;
  rt->consecutive_slow_ops = 0;
  rt->consecutive_preemptions = 0;
}

inline bool ApplyGpuObservation(const RuntimeConfig &cfg, RuntimeState *rt,
                                double expected_var_ms, double fixed_ms,
                                double expected_cpu_ms, double actual_ms,
                                double now_s, bool gpu_busy_now) {
  if (gpu_busy_now || expected_var_ms < cfg.min_gpu_ema_vk_ms ||
      expected_var_ms <= 0.1) {
    return false;
  }
  const double actual_var = std::max(0.05, actual_ms - fixed_ms);
  const double obs_ratio = std::clamp(actual_var / expected_var_ms, 0.5, 10.0);
  const double est_cpu_ms =
      expected_cpu_ms * std::max(1.0, rt->cpu_slowdown_ema);

  if (rt->gpu_state == "probe") {
    ++rt->total_gpu_probes;
    bool recovered = obs_ratio <= cfg.gpu_recovery_threshold;
    if (!recovered && cfg.gpu_fallback_mode == "cost_aware" &&
        expected_cpu_ms > 0.0) {
      recovered = (fixed_ms + expected_var_ms * obs_ratio) < est_cpu_ms * 0.85;
    }
    if (recovered) {
      rt->gpu_slowdown_ema = obs_ratio;
      rt->gpu_state = "healthy";
      rt->gpu_backoff_level = 0;
      ++rt->total_gpu_recoveries;
    } else {
      rt->gpu_slowdown_ema = std::clamp(
          std::max(obs_ratio, cfg.gpu_degraded_threshold), 0.5, 10.0);
      EnterGpuDegraded(rt, now_s, /*increment_backoff=*/true);
    }
    return true;
  }

  const double a = cfg.gpu_ema_alpha;
  rt->gpu_slowdown_ema =
      std::clamp(a * obs_ratio + (1.0 - a) * rt->gpu_slowdown_ema, 0.5, 10.0);
  const bool gpu_worse =
      (cfg.gpu_fallback_mode != "cost_aware" || expected_cpu_ms <= 0.0)
          ? true
          : ((fixed_ms + expected_var_ms * rt->gpu_slowdown_ema) >= est_cpu_ms);
  if (rt->gpu_slowdown_ema >= cfg.gpu_degraded_threshold && gpu_worse) {
    EnterGpuDegraded(rt, now_s, /*increment_backoff=*/false);
  }
  return true;
}

inline void AccumulateVkBatchOp(VkBatchAccum *batch, const NativeOp &op,
                                Clock::time_point start_tp, bool enable_ema,
                                bool gpu_busy_now) {
  if (batch->op_count == 0) {
    batch->start_tp = start_tp;
    batch->expected_var_ms = 0.0;
    batch->expected_cpu_ms = 0.0;
    batch->fixed_ms = 0.0;
    batch->valid = true;
  }
  ++batch->op_count;
  if (!op.cost.calibrated || !enable_ema || gpu_busy_now) {
    batch->valid = false;
  } else {
    batch->expected_var_ms += op.cost.vk_full_ms;
    batch->expected_cpu_ms += op.cost.cpu_base_ms;
    batch->fixed_ms = std::max(batch->fixed_ms, op.cost.vk_fixed_ms);
  }
}

inline bool FinishVkBatch(const RuntimeConfig &cfg, RuntimeState *rt,
                          VkBatchAccum *batch, Clock::time_point end_tp,
                          double now_s, double vk_batch_scale,
                          double cpu_batch_scale, bool update_gpu_ema,
                          bool gpu_busy_now) {
  const Clock::time_point start_tp = batch->start_tp;
  double exp_var = batch->expected_var_ms;
  double exp_cpu = batch->expected_cpu_ms;
  const double fixed = batch->fixed_ms;
  const int64_t op_count = batch->op_count;
  const bool valid = batch->valid;
  batch->Clear();
  if (op_count >= 2) {
    exp_var *= vk_batch_scale;
    exp_cpu *= cpu_batch_scale;
  }
  if (update_gpu_ema && cfg.enable_batch_gpu_ema && valid && op_count > 0) {
    const double actual_batch_ms = std::max(
        0.0,
        std::chrono::duration<double, std::milli>(end_tp - start_tp).count());
    return ApplyGpuObservation(cfg, rt, exp_var, fixed, exp_cpu,
                               actual_batch_ms, now_s, gpu_busy_now);
  }
  return false;
}

inline void EnterGpuSticky(RuntimeState *rt, double now_s,
                           bool increment_backoff) {
  rt->state = "gpu_sticky";
  rt->sticky_ops_done = 0;
  rt->healthy_probe_streak = 0;
  rt->consecutive_slow_ops = 0;
  if (increment_backoff) {
    ++rt->backoff_level;
  } else {
    rt->backoff_level = 0;
  }
  rt->sticky_enter_ts = now_s;
}

inline bool ShouldKeepSmallOpOnCpu(const RuntimeConfig &cfg,
                                   const RuntimeState &rt,
                                   const PolicyConfig &policy,
                                   const CostModelState &cost,
                                   bool in_active_gpu_batch) {
  if (cfg.batch_vulkan_ops && in_active_gpu_batch) {
    return false;
  }
  if (!cost.calibrated) {
    return false;
  }
  const double eff_cpu_ms =
      cost.cpu_base_ms * std::max(1.0, rt.cpu_slowdown_ema);
  const double vk_ms = cost.EstimateVkRemainingMs(1.0);
  return cost.cpu_base_ms < policy.min_cpu_ms_for_handoff &&
         eff_cpu_ms <= vk_ms;
}

std::pair<std::string, std::string>
PeekStartDevice(const RuntimeConfig &cfg, const RuntimeState &rt,
                const NativeOp &op, bool gpu_busy_now, double now_s,
                const PolicyConfig &eff_policy, bool in_active_gpu_batch) {
  if (!CanUseGpu(cfg, rt, op, gpu_busy_now)) {
    return {"cpu", ""};
  }
  if (rt.state == "gpu_sticky") {
    if (CooldownReadyForProbe(cfg, rt, now_s, rt.sticky_ops_done)) {
      return {"cpu", ""};
    }
    if (rt.gpu_state != "probe" &&
        ShouldKeepSmallOpOnCpu(cfg, rt, eff_policy, op.cost,
                               in_active_gpu_batch)) {
      return {"cpu", ""};
    }
    return {"vulkan", "sticky_gpu"};
  }
  return {"cpu", ""};
}

class NativePipeline {
public:
  NativePipeline(const ffi::Map<ffi::String, ffi::Any> &spec) {
    auto opt_rt = spec.Get(ffi::String("runtime_config"));
    TVM_FFI_CHECK(opt_rt.has_value(), ValueError)
        << "create_pipeline requires runtime_config";
    const auto rt_map = opt_rt->cast<ffi::Map<ffi::String, ffi::Any>>();
    if (auto opt = rt_map.Get(ffi::String("vulkan_device_id"))) {
      rt_cfg_.vulkan_device_id = opt->cast<int32_t>();
    }
    if (auto opt = rt_map.Get(ffi::String("sticky_enter_slowdown"))) {
      rt_cfg_.sticky_enter_slowdown = opt->cast<double>();
    }
    if (auto opt = rt_map.Get(ffi::String("sticky_exit_slowdown"))) {
      rt_cfg_.sticky_exit_slowdown = opt->cast<double>();
    }
    if (auto opt = rt_map.Get(ffi::String("sticky_enter_preemptions"))) {
      rt_cfg_.sticky_enter_preemptions = opt->cast<int64_t>();
    }
    if (auto opt = rt_map.Get(ffi::String("min_sticky_ops"))) {
      rt_cfg_.min_sticky_ops = opt->cast<int64_t>();
    }
    if (auto opt = rt_map.Get(ffi::String("sticky_cooldown_ms"))) {
      rt_cfg_.sticky_cooldown_ms = opt->cast<double>();
    }
    if (auto opt = rt_map.Get(ffi::String("max_sticky_cooldown_ms"))) {
      rt_cfg_.max_sticky_cooldown_ms = opt->cast<double>();
    }
    if (auto opt = rt_map.Get(ffi::String("recovery_confirm_probes"))) {
      rt_cfg_.recovery_confirm_probes = opt->cast<int64_t>();
    }
    if (auto opt = rt_map.Get(ffi::String("ema_alpha"))) {
      rt_cfg_.ema_alpha = opt->cast<double>();
    }
    if (auto opt = rt_map.Get(ffi::String("gpu_degraded_threshold"))) {
      rt_cfg_.gpu_degraded_threshold = opt->cast<double>();
    }
    if (auto opt = rt_map.Get(ffi::String("gpu_recovery_threshold"))) {
      rt_cfg_.gpu_recovery_threshold = opt->cast<double>();
    } else {
      rt_cfg_.gpu_recovery_threshold =
          std::min(1.8, 1.0 + 0.5 * (rt_cfg_.gpu_degraded_threshold - 1.0));
    }
    if (auto opt = rt_map.Get(ffi::String("gpu_cooldown_ms"))) {
      rt_cfg_.gpu_cooldown_ms = std::max(0.0, opt->cast<double>());
    }
    if (auto opt = rt_map.Get(ffi::String("max_gpu_cooldown_ms"))) {
      rt_cfg_.max_gpu_cooldown_ms =
          std::max(rt_cfg_.gpu_cooldown_ms, opt->cast<double>());
    }
    if (auto opt = rt_map.Get(ffi::String("gpu_ema_alpha"))) {
      rt_cfg_.gpu_ema_alpha = std::clamp(opt->cast<double>(), 1e-6, 1.0);
    }
    if (auto opt = rt_map.Get(ffi::String("min_gpu_ema_vk_ms"))) {
      rt_cfg_.min_gpu_ema_vk_ms = std::max(0.0, opt->cast<double>());
    }
    if (auto opt = rt_map.Get(ffi::String("enable_batch_gpu_ema"))) {
      rt_cfg_.enable_batch_gpu_ema = opt->cast<bool>();
    }
    if (auto opt = rt_map.Get(ffi::String("enable_gpu_recovery"))) {
      rt_cfg_.enable_gpu_recovery = opt->cast<bool>();
    }
    if (auto opt = rt_map.Get(ffi::String("gpu_fallback_mode"))) {
      rt_cfg_.gpu_fallback_mode = std::string(opt->cast<ffi::String>());
    }
    if (auto opt = rt_map.Get(ffi::String("max_vulkan_batch_expected_ms"))) {
      if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
        rt_cfg_.has_max_vulkan_batch_expected_ms = true;
        rt_cfg_.max_vulkan_batch_expected_ms =
            std::max(0.0, opt->cast<double>());
      }
    }
    if (auto opt = rt_map.Get(ffi::String("batch_vulkan_ops"))) {
      rt_cfg_.batch_vulkan_ops = opt->cast<bool>();
    }
    if (auto opt = rt_map.Get(ffi::String("sticky_on_deadline"))) {
      rt_cfg_.sticky_on_deadline = opt->cast<bool>();
    }
    if (auto opt = rt_map.Get(ffi::String("sticky_enter_slow_ops"))) {
      if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
        rt_cfg_.has_sticky_enter_slow_ops = true;
        rt_cfg_.sticky_enter_slow_ops = opt->cast<int64_t>();
      }
    }

    auto opt_ops = spec.Get(ffi::String("ops"));
    TVM_FFI_CHECK(opt_ops.has_value(), ValueError)
        << "create_pipeline requires ops";
    const auto ops_arr = opt_ops->cast<ffi::Array<ffi::Any>>();
    ops_.reserve(ops_arr.size());

    for (size_t i = 0; i < ops_arr.size(); ++i) {
      const auto op_map = ops_arr[i].cast<ffi::Map<ffi::String, ffi::Any>>();
      auto op = std::make_unique<NativeOp>();
      op->name =
          std::string(op_map.Get(ffi::String("name"))->cast<ffi::String>());
      const int64_t argv_ptr =
          op_map.Get(ffi::String("cpu_call_argv_ptr"))->cast<int64_t>();
      TVM_FFI_CHECK(argv_ptr != 0, ValueError)
          << "NativePipeline requires non-null cpu_call_argv_ptr for op '"
          << op->name << "'";
      op->cpu_argv_fn =
          reinterpret_cast<CpuArgvFn>(static_cast<uintptr_t>(argv_ptr));
      op->parallel_for_ptr = static_cast<uintptr_t>(
          op_map.Get(ffi::String("parallel_for_ptr"))->cast<int64_t>());
      if (auto opt = op_map.Get(ffi::String("vk_fn"))) {
        if (auto fn = opt->try_cast<ffi::Function>()) {
          op->vk_fn = *fn;
          op->vk_available = op->vk_fn.defined();
        }
      }
      op->multicore_enabled =
          op_map.Get(ffi::String("multicore_enabled"))->cast<bool>();
      op->kloop_enabled =
          op_map.Get(ffi::String("kloop_enabled"))->cast<bool>();
      op->default_num_cpu_threads = std::max<int32_t>(
          1,
          op_map.Get(ffi::String("default_num_cpu_threads"))->cast<int32_t>());
      op->total_tiles = op_map.Get(ffi::String("total_tiles"))->cast<int32_t>();
      op->total_steps = std::max<int64_t>(
          1, op_map.Get(ffi::String("total_steps"))->cast<int64_t>());
      op->progress_stride = std::max<int64_t>(
          1, op_map.Get(ffi::String("progress_stride"))->cast<int64_t>());
      op->num_k_steps = std::max<int32_t>(
          1, op_map.Get(ffi::String("num_k_steps"))->cast<int32_t>());

      const auto cpu_addrs = op_map.Get(ffi::String("cpu_param_vals"))
                                 ->cast<ffi::Array<int64_t>>();
      const auto vk_args =
          op_map.Get(ffi::String("vk_base_args"))->cast<ffi::Array<ffi::Any>>();
      const auto is_scalar = op_map.Get(ffi::String("param_is_scalar"))
                                 ->cast<ffi::Array<int64_t>>();
      const auto dtypes = op_map.Get(ffi::String("param_dtypes"))
                              ->cast<ffi::Array<ffi::String>>();

      op->n_orig_params = static_cast<int32_t>(cpu_addrs.size());
      TVM_FFI_CHECK_EQ(vk_args.size(), cpu_addrs.size(), ValueError);
      TVM_FFI_CHECK_EQ(is_scalar.size(), cpu_addrs.size(), ValueError);
      TVM_FFI_CHECK_EQ(dtypes.size(), cpu_addrs.size(), ValueError);

      op->param_is_scalar.resize(op->n_orig_params);
      op->param_dtypes.resize(op->n_orig_params);
      for (int32_t p = 0; p < op->n_orig_params; ++p) {
        op->param_is_scalar[p] = is_scalar[p] != 0 ? 1 : 0;
        op->param_dtypes[p] = std::string(dtypes[p]);
      }

      if (auto opt_sm = op_map.Get(ffi::String("scalar_name_to_idx"))) {
        const auto sm = opt_sm->cast<ffi::Map<ffi::String, int64_t>>();
        for (const auto &kv : sm) {
          const std::string sname = std::string(kv.first);
          const int32_t pidx = static_cast<int32_t>(kv.second);
          op->scalar_name_to_idx.emplace(sname, pidx);
          global_scalar_targets_[sname].emplace_back(static_cast<int32_t>(i),
                                                     pidx);
        }
      }

      const auto partial_cpu_addrs =
          op_map.Get(ffi::String("partial_cpu_addrs"))
              ->cast<ffi::Array<int64_t>>();
      const auto partial_vks =
          op_map.Get(ffi::String("partial_vks"))->cast<ffi::Array<ffi::Any>>();
      op->n_states = static_cast<int32_t>(partial_cpu_addrs.size());
      TVM_FFI_CHECK_EQ(partial_vks.size(), partial_cpu_addrs.size(),
                       ValueError);
      for (int32_t s = 0; s < op->n_states; ++s) {
        op->partial_vks.push_back(partial_vks[s]);
      }

      if (auto opt = op_map.Get(ffi::String("resume_meta_vk"))) {
        if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
          op->resume_meta_vk = *opt;
        }
      }
      const int64_t rm_addr =
          op_map.Get(ffi::String("resume_meta_cpu_addr"))->cast<int64_t>();
      op->resume_meta_host_ptr =
          rm_addr != 0
              ? reinterpret_cast<int32_t *>(static_cast<uintptr_t>(rm_addr))
              : nullptr;

      if (op->kloop_enabled && op->multicore_enabled) {
        op->ctrl.worker_state.assign(
            static_cast<size_t>(op->default_num_cpu_threads) * 2U, -1);
      }

      // Assemble fixed + mutable cpu_argv layout matching
      // PreemptiveTileHandoffExecutor._invoke_cpu_kernel.
      op->cpu_argv.reserve(static_cast<size_t>(op->n_orig_params) +
                           static_cast<size_t>(op->n_states) + 12U);
      for (int32_t p = 0; p < op->n_orig_params; ++p) {
        op->cpu_argv.push_back(static_cast<uint64_t>(cpu_addrs[p]));
      }
      auto ptr_to_u64 = [](const void *ptr) -> uint64_t {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
      };
      if (op->kloop_enabled && op->multicore_enabled) {
        for (int32_t s = 0; s < op->n_states; ++s) {
          op->cpu_argv.push_back(static_cast<uint64_t>(partial_cpu_addrs[s]));
        }
        op->cpu_argv.push_back(ptr_to_u64(op->ctrl.worker_state.data()));
        op->cpu_tile_end_idx = static_cast<int32_t>(op->cpu_argv.size());
        op->cpu_argv.push_back(static_cast<uint64_t>(op->total_tiles));
        op->k_split_tile_idx = static_cast<int32_t>(op->cpu_argv.size());
        op->cpu_argv.push_back(static_cast<uint64_t>(static_cast<int64_t>(-1)));
        op->k_split_step_idx = static_cast<int32_t>(op->cpu_argv.size());
        op->cpu_argv.push_back(static_cast<uint64_t>(op->num_k_steps));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.next_tile));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.flag));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.progress));
        op->cpu_argv.push_back(0ULL);
        op->active_threads_idx = static_cast<int32_t>(op->cpu_argv.size());
        op->cpu_argv.push_back(
            static_cast<uint64_t>(op->default_num_cpu_threads));
        op->cpu_argv.push_back(static_cast<uint64_t>(op->parallel_for_ptr));
      } else if (op->kloop_enabled) {
        for (int32_t s = 0; s < op->n_states; ++s) {
          op->cpu_argv.push_back(static_cast<uint64_t>(partial_cpu_addrs[s]));
        }
        op->cpu_argv.push_back(0ULL);
        op->cpu_tile_end_idx = static_cast<int32_t>(op->cpu_argv.size());
        op->cpu_argv.push_back(static_cast<uint64_t>(op->total_tiles));
        op->k_split_tile_idx = static_cast<int32_t>(op->cpu_argv.size());
        op->cpu_argv.push_back(static_cast<uint64_t>(static_cast<int64_t>(-1)));
        op->k_split_step_idx = static_cast<int32_t>(op->cpu_argv.size());
        op->cpu_argv.push_back(static_cast<uint64_t>(op->num_k_steps));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.flag));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.completed));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.completed_k));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.progress));
      } else if (op->multicore_enabled) {
        op->cpu_tile_end_idx = static_cast<int32_t>(op->cpu_argv.size());
        op->cpu_argv.push_back(static_cast<uint64_t>(op->total_tiles));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.next_tile));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.flag));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.completed));
        op->cpu_argv.push_back(0ULL);
        op->active_threads_idx = static_cast<int32_t>(op->cpu_argv.size());
        op->cpu_argv.push_back(
            static_cast<uint64_t>(op->default_num_cpu_threads));
        op->cpu_argv.push_back(static_cast<uint64_t>(op->parallel_for_ptr));
      } else {
        op->cpu_argv.push_back(0ULL);
        op->cpu_tile_end_idx = static_cast<int32_t>(op->cpu_argv.size());
        op->cpu_argv.push_back(static_cast<uint64_t>(op->total_tiles));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.flag));
        op->cpu_argv.push_back(ptr_to_u64(&op->ctrl.completed));
      }

      op->vk_base_args.reserve(op->n_orig_params);
      for (int32_t p = 0; p < op->n_orig_params; ++p) {
        op->vk_base_args.push_back(vk_args[p]);
      }
      const size_t max_vk_args = static_cast<size_t>(op->n_orig_params) +
                                 static_cast<size_t>(op->n_states) + 4U;
      op->vk_call_hold.resize(max_vk_args);
      for (int32_t p = 0; p < op->n_orig_params; ++p) {
        op->vk_call_hold[p] = op->vk_base_args[p];
      }
      for (int32_t s = 0; s < op->n_states; ++s) {
        op->vk_call_hold[op->n_orig_params + s] = op->partial_vks[s];
      }
      if (op->kloop_enabled && op->multicore_enabled) {
        op->vk_call_hold[op->n_orig_params + op->n_states] = op->resume_meta_vk;
      }
      op->vk_arg_views.resize(max_vk_args);

      if (auto opt_pol = op_map.Get(ffi::String("default_policy"))) {
        if (opt_pol->type_index() != ffi::TypeIndex::kTVMFFINone) {
          op->has_default_policy = true;
          op->default_policy =
              ParsePolicyMap(opt_pol->cast<ffi::Map<ffi::String, ffi::Any>>());
        }
      }
      if (auto opt_cost = op_map.Get(ffi::String("cost_model"))) {
        if (opt_cost->type_index() != ffi::TypeIndex::kTVMFFINone) {
          const auto cm = opt_cost->cast<ffi::Map<ffi::String, ffi::Any>>();
          op->cost.calibrated = true;
          op->cost.total_steps = std::max<int64_t>(
              1, cm.Get(ffi::String("total_steps"))->cast<int64_t>());
          op->cost.cpu_base_ms = std::max(
              0.001, cm.Get(ffi::String("cpu_base_ms"))->cast<double>());
          op->cost.vk_fixed_ms =
              std::max(0.0, cm.Get(ffi::String("vk_fixed_ms"))->cast<double>());
          op->cost.vk_full_ms =
              std::max(0.0, cm.Get(ffi::String("vk_full_ms"))->cast<double>());
          op->cost.gpu_slowdown_ema = std::clamp(
              cm.Get(ffi::String("gpu_slowdown_ema"))->cast<double>(), 0.5,
              10.0);
          if (auto opt_obs = cm.Get(ffi::String("num_gpu_observations"))) {
            op->cost.num_gpu_observations = opt_obs->cast<int64_t>();
          }
        }
      }

      op_index_by_name_.emplace(op->name, static_cast<int32_t>(i));
      ops_.push_back(std::move(op));
    }
  }

  void UpdateOpCost(int32_t op_idx, double cpu_base_ms, double vk_fixed_ms,
                    double vk_full_ms, double gpu_slowdown_ema,
                    int64_t num_gpu_observations) {
    std::lock_guard<std::mutex> lock(run_mu_);
    TVM_FFI_CHECK(op_idx >= 0 && static_cast<size_t>(op_idx) < ops_.size(),
                  ValueError)
        << "Invalid op_idx: " << op_idx;
    auto &cost = ops_[op_idx]->cost;
    cost.calibrated = true;
    cost.total_steps = ops_[op_idx]->total_steps;
    cost.cpu_base_ms = std::max(0.001, cpu_base_ms);
    cost.vk_fixed_ms = std::max(0.0, vk_fixed_ms);
    cost.vk_full_ms = std::max(0.0, vk_full_ms);
    cost.gpu_slowdown_ema = std::clamp(gpu_slowdown_ema, 0.5, 10.0);
    cost.num_gpu_observations = num_gpu_observations;
  }

  ffi::Map<ffi::String, ffi::Any>
  Run(const ffi::Map<ffi::String, ffi::Any> &run_cfg) {
    std::lock_guard<std::mutex> lock(run_mu_);
    const auto t_run_start = Clock::now();

    const double py_now_base_s =
        run_cfg.Get(ffi::String("now_ts"))->cast<double>();
    auto virtual_clock_s = [t_run_start, py_now_base_s]() -> double {
      return py_now_base_s +
             std::chrono::duration<double>(Clock::now() - t_run_start).count();
    };

    std::string default_profile = "default";
    if (auto opt = run_cfg.Get(ffi::String("default_profile"))) {
      if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
        default_profile = std::string(opt->cast<ffi::String>());
      }
    }

    std::vector<std::string> profile_names;
    std::vector<RuntimeState> profile_states;
    std::unordered_map<std::string, int32_t> profile_name_to_idx;
    auto register_profile = [&](const std::string &pname,
                                RuntimeState st) -> int32_t {
      auto it = profile_name_to_idx.find(pname);
      if (it != profile_name_to_idx.end()) {
        profile_states[it->second] = std::move(st);
        return it->second;
      }
      const int32_t idx = static_cast<int32_t>(profile_names.size());
      profile_names.push_back(pname);
      profile_states.push_back(std::move(st));
      profile_name_to_idx.emplace(pname, idx);
      return idx;
    };

    if (auto opt_profs = run_cfg.Get(ffi::String("profiles"))) {
      if (opt_profs->type_index() != ffi::TypeIndex::kTVMFFINone) {
        const auto prof_map =
            opt_profs->cast<ffi::Map<ffi::String, ffi::Any>>();
        if (auto opt_def = prof_map.Get(ffi::String(default_profile))) {
          register_profile(
              default_profile,
              ParseRuntimeStateMap(
                  opt_def->cast<ffi::Map<ffi::String, ffi::Any>>()));
        } else {
          register_profile(default_profile, ParseRuntimeStateMap(run_cfg));
        }
        for (const auto &kv : prof_map) {
          const std::string pname = std::string(kv.first);
          if (pname == default_profile) {
            continue;
          }
          register_profile(
              pname, ParseRuntimeStateMap(
                         kv.second.cast<ffi::Map<ffi::String, ffi::Any>>()));
        }
      } else {
        register_profile(default_profile, ParseRuntimeStateMap(run_cfg));
      }
    } else {
      register_profile(default_profile, ParseRuntimeStateMap(run_cfg));
    }

    std::vector<int32_t> op_profile_ids(ops_.size(), 0);
    if (auto opt_op_profs = run_cfg.Get(ffi::String("op_profiles"))) {
      if (opt_op_profs->type_index() != ffi::TypeIndex::kTVMFFINone) {
        const auto arr = opt_op_profs->cast<ffi::Array<ffi::String>>();
        TVM_FFI_CHECK_EQ(arr.size(), ops_.size(), ValueError)
            << "op_profiles length must match pipeline op count";
        for (size_t i = 0; i < ops_.size(); ++i) {
          const std::string pname = std::string(arr[i]);
          auto it = profile_name_to_idx.find(pname);
          if (it == profile_name_to_idx.end()) {
            op_profile_ids[i] = register_profile(pname, RuntimeState{});
          } else {
            op_profile_ids[i] = it->second;
          }
        }
      }
    }

    bool pending_vulkan_sync =
        run_cfg.Get(ffi::String("pending_vulkan_sync"))->cast<bool>();
    int32_t pending_batch_profile_idx = pending_vulkan_sync ? 0 : -1;

    const bool run_gpu_busy =
        run_cfg.Get(ffi::String("gpu_busy"))->cast<bool>();
    const int64_t gpu_busy_addr =
        run_cfg.Get(ffi::String("gpu_busy_flag_addr"))->cast<int64_t>();
    const volatile int32_t *gpu_busy_ptr =
        gpu_busy_addr != 0 ? reinterpret_cast<const volatile int32_t *>(
                                 static_cast<uintptr_t>(gpu_busy_addr))
                           : nullptr;
    const int32_t req_num_cpu_threads =
        run_cfg.Get(ffi::String("num_cpu_threads"))->cast<int32_t>();
    const bool run_overlap_gpu =
        run_cfg.Get(ffi::String("overlap_gpu"))->cast<bool>();
    const bool return_records =
        run_cfg.Get(ffi::String("return_op_records"))->cast<bool>();
    double vk_batch_scale = 1.0;
    if (auto opt = run_cfg.Get(ffi::String("vk_batch_scale"))) {
      if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
        vk_batch_scale = std::clamp(opt->cast<double>(), 0.1, 4.0);
      }
    }
    double cpu_batch_scale = 1.0;
    if (auto opt = run_cfg.Get(ffi::String("cpu_batch_scale"))) {
      if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
        cpu_batch_scale = std::clamp(opt->cast<double>(), 0.1, 4.0);
      }
    }

    const PolicyConfig runtime_policy =
        ParsePolicyMap(run_cfg.Get(ffi::String("runtime_policy"))
                           ->cast<ffi::Map<ffi::String, ffi::Any>>());
    bool has_call_policy = false;
    PolicyConfig call_policy;
    if (auto opt = run_cfg.Get(ffi::String("call_policy"))) {
      if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
        has_call_policy = true;
        call_policy =
            ParsePolicyMap(opt->cast<ffi::Map<ffi::String, ffi::Any>>());
      }
    }

    // Track original scalar slots overwritten during this Run() so they are
    // guaranteed to be restored on return or exception.
    std::vector<SavedScalar> saved_scalars;
    struct ScalarGuard {
      std::vector<std::unique_ptr<NativeOp>> *ops;
      std::vector<SavedScalar> *saved;
      ~ScalarGuard() {
        for (auto it = saved->rbegin(); it != saved->rend(); ++it) {
          NativeOp &op = *((*ops)[it->op_idx]);
          op.cpu_argv[it->param_idx] = it->cpu_u64;
          op.vk_call_hold[it->param_idx] = it->vk_val;
        }
      }
    } scalar_guard{&ops_, &saved_scalars};

    if (auto opt_sc = run_cfg.Get(ffi::String("scalars"))) {
      if (opt_sc->type_index() != ffi::TypeIndex::kTVMFFINone) {
        const auto sc_map = opt_sc->cast<ffi::Map<ffi::String, ffi::Any>>();
        for (const auto &kv : sc_map) {
          auto it = global_scalar_targets_.find(std::string(kv.first));
          if (it == global_scalar_targets_.end()) {
            continue;
          }
          for (const auto &target : it->second) {
            const int32_t op_idx = target.first;
            const int32_t pidx = target.second;
            NativeOp &op = *ops_[op_idx];
            saved_scalars.push_back(SavedScalar{op_idx, pidx, op.cpu_argv[pidx],
                                                op.vk_call_hold[pidx]});
            EncodeScalarValue(op.param_dtypes[pidx], kv.second,
                              &op.cpu_argv[pidx], &op.vk_call_hold[pidx]);
          }
        }
      }
    }

    std::vector<OpOverride> op_overrides(ops_.size());
    if (auto opt_ov = run_cfg.Get(ffi::String("op_overrides"))) {
      if (opt_ov->type_index() != ffi::TypeIndex::kTVMFFINone) {
        const auto ov_map = opt_ov->cast<ffi::Map<ffi::String, ffi::Any>>();
        for (const auto &kv : ov_map) {
          auto idx_it = op_index_by_name_.find(std::string(kv.first));
          TVM_FFI_CHECK(idx_it != op_index_by_name_.end(), ValueError)
              << "Unknown op in op_overrides: " << kv.first;
          const int32_t idx = idx_it->second;
          const NativeOp &op = *ops_[idx];
          OpOverride &ov = op_overrides[idx];
          ov.present = true;
          const auto m = kv.second.cast<ffi::Map<ffi::String, ffi::Any>>();
          if (auto o = m.Get(ffi::String("tile_split"))) {
            if (o->type_index() != ffi::TypeIndex::kTVMFFINone) {
              ov.has_tile_split = true;
              ov.tile_split = o->cast<int32_t>();
            }
          }
          if (auto o = m.Get(ffi::String("k_split"))) {
            if (o->type_index() != ffi::TypeIndex::kTVMFFINone) {
              ov.has_k_split = true;
              ov.k_split = o->cast<int32_t>();
            }
          }
          if (auto o = m.Get(ffi::String("preempt_after_ms"))) {
            if (o->type_index() != ffi::TypeIndex::kTVMFFINone) {
              ov.has_preempt_after_ms = true;
              ov.preempt_after_ms = o->cast<double>();
            }
          }
          if (auto o = m.Get(ffi::String("start_device"))) {
            if (o->type_index() != ffi::TypeIndex::kTVMFFINone) {
              ov.has_start_device = true;
              ov.start_device = std::string(o->cast<ffi::String>());
            }
          }
          if (auto o = m.Get(ffi::String("trigger_reason_override"))) {
            if (o->type_index() != ffi::TypeIndex::kTVMFFINone) {
              ov.has_trigger_reason_override = true;
              ov.trigger_reason_override = std::string(o->cast<ffi::String>());
            }
          }
          if (auto o = m.Get(ffi::String("defer_vulkan_sync"))) {
            if (o->type_index() != ffi::TypeIndex::kTVMFFINone) {
              ov.has_defer_vulkan_sync = true;
              ov.defer_vulkan_sync = o->cast<bool>();
            }
          }
          if (auto o = m.Get(ffi::String("overlap_gpu"))) {
            if (o->type_index() != ffi::TypeIndex::kTVMFFINone) {
              ov.has_overlap_gpu = true;
              ov.overlap_gpu = o->cast<bool>();
            }
          }
          if (auto o = m.Get(ffi::String("policy"))) {
            if (o->type_index() != ffi::TypeIndex::kTVMFFINone) {
              ov.has_policy = true;
              ov.policy =
                  ParsePolicyMap(o->cast<ffi::Map<ffi::String, ffi::Any>>());
            }
          }
          if (auto o = m.Get(ffi::String("scalars"))) {
            if (o->type_index() != ffi::TypeIndex::kTVMFFINone) {
              const auto sm = o->cast<ffi::Map<ffi::String, ffi::Any>>();
              for (const auto &skv : sm) {
                auto sit = op.scalar_name_to_idx.find(std::string(skv.first));
                TVM_FFI_CHECK(sit != op.scalar_name_to_idx.end(), ValueError)
                    << "Unknown scalar key '" << skv.first << "' for op '"
                    << op.name << "'";
                ov.scalars.emplace_back(sit->second, skv.second);
              }
            }
          }
        }
      }
    }

    const bool gpu_busy_now =
        run_gpu_busy ||
        (gpu_busy_ptr != nullptr && LoadVolatileInt32(gpu_busy_ptr) != 0);

    int64_t num_cpu_only = 0;
    int64_t num_preempted = 0;
    int64_t num_sticky = 0;
    int64_t num_probes = 0;
    double flush_ms = 0.0;
    ffi::Array<ffi::Any> records_arr;
    VkBatchAccum vk_batch;

    struct FlushGuard {
      int32_t device_id;
      bool *pending_vulkan_sync;
      int32_t *pending_batch_profile_idx;
      double *flush_ms;
      ~FlushGuard() {
        if (*pending_vulkan_sync) {
          const auto f0 = Clock::now();
          SyncVulkanUMA(device_id);
          *pending_vulkan_sync = false;
          *pending_batch_profile_idx = -1;
          *flush_ms +=
              std::chrono::duration<double, std::milli>(Clock::now() - f0)
                  .count();
        }
      }
    } flush_guard{rt_cfg_.vulkan_device_id, &pending_vulkan_sync,
                  &pending_batch_profile_idx, &flush_ms};

    std::vector<InterruptedWorker> interrupted;
    interrupted.reserve(16);

    for (size_t idx = 0; idx < ops_.size(); ++idx) {
      NativeOp &op = *ops_[idx];
      const OpOverride &ov = op_overrides[idx];
      const int32_t prof_idx = op_profile_ids[idx];
      RuntimeState &rt = profile_states[prof_idx];
      const auto t_op0 = Clock::now();
      const double now_s = virtual_clock_s();

      // Apply per-op scalar overrides (and restore right after this op).
      std::vector<SavedScalar> local_saved;
      struct LocalScalarGuard {
        NativeOp *op_ptr;
        std::vector<SavedScalar> *saved;
        ~LocalScalarGuard() {
          for (auto it = saved->rbegin(); it != saved->rend(); ++it) {
            op_ptr->cpu_argv[it->param_idx] = it->cpu_u64;
            op_ptr->vk_call_hold[it->param_idx] = it->vk_val;
          }
        }
      } local_guard{&op, &local_saved};
      if (!ov.scalars.empty()) {
        for (const auto &kv : ov.scalars) {
          const int32_t pidx = kv.first;
          local_saved.push_back(SavedScalar{static_cast<int32_t>(idx), pidx,
                                            op.cpu_argv[pidx],
                                            op.vk_call_hold[pidx]});
          EncodeScalarValue(op.param_dtypes[pidx], kv.second,
                            &op.cpu_argv[pidx], &op.vk_call_hold[pidx]);
        }
      }

      const PolicyConfig &eff_policy =
          ov.has_policy
              ? ov.policy
              : (has_call_policy ? call_policy
                                 : (op.has_default_policy ? op.default_policy
                                                          : runtime_policy));
      const int32_t active_threads = req_num_cpu_threads > 0
                                         ? req_num_cpu_threads
                                         : op.default_num_cpu_threads;
      const bool op_gpu_busy_now =
          run_gpu_busy ||
          (gpu_busy_ptr != nullptr && LoadVolatileInt32(gpu_busy_ptr) != 0);
      if (pending_vulkan_sync && pending_batch_profile_idx >= 0 &&
          pending_batch_profile_idx != prof_idx) {
        const auto f0 = Clock::now();
        SyncVulkanUMA(rt_cfg_.vulkan_device_id);
        const auto f1 = Clock::now();
        const int32_t prev_prof = pending_batch_profile_idx;
        pending_vulkan_sync = false;
        pending_batch_profile_idx = -1;
        flush_ms += std::chrono::duration<double, std::milli>(f1 - f0).count();
        FinishVkBatch(rt_cfg_, &profile_states[prev_prof], &vk_batch, f1,
                      virtual_clock_s(), vk_batch_scale, cpu_batch_scale,
                      /*update_gpu_ema=*/!op_gpu_busy_now, op_gpu_busy_now);
      }
      const bool has_manual_override = ov.HasManualOverride();

      if (!op_gpu_busy_now) {
        if (rt.gpu_state == "degraded" && rt_cfg_.enable_gpu_recovery &&
            GpuCooldownReadyForProbe(rt_cfg_, rt, now_s)) {
          rt.gpu_state = "probe";
        } else if (rt.gpu_state == "healthy" &&
                   rt_cfg_.gpu_fallback_mode == "threshold" &&
                   rt.gpu_slowdown_ema >= rt_cfg_.gpu_degraded_threshold) {
          EnterGpuDegraded(&rt, now_s, /*increment_backoff=*/false);
        }
      }

      if (!has_manual_override) {
        if (op_gpu_busy_now || rt.gpu_state == "degraded") {
          if (rt.state != "cpu") {
            rt.state = "cpu";
            rt.sticky_ops_done = 0;
            rt.healthy_probe_streak = 0;
            rt.consecutive_slow_ops = 0;
          }
        } else if (rt.state == "gpu_sticky" &&
                   CooldownReadyForProbe(rt_cfg_, rt, now_s,
                                         rt.sticky_ops_done)) {
          rt.state = "cpu_probe";
        }
      }
      const std::string state_before = rt.state;

      bool default_defer = false;
      if (rt_cfg_.batch_vulkan_ops && idx + 1 < ops_.size() &&
          op_profile_ids[idx + 1] == prof_idx && rt.state == "gpu_sticky") {
        const NativeOp &next_op = *ops_[idx + 1];
        const OpOverride &next_ov = op_overrides[idx + 1];
        if (CanUseGpu(rt_cfg_, rt, next_op, op_gpu_busy_now) &&
            !next_ov.HasManualOverride() &&
            !CooldownReadyForProbe(rt_cfg_, rt, now_s,
                                   rt.sticky_ops_done + 1)) {
          default_defer = true;
          if (op.cost.calibrated) {
            const double projected_var =
                (vk_batch.expected_var_ms + op.cost.vk_full_ms) *
                vk_batch_scale;
            if (rt.gpu_state == "probe" &&
                projected_var >= rt_cfg_.min_gpu_ema_vk_ms) {
              default_defer = false;
            } else if (rt_cfg_.has_max_vulkan_batch_expected_ms &&
                       projected_var >= rt_cfg_.max_vulkan_batch_expected_ms) {
              default_defer = false;
            }
          }
        }
      }
      const bool defer_vulkan_sync =
          ov.has_defer_vulkan_sync ? ov.defer_vulkan_sync : default_defer;

      if (op.cost.calibrated && eff_policy.enable_online_gpu_ema &&
          rt.gpu_state != "probe") {
        op.cost.gpu_slowdown_ema = std::clamp(rt.gpu_slowdown_ema, 0.5, 10.0);
      }

      std::string start_dev;
      std::string reason_override;
      if (has_manual_override) {
        start_dev = ov.has_start_device ? ov.start_device : "cpu";
        reason_override =
            ov.has_trigger_reason_override ? ov.trigger_reason_override : "";
      } else {
        auto peeked =
            PeekStartDevice(rt_cfg_, rt, op, op_gpu_busy_now, now_s, eff_policy,
                            pending_vulkan_sync || defer_vulkan_sync);
        start_dev = std::move(peeked.first);
        reason_override = std::move(peeked.second);
      }

      if (start_dev == "cpu" && pending_vulkan_sync) {
        const auto f0 = Clock::now();
        SyncVulkanUMA(rt_cfg_.vulkan_device_id);
        const auto f1 = Clock::now();
        const int32_t batch_prof = pending_batch_profile_idx >= 0
                                       ? pending_batch_profile_idx
                                       : prof_idx;
        pending_vulkan_sync = false;
        pending_batch_profile_idx = -1;
        flush_ms += std::chrono::duration<double, std::milli>(f1 - f0).count();
        FinishVkBatch(rt_cfg_, &profile_states[batch_prof], &vk_batch, f1,
                      virtual_clock_s(), vk_batch_scale, cpu_batch_scale,
                      /*update_gpu_ema=*/!op_gpu_busy_now, op_gpu_busy_now);
      }

      const bool has_split_or_timer =
          ov.has_preempt_after_ms || ov.has_tile_split || ov.has_k_split;
      const bool use_exec_policy = !has_split_or_timer;
      const bool overlap_gpu =
          ov.has_overlap_gpu ? ov.overlap_gpu : run_overlap_gpu;
      const bool had_pending_batch = pending_vulkan_sync;
      const bool want_defer = defer_vulkan_sync && start_dev == "vulkan" &&
                              rt_cfg_.batch_vulkan_ops;
      const bool gpu_quarantined =
          (!has_manual_override) && (rt.gpu_state == "degraded");

      // Telemetry counters populated for this op.
      int32_t cpu_tiles = 0;
      int32_t gpu_tiles = 0;
      int32_t completed_k = 0;
      int32_t partial_tiles_resumed = 0;
      bool preempted = false;
      bool deferred_sync_res = false;
      bool used_overlap = false;
      double cpu_ms = 0.0;
      double vk_kernel_ms = 0.0;
      double trigger_time_ms = 0.0;
      double observed_cpu_rate = 0.0;
      double peak_slowdown = 1.0;
      double est_cpu_rem_ms = 0.0;
      double est_vk_rem_ms = 0.0;
      int64_t monitor_polls = 0;
      std::string trigger_reason = "none";

      if (start_dev == "vulkan") {
        TVM_FFI_CHECK(op.vk_available, RuntimeError)
            << "Vulkan device is unavailable for op '" << op.name << "'";
        const auto t_vk0 = Clock::now();
        DispatchVulkanOp(op, /*cpu_tiles=*/0, /*tail_start=*/0,
                         /*gpu_tiles=*/op.total_tiles, /*completed_k=*/0,
                         /*num_resume=*/0);
        if (!want_defer) {
          SyncVulkanUMA(rt_cfg_.vulkan_device_id);
        }
        const auto t_vk1 = Clock::now();
        vk_kernel_ms =
            std::chrono::duration<double, std::milli>(t_vk1 - t_vk0).count();
        gpu_tiles = op.total_tiles;
        deferred_sync_res = want_defer;
        trigger_reason =
            reason_override.empty() ? "direct_vulkan" : reason_override;

        if (want_defer) {
          AccumulateVkBatchOp(&vk_batch, op, t_vk0,
                              eff_policy.enable_online_gpu_ema,
                              op_gpu_busy_now);
          pending_vulkan_sync = true;
          pending_batch_profile_idx = prof_idx;
        } else if (had_pending_batch) {
          AccumulateVkBatchOp(&vk_batch, op, t_vk0,
                              eff_policy.enable_online_gpu_ema,
                              op_gpu_busy_now);
          pending_vulkan_sync = false;
          pending_batch_profile_idx = -1;
          FinishVkBatch(rt_cfg_, &rt, &vk_batch, t_vk1, virtual_clock_s(),
                        vk_batch_scale, cpu_batch_scale,
                        /*update_gpu_ema=*/true, op_gpu_busy_now);
        } else {
          pending_vulkan_sync = false;
          pending_batch_profile_idx = -1;
          vk_batch.Clear();
          if (op.cost.calibrated && eff_policy.enable_online_gpu_ema &&
              !op_gpu_busy_now) {
            if (ApplyGpuObservation(rt_cfg_, &rt, op.cost.vk_full_ms,
                                    op.cost.vk_fixed_ms, op.cost.cpu_base_ms,
                                    vk_kernel_ms, virtual_clock_s(),
                                    op_gpu_busy_now)) {
              op.cost.gpu_slowdown_ema = rt.gpu_slowdown_ema;
              ++op.cost.num_gpu_observations;
            }
          }
        }
      } else {
        std::string bypass_reason;
        if (use_exec_policy && eff_policy.mode != "deadline" &&
            !ov.has_tile_split && !ov.has_k_split) {
          if (op_gpu_busy_now && eff_policy.gpu_busy_penalty_ms >= 1e5) {
            bypass_reason = "bypass_gpu_busy";
          } else if (gpu_quarantined) {
            bypass_reason = "bypass_gpu_degraded";
          } else if (op.cost.calibrated &&
                     op.cost.cpu_base_ms < eff_policy.min_cpu_ms_for_handoff &&
                     op.cost.cpu_base_ms <=
                         op.cost.vk_fixed_ms + eff_policy.min_savings_ms) {
            bypass_reason = "bypass_small_op";
          }
        }

        // Reset control scratchpad.
        op.ctrl.flag = 0;
        op.ctrl.completed = 0;
        op.ctrl.next_tile = 0;
        op.ctrl.completed_k = 0;
        op.ctrl.progress = 0;
        if (!op.ctrl.worker_state.empty()) {
          for (int32_t t = 0; t < active_threads; ++t) {
            op.ctrl.worker_state[t * 2 + 0] = -1;
            op.ctrl.worker_state[t * 2 + 1] = 0;
          }
        }

        int32_t cpu_tile_end = op.total_tiles;
        int32_t k_split_tile = -1;
        int32_t k_split_step = op.num_k_steps;
        if (op.kloop_enabled) {
          if (!ov.has_k_split) {
            cpu_tile_end = ov.has_tile_split ? ov.tile_split : op.total_tiles;
          } else {
            const int32_t kval = ov.k_split;
            TVM_FFI_CHECK(kval >= 0 && kval <= op.num_k_steps, ValueError)
                << "k_split out of range: " << kval;
            const int32_t split_tile = ov.has_tile_split ? ov.tile_split : 0;
            if (kval == 0) {
              cpu_tile_end = split_tile;
            } else if (kval == op.num_k_steps) {
              cpu_tile_end = std::min(op.total_tiles, split_tile + 1);
            } else {
              TVM_FFI_CHECK(split_tile < op.total_tiles, ValueError)
                  << "k_split requires tile_split < total_tiles";
              cpu_tile_end = split_tile + 1;
              k_split_tile = split_tile;
              k_split_step = kval;
            }
          }
        } else if (ov.has_tile_split) {
          TVM_FFI_CHECK(ov.tile_split >= 0 && ov.tile_split <= op.total_tiles,
                        ValueError)
              << "tile_split out of range: " << ov.tile_split;
          cpu_tile_end = ov.tile_split;
        }

        op.cpu_argv[op.cpu_tile_end_idx] = static_cast<uint64_t>(cpu_tile_end);
        if (op.k_split_tile_idx >= 0) {
          op.cpu_argv[op.k_split_tile_idx] =
              static_cast<uint64_t>(static_cast<int64_t>(k_split_tile));
          op.cpu_argv[op.k_split_step_idx] =
              static_cast<uint64_t>(k_split_step);
        }
        if (op.active_threads_idx >= 0) {
          op.cpu_argv[op.active_threads_idx] =
              static_cast<uint64_t>(active_threads);
        }

        MonitorTelemetry mon_tel;
        bool has_mon_tel = false;
        int64_t monitor_session_id = 0;

        const auto arm_and_run_cpu = [&]() {
          if (cpu_tile_end <= 0) {
            return;
          }
          const bool want_policy_monitor =
              use_exec_policy && bypass_reason.empty();
          const bool want_timer = ov.has_preempt_after_ms;
          if (want_policy_monitor && eff_policy.mode == "deadline" &&
              eff_policy.deadline_ms <= 0.0) {
            StoreVolatileInt32(&op.ctrl.flag, 1);
            mon_tel.triggered = true;
            mon_tel.trigger_reason = "deadline";
            has_mon_tel = true;
          } else if (want_timer && ov.preempt_after_ms <= 0.0) {
            StoreVolatileInt32(&op.ctrl.flag, 1);
            mon_tel.triggered = true;
            mon_tel.trigger_reason = "deadline";
            has_mon_tel = true;
          } else if ((want_policy_monitor && eff_policy.use_native_monitor) ||
                     want_timer) {
            MonitorConfig mcfg;
            mcfg.flag_ptr = &op.ctrl.flag;
            if (want_timer) {
              mcfg.mode = "deadline";
              mcfg.deadline_ms = ov.preempt_after_ms;
            } else {
              mcfg.mode = eff_policy.mode;
              mcfg.sla_ms = eff_policy.sla_ms;
              mcfg.deadline_ms = eff_policy.deadline_ms;
              mcfg.poll_interval_ms =
                  std::max(0.1, eff_policy.poll_interval_ms);
              mcfg.warmup_observe_ms =
                  std::max(0.0, eff_policy.warmup_observe_ms);
              mcfg.window_ms =
                  std::max(mcfg.poll_interval_ms, eff_policy.window_ms);
              mcfg.slowdown_threshold =
                  std::max(1.01, eff_policy.slowdown_threshold);
              mcfg.consecutive_slow_polls =
                  std::max<int32_t>(1, eff_policy.consecutive_slow_polls);
              mcfg.stall_threshold_ms =
                  std::max(0.1, eff_policy.stall_threshold_ms);
              mcfg.min_savings_ms = eff_policy.min_savings_ms;
              mcfg.min_remaining_fraction =
                  std::clamp(eff_policy.min_remaining_fraction, 0.0, 1.0);
              mcfg.gpu_busy_penalty_ms =
                  std::max(0.0, eff_policy.gpu_busy_penalty_ms);
              if (eff_policy.mode != "deadline") {
                if (op.kloop_enabled) {
                  mcfg.progress_ptr = &op.ctrl.progress;
                  mcfg.progress_elem_bytes = 8;
                  mcfg.progress_stride =
                      std::max<int64_t>(1, op.progress_stride);
                } else {
                  mcfg.progress_ptr = &op.ctrl.completed;
                  mcfg.progress_elem_bytes = 4;
                  mcfg.progress_stride = 1;
                }
                mcfg.gpu_busy_ptr = gpu_busy_ptr;
                mcfg.total_steps = std::max<int64_t>(1, op.total_steps);
                mcfg.cpu_rate_base =
                    op.cost.calibrated ? op.cost.CpuRateStepsPerMs() : 1.0;
                mcfg.vk_fixed_ms =
                    op.cost.calibrated ? op.cost.vk_fixed_ms : 0.0;
                mcfg.vk_full_ms = op.cost.calibrated ? op.cost.vk_full_ms : 0.0;
                mcfg.gpu_slowdown_ema =
                    (rt.gpu_state == "probe")
                        ? 1.0
                        : (op.cost.calibrated ? op.cost.gpu_slowdown_ema : 1.0);
              }
            }
            if (op.multicore_enabled) {
              mcfg.next_tile_ptr = &op.ctrl.next_tile;
              mcfg.cpu_tile_end = cpu_tile_end;
              mcfg.total_tiles = op.total_tiles;
              mcfg.vulkan_device_id = rt_cfg_.vulkan_device_id;
              if (!op.kloop_enabled && overlap_gpu && op.vk_available) {
                mcfg.overlap_mode = "outer_uma";
                mcfg.vk_fn = op.vk_fn;
                mcfg.vk_base_args = ffi::Array<ffi::Any>(
                    op.vk_call_hold.begin(),
                    op.vk_call_hold.begin() + op.n_orig_params);
              }
            }
            monitor_session_id = StartMonitorSession(std::move(mcfg));
          }

          if (LoadVolatileInt32(&op.ctrl.flag) == 0) {
            const auto t_c0 = Clock::now();
            const int32_t rc = op.cpu_argv_fn(op.cpu_argv.data());
            cpu_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t_c0)
                    .count();
            if (monitor_session_id != 0) {
              mon_tel = StopMonitorSession(monitor_session_id);
              monitor_session_id = 0;
              has_mon_tel = true;
            }
            TVM_FFI_CHECK_EQ(rc, 0, RuntimeError)
                << "CPU kernel returned non-zero status " << rc << " for op '"
                << op.name << "'";
          } else if (monitor_session_id != 0) {
            mon_tel = StopMonitorSession(monitor_session_id);
            monitor_session_id = 0;
            has_mon_tel = true;
          }
        };

        try {
          arm_and_run_cpu();
        } catch (...) {
          if (monitor_session_id != 0) {
            StopMonitorSession(monitor_session_id);
          }
          throw;
        }

        if (has_mon_tel && !mon_tel.overlap_error.empty()) {
          TVM_FFI_THROW(RuntimeError)
              << "Overlapped GPU execution failed: " << mon_tel.overlap_error;
        }

        interrupted.clear();
        int32_t tail_start = 0;
        if (op.kloop_enabled && op.multicore_enabled) {
          if (has_mon_tel && mon_tel.frozen_tail >= 0) {
            tail_start = mon_tel.frozen_tail;
          } else {
            tail_start =
                std::min(op.ctrl.next_tile & kNextTileMask, cpu_tile_end);
          }
          for (int32_t tid = 0; tid < active_threads; ++tid) {
            const int32_t w_pid = op.ctrl.worker_state[tid * 2 + 0];
            const int32_t w_k = op.ctrl.worker_state[tid * 2 + 1];
            if (w_pid >= 0) {
              interrupted.push_back(InterruptedWorker{w_pid, w_k, tid});
            }
          }
          std::sort(interrupted.begin(), interrupted.end(),
                    [](const InterruptedWorker &a, const InterruptedWorker &b) {
                      return a.pid < b.pid;
                    });
          const int32_t num_resume = static_cast<int32_t>(interrupted.size());
          cpu_tiles = std::max<int32_t>(0, tail_start - num_resume);
          const int32_t tail_tiles =
              std::max<int32_t>(0, op.total_tiles - tail_start);
          gpu_tiles = num_resume + tail_tiles;
          for (const auto &w : interrupted) {
            completed_k += w.k_val;
            if (w.k_val > 0) {
              ++partial_tiles_resumed;
            }
          }
          preempted = gpu_tiles > 0;
        } else {
          if (op.multicore_enabled) {
            if (has_mon_tel && mon_tel.frozen_tail >= 0) {
              cpu_tiles = mon_tel.frozen_tail;
            } else {
              cpu_tiles =
                  std::min(op.ctrl.next_tile & kNextTileMask, cpu_tile_end);
            }
          } else {
            cpu_tiles = op.ctrl.completed;
          }
          completed_k = op.ctrl.completed_k;
          if (op.kloop_enabled && completed_k > 0) {
            partial_tiles_resumed = 1;
          }
          gpu_tiles = std::max<int32_t>(0, op.total_tiles - cpu_tiles);
          preempted = cpu_tiles < op.total_tiles || completed_k > 0;
        }

        used_overlap = has_mon_tel && mon_tel.overlapped_gpu;
        if (gpu_tiles > 0) {
          TVM_FFI_CHECK(op.vk_available, RuntimeError)
              << "Vulkan device is unavailable for handoff of " << gpu_tiles
              << " remaining tiles on op '" << op.name << "'";
          pending_vulkan_sync = false;
          pending_batch_profile_idx = -1;
          vk_batch.Clear();
          if (has_mon_tel && mon_tel.overlapped_gpu) {
            vk_kernel_ms = mon_tel.vk_kernel_ms;
          } else {
            const int32_t num_resume = static_cast<int32_t>(interrupted.size());
            if (op.kloop_enabled && op.multicore_enabled && num_resume > 0) {
              TVM_FFI_CHECK(op.resume_meta_host_ptr != nullptr, RuntimeError)
                  << "Missing resume_meta_host_ptr for mc kloop resume";
              for (int32_t r = 0; r < num_resume; ++r) {
                op.resume_meta_host_ptr[r * 3 + 0] = interrupted[r].pid;
                op.resume_meta_host_ptr[r * 3 + 1] = interrupted[r].k_val;
                op.resume_meta_host_ptr[r * 3 + 2] = interrupted[r].slot_id;
              }
            }
            const auto t_vk0 = Clock::now();
            DispatchVulkanOp(op, cpu_tiles, tail_start, gpu_tiles, completed_k,
                             num_resume);
            SyncVulkanUMA(rt_cfg_.vulkan_device_id);
            vk_kernel_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t_vk0)
                    .count();
          }

          if (use_exec_policy && op.cost.calibrated &&
              eff_policy.enable_online_gpu_ema && !op_gpu_busy_now) {
            const int64_t done_steps =
                static_cast<int64_t>(cpu_tiles) * op.num_k_steps + completed_k;
            const double rem_frac =
                std::max(0.0,
                         static_cast<double>(op.total_steps - done_steps)) /
                static_cast<double>(op.total_steps);
            const double expected_vk_ms =
                op.cost.vk_full_ms * std::min(1.0, rem_frac);
            const double expected_cpu_ms =
                op.cost.cpu_base_ms * std::min(1.0, rem_frac);
            if (ApplyGpuObservation(rt_cfg_, &rt, expected_vk_ms,
                                    op.cost.vk_fixed_ms, expected_cpu_ms,
                                    vk_kernel_ms, virtual_clock_s(),
                                    op_gpu_busy_now)) {
              op.cost.gpu_slowdown_ema = rt.gpu_slowdown_ema;
              ++op.cost.num_gpu_observations;
            }
          }
        }

        if (!reason_override.empty()) {
          trigger_reason = reason_override;
        } else if (!bypass_reason.empty()) {
          trigger_reason = bypass_reason;
        } else if (has_mon_tel) {
          trigger_reason = mon_tel.trigger_reason;
        } else if (has_split_or_timer && preempted) {
          trigger_reason = "manual_split";
        } else {
          trigger_reason = "none";
        }

        if (has_mon_tel) {
          trigger_time_ms = mon_tel.trigger_time_ms;
          observed_cpu_rate = mon_tel.observed_rate;
          peak_slowdown = mon_tel.peak_slowdown;
          est_cpu_rem_ms = mon_tel.est_cpu_rem_ms;
          est_vk_rem_ms = mon_tel.est_vk_rem_ms;
          monitor_polls = mon_tel.poll_count;
        }
      }

      ++rt.total_ops_executed;
      if (start_dev == "vulkan") {
        ++rt.sticky_ops_done;
        ++rt.total_gpu_sticky_ops;
        ++num_sticky;
      } else {
        if (preempted) {
          ++num_preempted;
        } else {
          ++num_cpu_only;
        }
        const bool is_congested_reason =
            trigger_reason == "slowdown" || trigger_reason == "stall" ||
            trigger_reason == "sla_violation" ||
            (rt_cfg_.sticky_on_deadline && trigger_reason == "deadline");
        const bool preempted_for_congestion = preempted && is_congested_reason;

        bool has_obs_cpu_slow = false;
        double obs_cpu_slow = 1.0;
        bool small_op_stalled = false;
        if (preempted_for_congestion) {
          has_obs_cpu_slow = true;
          obs_cpu_slow = std::max(peak_slowdown, rt_cfg_.sticky_enter_slowdown);
        } else if (!preempted && op.cost.calibrated &&
                   op.cost.cpu_base_ms > 0.0 && !op_gpu_busy_now) {
          if (trigger_reason != "bypass_small_op") {
            has_obs_cpu_slow = true;
            obs_cpu_slow = std::max(1.0, cpu_ms / op.cost.cpu_base_ms);
          } else if (rt_cfg_.has_sticky_enter_slow_ops) {
            const double stall_floor_ms = std::max(
                0.15, op.cost.cpu_base_ms * rt_cfg_.sticky_enter_slowdown);
            has_obs_cpu_slow = true;
            if (cpu_ms >= stall_floor_ms) {
              obs_cpu_slow = std::max(1.0, cpu_ms / op.cost.cpu_base_ms);
              small_op_stalled = true;
            } else {
              obs_cpu_slow = 1.0;
            }
          }
        }

        if (has_obs_cpu_slow) {
          rt.cpu_slowdown_ema =
              std::clamp(rt_cfg_.ema_alpha * obs_cpu_slow +
                             (1.0 - rt_cfg_.ema_alpha) * rt.cpu_slowdown_ema,
                         1.0, 20.0);
        }
        if (preempted_for_congestion) {
          ++rt.total_preemptions;
        }

        const double post_now_s = virtual_clock_s();
        if (state_before == "cpu_probe") {
          if (trigger_reason == "bypass_small_op" &&
              !rt_cfg_.has_sticky_enter_slow_ops) {
            // Ignored probe sample for unconfigured small op.
          } else if (preempted_for_congestion || small_op_stalled ||
                     (has_obs_cpu_slow &&
                      obs_cpu_slow > rt_cfg_.sticky_exit_slowdown)) {
            if (CanUseGpu(rt_cfg_, rt, op, op_gpu_busy_now)) {
              EnterGpuSticky(&rt, post_now_s, /*increment_backoff=*/true);
            } else {
              ++rt.backoff_level;
              rt.sticky_ops_done = 0;
              rt.healthy_probe_streak = 0;
              rt.sticky_enter_ts = post_now_s;
              rt.state = "cpu";
            }
          } else {
            ++rt.healthy_probe_streak;
            const int64_t needed_probes =
                (trigger_reason == "bypass_small_op" &&
                 rt_cfg_.has_sticky_enter_slow_ops)
                    ? std::max(rt_cfg_.recovery_confirm_probes,
                               rt_cfg_.sticky_enter_slow_ops)
                    : rt_cfg_.recovery_confirm_probes;
            if (rt.healthy_probe_streak >= needed_probes) {
              rt.state = "cpu";
              rt.backoff_level = 0;
              rt.consecutive_preemptions = 0;
              rt.consecutive_slow_ops = 0;
              rt.sticky_ops_done = 0;
              rt.healthy_probe_streak = 0;
              ++rt.total_recoveries;
            }
          }
        } else if (state_before == "cpu") {
          if (preempted_for_congestion) {
            ++rt.consecutive_preemptions;
            rt.consecutive_slow_ops = 0;
            if (rt.consecutive_preemptions >=
                    rt_cfg_.sticky_enter_preemptions &&
                CanUseGpu(rt_cfg_, rt, op, op_gpu_busy_now)) {
              EnterGpuSticky(&rt, post_now_s, /*increment_backoff=*/false);
            }
          } else if (!preempted && (trigger_reason != "bypass_small_op" ||
                                    rt_cfg_.has_sticky_enter_slow_ops)) {
            if (trigger_reason != "bypass_small_op") {
              rt.consecutive_preemptions = 0;
            }
            if (rt_cfg_.has_sticky_enter_slow_ops && has_obs_cpu_slow) {
              if (obs_cpu_slow >= rt_cfg_.sticky_enter_slowdown) {
                ++rt.consecutive_slow_ops;
                if (rt.consecutive_slow_ops >= rt_cfg_.sticky_enter_slow_ops &&
                    rt.cpu_slowdown_ema >= rt_cfg_.sticky_enter_slowdown &&
                    CanUseGpu(rt_cfg_, rt, op, op_gpu_busy_now)) {
                  EnterGpuSticky(&rt, post_now_s, /*increment_backoff=*/false);
                }
              } else {
                rt.consecutive_slow_ops = 0;
              }
            }
          }
        }
      }

      if (state_before == "cpu_probe") {
        ++num_probes;
      }

      if (return_records) {
        const double op_total_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t_op0)
                .count();
        ffi::Map<ffi::String, ffi::Any> rec;
        rec.Set("name", ffi::String(op.name));
        rec.Set("state_before", ffi::String(state_before));
        rec.Set("state_after", ffi::String(rt.state));
        rec.Set("start_device", ffi::String(start_dev));
        rec.Set("cpu_tiles", static_cast<int64_t>(cpu_tiles));
        rec.Set("gpu_tiles", static_cast<int64_t>(gpu_tiles));
        rec.Set("total_tiles", static_cast<int64_t>(op.total_tiles));
        rec.Set("preempted", preempted);
        rec.Set("cpu_ms", cpu_ms);
        rec.Set("vk_kernel_ms", vk_kernel_ms);
        rec.Set("total_ms", op_total_ms);
        rec.Set("completed_k", static_cast<int64_t>(completed_k));
        rec.Set("total_k_steps", static_cast<int64_t>(op.num_k_steps));
        rec.Set("trigger_reason", ffi::String(trigger_reason));
        rec.Set("trigger_time_ms", trigger_time_ms);
        rec.Set("observed_cpu_rate", observed_cpu_rate);
        rec.Set("peak_slowdown", peak_slowdown);
        rec.Set("est_cpu_rem_ms", est_cpu_rem_ms);
        rec.Set("est_vk_rem_ms", est_vk_rem_ms);
        rec.Set("monitor_polls", monitor_polls);
        rec.Set("num_cpu_threads", static_cast<int64_t>(active_threads));
        rec.Set("partial_tiles_resumed",
                static_cast<int64_t>(partial_tiles_resumed));
        rec.Set("overlapped_gpu", used_overlap);
        rec.Set("deferred_vulkan_sync", deferred_sync_res);
        rec.Set("profile", ffi::String(profile_names[prof_idx]));
        records_arr.push_back(std::move(rec));
      }
    }

    // Ensure pending GPU batch is flushed before computing total_ms and
    // returning CPU-coherent buffers.
    if (pending_vulkan_sync) {
      const bool end_gpu_busy =
          run_gpu_busy ||
          (gpu_busy_ptr != nullptr && LoadVolatileInt32(gpu_busy_ptr) != 0);
      const auto f0 = Clock::now();
      SyncVulkanUMA(rt_cfg_.vulkan_device_id);
      const auto f1 = Clock::now();
      const int32_t batch_prof =
          pending_batch_profile_idx >= 0 ? pending_batch_profile_idx : 0;
      pending_vulkan_sync = false;
      pending_batch_profile_idx = -1;
      flush_ms += std::chrono::duration<double, std::milli>(f1 - f0).count();
      FinishVkBatch(rt_cfg_, &profile_states[batch_prof], &vk_batch, f1,
                    virtual_clock_s(), vk_batch_scale, cpu_batch_scale,
                    /*update_gpu_ema=*/!end_gpu_busy, end_gpu_busy);
    }
    const double total_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_run_start)
            .count();

    ffi::Array<double> op_gpu_emas;
    ffi::Array<int64_t> op_gpu_obs;
    op_gpu_emas.reserve(ops_.size());
    op_gpu_obs.reserve(ops_.size());
    for (const auto &op : ops_) {
      op_gpu_emas.push_back(op->cost.gpu_slowdown_ema);
      op_gpu_obs.push_back(op->cost.num_gpu_observations);
    }

    const RuntimeState &primary_rt = profile_states[0];
    ffi::Map<ffi::String, ffi::Any> profiles_out;
    for (size_t p = 0; p < profile_names.size(); ++p) {
      profiles_out.Set(ffi::String(profile_names[p]),
                       SerializeRuntimeState(profile_states[p]));
    }

    ffi::Map<ffi::String, ffi::Any> res;
    res.Set("total_ms", total_ms);
    res.Set("vulkan_flush_ms", flush_ms);
    res.Set("num_cpu_only_ops", num_cpu_only);
    res.Set("num_preempted_ops", num_preempted);
    res.Set("num_gpu_sticky_ops", num_sticky);
    res.Set("num_cpu_probe_ops", num_probes);
    res.Set("state", ffi::String(primary_rt.state));
    res.Set("gpu_state", ffi::String(primary_rt.gpu_state));
    res.Set("cpu_slowdown_ema", primary_rt.cpu_slowdown_ema);
    res.Set("gpu_slowdown_ema", primary_rt.gpu_slowdown_ema);
    res.Set("consecutive_preemptions", primary_rt.consecutive_preemptions);
    res.Set("consecutive_slow_ops", primary_rt.consecutive_slow_ops);
    res.Set("sticky_ops_done", primary_rt.sticky_ops_done);
    res.Set("sticky_enter_ts", primary_rt.sticky_enter_ts);
    res.Set("backoff_level", primary_rt.backoff_level);
    res.Set("healthy_probe_streak", primary_rt.healthy_probe_streak);
    res.Set("gpu_degraded_ts", primary_rt.gpu_degraded_ts);
    res.Set("gpu_backoff_level", primary_rt.gpu_backoff_level);
    res.Set("pending_vulkan_sync", pending_vulkan_sync);
    res.Set("total_ops_executed", primary_rt.total_ops_executed);
    res.Set("total_gpu_sticky_ops", primary_rt.total_gpu_sticky_ops);
    res.Set("total_preemptions", primary_rt.total_preemptions);
    res.Set("total_recoveries", primary_rt.total_recoveries);
    res.Set("total_gpu_degradations", primary_rt.total_gpu_degradations);
    res.Set("total_gpu_recoveries", primary_rt.total_gpu_recoveries);
    res.Set("total_gpu_probes", primary_rt.total_gpu_probes);
    res.Set("profiles", std::move(profiles_out));
    res.Set("op_gpu_emas", op_gpu_emas);
    res.Set("op_gpu_obs", op_gpu_obs);
    if (return_records) {
      res.Set("records", records_arr);
    }
    return res;
  }

  ffi::Map<ffi::String, ffi::Any>
  BenchmarkBackends(const ffi::Map<ffi::String, ffi::Any> &cfg) {
    std::lock_guard<std::mutex> lock(run_mu_);
    int32_t req_num_cpu_threads = 0;
    if (auto opt = cfg.Get(ffi::String("num_cpu_threads"))) {
      if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
        req_num_cpu_threads = opt->cast<int32_t>();
      }
    }
    int32_t warmup = 1;
    if (auto opt = cfg.Get(ffi::String("warmup"))) {
      if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
        warmup = std::max<int32_t>(0, opt->cast<int32_t>());
      }
    }
    int32_t runs = 2;
    if (auto opt = cfg.Get(ffi::String("runs"))) {
      if (opt->type_index() != ffi::TypeIndex::kTVMFFINone) {
        runs = std::max<int32_t>(1, opt->cast<int32_t>());
      }
    }

    std::vector<SavedScalar> saved_scalars;
    struct ScalarGuard {
      std::vector<std::unique_ptr<NativeOp>> *ops;
      std::vector<SavedScalar> *saved;
      ~ScalarGuard() {
        for (auto it = saved->rbegin(); it != saved->rend(); ++it) {
          NativeOp &op = *((*ops)[it->op_idx]);
          op.cpu_argv[it->param_idx] = it->cpu_u64;
          op.vk_call_hold[it->param_idx] = it->vk_val;
        }
      }
    } scalar_guard{&ops_, &saved_scalars};

    if (auto opt_sc = cfg.Get(ffi::String("scalars"))) {
      if (opt_sc->type_index() != ffi::TypeIndex::kTVMFFINone) {
        const auto sc_map = opt_sc->cast<ffi::Map<ffi::String, ffi::Any>>();
        for (const auto &kv : sc_map) {
          auto it = global_scalar_targets_.find(std::string(kv.first));
          if (it == global_scalar_targets_.end()) {
            continue;
          }
          for (const auto &target : it->second) {
            const int32_t op_idx = target.first;
            const int32_t pidx = target.second;
            NativeOp &op = *ops_[op_idx];
            saved_scalars.push_back(SavedScalar{op_idx, pidx, op.cpu_argv[pidx],
                                                op.vk_call_hold[pidx]});
            EncodeScalarValue(op.param_dtypes[pidx], kv.second,
                              &op.cpu_argv[pidx], &op.vk_call_hold[pidx]);
          }
        }
      }
    }

    auto median_of = [](std::vector<double> &vals) -> double {
      std::sort(vals.begin(), vals.end());
      const size_t n = vals.size();
      if (n == 0) {
        return 0.0;
      }
      if (n % 2 == 1) {
        return vals[n / 2];
      }
      return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    };

    auto run_vk_full = [&]() -> double {
      const auto t0 = Clock::now();
      for (const auto &op_ptr : ops_) {
        NativeOp &op = *op_ptr;
        TVM_FFI_CHECK(op.vk_available, RuntimeError)
            << "Vulkan device is unavailable for op '" << op.name << "'";
        DispatchVulkanOp(op, /*cpu_tiles=*/0, /*tail_start=*/0,
                         /*gpu_tiles=*/op.total_tiles, /*completed_k=*/0,
                         /*num_resume=*/0);
      }
      SyncVulkanUMA(rt_cfg_.vulkan_device_id);
      return std::chrono::duration<double, std::milli>(Clock::now() - t0)
          .count();
    };

    auto run_cpu_full = [&]() -> double {
      const auto t0 = Clock::now();
      for (const auto &op_ptr : ops_) {
        NativeOp &op = *op_ptr;
        op.ctrl.flag = 0;
        op.ctrl.completed = 0;
        op.ctrl.next_tile = 0;
        op.ctrl.completed_k = 0;
        op.ctrl.progress = 0;
        const int32_t active_threads = req_num_cpu_threads > 0
                                           ? req_num_cpu_threads
                                           : op.default_num_cpu_threads;
        if (!op.ctrl.worker_state.empty()) {
          for (int32_t t = 0; t < active_threads; ++t) {
            op.ctrl.worker_state[t * 2 + 0] = -1;
            op.ctrl.worker_state[t * 2 + 1] = 0;
          }
        }
        op.cpu_argv[op.cpu_tile_end_idx] =
            static_cast<uint64_t>(op.total_tiles);
        if (op.k_split_tile_idx >= 0) {
          op.cpu_argv[op.k_split_tile_idx] =
              static_cast<uint64_t>(static_cast<int64_t>(-1));
          op.cpu_argv[op.k_split_step_idx] =
              static_cast<uint64_t>(op.num_k_steps);
        }
        if (op.active_threads_idx >= 0) {
          op.cpu_argv[op.active_threads_idx] =
              static_cast<uint64_t>(active_threads);
        }
        const int32_t rc = op.cpu_argv_fn(op.cpu_argv.data());
        TVM_FFI_CHECK_EQ(rc, 0, RuntimeError)
            << "CPU kernel returned non-zero status " << rc << " for op '"
            << op.name << "'";
      }
      return std::chrono::duration<double, std::milli>(Clock::now() - t0)
          .count();
    };

    for (int32_t w = 0; w < warmup; ++w) {
      run_vk_full();
    }
    std::vector<double> vk_samples;
    vk_samples.reserve(static_cast<size_t>(runs));
    for (int32_t r = 0; r < runs; ++r) {
      vk_samples.push_back(run_vk_full());
    }

    for (int32_t w = 0; w < warmup; ++w) {
      run_cpu_full();
    }
    std::vector<double> cpu_samples;
    cpu_samples.reserve(static_cast<size_t>(runs));
    for (int32_t r = 0; r < runs; ++r) {
      cpu_samples.push_back(run_cpu_full());
    }

    ffi::Map<ffi::String, ffi::Any> out;
    out.Set("vk_batch_ms", median_of(vk_samples));
    out.Set("cpu_batch_ms", median_of(cpu_samples));
    return out;
  }

private:
  static void DispatchVulkanOp(NativeOp &op, int32_t cpu_tiles,
                               int32_t tail_start, int32_t gpu_tiles,
                               int32_t completed_k, int32_t num_resume) {
    const int32_t base = op.n_orig_params + op.n_states;
    int32_t argc = base;
    if (op.kloop_enabled && op.multicore_enabled) {
      // resume_meta_vk is already cached at op.vk_call_hold[base].
      argc = base + 1;
      op.vk_call_hold[argc++] = static_cast<int64_t>(num_resume);
      op.vk_call_hold[argc++] = static_cast<int64_t>(tail_start);
      op.vk_call_hold[argc++] = static_cast<int64_t>(gpu_tiles);
    } else if (op.kloop_enabled) {
      op.vk_call_hold[argc++] = static_cast<int64_t>(cpu_tiles);
      op.vk_call_hold[argc++] = static_cast<int64_t>(gpu_tiles);
      op.vk_call_hold[argc++] = static_cast<int64_t>(completed_k);
    } else {
      op.vk_call_hold[argc++] = static_cast<int64_t>(cpu_tiles);
      op.vk_call_hold[argc++] = static_cast<int64_t>(gpu_tiles);
    }
    for (int32_t i = 0; i < argc; ++i) {
      op.vk_arg_views[i] = ffi::AnyView(op.vk_call_hold[i]);
    }
    ffi::Any rv;
    op.vk_fn.CallPacked(ffi::PackedArgs(op.vk_arg_views.data(), argc), &rv);
  }

  RuntimeConfig rt_cfg_;
  std::mutex run_mu_;
  std::vector<std::unique_ptr<NativeOp>> ops_;
  std::unordered_map<std::string, int32_t> op_index_by_name_;
  std::unordered_map<std::string, std::vector<std::pair<int32_t, int32_t>>>
      global_scalar_targets_;
};

struct PipelineRegistry {
  std::mutex mu;
  int64_t next_id{1};
  std::unordered_map<int64_t, std::shared_ptr<NativePipeline>> pipelines;
};

PipelineRegistry &GetPipelineRegistry() {
  static auto *registry = new PipelineRegistry();
  return *registry;
}

int64_t CreatePipeline(ffi::Map<ffi::String, ffi::Any> spec) {
  auto pipeline = std::make_shared<NativePipeline>(spec);
  auto &registry = GetPipelineRegistry();
  std::lock_guard<std::mutex> lock(registry.mu);
  const int64_t id = registry.next_id++;
  registry.pipelines.emplace(id, std::move(pipeline));
  return id;
}

void UpdatePipelineOpCost(int64_t pipeline_id, int32_t op_idx,
                          double cpu_base_ms, double vk_fixed_ms,
                          double vk_full_ms, double gpu_slowdown_ema,
                          int64_t num_gpu_observations) {
  std::shared_ptr<NativePipeline> pipeline;
  {
    auto &registry = GetPipelineRegistry();
    std::lock_guard<std::mutex> lock(registry.mu);
    auto it = registry.pipelines.find(pipeline_id);
    TVM_FFI_CHECK(it != registry.pipelines.end(), ValueError)
        << "Unknown handoff pipeline_id: " << pipeline_id;
    pipeline = it->second;
  }
  pipeline->UpdateOpCost(op_idx, cpu_base_ms, vk_fixed_ms, vk_full_ms,
                         gpu_slowdown_ema, num_gpu_observations);
}

ffi::Map<ffi::String, ffi::Any>
RunPipeline(int64_t pipeline_id, ffi::Map<ffi::String, ffi::Any> run_cfg) {
  std::shared_ptr<NativePipeline> pipeline;
  {
    auto &registry = GetPipelineRegistry();
    std::lock_guard<std::mutex> lock(registry.mu);
    auto it = registry.pipelines.find(pipeline_id);
    TVM_FFI_CHECK(it != registry.pipelines.end(), ValueError)
        << "Unknown handoff pipeline_id: " << pipeline_id;
    pipeline = it->second;
  }
  return pipeline->Run(run_cfg);
}

ffi::Map<ffi::String, ffi::Any>
BenchmarkPipelineBackends(int64_t pipeline_id,
                          ffi::Map<ffi::String, ffi::Any> cfg) {
  std::shared_ptr<NativePipeline> pipeline;
  {
    auto &registry = GetPipelineRegistry();
    std::lock_guard<std::mutex> lock(registry.mu);
    auto it = registry.pipelines.find(pipeline_id);
    TVM_FFI_CHECK(it != registry.pipelines.end(), ValueError)
        << "Unknown handoff pipeline_id: " << pipeline_id;
    pipeline = it->second;
  }
  return pipeline->BenchmarkBackends(cfg);
}

void DestroyPipeline(int64_t pipeline_id) {
  std::shared_ptr<NativePipeline> dropped;
  {
    auto &registry = GetPipelineRegistry();
    std::lock_guard<std::mutex> lock(registry.mu);
    auto it = registry.pipelines.find(pipeline_id);
    if (it != registry.pipelines.end()) {
      dropped = std::move(it->second);
      registry.pipelines.erase(it);
    }
  }
}

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("tl.handoff.create_pipeline", CreatePipeline)
      .def("tl.handoff.update_pipeline_op_cost", UpdatePipelineOpCost)
      .def("tl.handoff.run_pipeline", RunPipeline)
      .def("tl.handoff.benchmark_pipeline_backends", BenchmarkPipelineBackends)
      .def("tl.handoff.destroy_pipeline", DestroyPipeline);
}

} // namespace handoff
} // namespace tl
} // namespace tvm
