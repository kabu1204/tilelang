#pragma once

#include <atomic>
#include <cmath>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
using half = _Float16;
#else
#include "half.hpp"
using half_float::half;
#endif

// Vector types for CPU codegen.
// The C codegen emits vector pointer casts like *(float4*)(ptr + offset)
// and broadcast expressions like ((float4)(v, v, v, v)) where the comma
// expression evaluates to a single value, requiring a one-arg constructor.
template <typename T, int N> struct vec_type {
  T data[N];
  vec_type() = default;
  explicit vec_type(T v) {
    for (int i = 0; i < N; i++)
      data[i] = v;
  }
  template <typename U> explicit vec_type(const vec_type<U, N> &o) {
    for (int i = 0; i < N; i++)
      data[i] = static_cast<T>(o.data[i]);
  }
  vec_type operator-() const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = -data[i];
    return r;
  }
  vec_type operator+(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] + o.data[i];
    return r;
  }
  vec_type operator-(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] - o.data[i];
    return r;
  }
  vec_type operator*(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] * o.data[i];
    return r;
  }
  vec_type operator/(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] / o.data[i];
    return r;
  }
  // Compound assignment — avoids temporary vec_type objects
  vec_type &operator+=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] += o.data[i];
    return *this;
  }
  vec_type &operator-=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] -= o.data[i];
    return *this;
  }
  vec_type &operator*=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] *= o.data[i];
    return *this;
  }
  vec_type &operator/=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] /= o.data[i];
    return *this;
  }
  vec_type operator~() const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = ~data[i];
    return r;
  }
  vec_type operator&(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] & o.data[i];
    return r;
  }
  vec_type operator|(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] | o.data[i];
    return r;
  }
  vec_type operator^(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] ^ o.data[i];
    return r;
  }
  vec_type operator<<(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] << o.data[i];
    return r;
  }
  vec_type operator>>(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] >> o.data[i];
    return r;
  }
  vec_type operator%(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] % o.data[i];
    return r;
  }
  vec_type &operator&=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] &= o.data[i];
    return *this;
  }
  vec_type &operator|=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] |= o.data[i];
    return *this;
  }
  vec_type &operator^=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] ^= o.data[i];
    return *this;
  }
  vec_type &operator<<=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] <<= o.data[i];
    return *this;
  }
  vec_type &operator>>=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] >>= o.data[i];
    return *this;
  }
  vec_type &operator%=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] %= o.data[i];
    return *this;
  }
};

inline float tl_bits_to_f32(uint64_t bits) {
  uint32_t u = static_cast<uint32_t>(bits);
  float v;
  memcpy(&v, &u, sizeof(v));
  return v;
}

inline double tl_bits_to_f64(uint64_t bits) {
  double v;
  memcpy(&v, &bits, sizeof(v));
  return v;
}

#define TL_DEFINE_VEC(T)                                                       \
  using T##2 = vec_type<T, 2>;                                                 \
  using T##4 = vec_type<T, 4>;                                                 \
  using T##8 = vec_type<T, 8>;                                                 \
  using T##16 = vec_type<T, 16>;

TL_DEFINE_VEC(float)
TL_DEFINE_VEC(double)
TL_DEFINE_VEC(half)
TL_DEFINE_VEC(int8_t)
TL_DEFINE_VEC(int16_t)
TL_DEFINE_VEC(int32_t)
TL_DEFINE_VEC(int64_t)
TL_DEFINE_VEC(uint8_t)
TL_DEFINE_VEC(uint16_t)
TL_DEFINE_VEC(uint32_t)
TL_DEFINE_VEC(uint64_t)

#undef TL_DEFINE_VEC

namespace tl {

template <typename T> inline T clamp(T x, T lo, T hi) {
  if (x != x)
    return x;
  if (lo != lo)
    return lo;
  if (hi != hi)
    return hi;
  T lower = x < lo ? lo : x;
  return lower > hi ? hi : lower;
}

template <typename T, int N>
inline vec_type<T, N> clamp(vec_type<T, N> x, vec_type<T, N> lo,
                            vec_type<T, N> hi) {
  vec_type<T, N> result;
  for (int i = 0; i < N; ++i) {
    result.data[i] = clamp(x.data[i], lo.data[i], hi.data[i]);
  }
  return result;
}

template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T max(T a, T b) { return a > b ? a : b; }

template <typename T, int N>
inline vec_type<T, N> min(const vec_type<T, N> &a, const vec_type<T, N> &b) {
  vec_type<T, N> r;
  for (int i = 0; i < N; ++i) {
    r.data[i] = a.data[i] < b.data[i] ? a.data[i] : b.data[i];
  }
  return r;
}

template <typename T, int N>
inline vec_type<T, N> max(const vec_type<T, N> &a, const vec_type<T, N> &b) {
  vec_type<T, N> r;
  for (int i = 0; i < N; ++i) {
    r.data[i] = a.data[i] > b.data[i] ? a.data[i] : b.data[i];
  }
  return r;
}

#define TL_DEFINE_UNARY_MATH(name, fn)                                         \
  inline float name(float x) { return std::fn(x); }                            \
  inline double name(double x) { return std::fn(x); }                          \
  inline half name(half x) {                                                   \
    return static_cast<half>(std::fn(static_cast<float>(x)));                  \
  }                                                                            \
  template <typename T, int N>                                                 \
  inline vec_type<T, N> name(const vec_type<T, N> &x) {                        \
    vec_type<T, N> r;                                                          \
    for (int i = 0; i < N; ++i) {                                              \
      r.data[i] = name(x.data[i]);                                             \
    }                                                                          \
    return r;                                                                  \
  }

TL_DEFINE_UNARY_MATH(exp, exp)
TL_DEFINE_UNARY_MATH(exp2, exp2)
TL_DEFINE_UNARY_MATH(log, log)
TL_DEFINE_UNARY_MATH(log2, log2)
TL_DEFINE_UNARY_MATH(log10, log10)
TL_DEFINE_UNARY_MATH(sqrt, sqrt)
TL_DEFINE_UNARY_MATH(tanh, tanh)
TL_DEFINE_UNARY_MATH(fabs, fabs)
TL_DEFINE_UNARY_MATH(erf, erf)
TL_DEFINE_UNARY_MATH(sin, sin)
TL_DEFINE_UNARY_MATH(cos, cos)
TL_DEFINE_UNARY_MATH(floor, floor)
TL_DEFINE_UNARY_MATH(ceil, ceil)
TL_DEFINE_UNARY_MATH(round, round)
TL_DEFINE_UNARY_MATH(trunc, trunc)

#undef TL_DEFINE_UNARY_MATH

inline float pow(float x, float y) { return std::pow(x, y); }
inline double pow(double x, double y) { return std::pow(x, y); }
inline half pow(half x, half y) {
  return static_cast<half>(
      std::pow(static_cast<float>(x), static_cast<float>(y)));
}
template <typename T, int N>
inline vec_type<T, N> pow(const vec_type<T, N> &x, const vec_type<T, N> &y) {
  vec_type<T, N> r;
  for (int i = 0; i < N; ++i) {
    r.data[i] = pow(x.data[i], y.data[i]);
  }
  return r;
}

} // namespace tl

// Atomic work-stealing and progress helpers for multi-core CPU codegen.
// Typed pointers match TIR CallNode external forward declarations emitted for
// tirx.address_of(BufferLoad).
extern "C" inline int32_t tl_atomic_fetch_add_i32(int32_t *ptr, int32_t delta) {
#if defined(__GNUC__) || defined(__clang__)
  return __atomic_fetch_add(ptr, delta, __ATOMIC_ACQ_REL);
#else
  return reinterpret_cast<std::atomic<int32_t> *>(ptr)->fetch_add(
      delta, std::memory_order_acq_rel);
#endif
}

extern "C" inline int64_t tl_atomic_fetch_add_i64(int64_t *ptr, int64_t delta) {
#if defined(__GNUC__) || defined(__clang__)
  return __atomic_fetch_add(ptr, delta, __ATOMIC_ACQ_REL);
#else
  return reinterpret_cast<std::atomic<int64_t> *>(ptr)->fetch_add(
      delta, std::memory_order_acq_rel);
#endif
}

extern "C" inline int32_t tl_atomic_load_i32(int32_t *ptr) {
#if defined(__GNUC__) || defined(__clang__)
  return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#else
  return reinterpret_cast<const std::atomic<int32_t> *>(ptr)->load(
      std::memory_order_acquire);
#endif
}

// Atomically claims the next tile index below tile_end unless the stop-bit
// (bit 30, 0x40000000) has been set by the preemption monitor. Returns -1 when
// stopped or exhausted without mutating *next_tile.
extern "C" inline int32_t tl_atomic_claim_tile_i32(int32_t *next_tile,
                                                   int32_t tile_end) {
  constexpr int32_t kStopBit = 0x40000000;
#if defined(__GNUC__) || defined(__clang__)
  int32_t cur = __atomic_load_n(next_tile, __ATOMIC_ACQUIRE);
  while (true) {
    if ((cur & kStopBit) != 0 || cur >= tile_end) {
      return -1;
    }
    if (__atomic_compare_exchange_n(next_tile, &cur, cur + 1, /*weak=*/true,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      return cur;
    }
  }
#else
  auto *atom = reinterpret_cast<std::atomic<int32_t> *>(next_tile);
  int32_t cur = atom->load(std::memory_order_acquire);
  while (true) {
    if ((cur & kStopBit) != 0 || cur >= tile_end) {
      return -1;
    }
    if (atom->compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel,
                                    std::memory_order_acquire)) {
      return cur;
    }
  }
#endif
}
