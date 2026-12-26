#pragma once
// numkit/codegen/rt_keel_base.hpp
// Base runtime helpers & pinned COW storage for rt::Tensor<T>.

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/exception.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

namespace numkit::codegen::rt {

[[noreturn]] inline void rtThrow(keel::StringRef msg) {
#if KEEL_HAS_EXCEPTIONS
    throw keel::Exception(msg);
#else
    keel::eprintln("Error: {}", msg.empty() ? keel::StringRef("runtime error") : msg);
#if defined(_MSC_VER)
    __debugbreak();
    for (;;) {}
#else
    __builtin_trap();
#endif
#endif
}

using c64  = keel::c32;  // 64-bit complex (two keel::f32 lanes)
using c128 = keel::c64;  // 128-bit complex (two keel::f64 lanes)

template <typename T>
using Handle = keel::Arc<T>;

inline constexpr keel::usize kMaxIndex =
    (sizeof(keel::usize) >= 8u) ? keel::as<keel::usize>((1ULL << 53) - 1ULL)
                                : keel::as<keel::usize>(0x7fffffffULL);
inline constexpr keel::f64 kMaxIndexF64 = keel::as<keel::f64>(kMaxIndex);

inline keel::usize toDim(keel::f64 x)
{
    if (!keel::is_finite(x)) rtThrow("dimension must be finite");
    if (x <= 0.0) return 0u;
    if (x > kMaxIndexF64) rtThrow("dimension exceeds maximum indexable extent");
    const keel::f64 f = keel::floor(x);
    if (f != x) rtThrow("dimension must be an integer");
    return keel::as<keel::usize>(f);
}

inline keel::usize checkIdx1(keel::f64 idx1, keel::usize extent)
{
    if (!keel::is_finite(idx1) || idx1 < 1.0 || idx1 > kMaxIndexF64)
        rtThrow("index must be a positive integer");
    const keel::usize u = keel::as<keel::usize>(idx1);
    if (keel::as<keel::f64>(u) != idx1) rtThrow("index must be an integer");
    if (u > extent) rtThrow("index exceeds array bounds");
    return u - 1u;
}

inline keel::usize checkIdx1Int(keel::i64 idx1, keel::usize extent)
{
    if (idx1 < 1 || keel::as<keel::u64>(idx1) > keel::as<keel::u64>(extent))
        rtThrow("index exceeds array bounds");
    return keel::as<keel::usize>(idx1 - 1);
}

inline keel::usize checkIdx1Grow(keel::f64 idx1)
{
    if (!keel::is_finite(idx1) || idx1 < 1.0 || idx1 > kMaxIndexF64)
        rtThrow("index must be a positive integer");
    const keel::usize u = keel::as<keel::usize>(idx1);
    if (keel::as<keel::f64>(u) != idx1) rtThrow("index must be an integer");
    return u - 1u;
}

inline keel::usize sliceCount(keel::f64 start, keel::f64 step, keel::f64 stop)
{
    if (!keel::is_finite(start) || !keel::is_finite(step) || !keel::is_finite(stop) || step == 0.0)
        return 0u;
    if ((step > 0.0 && start > stop) || (step < 0.0 && start < stop))
        return 0u;
    const keel::f64 raw = (stop - start) / step;
    if (!keel::is_finite(raw) || raw < 0.0 || raw >= kMaxIndexF64)
        return 0u;
    return keel::as<keel::usize>(keel::floor(raw + 1e-12)) + 1u;
}

template <typename T>
struct TensorStorage {
    keel::Array<T> data;
    keel::u32      borrowPinCount = 0u;
    TensorStorage() noexcept = default;
    explicit TensorStorage(keel::Array<T> d) noexcept : data(keel::move(d)), borrowPinCount(0u) {}
    void assign(keel::usize n, const T &val) { data.assign(n, val); }
};

} // namespace numkit::codegen::rt
