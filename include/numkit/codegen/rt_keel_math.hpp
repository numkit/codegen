#pragma once
// numkit/codegen/rt_keel_math.hpp
//
// Pure-keel constructors, shape queries, vmath-accelerated elementary math,
// and reductions. Zero STL headers, zero raw ints/floats, zero Engine dep.

#include <numkit/codegen/rt_keel_linalg.hpp>

#include <keel/vmath.h>

namespace numkit::codegen::rt {

template <typename T = keel::f64> inline Tensor<T> zeros1(keel::f64 n)
{ const keel::usize d = toDim(n); return Tensor<T>::zeros(d, d); }
template <typename T = keel::f64> inline Tensor<T> zeros2(keel::f64 r, keel::f64 c)
{ return Tensor<T>::zeros(toDim(r), toDim(c)); }
template <typename T = keel::f64> inline Tensor<T> zerosNd(keel::ArrayRef<keel::usize> shape)
{ Tensor<T> out = Tensor<T>::uninitNd(shape); out.data.assign(out.numel(), T{}); return out; }
template <typename T = keel::f64> inline Tensor<T> uninit1(keel::f64 n)
{ const keel::usize d = toDim(n); return Tensor<T>::uninit(d, d); }
template <typename T = keel::f64> inline Tensor<T> uninit2(keel::f64 r, keel::f64 c)
{ return Tensor<T>::uninit(toDim(r), toDim(c)); }
template <typename T = keel::f64> inline Tensor<T> uninitNd(keel::ArrayRef<keel::usize> shape)
{ return Tensor<T>::uninitNd(shape); }
template <typename T = keel::f64> inline Tensor<T> ones1(keel::f64 n)
{ const keel::usize d = toDim(n); return Tensor<T>::ones(d, d); }
template <typename T = keel::f64> inline Tensor<T> ones2(keel::f64 r, keel::f64 c)
{ return Tensor<T>::ones(toDim(r), toDim(c)); }
template <typename T = keel::f64> inline Tensor<T> onesNd(keel::ArrayRef<keel::usize> shape)
{
    Tensor<T> out = Tensor<T>::uninitNd(shape);
    for (keel::usize i = 0u; i < out.numel(); ++i) out.data[i] = T(1);
    return out;
}
inline Tensor<keel::f64> eye2(keel::f64 r, keel::f64 c)
{
    const keel::usize nr = toDim(r), nc = toDim(c);
    Tensor<keel::f64> out = Tensor<keel::f64>::zeros(nr, nc);
    const keel::usize m = nr < nc ? nr : nc;
    for (keel::usize i = 0u; i < m; ++i) out.data[i * nr + i] = 1.0;
    return out;
}
inline Tensor<keel::f64> eye1(keel::f64 n) { return eye2(n, n); }

template <typename T> requires (!isTensorV<T>) inline keel::f64 fn_numel(T) noexcept { return 1.0; }
template <typename T> inline keel::f64 fn_numel(const Tensor<T> &t) noexcept { return keel::as<keel::f64>(t.numel()); }
template <typename T> requires (!isTensorV<T>) inline keel::f64 fn_length(T) noexcept { return 1.0; }
template <typename T> inline keel::f64 fn_length(const Tensor<T> &t) noexcept
{
    if (t.isEmpty()) return 0.0;
    keel::usize m = 0u;
    for (keel::usize k = 0u; k < t.dims.size(); ++k) if (t.dims[k] > m) m = t.dims[k];
    return keel::as<keel::f64>(m);
}
template <typename T> requires (!isTensorV<T>) inline keel::f64 fn_ndims(T) noexcept { return 2.0; }
template <typename T> inline keel::f64 fn_ndims(const Tensor<T> &t) noexcept { return keel::as<keel::f64>(t.ndim()); }
template <typename T> requires (!isTensorV<T>) inline Tensor<keel::f64> fn_size(T)
{ const keel::f64 d[2] = {1.0, 1.0}; return Tensor<keel::f64>::rowVec(keel::ArrayRef<keel::f64>(d, 2u)); }
template <typename T> inline Tensor<keel::f64> fn_size(const Tensor<T> &t)
{
    const keel::usize nd = t.ndim();
    Tensor<keel::f64> out = Tensor<keel::f64>::uninit(1u, nd);
    for (keel::usize k = 0u; k < nd; ++k) out.data[k] = keel::as<keel::f64>(t.dim(k));
    return out;
}
template <typename T> requires (!isTensorV<T>) inline keel::f64 fn_size(T, keel::f64) noexcept { return 1.0; }
template <typename T> inline keel::f64 fn_size(const Tensor<T> &t, keel::f64 dim1)
{ return keel::as<keel::f64>(t.dim(checkIdx1Grow(dim1))); }
template <typename T> requires (!isTensorV<T>) inline void fn_size2(T, keel::f64 &r, keel::f64 &c) noexcept { r = 1.0; c = 1.0; }
template <typename T> inline void fn_size2(const Tensor<T> &t, keel::f64 &r, keel::f64 &c) noexcept
{
    r = keel::as<keel::f64>(t.rows());
    keel::usize rest = 1u;
    for (keel::usize k = 1u; k < t.ndim(); ++k) rest *= t.dim(k);
    c = keel::as<keel::f64>(rest);
}

template <typename T> requires (!isTensorV<T>) inline bool fn_isempty(T) noexcept { return false; }
template <typename T> inline bool fn_isempty(const Tensor<T> &t) noexcept { return t.isEmpty(); }
template <typename T> requires (!isTensorV<T>) inline bool fn_isscalar(T) noexcept { return true; }
template <typename T> inline bool fn_isscalar(const Tensor<T> &t) noexcept { return t.numel() == 1u; }
template <typename T> requires (!isTensorV<T>) inline bool fn_isrow(T) noexcept { return true; }
template <typename T> inline bool fn_isrow(const Tensor<T> &t) noexcept { return t.ndim() == 2u && t.rows() == 1u; }
template <typename T> requires (!isTensorV<T>) inline bool fn_iscolumn(T) noexcept { return true; }
template <typename T> inline bool fn_iscolumn(const Tensor<T> &t) noexcept { return t.ndim() == 2u && t.cols() == 1u; }
template <typename T> requires (!isTensorV<T>) inline bool fn_isvector(T) noexcept { return true; }
template <typename T> inline bool fn_isvector(const Tensor<T> &t) noexcept { return fn_isrow(t) || fn_iscolumn(t); }
template <typename T> requires (!isTensorV<T>) inline bool fn_isreal(T) noexcept { return !isComplexV<T>; }
template <typename T> inline bool fn_isreal(const Tensor<T> &) noexcept { return !isComplexV<T>; }
template <typename T> requires (!isTensorV<T>) inline bool fn_islogical(T) noexcept { return keel::IsSame<T, bool>; }
template <typename T> inline bool fn_islogical(const Tensor<T> &) noexcept { return keel::IsSame<T, bool>; }
template <typename T> requires (!isTensorV<T>) inline bool fn_isnumeric(T) noexcept { return !keel::IsSame<T, bool> && !keel::IsSame<T, char>; }
template <typename T> inline bool fn_isnumeric(const Tensor<T> &) noexcept { return !keel::IsSame<T, bool> && !keel::IsSame<T, char>; }

template <typename T> inline Tensor<T> fn_reshape(const Tensor<T> &x, keel::f64 r, keel::f64 c)
{
    const keel::usize nr = toDim(r), nc = toDim(c);
    if (nr * nc != x.numel()) throw keel::Exception("reshape: element count mismatch");
    Tensor<T> out = x;
    out.dims.clear();
    out.dims.push_back(nr);
    out.dims.push_back(nc);
    return out;
}
template <typename T> inline Tensor<T> fn_repmat(const Tensor<T> &x, keel::f64 rf, keel::f64 cf)
{
    const keel::usize mr = toDim(rf), mc = toDim(cf);
    const keel::usize xr = x.rows(), xc = x.cols();
    const T *xp = x.raw();
    Tensor<T> out = Tensor<T>::uninit(xr * mr, xc * mc);
    for (keel::usize tc = 0u; tc < mc; ++tc)
        for (keel::usize tr = 0u; tr < mr; ++tr)
            for (keel::usize j = 0u; j < xc; ++j)
                for (keel::usize i = 0u; i < xr; ++i)
                    out.data[(tc * xc + j) * (xr * mr) + (tr * xr + i)] = xp[j * xr + i];
    return out;
}
template <typename T> requires (!isTensorV<T>) inline Tensor<T> fn_repmat(T s, keel::f64 r, keel::f64 c)
{ return Tensor<T>::fill(toDim(r), toDim(c), s); }

#define NUMKIT_RT_MATH1(NAME, SCALL, VMFN)                                                   \
    inline keel::f64 NAME(keel::f64 x) noexcept { return (SCALL); }                      \
    inline keel::f32 NAME(keel::f32 x) noexcept { return keel::as<keel::f32>(NAME(keel::as<keel::f64>(x))); } \
    inline c128 NAME(c128 z) noexcept { c128 r{}; keel::vmath::VMFN<c128>(&z, &r, 1u); return r; } \
    inline c64  NAME(c64 z)  noexcept { c64 r{};  keel::vmath::VMFN<c64>(&z, &r, 1u); return r; }  \
    template <typename T> inline auto NAME(const Tensor<T> &t) {                         \
        if constexpr (isVmathFloatV<T>) {                                                \
            Tensor<T> out = Tensor<T>::uninitNd(t.dims.as_ref());                        \
            keel::vmath::VMFN<T>(t.raw(), out.rawMut(), t.numel());                      \
            return out;                                                                  \
        } else {                                                                         \
            using R = decltype(NAME(T{}));                                               \
            return unaryMap<R>(t, [](T v) { return NAME(v); });                          \
        }                                                                                \
    }

NUMKIT_RT_MATH1(fn_sqrt,  keel::sqrt(x),  sqrt)
NUMKIT_RT_MATH1(fn_exp,   keel::exp(x),   exp)
NUMKIT_RT_MATH1(fn_log,   keel::log(x),   log)
NUMKIT_RT_MATH1(fn_log2,  keel::log2(x),  log2)
NUMKIT_RT_MATH1(fn_log10, keel::log10(x), log10)
NUMKIT_RT_MATH1(fn_sin,   keel::sin(x),   sin)
NUMKIT_RT_MATH1(fn_cos,   keel::cos(x),   cos)
NUMKIT_RT_MATH1(fn_tan,   keel::tan(x),   tan)
NUMKIT_RT_MATH1(fn_asin,  keel::asin(x),  asin)
NUMKIT_RT_MATH1(fn_acos,  keel::acos(x),  acos)
NUMKIT_RT_MATH1(fn_atan,  keel::atan(x),  atan)
NUMKIT_RT_MATH1(fn_sinh,  keel::sinh(x),  sinh)
NUMKIT_RT_MATH1(fn_cosh,  keel::cosh(x),  cosh)
NUMKIT_RT_MATH1(fn_tanh,  keel::tanh(x),  tanh)
NUMKIT_RT_MATH1(fn_floor, keel::floor(x), floor)
NUMKIT_RT_MATH1(fn_ceil,  keel::ceil(x),  ceil)
NUMKIT_RT_MATH1(fn_round, keel::round(x), round)
NUMKIT_RT_MATH1(fn_fix,   keel::trunc(x), trunc)
NUMKIT_RT_MATH1(fn_sign,  keel::is_nan(x) ? x : (x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0)), sign)
#undef NUMKIT_RT_MATH1

inline keel::f64 fn_abs(keel::f64 x) noexcept { return keel::abs(x); }
inline keel::f32 fn_abs(keel::f32 x) noexcept { return keel::abs(x); }
inline keel::f64 fn_abs(c128 z) noexcept { return keel::hypot(z.real(), z.imag()); }
inline keel::f32 fn_abs(c64 z) noexcept { return keel::hypot(z.real(), z.imag()); }
template <typename T> inline auto fn_abs(const Tensor<T> &t)
{
    using R = decltype(fn_abs(T{}));
    if constexpr (isVmathFloatV<T>) {
        Tensor<R> out = Tensor<R>::uninitNd(t.dims.as_ref());
        keel::vmath::abs<T>(t.raw(), out.rawMut(), t.numel());
        return out;
    } else {
        return unaryMap<R>(t, [](T v) { return fn_abs(v); });
    }
}

template <typename T> requires (!isTensorV<T>) inline bool fn_isnan(T x) noexcept { return isComplexV<T> ? false : keel::is_nan(x); }
template <typename T> inline Tensor<bool> fn_isnan(const Tensor<T> &t) { return unaryMap<bool>(t, [](T v) { return fn_isnan(v); }); }
template <typename T> requires (!isTensorV<T>) inline bool fn_isinf(T x) noexcept { return isComplexV<T> ? false : keel::is_inf(x); }
template <typename T> inline Tensor<bool> fn_isinf(const Tensor<T> &t) { return unaryMap<bool>(t, [](T v) { return fn_isinf(v); }); }
template <typename T> requires (!isTensorV<T>) inline bool fn_isfinite(T x) noexcept { return isComplexV<T> ? true : keel::is_finite(x); }
template <typename T> inline Tensor<bool> fn_isfinite(const Tensor<T> &t) { return unaryMap<bool>(t, [](T v) { return fn_isfinite(v); }); }

inline keel::f64 fn_real(c128 z) noexcept { return z.real(); }
inline keel::f32 fn_real(c64 z) noexcept { return z.real(); }
inline keel::f64 fn_real(keel::f64 x) noexcept { return x; }
inline keel::f32 fn_real(keel::f32 x) noexcept { return x; }
template <typename T> inline auto fn_real(const Tensor<T> &t)
{
    if constexpr (isComplexV<T>) {
        using R = keel::linalg::RealOf<T>;
        Tensor<R> out = Tensor<R>::uninitNd(t.dims.as_ref());
        keel::vmath::real<T>(t.raw(), out.rawMut(), t.numel());
        return out;
    } else { return t; }
}
inline keel::f64 fn_imag(c128 z) noexcept { return z.imag(); }
inline keel::f32 fn_imag(c64 z) noexcept { return z.imag(); }
inline keel::f64 fn_imag(keel::f64) noexcept { return 0.0; }
inline keel::f32 fn_imag(keel::f32) noexcept { return 0.0f; }
template <typename T> inline auto fn_imag(const Tensor<T> &t)
{
    if constexpr (isComplexV<T>) {
        using R = keel::linalg::RealOf<T>;
        Tensor<R> out = Tensor<R>::uninitNd(t.dims.as_ref());
        keel::vmath::imag<T>(t.raw(), out.rawMut(), t.numel());
        return out;
    } else {
        Tensor<T> out = Tensor<T>::uninitNd(t.dims.as_ref());
        for (keel::usize i = 0u; i < out.numel(); ++i) out.data[i] = T{};
        return out;
    }
}
template <typename T> requires (!isTensorV<T>) inline T fn_conj(T x) noexcept { return conjElem(x); }
template <typename T> inline Tensor<T> fn_conj(const Tensor<T> &t)
{
    if constexpr (isComplexV<T>) {
        Tensor<T> out = Tensor<T>::uninitNd(t.dims.as_ref());
        keel::vmath::conj<T>(t.raw(), out.rawMut(), t.numel());
        return out;
    } else { return t; }
}

inline keel::f64 fn_angle(keel::f64 x) noexcept { return x < 0.0 ? 3.14159265358979323846 : 0.0; }
inline keel::f32 fn_angle(keel::f32 x) noexcept { return x < 0.0f ? 3.14159265358979323846f : 0.0f; }
inline keel::f64 fn_angle(c128 z) noexcept { return keel::atan2(z.imag(), z.real()); }
inline keel::f32 fn_angle(c64 z) noexcept { return keel::as<keel::f32>(keel::atan2(keel::as<keel::f64>(z.imag()), keel::as<keel::f64>(z.real()))); }
template <typename T> inline auto fn_angle(const Tensor<T> &t)
{
    using R = decltype(fn_angle(T{}));
    if constexpr (isComplexV<T>) {
        Tensor<R> out = Tensor<R>::uninitNd(t.dims.as_ref());
        keel::vmath::arg<T>(t.raw(), out.rawMut(), t.numel());
        return out;
    } else {
        return unaryMap<R>(t, [](T v) { return fn_angle(v); });
    }
}

inline keel::f64 fn_min(keel::f64 a, keel::f64 b) noexcept { return keel::fmin(a, b); }
inline keel::f64 fn_max(keel::f64 a, keel::f64 b) noexcept { return keel::fmax(a, b); }
template <typename T> inline Tensor<keel::f64> fn_min(const Tensor<T> &a, const Tensor<T> &b) { return binaryMap<keel::f64>(a, b, [](T x, T y) { return keel::fmin(keel::as<keel::f64>(x), keel::as<keel::f64>(y)); }); }
template <typename T> inline Tensor<keel::f64> fn_max(const Tensor<T> &a, const Tensor<T> &b) { return binaryMap<keel::f64>(a, b, [](T x, T y) { return keel::fmax(keel::as<keel::f64>(x), keel::as<keel::f64>(y)); }); }

template <typename T> requires (!isTensorV<T>) inline T fn_sum(T x) noexcept { return x; }
template <typename T> inline T fn_sum(const Tensor<T> &t) noexcept { T a{}; const T *p = t.raw(); for (keel::usize i = 0u; i < t.numel(); ++i) a += p[i]; return a; }
template <typename T> inline Tensor<T> fn_sum(const Tensor<T> &t, keel::f64 dim1)
{
    const keel::usize r = t.rows(), c = t.cols();
    const T *p = t.raw();
    if (dim1 == 2.0) {
        Tensor<T> out = Tensor<T>::zeros(r, 1u);
        for (keel::usize j = 0u; j < c; ++j) for (keel::usize i = 0u; i < r; ++i) out.data[i] += p[j * r + i];
        return out;
    }
    Tensor<T> out = Tensor<T>::zeros(1u, c);
    for (keel::usize j = 0u; j < c; ++j) for (keel::usize i = 0u; i < r; ++i) out.data[j] += p[j * r + i];
    return out;
}
template <typename T> requires (!isTensorV<T>) inline T fn_prod(T x) noexcept { return x; }
template <typename T> inline T fn_prod(const Tensor<T> &t) noexcept { T a(1); const T *p = t.raw(); for (keel::usize i = 0u; i < t.numel(); ++i) a *= p[i]; return a; }
template <typename T> requires (!isTensorV<T>) inline keel::f64 fn_mean(T x) noexcept { return keel::as<keel::f64>(x); }
template <typename T> inline keel::f64 fn_mean(const Tensor<T> &t) noexcept
{ return t.isEmpty() ? kNaN : keel::as<keel::f64>(fn_sum(t)) / keel::as<keel::f64>(t.numel()); }
template <typename T> inline keel::f64 fn_dot(const Tensor<T> &a, const Tensor<T> &b)
{
    if (a.numel() != b.numel()) throw keel::Exception("dot: length mismatch");
    keel::f64 acc = 0.0;
    const T *ap = a.raw(), *bp = b.raw();
    for (keel::usize i = 0u; i < a.numel(); ++i) acc += keel::as<keel::f64>(ap[i]) * keel::as<keel::f64>(bp[i]);
    return acc;
}
template <typename T> requires (!isTensorV<T>) inline T fn_min(T x) noexcept { return x; }
template <typename T> requires (!isTensorV<T>) inline T fn_max(T x) noexcept { return x; }
template <typename T> inline void fn_min2(const Tensor<T> &t, T &val, keel::f64 &idx1)
{
    if (t.isEmpty()) { val = T{}; idx1 = 0.0; return; }
    const T *p = t.raw();
    val = p[0u]; keel::usize best = 0u;
    for (keel::usize i = 1u; i < t.numel(); ++i) if (p[i] < val) { val = p[i]; best = i; }
    idx1 = keel::as<keel::f64>(best + 1u);
}
template <typename T> inline void fn_max2(const Tensor<T> &t, T &val, keel::f64 &idx1)
{
    if (t.isEmpty()) { val = T{}; idx1 = 0.0; return; }
    const T *p = t.raw();
    val = p[0u]; keel::usize best = 0u;
    for (keel::usize i = 1u; i < t.numel(); ++i) if (p[i] > val) { val = p[i]; best = i; }
    idx1 = keel::as<keel::f64>(best + 1u);
}
template <typename T> inline T fn_min(const Tensor<T> &t) { T v{}; keel::f64 i = 0.0; fn_min2(t, v, i); return v; }
template <typename T> inline T fn_max(const Tensor<T> &t) { T v{}; keel::f64 i = 0.0; fn_max2(t, v, i); return v; }
template <typename T> requires (!isTensorV<T>) inline bool fn_any(T x) noexcept { return x != T{}; }
template <typename T> inline bool fn_any(const Tensor<T> &t) noexcept { const T *p = t.raw(); for (keel::usize i = 0u; i < t.numel(); ++i) if (p[i] != T{}) return true; return false; }
template <typename T> requires (!isTensorV<T>) inline bool fn_all(T x) noexcept { return x != T{}; }
template <typename T> inline bool fn_all(const Tensor<T> &t) noexcept { const T *p = t.raw(); for (keel::usize i = 0u; i < t.numel(); ++i) if (p[i] == T{}) return false; return true; }

[[noreturn]] inline void fn_error(keel::StringRef msg) { throw keel::Exception(keel::String::from(msg).c_str()); }
[[noreturn]] inline void fn_error(const Tensor<char> &msg) { fn_error(keel::StringRef(msg.raw(), msg.numel())); }

} // namespace numkit::codegen::rt
