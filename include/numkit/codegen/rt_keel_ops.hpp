#pragma once
// numkit/codegen/rt_keel_ops.hpp
//
// Pure-keel elementwise, logical, and scalar operators.
// Zero STL headers, zero raw integer/float types, zero Engine dependency.

#include <numkit/codegen/rt_keel.hpp>

#include <keel/vmath.h>

namespace numkit::codegen::rt {

inline constexpr keel::f64 kInf = keel::Limits<keel::f64>::infinity();
inline constexpr keel::f64 kNaN = keel::Limits<keel::f64>::quiet_nan();

template <typename T> inline constexpr bool isTensorV = false;
template <typename T> inline constexpr bool isTensorV<Tensor<T>> = true;

template <typename T> inline constexpr bool isComplexV = false;
template <> inline constexpr bool isComplexV<c128> = true;
template <> inline constexpr bool isComplexV<c64>  = true;

template <typename T> inline constexpr bool isVmathFloatV =
    keel::IsSame<T, keel::f64> || keel::IsSame<T, keel::f32> || isComplexV<T>;

template <typename T>
inline Tensor<T> toTensor(const Tensor<T> &t) { return t; }

template <typename T>
    requires (!isTensorV<T>)
inline Tensor<T> toTensor(T s)
{
    Tensor<T> out = Tensor<T>::uninit(1u, 1u);
    out.data[0u] = s;
    return out;
}

template <typename R, typename A, typename Fn>
inline Tensor<R> unaryMap(const Tensor<A> &x, Fn fn)
{
    Tensor<R> out = Tensor<R>::uninitNd(x.dims.as_ref());
    const keel::usize n = x.numel();
    const A *xp = x.raw();
    R *op = out.data.data();
    for (keel::usize i = 0u; i < n; ++i)
        op[i] = fn(xp[i]);
    return out;
}

template <typename R, typename A, typename B, typename Fn>
inline Tensor<R> binaryMap(const Tensor<A> &a, const Tensor<B> &b, Fn fn)
{
    const A *ap = a.raw();
    const B *bp = b.raw();
    if (a.numel() == 1u) {
        const A av = ap[0u];
        Tensor<R> out = Tensor<R>::uninitNd(b.dims.as_ref());
        const keel::usize n = b.numel();
        R *op = out.data.data();
        for (keel::usize i = 0u; i < n; ++i) op[i] = fn(av, bp[i]);
        return out;
    }
    if (b.numel() == 1u) {
        const B bv = bp[0u];
        Tensor<R> out = Tensor<R>::uninitNd(a.dims.as_ref());
        const keel::usize n = a.numel();
        R *op = out.data.data();
        for (keel::usize i = 0u; i < n; ++i) op[i] = fn(ap[i], bv);
        return out;
    }
    const keel::usize ra = a.rows(), ca = a.cols(), rb = b.rows(), cb = b.cols();
    if (ra == rb && ca == cb && a.numel() == b.numel()) {
        Tensor<R> out = Tensor<R>::uninitNd(a.dims.as_ref());
        const keel::usize n = a.numel();
        R *op = out.data.data();
        for (keel::usize i = 0u; i < n; ++i) op[i] = fn(ap[i], bp[i]);
        return out;
    }
    if ((ra == rb || ra == 1u || rb == 1u) && (ca == cb || ca == 1u || cb == 1u)) {
        const keel::usize outR = (ra == 0u || rb == 0u) ? 0u : (ra > rb ? ra : rb);
        const keel::usize outC = (ca == 0u || cb == 0u) ? 0u : (ca > cb ? ca : cb);
        Tensor<R> out = Tensor<R>::uninit(outR, outC);
        R *op = out.data.data();
        for (keel::usize c = 0u; c < outC; ++c) {
            const keel::usize ca0 = (ca == 1u) ? 0u : c;
            const keel::usize cb0 = (cb == 1u) ? 0u : c;
            for (keel::usize r = 0u; r < outR; ++r) {
                const keel::usize ra0 = (ra == 1u) ? 0u : r;
                const keel::usize rb0 = (rb == 1u) ? 0u : r;
                op[c * outR + r] = fn(ap[ca0 * ra + ra0], bp[cb0 * rb + rb0]);
            }
        }
        return out;
    }
    throw keel::Exception("incompatible array sizes for binary operation");
}

template <typename R, typename A, typename B, typename Fn>
    requires (!isTensorV<B>)
inline Tensor<R> binaryMap(const Tensor<A> &a, B b, Fn fn)
{
    Tensor<R> out = Tensor<R>::uninitNd(a.dims.as_ref());
    const keel::usize n = a.numel();
    const A *ap = a.raw();
    R *op = out.data.data();
    for (keel::usize i = 0u; i < n; ++i) op[i] = fn(ap[i], b);
    return out;
}

template <typename R, typename A, typename B, typename Fn>
    requires (!isTensorV<A>)
inline Tensor<R> binaryMap(A a, const Tensor<B> &b, Fn fn)
{
    Tensor<R> out = Tensor<R>::uninitNd(b.dims.as_ref());
    const keel::usize n = b.numel();
    const B *bp = b.raw();
    R *op = out.data.data();
    for (keel::usize i = 0u; i < n; ++i) op[i] = fn(a, bp[i]);
    return out;
}

template <typename T>
    requires (!isTensorV<T>)
inline T powScalar(T a, T b) noexcept
{
    if constexpr (isComplexV<T> || keel::IsSame<T, keel::f32> || keel::IsSame<T, keel::f64>)
        return keel::pow(a, b);
    else
        return keel::as<T>(keel::pow(keel::as<keel::f64>(a), keel::as<keel::f64>(b)));
}

#define NUMKIT_RT_DEF_BINOP(NAME, EXPR)                                                      \
    template <typename A, typename B>                                                    \
        requires (!isTensorV<A> && !isTensorV<B>)                                        \
    inline auto NAME(A a, B b) noexcept { return (EXPR); }                               \
    template <typename A, typename B>                                                    \
    inline auto NAME(const Tensor<A> &a, const Tensor<B> &b) {                           \
        using R = decltype(NAME(A{}, B{}));                                              \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<B>)                           \
    inline auto NAME(const Tensor<A> &a, B b) {                                          \
        using R = decltype(NAME(A{}, B{}));                                              \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<A>)                           \
    inline auto NAME(A a, const Tensor<B> &b) {                                          \
        using R = decltype(NAME(A{}, B{}));                                              \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }

NUMKIT_RT_DEF_BINOP(add,    a + b)
NUMKIT_RT_DEF_BINOP(sub,    a - b)
NUMKIT_RT_DEF_BINOP(ewMul,  a * b)
NUMKIT_RT_DEF_BINOP(ewDiv,  a / b)
NUMKIT_RT_DEF_BINOP(ewLdiv, b / a)
NUMKIT_RT_DEF_BINOP(cmpEq,  a == b)
NUMKIT_RT_DEF_BINOP(cmpNe,  a != b)
NUMKIT_RT_DEF_BINOP(cmpLt,  a < b)
NUMKIT_RT_DEF_BINOP(cmpGt,  a > b)
NUMKIT_RT_DEF_BINOP(cmpLe,  a <= b)
NUMKIT_RT_DEF_BINOP(cmpGe,  a >= b)
NUMKIT_RT_DEF_BINOP(ewAnd,  (a != A{}) && (b != B{}))
NUMKIT_RT_DEF_BINOP(ewOr,   (a != A{}) || (b != B{}))
#undef NUMKIT_RT_DEF_BINOP

template <typename A, typename B>
    requires (!isTensorV<A> && !isTensorV<B>)
inline auto ewPow(A a, B b) noexcept
{
    using R = decltype(a + b);
    return powScalar(castVal<R>(a), castVal<R>(b));
}

template <typename A, typename B>
inline auto ewPow(const Tensor<A> &a, const Tensor<B> &b)
{
    using R = decltype(A{} + B{});
    if constexpr (keel::IsSame<A, B> && isVmathFloatV<A>) {
        if (a.rows() == b.rows() && a.cols() == b.cols() && a.numel() == b.numel()) {
            Tensor<A> out = Tensor<A>::uninitNd(a.dims.as_ref());
            keel::vmath::pow<A>(a.raw(), b.raw(), out.rawMut(), a.numel());
            return out;
        }
        if (b.numel() == 1u) {
            Tensor<A> out = Tensor<A>::uninitNd(a.dims.as_ref());
            keel::vmath::pow_scalar<A>(a.raw(), b.raw()[0u], out.rawMut(), a.numel());
            return out;
        }
        if (a.numel() == 1u) {
            Tensor<A> out = Tensor<A>::uninitNd(b.dims.as_ref());
            keel::vmath::scalar_pow<A>(a.raw()[0u], b.raw(), out.rawMut(), b.numel());
            return out;
        }
    }
    return binaryMap<R>(a, b, [](A x, B y) { return ewPow(x, y); });
}

template <typename A, typename B>
    requires (!isTensorV<B>)
inline auto ewPow(const Tensor<A> &a, B b)
{
    using R = decltype(A{} + B{});
    if constexpr (keel::IsSame<A, R> && isVmathFloatV<R>) {
        Tensor<R> out = Tensor<R>::uninitNd(a.dims.as_ref());
        keel::vmath::pow_scalar<R>(a.raw(), keel::as<R>(b), out.rawMut(), a.numel());
        return out;
    }
    return binaryMap<R>(a, b, [](A x, B y) { return ewPow(x, y); });
}

template <typename A, typename B>
    requires (!isTensorV<A>)
inline auto ewPow(A a, const Tensor<B> &b)
{
    using R = decltype(A{} + B{});
    if constexpr (keel::IsSame<B, R> && isVmathFloatV<R>) {
        Tensor<R> out = Tensor<R>::uninitNd(b.dims.as_ref());
        keel::vmath::scalar_pow<R>(keel::as<R>(a), b.raw(), out.rawMut(), b.numel());
        return out;
    }
    return binaryMap<R>(a, b, [](A x, B y) { return ewPow(x, y); });
}

template <typename T> inline keel::f64 endExtent(const Tensor<T> &t, keel::usize d, bool lin) noexcept
{ return keel::as<keel::f64>(lin ? t.numel() : t.dim(d)); }
template <typename T> requires (!isTensorV<T>) inline keel::f64 endExtent(T, keel::usize, bool) noexcept { return 1.0; }
template <typename T> requires (!isTensorV<T>) inline T unaryPlus(T x) noexcept { return +x; }
template <typename T> inline Tensor<T> unaryPlus(const Tensor<T> &x) { return x; }
template <typename T> requires (!isTensorV<T>) inline T unaryMinus(T x) noexcept { return -x; }
template <typename T> inline Tensor<T> unaryMinus(const Tensor<T> &x) { return unaryMap<T>(x, [](T v) { return -v; }); }
template <typename T> requires (!isTensorV<T>) inline bool unaryNot(T x) noexcept { return x == T{}; }
template <typename T> inline Tensor<bool> unaryNot(const Tensor<T> &x) { return unaryMap<bool>(x, [](T v) { return v == T{}; }); }
template <typename T> inline T conjElem(T x) noexcept { if constexpr (isComplexV<T>) return T(x.real(), -x.imag()); else return x; }
template <typename T> requires (!isTensorV<T>) inline T ctranspose(T x) noexcept { return conjElem(x); }
template <typename T> requires (!isTensorV<T>) inline T transpose(T x) noexcept { return x; }
inline bool condTruthy(bool x) noexcept { return x; }
template <typename T> requires (!isTensorV<T> && !isComplexV<T>) inline bool condTruthy(T x) noexcept { return x != T{}; }
template <typename T> inline bool condTruthy(const Tensor<T> &t) noexcept
{
    if (t.isEmpty()) return false;
    const T *p = t.raw();
    for (keel::usize i = 0u; i < t.numel(); ++i) if (p[i] == T{}) return false;
    return true;
}

template <typename Dst, typename Src> requires (!isTensorV<Src>)
inline Dst castVal(Src s) noexcept
{
    if constexpr (keel::IsSame<Dst, Src>) return s;
    else if constexpr (keel::IsSame<Dst, bool>) return s != Src{};
    else if constexpr (isComplexV<Dst> && !isComplexV<Src>)
        return Dst(keel::as<decltype(Dst{}.real())>(s), decltype(Dst{}.real())(0));
    else return keel::as<Dst>(s);
}
template <typename Dst, typename Src>
inline Tensor<Dst> castVal(const Tensor<Src> &s)
{
    return unaryMap<Dst>(s, [](Src v) { return castVal<Dst>(v); });
}

#define NUMKIT_RT_VMATH_BIN(NAME, SCALL, VMFN, VMSC, SCVM)                               \
    inline keel::f64 NAME(keel::f64 a, keel::f64 b) noexcept { return (SCALL); }         \
    inline keel::f32 NAME(keel::f32 a, keel::f32 b) noexcept { return keel::as<keel::f32>(NAME(keel::as<keel::f64>(a), keel::as<keel::f64>(b))); } \
    inline keel::f64 NAME(keel::f64 a, keel::f32 b) noexcept { return NAME(a, keel::as<keel::f64>(b)); } \
    inline keel::f64 NAME(keel::f32 a, keel::f64 b) noexcept { return NAME(keel::as<keel::f64>(a), b); } \
    template <typename A, typename B> inline auto NAME(const Tensor<A> &a, const Tensor<B> &b) { \
        using R = decltype(NAME(A{}, B{}));                                              \
        if constexpr (keel::IsSame<A, B> && (keel::IsSame<A, keel::f64> || keel::IsSame<A, keel::f32>)) { \
            if (a.rows() == b.rows() && a.cols() == b.cols() && a.numel() == b.numel()) { \
                Tensor<A> out = Tensor<A>::uninitNd(a.dims.as_ref());                    \
                VMFN<A>(a.raw(), b.raw(), out.rawMut(), a.numel());                      \
                return out;                                                              \
            }                                                                            \
        }                                                                                \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<B>)                           \
    inline auto NAME(const Tensor<A> &a, B b) {                                          \
        using R = decltype(NAME(A{}, B{}));                                              \
        if constexpr (keel::IsSame<A, R> && (keel::IsSame<R, keel::f64> || keel::IsSame<R, keel::f32>)) { \
            Tensor<R> out = Tensor<R>::uninitNd(a.dims.as_ref());                        \
            VMSC<R>(a.raw(), keel::as<R>(b), out.rawMut(), a.numel());                   \
            return out;                                                                  \
        }                                                                                \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<A>)                           \
    inline auto NAME(A a, const Tensor<B> &b) {                                          \
        using R = decltype(NAME(A{}, B{}));                                              \
        if constexpr (keel::IsSame<B, R> && (keel::IsSame<R, keel::f64> || keel::IsSame<R, keel::f32>)) { \
            Tensor<R> out = Tensor<R>::uninitNd(b.dims.as_ref());                        \
            SCVM<R>(keel::as<R>(a), b.raw(), out.rawMut(), b.numel());                   \
            return out;                                                                  \
        }                                                                                \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }

template <typename T> inline void vmath_atan2_sc(const T *a, T b, T *o, keel::usize n) noexcept { for (keel::usize i = 0u; i < n; ++i) o[i] = keel::as<T>(keel::atan2(keel::as<keel::f64>(a[i]), keel::as<keel::f64>(b))); }
template <typename T> inline void vmath_sc_atan2(T a, const T *b, T *o, keel::usize n) noexcept { for (keel::usize i = 0u; i < n; ++i) o[i] = keel::as<T>(keel::atan2(keel::as<keel::f64>(a), keel::as<keel::f64>(b[i]))); }
template <typename T> inline void vmath_hypot_sc(const T *a, T b, T *o, keel::usize n) noexcept { for (keel::usize i = 0u; i < n; ++i) o[i] = keel::as<T>(keel::hypot(keel::as<keel::f64>(a[i]), keel::as<keel::f64>(b))); }
template <typename T> inline void vmath_sc_hypot(T a, const T *b, T *o, keel::usize n) noexcept { for (keel::usize i = 0u; i < n; ++i) o[i] = keel::as<T>(keel::hypot(keel::as<keel::f64>(a), keel::as<keel::f64>(b[i]))); }

NUMKIT_RT_VMATH_BIN(fn_atan2, keel::atan2(a, b), keel::vmath::atan2, vmath_atan2_sc, vmath_sc_atan2)
NUMKIT_RT_VMATH_BIN(fn_hypot, keel::hypot(a, b), keel::vmath::hypot, vmath_hypot_sc, vmath_sc_hypot)
NUMKIT_RT_VMATH_BIN(fn_mod,   b == 0.0 ? a : a - keel::floor(a / b) * b, keel::vmath::mod, keel::vmath::mod_scalar, keel::vmath::scalar_mod)
NUMKIT_RT_VMATH_BIN(fn_rem,   keel::fmod(a, b), keel::vmath::rem, keel::vmath::rem_scalar, keel::vmath::scalar_rem)
#undef NUMKIT_RT_VMATH_BIN

} // namespace numkit::codegen::rt
