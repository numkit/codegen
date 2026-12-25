#pragma once
// numkit/codegen/rt_keel_ops.hpp
//
// Pure-keel elementwise, comparison, and logical ops delegating directly to
// keel::vmath Highway SIMD & N-D broadcast kernels. Zero Engine dependency.

#include <numkit/codegen/rt_keel.hpp>

#include <keel/vmath.h>

namespace numkit::codegen::rt {

static_assert(sizeof(bool) == sizeof(keel::u8), "rt_keel requires 1-byte bool for vmath masks");

inline constexpr keel::f64 kInf = keel::Limits<keel::f64>::infinity();
inline constexpr keel::f64 kNaN = keel::Limits<keel::f64>::quiet_nan();

template <typename T> inline constexpr bool isTensorV = false;
template <typename T> inline constexpr bool isTensorV<Tensor<T>> = true;
template <typename T> inline constexpr bool isComplexV = keel::IsSame<T, c128> || keel::IsSame<T, c64>;
template <typename T> inline constexpr bool isRealFloatV = keel::IsSame<T, keel::f64> || keel::IsSame<T, keel::f32>;
template <typename T> inline constexpr bool isVmathFloatV = isRealFloatV<T> || isComplexV<T>;
template <typename T> inline constexpr bool isVmathCmpV = isRealFloatV<T> || keel::IsSame<T, keel::i32> || keel::IsSame<T, keel::u8>;

template <typename T> inline Tensor<T> toTensor(const Tensor<T> &t) { return t; }
template <typename T> requires (!isTensorV<T>)
inline Tensor<T> toTensor(T s)
{ Tensor<T> out = Tensor<T>::uninit(1u, 1u); out.rawMut()[0u] = s; return out; }

template <typename A, typename B> inline bool sameDims(const Tensor<A> &a, const Tensor<B> &b) noexcept
{ if (a.dims.size() != b.dims.size()) return false; for (keel::usize k = 0u; k < a.dims.size(); ++k) if (a.dims[k] != b.dims[k]) return false; return true; }

inline keel::SmallArray<keel::usize, 4> broadcastDimsNd(keel::ArrayRef<keel::usize> da, keel::ArrayRef<keel::usize> db)
{
    if (da.size() == 2u && da[0u] == 1u && da[1u] == 1u) { keel::SmallArray<keel::usize, 4> o; for (keel::usize k = 0u; k < db.size(); ++k) o.push_back(db[k]); return o; }
    if (db.size() == 2u && db[0u] == 1u && db[1u] == 1u) { keel::SmallArray<keel::usize, 4> o; for (keel::usize k = 0u; k < da.size(); ++k) o.push_back(da[k]); return o; }
    const keel::usize maxR = da.size() > db.size() ? da.size() : db.size();
    const keel::usize rank = maxR < 2u ? 2u : maxR;
    keel::SmallArray<keel::usize, 4> out; out.reserve(rank);
    for (keel::usize k = 0u; k < rank; ++k) {
        const keel::usize ea = k < da.size() ? da[k] : 1u, eb = k < db.size() ? db[k] : 1u;
        if (ea != eb && ea != 1u && eb != 1u) throw keel::Exception("incompatible array sizes for binary operation");
        out.push_back((ea == 0u || eb == 0u) ? 0u : (ea > eb ? ea : eb));
    }
    return out;
}

template <typename R, typename A, typename Fn> inline Tensor<R> unaryMap(const Tensor<A> &x, Fn fn)
{ Tensor<R> out = Tensor<R>::uninitNd(x.dims.as_ref()); if (!x.isEmpty()) keel::vmath::unary_map(x.raw(), out.rawMut(), x.numel(), fn); return out; }

template <typename R, typename A, typename B, typename Fn> inline Tensor<R> binaryMap(const Tensor<A> &a, const Tensor<B> &b, Fn fn)
{
    const auto od = broadcastDimsNd(a.dims.as_ref(), b.dims.as_ref());
    Tensor<R> out = Tensor<R>::uninitNd(od.as_ref());
    if (!out.isEmpty()) keel::vmath::broadcast_nd(a.raw(), a.dims.as_ref(), b.raw(), b.dims.as_ref(), out.rawMut(), out.dims.as_ref(), fn);
    return out;
}

template <typename R, typename A, typename B, typename Fn> requires (!isTensorV<B>)
inline Tensor<R> binaryMap(const Tensor<A> &a, B b, Fn fn)
{ return unaryMap<R>(a, [b, fn](A x) { return fn(x, b); }); }

template <typename R, typename A, typename B, typename Fn> requires (!isTensorV<A>)
inline Tensor<R> binaryMap(A a, const Tensor<B> &b, Fn fn)
{ return unaryMap<R>(b, [a, fn](B y) { return fn(a, y); }); }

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
{ return unaryMap<Dst>(s, [](Src v) { return castVal<Dst>(v); }); }

template <keel::vmath::BinaryOp Op, typename A, typename B, typename Fn>
inline auto arithTensorOp(const Tensor<A> &a, const Tensor<B> &b, Fn sfn)
{
    using R = decltype(sfn(A{}, B{}));
    if constexpr (keel::IsSame<A, B> && isVmathFloatV<A>) {
        if (sameDims(a, b)) {
            Tensor<A> out = Tensor<A>::uninitNd(a.dims.as_ref());
            if (!out.isEmpty()) {
                if constexpr (Op == keel::vmath::BinaryOp::Add) keel::vmath::add<A>(a.raw(), b.raw(), out.rawMut(), a.numel());
                else if constexpr (Op == keel::vmath::BinaryOp::Sub) keel::vmath::sub<A>(a.raw(), b.raw(), out.rawMut(), a.numel());
                else if constexpr (Op == keel::vmath::BinaryOp::Mul) keel::vmath::mul<A>(a.raw(), b.raw(), out.rawMut(), a.numel());
                else keel::vmath::div<A>(a.raw(), b.raw(), out.rawMut(), a.numel());
            }
            return out;
        }
        if constexpr (isRealFloatV<A>) if (a.ndim() == 2u && b.ndim() == 2u) {
            const auto od = broadcastDimsNd(a.dims.as_ref(), b.dims.as_ref());
            Tensor<A> out = Tensor<A>::uninitNd(od.as_ref());
            if (!out.isEmpty()) keel::vmath::broadcast_2d_colmajor<A>(Op, a.raw(), a.rows(), a.cols(), b.raw(), b.rows(), b.cols(), out.rawMut(), out.rows(), out.cols());
            return out;
        }
    }
    return binaryMap<R>(a, b, sfn);
}

#define NUMKIT_RT_ARITH(NAME, OPENUM, EXPR)                                              \
    template <typename A, typename B> requires (!isTensorV<A> && !isTensorV<B>)          \
    inline auto NAME(A a, B b) noexcept { return (EXPR); }                               \
    template <typename A, typename B>                                                    \
    inline auto NAME(const Tensor<A> &a, const Tensor<B> &b) {                           \
        return arithTensorOp<keel::vmath::BinaryOp::OPENUM>(a, b, [](A x, B y) { return NAME(x, y); }); \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<B>)                           \
    inline auto NAME(const Tensor<A> &a, B b) {                                          \
        using R = decltype(NAME(A{}, B{}));                                              \
        if constexpr (keel::IsSame<A, R> && isRealFloatV<R>) {                           \
            Tensor<R> out = Tensor<R>::uninitNd(a.dims.as_ref());                        \
            const R sb = keel::as<R>(b);                                                 \
            if (!out.isEmpty()) keel::vmath::broadcast_2d_colmajor<R>(keel::vmath::BinaryOp::OPENUM, a.raw(), a.numel(), 1u, &sb, 1u, 1u, out.rawMut(), a.numel(), 1u); \
            return out;                                                                  \
        } else if constexpr (keel::vmath::BinaryOp::OPENUM == keel::vmath::BinaryOp::Mul && isComplexV<A> && !isComplexV<B>) { \
            Tensor<A> out = Tensor<A>::uninitNd(a.dims.as_ref());                        \
            if (!out.isEmpty()) keel::vmath::scale<A>(a.raw(), keel::as<keel::vmath::RealOf<A>>(b), out.rawMut(), a.numel()); \
            return out;                                                                  \
        }                                                                                \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<A>)                           \
    inline auto NAME(A a, const Tensor<B> &b) {                                          \
        using R = decltype(NAME(A{}, B{}));                                              \
        if constexpr (keel::IsSame<B, R> && isRealFloatV<R>) {                           \
            Tensor<R> out = Tensor<R>::uninitNd(b.dims.as_ref());                        \
            const R sa = keel::as<R>(a);                                                 \
            if (!out.isEmpty()) keel::vmath::broadcast_2d_colmajor<R>(keel::vmath::BinaryOp::OPENUM, &sa, 1u, 1u, b.raw(), b.numel(), 1u, out.rawMut(), b.numel(), 1u); \
            return out;                                                                  \
        } else if constexpr (keel::vmath::BinaryOp::OPENUM == keel::vmath::BinaryOp::Mul && isComplexV<B> && !isComplexV<A>) { \
            Tensor<B> out = Tensor<B>::uninitNd(b.dims.as_ref());                        \
            if (!out.isEmpty()) keel::vmath::scale<B>(b.raw(), keel::as<keel::vmath::RealOf<B>>(a), out.rawMut(), b.numel()); \
            return out;                                                                  \
        }                                                                                \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }

NUMKIT_RT_ARITH(add,   Add, a + b)
NUMKIT_RT_ARITH(sub,   Sub, a - b)
NUMKIT_RT_ARITH(ewMul, Mul, a * b)
NUMKIT_RT_ARITH(ewDiv, Div, a / b)
#undef NUMKIT_RT_ARITH

template <typename A, typename B> inline auto ewLdiv(const A &a, const B &b) { return ewDiv(b, a); }

template <keel::vmath::CmpOp Op, typename A, typename B, typename Fn>
inline Tensor<bool> cmpTensorOp(const Tensor<A> &a, const Tensor<B> &b, Fn sfn)
{
    if constexpr (keel::IsSame<A, B> && isVmathCmpV<A>) if (sameDims(a, b)) {
        Tensor<bool> out = Tensor<bool>::uninitNd(a.dims.as_ref());
        if (!out.isEmpty()) keel::vmath::cmp_vv<A>(Op, a.raw(), b.raw(), reinterpret_cast<keel::u8 *>(out.rawMut()), a.numel());
        return out;
    }
    if constexpr (keel::IsSame<A, B> && isComplexV<A> && (Op == keel::vmath::CmpOp::Eq || Op == keel::vmath::CmpOp::Ne)) {
        if (sameDims(a, b) || a.numel() == 1u || b.numel() == 1u) {
            const auto od = broadcastDimsNd(a.dims.as_ref(), b.dims.as_ref());
            Tensor<bool> out = Tensor<bool>::uninitNd(od.as_ref());
            if (!out.isEmpty()) keel::vmath::cmp_complex_vv<A>(Op, a.raw(), a.numel() == 1u ? 0u : 1u, b.raw(), b.numel() == 1u ? 0u : 1u, reinterpret_cast<keel::u8 *>(out.rawMut()), out.numel());
            return out;
        }
    }
    return binaryMap<bool>(a, b, sfn);
}

#define NUMKIT_RT_CMP(NAME, OPENUM, EXPR)                                                \
    template <typename A, typename B> requires (!isTensorV<A> && !isTensorV<B>)          \
    inline bool NAME(A a, B b) noexcept { return (EXPR); }                               \
    template <typename A, typename B>                                                    \
    inline Tensor<bool> NAME(const Tensor<A> &a, const Tensor<B> &b) {                   \
        return cmpTensorOp<keel::vmath::CmpOp::OPENUM>(a, b, [](A x, B y) { return NAME(x, y); }); \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<B>)                           \
    inline Tensor<bool> NAME(const Tensor<A> &a, B b) {                                  \
        if constexpr (keel::IsSame<A, B> && isVmathCmpV<A>) {                            \
            Tensor<bool> out = Tensor<bool>::uninitNd(a.dims.as_ref());                  \
            if (!out.isEmpty()) keel::vmath::cmp_vs<A>(keel::vmath::CmpOp::OPENUM, a.raw(), b, reinterpret_cast<keel::u8 *>(out.rawMut()), a.numel()); \
            return out;                                                                  \
        }                                                                                \
        return binaryMap<bool>(a, b, [](A x, B y) { return NAME(x, y); });               \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<A>)                           \
    inline Tensor<bool> NAME(A a, const Tensor<B> &b) {                                  \
        if constexpr (keel::IsSame<A, B> && isVmathCmpV<B>) {                            \
            Tensor<bool> out = Tensor<bool>::uninitNd(b.dims.as_ref());                  \
            if (!out.isEmpty()) keel::vmath::cmp_vs<B>(keel::vmath::flip_cmp(keel::vmath::CmpOp::OPENUM), b.raw(), a, reinterpret_cast<keel::u8 *>(out.rawMut()), b.numel()); \
            return out;                                                                  \
        }                                                                                \
        return binaryMap<bool>(a, b, [](A x, B y) { return NAME(x, y); });               \
    }

NUMKIT_RT_CMP(cmpEq, Eq, a == b)
NUMKIT_RT_CMP(cmpNe, Ne, a != b)
NUMKIT_RT_CMP(cmpLt, Lt, a < b)
NUMKIT_RT_CMP(cmpGt, Gt, a > b)
NUMKIT_RT_CMP(cmpLe, Le, a <= b)
NUMKIT_RT_CMP(cmpGe, Ge, a >= b)
#undef NUMKIT_RT_CMP

#define NUMKIT_RT_LOG(NAME, OPENUM, EXPR)                                                \
    template <typename A, typename B> requires (!isTensorV<A> && !isTensorV<B>)          \
    inline bool NAME(A a, B b) noexcept { return (EXPR); }                               \
    template <typename A, typename B>                                                    \
    inline Tensor<bool> NAME(const Tensor<A> &a, const Tensor<B> &b) {                   \
        if constexpr (keel::IsSame<A, bool> && keel::IsSame<B, bool>) {                  \
            if (sameDims(a, b) || a.numel() == 1u || b.numel() == 1u) {                  \
                const auto od = broadcastDimsNd(a.dims.as_ref(), b.dims.as_ref());       \
                Tensor<bool> out = Tensor<bool>::uninitNd(od.as_ref());                  \
                if (!out.isEmpty()) keel::vmath::logical_binary_u8(keel::vmath::LogicalBinOp::OPENUM, reinterpret_cast<const keel::u8 *>(a.raw()), a.numel() == 1u ? 0u : 1u, reinterpret_cast<const keel::u8 *>(b.raw()), b.numel() == 1u ? 0u : 1u, reinterpret_cast<keel::u8 *>(out.rawMut()), out.numel()); \
                return out;                                                              \
            }                                                                            \
        }                                                                                \
        return binaryMap<bool>(a, b, [](A x, B y) { return NAME(x, y); });               \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<B>)                           \
    inline Tensor<bool> NAME(const Tensor<A> &a, B b) { return binaryMap<bool>(a, b, [](A x, B y) { return NAME(x, y); }); } \
    template <typename A, typename B> requires (!isTensorV<A>)                           \
    inline Tensor<bool> NAME(A a, const Tensor<B> &b) { return binaryMap<bool>(a, b, [](A x, B y) { return NAME(x, y); }); }

NUMKIT_RT_LOG(ewAnd, And, (a != A{}) && (b != B{}))
NUMKIT_RT_LOG(ewOr,  Or,  (a != A{}) || (b != B{}))
#undef NUMKIT_RT_LOG

template <typename T> inline T powScalar(T a, T b) noexcept
{
    if constexpr (keel::IsSame<T, keel::f64>) return keel::pow(a, b);
    else if constexpr (keel::IsSame<T, keel::f32>) return keel::as<keel::f32>(keel::pow(keel::as<keel::f64>(a), keel::as<keel::f64>(b)));
    else if constexpr (isComplexV<T>) { T r{}; keel::vmath::pow<T>(&a, &b, &r, 1u); return r; }
    else return keel::as<T>(keel::pow(keel::as<keel::f64>(a), keel::as<keel::f64>(b)));
}

template <typename A, typename B> requires (!isTensorV<A> && !isTensorV<B>)
inline auto ewPow(A a, B b) noexcept { using R = decltype(a + b); return powScalar(castVal<R>(a), castVal<R>(b)); }
template <typename A, typename B> inline auto ewPow(const Tensor<A> &a, const Tensor<B> &b)
{
    using R = decltype(A{} + B{});
    if constexpr (keel::IsSame<A, B> && isVmathFloatV<A>) {
        if (sameDims(a, b)) { Tensor<A> out = Tensor<A>::uninitNd(a.dims.as_ref()); if (!out.isEmpty()) keel::vmath::pow<A>(a.raw(), b.raw(), out.rawMut(), a.numel()); return out; }
        if (b.numel() == 1u) { Tensor<A> out = Tensor<A>::uninitNd(a.dims.as_ref()); if (!out.isEmpty()) keel::vmath::pow_scalar<A>(a.raw(), b.raw()[0u], out.rawMut(), a.numel()); return out; }
        if (a.numel() == 1u) { Tensor<A> out = Tensor<A>::uninitNd(b.dims.as_ref()); if (!out.isEmpty()) keel::vmath::scalar_pow<A>(a.raw()[0u], b.raw(), out.rawMut(), b.numel()); return out; }
    }
    return binaryMap<R>(a, b, [](A x, B y) { return ewPow(x, y); });
}
template <typename A, typename B> requires (!isTensorV<B>) inline auto ewPow(const Tensor<A> &a, B b)
{
    using R = decltype(A{} + B{});
    if constexpr (keel::IsSame<A, R> && isVmathFloatV<R>) { Tensor<R> out = Tensor<R>::uninitNd(a.dims.as_ref()); if (!out.isEmpty()) keel::vmath::pow_scalar<R>(a.raw(), keel::as<R>(b), out.rawMut(), a.numel()); return out; }
    return binaryMap<R>(a, b, [](A x, B y) { return ewPow(x, y); });
}
template <typename A, typename B> requires (!isTensorV<A>) inline auto ewPow(A a, const Tensor<B> &b)
{
    using R = decltype(A{} + B{});
    if constexpr (keel::IsSame<B, R> && isVmathFloatV<R>) { Tensor<R> out = Tensor<R>::uninitNd(b.dims.as_ref()); if (!out.isEmpty()) keel::vmath::scalar_pow<R>(keel::as<R>(a), b.raw(), out.rawMut(), b.numel()); return out; }
    return binaryMap<R>(a, b, [](A x, B y) { return ewPow(x, y); });
}

template <typename T> inline keel::f64 endExtent(const Tensor<T> &t, keel::usize d, bool lin) noexcept
{ return keel::as<keel::f64>(lin ? t.numel() : t.dim(d)); }
template <typename T> requires (!isTensorV<T>) inline keel::f64 endExtent(T, keel::usize, bool) noexcept { return 1.0; }
template <typename T> requires (!isTensorV<T>) inline T unaryPlus(T x) noexcept { return +x; }
template <typename T> inline Tensor<T> unaryPlus(const Tensor<T> &x) { return x; }
template <typename T> requires (!isTensorV<T>) inline T unaryMinus(T x) noexcept { return -x; }
template <typename T> inline Tensor<T> unaryMinus(const Tensor<T> &x)
{
    if constexpr (isVmathFloatV<T>) { Tensor<T> out = Tensor<T>::uninitNd(x.dims.as_ref()); if (!out.isEmpty()) keel::vmath::scale<T>(x.raw(), keel::vmath::RealOf<T>(-1), out.rawMut(), x.numel()); return out; }
    return unaryMap<T>(x, [](T v) { return -v; });
}
template <typename T> requires (!isTensorV<T>) inline bool unaryNot(T x) noexcept { return x == T{}; }
template <typename T> inline Tensor<bool> unaryNot(const Tensor<T> &x)
{
    if constexpr (keel::IsSame<T, bool>) { Tensor<bool> out = Tensor<bool>::uninitNd(x.dims.as_ref()); if (!out.isEmpty()) keel::vmath::logical_not_u8(reinterpret_cast<const keel::u8 *>(x.raw()), reinterpret_cast<keel::u8 *>(out.rawMut()), x.numel()); return out; }
    return unaryMap<bool>(x, [](T v) { return v == T{}; });
}
template <typename T> inline T conjElem(T x) noexcept { if constexpr (isComplexV<T>) return T(x.real(), -x.imag()); else return x; }
template <typename T> requires (!isTensorV<T>) inline T ctranspose(T x) noexcept { return conjElem(x); }
template <typename T> requires (!isTensorV<T>) inline T transpose(T x) noexcept { return x; }
inline bool condTruthy(bool x) noexcept { return x; }
template <typename T> requires (!isTensorV<T> && !isComplexV<T>) inline bool condTruthy(T x) noexcept { return x != T{}; }
template <typename T> inline bool condTruthy(const Tensor<T> &t) noexcept
{
    if (t.isEmpty()) return false;
    if constexpr (isRealFloatV<T>) return keel::vmath::all_nonzero<T>(t.raw(), t.numel());
    else if constexpr (keel::IsSame<T, bool>) return keel::vmath::all_nonzero<keel::u8>(reinterpret_cast<const keel::u8 *>(t.raw()), t.numel());
    else return keel::vmath::count_nonzero<T>(t.raw(), t.numel()) == t.numel();
}

#define NUMKIT_RT_VMATH_BIN(NAME, SCALL, VMFN, VMSC, SCVM)                               \
    inline keel::f64 NAME(keel::f64 a, keel::f64 b) noexcept { return (SCALL); }         \
    inline keel::f32 NAME(keel::f32 a, keel::f32 b) noexcept { return keel::as<keel::f32>(NAME(keel::as<keel::f64>(a), keel::as<keel::f64>(b))); } \
    inline keel::f64 NAME(keel::f64 a, keel::f32 b) noexcept { return NAME(a, keel::as<keel::f64>(b)); } \
    inline keel::f64 NAME(keel::f32 a, keel::f64 b) noexcept { return NAME(keel::as<keel::f64>(a), b); } \
    template <typename A, typename B> inline auto NAME(const Tensor<A> &a, const Tensor<B> &b) { \
        using R = decltype(NAME(A{}, B{}));                                              \
        if constexpr (keel::IsSame<A, B> && isRealFloatV<A>) { if (sameDims(a, b)) { Tensor<A> out = Tensor<A>::uninitNd(a.dims.as_ref()); if (!out.isEmpty()) VMFN<A>(a.raw(), b.raw(), out.rawMut(), a.numel()); return out; } } \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<B>) inline auto NAME(const Tensor<A> &a, B b) { \
        using R = decltype(NAME(A{}, B{}));                                              \
        if constexpr (keel::IsSame<A, R> && isRealFloatV<R>) { Tensor<R> out = Tensor<R>::uninitNd(a.dims.as_ref()); if (!out.isEmpty()) VMSC<R>(a.raw(), keel::as<R>(b), out.rawMut(), a.numel()); return out; } \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }                                                                                    \
    template <typename A, typename B> requires (!isTensorV<A>) inline auto NAME(A a, const Tensor<B> &b) { \
        using R = decltype(NAME(A{}, B{}));                                              \
        if constexpr (keel::IsSame<B, R> && isRealFloatV<R>) { Tensor<R> out = Tensor<R>::uninitNd(b.dims.as_ref()); if (!out.isEmpty()) SCVM<R>(keel::as<R>(a), b.raw(), out.rawMut(), b.numel()); return out; } \
        return binaryMap<R>(a, b, [](A x, B y) { return NAME(x, y); });                  \
    }

template <typename T> inline void vmath_atan2_sc(const T *a, T b, T *o, keel::usize n) noexcept { keel::vmath::unary_map(a, o, n, [b](T v) { return keel::as<T>(keel::atan2(keel::as<keel::f64>(v), keel::as<keel::f64>(b))); }); }
template <typename T> inline void vmath_sc_atan2(T a, const T *b, T *o, keel::usize n) noexcept { keel::vmath::unary_map(b, o, n, [a](T v) { return keel::as<T>(keel::atan2(keel::as<keel::f64>(a), keel::as<keel::f64>(v))); }); }
template <typename T> inline void vmath_hypot_sc(const T *a, T b, T *o, keel::usize n) noexcept { keel::vmath::unary_map(a, o, n, [b](T v) { return keel::as<T>(keel::hypot(keel::as<keel::f64>(v), keel::as<keel::f64>(b))); }); }
template <typename T> inline void vmath_sc_hypot(T a, const T *b, T *o, keel::usize n) noexcept { keel::vmath::unary_map(b, o, n, [a](T v) { return keel::as<T>(keel::hypot(keel::as<keel::f64>(a), keel::as<keel::f64>(v))); }); }

NUMKIT_RT_VMATH_BIN(fn_atan2, keel::atan2(a, b), keel::vmath::atan2, vmath_atan2_sc, vmath_sc_atan2)
NUMKIT_RT_VMATH_BIN(fn_hypot, keel::hypot(a, b), keel::vmath::hypot, vmath_hypot_sc, vmath_sc_hypot)
NUMKIT_RT_VMATH_BIN(fn_mod,   b == 0.0 ? a : a - keel::floor(a / b) * b, keel::vmath::mod, keel::vmath::mod_scalar, keel::vmath::scalar_mod)
NUMKIT_RT_VMATH_BIN(fn_rem,   keel::fmod(a, b), keel::vmath::rem, keel::vmath::rem_scalar, keel::vmath::scalar_rem)
#undef NUMKIT_RT_VMATH_BIN

} // namespace numkit::codegen::rt
