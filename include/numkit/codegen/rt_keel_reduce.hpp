#pragma once
// numkit/codegen/rt_keel_reduce.hpp
//
// Pure-keel reductions, dot, min/max, find, diff, and sort delegating directly
// to keel::vmath SIMD & parallel B x N x O kernels. Zero Engine dependency.

#include <numkit/codegen/rt_keel_ops.hpp>

#include <keel/arena.h>
#include <keel/vmath/tensor_ops.h>

namespace numkit::codegen::rt {

inline void trimTrailingOnes(keel::SmallArray<keel::usize, 4> &d) noexcept
{ while (d.size() > 2u && d[d.size() - 1u] == 1u) d.pop_back(); }

template <typename T>
inline void splitBno(const Tensor<T> &t, keel::usize dim1, keel::usize &b, keel::usize &n,
                     keel::usize &o, keel::SmallArray<keel::usize, 4> &outDims, bool trim = true)
{
    const keel::usize axis = dim1 - 1u;
    const keel::usize nd = t.ndim() > axis + 1u ? t.ndim() : axis + 1u;
    b = 1u; o = 1u;
    outDims.clear();
    for (keel::usize k = 0u; k < nd; ++k) {
        const keel::usize d = t.dim(k);
        if (k < axis) b *= d;
        else if (k > axis) o *= d;
        outDims.push_back(k == axis ? 1u : d);
    }
    n = t.dim(axis);
    if (trim) trimTrailingOnes(outDims);
}

template <typename T> inline keel::usize firstNonSingletonAxis1(const Tensor<T> &t) noexcept
{
    for (keel::usize k = 0u; k < t.ndim(); ++k)
        if (t.dim(k) != 1u) return k + 1u;
    return 1u;
}

inline bool isDescendFlag(const Tensor<char> &dir) noexcept
{
    return keel::StringRef(dir.raw(), dir.numel()).equals_ignore_ascii_case("descend");
}

template <typename T> requires (!isTensorV<T>) inline T fn_sum_all(T x) noexcept { return x; }
template <typename T> inline T fn_sum_all(const Tensor<T> &t) noexcept
{
    if (t.isEmpty()) return T{};
    if constexpr (keel::IsSame<T, keel::f64>) return keel::vmath::sum_f64_parallel(t.raw(), t.numel());
    else if constexpr (keel::IsSame<T, keel::f32>) return keel::vmath::sum<keel::f32>(t.raw(), t.numel());
    else if constexpr (keel::IsSame<T, c128>) return keel::vmath::sum_c64(t.raw(), t.numel());
    else return keel::vmath::reduce_1d_op(t.raw(), t.numel(), []{ return T{}; }, [](T a, T x){ return a + x; }, [](T a, keel::usize){ return a; });
}
template <typename T> inline Tensor<T> fn_sum(const Tensor<T> &t, keel::f64 dim1)
{
    keel::usize b = 0u, n = 0u, o = 0u; keel::SmallArray<keel::usize, 4> od;
    splitBno(t, checkIdx1Grow(dim1) + 1u, b, n, o, od);
    Tensor<T> out = Tensor<T>::uninitNd(od.as_ref());
    if (out.isEmpty()) return out;
    if constexpr (keel::IsSame<T, keel::f64>) keel::vmath::reduce_sum_mean_bno_f64(t.raw(), b, n, o, false, false, out.rawMut());
    else keel::vmath::reduce_bno_op(t.raw(), b, n, o, out.rawMut(), 32768u, []{ return T{}; }, [](T a, T x){ return a + x; }, [](T a){ return a; });
    return out;
}
template <typename T> inline Tensor<T> fn_sum(const Tensor<T> &t) { return fn_sum(t, keel::as<keel::f64>(firstNonSingletonAxis1(t))); }

template <typename T> requires (!isTensorV<T>) inline T fn_prod_all(T x) noexcept { return x; }
template <typename T> inline T fn_prod_all(const Tensor<T> &t) noexcept
{
    if (t.isEmpty()) return T(1);
    if constexpr (keel::IsSame<T, keel::f64>) return keel::vmath::prod_f64(t.raw(), t.numel());
    else if constexpr (keel::IsSame<T, c128>) return keel::vmath::prod_c64(t.raw(), t.numel());
    else return keel::vmath::reduce_1d_op(t.raw(), t.numel(), []{ return T(1); }, [](T a, T x){ return a * x; }, [](T a, keel::usize){ return a; });
}
template <typename T> inline Tensor<T> fn_prod(const Tensor<T> &t, keel::f64 dim1)
{
    keel::usize b = 0u, n = 0u, o = 0u; keel::SmallArray<keel::usize, 4> od;
    splitBno(t, checkIdx1Grow(dim1) + 1u, b, n, o, od);
    Tensor<T> out = Tensor<T>::uninitNd(od.as_ref());
    if (!out.isEmpty())
        keel::vmath::reduce_bno_op(t.raw(), b, n, o, out.rawMut(), 32768u, []{ return T(1); }, [](T a, T x){ return a * x; }, [](T a){ return a; });
    return out;
}
template <typename T> inline Tensor<T> fn_prod(const Tensor<T> &t) { return fn_prod(t, keel::as<keel::f64>(firstNonSingletonAxis1(t))); }

template <typename T> requires (!isTensorV<T>) inline T fn_mean_all(T x) noexcept { return x; }
template <typename T> inline auto fn_mean_all(const Tensor<T> &t) noexcept
{
    using R = keel::Conditional<isComplexV<T> || isRealFloatV<T>, T, keel::f64>;
    if (t.isEmpty()) return castVal<R>(kNaN);
    if constexpr (keel::IsSame<T, keel::f64>) return keel::vmath::sum_f64_parallel(t.raw(), t.numel()) / keel::as<keel::f64>(t.numel());
    else if constexpr (keel::IsSame<T, keel::f32>) return keel::as<keel::f32>(keel::vmath::sum_f32_as_f64_parallel(t.raw(), t.numel()) / keel::as<keel::f64>(t.numel()));
    else if constexpr (keel::IsSame<T, c128>) { const c128 s = keel::vmath::sum_c64(t.raw(), t.numel()); return c128(s.real() / keel::as<keel::f64>(t.numel()), s.imag() / keel::as<keel::f64>(t.numel())); }
    else if constexpr (keel::IsSame<T, c64>) { const T s = fn_sum_all(t); return c64(s.real() / keel::as<keel::f32>(t.numel()), s.imag() / keel::as<keel::f32>(t.numel())); }
    else return keel::as<keel::f64>(fn_sum_all(t)) / keel::as<keel::f64>(t.numel());
}
template <typename T> inline Tensor<T> fn_mean(const Tensor<T> &t, keel::f64 dim1)
{
    keel::usize b = 0u, n = 0u, o = 0u; keel::SmallArray<keel::usize, 4> od;
    splitBno(t, checkIdx1Grow(dim1) + 1u, b, n, o, od);
    Tensor<T> out = Tensor<T>::uninitNd(od.as_ref());
    if (out.isEmpty()) return out;
    if constexpr (keel::IsSame<T, keel::f64>) keel::vmath::reduce_sum_mean_bno_f64(t.raw(), b, n, o, true, false, out.rawMut());
    else keel::vmath::reduce_bno_op(t.raw(), b, n, o, out.rawMut(), 32768u, []{ return T{}; }, [](T a, T x){ return a + x; },
                                    [n](T a){ return n == 0u ? castVal<T>(kNaN) : a / castVal<T>(n); });
    return out;
}
template <typename T> inline Tensor<T> fn_mean(const Tensor<T> &t) { return fn_mean(t, keel::as<keel::f64>(firstNonSingletonAxis1(t))); }

template <typename T> requires (!isTensorV<T>) inline bool fn_any_all(T x) noexcept { return x != T{}; }
template <typename T> inline bool fn_any_all(const Tensor<T> &t) noexcept
{
    if (t.isEmpty()) return false;
    if constexpr (isRealFloatV<T>) return keel::vmath::any_nonzero<T>(t.raw(), t.numel());
    else if constexpr (keel::IsSame<T, bool>) return keel::vmath::any_nonzero<keel::u8>(reinterpret_cast<const keel::u8 *>(t.raw()), t.numel());
    else return keel::vmath::count_nonzero<T>(t.raw(), t.numel()) > 0u;
}
template <typename T> requires (!isTensorV<T>) inline bool fn_all_all(T x) noexcept { return x != T{}; }
template <typename T> inline bool fn_all_all(const Tensor<T> &t) noexcept
{
    if (t.isEmpty()) return true;
    if constexpr (isRealFloatV<T>) return keel::vmath::all_nonzero<T>(t.raw(), t.numel());
    else if constexpr (keel::IsSame<T, bool>) return keel::vmath::all_nonzero<keel::u8>(reinterpret_cast<const keel::u8 *>(t.raw()), t.numel());
    else return keel::vmath::count_nonzero<T>(t.raw(), t.numel()) == t.numel();
}
template <typename T> inline Tensor<bool> anyAllBno(const Tensor<T> &t, keel::f64 dim1, bool isAny)
{
    keel::usize b = 0u, n = 0u, o = 0u; keel::SmallArray<keel::usize, 4> od;
    splitBno(t, checkIdx1Grow(dim1) + 1u, b, n, o, od);
    Tensor<bool> out = Tensor<bool>::uninitNd(od.as_ref());
    if (out.isEmpty()) return out;
    keel::u8 *dp = reinterpret_cast<keel::u8 *>(out.rawMut());
    if constexpr (keel::IsSame<T, keel::f64>) keel::vmath::reduce_any_all_bno_f64(t.raw(), b, n, o, isAny, dp);
    else if constexpr (keel::IsSame<T, bool> || keel::IsSame<T, keel::u8>) keel::vmath::reduce_any_all_bno_u8(reinterpret_cast<const keel::u8 *>(t.raw()), b, n, o, isAny, dp);
    else if constexpr (keel::IsSame<T, c128>) keel::vmath::reduce_any_all_bno_c64(t.raw(), b, n, o, isAny, dp);
    else if constexpr (keel::IsSame<T, c64>) keel::vmath::reduce_any_all_bno_c32(t.raw(), b, n, o, isAny, dp);
    else keel::vmath::reduce_bno_op(t.raw(), b, n, o, out.rawMut(), 32768u, [isAny]{ return !isAny; }, [isAny](bool a, T x){ return isAny ? (a || x != T{}) : (a && x != T{}); }, [](bool a){ return a; });
    return out;
}
template <typename T> inline Tensor<bool> fn_any(const Tensor<T> &t, keel::f64 dim1) { return anyAllBno(t, dim1, true); }
template <typename T> inline Tensor<bool> fn_any(const Tensor<T> &t) { return anyAllBno(t, keel::as<keel::f64>(firstNonSingletonAxis1(t)), true); }
template <typename T> inline Tensor<bool> fn_all(const Tensor<T> &t, keel::f64 dim1) { return anyAllBno(t, dim1, false); }
template <typename T> inline Tensor<bool> fn_all(const Tensor<T> &t) { return anyAllBno(t, keel::as<keel::f64>(firstNonSingletonAxis1(t)), false); }

template <typename T> inline void minmax1dImpl(const Tensor<T> &t, bool isMax, T &val, keel::f64 &idx1)
{
    if (t.isEmpty()) { val = T{}; idx1 = 0.0; return; }
    if constexpr (isComplexV<T>) keel::vmath::reduce_minmax_complex_1d(t.raw(), t.numel(), isMax, true, val, idx1);
    else if constexpr (keel::IsSame<T, bool>) { keel::u8 v = 0u; keel::vmath::reduce_minmax_1d<keel::u8>(reinterpret_cast<const keel::u8 *>(t.raw()), t.numel(), isMax, true, v, idx1); val = v != 0u; }
    else keel::vmath::reduce_minmax_1d<T>(t.raw(), t.numel(), isMax, true, val, idx1);
}
template <typename T> inline void minmaxBnoImpl(const Tensor<T> &t, keel::f64 dim1, bool isMax, Tensor<T> &vals, Tensor<keel::f64> &idxs)
{
    keel::usize b = 0u, n = 0u, o = 0u; keel::SmallArray<keel::usize, 4> od;
    splitBno(t, checkIdx1Grow(dim1) + 1u, b, n, o, od);
    vals = Tensor<T>::uninitNd(od.as_ref());
    idxs = Tensor<keel::f64>::uninitNd(od.as_ref());
    if (vals.isEmpty()) return;
    if constexpr (isComplexV<T>) keel::vmath::reduce_minmax_complex_bno(t.raw(), b, n, o, isMax, true, vals.rawMut(), idxs.rawMut());
    else if constexpr (keel::IsSame<T, bool>) { Tensor<keel::u8> uv = Tensor<keel::u8>::uninitNd(od.as_ref()); keel::vmath::reduce_minmax_bno<keel::u8>(reinterpret_cast<const keel::u8 *>(t.raw()), b, n, o, isMax, true, uv.rawMut(), idxs.rawMut()); vals = castVal<bool>(uv); }
    else keel::vmath::reduce_minmax_bno<T>(t.raw(), b, n, o, isMax, true, vals.rawMut(), idxs.rawMut());
}

template <typename T> requires (!isTensorV<T>) inline T fn_min_all(T x) noexcept { return x; }
template <typename T> requires (!isTensorV<T>) inline T fn_max_all(T x) noexcept { return x; }
template <typename T> inline void fn_min2(const Tensor<T> &t, T &val, keel::f64 &idx1) { minmax1dImpl(t, false, val, idx1); }
template <typename T> inline void fn_max2(const Tensor<T> &t, T &val, keel::f64 &idx1) { minmax1dImpl(t, true, val, idx1); }
template <typename T> inline void fn_min2(const Tensor<T> &t, Tensor<T> &vals, Tensor<keel::f64> &idxs) { minmaxBnoImpl(t, keel::as<keel::f64>(firstNonSingletonAxis1(t)), false, vals, idxs); }
template <typename T> inline void fn_max2(const Tensor<T> &t, Tensor<T> &vals, Tensor<keel::f64> &idxs) { minmaxBnoImpl(t, keel::as<keel::f64>(firstNonSingletonAxis1(t)), true, vals, idxs); }
template <typename T, typename E> inline void fn_min2(const Tensor<T> &t, const Tensor<E> &, keel::f64 dim1, Tensor<T> &vals, Tensor<keel::f64> &idxs) { minmaxBnoImpl(t, dim1, false, vals, idxs); }
template <typename T, typename E> inline void fn_max2(const Tensor<T> &t, const Tensor<E> &, keel::f64 dim1, Tensor<T> &vals, Tensor<keel::f64> &idxs) { minmaxBnoImpl(t, dim1, true, vals, idxs); }
template <typename T> inline T fn_min_all(const Tensor<T> &t) { T v{}; keel::f64 i = 0.0; fn_min2(t, v, i); return v; }
template <typename T> inline T fn_max_all(const Tensor<T> &t) { T v{}; keel::f64 i = 0.0; fn_max2(t, v, i); return v; }
template <typename T> inline Tensor<T> fn_min_dim(const Tensor<T> &t, keel::f64 dim1) { Tensor<T> v; Tensor<keel::f64> i; minmaxBnoImpl(t, dim1, false, v, i); return v; }
template <typename T> inline Tensor<T> fn_max_dim(const Tensor<T> &t, keel::f64 dim1) { Tensor<T> v; Tensor<keel::f64> i; minmaxBnoImpl(t, dim1, true, v, i); return v; }
template <typename T> inline Tensor<T> fn_min_dim(const Tensor<T> &t) { return fn_min_dim(t, keel::as<keel::f64>(firstNonSingletonAxis1(t))); }
template <typename T> inline Tensor<T> fn_max_dim(const Tensor<T> &t) { return fn_max_dim(t, keel::as<keel::f64>(firstNonSingletonAxis1(t))); }
template <typename T, typename E> inline Tensor<T> fn_min(const Tensor<T> &t, const Tensor<E> &, keel::f64 dim1) { return fn_min_dim(t, dim1); }
template <typename T, typename E> inline Tensor<T> fn_max(const Tensor<T> &t, const Tensor<E> &, keel::f64 dim1) { return fn_max_dim(t, dim1); }

inline keel::f64 fn_min(keel::f64 a, keel::f64 b) noexcept { return keel::is_nan(a) ? b : (keel::is_nan(b) ? a : (a < b ? a : b)); }
inline keel::f64 fn_max(keel::f64 a, keel::f64 b) noexcept { return keel::is_nan(a) ? b : (keel::is_nan(b) ? a : (a > b ? a : b)); }
inline keel::f32 fn_min(keel::f32 a, keel::f32 b) noexcept { return keel::is_nan(a) ? b : (keel::is_nan(b) ? a : (a < b ? a : b)); }
inline keel::f32 fn_max(keel::f32 a, keel::f32 b) noexcept { return keel::is_nan(a) ? b : (keel::is_nan(b) ? a : (a > b ? a : b)); }
inline keel::f64 fn_min(keel::f64 a, keel::f32 b) noexcept { return fn_min(a, keel::as<keel::f64>(b)); }
inline keel::f64 fn_max(keel::f64 a, keel::f32 b) noexcept { return fn_max(a, keel::as<keel::f64>(b)); }
inline keel::f64 fn_min(keel::f32 a, keel::f64 b) noexcept { return fn_min(keel::as<keel::f64>(a), b); }
inline keel::f64 fn_max(keel::f32 a, keel::f64 b) noexcept { return fn_max(keel::as<keel::f64>(a), b); }
template <typename A, typename B> using MinMaxRealOf = keel::Conditional<keel::IsSame<A, keel::f32> && keel::IsSame<B, keel::f32>, keel::f32, keel::f64>;
template <typename T> inline Tensor<T> minmaxBin(const Tensor<T> &a, const Tensor<T> &b, bool isMax)
{
    if constexpr (isRealFloatV<T>) if (sameDims(a, b) || a.numel() == 1u || b.numel() == 1u) {
        const auto od = broadcastDimsNd(a.dims.as_ref(), b.dims.as_ref());
        Tensor<T> out = Tensor<T>::uninitNd(od.as_ref());
        if (!out.isEmpty()) keel::vmath::minmax_binary<T>(a.raw(), a.numel() == 1u ? 0u : 1u, b.raw(), b.numel() == 1u ? 0u : 1u, out.rawMut(), out.numel(), isMax, true);
        return out;
    }
    return binaryMap<T>(a, b, [isMax](T x, T y) { return castVal<T>(isMax ? fn_max(keel::as<keel::f64>(x), keel::as<keel::f64>(y)) : fn_min(keel::as<keel::f64>(x), keel::as<keel::f64>(y))); });
}
template <typename A, typename S> inline auto minmaxScR(const Tensor<A> &a, S b, bool isMax)
{
    using R = MinMaxRealOf<A, S>;
    if constexpr (keel::IsSame<A, R> && isRealFloatV<R>) {
        Tensor<R> out = Tensor<R>::uninitNd(a.dims.as_ref()); const R sb = keel::as<R>(b);
        if (!out.isEmpty()) keel::vmath::minmax_binary<R>(a.raw(), 1u, &sb, 0u, out.rawMut(), a.numel(), isMax, true);
        return out;
    } else return binaryMap<R>(a, keel::as<R>(b), [isMax](A x, R y){ return isMax ? fn_max(keel::as<R>(x), y) : fn_min(keel::as<R>(x), y); });
}
template <typename S, typename B> inline auto minmaxScL(S a, const Tensor<B> &b, bool isMax)
{
    using R = MinMaxRealOf<S, B>;
    if constexpr (keel::IsSame<B, R> && isRealFloatV<R>) {
        Tensor<R> out = Tensor<R>::uninitNd(b.dims.as_ref()); const R sa = keel::as<R>(a);
        if (!out.isEmpty()) keel::vmath::minmax_binary<R>(&sa, 0u, b.raw(), 1u, out.rawMut(), b.numel(), isMax, true);
        return out;
    } else return binaryMap<R>(keel::as<R>(a), b, [isMax](R x, B y){ return isMax ? fn_max(x, keel::as<R>(y)) : fn_min(x, keel::as<R>(y)); });
}
template <typename T> inline Tensor<T> fn_min(const Tensor<T> &a, const Tensor<T> &b) { return minmaxBin(a, b, false); }
template <typename T> inline Tensor<T> fn_max(const Tensor<T> &a, const Tensor<T> &b) { return minmaxBin(a, b, true); }
template <typename T, typename S> requires (!isTensorV<S>) inline auto fn_min(const Tensor<T> &a, S b) { return minmaxScR(a, b, false); }
template <typename T, typename S> requires (!isTensorV<S>) inline auto fn_max(const Tensor<T> &a, S b) { return minmaxScR(a, b, true); }
template <typename S, typename T> requires (!isTensorV<S>) inline auto fn_min(S a, const Tensor<T> &b) { return minmaxScL(a, b, false); }
template <typename S, typename T> requires (!isTensorV<S>) inline auto fn_max(S a, const Tensor<T> &b) { return minmaxScL(a, b, true); }

template <typename T> inline auto fn_dot(const Tensor<T> &a, const Tensor<T> &b)
{
    if (a.numel() != b.numel()) throw keel::Exception("dot: length mismatch");
    if constexpr (isRealFloatV<T>) return keel::vmath::dot<T>(a.raw(), b.raw(), a.numel());
    else if constexpr (isComplexV<T>) return keel::vmath::dot_conj<T>(a.raw(), b.raw(), a.numel());
    else { const Tensor<keel::f64> af = castVal<keel::f64>(a), bf = castVal<keel::f64>(b); return keel::vmath::dot<keel::f64>(af.raw(), bf.raw(), af.numel()); }
}

template <typename T> requires (!isTensorV<T>) inline Tensor<keel::f64> fn_find(T s)
{ return s != T{} ? Tensor<keel::f64>::fill(1u, 1u, 1.0) : Tensor<keel::f64>::uninit(0u, 0u); }
template <typename T> inline Tensor<keel::f64> fn_find(const Tensor<T> &t)
{
    if (t.isEmpty()) return Tensor<keel::f64>::uninit(0u, 0u);
    const bool isRow = (t.ndim() == 2u && t.rows() == 1u && t.cols() > 1u);
    if constexpr (keel::IsSame<T, keel::f64>) {
        const keel::usize k = keel::vmath::count_nonzero<keel::f64>(t.raw(), t.numel());
        Tensor<keel::f64> out = Tensor<keel::f64>::uninit(isRow ? 1u : k, isRow ? k : 1u);
        if (k > 0u) keel::vmath::write_nonzero_1based_f64(t.raw(), t.numel(), out.rawMut());
        return out;
    } else if constexpr (keel::IsSame<T, bool>) {
        const keel::u8 *p = reinterpret_cast<const keel::u8 *>(t.raw());
        const keel::usize k = keel::vmath::count_nonzero<keel::u8>(p, t.numel());
        Tensor<keel::f64> out = Tensor<keel::f64>::uninit(isRow ? 1u : k, isRow ? k : 1u);
        if (k > 0u) keel::vmath::write_nonzero_1based_u8(p, t.numel(), out.rawMut());
        return out;
    } else {
        const Tensor<bool> m = unaryMap<bool>(t, [](T v){ return v != T{}; });
        return fn_find(m);
    }
}

template <typename T> inline Tensor<T> fn_diff(const Tensor<T> &t, keel::f64 order, keel::f64 dim1)
{
    if (order != 1.0) throw keel::Exception("diff: only order 1 supported in pure-keel");
    const keel::usize axis = checkIdx1Grow(dim1);
    keel::usize b = 0u, n = 0u, o = 0u; keel::SmallArray<keel::usize, 4> od;
    splitBno(t, axis + 1u, b, n, o, od, false);
    od[axis] = n > 0u ? (n - 1u) : 0u;
    trimTrailingOnes(od);
    Tensor<T> out = Tensor<T>::uninitNd(od.as_ref());
    if (out.isEmpty()) return out;
    if constexpr (isRealFloatV<T>) keel::vmath::diff_bno<T>(t.raw(), b, n, o, out.rawMut());
    else if constexpr (keel::IsSame<T, c128>) keel::vmath::diff_once_bno_c64(t.raw(), b, n, o, out.rawMut());
    else if constexpr (keel::IsSame<T, c64>) keel::vmath::diff_once_bno_c32(t.raw(), b, n, o, out.rawMut());
    else if constexpr (!keel::IsSame<T, bool>) keel::vmath::diff_once_bno_int_sat<T>(t.raw(), b, n, o, out.rawMut());
    return out;
}
template <typename T> inline Tensor<T> fn_diff(const Tensor<T> &t) { return fn_diff(t, 1.0, keel::as<keel::f64>(firstNonSingletonAxis1(t))); }

template <typename T> inline Tensor<T> fn_sort(const Tensor<T> &t, keel::f64 dim1, bool descend)
{
    keel::usize b = 0u, n = 0u, o = 0u; keel::SmallArray<keel::usize, 4> od;
    splitBno(t, checkIdx1Grow(dim1) + 1u, b, n, o, od);
    Tensor<T> out = Tensor<T>::uninitNd(t.dims.as_ref());
    if (out.isEmpty()) return out;
    if constexpr (isComplexV<T>) { Tensor<keel::f64> idx = Tensor<keel::f64>::uninitNd(t.dims.as_ref()); keel::vmath::sort_complex_bno(t.raw(), b, n, o, descend, keel::vmath::SortNanPlacement::Auto, out.rawMut(), idx.rawMut()); }
    else if constexpr (keel::IsSame<T, bool>) { Tensor<keel::u8> tmp = Tensor<keel::u8>::uninitNd(t.dims.as_ref()); keel::vmath::sort_values_bno<keel::u8>(reinterpret_cast<const keel::u8 *>(t.raw()), b, n, o, descend, keel::vmath::SortNanPlacement::Auto, tmp.rawMut()); out = castVal<bool>(tmp); }
    else keel::vmath::sort_values_bno<T>(t.raw(), b, n, o, descend, keel::vmath::SortNanPlacement::Auto, out.rawMut());
    return out;
}
template <typename T> inline Tensor<T> fn_sort(const Tensor<T> &t) { return fn_sort(t, keel::as<keel::f64>(firstNonSingletonAxis1(t)), false); }
template <typename T> inline Tensor<T> fn_sort(const Tensor<T> &t, const Tensor<char> &dir) { return fn_sort(t, keel::as<keel::f64>(firstNonSingletonAxis1(t)), isDescendFlag(dir)); }
template <typename T> inline Tensor<T> fn_sort(const Tensor<T> &t, keel::f64 dim1) { return fn_sort(t, dim1, false); }
template <typename T> inline Tensor<T> fn_sort(const Tensor<T> &t, keel::f64 dim1, const Tensor<char> &dir) { return fn_sort(t, dim1, isDescendFlag(dir)); }

template <typename T> requires (!isTensorV<T>) inline void fn_sort2(T x, T &sOut, keel::f64 &idxOut) noexcept { sOut = x; idxOut = 1.0; }
template <typename T> requires (!isTensorV<T>) inline void fn_sort2(T x, const Tensor<char> &, T &sOut, keel::f64 &idxOut) noexcept { sOut = x; idxOut = 1.0; }
template <typename T> requires (!isTensorV<T>) inline void fn_sort2(T x, keel::f64, T &sOut, keel::f64 &idxOut) noexcept { sOut = x; idxOut = 1.0; }
template <typename T> requires (!isTensorV<T>) inline void fn_sort2(T x, keel::f64, const Tensor<char> &, T &sOut, keel::f64 &idxOut) noexcept { sOut = x; idxOut = 1.0; }
template <typename T> inline void fn_sort2(const Tensor<T> &t, keel::f64 dim1, bool descend, Tensor<T> &sOut, Tensor<keel::f64> &idxOut)
{
    keel::usize b = 0u, n = 0u, o = 0u; keel::SmallArray<keel::usize, 4> od;
    splitBno(t, checkIdx1Grow(dim1) + 1u, b, n, o, od);
    sOut = Tensor<T>::uninitNd(t.dims.as_ref());
    idxOut = Tensor<keel::f64>::uninitNd(t.dims.as_ref());
    if (sOut.isEmpty()) return;
    if constexpr (keel::IsSame<T, keel::f64>) keel::vmath::sort_with_indices_bno_f64(t.raw(), b, n, o, descend, keel::vmath::SortNanPlacement::Auto, sOut.rawMut(), idxOut.rawMut());
    else if constexpr (isComplexV<T>) keel::vmath::sort_complex_bno(t.raw(), b, n, o, descend, keel::vmath::SortNanPlacement::Auto, sOut.rawMut(), idxOut.rawMut());
    else {
        const Tensor<keel::f64> tf = castVal<keel::f64>(t);
        Tensor<keel::f64> sf = Tensor<keel::f64>::uninitNd(t.dims.as_ref());
        keel::vmath::sort_with_indices_bno_f64(tf.raw(), b, n, o, descend, keel::vmath::SortNanPlacement::Auto, sf.rawMut(), idxOut.rawMut());
        sOut = castVal<T>(sf);
    }
}
template <typename T> inline void fn_sort2(const Tensor<T> &t, Tensor<T> &sOut, Tensor<keel::f64> &idxOut) { fn_sort2(t, keel::as<keel::f64>(firstNonSingletonAxis1(t)), false, sOut, idxOut); }
template <typename T> inline void fn_sort2(const Tensor<T> &t, const Tensor<char> &dir, Tensor<T> &sOut, Tensor<keel::f64> &idxOut) { fn_sort2(t, keel::as<keel::f64>(firstNonSingletonAxis1(t)), isDescendFlag(dir), sOut, idxOut); }
template <typename T> inline void fn_sort2(const Tensor<T> &t, keel::f64 dim1, Tensor<T> &sOut, Tensor<keel::f64> &idxOut) { fn_sort2(t, dim1, false, sOut, idxOut); }
template <typename T> inline void fn_sort2(const Tensor<T> &t, keel::f64 dim1, const Tensor<char> &dir, Tensor<T> &sOut, Tensor<keel::f64> &idxOut) { fn_sort2(t, dim1, isDescendFlag(dir), sOut, idxOut); }

} // namespace numkit::codegen::rt
