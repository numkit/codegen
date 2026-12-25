#pragma once
// numkit/codegen/rt_keel_linalg.hpp
//
// Pure-keel BLAS/LAPACK matrix ops, cache-tiled transpose, concat_bytes_bno,
// and native 1D/2D tensor slicing. Zero STL headers, zero Engine dependency.

#include <numkit/codegen/rt_keel_ops.hpp>

#include <keel/linalg/blas1.h>
#include <keel/linalg/blas3.h>
#include <keel/linalg/lapack_solve.h>
#include <keel/linalg/tensor_manip.h>

namespace numkit::codegen::rt {

template <typename T> inline Tensor<T> transpose(const Tensor<T> &x)
{
    const keel::usize r = x.rows(), c = x.cols();
    Tensor<T> out = Tensor<T>::uninit(c, r);
    if (!x.isEmpty()) keel::transpose_bytes_2d(x.raw(), out.rawMut(), r, c, sizeof(T));
    return out;
}

template <typename T> inline Tensor<T> ctranspose(const Tensor<T> &x)
{ Tensor<T> out = transpose(x); if constexpr (isComplexV<T>) if (!out.isEmpty()) keel::vmath::conj<T>(out.raw(), out.rawMut(), out.numel()); return out; }

template <typename T>
using NormRealOf = keel::Conditional<keel::IsSame<T, keel::f32> || keel::IsSame<T, c64>, keel::f32, keel::f64>;

template <typename T> requires (!isTensorV<T>) inline NormRealOf<T> fn_norm(T x) noexcept
{
    if constexpr (isComplexV<T>) return keel::hypot(x.real(), x.imag());
    else return keel::as<NormRealOf<T>>(keel::abs(keel::as<keel::f64>(x)));
}

template <typename T> inline NormRealOf<T> fn_norm(const Tensor<T> &x)
{
    if (x.ndim() > 2u || (x.rows() > 1u && x.cols() > 1u))
        throw keel::Exception("norm: pure-keel fn_norm requires a 1-D vector");
    if (x.isEmpty()) return NormRealOf<T>(0);
    if constexpr (keel::linalg::LinalgScalar<T>) return keel::as<NormRealOf<T>>(keel::linalg::blas::nrm2<T>(x.numel(), x.raw()));
    else { const Tensor<keel::f64> tmp = castVal<keel::f64>(x); return keel::as<NormRealOf<T>>(keel::linalg::blas::nrm2<keel::f64>(tmp.numel(), tmp.raw())); }
}

template <typename A, typename B> requires (!isTensorV<A> && !isTensorV<B>)
inline auto matMul(A a, B b) noexcept { return a * b; }
template <typename A, typename B> requires (!isTensorV<B>)
inline auto matMul(const Tensor<A> &a, B b) { return ewMul(a, b); }
template <typename A, typename B> requires (!isTensorV<A>)
inline auto matMul(A a, const Tensor<B> &b) { return ewMul(a, b); }

template <typename A, typename B>
inline auto matMul(const Tensor<A> &a, const Tensor<B> &b)
{
    using R = decltype(A{} * B{});
    if (a.numel() == 1u) return ewMul(a.raw()[0u], b);
    if (b.numel() == 1u) return ewMul(a, b.raw()[0u]);
    const keel::usize m = a.rows(), k = a.cols(), n = b.cols();
    if (k != b.rows()) throw keel::Exception("inner matrix dimensions must agree");
    if (m == 0u || n == 0u || k == 0u) return Tensor<R>::zeros(m, n);
    if constexpr (keel::linalg::LinalgScalar<R>) {
        Tensor<R> c = Tensor<R>::uninit(m, n);
        if constexpr (keel::IsSame<A, R> && keel::IsSame<B, R>) {
            keel::linalg::blas::gemm<R>(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                                        m, n, k, R(1), a.raw(), m, b.raw(), k, R(0), c.rawMut(), m);
        } else {
            Tensor<R> ar = castVal<R>(a), br = castVal<R>(b);
            keel::linalg::blas::gemm<R>(keel::linalg::MatrixTranspose::NoTrans, keel::linalg::MatrixTranspose::NoTrans,
                                        m, n, k, R(1), ar.raw(), m, br.raw(), k, R(0), c.rawMut(), m);
        }
        return c;
    } else {
        Tensor<R> c = Tensor<R>::zeros(m, n);
        R *cp = c.rawMut();
        const A *ap = a.raw();
        const B *bp = b.raw();
        for (keel::usize j = 0u; j < n; ++j)
            for (keel::usize p = 0u; p < k; ++p) {
                const R bv = keel::as<R>(bp[j * k + p]);
                for (keel::usize i = 0u; i < m; ++i)
                    cp[j * m + i] += keel::as<R>(ap[p * m + i]) * bv;
            }
        return c;
    }
}

template <typename A, typename B>
struct SolveElemType {
    static constexpr bool kCpx = isComplexV<A> || isComplexV<B>;
    static constexpr bool kF32 = keel::IsSame<A, keel::f32> || keel::IsSame<B, keel::f32> || keel::IsSame<A, c64> || keel::IsSame<B, c64>;
    using type = keel::Conditional<kCpx, keel::Conditional<kF32, c64, c128>, keel::Conditional<kF32, keel::f32, keel::f64>>;
};

template <typename A, typename B> requires (!isTensorV<A> && !isTensorV<B>)
inline auto mldiv(A a, B b) noexcept { return b / a; }
template <typename A, typename B> requires (!isTensorV<A>)
inline auto mldiv(A a, const Tensor<B> &b) { return ewLdiv(a, b); }
template <typename A, typename B> requires (!isTensorV<B>)
inline auto mldiv(const Tensor<A> &a, B b) { return mldiv(a, toTensor(b)); }
template <typename A, typename B>
inline auto mldiv(const Tensor<A> &a, const Tensor<B> &b)
{
    if (a.numel() == 1u) return ewLdiv(a.raw()[0u], b);
    using S = typename SolveElemType<A, B>::type;
    const keel::usize m = a.rows(), n = a.cols(), nrhs = b.cols();
    if (b.rows() != m) throw keel::Exception("matrix dimensions must agree for backslash solve");
    if (m == 0u || n == 0u || nrhs == 0u) return Tensor<S>::zeros(n, nrhs);
    Tensor<S> x = Tensor<S>::zeros(n, nrhs);
    if constexpr (keel::IsSame<A, S> && keel::IsSame<B, S>) {
        if (!keel::linalg::lapack::la_solve<S>(m, n, nrhs, a.raw(), m, b.raw(), m, x.rawMut(), n) && m == n)
            keel::linalg::lapack::la_solve_square_ieee<S>(a.raw(), m, b.raw(), m, x.rawMut(), n, n, nrhs);
    } else {
        Tensor<S> as = castVal<S>(a), bs = castVal<S>(b);
        if (!keel::linalg::lapack::la_solve<S>(m, n, nrhs, as.raw(), m, bs.raw(), m, x.rawMut(), n) && m == n)
            keel::linalg::lapack::la_solve_square_ieee<S>(as.raw(), m, bs.raw(), m, x.rawMut(), n, n, nrhs);
    }
    return x;
}

template <typename A, typename B> requires (!isTensorV<A> && !isTensorV<B>)
inline auto mrdiv(A a, B b) noexcept { return a / b; }
template <typename A, typename B> requires (!isTensorV<B>)
inline auto mrdiv(const Tensor<A> &a, B b) { return ewDiv(a, b); }
template <typename A, typename B> requires (!isTensorV<A>)
inline auto mrdiv(A a, const Tensor<B> &b) { return mrdiv(toTensor(a), b); }
template <typename A, typename B>
inline auto mrdiv(const Tensor<A> &a, const Tensor<B> &b)
{
    if (b.numel() == 1u) return ewDiv(a, b.raw()[0u]);
    return ctranspose(mldiv(ctranspose(b), ctranspose(a)));
}

template <typename A, typename B> requires (!isTensorV<A> && !isTensorV<B>)
inline auto mpow(A a, B b) noexcept { return ewPow(a, b); }
inline Tensor<keel::f64> mpow(const Tensor<keel::f64> &a, keel::f64 e)
{
    const keel::usize n = a.rows();
    if (n != a.cols()) throw keel::Exception("matrix power requires a square matrix");
    if (!keel::is_finite(e) || e < 0.0 || keel::floor(e) != e)
        throw keel::Exception("matrix power requires non-negative integer exponent");
    keel::u64 p = keel::as<keel::u64>(e);
    Tensor<keel::f64> res = Tensor<keel::f64>::zeros(n, n);
    keel::f64 *rp = res.rawMut();
    for (keel::usize i = 0u; i < n; ++i) rp[i * n + i] = 1.0;
    Tensor<keel::f64> base = a;
    while (p > 0u) {
        if ((p & 1u) != 0u) res = matMul(res, base);
        p >>= 1u;
        if (p > 0u) base = matMul(base, base);
    }
    return res;
}

template <typename T> inline Tensor<T> horzcat(keel::ArrayRef<Tensor<T>> blocks)
{
    keel::usize r = 0u, totalC = 0u;
    for (const auto &b : blocks) {
        if (b.isEmpty()) continue;
        if (r == 0u) r = b.rows(); else if (r != b.rows()) throw keel::Exception("horzcat: row count mismatch");
        totalC += b.cols();
    }
    if (totalC == 0u) return Tensor<T>::uninit(0u, 0u);
    Tensor<T> out = Tensor<T>::uninit(r, totalC);
    T *op = out.rawMut();
    keel::usize cOff = 0u;
    for (const auto &b : blocks) {
        if (b.isEmpty()) continue;
        keel::concat_bytes_bno(b.raw(), op, r, b.cols(), totalC, 1u, cOff, sizeof(T));
        cOff += b.cols();
    }
    return out;
}

template <typename T> inline Tensor<T> vertcat(keel::ArrayRef<Tensor<T>> blocks)
{
    keel::usize totalR = 0u, c = 0u;
    for (const auto &b : blocks) {
        if (b.isEmpty()) continue;
        if (c == 0u) c = b.cols(); else if (c != b.cols()) throw keel::Exception("vertcat: column count mismatch");
        totalR += b.rows();
    }
    if (totalR == 0u) return Tensor<T>::uninit(0u, 0u);
    Tensor<T> out = Tensor<T>::uninit(totalR, c);
    T *op = out.rawMut();
    keel::usize rOff = 0u;
    for (const auto &b : blocks) {
        if (b.isEmpty()) continue;
        keel::concat_bytes_bno(b.raw(), op, 1u, b.rows(), totalR, c, rOff, sizeof(T));
        rOff += b.rows();
    }
    return out;
}

struct AllTag {};

inline keel::SmallArray<keel::usize, 16> resolveSliceIndices(AllTag, keel::usize extent)
{
    keel::SmallArray<keel::usize, 16> out;
    out.reserve(extent);
    for (keel::usize i = 0u; i < extent; ++i) out.push_back(i);
    return out;
}
inline keel::SmallArray<keel::usize, 16> resolveSliceIndices(const Tensor<bool> &mask, keel::usize extent)
{
    const keel::usize n = mask.numel();
    if (n > extent) throw keel::Exception("logical index exceeds array bounds");
    keel::SmallArray<keel::usize, 16> out;
    const bool *mp = mask.raw();
    for (keel::usize i = 0u; i < n; ++i) if (mp[i]) out.push_back(i);
    return out;
}
template <typename Idx>
inline keel::SmallArray<keel::usize, 16> resolveSliceIndices(const Tensor<Idx> &idx, keel::usize extent)
{
    const keel::usize n = idx.numel();
    keel::SmallArray<keel::usize, 16> out;
    out.reserve(n);
    const Idx *ip = idx.raw();
    for (keel::usize i = 0u; i < n; ++i) out.push_back(checkIdx1(keel::as<keel::f64>(ip[i]), extent));
    return out;
}
template <typename S> requires (!isTensorV<S> && !keel::IsSame<S, AllTag>)
inline keel::SmallArray<keel::usize, 16> resolveSliceIndices(S idx, keel::usize extent)
{
    keel::SmallArray<keel::usize, 16> out;
    out.push_back(checkIdx1(keel::as<keel::f64>(idx), extent));
    return out;
}

template <typename T> inline Tensor<T> sliceAllCol(const Tensor<T> &a)
{
    const keel::usize n = a.numel();
    Tensor<T> out = Tensor<T>::uninit(n, 1u);
    if (n > 0u) keel::copy_n(a.raw(), n, out.rawMut());
    return out;
}
template <typename T> inline Tensor<T> slice1(const Tensor<T> &a, const Tensor<bool> &mask)
{
    const auto idx = resolveSliceIndices(mask, a.numel());
    const bool isRow = (a.rows() == 1u && a.cols() != 1u);
    Tensor<T> out = isRow ? Tensor<T>::uninit(1u, idx.size()) : Tensor<T>::uninit(idx.size(), 1u);
    const T *ap = a.raw();
    T *op = out.rawMut();
    for (keel::usize i = 0u; i < idx.size(); ++i) op[i] = ap[idx[i]];
    return out;
}
template <typename T, typename Idx> inline Tensor<T> slice1(const Tensor<T> &a, const Tensor<Idx> &idx)
{
    const keel::usize n = idx.numel();
    const bool idxVec = (idx.rows() == 1u || idx.cols() == 1u);
    Tensor<T> out = Tensor<T>::uninitNd(idx.dims.as_ref());
    if (idxVec && a.rows() == 1u && a.cols() > 1u && idx.rows() == 1u) out = Tensor<T>::uninit(1u, n);
    else if (idxVec && a.cols() == 1u && a.rows() > 1u) out = Tensor<T>::uninit(n, 1u);
    const T *ap = a.raw();
    const Idx *ip = idx.raw();
    T *op = out.rawMut();
    for (keel::usize i = 0u; i < n; ++i) op[i] = ap[checkIdx1(keel::as<keel::f64>(ip[i]), a.numel())];
    return out;
}
template <typename T, typename RSub, typename CSub>
inline Tensor<T> slice2(const Tensor<T> &a, const RSub &rSub, const CSub &cSub)
{
    const auto rIdx = resolveSliceIndices(rSub, a.rows());
    const auto cIdx = resolveSliceIndices(cSub, a.cols());
    const keel::usize outR = rIdx.size(), outC = cIdx.size(), srcR = a.rows();
    Tensor<T> out = Tensor<T>::uninit(outR, outC);
    const T *ap = a.raw();
    T *op = out.rawMut();
    for (keel::usize j = 0u; j < outC; ++j)
        for (keel::usize i = 0u; i < outR; ++i) op[j * outR + i] = ap[cIdx[j] * srcR + rIdx[i]];
    return out;
}
template <typename T, typename Sub, typename Rhs>
inline void setSlice1(Tensor<T> &a, const Sub &sub, const Rhs &rhs)
{
    if constexpr (!isTensorV<Sub> && !keel::IsSame<Sub, AllTag> && !isTensorV<Rhs>) {
        a.setGrow1(keel::as<keel::f64>(sub), castVal<T>(rhs));
        return;
    } else {
        const auto idx = resolveSliceIndices(sub, a.numel());
        T *ap = a.rawMut();
        if constexpr (!isTensorV<Rhs>) {
            const T val = castVal<T>(rhs);
            for (keel::usize i = 0u; i < idx.size(); ++i) ap[idx[i]] = val;
        } else if (rhs.numel() == 1u) {
            const T val = castVal<T>(rhs.raw()[0u]);
            for (keel::usize i = 0u; i < idx.size(); ++i) ap[idx[i]] = val;
        } else {
            if (rhs.numel() != idx.size()) throw keel::Exception("slice assignment size mismatch");
            const auto *rp = rhs.raw();
            for (keel::usize i = 0u; i < idx.size(); ++i) ap[idx[i]] = castVal<T>(rp[i]);
        }
    }
}
template <typename T, typename RSub, typename CSub, typename Rhs>
inline void setSlice2(Tensor<T> &a, const RSub &rSub, const CSub &cSub, const Rhs &rhs)
{
    if constexpr (!isTensorV<RSub> && !keel::IsSame<RSub, AllTag> && !isTensorV<CSub> && !keel::IsSame<CSub, AllTag> && !isTensorV<Rhs>) {
        a.setGrow2(keel::as<keel::f64>(rSub), keel::as<keel::f64>(cSub), castVal<T>(rhs));
        return;
    } else {
        const auto rIdx = resolveSliceIndices(rSub, a.rows());
        const auto cIdx = resolveSliceIndices(cSub, a.cols());
        const keel::usize dstR = rIdx.size(), dstC = cIdx.size(), srcR = a.rows();
        T *ap = a.rawMut();
        if constexpr (!isTensorV<Rhs>) {
            const T val = castVal<T>(rhs);
            for (keel::usize j = 0u; j < dstC; ++j) for (keel::usize i = 0u; i < dstR; ++i) ap[cIdx[j] * srcR + rIdx[i]] = val;
        } else if (rhs.numel() == 1u) {
            const T val = castVal<T>(rhs.raw()[0u]);
            for (keel::usize j = 0u; j < dstC; ++j) for (keel::usize i = 0u; i < dstR; ++i) ap[cIdx[j] * srcR + rIdx[i]] = val;
        } else {
            if (rhs.numel() != dstR * dstC) throw keel::Exception("2D slice assignment size mismatch");
            const auto *rp = rhs.raw();
            for (keel::usize j = 0u; j < dstC; ++j) for (keel::usize i = 0u; i < dstR; ++i) ap[cIdx[j] * srcR + rIdx[i]] = castVal<T>(rp[j * dstR + i]);
        }
    }
}

} // namespace numkit::codegen::rt
