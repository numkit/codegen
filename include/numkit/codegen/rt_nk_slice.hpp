#pragma once
// numkit/codegen/rt_nk_slice.hpp
// Pure-keel uninit, fusion shape-guards, `end` length, N-D slicing, and zero-alloc eachslice.

#include <keel/algo.h>
#include <keel/core.h>
#include <keel/small_array.h>
#include <numkit/codegen/rt_keel.hpp>
#include <numkit/codegen/rt_nk_types.hpp>

namespace numkit::codegen::rt {

template <typename T> inline Tensor<T> nkStampRank(Tensor<T> t, keel::usize rank) noexcept;
template <typename T> inline Tensor<T> nkUninit(keel::ArrayRef<keel::usize> shape) { return nkStampRank(Tensor<T>::uninitNd(shape), shape.size()); }

template <typename T>
inline bool nkSameFusionDims(const Tensor<T> &t, keel::ArrayRef<keel::usize> refDims) noexcept {
    if (t.numel() <= 1u) return true;
    const keel::usize rank = (t.dims.size() > refDims.size()) ? t.dims.size() : refDims.size();
    for (keel::usize k = 0u; k < rank; ++k) {
        const keel::usize a = (k < t.dims.size()) ? t.dims[k] : 1u;
        const keel::usize b = (k < refDims.size()) ? refDims[k] : 1u;
        if (a != b) return false;
    }
    return true;
}

template <typename T>
inline bool nkSameFusionDims(const NkRange<T> &rg, keel::ArrayRef<keel::usize> refDims) noexcept {
    const keel::usize n = rg.numel();
    if (n <= 1u) return true;
    for (keel::usize k = 2u; k < refDims.size(); ++k) if (refDims[k] != 1u) return false;
    const keel::usize r0 = (refDims.size() > 0u) ? refDims[0] : 1u;
    const keel::usize r1 = (refDims.size() > 1u) ? refDims[1] : 1u;
    return r0 == 1u && r1 == n;
}

template <typename T> inline keel::i64 nkEndLen(const Tensor<T> &t, keel::usize ax0, keel::usize nAx) noexcept { return keel::as<keel::i64>(nAx <= 1u ? t.numel() : t.dim(ax0)); }
template <typename T> inline keel::i64 nkEndLen(const NkList<T> &l, keel::usize, keel::usize) noexcept { return keel::as<keel::i64>(l.len()); }
inline keel::i64 nkEndLen(keel::StringRef s, keel::usize, keel::usize) noexcept { return keel::as<keel::i64>(s.size()); }
inline keel::i64 nkEndLen(const keel::String &s, keel::usize, keel::usize) noexcept { return keel::as<keel::i64>(s.size()); }

struct NkSliceAxis {
    bool isColon = false;
    bool isScalar = false;
    keel::i64 start1 = 1;
    keel::i64 step = 1;
    keel::i64 stop1 = 0;

    static constexpr NkSliceAxis colon() noexcept { return NkSliceAxis{true, false, 1, 1, 0}; }
    static constexpr NkSliceAxis scalar(keel::i64 v) noexcept { return NkSliceAxis{false, true, v, 1, v}; }
    static NkSliceAxis scalarF64(keel::f64 v) {
        const keel::i64 iv = keel::as<keel::i64>(v);
        if (keel::as<keel::f64>(iv) != v || v < 1.0)
            nkThrow("nk:index_out_of_bounds", "Index must be a positive integer");
        return scalar(iv);
    }
    template <typename U> static constexpr NkSliceAxis range(const NkRange<U> &r) noexcept {
        return NkSliceAxis{false, false, keel::as<keel::i64>(r.start), keel::as<keel::i64>(r.step), keel::as<keel::i64>(r.stop)};
    }
};

struct NkResolvedAxis { keel::usize start0 = 0u; keel::i64 step = 1; keel::usize len = 0u; };

inline NkResolvedAxis nkResolveSliceAxis(const NkSliceAxis &ax, keel::usize ext) {
    if (ax.isColon) return NkResolvedAxis{0u, 1, ext};
    if (ax.isScalar) return NkResolvedAxis{checkIdx1Int(ax.start1, ext), 1, 1u};
    if (ax.step == 0) return NkResolvedAxis{};
    if (ax.step > 0) {
        if (ax.start1 > ax.stop1) return NkResolvedAxis{};
        const keel::usize s0 = checkIdx1Int(ax.start1, ext), e0 = checkIdx1Int(ax.stop1, ext);
        return NkResolvedAxis{s0, ax.step, (e0 - s0) / keel::as<keel::usize>(ax.step) + 1u};
    }
    if (ax.start1 < ax.stop1) return NkResolvedAxis{};
    const keel::usize s0 = checkIdx1Int(ax.start1, ext), e0 = checkIdx1Int(ax.stop1, ext);
    const keel::usize ustep = keel::as<keel::usize>(keel::u64{0u} - keel::as<keel::u64>(ax.step));
    return NkResolvedAxis{s0, ax.step, (s0 - e0) / ustep + 1u};
}

template <typename T>
inline Tensor<T> nkSliceRange1D(const Tensor<T> &t, keel::i64 start1, keel::i64 stop1) {
    if (start1 > stop1) { const keel::usize sh[2] = {1u, 0u}; return nkUninit<T>(keel::ArrayRef<keel::usize>(sh, 2u)); }
    const keel::usize s0 = checkIdx1Int(start1, t.numel()), e0 = checkIdx1Int(stop1, t.numel()), cnt = e0 - s0 + 1u;
    const bool isCol = (t.cols() == 1u && t.rows() > 1u);
    const keel::usize sh[2] = {isCol ? cnt : 1u, isCol ? 1u : cnt};
    Tensor<T> out = Tensor<T>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (cnt > 0u) keel::copy_n(t.raw() + s0, cnt, out.rawMut());
    return nkStampRank(keel::move(out), 2u);
}

template <typename T>
inline Tensor<T> nkIndexGetNd(const Tensor<T> &src, keel::ArrayRef<NkSliceAxis> axes) {
    const keel::usize nAx = axes.size();
    if (nAx == 0u) return src;
    if (nAx == 1u) {
        const NkResolvedAxis r0 = nkResolveSliceAxis(axes[0], src.numel());
        const bool isCol = (src.cols() == 1u && src.rows() > 1u);
        const keel::usize sh[2] = {isCol ? r0.len : 1u, isCol ? 1u : r0.len};
        Tensor<T> out = nkUninit<T>(keel::ArrayRef<keel::usize>(sh, 2u));
        T *dp = out.rawMut(); const T *sp = src.raw();
        for (keel::usize i = 0u; i < r0.len; ++i)
            dp[i] = sp[keel::as<keel::usize>(keel::as<keel::i64>(r0.start0) + keel::as<keel::i64>(i) * r0.step)];
        return out;
    }
    keel::SmallArray<NkResolvedAxis, 4> res;
    keel::SmallArray<keel::usize, 4> srcStrides, outShape;
    keel::usize stride = 1u, total = 1u, lastSliceAxis1 = 2u;
    for (keel::usize k = 0u; k < nAx; ++k) {
        const keel::usize dk = src.dim(k);
        const NkResolvedAxis rk = nkResolveSliceAxis(axes[k], dk);
        res.push_back(rk); srcStrides.push_back(stride); stride *= dk; total *= rk.len;
        if (!axes[k].isScalar && (k + 1u) > lastSliceAxis1) lastSliceAxis1 = k + 1u;
    }
    const keel::usize outRank = (lastSliceAxis1 < 2u) ? 2u : lastSliceAxis1;
    for (keel::usize k = 0u; k < outRank; ++k) outShape.push_back(k < nAx ? res[k].len : 1u);
    Tensor<T> out = nkUninit<T>(outShape.as_ref());
    if (total > 0u) {
        T *dp = out.rawMut(); const T *sp = src.raw();
        for (keel::usize oi = 0u; oi < total; ++oi) {
            keel::usize rem = oi, srcLin = 0u;
            for (keel::usize k = 0u; k < nAx; ++k) {
                const keel::usize coord = rem % res[k].len; rem /= res[k].len;
                srcLin += keel::as<keel::usize>(keel::as<keel::i64>(res[k].start0) + keel::as<keel::i64>(coord) * res[k].step) * srcStrides[k];
            }
            dp[oi] = sp[srcLin];
        }
    }
    return nkStampRank(keel::move(out), outRank);
}

template <typename T, typename FetchFn>
inline void nkIndexSetNdImpl(Tensor<T> &dst, keel::ArrayRef<NkSliceAxis> axes, keel::usize srcCount, FetchFn fetch) {
    const keel::usize nAx = axes.size();
    if (nAx == 0u) return;
    dst.ensureOwned();
    T *dp = dst.storage->data.data();
    if (nAx == 1u) {
        const NkResolvedAxis r0 = nkResolveSliceAxis(axes[0], dst.numel());
        if (srcCount != 0u && srcCount != 1u && srcCount != r0.len) nkThrow("nk:shape_mismatch", "Slice assignment element count mismatch");
        for (keel::usize i = 0u; i < r0.len; ++i)
            dp[keel::as<keel::usize>(keel::as<keel::i64>(r0.start0) + keel::as<keel::i64>(i) * r0.step)] = fetch(i);
        return;
    }
    keel::SmallArray<NkResolvedAxis, 4> res;
    keel::SmallArray<keel::usize, 4> dstStrides;
    keel::usize stride = 1u, total = 1u;
    for (keel::usize k = 0u; k < nAx; ++k) {
        const keel::usize dk = dst.dim(k);
        const NkResolvedAxis rk = nkResolveSliceAxis(axes[k], dk);
        res.push_back(rk); dstStrides.push_back(stride); stride *= dk; total *= rk.len;
    }
    if (srcCount != 0u && srcCount != 1u && srcCount != total) nkThrow("nk:shape_mismatch", "Slice assignment element count mismatch");
    for (keel::usize oi = 0u; oi < total; ++oi) {
        keel::usize rem = oi, dstLin = 0u;
        for (keel::usize k = 0u; k < nAx; ++k) {
            const keel::usize coord = rem % res[k].len; rem /= res[k].len;
            dstLin += keel::as<keel::usize>(keel::as<keel::i64>(res[k].start0) + keel::as<keel::i64>(coord) * res[k].step) * dstStrides[k];
        }
        dp[dstLin] = fetch(oi);
    }
}

template <typename T>
inline void nkIndexSetNdScalar(Tensor<T> &dst, keel::ArrayRef<NkSliceAxis> axes, const T &val) {
    nkIndexSetNdImpl(dst, axes, 0u, [&](keel::usize) -> const T & { return val; });
}

template <typename T>
inline void nkIndexSetNdTensor(Tensor<T> &dst, keel::ArrayRef<NkSliceAxis> axes, const Tensor<T> &rhs) {
    const T *sp = rhs.raw();
    const keel::usize rn = rhs.numel();
    nkIndexSetNdImpl(dst, axes, rn, [&](keel::usize i) -> const T & { return sp[rn == 1u ? 0u : i]; });
}

template <typename T>
inline keel::usize nkSliceAxisCount(const Tensor<T> &t, keel::i64 dim1) {
    if (dim1 < 1) nkThrow("nk:index_out_of_bounds", "eachslice dim must be >= 1");
    return t.dim(keel::as<keel::usize>(dim1 - 1));
}

template <typename T>
inline Tensor<T> nkEachSliceStep(const Tensor<T> &src, keel::i64 dim1, keel::usize sIdx0, Tensor<T> &scratch) {
    const keel::usize ax = keel::as<keel::usize>(dim1 - 1);
    const keel::usize srcRank = src.logicalRank();
    const keel::usize loopRank = (ax + 1u > srcRank) ? (ax + 1u) : srcRank;
    keel::SmallArray<keel::usize, 4> outShape, srcStrides;
    keel::usize st = 1u, sliceElems = 1u;
    for (keel::usize k = 0u; k < loopRank; ++k) {
        const keel::usize dk = src.dim(k);
        srcStrides.push_back(st); st *= dk;
        const keel::usize ok = (k == ax) ? 1u : dk;
        outShape.push_back(ok); sliceElems *= ok;
    }
    keel::usize outRank = loopRank;
    if (loopRank >= 3u && ax == loopRank - 1u) { outShape.pop_back(); outRank = loopRank - 1u; }
    if (ax + 1u >= loopRank)
        return nkStampRank(Tensor<T>::borrow(src.raw() + sIdx0 * sliceElems, sliceElems, outShape.as_ref()), outRank);
    if (!scratch.isUniqueUnpinned() || scratch.numel() != sliceElems) {
        scratch = nkUninit<T>(outShape.as_ref());
    } else {
        scratch.dims.clear();
        for (keel::usize k = 0u; k < outShape.size(); ++k) scratch.dims.push_back(outShape[k]);
        scratch.nkRank = keel::as<keel::u8>(outRank < 2u ? 2u : outRank);
    }
    T *dp = scratch.rawMut(); const T *sp = src.raw();
    for (keel::usize oi = 0u; oi < sliceElems; ++oi) {
        keel::usize rem = oi, srcLin = 0u;
        for (keel::usize k = 0u; k < loopRank; ++k) {
            const keel::usize coord = (k == ax) ? sIdx0 : (rem % outShape[k]);
            if (k != ax) rem /= outShape[k];
            srcLin += coord * srcStrides[k];
        }
        dp[oi] = sp[srcLin];
    }
    return scratch;
}

} // namespace numkit::codegen::rt
