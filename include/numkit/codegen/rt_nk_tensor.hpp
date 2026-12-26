#pragma once
// numkit/codegen/rt_nk_tensor.hpp
// Pure-keel .nk matrix, UTF-8 string, and Prelude runtime helpers over rt::Tensor<T>.

#include <keel/algo.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/number.h>
#include <keel/utf8.h>
#include <numkit/codegen/rt_keel_linalg.hpp>
#include <numkit/codegen/rt_keel_math.hpp>
#include <numkit/codegen/rt_keel_ops.hpp>
#include <numkit/codegen/rt_keel_reduce.hpp>
#include <numkit/codegen/rt_nk_types.hpp>

namespace numkit::codegen::rt {

template <typename T> inline Tensor<T> nkStampRank(Tensor<T> t, keel::usize rank) noexcept {
    t.nkRank = keel::as<keel::u8>(rank < 2u ? 2u : (rank > 32u ? 32u : rank)); return t;
}
template <typename T> inline Tensor<T> nkZeros(keel::ArrayRef<keel::usize> shape) {
    Tensor<T> t = Tensor<T>::uninitNd(shape);
    if (!t.isEmpty()) keel::fill_n(t.rawMut(), t.numel(), T{});
    return nkStampRank(keel::move(t), shape.size());
}
template <typename T> inline Tensor<T> nkOnes(keel::ArrayRef<keel::usize> shape) {
    Tensor<T> t = Tensor<T>::uninitNd(shape);
    if (!t.isEmpty()) keel::fill_n(t.rawMut(), t.numel(), T(1));
    return nkStampRank(keel::move(t), shape.size());
}
template <typename T> inline Tensor<T> nkEye(keel::usize r, keel::usize c) {
    Tensor<T> t = Tensor<T>::zeros(r, c);
    T *p = t.rawMut(); for (keel::usize i = 0u; i < (r < c ? r : c); ++i) p[i * r + i] = T(1);
    return nkStampRank(keel::move(t), 2u);
}
template <typename T> inline Tensor<T> nkFromRowMajor(keel::usize r, keel::usize c, keel::ArrayRef<T> vals) {
    if constexpr (keel::IsTriviallyCopyable<T>) return nkStampRank(Tensor<T>::fromRowMajor(r, c, vals), 2u);
    else {
        if (vals.size() != r * c) rtThrow("fromRowMajor: element count mismatch");
        Tensor<T> t = Tensor<T>::uninit(r, c); T *dst = t.rawMut();
        for (keel::usize i = 0u; i < r; ++i)
            for (keel::usize j = 0u; j < c; ++j) dst[j * r + i] = nkCloneVal(vals[i * c + j]);
        return nkStampRank(keel::move(t), 2u);
    }
}

template <typename Dst, typename Src>
inline Tensor<Dst> nkRangeToTensor(const NkRange<Src> &rg) {
    const keel::usize n = rg.numel();
    Tensor<Dst> out = Tensor<Dst>::uninit(1u, n);
    Dst *p = out.rawMut();
    for (keel::usize i = 0u; i < n; ++i) p[i] = castVal<Dst>(rg.at0(i));
    return nkStampRank(keel::move(out), 2u);
}

template <typename T>
inline const Tensor<T> &nkCheckShape(const Tensor<T> &t, keel::usize rank, const keel::i64 *expected) {
    if (rank >= 2u && t.logicalRank() != rank)
        nkThrow("nk:shape_mismatch", keel::format("Expected rank-{} matrix, got rank-{}", rank, t.logicalRank()));
    for (keel::usize k = 0u; k < rank; ++k) {
        if (expected[k] >= 0 && t.dim(k) != keel::as<keel::usize>(expected[k]))
            nkThrow("nk:shape_mismatch", keel::format("Matrix shape mismatch on axis {}", k + 1u));
    }
    return t;
}

template <typename T>
inline T nkScalar(const Tensor<T> &t) {
    if (t.numel() != 1u)
        nkThrow("nk:shape_mismatch", keel::format("Expected 1x1 matrix for scalar conversion, got {} elements", t.numel()));
    return t.raw()[0u];
}

template <typename T> inline keel::i64 nkNdims(const Tensor<T> &t) noexcept { return keel::as<keel::i64>(t.logicalRank()); }
template <typename T> inline keel::i64 nkNumel(const Tensor<T> &t) noexcept { return keel::as<keel::i64>(t.numel()); }
template <typename T> inline keel::i64 nkNumel(const NkList<T> &l) noexcept { return keel::as<keel::i64>(l.len()); }
template <typename U> inline keel::i64 nkNumel(const keel::Rc<U> &p) noexcept { return nkNumel(*p); }
template <typename U> inline keel::i64 nkNumel(const keel::TraceableRc<U> &p) noexcept { return nkNumel(*p); }
template <typename T> inline bool nkIsEmpty(const Tensor<T> &t) noexcept { return t.isEmpty(); }
template <typename T> inline bool nkIsEmpty(const NkList<T> &l) noexcept { return l.isEmpty(); }
template <typename U> inline bool nkIsEmpty(const keel::Rc<U> &p) noexcept { return nkIsEmpty(*p); }
template <typename U> inline bool nkIsEmpty(const keel::TraceableRc<U> &p) noexcept { return nkIsEmpty(*p); }
template <typename T> inline keel::i64 nkSizeDim(const Tensor<T> &t, keel::i64 dim1) {
    if (dim1 < 1) nkThrow("nk:index_out_of_bounds", "size dim must be >= 1");
    return keel::as<keel::i64>(t.dim(keel::as<keel::usize>(dim1 - 1)));
}
template <typename T> inline Tensor<keel::i64> nkSizeVec(const Tensor<T> &t) {
    const keel::usize r = t.logicalRank();
    Tensor<keel::i64> out = Tensor<keel::i64>::uninit(1u, r);
    keel::i64 *p = out.rawMut();
    for (keel::usize k = 0u; k < r; ++k) p[k] = keel::as<keel::i64>(t.dim(k));
    return nkStampRank(keel::move(out), 2u);
}

template <typename T>
inline Tensor<T> nkColView(const Tensor<T> &t, keel::usize col0) {
    const keel::usize r = t.rows();
    const keel::usize sh[2] = {r, 1u};
    return nkStampRank(Tensor<T>::borrow(t.raw() + col0 * r, r, keel::ArrayRef<keel::usize>(sh, 2u)), 2u);
}

template <typename T>
inline void nkReadRowInto(const Tensor<T> &t, keel::usize row0, Tensor<T> &scratch) {
    const keel::usize r = t.rows(), c = t.cols();
    if (scratch.rows() != 1u || scratch.cols() != c) {
        const keel::usize sh[2] = {1u, c};
        scratch = nkZeros<T>(keel::ArrayRef<keel::usize>(sh, 2u));
    }
    T *dst = scratch.rawMut();
    const T *src = t.raw();
    for (keel::usize j = 0u; j < c; ++j) dst[j] = src[j * r + row0];
}

template <typename T>
inline void nkSwapElems1D(Tensor<T> &t, keel::i64 i1, keel::i64 j1) {
    t.ensureOwned();
    const keel::usize a = checkIdx1Int(i1, t.numel()), b = checkIdx1Int(j1, t.numel());
    if (a != b) keel::swap(t.storage->data[a], t.storage->data[b]);
}

template <typename T>
inline Tensor<T> nkWhere(const Tensor<bool> &mask, const Tensor<T> &a, const Tensor<T> &b) {
    const auto d1 = broadcastDimsNd(mask.dims.as_ref(), a.dims.as_ref());
    const auto od = broadcastDimsNd(d1.as_ref(), b.dims.as_ref());
    Tensor<T> out = Tensor<T>::uninitNd(od.as_ref());
    if (!out.isEmpty()) {
        T *dp = out.rawMut();
        const keel::usize n = out.numel();
        const keel::usize nm = mask.numel(), na = a.numel(), nb = b.numel();
        const bool *mp = mask.raw();
        const T *ap = a.raw(), *bp = b.raw();
        for (keel::usize i = 0u; i < n; ++i)
            dp[i] = mp[nm == 1u ? 0u : i] ? ap[na == 1u ? 0u : i] : bp[nb == 1u ? 0u : i];
    }
    return nkStampRank(keel::move(out), od.size());
}

template <typename T>
inline Tensor<T> nkWhere(const Tensor<bool> &mask, T a, const Tensor<T> &b) {
    Tensor<T> out = Tensor<T>::uninitNd(mask.dims.as_ref());
    T *dp = out.rawMut();
    const bool *mp = mask.raw();
    const T *bp = b.raw();
    const keel::usize nb = b.numel();
    for (keel::usize i = 0u; i < out.numel(); ++i) dp[i] = mp[i] ? a : bp[nb == 1u ? 0u : i];
    return nkStampRank(keel::move(out), mask.logicalRank());
}

template <typename T>
inline Tensor<T> nkWhere(const Tensor<bool> &mask, const Tensor<T> &a, T b) {
    Tensor<T> out = Tensor<T>::uninitNd(mask.dims.as_ref());
    T *dp = out.rawMut();
    const bool *mp = mask.raw();
    const T *ap = a.raw();
    const keel::usize na = a.numel();
    for (keel::usize i = 0u; i < out.numel(); ++i) dp[i] = mp[i] ? ap[na == 1u ? 0u : i] : b;
    return nkStampRank(keel::move(out), mask.logicalRank());
}

template <typename T>
inline Tensor<T> nkWhere(const Tensor<bool> &mask, T a, T b) {
    Tensor<T> out = Tensor<T>::uninitNd(mask.dims.as_ref());
    T *dp = out.rawMut();
    const bool *mp = mask.raw();
    for (keel::usize i = 0u; i < out.numel(); ++i) dp[i] = mp[i] ? a : b;
    return nkStampRank(keel::move(out), mask.logicalRank());
}

template <typename T>
inline Tensor<T> nkReshape(const Tensor<T> &t, keel::ArrayRef<keel::usize> shape) {
    keel::usize total = shape.empty() ? 0u : 1u;
    for (keel::usize i = 0u; i < shape.size(); ++i) total *= shape[i];
    if (total != t.numel()) nkThrow("nk:shape_mismatch", "reshape element count mismatch");
    Tensor<T> out = t;
    out.dims.clear();
    for (keel::usize i = 0u; i < shape.size(); ++i) out.dims.push_back(shape[i]);
    return nkStampRank(keel::move(out), shape.size());
}

template <typename T>
inline Tensor<T> nkMaskGet(const Tensor<T> &t, const Tensor<bool> &mask) {
    if (mask.numel() != t.numel()) nkThrow("nk:shape_mismatch", "logical mask size mismatch");
    keel::usize cnt = 0u;
    const bool *mp = mask.raw();
    for (keel::usize i = 0u; i < mask.numel(); ++i) if (mp[i]) ++cnt;
    const keel::usize sh[2] = {1u, cnt};
    Tensor<T> out = Tensor<T>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    T *dp = out.rawMut();
    const T *sp = t.raw();
    keel::usize k = 0u;
    for (keel::usize i = 0u; i < mask.numel(); ++i) if (mp[i]) dp[k++] = sp[i];
    return nkStampRank(keel::move(out), 2u);
}

template <typename T>
inline void nkMaskSetScalar(Tensor<T> &t, const Tensor<bool> &mask, T val) {
    if (mask.numel() != t.numel()) nkThrow("nk:shape_mismatch", "logical mask size mismatch");
    t.ensureOwned();
    T *dp = t.storage->data.data();
    const bool *mp = mask.raw();
    for (keel::usize i = 0u; i < mask.numel(); ++i) if (mp[i]) dp[i] = val;
}

template <typename T>
inline void nkMaskSetTensor(Tensor<T> &t, const Tensor<bool> &mask, const Tensor<T> &vals) {
    if (mask.numel() != t.numel()) nkThrow("nk:shape_mismatch", "logical mask size mismatch");
    t.ensureOwned();
    T *dp = t.storage->data.data();
    const bool *mp = mask.raw();
    const T *sp = vals.raw();
    const keel::usize nv = vals.numel();
    keel::usize k = 0u;
    for (keel::usize i = 0u; i < mask.numel(); ++i) {
        if (mp[i]) {
            if (nv != 1u && k >= nv) nkThrow("nk:shape_mismatch", "mask assign value count mismatch");
            dp[i] = sp[nv == 1u ? 0u : k++];
        }
    }
}

// ── UTF-8 string helpers ────────────────────────────────────────────────────
inline bool nkIsUtf8Boundary(keel::StringRef s, keel::usize bytePos) noexcept {
    if (bytePos == 0u || bytePos == s.size()) return true;
    if (bytePos > s.size()) return false;
    return (keel::as<keel::u8>(s[bytePos]) & 0xC0u) != 0x80u;
}

inline keel::String nkStrConcat(keel::StringRef a, keel::StringRef b) {
    keel::String out;
    out.reserve(a.size() + b.size());
    out.append(a);
    out.append(b);
    return out;
}

inline keel::String nkStrSlice(keel::StringRef s, keel::i64 start1, keel::i64 stop1) {
    if (start1 < 1 || keel::as<keel::usize>(start1) > s.size() + 1u)
        nkThrow("nk:index_out_of_bounds", "str slice start byte index out of bounds");
    const keel::usize a0 = keel::as<keel::usize>(start1 - 1);
    if (!nkIsUtf8Boundary(s, a0))
        nkThrow("nk:utf8_boundary", "str slice start splits a UTF-8 codepoint");
    if (start1 > stop1) return {};
    if (keel::as<keel::usize>(stop1) > s.size())
        nkThrow("nk:index_out_of_bounds", "str slice end byte index out of bounds");
    const keel::usize bExcl = keel::as<keel::usize>(stop1);
    if (!nkIsUtf8Boundary(s, bExcl))
        nkThrow("nk:utf8_boundary", "str slice end splits a UTF-8 codepoint");
    return keel::String::from(s.substr(a0, bExcl - a0));
}

inline NkOpt<keel::i64> nkStrIndexOf(keel::StringRef s, keel::StringRef sub, keel::i64 fromByte1 = 1) {
    if (fromByte1 < 1) nkThrow("nk:index_out_of_bounds", "indexOf fromByte must be >= 1");
    const keel::usize pos = keel::as<keel::usize>(fromByte1 - 1);
    if (pos > s.size()) return keel::kNullOpt;
    const keel::usize idx = s.find(sub, pos);
    return (idx == keel::kInvalidIndex) ? NkOpt<keel::i64>(keel::kNullOpt) : NkOpt<keel::i64>(keel::as<keel::i64>(idx + 1u));
}

inline NkOpt<keel::f64> nkParseF64(keel::StringRef s) noexcept {
    auto r = keel::parse_f64(s.trim());
    return r.is_ok() ? NkOpt<keel::f64>(*r) : NkOpt<keel::f64>(keel::kNullOpt);
}

inline NkOpt<keel::i64> nkParseI64(keel::StringRef s, keel::i32 base = 10) noexcept {
    auto r = keel::parse_i64(s.trim(), base);
    return r.is_ok() ? NkOpt<keel::i64>(*r) : NkOpt<keel::i64>(keel::kNullOpt);
}

inline keel::String nkFormatVal(bool v) { return keel::String::from(v ? "true" : "false"); }
inline keel::String nkFormatVal(keel::i8 v) { return keel::format("{}", keel::as<keel::i64>(v)); }
inline keel::String nkFormatVal(keel::i16 v) { return keel::format("{}", keel::as<keel::i64>(v)); }
inline keel::String nkFormatVal(keel::i32 v) { return keel::format("{}", keel::as<keel::i64>(v)); }
inline keel::String nkFormatVal(keel::i64 v) { return keel::format("{}", v); }
inline keel::String nkFormatVal(keel::u8 v) { return keel::format("{}", keel::as<keel::u64>(v)); }
inline keel::String nkFormatVal(keel::u16 v) { return keel::format("{}", keel::as<keel::u64>(v)); }
inline keel::String nkFormatVal(keel::u32 v) { return keel::format("{}", keel::as<keel::u64>(v)); }
inline keel::String nkFormatVal(keel::u64 v) { return keel::format("{}", v); }
inline keel::String nkFormatVal(keel::f32 v) { return keel::format("{:.7g}", keel::as<keel::f64>(v)); }
inline keel::String nkFormatVal(keel::f64 v) {
    if (keel::is_nan(v)) return keel::String::from("NaN");
    if (keel::is_inf(v)) return keel::String::from(v > 0.0 ? "Inf" : "-Inf");
    return v == 0.0 ? keel::String::from("0") : keel::format("{:.15g}", v);
}
inline keel::String nkFormatVal(keel::StringRef s) { return keel::String::from(s); }
inline keel::String nkFormatVal(const keel::String &s) { return s.clone(); }
inline keel::String nkFormatVal(c64 v) { return keel::format("{:.7g}+{:.7g}i", keel::as<keel::f64>(v.real()), keel::as<keel::f64>(v.imag())); }
inline keel::String nkFormatVal(c128 v) { return keel::format("{:.15g}+{:.15g}i", v.real(), v.imag()); }
template <typename T> inline keel::String nkFormatVal(const NkOpt<T> &o) { return o.has_value() ? nkFormatVal(*o) : keel::String::from("none"); }
template <typename T> requires (keel::IsEnum<T>) inline keel::String nkFormatVal(T v) { return keel::String::from(NkEnumMeta<T>::toName(v)); }
template <typename T> inline keel::String nkFormatVal(const Tensor<T> &t) { return keel::format("mat({}x{}, n={})", t.rows(), t.cols(), t.numel()); }

} // namespace numkit::codegen::rt

#include <numkit/codegen/rt_nk_slice.hpp>
