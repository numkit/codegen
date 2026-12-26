#pragma once
// numkit/codegen/rt_nk_bin.hpp
// Pure-keel binary POD packer/unpacker for AOT .nk `use("bin")` (§4.5.2).

#include <keel/array.h>
#include <keel/core.h>
#include <numkit/codegen/rt_nk_tensor.hpp>

namespace numkit::codegen::rt {

enum class NkBinEndian : keel::u8 { Little = 0u, Big = 1u };
enum class NkBinAlign  : keel::u8 { Packed = 0u, C = 1u };

inline bool nkHostIsLittleEndian() noexcept {
    const keel::u16 one = 1u;
    return (*reinterpret_cast<const keel::u8 *>(&one)) == 1u;
}

inline keel::usize nkBinAlignUp(keel::usize off, keel::usize align) noexcept {
    if (align <= 1u) return off;
    const keel::usize rem = off % align;
    return rem == 0u ? off : (off + (align - rem));
}

inline void nkBinWriteBits(keel::Array<keel::u8> &out, keel::u64 bits, keel::usize width, NkBinEndian endian) {
    if (endian == NkBinEndian::Little) {
        for (keel::usize i = 0u; i < width; ++i)
            out.push_back(keel::as<keel::u8>((bits >> (i * 8u)) & 0xFFULL));
    } else {
        for (keel::usize i = width; i > 0u; --i)
            out.push_back(keel::as<keel::u8>((bits >> ((i - 1u) * 8u)) & 0xFFULL));
    }
}

inline keel::u64 nkBinReadBits(const keel::u8 *src, keel::usize len, keel::usize &off,
                               keel::usize width, NkBinEndian endian) {
    if (off > len || width > (len - off))
        nkThrow("nk:bin_eof", "Unexpected end of buffer in bin.unpack");
    keel::u64 val = 0ULL;
    if (endian == NkBinEndian::Little) {
        for (keel::usize i = 0u; i < width; ++i) val |= keel::as<keel::u64>(src[off + i]) << (i * 8u);
    } else {
        for (keel::usize i = 0u; i < width; ++i) val = (val << 8u) | keel::as<keel::u64>(src[off + i]);
    }
    off += width;
    return val;
}

template <typename T> inline keel::usize nkBinAlignOf(NkBinAlign al) noexcept {
    if (al == NkBinAlign::Packed) return 1u;
    if constexpr (requires { T::nk_bin_align_c(); }) return T::nk_bin_align_c();
    else if constexpr (isComplexV<T>) return sizeof(decltype(T{}.real()));
    else return alignof(T);
}

inline void nkBinWrite(keel::Array<keel::u8> &out, bool v, NkBinEndian, NkBinAlign) { out.push_back(v ? 1u : 0u); }
inline void nkBinWrite(keel::Array<keel::u8> &out, keel::i8 v, NkBinEndian e, NkBinAlign) { nkBinWriteBits(out, keel::as<keel::u8>(v), 1u, e); }
inline void nkBinWrite(keel::Array<keel::u8> &out, keel::u8 v, NkBinEndian e, NkBinAlign) { nkBinWriteBits(out, v, 1u, e); }
inline void nkBinWrite(keel::Array<keel::u8> &out, keel::i16 v, NkBinEndian e, NkBinAlign) { nkBinWriteBits(out, keel::as<keel::u16>(v), 2u, e); }
inline void nkBinWrite(keel::Array<keel::u8> &out, keel::u16 v, NkBinEndian e, NkBinAlign) { nkBinWriteBits(out, v, 2u, e); }
inline void nkBinWrite(keel::Array<keel::u8> &out, keel::i32 v, NkBinEndian e, NkBinAlign) { nkBinWriteBits(out, keel::as<keel::u32>(v), 4u, e); }
inline void nkBinWrite(keel::Array<keel::u8> &out, keel::u32 v, NkBinEndian e, NkBinAlign) { nkBinWriteBits(out, v, 4u, e); }
inline void nkBinWrite(keel::Array<keel::u8> &out, keel::i64 v, NkBinEndian e, NkBinAlign) { nkBinWriteBits(out, keel::as<keel::u64>(v), 8u, e); }
inline void nkBinWrite(keel::Array<keel::u8> &out, keel::u64 v, NkBinEndian e, NkBinAlign) { nkBinWriteBits(out, v, 8u, e); }
inline void nkBinWrite(keel::Array<keel::u8> &out, keel::f32 v, NkBinEndian e, NkBinAlign) {
    keel::u32 b = 0u; keel::mem_copy(&b, &v, sizeof(b)); nkBinWriteBits(out, b, 4u, e);
}
inline void nkBinWrite(keel::Array<keel::u8> &out, keel::f64 v, NkBinEndian e, NkBinAlign) {
    keel::u64 b = 0ULL; keel::mem_copy(&b, &v, sizeof(b)); nkBinWriteBits(out, b, 8u, e);
}
inline void nkBinWrite(keel::Array<keel::u8> &out, c64 v, NkBinEndian e, NkBinAlign al) {
    nkBinWrite(out, v.real(), e, al); nkBinWrite(out, v.imag(), e, al);
}
inline void nkBinWrite(keel::Array<keel::u8> &out, c128 v, NkBinEndian e, NkBinAlign al) {
    nkBinWrite(out, v.real(), e, al); nkBinWrite(out, v.imag(), e, al);
}
template <typename T>
inline void nkBinWrite(keel::Array<keel::u8> &out, const Tensor<T> &t, NkBinEndian e, NkBinAlign al) {
    for (keel::usize i = 0u; i < t.numel(); ++i) nkBinWrite(out, t.raw()[i], e, al);
}
template <typename T>
requires (keel::IsEnum<T>)
inline void nkBinWrite(keel::Array<keel::u8> &out, T v, NkBinEndian e, NkBinAlign al) {
    using U = keel::UnderlyingType<T>;
    nkBinWrite(out, static_cast<U>(v), e, al);
}
template <typename T>
requires requires(keel::Array<keel::u8> &o, const T &x, NkBinEndian e, NkBinAlign a) { T::nk_bin_pack(o, x, e, a); }
inline void nkBinWrite(keel::Array<keel::u8> &out, const T &x, NkBinEndian e, NkBinAlign al) {
    T::nk_bin_pack(out, x, e, al);
}

template <typename T> inline T nkBinRead(const keel::u8 *src, keel::usize len, keel::usize &off, NkBinEndian e, NkBinAlign al);

template <> inline bool nkBinRead<bool>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian, NkBinAlign) {
    if (o >= l) nkThrow("nk:bin_eof", "Unexpected end of buffer in bin.unpack");
    const keel::u8 b = s[o++];
    if (b != 0u && b != 1u) nkThrow("nk:bin_invalid_bool", "Invalid boolean byte in bin.unpack");
    return b == 1u;
}
template <> inline keel::i8  nkBinRead<keel::i8>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign)  { return keel::as<keel::i8>(keel::as<keel::u8>(nkBinReadBits(s, l, o, 1u, e))); }
template <> inline keel::u8  nkBinRead<keel::u8>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign)  { return keel::as<keel::u8>(nkBinReadBits(s, l, o, 1u, e)); }
template <> inline keel::i16 nkBinRead<keel::i16>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign) { return keel::as<keel::i16>(keel::as<keel::u16>(nkBinReadBits(s, l, o, 2u, e))); }
template <> inline keel::u16 nkBinRead<keel::u16>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign) { return keel::as<keel::u16>(nkBinReadBits(s, l, o, 2u, e)); }
template <> inline keel::i32 nkBinRead<keel::i32>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign) { return keel::as<keel::i32>(keel::as<keel::u32>(nkBinReadBits(s, l, o, 4u, e))); }
template <> inline keel::u32 nkBinRead<keel::u32>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign) { return keel::as<keel::u32>(nkBinReadBits(s, l, o, 4u, e)); }
template <> inline keel::i64 nkBinRead<keel::i64>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign) { return keel::as<keel::i64>(nkBinReadBits(s, l, o, 8u, e)); }
template <> inline keel::u64 nkBinRead<keel::u64>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign) { return nkBinReadBits(s, l, o, 8u, e); }
template <> inline keel::f32 nkBinRead<keel::f32>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign) {
    const keel::u32 b = keel::as<keel::u32>(nkBinReadBits(s, l, o, 4u, e));
    keel::f32 x = 0.0f; keel::mem_copy(&x, &b, sizeof(x)); return x;
}
template <> inline keel::f64 nkBinRead<keel::f64>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign) {
    const keel::u64 b = nkBinReadBits(s, l, o, 8u, e);
    keel::f64 x = 0.0; keel::mem_copy(&x, &b, sizeof(x)); return x;
}
template <> inline c64 nkBinRead<c64>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign al) {
    const keel::f32 re = nkBinRead<keel::f32>(s, l, o, e, al);
    const keel::f32 im = nkBinRead<keel::f32>(s, l, o, e, al);
    return c64(re, im);
}
template <> inline c128 nkBinRead<c128>(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign al) {
    const keel::f64 re = nkBinRead<keel::f64>(s, l, o, e, al);
    const keel::f64 im = nkBinRead<keel::f64>(s, l, o, e, al);
    return c128(re, im);
}

template <typename T>
inline T nkBinReadAny(const keel::u8 *s, keel::usize l, keel::usize &o, NkBinEndian e, NkBinAlign al) {
    if constexpr (requires { T::nk_bin_unpack(s, l, o, e, al); }) {
        return T::nk_bin_unpack(s, l, o, e, al);
    } else if constexpr (keel::IsEnum<T>) {
        using U = keel::UnderlyingType<T>;
        const U raw = nkBinRead<U>(s, l, o, e, al);
        return NkEnumMeta<T>::fromInt(raw);
    } else {
        return nkBinRead<T>(s, l, o, e, al);
    }
}

template <typename T>
inline Tensor<keel::u8> nkBinPack(const T &val, NkBinEndian endian = NkBinEndian::Little,
                                  NkBinAlign align = NkBinAlign::Packed) {
    keel::Array<keel::u8> buf;
    nkBinWrite(buf, val, endian, align);
    const keel::usize sh[2] = {1u, buf.size()};
    Tensor<keel::u8> out = Tensor<keel::u8>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (!buf.empty()) keel::mem_copy(out.rawMut(), buf.data(), buf.size());
    return nkStampRank(keel::move(out), 2u);
}

template <typename T>
struct NkBinUnpackResult {
    T out0{};
    keel::i64 out1 = 1;
};

template <typename T>
inline NkBinUnpackResult<T> nkBinUnpack(const Tensor<keel::u8> &bytes, keel::i64 offset1 = 1,
                                        NkBinEndian endian = NkBinEndian::Little,
                                        NkBinAlign align = NkBinAlign::Packed) {
    if (offset1 < 1) nkThrow("nk:index_out_of_bounds", "bin.unpack offset must be >= 1");
    const keel::usize start0 = keel::as<keel::usize>(offset1 - 1);
    if (start0 > bytes.numel()) nkThrow("nk:bin_eof", "bin.unpack offset past end of buffer");
    keel::usize cursor = start0;
    T val = nkBinReadAny<T>(bytes.raw(), bytes.numel(), cursor, endian, align);
    return NkBinUnpackResult<T>{keel::move(val), keel::as<keel::i64>(cursor + 1u)};
}

} // namespace numkit::codegen::rt
