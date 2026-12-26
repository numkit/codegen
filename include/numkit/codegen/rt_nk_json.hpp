#pragma once
// numkit/codegen/rt_nk_json.hpp
// Pure-keel type-safe JSON codec for AOT .nk `use("json")` directly over <keel/json.h>.

#include <keel/json.h>
#include <keel/math.h>
#include <numkit/codegen/rt_nk_tensor.hpp>

namespace numkit::codegen::rt {

struct NkJsonWriteCtx {
    keel::json::Writer &w;
    bool allowNonFinite = false;
};

inline void nkJsonWriteF64(NkJsonWriteCtx &ctx, keel::f64 x) {
    if (!keel::is_finite(x)) {
        if (!ctx.allowNonFinite)
            nkThrow("nk:json_non_finite", "Non-finite float (NaN/Inf) in json.encode; pass .allowNonFinite = true");
        if (keel::is_nan(x)) ctx.w.string_value("NaN");
        else if (x > 0.0) ctx.w.string_value("Infinity");
        else ctx.w.string_value("-Infinity");
        return;
    }
    ctx.w.double_value(x == 0.0 ? 0.0 : x);
}

inline void nkJsonWrite(NkJsonWriteCtx &ctx, bool v) { ctx.w.bool_value(v); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::i8 v) { ctx.w.int_value(keel::as<keel::i64>(v)); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::i16 v) { ctx.w.int_value(keel::as<keel::i64>(v)); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::i32 v) { ctx.w.int_value(keel::as<keel::i64>(v)); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::i64 v) { ctx.w.int_value(v); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::u8 v) { ctx.w.uint_value(keel::as<keel::u64>(v)); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::u16 v) { ctx.w.uint_value(keel::as<keel::u64>(v)); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::u32 v) { ctx.w.uint_value(keel::as<keel::u64>(v)); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::u64 v) { ctx.w.uint_value(v); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::f32 v) { nkJsonWriteF64(ctx, keel::as<keel::f64>(v)); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::f64 v) { nkJsonWriteF64(ctx, v); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, c64 v) {
    ctx.w.begin_object();
    ctx.w.key("re"); nkJsonWriteF64(ctx, keel::as<keel::f64>(v.real()));
    ctx.w.key("im"); nkJsonWriteF64(ctx, keel::as<keel::f64>(v.imag()));
    ctx.w.end_object();
}
inline void nkJsonWrite(NkJsonWriteCtx &ctx, c128 v) {
    ctx.w.begin_object();
    ctx.w.key("re"); nkJsonWriteF64(ctx, v.real());
    ctx.w.key("im"); nkJsonWriteF64(ctx, v.imag());
    ctx.w.end_object();
}
inline void nkJsonWrite(NkJsonWriteCtx &ctx, keel::StringRef s) { ctx.w.string_value(s); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, const keel::String &s) { ctx.w.string_value(s.as_ref()); }

template <typename T>
inline void nkJsonWrite(NkJsonWriteCtx &ctx, const NkOpt<T> &o) {
    if (!o.has_value()) ctx.w.null_value();
    else nkJsonWrite(ctx, *o);
}

template <typename T>
inline void nkJsonWrite(NkJsonWriteCtx &ctx, const NkList<T> &l) {
    ctx.w.begin_array();
    for (keel::usize i = 0u; i < l.len(); ++i) nkJsonWrite(ctx, l[i]);
    ctx.w.end_array();
}

template <typename V>
inline void nkJsonWrite(NkJsonWriteCtx &ctx, const NkDict<keel::String, V> &d) {
    ctx.w.begin_object();
    if (d.buf) {
        for (const auto &[k, val] : d.buf->map) {
            ctx.w.key(k.as_ref());
            nkJsonWrite(ctx, val);
        }
    }
    ctx.w.end_object();
}

template <typename T>
inline void nkJsonWrite(NkJsonWriteCtx &ctx, const Tensor<T> &t) {
    const keel::usize r = t.rows(), c = t.cols(), nd = t.logicalRank();
    if constexpr (isComplexV<T>) {
        ctx.w.begin_object();
        ctx.w.key("dims"); ctx.w.begin_array();
        for (keel::usize k = 0u; k < nd; ++k) ctx.w.uint_value(keel::as<keel::u64>(t.dim(k)));
        ctx.w.end_array();
        ctx.w.key("data"); ctx.w.begin_array();
        for (keel::usize i = 0u; i < t.numel(); ++i) nkJsonWriteF64(ctx, keel::as<keel::f64>(t.raw()[i].real()));
        ctx.w.end_array();
        ctx.w.key("imag"); ctx.w.begin_array();
        for (keel::usize i = 0u; i < t.numel(); ++i) nkJsonWriteF64(ctx, keel::as<keel::f64>(t.raw()[i].imag()));
        ctx.w.end_array();
        ctx.w.end_object();
        return;
    }
    if (nd == 2u && (r == 1u || c == 1u)) {
        ctx.w.begin_array();
        for (keel::usize i = 0u; i < t.numel(); ++i) nkJsonWrite(ctx, t.raw()[i]);
        ctx.w.end_array();
        return;
    }
    ctx.w.begin_object();
    ctx.w.key("dims"); ctx.w.begin_array();
    for (keel::usize k = 0u; k < nd; ++k) ctx.w.uint_value(keel::as<keel::u64>(t.dim(k)));
    ctx.w.end_array();
    ctx.w.key("data"); ctx.w.begin_array();
    for (keel::usize i = 0u; i < t.numel(); ++i) nkJsonWrite(ctx, t.raw()[i]);
    ctx.w.end_array();
    ctx.w.end_object();
}

template <typename T>
requires requires(const T &x, NkJsonWriteCtx &ctx) { T::nk_json_write(ctx, x); }
inline void nkJsonWrite(NkJsonWriteCtx &ctx, const T &x) { T::nk_json_write(ctx, x); }

template <typename T>
requires (keel::IsEnum<T>)
inline void nkJsonWrite(NkJsonWriteCtx &ctx, T v) { ctx.w.string_value(NkEnumMeta<T>::toName(v)); }

template <typename T>
inline keel::String nkJsonEncode(const T &v, bool pretty = false, bool allowNonFinite = false) {
    keel::String out;
    keel::json::WriteOptions opts = pretty ? keel::json::WriteOptions::pretty_print(2u)
                                           : keel::json::WriteOptions::compact();
    keel::json::Writer w(out, opts);
    NkJsonWriteCtx ctx{w, allowNonFinite};
    nkJsonWrite(ctx, v);
    w.finish();
    return out;
}

inline keel::f64 nkJsonReadF64(keel::json::ValueView v) {
    if (v.is_number()) {
        if (auto d = v.as_f64(); d.has_value()) return *d;
        if (auto i = v.as_i64(); i.has_value()) return keel::as<keel::f64>(*i);
        if (auto u = v.as_u64(); u.has_value()) return keel::as<keel::f64>(*u);
    }
    if (v.is_string()) {
        const keel::StringRef s = v.str_or({});
        if (s == "NaN") return keel::kNaN;
        if (s == "Infinity") return keel::kInf;
        if (s == "-Infinity") return -keel::kInf;
    }
    nkThrow("nk:json_type_mismatch", "Expected JSON number");
}

template <typename T> inline T nkJsonRead(keel::json::ValueView v);

template <> inline bool nkJsonRead<bool>(keel::json::ValueView v) {
    if (auto b = v.as_bool(); b.has_value()) return *b;
    nkThrow("nk:json_type_mismatch", "Expected JSON bool");
}
template <> inline keel::i64 nkJsonRead<keel::i64>(keel::json::ValueView v) {
    if (auto i = v.as_i64(); i.has_value()) return *i;
    nkThrow("nk:json_type_mismatch", "Expected JSON integer");
}
template <> inline keel::i32 nkJsonRead<keel::i32>(keel::json::ValueView v) { return keel::as<keel::i32>(nkJsonRead<keel::i64>(v)); }
template <> inline keel::i16 nkJsonRead<keel::i16>(keel::json::ValueView v) { return keel::as<keel::i16>(nkJsonRead<keel::i64>(v)); }
template <> inline keel::i8  nkJsonRead<keel::i8>(keel::json::ValueView v)  { return keel::as<keel::i8>(nkJsonRead<keel::i64>(v)); }
template <> inline keel::u64 nkJsonRead<keel::u64>(keel::json::ValueView v) {
    if (auto u = v.as_u64(); u.has_value()) return *u;
    if (auto i = v.as_i64(); i.has_value() && *i >= 0) return keel::as<keel::u64>(*i);
    nkThrow("nk:json_type_mismatch", "Expected JSON unsigned integer");
}
template <> inline keel::u32 nkJsonRead<keel::u32>(keel::json::ValueView v) { return keel::as<keel::u32>(nkJsonRead<keel::u64>(v)); }
template <> inline keel::u16 nkJsonRead<keel::u16>(keel::json::ValueView v) { return keel::as<keel::u16>(nkJsonRead<keel::u64>(v)); }
template <> inline keel::u8  nkJsonRead<keel::u8>(keel::json::ValueView v)  { return keel::as<keel::u8>(nkJsonRead<keel::u64>(v)); }
template <> inline keel::f64 nkJsonRead<keel::f64>(keel::json::ValueView v) { return nkJsonReadF64(v); }
template <> inline keel::f32 nkJsonRead<keel::f32>(keel::json::ValueView v) { return keel::as<keel::f32>(nkJsonReadF64(v)); }
template <> inline c128 nkJsonRead<c128>(keel::json::ValueView v) {
    if (!v.is_object()) return c128(nkJsonReadF64(v), 0.0);
    const auto rv = v["re"];
    if (!rv.exists()) nkThrow("nk:json_missing_field", "Complex JSON missing 're'");
    const auto iv = v["im"];
    return c128(nkJsonReadF64(rv), iv.exists() ? nkJsonReadF64(iv) : 0.0);
}
template <> inline c64 nkJsonRead<c64>(keel::json::ValueView v) {
    const c128 z = nkJsonRead<c128>(v);
    return c64(keel::as<keel::f32>(z.real()), keel::as<keel::f32>(z.imag()));
}
template <> inline keel::String nkJsonRead<keel::String>(keel::json::ValueView v) {
    if (auto s = v.as_str(); s.has_value()) return keel::String::from(*s);
    nkThrow("nk:json_type_mismatch", "Expected JSON string");
}

template <typename T>
struct NkJsonReader {
    static T read(keel::json::ValueView v) {
        if constexpr (requires(keel::json::ValueView x) { T::nk_json_read(x); }) {
            return T::nk_json_read(v);
        } else if constexpr (keel::IsEnum<T>) {
            if (!v.is_string()) nkThrow("nk:json_type_mismatch", "Expected JSON enum string");
            return NkEnumMeta<T>::fromName(v.str_or({}));
        } else {
            return nkJsonRead<T>(v);
        }
    }
};
template <typename T>
struct NkJsonReader<NkOpt<T>> {
    static NkOpt<T> read(keel::json::ValueView v) {
        if (!v.exists() || v.is_null()) return keel::kNullOpt;
        return NkOpt<T>(NkJsonReader<T>::read(v));
    }
};
template <typename T>
struct NkJsonReader<NkList<T>> {
    static NkList<T> read(keel::json::ValueView v) {
        if (!v.is_array()) nkThrow("nk:json_type_mismatch", "Expected JSON array for list");
        NkList<T> out;
        out.ensureOwned();
        const auto av = v.array_or_empty();
        out.buf->items.reserve(av.size());
        for (keel::usize i = 0u; i < av.size(); ++i) out.buf->items.push_back(NkJsonReader<T>::read(av[i]));
        return out;
    }
};
template <typename V>
struct NkJsonReader<NkDict<keel::String, V>> {
    static NkDict<keel::String, V> read(keel::json::ValueView v) {
        if (!v.is_object()) nkThrow("nk:json_type_mismatch", "Expected JSON object for dict");
        NkDict<keel::String, V> out;
        const auto ov = v.object_or_empty();
        for (keel::usize i = 0u; i < ov.size(); ++i) {
            const auto m = ov.at(i);
            out.set(keel::String::from(m.key), NkJsonReader<V>::read(m.value));
        }
        return out;
    }
};
template <typename T>
struct NkJsonReader<Tensor<T>> {
    static Tensor<T> read(keel::json::ValueView v) {
        if (v.is_object()) {
            const auto dv = v["dims"], av = v["data"];
            if (!dv.is_array() || !av.is_array()) nkThrow("nk:json_type_mismatch", "Matrix JSON requires dims/data arrays");
            keel::SmallArray<keel::usize, 4> sh;
            for (keel::usize k = 0u; k < dv.size(); ++k) sh.push_back(keel::as<keel::usize>(nkJsonRead<keel::u64>(dv[k])));
            Tensor<T> out = nkZeros<T>(sh.as_ref());
            T *dp = out.rawMut();
            const auto imv = v["imag"];
            for (keel::usize i = 0u; i < out.numel() && i < av.size(); ++i) {
                if constexpr (isComplexV<T>) {
                    const keel::f64 re = nkJsonReadF64(av[i]);
                    const keel::f64 im = (imv.is_array() && i < imv.size()) ? nkJsonReadF64(imv[i]) : 0.0;
                    dp[i] = T(keel::as<decltype(T{}.real())>(re), keel::as<decltype(T{}.real())>(im));
                } else {
                    dp[i] = NkJsonReader<T>::read(av[i]);
                }
            }
            return out;
        }
        if (v.is_array()) {
            const auto av = v.array_or_empty();
            const keel::usize sh[2] = {1u, av.size()};
            Tensor<T> out = nkZeros<T>(keel::ArrayRef<keel::usize>(sh, 2u));
            T *dp = out.rawMut();
            for (keel::usize i = 0u; i < av.size(); ++i) dp[i] = NkJsonReader<T>::read(av[i]);
            return out;
        }
        nkThrow("nk:json_type_mismatch", "Expected JSON array or dims/data object for matrix");
    }
};

template <typename T>
inline T nkJsonDecode(keel::StringRef text, bool allowComments = false) {
    keel::json::ParseOptions opts = allowComments ? keel::json::ParseOptions::jsonc()
                                                  : keel::json::ParseOptions::strict();
    opts.allow_nan_inf = true;
    auto doc = keel::json::parse(text, opts);
    if (doc.is_err()) nkThrow("nk:json_parse_error", "Malformed JSON input");
    return NkJsonReader<T>::read(doc.value().root());
}

} // namespace numkit::codegen::rt
