#pragma once
// numkit/codegen/rt_keel.hpp
//
// Pure-keel runtime header for generated C++20 translation units.
// Zero STL headers, zero raw integer/float types, zero Engine dependency.

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/exception.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

namespace numkit::codegen::rt {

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
    if (!keel::is_finite(x))
        throw keel::Exception("dimension must be finite");
    if (x <= 0.0) return 0u;
    if (x > kMaxIndexF64)
        throw keel::Exception("dimension exceeds maximum indexable extent");
    const keel::f64 f = keel::floor(x);
    if (f != x)
        throw keel::Exception("dimension must be an integer");
    return keel::as<keel::usize>(f);
}

inline keel::usize checkIdx1(keel::f64 idx1, keel::usize extent)
{
    if (!keel::is_finite(idx1) || idx1 < 1.0 || idx1 > kMaxIndexF64)
        throw keel::Exception("index must be a positive integer");
    const keel::usize u = keel::as<keel::usize>(idx1);
    if (keel::as<keel::f64>(u) != idx1)
        throw keel::Exception("index must be an integer");
    if (u > extent)
        throw keel::Exception("index exceeds array bounds");
    return u - 1u;
}

inline keel::usize checkIdx1Int(keel::i64 idx1, keel::usize extent)
{
    if (idx1 < 1 || keel::as<keel::u64>(idx1) > keel::as<keel::u64>(extent))
        throw keel::Exception("index exceeds array bounds");
    return keel::as<keel::usize>(idx1 - 1);
}

inline keel::usize checkIdx1Grow(keel::f64 idx1)
{
    if (!keel::is_finite(idx1) || idx1 < 1.0 || idx1 > kMaxIndexF64)
        throw keel::Exception("index must be a positive integer");
    const keel::usize u = keel::as<keel::usize>(idx1);
    if (keel::as<keel::f64>(u) != idx1)
        throw keel::Exception("index must be an integer");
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
struct Tensor {
    keel::Array<T>                   data;
    keel::SmallArray<keel::usize, 4> dims;
    const T                         *viewPtr = nullptr;
    keel::usize                      viewLen = 0u;

    Tensor() noexcept { dims.push_back(0u); dims.push_back(0u); }
    Tensor(const Tensor &o) : data(o.viewPtr ? keel::Array<T>{} : o.data.clone()), dims(o.dims.clone()), viewPtr(o.viewPtr), viewLen(o.viewLen) {}
    Tensor &operator=(const Tensor &o)
    { if (this != &o) { data = o.viewPtr ? keel::Array<T>{} : o.data.clone(); dims = o.dims.clone(); viewPtr = o.viewPtr; viewLen = o.viewLen; } return *this; }
    Tensor(Tensor &&o) noexcept : data(keel::move(o.data)), dims(keel::move(o.dims)), viewPtr(o.viewPtr), viewLen(o.viewLen) { o.viewPtr = nullptr; o.viewLen = 0u; }
    Tensor &operator=(Tensor &&o) noexcept
    { if (this != &o) { data = keel::move(o.data); dims = keel::move(o.dims); viewPtr = o.viewPtr; viewLen = o.viewLen; o.viewPtr = nullptr; o.viewLen = 0u; } return *this; }
    ~Tensor() noexcept = default;

    void ensureOwned()
    {
        if (viewPtr != nullptr) {
            data.resize(viewLen);
            for (keel::usize i = 0u; i < viewLen; ++i) data[i] = viewPtr[i];
            viewPtr = nullptr;
            viewLen = 0u;
        }
    }

    [[nodiscard]] Tensor clone() const { return *this; }
    [[nodiscard]] keel::usize ndim() const noexcept { return dims.size() < 2u ? 2u : dims.size(); }
    [[nodiscard]] keel::usize rows() const noexcept { return dims.size() > 0u ? dims[0u] : 0u; }
    [[nodiscard]] keel::usize cols() const noexcept { return dims.size() > 1u ? dims[1u] : 1u; }
    [[nodiscard]] keel::usize dim(keel::usize k) const noexcept { return k < dims.size() ? dims[k] : 1u; }
    [[nodiscard]] keel::usize numel() const noexcept { return viewPtr != nullptr ? viewLen : data.size(); }
    [[nodiscard]] bool isEmpty() const noexcept { return numel() == 0u; }

    [[nodiscard]] keel::ArrayRef<T>    span() const noexcept { return keel::ArrayRef<T>(raw(), numel()); }
    [[nodiscard]] keel::MutArrayRef<T> spanMut() { ensureOwned(); return data.as_mut_ref(); }
    [[nodiscard]] const T *raw() const noexcept { return viewPtr != nullptr ? viewPtr : data.data(); }
    [[nodiscard]] T       *rawMut() { ensureOwned(); return data.data(); }

    static Tensor borrow(const T *ptr, keel::usize len, keel::ArrayRef<keel::usize> shape)
    {
        Tensor t;
        t.dims.clear();
        for (keel::usize i = 0u; i < shape.size(); ++i) t.dims.push_back(shape[i]);
        if (t.dims.size() == 0u) { t.dims.push_back(0u); t.dims.push_back(0u); }
        else if (t.dims.size() == 1u) { t.dims.push_back(1u); }
        if (ptr != nullptr && len > 0u) { t.viewPtr = ptr; t.viewLen = len; }
        return t;
    }

    static Tensor uninit(keel::usize r, keel::usize c)
    { Tensor t; t.dims.clear(); t.dims.push_back(r); t.dims.push_back(c); t.data.resize(r * c); return t; }

    static Tensor uninitNd(keel::ArrayRef<keel::usize> shape)
    {
        Tensor t;
        t.dims.clear();
        keel::usize total = shape.empty() ? 0u : 1u;
        for (keel::usize i = 0u; i < shape.size(); ++i) {
            t.dims.push_back(shape[i]);
            total *= shape[i];
        }
        if (t.dims.size() == 0u) { t.dims.push_back(0u); t.dims.push_back(0u); }
        else if (t.dims.size() == 1u) { t.dims.push_back(1u); }
        t.data.resize(total);
        return t;
    }

    static Tensor fill(keel::usize r, keel::usize c, const T &val)
    { Tensor t; t.dims.clear(); t.dims.push_back(r); t.dims.push_back(c); t.data.assign(r * c, val); return t; }

    static Tensor zeros(keel::usize r, keel::usize c) { return fill(r, c, T{}); }
    static Tensor ones(keel::usize r, keel::usize c) { return fill(r, c, T(1)); }

    static Tensor rowVec(keel::ArrayRef<T> items)
    {
        Tensor t = uninit(1u, items.size());
        for (keel::usize i = 0u; i < items.size(); ++i) t.data[i] = items[i];
        return t;
    }

    static Tensor colVec(keel::ArrayRef<T> items)
    {
        Tensor t = uninit(items.size(), 1u);
        for (keel::usize i = 0u; i < items.size(); ++i) t.data[i] = items[i];
        return t;
    }

    static Tensor fromRowMajor(keel::usize r, keel::usize c, keel::ArrayRef<T> items)
    {
        if (items.size() != r * c)
            throw keel::Exception("fromRowMajor: element count mismatch");
        Tensor t = uninit(r, c);
        for (keel::usize i = 0u; i < r; ++i)
            for (keel::usize j = 0u; j < c; ++j)
                t.data[j * r + i] = items[i * c + j];
        return t;
    }

    [[nodiscard]] const T &at1(keel::f64 i1) const
    {
        const keel::usize n = viewPtr != nullptr ? viewLen : data.size();
        if (i1 >= 1.0 && i1 <= kMaxIndexF64) [[likely]] {
            const keel::usize u = keel::as<keel::usize>(i1);
            if (u <= n && keel::as<keel::f64>(u) == i1) [[likely]]
                return (viewPtr != nullptr ? viewPtr : data.data())[u - 1u];
        }
        return raw()[checkIdx1(i1, n)];
    }
    [[nodiscard]] T &at1Mut(keel::f64 i1) { ensureOwned(); return data[checkIdx1(i1, data.size())]; }
    [[nodiscard]] const T &at2(keel::f64 r1, keel::f64 c1) const
    { const keel::usize r0 = checkIdx1(r1, rows()), c0 = checkIdx1(c1, cols()); return raw()[c0 * rows() + r0]; }
    [[nodiscard]] T &at2Mut(keel::f64 r1, keel::f64 c1)
    { ensureOwned(); const keel::usize r0 = checkIdx1(r1, rows()), c0 = checkIdx1(c1, cols()); return data[c0 * rows() + r0]; }

    void ensureCapacity1D(keel::usize minLen)
    {
        ensureOwned();
        if (minLen > data.size()) {
            if (ndim() > 2u) throw keel::Exception("index exceeds array dimensions");
            if (rows() == 0u && cols() == 0u) { dims[0u] = 1u; dims[1u] = minLen; }
            else if (rows() == 1u) { dims[1u] = minLen; }
            else if (cols() == 1u) { dims[0u] = minLen; }
            else if (rows() == 0u) { dims[0u] = 1u; dims[1u] = minLen; }
            else { throw keel::Exception("index exceeds array dimensions"); }
            data.resize(minLen, T{});
        }
    }

    void setGrow1Slow(keel::f64 i1, const T &val)
    {
        const keel::usize i0 = checkIdx1Grow(i1);
        ensureCapacity1D(i0 + 1u);
        data[i0] = val;
    }

    void setGrow1(keel::f64 i1, const T &val)
    {
        if (viewPtr == nullptr && i1 >= 1.0 && i1 <= kMaxIndexF64) [[likely]] {
            const keel::usize u = keel::as<keel::usize>(i1);
            if (u <= data.size() && keel::as<keel::f64>(u) == i1) [[likely]] {
                data.data()[u - 1u] = val;
                return;
            }
        }
        setGrow1Slow(i1, val);
    }

    void setGrow2(keel::f64 r1, keel::f64 c1, const T &val)
    {
        const keel::usize r0 = checkIdx1Grow(r1);
        const keel::usize c0 = checkIdx1Grow(c1);
        const keel::usize oldR = rows();
        const keel::usize oldC = cols();
        const keel::usize newR = (r0 + 1u > oldR) ? (r0 + 1u) : oldR;
        const keel::usize newC = (c0 + 1u > oldC) ? (c0 + 1u) : oldC;
        if (newR != oldR || newC != oldC) {
            Tensor grown = zeros(newR, newC);
            const T *src = raw();
            for (keel::usize c = 0u; c < oldC; ++c)
                for (keel::usize r = 0u; r < oldR; ++r)
                    grown.data[c * newR + r] = src[c * oldR + r];
            *this = keel::move(grown);
        } else {
            ensureOwned();
        }
        data[c0 * rows() + r0] = val;
    }
};

inline Tensor<keel::f64> linspace(keel::f64 a, keel::f64 b, keel::usize n = 100u)
{
    if (n == 0u) return Tensor<keel::f64>::uninit(1u, 0u);
    Tensor<keel::f64> out = Tensor<keel::f64>::uninit(1u, n);
    if (n == 1u) { out.data[0u] = b; return out; }
    const keel::f64 step = (b - a) / keel::as<keel::f64>(n - 1u);
    for (keel::usize i = 0u; i + 1u < n; ++i)
        out.data[i] = a + keel::as<keel::f64>(i) * step;
    out.data[n - 1u] = b;
    return out;
}

inline Tensor<keel::f64> colonStep(keel::f64 a, keel::f64 step, keel::f64 b)
{
    const keel::usize n = sliceCount(a, step, b);
    Tensor<keel::f64> out = Tensor<keel::f64>::uninit(1u, n);
    for (keel::usize i = 0u; i < n; ++i)
        out.data[i] = a + keel::as<keel::f64>(i) * step;
    return out;
}

inline Tensor<keel::f64> colon(keel::f64 a, keel::f64 b) { return colonStep(a, 1.0, b); }

inline Tensor<char> charRow(keel::StringRef s)
{
    Tensor<char> out = Tensor<char>::uninit(1u, s.size());
    for (keel::usize i = 0u; i < s.size(); ++i) out.data[i] = s[i];
    return out;
}

inline void disp(keel::f64 v) noexcept { keel::println("{:.15g}", v); }
inline void disp(keel::f32 v) noexcept { keel::println("{:.7g}", keel::as<keel::f64>(v)); }
inline void disp(keel::i64 v) noexcept { keel::println("{}", v); }
inline void disp(keel::u64 v) noexcept { keel::println("{}", v); }
inline void disp(bool v) noexcept { keel::println("{}", v ? "1" : "0"); }
inline void disp(keel::StringRef s) noexcept { keel::println("{}", s); }
inline void disp(c128 z) noexcept
{
    keel::println("{:.15g}{}{:.15g}i", z.real(), z.imag() < 0.0 ? "" : "+", z.imag());
}
inline void disp(c64 z) noexcept
{
    keel::println("{:.7g}{}{:.7g}i", keel::as<keel::f64>(z.real()),
                  z.imag() < 0.0f ? "" : "+", keel::as<keel::f64>(z.imag()));
}
inline void disp(const Tensor<char> &t) noexcept
{
    keel::println("{}", keel::StringRef(t.raw(), t.numel()));
}
template <typename T>
inline void disp(const Tensor<T> &t) noexcept
{
    const keel::usize r = t.rows();
    const keel::usize c = t.cols();
    if (t.isEmpty()) { keel::println("[]"); return; }
    for (keel::usize i = 0u; i < r; ++i) {
        for (keel::usize j = 0u; j < c; ++j) {
            if (j > 0u) keel::print(" ");
            keel::print("{:.15g}", keel::as<keel::f64>(t.raw()[j * r + i]));
        }
        keel::println("");
    }
}

} // namespace numkit::codegen::rt
