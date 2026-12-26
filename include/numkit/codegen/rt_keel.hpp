#pragma once
// numkit/codegen/rt_keel.hpp
//
// Pure-keel O(1) COW tensor container & MatRef adapter for generated C++20.
// Zero STL headers, zero raw integer/float types, zero Engine dependency.

#include <numkit/codegen/rt_keel_base.hpp>
#include <keel/md_ref.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/smart_ptr.h>
#include <keel/tensor_layout.h>
#include <keel/vmath/tensor_ops.h>

namespace numkit::codegen::rt {

template <typename T>
struct Tensor {
    keel::Arc<TensorStorage<T>>      storage;
    keel::SmallArray<keel::usize, 4> dims;
    const T                         *viewPtr = nullptr;
    keel::usize                      viewLen = 0u;
    keel::u8                         nkRank  = 0u;

    Tensor() noexcept { dims.push_back(0u); dims.push_back(0u); }
    Tensor(const Tensor &o) : dims(o.dims.clone()), viewPtr(o.viewPtr), viewLen(o.viewLen), nkRank(o.nkRank) {
        if (o.storage && o.storage->borrowPinCount > 0u) {
            storage = keel::Arc<TensorStorage<T>>::make(o.storage->data.clone());
        } else {
            storage = o.storage;
        }
    }
    Tensor &operator=(const Tensor &o) {
        if (this != &o) {
            dims = o.dims.clone(); viewPtr = o.viewPtr; viewLen = o.viewLen; nkRank = o.nkRank;
            if (o.storage && o.storage->borrowPinCount > 0u)
                storage = keel::Arc<TensorStorage<T>>::make(o.storage->data.clone());
            else storage = o.storage;
        }
        return *this;
    }
    Tensor(Tensor &&o) noexcept
        : storage(keel::move(o.storage)), dims(keel::move(o.dims)), viewPtr(o.viewPtr), viewLen(o.viewLen), nkRank(o.nkRank)
    { o.viewPtr = nullptr; o.viewLen = 0u; o.nkRank = 0u; }
    Tensor &operator=(Tensor &&o) noexcept {
        if (this != &o) {
            storage = keel::move(o.storage); dims = keel::move(o.dims);
            viewPtr = o.viewPtr; viewLen = o.viewLen; nkRank = o.nkRank;
            o.viewPtr = nullptr; o.viewLen = 0u; o.nkRank = 0u;
        }
        return *this;
    }
    ~Tensor() noexcept = default;

    void ensureOwned() {
        if (viewPtr != nullptr) {
            auto next = keel::Arc<TensorStorage<T>>::make();
            next->data.resize(viewLen);
            if (viewLen > 0u) keel::copy_n(viewPtr, viewLen, next->data.data());
            storage = keel::move(next); viewPtr = nullptr; viewLen = 0u;
        } else if (!storage) {
            storage = keel::Arc<TensorStorage<T>>::make();
        } else if (storage.use_count() > 1u) {
            storage = keel::Arc<TensorStorage<T>>::make(storage->data.clone());
        }
    }
    void detachForBorrow() { ensureOwned(); }
    [[nodiscard]] bool isUniqueUnpinned() const noexcept
    { return viewPtr == nullptr && storage && storage.use_count() == 1u && storage->borrowPinCount == 0u; }
    [[nodiscard]] Tensor clone() const { return *this; }
    [[nodiscard]] bool isBorrowed() const noexcept { return viewPtr != nullptr; }
    [[nodiscard]] keel::u32 useCount() const noexcept { return storage.use_count(); }
    [[nodiscard]] keel::usize ndim() const noexcept { return dims.size() < 2u ? 2u : dims.size(); }
    [[nodiscard]] keel::usize logicalRank() const noexcept { return nkRank >= 2u ? keel::as<keel::usize>(nkRank) : ndim(); }
    [[nodiscard]] keel::usize rows() const noexcept { return dims.size() > 0u ? dims[0u] : 0u; }
    [[nodiscard]] keel::usize cols() const noexcept { return dims.size() > 1u ? dims[1u] : 1u; }
    [[nodiscard]] keel::usize dim(keel::usize k) const noexcept { return k < dims.size() ? dims[k] : 1u; }
    [[nodiscard]] keel::usize numel() const noexcept
    { return viewPtr != nullptr ? viewLen : (storage ? storage->data.size() : 0u); }
    [[nodiscard]] bool isEmpty() const noexcept { return numel() == 0u; }

    [[nodiscard]] const T *raw() const noexcept
    { return viewPtr != nullptr ? viewPtr : (storage ? storage->data.data() : nullptr); }
    [[nodiscard]] T *rawMut() { ensureOwned(); return storage->data.data(); }
    [[nodiscard]] keel::ArrayRef<T>    span() const noexcept { return keel::ArrayRef<T>(raw(), numel()); }
    [[nodiscard]] keel::MutArrayRef<T> spanMut() { ensureOwned(); return storage->data.as_mut_ref(); }
    [[nodiscard]] keel::MatRef<T>    matRef() const noexcept { return keel::MatRef<T>(span(), rows(), cols()); }
    [[nodiscard]] keel::MutMatRef<T> mutMatRef() { return keel::MutMatRef<T>(spanMut(), rows(), cols()); }

    static Tensor borrow(const T *ptr, keel::usize len, keel::ArrayRef<keel::usize> shape)
    {
        Tensor t;
        t.dims.clear();
        keel::usize total = shape.empty() ? 0u : 1u;
        for (keel::usize i = 0u; i < shape.size(); ++i) { t.dims.push_back(shape[i]); total *= shape[i]; }
        if (total != len || (len > 0u && ptr == nullptr))
            rtThrow("Tensor::borrow: shape/length mismatch");
        if (t.dims.size() == 0u) { t.dims.push_back(0u); t.dims.push_back(0u); }
        else if (t.dims.size() == 1u) { t.dims.push_back(1u); }
        if (len > 0u) { t.viewPtr = ptr; t.viewLen = len; }
        return t;
    }

    static Tensor uninit(keel::usize r, keel::usize c)
    {
        Tensor t;
        t.dims.clear(); t.dims.push_back(r); t.dims.push_back(c);
        t.storage = keel::Arc<TensorStorage<T>>::make();
        t.storage->data.resize(r * c);
        return t;
    }

    static Tensor uninitNd(keel::ArrayRef<keel::usize> shape)
    {
        Tensor t;
        t.dims.clear();
        keel::usize total = shape.empty() ? 0u : 1u;
        for (keel::usize i = 0u; i < shape.size(); ++i) { t.dims.push_back(shape[i]); total *= shape[i]; }
        if (t.dims.size() == 0u) { t.dims.push_back(0u); t.dims.push_back(0u); }
        else if (t.dims.size() == 1u) { t.dims.push_back(1u); }
        t.storage = keel::Arc<TensorStorage<T>>::make();
        t.storage->data.resize(total);
        return t;
    }

    static Tensor fill(keel::usize r, keel::usize c, const T &val)
    {
        Tensor t;
        t.dims.clear(); t.dims.push_back(r); t.dims.push_back(c);
        t.storage = keel::Arc<TensorStorage<T>>::make();
        t.storage->data.assign(r * c, val);
        return t;
    }

    static Tensor zeros(keel::usize r, keel::usize c) { return fill(r, c, T{}); }
    static Tensor ones(keel::usize r, keel::usize c) { return fill(r, c, T(1)); }

    static Tensor rowVec(keel::ArrayRef<T> items)
    {
        Tensor t = uninit(1u, items.size());
        if (!items.empty()) keel::copy_n(items.data(), items.size(), t.rawMut());
        return t;
    }

    static Tensor colVec(keel::ArrayRef<T> items)
    {
        Tensor t = uninit(items.size(), 1u);
        if (!items.empty()) keel::copy_n(items.data(), items.size(), t.rawMut());
        return t;
    }

    static Tensor fromRowMajor(keel::usize r, keel::usize c, keel::ArrayRef<T> items)
    {
        if (items.size() != r * c) rtThrow("fromRowMajor: element count mismatch");
        Tensor t = uninit(r, c);
        if (r > 0u && c > 0u) keel::transpose_bytes_2d(items.data(), t.rawMut(), c, r, sizeof(T));
        return t;
    }

    [[nodiscard]] const T &at1(keel::f64 i1) const
    {
        const keel::usize n = numel();
        const T *p = raw();
        if (i1 >= 1.0 && i1 <= kMaxIndexF64) [[likely]] {
            const keel::usize u = keel::as<keel::usize>(i1);
            if (u <= n && keel::as<keel::f64>(u) == i1) [[likely]] return p[u - 1u];
        }
        return p[checkIdx1(i1, n)];
    }
    [[nodiscard]] T &at1Mut(keel::f64 i1) { ensureOwned(); return storage->data[checkIdx1(i1, storage->data.size())]; }
    [[nodiscard]] const T &at2(keel::f64 r1, keel::f64 c1) const
    { const keel::usize r0 = checkIdx1(r1, rows()), c0 = checkIdx1(c1, cols()); return raw()[c0 * rows() + r0]; }
    [[nodiscard]] T &at2Mut(keel::f64 r1, keel::f64 c1)
    { ensureOwned(); const keel::usize r0 = checkIdx1(r1, rows()), c0 = checkIdx1(c1, cols()); return storage->data[c0 * rows() + r0]; }

    void ensureCapacity1D(keel::usize minLen)
    {
        ensureOwned();
        if (minLen > storage->data.size()) {
            if (ndim() > 2u) rtThrow("index exceeds array dimensions");
            if (rows() == 0u && cols() == 0u) { dims[0u] = 1u; dims[1u] = minLen; }
            else if (rows() == 1u) { dims[1u] = minLen; }
            else if (cols() == 1u) { dims[0u] = minLen; }
            else if (rows() == 0u) { dims[0u] = 1u; dims[1u] = minLen; }
            else { rtThrow("index exceeds array dimensions"); }
            storage->data.resize(minLen, T{});
        }
    }

    void setGrow1Slow(keel::f64 i1, const T &val)
    {
        const keel::usize i0 = checkIdx1Grow(i1);
        ensureCapacity1D(i0 + 1u);
        storage->data[i0] = val;
    }

    void setGrow1(keel::f64 i1, const T &val)
    {
        if (viewPtr == nullptr && storage && storage.use_count() == 1u
            && i1 >= 1.0 && i1 <= kMaxIndexF64) [[likely]] {
            const keel::usize u = keel::as<keel::usize>(i1);
            if (u <= storage->data.size() && keel::as<keel::f64>(u) == i1) [[likely]] {
                storage->data.data()[u - 1u] = val;
                return;
            }
        }
        setGrow1Slow(i1, val);
    }

    void setGrow2(keel::f64 r1, keel::f64 c1, const T &val)
    {
        const keel::usize r0 = checkIdx1Grow(r1), c0 = checkIdx1Grow(c1);
        const keel::usize oldR = rows(), oldC = cols();
        const keel::usize newR = (r0 + 1u > oldR) ? (r0 + 1u) : oldR;
        const keel::usize newC = (c0 + 1u > oldC) ? (c0 + 1u) : oldC;
        if (newR != oldR || newC != oldC) {
            Tensor grown = zeros(newR, newC);
            if (oldR > 0u && oldC > 0u)
                keel::concat_bytes_bno(raw(), grown.rawMut(), 1u, oldR, newR, oldC, 0u, sizeof(T));
            *this = keel::move(grown);
        } else {
            ensureOwned();
        }
        storage->data[c0 * rows() + r0] = val;
    }
};

inline Tensor<keel::f64> linspace(keel::f64 a, keel::f64 b, keel::usize n = 100u)
{
    Tensor<keel::f64> out = Tensor<keel::f64>::uninit(1u, n);
    if (n > 0u) keel::vmath::linspace_f64(a, b, n, out.rawMut());
    return out;
}

inline Tensor<keel::f64> logspace(keel::f64 a, keel::f64 b, keel::usize n = 50u)
{
    Tensor<keel::f64> out = Tensor<keel::f64>::uninit(1u, n);
    if (n > 0u) keel::vmath::logspace_pi_f64(a, b, n, out.rawMut());
    return out;
}

inline Tensor<keel::f64> colonStep(keel::f64 a, keel::f64 step, keel::f64 b)
{
    const keel::usize n = sliceCount(a, step, b);
    Tensor<keel::f64> out = Tensor<keel::f64>::uninit(1u, n);
    keel::f64 *p = out.rawMut();
    for (keel::usize i = 0u; i < n; ++i) p[i] = a + keel::as<keel::f64>(i) * step;
    return out;
}

inline Tensor<keel::f64> colon(keel::f64 a, keel::f64 b) { return colonStep(a, 1.0, b); }

inline Tensor<char> charRow(keel::StringRef s)
{
    Tensor<char> out = Tensor<char>::uninit(1u, s.size());
    if (!s.empty()) keel::copy_n(s.data(), s.size(), out.rawMut());
    return out;
}

inline void disp(keel::f64 v) noexcept { keel::println("{:.15g}", v); }
inline void disp(keel::f32 v) noexcept { keel::println("{:.7g}", keel::as<keel::f64>(v)); }
inline void disp(keel::i64 v) noexcept { keel::println("{}", v); }
inline void disp(keel::u64 v) noexcept { keel::println("{}", v); }
inline void disp(bool v) noexcept { keel::println("{}", v ? "1" : "0"); }
inline void disp(keel::StringRef s) noexcept { keel::println("{}", s); }
inline void disp(c128 z) noexcept { keel::println("{:.15g}{}{:.15g}i", z.real(), z.imag() < 0.0 ? "" : "+", z.imag()); }
inline void disp(c64 z) noexcept { keel::println("{:.7g}{}{:.7g}i", keel::as<keel::f64>(z.real()), z.imag() < 0.0f ? "" : "+", keel::as<keel::f64>(z.imag())); }
inline void disp(const Tensor<char> &t) noexcept { keel::println("{}", keel::StringRef(t.raw(), t.numel())); }
template <typename T> inline void disp(const Tensor<T> &t) noexcept
{
    const keel::usize r = t.rows(), c = t.cols();
    if (t.isEmpty()) { keel::println("[]"); return; }
    for (keel::usize i = 0u; i < r; ++i) {
        for (keel::usize j = 0u; j < c; ++j) {
            if (j > 0u) keel::print(" ");
            const T &v = t.raw()[j * r + i];
            if constexpr (keel::IsSame<T, c128> || keel::IsSame<T, c64>)
                keel::print("{:.15g}{}{:.15g}i", keel::as<keel::f64>(v.real()), v.imag() < 0 ? "" : "+", keel::as<keel::f64>(v.imag()));
            else keel::print("{:.15g}", keel::as<keel::f64>(v));
        }
        keel::println("");
    }
}

} // namespace numkit::codegen::rt
