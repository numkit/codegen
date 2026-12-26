#pragma once
// numkit/codegen/rt_nk_containers.hpp
// Pinned COW NkList<T> and NkDict<K, V> runtime containers for AOT .nk programs.

#include <keel/array.h>
#include <keel/hash_map.h>
#include <keel/rc.h>
#include <keel/smart_ptr.h>

namespace numkit::codegen::rt {

template <typename T>
struct NkListBuf {
    keel::Array<T> items;
    keel::u32 borrowPinCount = 0u;
    NkListBuf() noexcept = default;
    explicit NkListBuf(keel::Array<T> d) noexcept : items(keel::move(d)), borrowPinCount(0u) {}
};

template <typename T>
struct NkList {
    keel::Arc<NkListBuf<T>> buf;
    NkList() = default;
    NkList(const NkList &o) {
        if (o.buf && o.buf->borrowPinCount > 0u) buf = keel::Arc<NkListBuf<T>>::make(o.buf->items.clone());
        else buf = o.buf;
    }
    NkList &operator=(const NkList &o) {
        if (this != &o) {
            if (o.buf && o.buf->borrowPinCount > 0u) buf = keel::Arc<NkListBuf<T>>::make(o.buf->items.clone());
            else buf = o.buf;
        }
        return *this;
    }
    NkList(NkList &&) noexcept = default;
    NkList &operator=(NkList &&) noexcept = default;
    ~NkList() noexcept = default;

    void ensureOwned() {
        if (!buf) buf = keel::Arc<NkListBuf<T>>::make();
        else if (buf.use_count() > 1u) buf = keel::Arc<NkListBuf<T>>::make(buf->items.clone());
    }
    void ensureUnpinned() {
        if (buf && buf->borrowPinCount > 0u)
            nkThrow("nk:pinned_container_mutation", "Cannot structurally mutate list while element borrow is active");
        ensureOwned();
    }
    void detachForBorrow() { ensureOwned(); }
    [[nodiscard]] keel::usize len() const noexcept { return buf ? buf->items.size() : 0u; }
    [[nodiscard]] keel::usize size() const noexcept { return len(); }
    [[nodiscard]] bool isEmpty() const noexcept { return len() == 0u; }
    void push(const T &v) { ensureUnpinned(); buf->items.push_back(nkCloneVal(v)); }
    void push(T &&v) { ensureUnpinned(); buf->items.push_back(keel::move(v)); }
    T pop() {
        ensureUnpinned();
        if (buf->items.empty()) nkThrow("nk:index_out_of_bounds", "pop on empty list");
        T v = keel::move(buf->items.back());
        buf->items.pop_back();
        return v;
    }
    void clear() { ensureUnpinned(); buf->items.clear(); }
    void swapElems(keel::i64 i1, keel::i64 j1) {
        ensureOwned();
        const keel::usize a = checkIdx1Int(i1, len()), b = checkIdx1Int(j1, len());
        if (a != b) keel::swap(buf->items[a], buf->items[b]);
    }
    [[nodiscard]] const T &at1(keel::i64 i1) const {
        if (!buf) nkThrow("nk:index_out_of_bounds", "list index out of bounds");
        return buf->items[checkIdx1Int(i1, buf->items.size())];
    }
    [[nodiscard]] T &at1Mut(keel::i64 i1) {
        ensureOwned();
        return buf->items[checkIdx1Int(i1, buf->items.size())];
    }
    [[nodiscard]] const T &operator[](keel::usize i0) const noexcept { return buf->items[i0]; }
    [[nodiscard]] T &operator[](keel::usize i0) noexcept { return buf->items[i0]; }
    [[nodiscard]] NkList clone() const { return *this; }
    [[nodiscard]] static NkList fromItems(keel::ArrayRef<T> src) {
        NkList out;
        out.buf = keel::Arc<NkListBuf<T>>::make();
        out.buf->items.reserve(src.size());
        for (keel::usize i = 0u; i < src.size(); ++i) out.buf->items.push_back(nkCloneVal(src[i]));
        return out;
    }
    void nk_trace(keel::RcTraceVisitor &v) noexcept {
        if (buf) for (keel::usize i = 0u; i < buf->items.size(); ++i) v.trace_value(buf->items[i]);
    }
    [[nodiscard]] bool operator==(const NkList &o) const noexcept {
        if (len() != o.len()) return false;
        for (keel::usize i = 0u; i < len(); ++i) if (!((*this)[i] == o[i])) return false;
        return true;
    }
    [[nodiscard]] bool operator!=(const NkList &o) const noexcept { return !(*this == o); }
};

template <typename T>
struct NkListPinGuard {
    NkList<T> *l = nullptr;
    explicit NkListPinGuard(NkList<T> &ref) : l(&ref) {
        l->detachForBorrow();
        ++l->buf->borrowPinCount;
    }
    NkListPinGuard(const NkListPinGuard &) = delete;
    NkListPinGuard &operator=(const NkListPinGuard &) = delete;
    ~NkListPinGuard() noexcept {
        if (l && l->buf && l->buf->borrowPinCount > 0u) --l->buf->borrowPinCount;
    }
};

template <typename K, typename V>
struct NkDictBuf {
    keel::HashMap<K, V> map;
    keel::u32 borrowPinCount = 0u;
    NkDictBuf() noexcept = default;
    explicit NkDictBuf(keel::HashMap<K, V> m) noexcept : map(keel::move(m)), borrowPinCount(0u) {}
};

template <typename K, typename V>
struct NkDict {
    keel::Arc<NkDictBuf<K, V>> buf;
    NkDict() = default;
    NkDict(const NkDict &o) {
        if (o.buf && o.buf->borrowPinCount > 0u) buf = keel::Arc<NkDictBuf<K, V>>::make(o.buf->map.clone());
        else buf = o.buf;
    }
    NkDict &operator=(const NkDict &o) {
        if (this != &o) {
            if (o.buf && o.buf->borrowPinCount > 0u) buf = keel::Arc<NkDictBuf<K, V>>::make(o.buf->map.clone());
            else buf = o.buf;
        }
        return *this;
    }
    NkDict(NkDict &&) noexcept = default;
    NkDict &operator=(NkDict &&) noexcept = default;
    ~NkDict() noexcept = default;

    void ensureOwned() {
        if (!buf) buf = keel::Arc<NkDictBuf<K, V>>::make();
        else if (buf.use_count() > 1u) buf = keel::Arc<NkDictBuf<K, V>>::make(buf->map.clone());
    }
    void detachForBorrow() { ensureOwned(); }
    [[nodiscard]] keel::usize len() const noexcept { return buf ? buf->map.size() : 0u; }
    [[nodiscard]] bool isEmpty() const noexcept { return len() == 0u; }
    [[nodiscard]] bool has(const K &k) const noexcept { return buf && buf->map.contains(k); }
    [[nodiscard]] NkDict clone() const { return *this; }
    void set(const K &k, const V &v) {
        if (buf && buf->borrowPinCount > 0u && !buf->map.contains(k))
            nkThrow("nk:pinned_container_mutation", "Cannot insert new dict key while element borrow is active");
        ensureOwned();
        buf->map.put(nkCloneVal(k), nkCloneVal(v));
    }
    [[nodiscard]] V get(const K &k) const {
        if (buf) { if (const V *p = buf->map.get(k)) return nkCloneVal(*p); }
        nkThrow("nk:key_not_found", "Key not found in dict");
    }
    [[nodiscard]] NkOpt<V> tryGet(const K &k) const {
        if (buf) { if (const V *p = buf->map.get(k)) return NkOpt<V>(nkCloneVal(*p)); }
        return keel::kNullOpt;
    }
    [[nodiscard]] V &atMutExisting(const K &k) {
        ensureOwned();
        if (V *p = buf->map.get(k)) return *p;
        nkThrow("nk:key_not_found", "Cannot borrow missing dict key");
    }
    void remove(const K &k) {
        if (buf && buf->borrowPinCount > 0u)
            nkThrow("nk:pinned_container_mutation", "Cannot remove dict key while element borrow is active");
        ensureOwned();
        keel::discard(buf->map.remove(k));
    }
    void clear() {
        if (buf && buf->borrowPinCount > 0u)
            nkThrow("nk:pinned_container_mutation", "Cannot clear dict while element borrow is active");
        ensureOwned();
        buf->map.clear();
    }
    void nk_trace(keel::RcTraceVisitor &v) noexcept {
        if (buf) for (auto &[k, val] : buf->map) { keel::unused(k); v.trace_value(val); }
    }
};

template <typename K, typename V>
struct NkDictPinGuard {
    NkDict<K, V> *d = nullptr;
    explicit NkDictPinGuard(NkDict<K, V> &ref) : d(&ref) {
        d->detachForBorrow();
        ++d->buf->borrowPinCount;
    }
    NkDictPinGuard(const NkDictPinGuard &) = delete;
    NkDictPinGuard &operator=(const NkDictPinGuard &) = delete;
    ~NkDictPinGuard() noexcept {
        if (d && d->buf && d->buf->borrowPinCount > 0u) --d->buf->borrowPinCount;
    }
};

} // namespace numkit::codegen::rt
