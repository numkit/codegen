#pragma once
// numkit/codegen/rt_nk_ffi.hpp
// Pure-keel C-FFI runtime for AOT .nk programs (Arc<DynLib>, typed CPtr, static C-ABI callbacks).

#include <cstdlib> // keel-lint: ignore
#include <keel/dynlib.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/function.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <keel/sync.h>
#include <numkit/codegen/rt_nk_types.hpp>

namespace numkit::codegen::rt {

template <typename T> struct NkCPtr;

struct NkFfiPtr {
    void *raw = nullptr;
    NkFfiPtr() noexcept = default;
    explicit NkFfiPtr(void *p) noexcept : raw(p) {}
    template <typename T>
    NkFfiPtr(const NkCPtr<T> &p) noexcept;
    [[nodiscard]] bool operator==(const NkFfiPtr &o) const noexcept { return raw == o.raw; }
    [[nodiscard]] bool operator!=(const NkFfiPtr &o) const noexcept { return raw != o.raw; }
    operator void *() const noexcept { return raw; }
};

inline constexpr NkFfiPtr kNkFfiNull{};

template <typename T>
struct NkCPtr {
    T *raw = nullptr;
    keel::Arc<Tensor<T>> keepAlive;
    keel::String keepStr;

    NkCPtr() noexcept = default;
    explicit NkCPtr(T *p) noexcept : raw(p) {}
    NkCPtr(const NkFfiPtr &p) noexcept : raw(static_cast<T *>(p.raw)) {}
    NkCPtr(const NkCPtr &o) : raw(o.raw), keepAlive(o.keepAlive), keepStr(o.keepStr.clone()) {}
    NkCPtr &operator=(const NkCPtr &o) {
        if (this != &o) { raw = o.raw; keepAlive = o.keepAlive; keepStr = o.keepStr.clone(); }
        return *this;
    }
    NkCPtr(NkCPtr &&) noexcept = default;
    NkCPtr &operator=(NkCPtr &&) noexcept = default;
    operator T *() const noexcept { return raw; }
    operator const T *() const noexcept { return raw; }
    [[nodiscard]] bool operator==(const NkFfiPtr &o) const noexcept { return static_cast<const void *>(raw) == o.raw; }
    [[nodiscard]] bool operator!=(const NkFfiPtr &o) const noexcept { return !(*this == o); }
    [[nodiscard]] bool operator==(const NkCPtr &o) const noexcept { return raw == o.raw; }
    [[nodiscard]] bool operator!=(const NkCPtr &o) const noexcept { return raw != o.raw; }
};

template <typename T>
inline NkFfiPtr::NkFfiPtr(const NkCPtr<T> &p) noexcept : raw(static_cast<void *>(p.raw)) {}

inline void nkFfiFree(NkFfiPtr p) noexcept {
    if (p.raw) ::free(p.raw); // keel-lint: ignore
}

template <typename T>
[[nodiscard]] inline NkCPtr<T> nkFfiPtr(const Tensor<T> &t) {
    NkCPtr<T> out;
    if (t.storage && t.viewPtr == nullptr) {
        out.raw = const_cast<T *>(t.raw());
        return out;
    }
    auto owned = keel::make_arc<Tensor<T>>();
    owned->dims = t.dims.clone();
    owned->nkRank = t.nkRank;
    owned->storage = keel::make_arc<TensorStorage<T>>();
    const keel::usize n = t.numel();
    owned->storage->data.reserve(n);
    for (keel::usize i = 0u; i < n; ++i) owned->storage->data.push_back(nkCloneVal(t.raw()[i]));
    out.raw = owned->rawMut();
    out.keepAlive = owned;
    return out;
}

template <typename T>
[[nodiscard]] inline NkCPtr<T> nkFfiMutPtr(Tensor<T> &t) {
    t.detachForBorrow();
    NkCPtr<T> out;
    out.raw = t.rawMut();
    return out;
}

[[nodiscard]] inline NkCPtr<keel::u8> nkFfiCStr(const keel::String &s) {
    NkCPtr<keel::u8> out;
    out.keepStr = s.clone();
    out.raw = const_cast<keel::u8 *>(reinterpret_cast<const keel::u8 *>(out.keepStr.c_str()));
    return out;
}

// ── C-ABI Type Conversion Trait (handles fixed-shape mat fields in POD structs) ─
template <typename T>
struct NkFfiCAbiTrait {
    using CType = T;
    static T toC(const T &v) noexcept { return v; }
    static T fromC(const T &v) noexcept { return v; }
};

template <typename T>
    requires requires { typename T::nk_c_abi_type; }
struct NkFfiCAbiTrait<T> {
    using CType = typename T::nk_c_abi_type;
    static CType toC(const T &v) { return v.nk_to_cabi(); }
    static T fromC(const CType &c) { return T::nk_from_cabi(c); }
};

template <> struct NkFfiCAbiTrait<void> { using CType = void; };
template <> struct NkFfiCAbiTrait<NkFfiPtr> {
    using CType = void *;
    static void *toC(const NkFfiPtr &p) noexcept { return p.raw; }
    static NkFfiPtr fromC(void *p) noexcept { return NkFfiPtr(p); }
};
template <typename T> struct NkFfiCAbiTrait<NkCPtr<T>> {
    using CType = T *;
    static T *toC(const NkCPtr<T> &p) noexcept { return p.raw; }
    static NkCPtr<T> fromC(T *p) noexcept { return NkCPtr<T>(p); }
};
template <typename Sig> struct NkFfiCallback;
template <typename R, typename... A> struct NkFfiCAbiTrait<NkFfiCallback<R(A...)>> {
    using CType = typename NkFfiCAbiTrait<R>::CType (*)(typename NkFfiCAbiTrait<A>::CType...);
    static CType toC(const NkFfiCallback<R(A...)> &c) noexcept { return c.raw(); }
};

template <typename T>
using NkFfiCType = typename NkFfiCAbiTrait<T>::CType;

// ── Static C-ABI Callback Trampoline Pool (zero asm, works on Wasm32 too) ───
template <typename Sig>
struct NkCallbackPool;

template <typename R, typename... Args>
struct NkCallbackPool<R(Args...)> {
    static constexpr keel::usize kSlots = 32u;
    struct Slot { bool used = false; keel::Arc<keel::Function<R(Args...)>> fn; };
    static keel::Mutex &mtx() noexcept { static keel::Mutex m; return m; }
    static Slot (&slots())[kSlots] { static Slot s[kSlots]; return s; }

    template <keel::usize I>
    static NkFfiCType<R> thunk(NkFfiCType<Args>... args) {
        keel::Arc<keel::Function<R(Args...)>> f;
        { keel::LockGuard<keel::Mutex> lk(mtx()); if (slots()[I].used) f = slots()[I].fn; }
        if constexpr (keel::IsSame<R, void>) {
            if (f && *f) (*f)(NkFfiCAbiTrait<Args>::fromC(args)...);
        } else {
            return (f && *f) ? NkFfiCAbiTrait<R>::toC((*f)(NkFfiCAbiTrait<Args>::fromC(args)...)) : NkFfiCType<R>{};
        }
    }

    static NkFfiCType<R> (*table(keel::usize i))(NkFfiCType<Args>...) {
        using RawFn = NkFfiCType<R> (*)(NkFfiCType<Args>...);
        static const RawFn kTbl[kSlots] = {
            &thunk<0u>,  &thunk<1u>,  &thunk<2u>,  &thunk<3u>,  &thunk<4u>,  &thunk<5u>,  &thunk<6u>,  &thunk<7u>,
            &thunk<8u>,  &thunk<9u>,  &thunk<10u>, &thunk<11u>, &thunk<12u>, &thunk<13u>, &thunk<14u>, &thunk<15u>,
            &thunk<16u>, &thunk<17u>, &thunk<18u>, &thunk<19u>, &thunk<20u>, &thunk<21u>, &thunk<22u>, &thunk<23u>,
            &thunk<24u>, &thunk<25u>, &thunk<26u>, &thunk<27u>, &thunk<28u>, &thunk<29u>, &thunk<30u>, &thunk<31u>,
        };
        return kTbl[i];
    }
};

template <typename Sig>
struct NkFfiCallback;

template <typename R, typename... Args>
struct NkFfiCallback<R(Args...)> {
    using RawFn = NkFfiCType<R> (*)(NkFfiCType<Args>...);
    struct State {
        keel::usize slot = 0xFFFFFFFFu;
        RawFn fnPtr = nullptr;
        keel::Atomic<bool> closed{false};
        void close() noexcept {
            if (!closed.exchange(true, keel::MemoryOrder::AcqRel) && slot < 32u) {
                keel::LockGuard<keel::Mutex> lk(NkCallbackPool<R(Args...)>::mtx());
                NkCallbackPool<R(Args...)>::slots()[slot].used = false;
                NkCallbackPool<R(Args...)>::slots()[slot].fn.reset();
                slot = 0xFFFFFFFFu;
                fnPtr = nullptr;
            }
        }
        ~State() noexcept { close(); }
    };
    keel::Arc<State> state;

    NkFfiCallback() noexcept = default;
    explicit NkFfiCallback(keel::Function<R(Args...)> cb) : state(keel::make_arc<State>()) {
        auto &pool = NkCallbackPool<R(Args...)>::slots();
        keel::LockGuard<keel::Mutex> lk(NkCallbackPool<R(Args...)>::mtx());
        for (keel::usize i = 0u; i < 32u; ++i) {
            if (!pool[i].used) {
                pool[i].used = true;
                pool[i].fn = keel::make_arc<keel::Function<R(Args...)>>(keel::move(cb));
                state->slot = i;
                state->fnPtr = NkCallbackPool<R(Args...)>::table(i);
                return;
            }
        }
        nkThrow("ffi:callback_pool_full", "Exhausted all 32 AOT ffi.callback slots for this signature");
    }
    void close() noexcept { if (state) state->close(); }
    [[nodiscard]] RawFn raw() const noexcept { return state ? state->fnPtr : nullptr; }
    operator RawFn() const noexcept { return raw(); }
};

// ── Dynamic Library Handle with Arc Keep-Alive ──────────────────────────────
struct NkDynLibState {
    keel::Mutex mtx;
    keel::DynLib lib;
    bool open = false;
    keel::String path;
};

template <typename T> struct NkFfiArgConv { using CType = T; static T toC(const T &v) noexcept { return v; } };
template <> struct NkFfiArgConv<NkFfiPtr> { using CType = void *; static void *toC(const NkFfiPtr &p) noexcept { return p.raw; } };
template <typename T> struct NkFfiArgConv<NkCPtr<T>> { using CType = T *; static T *toC(const NkCPtr<T> &p) noexcept { return p.raw; } };
template <typename R, typename... A> struct NkFfiArgConv<NkFfiCallback<R(A...)>> {
    using CType = R (*)(A...);
    static CType toC(const NkFfiCallback<R(A...)> &c) noexcept { return c.raw(); }
};

template <typename Sig> struct NkFfiBoundFn;

template <typename R, typename... Args>
struct NkFfiBoundFn<R(Args...)> {
    using RawFn = NkFfiCType<R> (*)(NkFfiCType<Args>...);
    keel::Arc<NkDynLibState> lib;
    RawFn fn = nullptr;

    template <typename... CallArgs>
    R operator()(CallArgs &&...args) const {
        if (!fn) nkThrow("ffi:null_symbol", "Cannot call null FFI symbol");
        if constexpr (keel::IsSame<R, void>) {
            fn(NkFfiCAbiTrait<Args>::toC(static_cast<Args>(args))...);
        } else {
            return NkFfiCAbiTrait<R>::fromC(fn(NkFfiCAbiTrait<Args>::toC(static_cast<Args>(args))...));
        }
    }
};

struct NkFfiLib {
    keel::Arc<NkDynLibState> state;

    static NkFfiLib openStatic(const keel::String &rawPath) {
        auto st = keel::make_arc<NkDynLibState>();
        if (auto r = keel::DynLib::open_self(); r.is_ok()) st->lib = keel::move(*r);
        st->open = true; st->path = rawPath.clone();
        return NkFfiLib{keel::move(st)};
    }
    static NkFfiLib open(const keel::String &rawPath) {
        auto st = keel::make_arc<NkDynLibState>();
        if (rawPath.empty() || rawPath == "@self") {
            if (auto r = keel::DynLib::open_self(); r.is_ok()) {
                st->lib = keel::move(*r); st->open = true; st->path = keel::String::from("@self");
                return NkFfiLib{keel::move(st)};
            }
            nkThrow("ffi:open_failed", "Cannot open current process symbol table");
        }
        if (auto r = keel::DynLib::open(rawPath.as_ref()); r.is_ok()) {
            st->lib = keel::move(*r); st->open = true; st->path = rawPath.clone();
            return NkFfiLib{keel::move(st)};
        }
        const keel::StringRef ext = keel::dynlib_extension();
        const keel::StringRef pfx = keel::dynlib_prefix();
        const keel::StringRef dir = keel::path_dirname(rawPath.as_ref());
        const keel::StringRef base = keel::path_basename(rawPath.as_ref());
        keel::Array<keel::String> cands;
        cands.push_back(keel::format("{}{}", rawPath, ext));
        if (!pfx.empty() && !base.starts_with(pfx)) {
            if (dir.empty()) cands.push_back(keel::format("{}{}{}", pfx, base, ext));
            else cands.push_back(keel::format("{}/{}{}{}", dir, pfx, base, ext));
        }
        for (const auto &c : cands) {
            if (auto r = keel::DynLib::open(c.as_ref()); r.is_ok()) {
                st->lib = keel::move(*r); st->open = true; st->path = c.clone();
                return NkFfiLib{keel::move(st)};
            }
        }
        nkThrow("ffi:open_failed", keel::format("Cannot open dynamic library '{}'", rawPath).as_ref());
    }
    void close() noexcept {
        if (!state) return;
        keel::LockGuard<keel::Mutex> lk(state->mtx);
        state->open = false;
    }
    template <typename Sig>
    [[nodiscard]] NkFfiBoundFn<Sig> bindStatic(keel::StringRef sym, void *addr) const {
        if (!state) nkThrow("ffi:lib_closed", "ffi.Lib handle is null");
        {
            keel::LockGuard<keel::Mutex> lk(state->mtx);
            if (!state->open) nkThrow("ffi:lib_closed", "Cannot bind symbol on closed ffi.Lib");
        }
        if (!addr) nkThrow("ffi:symbol_not_found", keel::format("Static symbol '{}' is null", sym).as_ref());
        NkFfiBoundFn<Sig> out;
        out.lib = state;
        out.fn = reinterpret_cast<typename NkFfiBoundFn<Sig>::RawFn>(addr);
        return out;
    }
    template <typename Sig>
    [[nodiscard]] NkFfiBoundFn<Sig> bind(const keel::String &sym) const {
        if (!state) nkThrow("ffi:lib_closed", "ffi.Lib handle is null");
        void *addr = nullptr;
        {
            keel::LockGuard<keel::Mutex> lk(state->mtx);
            if (!state->open) nkThrow("ffi:lib_closed", "Cannot bind symbol on closed ffi.Lib");
            addr = state->lib.symbol_raw(sym.as_ref());
            if (addr == nullptr)
                nkThrow("ffi:symbol_not_found", keel::format("Symbol '{}' not found in '{}'", sym, state->path).as_ref());
        }
        NkFfiBoundFn<Sig> out;
        out.lib = state; // Retains Arc<DynLib> even after lib.close()
        out.fn = reinterpret_cast<typename NkFfiBoundFn<Sig>::RawFn>(addr);
        return out;
    }
};

} // namespace numkit::codegen::rt
