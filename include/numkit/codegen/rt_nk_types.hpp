#pragma once
// numkit/codegen/rt_nk_types.hpp
// Pure-keel runtime value primitives for AOT-compiled .nk programs.

#include <keel/array.h>
#include <keel/core.h>
#include <keel/exception.h>
#include <keel/format.h>
#include <keel/function.h>
#include <keel/hash_map.h>
#include <keel/math.h>
#include <keel/optional.h>
#include <keel/rc.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/codegen/rt_keel.hpp>

namespace numkit::codegen::rt {

struct NkError
#if KEEL_HAS_EXCEPTIONS
    : keel::Exception
#endif
{
    keel::String id;
    keel::String message;
    keel::String file;
    keel::i64 line = 0;
    keel::Array<keel::String> stack;
    bool isCancelSignal = false;

#if KEEL_HAS_EXCEPTIONS
    NkError() : keel::Exception("Error"), id(keel::String::from("nk:error")), message(keel::String::from("Error")) {}
    NkError(keel::StringRef errId, keel::StringRef msg, keel::StringRef f = {}, keel::i64 ln = 0)
        : keel::Exception(msg.data() ? keel::String::from(msg).c_str() : "Error")
        , id(keel::String::from(errId))
        , message(keel::String::from(msg))
        , file(keel::String::from(f))
        , line(ln)
    {}
    NkError(const NkError &o)
        : keel::Exception(o.message.c_str())
        , id(o.id.clone()), message(o.message.clone()), file(o.file.clone())
        , line(o.line), stack(o.stack.clone()), isCancelSignal(o.isCancelSignal)
    {}
    ~NkError() noexcept override = default;
    [[nodiscard]] const char *what() const noexcept override { return message.c_str(); }
#else
    NkError() : id(keel::String::from("nk:error")), message(keel::String::from("Error")) {}
    NkError(keel::StringRef errId, keel::StringRef msg, keel::StringRef f = {}, keel::i64 ln = 0)
        : id(keel::String::from(errId)), message(keel::String::from(msg)), file(keel::String::from(f)), line(ln)
    {}
    NkError(const NkError &o)
        : id(o.id.clone()), message(o.message.clone()), file(o.file.clone())
        , line(o.line), stack(o.stack.clone()), isCancelSignal(o.isCancelSignal)
    {}
    ~NkError() noexcept = default;
    [[nodiscard]] keel::StringRef whatRef() const noexcept { return message.as_ref(); }
#endif
    NkError &operator=(const NkError &o) {
        if (this != &o) {
            id = o.id.clone(); message = o.message.clone(); file = o.file.clone();
            line = o.line; stack = o.stack.clone(); isCancelSignal = o.isCancelSignal;
        }
        return *this;
    }
    NkError(NkError &&) noexcept = default;
    NkError &operator=(NkError &&) noexcept = default;
};

[[noreturn]] inline void nkThrow(keel::StringRef id, keel::StringRef msg,
                                 keel::StringRef file = {}, keel::i64 line = 0) {
#if KEEL_HAS_EXCEPTIONS
    throw NkError(id, msg, file, line);
#else
    keel::unused(file, line);
    keel::eprintln("Error [{}]: {}", id, msg);
#if defined(_MSC_VER)
    __debugbreak();
    for (;;) {}
#else
    __builtin_trap();
#endif
#endif
}

template <typename T>
struct NkRange {
    T start = T{};
    T step = T(1);
    T stop = T{};

    [[nodiscard]] constexpr keel::usize numel() const noexcept {
        if constexpr (keel::IsSame<T, keel::f64> || keel::IsSame<T, keel::f32>) {
            return sliceCount(keel::as<keel::f64>(start), keel::as<keel::f64>(step), keel::as<keel::f64>(stop));
        } else {
            if (step == T{0}) return 0u;
            if (step > T{0}) {
                if (start > stop) return 0u;
                const keel::u64 diff = keel::as<keel::u64>(stop) - keel::as<keel::u64>(start);
                return keel::as<keel::usize>(diff / keel::as<keel::u64>(step)) + 1u;
            }
            if (start < stop) return 0u;
            const keel::u64 diff = keel::as<keel::u64>(start) - keel::as<keel::u64>(stop);
            const keel::u64 ustep = keel::u64{0u} - keel::as<keel::u64>(step);
            return keel::as<keel::usize>(diff / ustep) + 1u;
        }
    }
    [[nodiscard]] constexpr T at0(keel::usize i) const noexcept {
        if constexpr (keel::IsSame<T, keel::f64> || keel::IsSame<T, keel::f32>)
            return start + keel::as<T>(i) * step;
        else return keel::as<T>(keel::as<keel::i64>(start) + keel::as<keel::i64>(i) * keel::as<keel::i64>(step));
    }
    [[nodiscard]] constexpr bool operator==(const NkRange &o) const noexcept {
        return start == o.start && step == o.step && stop == o.stop;
    }
    [[nodiscard]] constexpr bool operator!=(const NkRange &o) const noexcept { return !(*this == o); }
};

template <typename T> using NkOpt = keel::Optional<T>;

template <typename T>
inline bool nkValEq(const T &a, const T &b) noexcept {
    return a == b;
}

template <typename T>
inline bool nkValEq(const Tensor<T> &a, const Tensor<T> &b) noexcept {
    if (a.dims.size() != b.dims.size()) return false;
    for (keel::usize k = 0u; k < a.dims.size(); ++k)
        if (a.dims[k] != b.dims[k]) return false;
    const keel::usize n = a.numel();
    const T *ap = a.raw(), *bp = b.raw();
    for (keel::usize i = 0u; i < n; ++i)
        if (!(ap[i] == bp[i])) return false;
    return true;
}

template <typename T>
[[nodiscard]] inline T nkCloneVal(const T &v) {
    if constexpr (requires { v.clone(); }) return v.clone();
    else return v;
}

template <typename T>
[[nodiscard]] inline T nkUnwrapOr(const NkOpt<T> &opt, const T &fallback) {
    return opt.has_value() ? nkCloneVal(*opt) : nkCloneVal(fallback);
}

template <typename T>
struct NkTensorPinGuard {
    Tensor<T> *t = nullptr;
    explicit NkTensorPinGuard(Tensor<T> &ref) : t(&ref) {
        t->detachForBorrow();
        ++t->storage->borrowPinCount;
    }
    NkTensorPinGuard(const NkTensorPinGuard &) = delete;
    NkTensorPinGuard &operator=(const NkTensorPinGuard &) = delete;
    ~NkTensorPinGuard() noexcept {
        if (t && t->storage && t->storage->borrowPinCount > 0u) --t->storage->borrowPinCount;
    }
};

template <typename T>
struct NkEnumMeta;

inline thread_local keel::u32 g_nkDeferDepth = 0u;
inline thread_local bool g_nkCancelUnwind = false;

struct NkDeferDepthGuard {
    NkDeferDepthGuard() noexcept { ++g_nkDeferDepth; }
    ~NkDeferDepthGuard() noexcept { --g_nkDeferDepth; }
};

struct NkDeferScope {
    keel::Array<keel::Function<void()>> fns;
    void push(keel::Function<void()> fn) { fns.push_back(keel::move(fn)); }
    void runUnwind(NkError &active) noexcept {
        NkDeferDepthGuard dg;
        while (!fns.empty()) {
            auto fn = keel::move(fns.back());
            fns.pop_back();
#if KEEL_HAS_EXCEPTIONS
            try {
                if (fn) fn();
            } catch (NkError &sec) {
                sec.stack.push_back(keel::format("suppressed [{}]: {}", active.id, active.message));
                if (active.isCancelSignal) sec.isCancelSignal = true;
                active = keel::move(sec);
            } catch (const keel::Exception &ke) {
                NkError sec("nk:runtime_error", ke.what());
                sec.stack.push_back(keel::format("suppressed [{}]: {}", active.id, active.message));
                if (active.isCancelSignal) sec.isCancelSignal = true;
                active = keel::move(sec);
            } catch (...) {}
#else
            if (fn) fn();
#endif
        }
    }
    void runNormal() {
#if KEEL_HAS_EXCEPTIONS
        bool hasErr = false;
        NkError active;
        {
            NkDeferDepthGuard dg;
            while (!fns.empty()) {
                auto fn = keel::move(fns.back());
                fns.pop_back();
                try {
                    if (fn) fn();
                } catch (NkError &e) {
                    if (hasErr) {
                        e.stack.push_back(keel::format("suppressed [{}]: {}", active.id, active.message));
                        if (active.isCancelSignal) e.isCancelSignal = true;
                    }
                    active = keel::move(e);
                    hasErr = true;
                } catch (const keel::Exception &ke) {
                    NkError e("nk:runtime_error", ke.what());
                    if (hasErr) {
                        e.stack.push_back(keel::format("suppressed [{}]: {}", active.id, active.message));
                        if (active.isCancelSignal) e.isCancelSignal = true;
                    }
                    active = keel::move(e);
                    hasErr = true;
                }
            }
        }
        if (hasErr) throw active;
#else
        NkDeferDepthGuard dg;
        while (!fns.empty()) {
            auto fn = keel::move(fns.back());
            fns.pop_back();
            if (fn) fn();
        }
#endif
    }
    ~NkDeferScope() noexcept {
        NkDeferDepthGuard dg;
        while (!fns.empty()) {
            auto fn = keel::move(fns.back());
            fns.pop_back();
#if KEEL_HAS_EXCEPTIONS
            try { if (fn) fn(); } catch (...) {}
#else
            if (fn) fn();
#endif
        }
    }
};

} // namespace numkit::codegen::rt

#include <numkit/codegen/rt_nk_containers.hpp>
