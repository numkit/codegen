#pragma once
// numkit/codegen/rt_nk_task.hpp
// Pure-keel concurrency runtime for AOT .nk programs (uses keel::MpmcRing / parallel_for).

#include <keel/atomic.h>
#include <keel/mpmc_ring.h>
#include <keel/smart_ptr.h>
#include <keel/sync.h>
#include <keel/thread.h>
#include <keel/thread_pool.h>
#include <keel/time.h>
#include <numkit/codegen/rt_nk_types.hpp>

namespace numkit::codegen::rt {

using NkUiWakeFn = void (*)(void *) noexcept;

inline keel::Atomic<NkUiWakeFn> g_nkWakeFn{nullptr};
inline keel::Atomic<void *> g_nkWakeCtx{nullptr};

inline void nkSetActiveUiWake(NkUiWakeFn fn, void *ctx) noexcept {
    g_nkWakeCtx.store(ctx, keel::MemoryOrder::Release);
    g_nkWakeFn.store(fn, keel::MemoryOrder::Release);
}

inline void nkWakeUi() noexcept {
    const NkUiWakeFn fn = g_nkWakeFn.load(keel::MemoryOrder::Acquire);
    if (fn) fn(g_nkWakeCtx.load(keel::MemoryOrder::Acquire));
}

inline thread_local keel::Atomic<bool> *g_nkTaskCancelFlag = nullptr;

[[nodiscard]] inline bool nkTaskIsCancelled() noexcept {
    return g_nkTaskCancelFlag != nullptr && g_nkTaskCancelFlag->load(keel::MemoryOrder::Acquire);
}

inline void nkTaskCheckCancel() {
    if (nkTaskIsCancelled()) {
        NkError e("task:cancelled", "Task was cancelled");
        e.isCancelSignal = true;
#if KEEL_HAS_EXCEPTIONS
        throw e;
#else
        nkThrow(e.id.as_ref(), e.message.as_ref());
#endif
    }
}

[[nodiscard]] inline bool nkShouldPierceCatch(const NkError &e) noexcept {
    return g_nkDeferDepth == 0u && e.isCancelSignal && nkTaskIsCancelled();
}

struct NkCancelGuard {
    keel::Atomic<bool> *prev = nullptr;
    explicit NkCancelGuard(keel::Atomic<bool> *f) noexcept : prev(g_nkTaskCancelFlag) { g_nkTaskCancelFlag = f; }
    ~NkCancelGuard() noexcept { g_nkTaskCancelFlag = prev; }
};

inline void nkTaskSleep(keel::f64 seconds) {
    if (keel::is_nan(seconds) || seconds < 0.0) nkThrow("task:invalid_timeout", "task.sleep seconds must be >= 0");
    keel::u64 rem = (seconds >= 1.0e9) ? 1000000000000000000ULL : keel::as<keel::u64>(seconds * 1.0e9);
    while (rem > 0u) { nkTaskCheckCancel(); const keel::u64 s = rem < 10000000ULL ? rem : 10000000ULL; keel::sleep_ns(s); rem -= s; }
}
template <typename T> [[nodiscard]] T nkDetachForSend(const T &v);
template <typename T> [[nodiscard]] inline Tensor<T> nkDetachForSend(const Tensor<T> &t) {
    if (t.viewPtr == nullptr && (!t.storage || t.storage->borrowPinCount == 0u)) return t;
    Tensor<T> out; const keel::usize n = t.numel();
    out.dims = t.dims.clone(); out.nkRank = t.nkRank;
    out.storage = keel::make_arc<TensorStorage<T>>();
    out.storage->data.reserve(n);
    for (keel::usize i = 0u; i < n; ++i) out.storage->data.push_back(nkDetachForSend(t.raw()[i]));
    return out;
}
template <typename T> [[nodiscard]] inline NkList<T> nkDetachForSend(const NkList<T> &lst) {
    if (!lst.storage || lst.storage->borrowPinCount == 0u) return lst;
    NkList<T> out; out.storage->items.reserve(lst.storage->items.size());
    for (const auto &el : lst.storage->items) out.storage->items.push_back(nkDetachForSend(el));
    return out;
}
template <typename K, typename V> [[nodiscard]] inline NkDict<K, V> nkDetachForSend(const NkDict<K, V> &d) {
    if (!d.storage || d.storage->borrowPinCount == 0u) return d;
    NkDict<K, V> out;
    for (const auto &en : d.storage->entries) if (en.alive) out.set(nkDetachForSend(en.key), nkDetachForSend(en.val));
    return out;
}
template <typename T> [[nodiscard]] inline NkOpt<T> nkDetachForSend(const NkOpt<T> &o) {
    return o.has_value() ? NkOpt<T>(nkDetachForSend(*o)) : NkOpt<T>{};
}
template <typename T> [[nodiscard]] inline T nkDetachForSend(const T &v) {
    if constexpr (requires { v.nk_detach_send(); }) return v.nk_detach_send();
    else return nkCloneVal(v);
}

// ── Lock-free MPMC Channel ──────────────────────────────────────────────────
template <typename T>
struct NkChannelState {
    keel::i64 capacity = 0;
    keel::MpmcRing<T> ring;
    keel::Atomic<bool> closed{false};
    keel::Atomic<keel::u32> waitSend{0u}, waitRecv{0u};
    keel::Mutex mtx;
    keel::CondVar notEmpty, notFull, rdvDone;
    bool hasRdv = false, rdvTaken = false;
    T rdvVal{};
    keel::u32 rdvRecv = 0u, rdvSend = 0u;

    explicit NkChannelState(keel::i64 cap) : capacity(cap) {
        if (cap < 0) nkThrow("task:invalid_capacity", "task.Channel capacity must be >= 0");
        if (cap > 0) ring = keel::MpmcRing<T>(keel::as<keel::usize>(cap), keel::default_allocator());
    }
    [[nodiscard]] bool isClosed() const noexcept { return closed.load(keel::MemoryOrder::Acquire); }
    static keel::u64 toMs(keel::f64 sec) {
        if (keel::is_nan(sec) || sec < 0.0) nkThrow("task:invalid_timeout", "channel timeout must be >= 0");
        if (sec <= 0.0) return 0u;
        if (keel::is_inf(sec) || sec >= 1.0e9) return 0xFFFFFFFFULL;
        const keel::f64 ms = sec * 1000.0;
        return ms < 1.0 ? 1u : keel::as<keel::u64>(ms);
    }
    void notifyRecv() { if (waitRecv.load(keel::MemoryOrder::Acquire) > 0u) { keel::LockGuard<keel::Mutex> lk(mtx); notEmpty.notify_one(); } }
    void notifySend() { if (waitSend.load(keel::MemoryOrder::Acquire) > 0u) { keel::LockGuard<keel::Mutex> lk(mtx); notFull.notify_one(); } }
    void send(const T &val) {
        T msg = nkDetachForSend(val);
        if (capacity == 0) {
            keel::UniqueLock<keel::Mutex> lk(mtx);
            for (;;) {
                if (isClosed()) nkThrow("task:channel_closed", "Cannot send on closed channel");
                if (!hasRdv) {
                    rdvVal = keel::move(msg); hasRdv = true; rdvTaken = false;
                    if (rdvRecv > 0u) notEmpty.notify_one();
                    nkWakeUi();
                    while (!rdvTaken && !isClosed()) rdvDone.wait(lk);
                    if (rdvTaken) return;
                    hasRdv = false; nkThrow("task:channel_closed", "Cannot send on closed channel");
                }
                ++rdvSend; notFull.wait(lk); --rdvSend;
            }
        }
        if (isClosed()) nkThrow("task:channel_closed", "Cannot send on closed channel");
        if (ring.try_push(keel::move(msg))) { notifyRecv(); nkWakeUi(); return; }
        keel::UniqueLock<keel::Mutex> lk(mtx);
        waitSend.fetch_add(1u, keel::MemoryOrder::AcqRel);
        for (;;) {
            if (isClosed()) { waitSend.fetch_sub(1u, keel::MemoryOrder::AcqRel); nkThrow("task:channel_closed", "Channel closed"); }
            if (ring.try_push(nkCloneVal(msg))) { waitSend.fetch_sub(1u, keel::MemoryOrder::AcqRel); notEmpty.notify_one(); nkWakeUi(); return; }
            notFull.wait(lk);
        }
    }
    bool trySend(const T &val) {
        if (isClosed()) return false;
        T msg = nkDetachForSend(val);
        if (capacity == 0) {
            keel::LockGuard<keel::Mutex> lk(mtx);
            if (isClosed() || hasRdv || rdvRecv == 0u) return false;
            rdvVal = keel::move(msg); hasRdv = true; rdvTaken = false;
            notEmpty.notify_one(); nkWakeUi(); return true;
        }
        if (!ring.try_push(keel::move(msg))) return false;
        notifyRecv(); nkWakeUi(); return true;
    }
    bool sendTimeout(const T &val, keel::f64 sec) {
        const keel::u64 ms = toMs(sec);
        if (isClosed()) return false;
        if (trySend(val)) return true;
        const keel::u64 deadline = keel::monotonic_ns() + ms * 1000000ULL;
        T msg = nkDetachForSend(val);
        keel::UniqueLock<keel::Mutex> lk(mtx);
        if (capacity == 0) {
            for (;;) {
                if (isClosed()) return false;
                if (!hasRdv) {
                    rdvVal = keel::move(msg); hasRdv = true; rdvTaken = false;
                    if (rdvRecv > 0u) notEmpty.notify_one();
                    nkWakeUi();
                    while (!rdvTaken && !isClosed()) {
                        const keel::u64 now = keel::monotonic_ns();
                        if (now >= deadline) { hasRdv = false; return false; }
                        keel::discard(rdvDone.wait_for_ms(lk, (deadline - now) / 1000000ULL + 1ULL));
                    }
                    return rdvTaken;
                }
                const keel::u64 now = keel::monotonic_ns();
                if (now >= deadline) return false;
                ++rdvSend; keel::discard(notFull.wait_for_ms(lk, (deadline - now) / 1000000ULL + 1ULL)); --rdvSend;
            }
        }
        waitSend.fetch_add(1u, keel::MemoryOrder::AcqRel);
        for (;;) {
            if (isClosed()) { waitSend.fetch_sub(1u, keel::MemoryOrder::AcqRel); return false; }
            if (ring.try_push(nkCloneVal(msg))) { waitSend.fetch_sub(1u, keel::MemoryOrder::AcqRel); notEmpty.notify_one(); nkWakeUi(); return true; }
            const keel::u64 now = keel::monotonic_ns();
            if (now >= deadline) { waitSend.fetch_sub(1u, keel::MemoryOrder::AcqRel); return false; }
            keel::discard(notFull.wait_for_ms(lk, (deadline - now) / 1000000ULL + 1ULL));
        }
    }
    NkOpt<T> takeRdv() {
        T out = keel::move(rdvVal); hasRdv = false; rdvTaken = true;
        rdvDone.notify_all(); if (rdvSend > 0u) notFull.notify_one();
        return NkOpt<T>(keel::move(out));
    }
    NkOpt<T> recv() {
        if (capacity == 0) {
            keel::UniqueLock<keel::Mutex> lk(mtx);
            for (;;) { if (hasRdv) return takeRdv(); if (isClosed()) return NkOpt<T>{}; ++rdvRecv; notEmpty.wait(lk); --rdvRecv; }
        }
        T out{};
        if (ring.try_pop(out)) { notifySend(); return NkOpt<T>(keel::move(out)); }
        keel::UniqueLock<keel::Mutex> lk(mtx);
        waitRecv.fetch_add(1u, keel::MemoryOrder::AcqRel);
        for (;;) {
            if (ring.try_pop(out)) { waitRecv.fetch_sub(1u, keel::MemoryOrder::AcqRel); notFull.notify_one(); return NkOpt<T>(keel::move(out)); }
            if (isClosed()) { waitRecv.fetch_sub(1u, keel::MemoryOrder::AcqRel); return NkOpt<T>{}; }
            notEmpty.wait(lk);
        }
    }
    NkOpt<T> tryRecv() {
        if (capacity == 0) { keel::LockGuard<keel::Mutex> lk(mtx); return hasRdv ? takeRdv() : NkOpt<T>{}; }
        T out{};
        if (!ring.try_pop(out)) return NkOpt<T>{};
        notifySend(); return NkOpt<T>(keel::move(out));
    }
    NkOpt<T> recvTimeout(keel::f64 sec) {
        const keel::u64 ms = toMs(sec);
        if (auto fast = tryRecv(); fast.has_value()) return fast;
        if (isClosed()) return NkOpt<T>{};
        const keel::u64 deadline = keel::monotonic_ns() + ms * 1000000ULL;
        keel::UniqueLock<keel::Mutex> lk(mtx);
        if (capacity == 0) {
            for (;;) {
                if (hasRdv) return takeRdv();
                if (isClosed()) return NkOpt<T>{};
                const keel::u64 now = keel::monotonic_ns();
                if (now >= deadline) return NkOpt<T>{};
                ++rdvRecv; keel::discard(notEmpty.wait_for_ms(lk, (deadline - now) / 1000000ULL + 1ULL)); --rdvRecv;
            }
        }
        T out{};
        waitRecv.fetch_add(1u, keel::MemoryOrder::AcqRel);
        for (;;) {
            if (ring.try_pop(out)) { waitRecv.fetch_sub(1u, keel::MemoryOrder::AcqRel); notFull.notify_one(); return NkOpt<T>(keel::move(out)); }
            if (isClosed()) { waitRecv.fetch_sub(1u, keel::MemoryOrder::AcqRel); return NkOpt<T>{}; }
            const keel::u64 now = keel::monotonic_ns();
            if (now >= deadline) { waitRecv.fetch_sub(1u, keel::MemoryOrder::AcqRel); return NkOpt<T>{}; }
            keel::discard(notEmpty.wait_for_ms(lk, (deadline - now) / 1000000ULL + 1ULL));
        }
    }
    void close() noexcept {
        keel::LockGuard<keel::Mutex> lk(mtx);
        closed.store(true, keel::MemoryOrder::Release);
        notEmpty.notify_all(); notFull.notify_all(); rdvDone.notify_all(); nkWakeUi();
    }
};

template <typename T>
struct NkChannel {
    keel::Arc<NkChannelState<T>> state;
    NkChannel() noexcept = default;
    explicit NkChannel(keel::i64 cap) : state(keel::make_arc<NkChannelState<T>>(cap)) {}
    void send(const T &v) { state->send(v); }
    bool trySend(const T &v) { return state->trySend(v); }
    bool sendTimeout(const T &v, keel::f64 sec) { return state->sendTimeout(v, sec); }
    NkOpt<T> recv() { return state->recv(); }
    NkOpt<T> tryRecv() { return state->tryRecv(); }
    NkOpt<T> recvTimeout(keel::f64 sec) { return state->recvTimeout(sec); }
    void close() noexcept { if (state) state->close(); }
    [[nodiscard]] bool isClosed() const noexcept { return state && state->isClosed(); }
};
template <typename T> struct NkMutexState {
    keel::Mutex mtx;
    T value;
    explicit NkMutexState(const T &v) : value(nkDetachForSend(v)) {}
};
template <typename T> struct NkMutex {
    keel::Arc<NkMutexState<T>> state;
    NkMutex() noexcept = default;
    explicit NkMutex(const T &init) : state(keel::make_arc<NkMutexState<T>>(init)) {}
    template <typename Fn> decltype(auto) withLock(Fn &&fn) {
        keel::LockGuard<keel::Mutex> lk(state->mtx);
        return fn(state->value);
    }
};
} // namespace numkit::codegen::rt
#include <numkit/codegen/rt_nk_task_spawn.hpp>
