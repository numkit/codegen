// numkit_codegen_rt.cpp — implementation of the Value-ABI bridge (see the
// header + DESIGN.md §6a). nk (Value + a private StandardEngine) lives
// entirely behind the opaque C ABI; nothing leaks to the generated code.

#include "numkit_codegen_rt.h"

#include "numkit_plugin.h"
#include "numkit_plugin_host.hpp"

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/dynlib.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/linalg/blas3.h>
#include <keel/memory.h>
#include <keel/radix_sort.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/string.h>
#include <keel/thread_pool.h>
#include <numkit/bundle/standard_engine.hpp>
#include <numkit/value/error.hpp>
#include <numkit/engine/engine.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/cell_ops.hpp>

#include <atomic>
#include <complex>
#include <cstdio>
#include <exception>
#include <limits>
#include <utility>

static_assert(NUMKIT_DTYPE_EMPTY   == static_cast<int>(numkit::ValueType::EMPTY));
static_assert(NUMKIT_DTYPE_DOUBLE  == static_cast<int>(numkit::ValueType::DOUBLE));
static_assert(NUMKIT_DTYPE_COMPLEX == static_cast<int>(numkit::ValueType::COMPLEX));
static_assert(sizeof(keel::c32) == 8 && sizeof(std::complex<float>) == 8);

namespace {

using numkit::Value;

thread_local numkit::Engine *tl_active_engine = nullptr;
thread_local keel::Function<bool(keel::StringRef, numkit::codegen::rt_host::PluginFnPtr)>
    *tl_register_sink = nullptr;

struct ActiveEngineScope {
    numkit::Engine *prev;
    explicit ActiveEngineScope(numkit::Engine *cur) noexcept : prev(tl_active_engine)
    {
        tl_active_engine = cur;
    }
    ~ActiveEngineScope() noexcept { tl_active_engine = prev; }
};

// The encapsulated default engine — it carries the builtin registry. A
// function-local static (built on first use), NOT a global the generated
// code can see.
numkit::StandardEngine &engine()
{
    static numkit::StandardEngine e;
    return e;
}

numkit::Engine &activeEngine()
{
    return tl_active_engine ? *tl_active_engine : static_cast<numkit::Engine &>(engine());
}

keel::Allocator *activeAllocator() noexcept
{
    return tl_active_engine ? tl_active_engine->allocator() : nullptr;
}

// Function handle for `name` (`@name`), cached. Resolves builtins and
// path functions exactly as the interpreter would.
const Value &handleFor(keel::StringRef name)
{
    static keel::HashMap<keel::String, Value> cache;
    if (const Value *v = cache.get(name)) return *v;
    // suppressTopLevelDisplay = true: don't print `ans = @name`.
    const keel::String expr = keel::format("@{}", name);
    return *cache.try_insert(keel::String::from(name), engine().eval(expr, true)).value;
}

Value *unwrap(numkit_val v) { return reinterpret_cast<Value *>(v); }
numkit_val  wrap(Value *v) { return reinterpret_cast<numkit_val>(v); }

// Live-handle balance counter. EVERY owned handle is created via make() and
// freed via destroy(), so `liveHandles` is the number of outstanding numkit_val
// the runtime has handed out. A test snapshots it around a sequence and
// asserts it returns to baseline — leak-freedom of the bridge's own handle
// lifecycle, proven portably (MSVC's ASan has no LeakSanitizer). The inc/dec
// is on the boundary, never a hot loop.
std::atomic<long long> &liveHandles()
{
    static std::atomic<long long> n{0};
    return n;
}
numkit_val make(Value v)
{
    numkit_val h = wrap(new Value(std::move(v)));
    liveHandles().fetch_add(1, std::memory_order_relaxed);
    return h;
}
void destroy(numkit_val v)
{
    if (!v) return;  // a null handle was never a live allocation
    liveHandles().fetch_sub(1, std::memory_order_relaxed);
    delete unwrap(v);
}

void setError(numkit_error *err, const char *msg)
{
    if (!err) return;
    err->code = 1;
    std::snprintf(err->message, sizeof(err->message), "%s", msg ? msg : "error");
}

} // namespace

// Every entry is try/catch-guarded: a C++ exception (a MATLAB error, a bad
// argument, bad_alloc) is NEVER allowed to cross the extern "C" frame
// (that is UB). numkit_call reports it via numkit_error; the infallible-in-correct-
// use entries return a safe default.
extern "C" {

numkit_val numkit_box_scalar(double v)
{
    try {
        return make(Value::scalar(v));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_array(const double *p, size_t len)
{
    if (!p && len != 0) return nullptr;  // a null read is UB, not a throw
    try {
        Value   m = Value::matrix(1, len, numkit::ValueType::DOUBLE, nullptr);
        double *d = m.dataMut<keel::f64>();
        for (size_t i = 0; i < len; ++i) d[i] = p[i];
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_string(const char *s)
{
    if (!s) return nullptr;
    try {
        size_t len = 0;
        while (s[len]) ++len;
        Value m = Value::matrix(1, len, numkit::ValueType::CHAR, nullptr);
        char *d = m.dataMut<char>();  // one byte per code unit (Latin1/ASCII)
        for (size_t i = 0; i < len; ++i) d[i] = s[i];
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_cell(const numkit_val *elems, size_t n)
{
    if (!elems && n != 0) return nullptr;
    try {
        Value c = numkit::cells::create(1, n, nullptr);  // a 1 x n cell row
        for (size_t i = 0; i < n; ++i) {
            const Value *ev = unwrap(elems[i]);
            if (!ev) return nullptr;       // a null element handle is UB to deref
            numkit::cells::atMut(c, i)     = *ev;         // deep-copy the element content in
        }
        return make(std::move(c));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_cell_2d(const numkit_val *elems, size_t rows, size_t cols)
{
    if (!elems && rows * cols != 0) return nullptr;
    try {
        Value c = numkit::cells::create(rows, cols, nullptr);
        // elems are ROW-MAJOR (source order); the cell is column-major. Place each
        // at sub2ind(r,c), exactly as the interpreter's execCellLiteral does.
        for (size_t r = 0; r < rows; ++r)
            for (size_t cc = 0; cc < cols; ++cc) {
                const Value *ev = unwrap(elems[r * cols + cc]);
                if (!ev) return nullptr;
                numkit::cells::atMut(c, c.dims().sub2ind(r, cc)) = *ev;  // deep-copy in (transposed)
            }
        return make(std::move(c));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_complex_array(const double *p, size_t len)
{
    if (!p && len != 0) return nullptr;  // p: interleaved re,im (2*len doubles)
    try {
        Value      m = numkit::createComplexMatrix(1, len, nullptr);
        keel::c64 *d = m.dataMut<keel::c64>();
        for (size_t i = 0; i < len; ++i) d[i] = keel::c64(p[2 * i], p[2 * i + 1]);
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_matrix(const double *p, size_t rows, size_t cols)
{
    const size_t n = rows * cols;
    if (!p && n != 0) return nullptr;  // a null read is UB, not a throw
    try {
        Value   m = Value::matrix(rows, cols, numkit::ValueType::DOUBLE, nullptr);
        double *d = m.dataMut<keel::f64>();
        for (size_t i = 0; i < n; ++i) d[i] = p[i];  // column-major, copied
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_array_nd(const double *p, const size_t *dims, int nd)
{
    if (nd < 0 || (!dims && nd != 0)) return nullptr;
    try {
        Value        m = Value::matrixND(dims, nd, numkit::ValueType::DOUBLE, nullptr);
        const size_t n = m.numel();
        if (!p && n != 0) return nullptr;
        double *d = m.dataMut<keel::f64>();
        for (size_t i = 0; i < n; ++i) d[i] = p[i];  // column-major, copied
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_complex_matrix(const double *p, size_t rows, size_t cols)
{
    const size_t n = rows * cols;
    if (!p && n != 0) return nullptr;  // p: interleaved re,im (2*n doubles, column-major)
    try {
        Value      m = numkit::createComplexMatrix(rows, cols, nullptr);
        keel::c64 *d = m.dataMut<keel::c64>();
        for (size_t i = 0; i < n; ++i) d[i] = keel::c64(p[2 * i], p[2 * i + 1]);
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_complex_array_nd(const double *p, const size_t *dims, int nd)
{
    if (nd < 0 || (!dims && nd != 0)) return nullptr;
    try {
        Value        m = Value::matrixND(dims, nd, numkit::ValueType::COMPLEX, nullptr);
        const size_t n = m.numel();
        if (!p && n != 0) return nullptr;
        keel::c64 *d = m.dataMut<keel::c64>();
        for (size_t i = 0; i < n; ++i) d[i] = keel::c64(p[2 * i], p[2 * i + 1]);
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_single_complex_array(const float *p, size_t len)
{
    if (!p && len != 0) return nullptr;
    try {
        const size_t dims[2] = {1, len};
        Value        m       = Value::matrixND(dims, 2, numkit::ValueType::COMPLEX_SINGLE, nullptr);
        keel::c32   *d       = m.dataMut<keel::c32>();
        for (size_t i = 0; i < len; ++i)
            d[i] = keel::c32(p[2 * i], p[2 * i + 1]);
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_single_complex_matrix(const float *p, size_t rows, size_t cols)
{
    const size_t n = rows * cols;
    if (!p && n != 0) return nullptr;
    try {
        const size_t dims[2] = {rows, cols};
        Value        m       = Value::matrixND(dims, 2, numkit::ValueType::COMPLEX_SINGLE, nullptr);
        keel::c32   *d       = m.dataMut<keel::c32>();
        for (size_t i = 0; i < n; ++i)
            d[i] = keel::c32(p[2 * i], p[2 * i + 1]);
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_box_single_complex_array_nd(const float *p, const size_t *dims, int nd)
{
    if (nd < 0 || (!dims && nd != 0)) return nullptr;
    try {
        Value        m = Value::matrixND(dims, nd, numkit::ValueType::COMPLEX_SINGLE, nullptr);
        const size_t n = m.numel();
        if (!p && n != 0) return nullptr;
        keel::c32 *d = m.dataMut<keel::c32>();
        for (size_t i = 0; i < n; ++i)
            d[i] = keel::c32(p[2 * i], p[2 * i + 1]);
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_eval(const char *code, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    if (!code) { setError(err, "null code"); return nullptr; }
    try {
        // suppressTopLevelDisplay = true: an embedder wants the value back,
        // not `ans = ...` printed to the engine's output sink.
        return make(engine().eval(code, true));
    } catch (const std::exception &e) {
        setError(err, e.what());
        return nullptr;
    } catch (...) {
        setError(err, "unknown nk error");
        return nullptr;
    }
}

numkit_val numkit_call(const char *name, const numkit_val *args, size_t nargs,
               size_t nargout, numkit_val *extra_outs, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        if (nargs != 0 && !args) throw numkit::Error("numkit_call: null args");
        keel::Array<Value> a;
        a.reserve(nargs);
        for (size_t i = 0; i < nargs; ++i) {
            const Value *av = unwrap(args[i]);  // a null handle is UB to deref
            if (!av) throw numkit::Error("numkit_call: null argument handle");
            a.push_back(*av);
        }

        keel::Array<Value> outs =
            tl_active_engine
                ? tl_active_engine->callFunctionHandleMulti(
                      numkit::fn_handle::create(name, activeAllocator()), a.as_ref(), nargout)
                : engine().callFunctionHandleMulti(handleFor(name), a.as_ref(), nargout);
        if (nargout == 0)
            return nullptr;

        for (size_t k = 1; k < nargout && extra_outs; ++k)
            extra_outs[k - 1] = make(k < outs.size() ? std::move(outs[k]) : Value());
        return make(outs.empty() ? Value() : std::move(outs[0]));
    } catch (const std::exception &e) {
        setError(err, e.what());
        return nullptr;
    } catch (...) {
        setError(err, "unknown nk error");
        return nullptr;
    }
}

numkit_val numkit_binop(const char *op, numkit_val a, numkit_val b, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        if (!op) throw numkit::Error("numkit_binop: null op");
        const Value *av = unwrap(a);
        const Value *bv = unwrap(b);
        if (!av || !bv) throw numkit::Error("numkit_binop: null operand handle");
        return make(activeEngine().applyBinaryOp(op, *av, *bv));
    } catch (const std::exception &e) {
        setError(err, e.what());
        return nullptr;
    } catch (...) {
        setError(err, "unknown nk error");
        return nullptr;
    }
}

numkit_val numkit_unop(const char *op, numkit_val a, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        if (!op) throw numkit::Error("numkit_unop: null op");
        const Value *av = unwrap(a);
        if (!av) throw numkit::Error("numkit_unop: null operand handle");
        return make(activeEngine().applyUnaryOp(op, *av));
    } catch (const std::exception &e) {
        setError(err, e.what());
        return nullptr;
    } catch (...) {
        setError(err, "unknown nk error");
        return nullptr;
    }
}

int numkit_truth(numkit_val v, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        const Value *val = unwrap(v);
        if (!val) throw numkit::Error("numkit_truth: null handle");
        return val->toBool() ? 1 : 0;
    } catch (const std::exception &e) {
        setError(err, e.what());
        return 0;
    } catch (...) {
        setError(err, "unknown nk error");
        return 0;
    }
}

numkit_val numkit_index(numkit_val a, const numkit_val *subs, size_t nsubs, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        const Value *av = unwrap(a);
        if (!av) throw numkit::Error("numkit_index: null handle");
        keel::Array<Value> args;
        args.reserve(nsubs);
        for (size_t i = 0; i < nsubs; ++i) {
            const Value *sv = subs ? unwrap(subs[i]) : nullptr;
            if (!sv) throw numkit::Error("numkit_index: null subscript handle");
            args.push_back(*sv);
        }
        const keel::ArrayRef<Value> argSpan = args.as_ref();

        // `value(subs)` is index/call-AMBIGUOUS — resolve exactly as the
        // interpreter (VM::execCallIndirect), so a Dynamic value behaves
        // identically whatever it turns out to be at runtime.
        // 1. function handle -> CALL (captures resolved inside).
        if (av->isFuncHandle()) {
            keel::Array<Value> outs = activeEngine().callFunctionHandleMulti(*av, argSpan, 1);
            return make(outs.empty() ? Value() : std::move(outs[0]));
        }
        // 2. object -> custom subsref overload, else builtin object-array indexing.
        if (av->isObject()) {
            Value self = *av, out;
            if (activeEngine().tryObjectSubsref(self, argSpan, 1, out, nullptr))
                return make(std::move(out));
            if (nsubs != 1)
                throw numkit::Error("numkit_index: multi-subscript object indexing not supported (v1)");
            const keel::Array<keel::usize> ids = resolveIndices(args[0], numkit::objects::count(*av));
            return make(numkit::objects::subArray(*av, ids, nullptr));
        }
        // 3. array / numeric -> indexing. resolveIndices is the interpreter's
        //    own 1-based->0-based, bounds-checked resolution (scalar / vector /
        //    logical / colon).
        if (nsubs == 1) {
            // 1-D linear (a vector subscript yields a sub-array).
            const keel::Array<keel::usize> ids = resolveIndices(args[0], av->numel());
            return make(indexGet(*av, ids.data(), ids.size()));
        }
        // Multi-subscript A(i,j[,k…]) — resolve each subscript against its own
        // dim and read via indexGetND (which delegates to the 2-D/3-D fast
        // paths), exactly like the interpreter. v1: the subscript count must
        // match the array's rank (no MATLAB trailing-singleton / dim-collapse),
        // else refuse — never miscompile.
        const auto &dd = av->dims();
        if (static_cast<int>(nsubs) != dd.ndim())
            throw numkit::Error(
                "numkit_index: multi-subscript count must match array rank (v1)");
        keel::Array<keel::Array<keel::usize>> lists;
        lists.reserve(nsubs);
        keel::Array<const keel::usize *>      ptrs(nsubs);
        keel::Array<keel::usize>              counts(nsubs);
        for (keel::usize k = 0; k < nsubs; ++k) {
            lists.push_back(resolveIndices(args[k], dd.dim(static_cast<int>(k))));
            ptrs[k]   = lists.back().data();
            counts[k] = lists.back().size();
        }
        return make(indexGetND(*av, ptrs.data(), counts.data(), static_cast<int>(nsubs), nullptr));
    } catch (const std::exception &e) {
        setError(err, e.what());
        return nullptr;
    } catch (...) {
        setError(err, "unknown nk error");
        return nullptr;
    }
}

numkit_val numkit_cell_get(numkit_val c, double idx1, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        const Value *cv = unwrap(c);
        if (!cv) throw numkit::Error("numkit_cell_get: null handle");
        if (!cv->isCell())
            throw numkit::Error("Cell indexing {}-operator requires a cell array");
        // checkedScalarIndex is the interpreter's own 1-based->0-based + integer
        // check (execCellIndex uses it); add an explicit upper bound (cellAt does
        // not) so an out-of-range index is a clean error, never UB.
        const size_t i0 = numkit::checkedScalarIndex(idx1);
        if (i0 >= cv->numel())
            throw numkit::Error("cell content index out of range");
        return make(numkit::cells::at(*cv, i0));  // content extraction (a copy of the element)
    } catch (const std::exception &e) {
        setError(err, e.what());
        return nullptr;
    } catch (...) {
        setError(err, "unknown nk error");
        return nullptr;
    }
}

numkit_val numkit_cell_get_2d(numkit_val c, double i1, double j1, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        const Value *cv = unwrap(c);
        if (!cv) throw numkit::Error("numkit_cell_get_2d: null handle");
        if (!cv->isCell())
            throw numkit::Error("Cell indexing {}-operator requires a cell array");
        // Mirror execCellIndex nidx==2: checkedScalarIndex per subscript, then
        // sub2indChecked (the bounds-checked column-major (r,c)->linear map).
        const size_t r  = numkit::checkedScalarIndex(i1);
        const size_t cc = numkit::checkedScalarIndex(j1);
        return make(numkit::cells::at(*cv, cv->dims().sub2indChecked(r, cc)));  // content (a copy)
    } catch (const std::exception &e) {
        setError(err, e.what());
        return nullptr;
    } catch (...) {
        setError(err, "unknown nk error");
        return nullptr;
    }
}

void numkit_cell_set(numkit_val c, double idx1, numkit_val v, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        Value       *cv = unwrap(c);
        const Value *vv = unwrap(v);
        if (!cv || !vv) throw numkit::Error("numkit_cell_set: null handle");
        // Mirror the interpreter's resolveCellSlot: coerce an empty/unset slot to
        // a cell, then grow to fit the (0-based) subscript and write the content.
        if (cv->isEmpty()) *cv = numkit::cells::create(0, 0);
        if (!cv->isCell())
            throw numkit::Error("Cell contents indexing on a non-cell value");
        const size_t coords[1] = {numkit::checkedScalarIndex(idx1)};  // 1-based -> 0-based + int chk
        const size_t linear    = numkit::cells::growTo(*cv, coords, 1, nullptr);
        numkit::cells::atMut(*cv, linear)     = *vv;  // deep-copy the content in
    } catch (const std::exception &e) {
        setError(err, e.what());
    } catch (...) {
        setError(err, "unknown nk error");
    }
}

void numkit_cell_set_2d(numkit_val c, double i1, double j1, numkit_val v, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        Value       *cv = unwrap(c);
        const Value *vv = unwrap(v);
        if (!cv || !vv) throw numkit::Error("numkit_cell_set_2d: null handle");
        if (cv->isEmpty()) *cv = numkit::cells::create(0, 0);
        if (!cv->isCell())
            throw numkit::Error("Cell contents indexing on a non-cell value");
        // Mirror resolveCellSlot nidx==2: grow to fit the 0-based (row, col).
        const size_t coords[2] = {numkit::checkedScalarIndex(i1), numkit::checkedScalarIndex(j1)};
        const size_t linear    = numkit::cells::growTo(*cv, coords, 2, nullptr);
        numkit::cells::atMut(*cv, linear)     = *vv;  // deep-copy the content in
    } catch (const std::exception &e) {
        setError(err, e.what());
    } catch (...) {
        setError(err, "unknown nk error");
    }
}

numkit_val numkit_make_handle(const char *name, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        if (!name) throw numkit::Error("numkit_make_handle: null name");
        // Build @name exactly as the interpreter does (it owns func-handle
        // semantics). An unknown name still yields a handle that errors on CALL,
        // matching MATLAB -- no need to pre-validate existence here.
        return make(engine().eval(keel::format("@{}", name), true));
    } catch (const std::exception &e) {
        setError(err, e.what());
        return nullptr;
    } catch (...) {
        setError(err, "unknown nk error");
        return nullptr;
    }
}

numkit_val numkit_make_closure_captured(const char *src, const char **names, const numkit_val *vals,
                                size_t n, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    try {
        if (!src) throw numkit::Error("numkit_make_closure_captured: null source");
        // Inject the captures into the workspace, eval `src` (the anon fn snapshots
        // the workspace -> captures them BY VALUE, the normal @(...)-in-script path,
        // well-tested on both backends), then `clear` them so the persistent
        // workspace stays clean. Bridged evals never leave user-named vars, so the
        // capture names do not collide; the snapshot is copied into the closure, so
        // the later clear does not disturb it.
        keel::String clearCmd = keel::String::from("clear");
        for (size_t i = 0; i < n; ++i) {
            const Value *v = vals ? unwrap(vals[i]) : nullptr;
            if (!names || !names[i] || !v)
                throw numkit::Error("numkit_make_closure_captured: null name/value");
            engine().setVariable(names[i], *v);
            clearCmd.push_back(' ');
            clearCmd.append(names[i]);
        }
        Value h = engine().eval(src, true);  // @(...)... snapshots the workspace -> captures
        if (n > 0) engine().eval(clearCmd, true);
        return make(std::move(h));
    } catch (const std::exception &e) {
        setError(err, e.what());
        return nullptr;
    } catch (...) {
        setError(err, "unknown nk error");
        return nullptr;
    }
}

double numkit_unbox_scalar(numkit_val v)
{
    try {
        return unwrap(v)->toScalar();
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

void numkit_unbox_array(numkit_val v, double *out, size_t len)
{
    try {
        const Value  *val = unwrap(v);
        const double *d   = val->data<keel::f64>();
        const size_t  nm  = val->numel();
        for (size_t i = 0; i < len && i < nm; ++i) out[i] = d[i];
    } catch (...) {
        // leave `out` as the caller initialised it
    }
}

void numkit_unbox_complex_array(numkit_val v, double *out, size_t len)
{
    try {
        const Value *val = unwrap(v);
        const size_t nm  = val->numel();
        if (val->type() == numkit::ValueType::COMPLEX) {  // out: interleaved re,im (2*len doubles)
            const keel::c64 *d = val->data<keel::c64>();
            for (size_t i = 0; i < len && i < nm; ++i) {
                out[2 * i]     = d[i].real();
                out[2 * i + 1] = d[i].imag();
            }
        } else if (val->type() == numkit::ValueType::COMPLEX_SINGLE) {
            const keel::c32 *d = val->data<keel::c32>();
            for (size_t i = 0; i < len && i < nm; ++i) {
                out[2 * i]     = static_cast<double>(d[i].real());
                out[2 * i + 1] = static_cast<double>(d[i].imag());
            }
        } else if (val->type() == numkit::ValueType::SINGLE) {
            const float *d = val->data<keel::f32>();
            for (size_t i = 0; i < len && i < nm; ++i) {
                out[2 * i]     = static_cast<double>(d[i]);
                out[2 * i + 1] = 0.0;
            }
        } else {  // a real result (nk narrowed a zero-imag complex) -> imag 0
            const double *d = val->data<keel::f64>();
            for (size_t i = 0; i < len && i < nm; ++i) {
                out[2 * i]     = d[i];
                out[2 * i + 1] = 0.0;
            }
        }
    } catch (...) {
        // leave `out` as the caller initialised it
    }
}

void numkit_unbox_single_complex_array(numkit_val v, float *out, size_t len)
{
    try {
        const Value *val = unwrap(v);
        const size_t nm  = val->numel();
        if (val->type() == numkit::ValueType::COMPLEX_SINGLE) {
            const keel::c32 *d = val->data<keel::c32>();
            for (size_t i = 0; i < len && i < nm; ++i) {
                out[2 * i]     = d[i].real();
                out[2 * i + 1] = d[i].imag();
            }
        } else if (val->type() == numkit::ValueType::COMPLEX) {
            const keel::c64 *d = val->data<keel::c64>();
            for (size_t i = 0; i < len && i < nm; ++i) {
                out[2 * i]     = static_cast<float>(d[i].real());
                out[2 * i + 1] = static_cast<float>(d[i].imag());
            }
        } else if (val->type() == numkit::ValueType::SINGLE) {
            const float *d = val->data<keel::f32>();
            for (size_t i = 0; i < len && i < nm; ++i) {
                out[2 * i]     = d[i];
                out[2 * i + 1] = 0.0f;
            }
        } else {
            const double *d = val->data<keel::f64>();
            for (size_t i = 0; i < len && i < nm; ++i) {
                out[2 * i]     = static_cast<float>(d[i]);
                out[2 * i + 1] = 0.0f;
            }
        }
    } catch (...) {
    }
}

void numkit_unbox_char_array(numkit_val v, uint16_t *out, size_t len)
{
    try {
        const Value *val = unwrap(v);
        const size_t nm  = val->numel();
        // nk stores a char as one byte (Latin1/ASCII code unit); zero-extend each to the
        // codegen's uint16 char width. (getElementAsDouble does the same unsigned-char read.)
        const char *d = val->data<char>();
        for (size_t i = 0; i < len && i < nm; ++i)
            out[i] = static_cast<uint16_t>(static_cast<unsigned char>(d[i]));
    } catch (...) {
        // leave `out` as the caller initialised it
    }
}

size_t numkit_numel(numkit_val v)
{
    try {
        return v ? unwrap(v)->numel() : 0;
    } catch (...) {
        return 0;
    }
}

int numkit_dtype(numkit_val v)
{
    if (!v) return -1;
    try {
        switch (unwrap(v)->type()) {
        case numkit::ValueType::EMPTY:          return NUMKIT_DTYPE_EMPTY;
        case numkit::ValueType::DOUBLE:         return NUMKIT_DTYPE_DOUBLE;
        case numkit::ValueType::COMPLEX:        return NUMKIT_DTYPE_COMPLEX;
        case numkit::ValueType::COMPLEX_SINGLE: return NUMKIT_DTYPE_SINGLE_COMPLEX;
        case numkit::ValueType::LOGICAL:        return NUMKIT_DTYPE_LOGICAL;
        case numkit::ValueType::CHAR:           return NUMKIT_DTYPE_CHAR;
        case numkit::ValueType::CELL:           return NUMKIT_DTYPE_CELL;
        case numkit::ValueType::STRUCT:         return NUMKIT_DTYPE_STRUCT;
        case numkit::ValueType::FUNC_HANDLE:    return NUMKIT_DTYPE_FUNC_HANDLE;
        case numkit::ValueType::INT8:           return NUMKIT_DTYPE_INT8;
        case numkit::ValueType::INT16:          return NUMKIT_DTYPE_INT16;
        case numkit::ValueType::INT32:          return NUMKIT_DTYPE_INT32;
        case numkit::ValueType::INT64:          return NUMKIT_DTYPE_INT64;
        case numkit::ValueType::UINT8:          return NUMKIT_DTYPE_UINT8;
        case numkit::ValueType::UINT16:         return NUMKIT_DTYPE_UINT16;
        case numkit::ValueType::UINT32:         return NUMKIT_DTYPE_UINT32;
        case numkit::ValueType::UINT64:         return NUMKIT_DTYPE_UINT64;
        case numkit::ValueType::SINGLE:         return NUMKIT_DTYPE_SINGLE;
        case numkit::ValueType::STRING:         return NUMKIT_DTYPE_STRING;
        case numkit::ValueType::OBJECT:         return NUMKIT_DTYPE_OBJECT;
        default:                                return -1;
        }
    } catch (...) {
        return -1;
    }
}

int numkit_ndim(numkit_val v)
{
    if (!v) return 0;
    try {
        return static_cast<int>(unwrap(v)->dims().ndim());
    } catch (...) {
        return 0;
    }
}

size_t numkit_dim(numkit_val v, int axis)
{
    if (!v || axis < 0) return 0;
    try {
        return unwrap(v)->dims().dim(axis);
    } catch (...) {
        return 0;
    }
}

const void *numkit_raw_data(numkit_val v)
{
    if (!v) return nullptr;
    try {
        return unwrap(v)->rawData();
    } catch (...) {
        return nullptr;
    }
}

} // extern "C"

namespace {

bool isValidBufferDtype(int dtype, numkit::ValueType &vtOut) noexcept
{
    switch (dtype) {
    case NUMKIT_DTYPE_DOUBLE:         vtOut = numkit::ValueType::DOUBLE;         return true;
    case NUMKIT_DTYPE_SINGLE:         vtOut = numkit::ValueType::SINGLE;         return true;
    case NUMKIT_DTYPE_COMPLEX:        vtOut = numkit::ValueType::COMPLEX;        return true;
    case NUMKIT_DTYPE_SINGLE_COMPLEX: vtOut = numkit::ValueType::COMPLEX_SINGLE; return true;
    case NUMKIT_DTYPE_LOGICAL: vtOut = numkit::ValueType::LOGICAL; return true;
    case NUMKIT_DTYPE_CHAR:    vtOut = numkit::ValueType::CHAR;    return true;
    case NUMKIT_DTYPE_INT8:    vtOut = numkit::ValueType::INT8;    return true;
    case NUMKIT_DTYPE_INT16:   vtOut = numkit::ValueType::INT16;   return true;
    case NUMKIT_DTYPE_INT32:   vtOut = numkit::ValueType::INT32;   return true;
    case NUMKIT_DTYPE_INT64:   vtOut = numkit::ValueType::INT64;   return true;
    case NUMKIT_DTYPE_UINT8:   vtOut = numkit::ValueType::UINT8;   return true;
    case NUMKIT_DTYPE_UINT16:  vtOut = numkit::ValueType::UINT16;  return true;
    case NUMKIT_DTYPE_UINT32:  vtOut = numkit::ValueType::UINT32;  return true;
    case NUMKIT_DTYPE_UINT64:  vtOut = numkit::ValueType::UINT64;  return true;
    default: return false;
    }
}

void invokePluginFnImpl(numkit::Engine &eng, numkit_fn f, keel::ArrayRef<Value> args,
                        keel::usize nargout, keel::MutArrayRef<Value> outs)
{
    ActiveEngineScope scope(&eng);

    // Borrowed input handles: `numkit_val` is `reinterpret_cast<numkit_val>(Value *)`,
    // and plugins are contractually forbidden from mutating or releasing borrowed `args`.
    keel::SmallArray<numkit_val, 8> in;
    in.reserve(args.size());
    for (const Value &a : args)
        in.push_back(wrap(const_cast<Value *>(&a)));

    const size_t                    nout = nargout == 0 ? 1 : nargout;
    keel::SmallArray<numkit_val, 4> extra(nout > 1 ? nout - 1 : 0,
                                          static_cast<numkit_val>(nullptr));

    numkit_error err;
    err.code       = 0;
    err.message[0] = '\0';
    numkit_val r   = f(in.data(), in.size(), nargout, extra.data(), &err);

    if (err.code != 0) {
        const char *msg = err.message[0] ? err.message : "plugin error";
        destroy(r);
        for (numkit_val h : extra) destroy(h);
        throw numkit::Error(msg);
    }

    if (!outs.empty())
        outs[0] = r ? std::move(*unwrap(r)) : Value();
    destroy(r);
    for (size_t j = 0; j < extra.size(); ++j) {
        const size_t k = j + 1;
        if (k < outs.size())
            outs[k] = extra[j] ? std::move(*unwrap(extra[j])) : Value();
        destroy(extra[j]);
    }
}

const numkit_host_api &hostApiTable() noexcept
{
    static const numkit_host_api host = [] {
        numkit_host_api h;
        h.abi_version        = NUMKIT_PLUGIN_ABI_VERSION;
        h.register_fn        = &numkit_register_fn;
        h.box_scalar         = &numkit_box_scalar;
        h.box_array          = &numkit_box_array;
        h.call               = &numkit_call;
        h.unbox_scalar       = &numkit_unbox_scalar;
        h.unbox_array        = &numkit_unbox_array;
        h.numel              = &numkit_numel;
        h.release            = &numkit_release;
        h.dtype              = &numkit_dtype;
        h.ndim               = &numkit_ndim;
        h.dim                = &numkit_dim;
        h.raw_data           = &numkit_raw_data;
        h.alloc_array_uninit = &numkit_alloc_array_uninit;
        h.from_array_copy    = &numkit_from_array_copy;
        h.parallel_for       = &numkit_parallel_for;
        h.blas_gemm          = &numkit_blas_gemm;
        h.radix_sort_1d      = &numkit_radix_sort_1d;
        return h;
    }();
    return host;
}

} // namespace

extern "C" {

numkit_val numkit_alloc_array_uninit(int dtype, const size_t *dims, int ndim, void **out_data)
{
    if (out_data) *out_data = nullptr;
    if (ndim < 1 || !dims) return nullptr;
    numkit::ValueType vt = numkit::ValueType::EMPTY;
    if (!isValidBufferDtype(dtype, vt)) return nullptr;
    try {
        size_t     twoD[2] = {1, 0};
        const int  useNd   = (ndim == 1) ? 2 : ndim;
        const size_t *useD = dims;
        if (ndim == 1) {
            twoD[0] = 1;
            twoD[1] = dims[0];
            useD    = twoD;
        }
        Value      m = Value::matrixNDUninit(useD, useNd, vt, activeAllocator());
        numkit_val h = make(std::move(m));
        if (out_data) *out_data = unwrap(h)->rawDataMut();
        return h;
    } catch (...) {
        return nullptr;
    }
}

numkit_val numkit_from_array_copy(int dtype, const void *src, const size_t *dims, int ndim)
{
    if (ndim < 1 || !dims) return nullptr;
    numkit::ValueType vt = numkit::ValueType::EMPTY;
    if (!isValidBufferDtype(dtype, vt)) return nullptr;
    try {
        size_t     twoD[2] = {1, 0};
        const int  useNd   = (ndim == 1) ? 2 : ndim;
        const size_t *useD = dims;
        if (ndim == 1) {
            twoD[0] = 1;
            twoD[1] = dims[0];
            useD    = twoD;
        }
        if (useNd == 2 && useD[0] == 1 && useD[1] == 1) {
            if (!src) return nullptr;
            if (vt == numkit::ValueType::DOUBLE)
                return make(Value::scalar(*static_cast<const double *>(src), activeAllocator()));
            if (vt == numkit::ValueType::LOGICAL)
                return make(Value::logicalScalar(*static_cast<const uint8_t *>(src) != 0,
                                                 activeAllocator()));
        }
        Value        m = Value::matrixNDUninit(useD, useNd, vt, activeAllocator());
        const size_t n = m.numel();
        if (n > 0) {
            if (!src) return nullptr;
            if (vt == numkit::ValueType::CHAR) {
                const auto *s16 = static_cast<const uint16_t *>(src);
                char       *dst = m.dataMut<char>();
                for (size_t i = 0; i < n; ++i)
                    dst[i] = static_cast<char>(static_cast<uint8_t>(s16[i] & 0xFFu));
            } else if (vt == numkit::ValueType::LOGICAL) {
                const auto *s8  = static_cast<const uint8_t *>(src);
                keel::u8   *dst = m.logicalSpanMut().data();
                for (size_t i = 0; i < n; ++i)
                    dst[i] = s8[i] ? keel::u8{1} : keel::u8{0};
            } else {
                const size_t totalBytes = n * numkit::elementSize(vt);
                auto        *dstBytes   = static_cast<keel::u8 *>(m.rawDataMut());
                const auto  *srcBytes   = static_cast<const keel::u8 *>(src);
                constexpr size_t kParCopyGrain = 524288;
                if (totalBytes >= kParCopyGrain * 2) {
                    keel::parallel_for(totalBytes, kParCopyGrain,
                                       [dstBytes, srcBytes](keel::usize b, keel::usize e) noexcept {
                                           keel::mem_copy(dstBytes + b, srcBytes + b, e - b);
                                       });
                } else {
                    keel::mem_copy(dstBytes, srcBytes, totalBytes);
                }
            }
        }
        return make(std::move(m));
    } catch (...) {
        return nullptr;
    }
}

void numkit_parallel_for(size_t count, size_t min_grain,
                         numkit_parallel_body_fn body, void *ctx)
{
    if (!body || count == 0) return;
    const size_t grain = min_grain == 0 ? 1 : min_grain;
    if (count <= grain) {
        body(0, count, ctx);
        return;
    }
    keel::parallel_for(count, grain,
                       [body, ctx](keel::usize s, keel::usize e) noexcept {
                           body(s, e, ctx);
                       });
}

void numkit_blas_gemm(int dtype, int transA, int transB,
                      size_t M, size_t N, size_t K,
                      const void *A, size_t lda,
                      const void *B, size_t ldb,
                      void *C, size_t ldc)
{
    if (M == 0 || N == 0 || !C) return;
    const auto toTrans = [](int t) noexcept {
        if (t == 1) return keel::linalg::MatrixTranspose::Trans;
        if (t == 2) return keel::linalg::MatrixTranspose::ConjTrans;
        return keel::linalg::MatrixTranspose::NoTrans;
    };
    const auto ta = toTrans(transA);
    const auto tb = toTrans(transB);
    const size_t ulda = lda > 0 ? lda : 1;
    const size_t uldb = ldb > 0 ? ldb : 1;
    const size_t uldc = ldc > 0 ? ldc : (M > 0 ? M : 1);
    if (K == 0 || !A || !B) {
        size_t elemSz = 0;
        if (dtype == NUMKIT_DTYPE_DOUBLE) elemSz = sizeof(double);
        else if (dtype == NUMKIT_DTYPE_SINGLE) elemSz = sizeof(float);
        else if (dtype == NUMKIT_DTYPE_COMPLEX) elemSz = sizeof(keel::c64);
        else if (dtype == NUMKIT_DTYPE_SINGLE_COMPLEX) elemSz = sizeof(keel::c32);
        if (elemSz > 0) {
            for (size_t j = 0; j < N; ++j)
                keel::mem_set(static_cast<keel::u8 *>(C) + j * uldc * elemSz, 0, M * elemSz);
        }
        return;
    }
    switch (dtype) {
    case NUMKIT_DTYPE_DOUBLE:
        keel::linalg::blas::gemm<keel::f64>(
            ta, tb, M, N, K, 1.0,
            static_cast<const keel::f64 *>(A), ulda,
            static_cast<const keel::f64 *>(B), uldb,
            0.0, static_cast<keel::f64 *>(C), uldc);
        break;
    case NUMKIT_DTYPE_SINGLE:
        keel::linalg::blas::gemm<keel::f32>(
            ta, tb, M, N, K, 1.0f,
            static_cast<const keel::f32 *>(A), ulda,
            static_cast<const keel::f32 *>(B), uldb,
            0.0f, static_cast<keel::f32 *>(C), uldc);
        break;
    case NUMKIT_DTYPE_COMPLEX:
        keel::linalg::blas::gemm<keel::c64>(
            ta, tb, M, N, K, keel::c64(1.0, 0.0),
            static_cast<const keel::c64 *>(A), ulda,
            static_cast<const keel::c64 *>(B), uldb,
            keel::c64(0.0, 0.0), static_cast<keel::c64 *>(C), uldc);
        break;
    case NUMKIT_DTYPE_SINGLE_COMPLEX:
        keel::linalg::blas::gemm<keel::c32>(
            ta, tb, M, N, K, keel::c32(1.0f, 0.0f),
            static_cast<const keel::c32 *>(A), ulda,
            static_cast<const keel::c32 *>(B), uldb,
            keel::c32(0.0f, 0.0f), static_cast<keel::c32 *>(C), uldc);
        break;
    default:
        break;
    }
}

void numkit_radix_sort_1d(int dtype, int descend, const void *src, void *dst, size_t len)
{
    if (!dst || len == 0) return;
    const bool desc = (descend != 0);
    auto sortTyped = [&]<typename T>(T) {
        T *dp = static_cast<T *>(dst);
        if (src && src != dst)
            keel::mem_copy(dp, src, len * sizeof(T));
        keel::radix_sort<T>(dp, len, desc, keel::RadixNanOrder::Auto);
    };
    switch (dtype) {
    case NUMKIT_DTYPE_DOUBLE: sortTyped(keel::f64{}); break;
    case NUMKIT_DTYPE_SINGLE: sortTyped(keel::f32{}); break;
    case NUMKIT_DTYPE_INT8:   sortTyped(keel::i8{});  break;
    case NUMKIT_DTYPE_INT16:  sortTyped(keel::i16{}); break;
    case NUMKIT_DTYPE_INT32:  sortTyped(keel::i32{}); break;
    case NUMKIT_DTYPE_INT64:  sortTyped(keel::i64{}); break;
    case NUMKIT_DTYPE_UINT8:  sortTyped(keel::u8{});  break;
    case NUMKIT_DTYPE_UINT16: sortTyped(keel::u16{}); break;
    case NUMKIT_DTYPE_UINT32: sortTyped(keel::u32{}); break;
    case NUMKIT_DTYPE_UINT64: sortTyped(keel::u64{}); break;
    default:
        break;
    }
}

numkit_val numkit_clone(numkit_val v)
{
    if (!v) return nullptr;
    try {
        return make(*unwrap(v));  // copy-construct a fresh owned Value
    } catch (...) {
        return nullptr;
    }
}

void numkit_release(numkit_val v) { destroy(v); }

long long numkit_debug_live_handles(void)
{
    return liveHandles().load(std::memory_order_relaxed);
}

int numkit_register_fn(const char *name, numkit_fn fn)
{
    if (!name || !fn) return 1;
    try {
        if (tl_register_sink) {
            return (*tl_register_sink)(keel::StringRef(name),
                                       reinterpret_cast<numkit::codegen::rt_host::PluginFnPtr>(fn))
                       ? 0
                       : 1;
        }
        numkit_fn f = fn;
        engine().registerDynamicFunction(
            name,
            [f](keel::ArrayRef<Value> args, keel::usize nargout,
                keel::MutArrayRef<Value> outs, numkit::CallContext &ctx) {
                invokePluginFnImpl(numkit::coreEngine(ctx), f, args, nargout, outs);
            });
        return 0;
    } catch (...) {
        return 1;
    }
}

int numkit_load_plugin(const char *path, numkit_error *err)
{
    if (err) { err->code = 0; err->message[0] = '\0'; }
    if (!path) { setError(err, "null plugin path"); return 1; }
    try {
        // Idempotent per path: loading an already-loaded plugin is a no-op
        // success. Re-running its register hook would otherwise hit the
        // runtime's duplicate-registration guard. (Plugin loading is a setup
        // operation, not a concurrent hot path, so a plain static set is fine.)
        static keel::HashSet<keel::String> loaded;
        if (loaded.contains(path)) return 0;

        using version_fn  = int (*)();
        using register_fn = int (*)(const numkit_host_api *);

        auto libRes = keel::DynLib::open(path, keel::DynLibFlags::Local);
        if (libRes.is_err()) {
            const keel::String errMsg = keel::String::from(keel::error_message(libRes.error()));
            setError(err, errMsg.c_str());
            return 1;
        }
        keel::DynLib lib = keel::move(*libRes);
        auto ver = lib.symbol<version_fn>("numkit_plugin_abi_version");
        auto reg = lib.symbol<register_fn>("numkit_plugin_register");

        // On any failure below, RAII `lib` unmaps the module (only a SUCCESSFUL
        // load keeps it resident, since its registered function pointers must stay live).
        if (!ver || !reg) {
            setError(err, "plugin missing required entry points "
                          "(numkit_plugin_abi_version / numkit_plugin_register)");
            return 1;
        }
        if (ver() != NUMKIT_PLUGIN_ABI_VERSION) {
            setError(err, "plugin ABI version mismatch");
            return 1;
        }

        const int rc = reg(&hostApiTable());
        if (rc != 0) {
            setError(err, "plugin registration hook returned an error");
            return rc;
        }
        loaded.insert(keel::String::from(path));  // record only on success, so a failed load retries
        // `lib` is intentionally left loaded: its registered function pointers
        // must stay live for the process lifetime. (A proper unload API would
        // first unregister those names; deferred.)
        (void)lib.release();
        return 0;
    } catch (const std::exception &e) {
        setError(err, e.what());
        return 1;
    } catch (...) {
        setError(err, "unknown error loading plugin");
        return 1;
    }
}

} // extern "C"

namespace numkit::codegen::rt_host {

keel::i32 pluginAbiVersion() noexcept
{
    return NUMKIT_PLUGIN_ABI_VERSION;
}

bool loadPluginIsolated(
    keel::StringRef path,
    keel::DynLib &outLib,
    keel::Function<bool(keel::StringRef, PluginFnPtr)> onRegister,
    keel::String &outError)
{
    outError.clear();
    if (path.empty()) {
        outError = keel::String::from("empty plugin path");
        return false;
    }
    try {
        using version_fn  = int (*)();
        using register_fn = int (*)(const numkit_host_api *);

        auto libRes = keel::DynLib::open(path, keel::DynLibFlags::Local);
        if (libRes.is_err()) {
            outError = keel::String::from(keel::error_message(libRes.error()));
            return false;
        }
        keel::DynLib lib = keel::move(*libRes);
        auto ver = lib.symbol<version_fn>("numkit_plugin_abi_version");
        auto reg = lib.symbol<register_fn>("numkit_plugin_register");
        if (!ver || !reg) {
            outError = keel::String::from(
                "plugin missing required entry points (numkit_plugin_abi_version / numkit_plugin_register)");
            return false;
        }
        if (ver() != NUMKIT_PLUGIN_ABI_VERSION) {
            outError = keel::String::from("plugin ABI version mismatch");
            return false;
        }

        struct SinkScope {
            keel::Function<bool(keel::StringRef, PluginFnPtr)> *prev;
            explicit SinkScope(keel::Function<bool(keel::StringRef, PluginFnPtr)> *cur) noexcept
                : prev(tl_register_sink)
            {
                tl_register_sink = cur;
            }
            ~SinkScope() noexcept { tl_register_sink = prev; }
        } sinkScope(&onRegister);

        const int rc = reg(&hostApiTable());
        if (rc != 0) {
            outError = keel::String::from("plugin registration hook returned an error");
            return false;
        }
        outLib = keel::move(lib);
        return true;
    } catch (const std::exception &e) {
        outError = keel::String::from(e.what());
        return false;
    } catch (...) {
        outError = keel::String::from("unknown error loading plugin");
        return false;
    }
}

void invokePluginFnOnEngine(
    numkit::Engine &engine,
    PluginFnPtr fn,
    keel::ArrayRef<numkit::Value> args,
    keel::usize nargout,
    keel::MutArrayRef<numkit::Value> outs)
{
    if (!fn)
        throw numkit::Error("null JIT plugin function pointer");
    invokePluginFnImpl(engine, reinterpret_cast<numkit_fn>(fn), args, nargout, outs);
}

} // namespace numkit::codegen::rt_host
