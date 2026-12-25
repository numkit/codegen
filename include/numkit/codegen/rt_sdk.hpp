#pragma once
// numkit/codegen/rt_sdk.hpp
//
// Hybrid SDK runtime header bridging pure-keel rt::Tensor<T> kernels with
// numkit::Value and a thread-safe per-instance SdkSession (local Engine).
// Layering: L3 codegen — never includes graphics or ide headers.

#include <numkit/codegen/rt_keel.hpp>

#include <numkit/value/value.hpp>

#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

namespace numkit {
class Engine;
} // namespace numkit

namespace numkit::codegen::rt {

using Dyn = numkit::Value;

// ── Boxing scalars & strings ────────────────────────────────────────────
Value box(keel::f64 v, keel::Allocator *alloc = nullptr);
Value box(keel::f32 v, keel::Allocator *alloc = nullptr);
Value boxBool(bool v, keel::Allocator *alloc = nullptr);
template <typename T>
    requires keel::IsSame<T, bool>
inline Value box(T v, keel::Allocator *alloc = nullptr) { return boxBool(v, alloc); }
Value box(keel::i8 v, keel::Allocator *alloc = nullptr);
Value box(keel::i16 v, keel::Allocator *alloc = nullptr);
Value box(keel::i32 v, keel::Allocator *alloc = nullptr);
Value box(keel::i64 v, keel::Allocator *alloc = nullptr);
Value box(keel::u8 v, keel::Allocator *alloc = nullptr);
Value box(keel::u16 v, keel::Allocator *alloc = nullptr);
Value box(keel::u32 v, keel::Allocator *alloc = nullptr);
Value box(keel::u64 v, keel::Allocator *alloc = nullptr);
Value box(c128 v, keel::Allocator *alloc = nullptr);
Value box(c64 v, keel::Allocator *alloc = nullptr);
Value box(keel::StringRef s, keel::Allocator *alloc = nullptr);
Value box(const keel::String &s, keel::Allocator *alloc = nullptr);
Value box(const Value &v, keel::Allocator *alloc = nullptr);

// ── Unboxing scalars & strings ──────────────────────────────────────────
keel::f64    unboxF64(const Value &v);
keel::f32    unboxF32(const Value &v);
bool         unboxBool(const Value &v);
keel::i8     unboxI8(const Value &v);
keel::i16    unboxI16(const Value &v);
keel::i32    unboxI32(const Value &v);
keel::i64    unboxI64(const Value &v);
keel::u8     unboxU8(const Value &v);
keel::u16    unboxU16(const Value &v);
keel::u32    unboxU32(const Value &v);
keel::u64    unboxU64(const Value &v);
c128         unboxC128(const Value &v);
c64          unboxC64(const Value &v);
keel::String unboxString(const Value &v);

// ── Tensor <-> Value conversions ────────────────────────────────────────
namespace detail {
Value boxDenseRaw(const void *data, ValueType vt, keel::ArrayRef<keel::usize> dims,
                  keel::usize elemSize, keel::Allocator *alloc = nullptr);
bool  tryExtractDenseSpan(const Value &v, ValueType vt, const void *&outPtr,
                          keel::usize &outCount) noexcept;
void  copyToTensorRaw(const Value &v, ValueType vt, void *dst, keel::usize elemSize,
                      keel::SmallArray<keel::usize, 4> &outDims);

template <typename T> struct RtValueType;
template <> struct RtValueType<keel::f64> { static constexpr ValueType value = ValueType::DOUBLE; };
template <> struct RtValueType<keel::f32> { static constexpr ValueType value = ValueType::SINGLE; };
template <> struct RtValueType<bool>      { static constexpr ValueType value = ValueType::LOGICAL; };
template <> struct RtValueType<keel::i8>  { static constexpr ValueType value = ValueType::INT8; };
template <> struct RtValueType<keel::i16> { static constexpr ValueType value = ValueType::INT16; };
template <> struct RtValueType<keel::i32> { static constexpr ValueType value = ValueType::INT32; };
template <> struct RtValueType<keel::i64> { static constexpr ValueType value = ValueType::INT64; };
template <> struct RtValueType<keel::u8>  { static constexpr ValueType value = ValueType::UINT8; };
template <> struct RtValueType<keel::u16> { static constexpr ValueType value = ValueType::UINT16; };
template <> struct RtValueType<keel::u32> { static constexpr ValueType value = ValueType::UINT32; };
template <> struct RtValueType<keel::u64> { static constexpr ValueType value = ValueType::UINT64; };
template <> struct RtValueType<c128>      { static constexpr ValueType value = ValueType::COMPLEX; };
template <> struct RtValueType<c64>       { static constexpr ValueType value = ValueType::COMPLEX_SINGLE; };
template <> struct RtValueType<char>      { static constexpr ValueType value = ValueType::CHAR; };
} // namespace detail

template <typename T>
inline Value boxTensor(const Tensor<T> &t, keel::Allocator *alloc = nullptr)
{
    return detail::boxDenseRaw(t.raw(), detail::RtValueType<T>::value,
                               t.dims.as_ref(), sizeof(T), alloc);
}

template <typename T>
inline bool tryZeroCopySpan(const Value &v, keel::ArrayRef<T> &out) noexcept
{
    const void *ptr   = nullptr;
    keel::usize count = 0u;
    if (!detail::tryExtractDenseSpan(v, detail::RtValueType<T>::value, ptr, count))
        return false;
    out = keel::ArrayRef<T>(static_cast<const T *>(ptr), count);
    return true;
}

template <typename T>
inline Tensor<T> unboxTensor(const Value &v)
{
    const keel::usize n = v.numel();
    Tensor<T> out = Tensor<T>::uninit(1u, n);
    detail::copyToTensorRaw(v, detail::RtValueType<T>::value,
                            n > 0u ? out.rawMut() : nullptr, sizeof(T), out.dims);
    return out;
}

template <typename T>
inline Tensor<T> unboxTensorView(const Value &v)
{
    if (!v.isSparse()) {
        keel::ArrayRef<T> sp;
        if (tryZeroCopySpan<T>(v, sp)) {
            const Dims &d = v.dims();
            const keel::usize nd = d.ndim() < 2 ? 2u : keel::as<keel::usize>(d.ndim());
            keel::SmallArray<keel::usize, 4> sh;
            sh.reserve(nd);
            for (keel::usize k = 0u; k < nd; ++k) sh.push_back(d.dim(k));
            return Tensor<T>::borrow(sp.data(), sp.size(), sh.as_ref());
        }
    }
    return unboxTensor<T>(v);
}

// ── Thread-safe per-instance Engine session ─────────────────────────────
class SdkSession {
public:
    SdkSession();
    ~SdkSession();

    SdkSession(const SdkSession &) = delete;
    SdkSession &operator=(const SdkSession &) = delete;
    SdkSession(SdkSession &&) noexcept;
    SdkSession &operator=(SdkSession &&) noexcept;

    Engine       &engine() noexcept;
    const Engine &engine() const noexcept;

    void setCommandArgs(keel::ArrayRef<keel::StringRef> args);
    void setScriptOrigin(keel::StringRef filePath);
    void addSearchPath(keel::StringRef dir);
    void enableJit(keel::usize hotThreshold = 2u, bool enableBridge = true);
    void registerEmbeddedM(keel::StringRef src);
    void registerEmbeddedClass(keel::StringRef src);
    void setVar(keel::StringRef name, const Value &val);
    Value getVar(keel::StringRef name) const;

    Value call(keel::StringRef name, keel::ArrayRef<Value> args);
    void  callVoid(keel::StringRef name, keel::ArrayRef<Value> args);
    keel::Array<Value> callMulti(keel::StringRef name, keel::ArrayRef<Value> args,
                                 keel::usize nargout);
    Value getField(const Value &target, keel::StringRef name);
    void  setField(Value &target, keel::StringRef name, const Value &val);
    Value fieldCallOrIndex(const Value &target, keel::StringRef name,
                           keel::ArrayRef<Value> args, bool voidCall = false);
    Value indexOrCall(const Value &target, keel::ArrayRef<Value> subs);
    Value eval(keel::StringRef code);

private:
    struct Impl;
    keel::UniquePtr<Impl> impl_;
};

// ── Dynamic struct / cell / indexing / display helpers ──────────────────
Value makeEmptyStruct();
Value getField(const Value &s, keel::StringRef name);
Value getFieldForAssign(const Value &s, keel::StringRef name);
void  setField(Value &s, keel::StringRef name, const Value &val);
Value getDynField(const Value &s, const Value &nameVal);
Value getDynFieldForAssign(const Value &s, const Value &nameVal);
void  setDynField(Value &s, const Value &nameVal, const Value &val);

Value makeCell(keel::usize rows, keel::usize cols);
Value cellGet1(const Value &c, keel::f64 i1);
Value cellGet2(const Value &c, keel::f64 r1, keel::f64 c1);
void  cellSet1(Value &c, keel::f64 i1, const Value &val);
void  cellSet2(Value &c, keel::f64 r1, keel::f64 c1, const Value &val);

Value indexGet(const Value &arr, keel::ArrayRef<Value> subs);
void  indexSet(Value &arr, keel::ArrayRef<Value> subs, const Value &val);
void  deleteIndex1D(Value &arr, const Value &sub);

bool dynEquals(const Value &a, const Value &b);
keel::f64 endExtent(const Value &v, keel::usize dim0, bool linear) noexcept;
bool isTruthy(const Value &v);
void dispValue(const Value &v);

} // namespace numkit::codegen::rt
