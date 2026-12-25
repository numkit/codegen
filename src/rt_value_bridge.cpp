// codegen/src/rt_value_bridge.cpp — value-only bridge (zero Engine dependency).

#include <numkit/codegen/rt_sdk.hpp>

#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/text_format.hpp>

#include <keel/exception.h>
#include <keel/format.h>
#include <keel/memory.h>

namespace numkit::codegen::rt {

namespace {

keel::String fieldNameFromValue(const Value &nameVal)
{
    if (!nameVal.isText())
        throw keel::Exception("dynamic field name must be a char vector or string");
    return nameVal.toString();
}

keel::Array<keel::usize> resolveSubListDim(const Value &sub, keel::usize dimSize)
{
    if (sub.isChar() && sub.toString() == ":") {
        keel::Array<keel::usize> out;
        out.reserve(dimSize);
        for (keel::usize i = 0u; i < dimSize; ++i) out.push_back(i);
        return out;
    }
    return numkit::resolveIndices(sub, dimSize);
}

template <typename T>
Value boxScalarTyped(T v, ValueType vt, keel::Allocator *alloc)
{
    Value out = Value::matrixUninit(1u, 1u, vt, alloc);
    out.dataMut<T>()[0u] = v;
    return out;
}

} // namespace

// ── Boxing ──────────────────────────────────────────────────────────────
Value box(keel::f64 v, keel::Allocator *alloc) { return Value::scalar(v, alloc); }
Value box(keel::f32 v, keel::Allocator *alloc) { return boxScalarTyped(v, ValueType::SINGLE, alloc); }
Value boxBool(bool v, keel::Allocator *alloc)  { return Value::logicalScalar(v, alloc); }
Value box(keel::i8 v, keel::Allocator *alloc)  { return boxScalarTyped(v, ValueType::INT8, alloc); }
Value box(keel::i16 v, keel::Allocator *alloc) { return boxScalarTyped(v, ValueType::INT16, alloc); }
Value box(keel::i32 v, keel::Allocator *alloc) { return boxScalarTyped(v, ValueType::INT32, alloc); }
Value box(keel::i64 v, keel::Allocator *alloc) { return boxScalarTyped(v, ValueType::INT64, alloc); }
Value box(keel::u8 v, keel::Allocator *alloc)  { return boxScalarTyped(v, ValueType::UINT8, alloc); }
Value box(keel::u16 v, keel::Allocator *alloc) { return boxScalarTyped(v, ValueType::UINT16, alloc); }
Value box(keel::u32 v, keel::Allocator *alloc) { return boxScalarTyped(v, ValueType::UINT32, alloc); }
Value box(keel::u64 v, keel::Allocator *alloc) { return boxScalarTyped(v, ValueType::UINT64, alloc); }
Value box(c128 v, keel::Allocator *alloc)      { return Value::complexScalar(v, alloc); }
Value box(c64 v, keel::Allocator *alloc)       { return Value::complexSingleScalar(v, alloc); }
Value box(keel::StringRef s, keel::Allocator *alloc)    { return Value::fromString(s, alloc); }
Value box(const keel::String &s, keel::Allocator *alloc){ return Value::fromString(s.as_ref(), alloc); }
Value box(const Value &v, keel::Allocator *alloc)       { keel::unused(alloc); return v; }

// ── Unboxing ────────────────────────────────────────────────────────────
keel::f64 unboxF64(const Value &v)  { return v.toScalar(); }
keel::f32 unboxF32(const Value &v)  { return keel::as<keel::f32>(v.toScalar()); }
bool unboxBool(const Value &v)      { return v.toBool(); }
keel::i8 unboxI8(const Value &v)    { return keel::as<keel::i8>(unboxI64(v)); }
keel::i16 unboxI16(const Value &v)  { return keel::as<keel::i16>(unboxI64(v)); }
keel::i32 unboxI32(const Value &v)  { return keel::as<keel::i32>(unboxI64(v)); }
keel::i64 unboxI64(const Value &v)
{
    if (v.type() == ValueType::INT64 && v.isScalar())
        return v.data<keel::i64>()[0u];
    const keel::f64 s = v.toScalar();
    if (!keel::is_finite(s))
        throw keel::Exception("cannot unbox non-finite scalar to i64");
    return keel::as<keel::i64>(s);
}
keel::u8 unboxU8(const Value &v)    { return keel::as<keel::u8>(unboxU64(v)); }
keel::u16 unboxU16(const Value &v)  { return keel::as<keel::u16>(unboxU64(v)); }
keel::u32 unboxU32(const Value &v)  { return keel::as<keel::u32>(unboxU64(v)); }
keel::u64 unboxU64(const Value &v)
{
    if (v.type() == ValueType::UINT64 && v.isScalar())
        return v.data<keel::u64>()[0u];
    const keel::f64 s = v.toScalar();
    if (!keel::is_finite(s) || s < 0.0)
        throw keel::Exception("cannot unbox invalid scalar to u64");
    return keel::as<keel::u64>(s);
}
c128 unboxC128(const Value &v) { return v.toComplexScalar(); }
c64 unboxC64(const Value &v)
{
    const c128 z = v.toComplexScalar();
    return c64(keel::as<keel::f32>(z.real()), keel::as<keel::f32>(z.imag()));
}
keel::String unboxString(const Value &v) { return v.toString(); }

// ── Raw Tensor <-> Value helpers ────────────────────────────────────────
namespace detail {

Value boxDenseRaw(const void *data, ValueType vt, keel::ArrayRef<keel::usize> dims,
                  keel::usize elemSize, keel::Allocator *alloc)
{
    Value out = (dims.size() <= 2u)
                    ? Value::matrixUninit(dims.size() > 0u ? dims[0u] : 0u,
                                          dims.size() > 1u ? dims[1u] : 1u, vt, alloc)
                    : Value::matrixNDUninit(dims.data(), keel::as<keel::i32>(dims.size()), vt, alloc);
    const keel::usize nBytes = out.numel() * elemSize;
    if (nBytes > 0u && data != nullptr)
        keel::mem_copy(out.rawDataMut(), data, nBytes);
    return out;
}

bool tryExtractDenseSpan(const Value &v, ValueType vt, const void *&outPtr,
                         keel::usize &outCount) noexcept
{
    if (v.isSparse() || v.type() != vt || v.isUnset() || v.isDeleted())
        return false;
    outPtr   = v.rawData();
    outCount = v.numel();
    return (outCount == 0u) || (outPtr != nullptr);
}

void copyToTensorRaw(const Value &v, ValueType vt, void *dst, keel::usize elemSize,
                     keel::SmallArray<keel::usize, 4> &outDims)
{
    if (v.isSparse())
        throw keel::Exception("cannot unbox sparse array into dense Tensor");
    if (v.type() != vt)
        throw keel::Exception("unboxTensor: dtype mismatch");
    const Dims &d = v.dims();
    outDims.clear();
    for (keel::i32 k = 0; k < d.ndim(); ++k)
        outDims.push_back(d.dim(k));
    if (outDims.size() == 0u) { outDims.push_back(0u); outDims.push_back(0u); }
    else if (outDims.size() == 1u) { outDims.push_back(1u); }
    const keel::usize nBytes = v.numel() * elemSize;
    if (nBytes > 0u)
        keel::mem_copy(dst, v.rawData(), nBytes);
}

} // namespace detail

// ── Dynamic struct / cell / indexing / display helpers ──────────────────
Value makeEmptyStruct() { return structs::create(); }

Value getField(const Value &s, keel::StringRef name)
{
    if (!s.isStruct())
        throw keel::Exception("field access requires a struct value");
    return structs::field(s, name);
}

Value getFieldForAssign(const Value &s, keel::StringRef name)
{
    if (s.isStruct() && structs::hasField(s, name))
        return structs::field(s, name);
    return structs::create();
}

void setField(Value &s, keel::StringRef name, const Value &val)
{
    if (s.isEmpty() || s.isUnset())
        s = structs::create();
    structs::setField(s, 0u, name, val);
}

Value getDynField(const Value &s, const Value &nameVal)
{
    const keel::String fname = fieldNameFromValue(nameVal);
    return getField(s, fname.as_ref());
}

Value getDynFieldForAssign(const Value &s, const Value &nameVal)
{
    const keel::String fname = nameVal.toString();
    if (fname.empty())
        throw keel::Exception("dynamic field name must not be empty");
    if (s.isStruct() && structs::hasField(s, fname.as_ref()))
        return structs::field(s, fname.as_ref());
    return structs::create();
}

void setDynField(Value &s, const Value &nameVal, const Value &val)
{
    const keel::String fname = fieldNameFromValue(nameVal);
    setField(s, fname.as_ref(), val);
}

Value makeCell(keel::usize rows, keel::usize cols) { return cells::create(rows, cols); }

Value cellGet1(const Value &c, keel::f64 i1)
{
    return cells::at(c, checkIdx1(i1, c.numel()));
}

Value cellGet2(const Value &c, keel::f64 r1, keel::f64 c1)
{
    const keel::usize r0 = checkIdx1(r1, c.dims().rows());
    const keel::usize c0 = checkIdx1(c1, c.dims().cols());
    return cells::at(c, c0 * c.dims().rows() + r0);
}

void cellSet1(Value &c, keel::f64 i1, const Value &val)
{
    const keel::usize i0 = checkIdx1Grow(i1);
    if (c.isEmpty() || c.isUnset()) c = cells::create(1u, i0 + 1u);
    if (i0 >= c.numel()) {
        const keel::usize coords[2] = {0u, i0};
        keel::discard(cells::growTo(c, coords, 2));
    }
    cells::atMut(c, i0) = val;
}

void cellSet2(Value &c, keel::f64 r1, keel::f64 c1, const Value &val)
{
    const keel::usize r0 = checkIdx1Grow(r1);
    const keel::usize c0 = checkIdx1Grow(c1);
    if (c.isEmpty() || c.isUnset()) c = cells::create(r0 + 1u, c0 + 1u);
    const keel::usize coords[2] = {r0, c0};
    const keel::usize lin = cells::growTo(c, coords, 2);
    cells::atMut(c, lin) = val;
}

Value indexGet(const Value &arr, keel::ArrayRef<Value> subs)
{
    if (subs.empty()) return arr;
    if (subs.size() == 1u) {
        if (subs[0u].isLogical() && !subs[0u].isScalar()) {
            const auto mask = subs[0u].logicalSpan();
            return numkit::logicalIndex(arr, mask.data(), mask.size());
        }
        const keel::Array<keel::usize> idx = resolveSubListDim(subs[0u], arr.numel());
        return numkit::indexGet(arr, idx.data(), idx.size());
    }
    if (subs.size() == 2u) {
        const keel::Array<keel::usize> rIdx = resolveSubListDim(subs[0u], arr.dims().dim(0));
        const keel::Array<keel::usize> cIdx = resolveSubListDim(subs[1u], arr.dims().dim(1));
        return numkit::indexGet2D(arr, rIdx.data(), rIdx.size(), cIdx.data(), cIdx.size());
    }
    keel::Array<keel::Array<keel::usize>> owned;
    keel::Array<const keel::usize *>      ptrs;
    keel::Array<keel::usize>              counts;
    owned.reserve(subs.size());
    ptrs.reserve(subs.size());
    counts.reserve(subs.size());
    for (keel::usize d = 0u; d < subs.size(); ++d) {
        owned.push_back(resolveSubListDim(subs[d], arr.dims().dim(keel::as<keel::i32>(d))));
        ptrs.push_back(owned.back().data());
        counts.push_back(owned.back().size());
    }
    return numkit::indexGetND(arr, ptrs.data(), counts.data(), keel::as<keel::i32>(subs.size()));
}

void indexSet(Value &arr, keel::ArrayRef<Value> subs, const Value &val)
{
    if (subs.empty()) { arr = val; return; }
    if (subs.size() == 1u) {
        if (subs[0u].isLogical() && !subs[0u].isScalar()) {
            const auto mask = subs[0u].logicalSpan();
            numkit::logicalIndexSet(arr, mask.data(), mask.size(), val);
            return;
        }
        numkit::indexSet1D(arr, subs[0u], val);
        return;
    }
    if (subs.size() == 2u) {
        const keel::Array<keel::usize> rIdx = resolveSubListDim(subs[0u], arr.dims().dim(0));
        const keel::Array<keel::usize> cIdx = resolveSubListDim(subs[1u], arr.dims().dim(1));
        numkit::indexSet2D(arr, rIdx.data(), rIdx.size(), cIdx.data(), cIdx.size(), val);
        return;
    }
    keel::Array<keel::Array<keel::usize>> owned;
    keel::Array<const keel::usize *>      ptrs;
    keel::Array<keel::usize>              counts;
    owned.reserve(subs.size());
    ptrs.reserve(subs.size());
    counts.reserve(subs.size());
    for (keel::usize d = 0u; d < subs.size(); ++d) {
        owned.push_back(resolveSubListDim(subs[d], arr.dims().dim(keel::as<keel::i32>(d))));
        ptrs.push_back(owned.back().data());
        counts.push_back(owned.back().size());
    }
    numkit::indexSetND(arr, ptrs.data(), counts.data(), keel::as<keel::i32>(subs.size()), val);
}

void deleteIndex1D(Value &arr, const Value &sub)
{
    const keel::Array<keel::usize> idx = numkit::resolveIndices(sub, arr.numel());
    numkit::indexDelete(arr, idx.data(), idx.size());
}

bool dynEquals(const Value &a, const Value &b)
{
    if (a.isText() && b.isText())
        return a.toString() == b.toString();
    if (a.isScalar() && b.isScalar() && !a.isText() && !b.isText())
        return a.toScalar() == b.toScalar();
    return false;
}

keel::f64 endExtent(const Value &v, keel::usize dim0, bool linear) noexcept
{
    return keel::as<keel::f64>(linear ? v.numel() : v.dims().dim(keel::as<keel::i32>(dim0)));
}

bool isTruthy(const Value &v)
{
    if (v.isEmpty() || v.isUnset()) return false;
    if (v.isScalar()) return v.toBool();
    const keel::usize n = v.numel();
    for (keel::usize i = 0u; i < n; ++i) {
        if (v.isLogical()) {
            if (v.logicalSpan()[i] == 0u) return false;
        } else {
            if (elemAsDouble(v, i) == 0.0) return false;
        }
    }
    return true;
}

void dispValue(const Value &v)
{
    keel::println("{}", dispFormat(v));
}

} // namespace numkit::codegen::rt
