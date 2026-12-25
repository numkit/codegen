// codegen/src/transfer/reductions.cpp
//
// Transfer functions for reduction, set, sort, and vector-summary builtins.

#include <keel/array.h>
#include <keel/core.h>
#include <numkit/codegen/transfer.hpp>

namespace numkit::codegen {

namespace {

// [m, i] = max(x) / min(x): two outputs -- the extremum VALUE and its 1-based INDEX
// (both real scalar doubles). Typed concrete ONLY for a DOUBLE VECTOR, which the
// emitter lowers natively (a scan tracking the extremum + its position) in EVERY
// tier -- so the transfer and the always-native emit agree. A matrix/N-D or non-
// double operand -> Dynamic, which routes to the bridged multi-output path.
keel::Array<InferredType> maxMinMultiTransfer(keel::ArrayRef<ArgInfo> args)
{
    if ((args.size() != 1 && args.size() != 3) || !args[0].type.isConcrete())
        return {InferredType::dynamic(), InferredType::dynamic()};
    const ValueType dt = args[0].type.dtype;
    if (dt != ValueType::DOUBLE && dt != ValueType::SINGLE
        && dt != ValueType::COMPLEX && dt != ValueType::COMPLEX_SINGLE
        && dt != ValueType::LOGICAL && !isIntegerType(dt))
        return {InferredType::dynamic(), InferredType::dynamic()};
    const Shape &s = args[0].type.shape;
    if (args.size() == 3) {
        const bool is2D = (s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
                          || (s.kind == ShapeKind::NDims && s.nd.size() == 2);
        keel::usize dim = 0;
        if (is2D && args[2].constant.asDim(dim) && (dim == 1 || dim == 2))
            return {InferredType::concrete(dt, dim == 1 ? Shape::rowVector() : Shape::colVector()),
                    InferredType::concrete(ValueType::DOUBLE, dim == 1 ? Shape::rowVector() : Shape::colVector())};
        return {InferredType::dynamic(), InferredType::dynamic()};
    }
    switch (s.kind) {
    case ShapeKind::Scalar:
    case ShapeKind::RowVector:
    case ShapeKind::ColVector:
    case ShapeKind::Vector1D:
        return {InferredType::scalar(dt), InferredType::scalar(ValueType::DOUBLE)};
    case ShapeKind::KnownDims:
        if ((s.rows == 1 && s.cols >= 1) || (s.cols == 1 && s.rows >= 1))
            return {InferredType::scalar(dt), InferredType::scalar(ValueType::DOUBLE)};
        if (s.rows > 1 && s.cols > 1)
            return {InferredType::concrete(dt, Shape::rowVector()),
                    InferredType::concrete(ValueType::DOUBLE, Shape::rowVector())};
        return {InferredType::dynamic(), InferredType::dynamic()};
    case ShapeKind::NDims:
        if (s.nd.size() == 2)
            return {InferredType::concrete(dt, Shape::rowVector()),
                    InferredType::concrete(ValueType::DOUBLE, Shape::rowVector())};
        return {InferredType::dynamic(), InferredType::dynamic()};
    default: return {InferredType::dynamic(), InferredType::dynamic()};
    }
}

// [s, i] = sort(x[, dim][, 'ascend'|'descend'])
keel::Array<InferredType> sortMultiTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || args.size() > 3 || !args[0].type.isConcrete())
        return {InferredType::dynamic(), InferredType::dynamic()};
    const ValueType dt = args[0].type.dtype;
    const bool okDt = dt == ValueType::DOUBLE || dt == ValueType::SINGLE
                      || dt == ValueType::COMPLEX || dt == ValueType::COMPLEX_SINGLE
                      || dt == ValueType::LOGICAL
                      || dt == ValueType::INT8 || dt == ValueType::INT16 || dt == ValueType::INT32
                      || dt == ValueType::UINT8 || dt == ValueType::UINT16 || dt == ValueType::UINT32;
    if (!okDt) return {InferredType::dynamic(), InferredType::dynamic()};
    const Shape &sh = args[0].type.shape;
    const bool shapeOk = sh.kind == ShapeKind::Scalar || sh.kind == ShapeKind::RowVector
                         || sh.kind == ShapeKind::ColVector || sh.kind == ShapeKind::Vector1D
                         || (sh.kind == ShapeKind::KnownDims && sh.rows >= 1 && sh.cols >= 1)
                         || (sh.kind == ShapeKind::NDims && (sh.nd.size() == 2 || sh.nd.size() == 3));
    if (!shapeOk) return {InferredType::dynamic(), InferredType::dynamic()};
    keel::usize dim = 0;
    const bool isND3 = sh.kind == ShapeKind::NDims && sh.nd.size() == 3;
    const bool okDim = args.size() >= 2 && args[1].constant.asDim(dim)
                       && (dim == 1 || dim == 2 || (isND3 && dim == 3));
    const bool okArgs = (args.size() == 1)
                        || (args.size() == 2 && (args[1].type.dtype == ValueType::CHAR || okDim))
                        || (args.size() == 3 && okDim && args[2].type.dtype == ValueType::CHAR);
    if (!okArgs) return {InferredType::dynamic(), InferredType::dynamic()};
    return {args[0].type, InferredType::concrete(ValueType::DOUBLE, sh)};
}

// Binary set op (union / intersect / setdiff) over two 1-D DOUBLE vectors -> a sorted distinct
// 1-D DOUBLE result (runtime length -> Vector1D). Anything else -> Dynamic. Shared because the
// shape rule is identical; the per-op element selection lives in the emitter.
InferredType setopBinaryTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete()
        || args[0].type.dtype != ValueType::DOUBLE || args[1].type.dtype != ValueType::DOUBLE)
        return InferredType::dynamic();
    if (args[0].type.shape.isVector1D() && args[1].type.shape.isVector1D())
        return InferredType::concrete(ValueType::DOUBLE, Shape::vector1D());
    return InferredType::dynamic();
}

// ismember(a, b): a LOGICAL mask the shape of a -- tf(i) = a(i) is a member of b. v1: two 1-D
// DOUBLE vectors -> a 1-D LOGICAL result. (Only the SINGLE-output form; [tf,loc]=ismember has no
// addMulti entry, so it stays Dynamic/bridged -- and is the bridged-multi-output e2e exemplar.)
InferredType ismemberTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete()
        || args[0].type.dtype != ValueType::DOUBLE || args[1].type.dtype != ValueType::DOUBLE)
        return InferredType::dynamic();
    if (args[0].type.shape.isVector1D() && args[1].type.shape.isVector1D())
        return InferredType::concrete(ValueType::LOGICAL, Shape::vector1D());
    return InferredType::dynamic();
}

// median(x) / mode(x): a 1-D vector reduces to a scalar; a 2-D matrix reduces COLUMN-wise to a
// 1 x n row vector. Both are sort-based (exact, order-independent), so 2-D is native (unlike sum/
// mean, which stay bridged on the shared vectorReductionTransfer). A scalar / N-D -> Dynamic.
InferredType statColumnReduceTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete() || args[0].type.dtype != ValueType::DOUBLE)
        return InferredType::dynamic();
    const Shape &s = args[0].type.shape;
    switch (s.kind) {
    case ShapeKind::RowVector:
    case ShapeKind::ColVector:
    case ShapeKind::Vector1D:
        return InferredType::scalar(ValueType::DOUBLE);
    case ShapeKind::KnownDims:
        if ((s.rows == 1 && s.cols > 1) || (s.cols == 1 && s.rows > 1))
            return InferredType::scalar(ValueType::DOUBLE);
        if (s.rows > 1 && s.cols > 1)  // a true 2-D matrix -> column-wise -> 1 x n row vector
            return InferredType::concrete(ValueType::DOUBLE, Shape::rowVector());
        return InferredType::dynamic();
    case ShapeKind::NDims:
        if (s.nd.size() == 2) return InferredType::concrete(ValueType::DOUBLE, Shape::rowVector());
        return InferredType::dynamic();
    default: return InferredType::dynamic();
    }
}

// sortrows(A): sort the ROWS of a 2-D matrix in ascending lexicographic order -> same shape. v1: a
// true 2-D DOUBLE matrix (a vector/scalar/N-D -> Dynamic/bridged, so the emit never sees a non-2-D).
InferredType sortrowsTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete() || args[0].type.dtype != ValueType::DOUBLE)
        return InferredType::dynamic();
    const Shape &s = args[0].type.shape;
    if ((s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
        || (s.kind == ShapeKind::NDims && s.nd.size() == 2))
        return args[0].type;  // same shape (rows reordered)
    return InferredType::dynamic();
}

// [u, ia, ic] = unique(x): u = sorted distinct values; ia s.t. u = x(ia) (the FIRST occurrence,
// numkit default -- probed); ic s.t. x = u(ic). All three are 1-D DOUBLE vectors (u/ia length =
// #distinct, ic length = numel(x); all runtime -> Vector1D).
keel::Array<InferredType> uniqueMultiTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete() || args[0].type.dtype != ValueType::DOUBLE)
        return {InferredType::dynamic(), InferredType::dynamic(), InferredType::dynamic()};
    const Shape &sh = args[0].type.shape;
    const bool   ok = sh.isVector1D()
                    || (sh.kind == ShapeKind::KnownDims && sh.rows > 1 && sh.cols > 1)
                    || (sh.kind == ShapeKind::NDims && sh.nd.size() == 2);
    if (ok)
        return {InferredType::concrete(ValueType::DOUBLE, Shape::vector1D()),
                InferredType::concrete(ValueType::DOUBLE, Shape::vector1D()),
                InferredType::concrete(ValueType::DOUBLE, Shape::vector1D())};
    return {InferredType::dynamic(), InferredType::dynamic(), InferredType::dynamic()};
}

// [c, ia, ib] = intersect(a, b): c = sorted distinct common values; ia s.t. c = a(ia) (FIRST
// occurrence in a -- probed); ib s.t. c = b(ib) (first occurrence in b). All three 1-D DOUBLE
// (length = #common, runtime -> Vector1D). v1: two 1-D DOUBLE vectors; else Dynamic.
keel::Array<InferredType> intersectMultiTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete()
        || args[0].type.dtype != ValueType::DOUBLE || args[1].type.dtype != ValueType::DOUBLE)
        return {InferredType::dynamic(), InferredType::dynamic(), InferredType::dynamic()};
    if (args[0].type.shape.isVector1D() && args[1].type.shape.isVector1D())
        return {InferredType::concrete(ValueType::DOUBLE, Shape::vector1D()),
                InferredType::concrete(ValueType::DOUBLE, Shape::vector1D()),
                InferredType::concrete(ValueType::DOUBLE, Shape::vector1D())};
    return {InferredType::dynamic(), InferredType::dynamic(), InferredType::dynamic()};
}

// [c, ia] = setdiff(a, b): c = sorted distinct values of a not in b; ia s.t. c = a(ia) (FIRST
// occurrence in a). Both 1-D DOUBLE (length = #result). v1: two 1-D DOUBLE vectors; else Dynamic.
keel::Array<InferredType> setdiffMultiTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete()
        || args[0].type.dtype != ValueType::DOUBLE || args[1].type.dtype != ValueType::DOUBLE)
        return {InferredType::dynamic(), InferredType::dynamic()};
    if (args[0].type.shape.isVector1D() && args[1].type.shape.isVector1D())
        return {InferredType::concrete(ValueType::DOUBLE, Shape::vector1D()),
                InferredType::concrete(ValueType::DOUBLE, Shape::vector1D())};
    return {InferredType::dynamic(), InferredType::dynamic()};
}

// [u, ia, ib] = union(a, b): u = sorted distinct of [a b]; ia = the a-sourced first-occurrence
// indices (values whose first occurrence in the concatenation [a b] falls in the a part), ib = the
// b-sourced ones. |ia|+|ib| = |u| (3-output); the 2-output [u,ia] form drops ib (ia stays the
// a-sourced indices -- probed). All 1-D DOUBLE. v1: two 1-D DOUBLE vectors; else Dynamic.
keel::Array<InferredType> unionMultiTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete()
        || args[0].type.dtype != ValueType::DOUBLE || args[1].type.dtype != ValueType::DOUBLE)
        return {InferredType::dynamic(), InferredType::dynamic(), InferredType::dynamic()};
    if (args[0].type.shape.isVector1D() && args[1].type.shape.isVector1D())
        return {InferredType::concrete(ValueType::DOUBLE, Shape::vector1D()),
                InferredType::concrete(ValueType::DOUBLE, Shape::vector1D()),
                InferredType::concrete(ValueType::DOUBLE, Shape::vector1D())};
    return {InferredType::dynamic(), InferredType::dynamic(), InferredType::dynamic()};
}

// sum / prod / mean / max / min over a VECTOR (single-arg form) -> a scalar of
// the operand's dtype. The language reduces a matrix along a dim (-> a row vector) and
// max/min take a 2nd arg (elementwise) or a 2nd output (index) — only the
// vector->scalar single-output case is typed here (the common reduction); it is
// bridged to the runtime for the exact result (summation order, NaN handling).
// Matrix / N-D input, or a 2-arg call, -> Dynamic (the sound fallback).
InferredType vectorReductionTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const Shape &s = args[0].type.shape;
    switch (s.kind) {
    case ShapeKind::Scalar:
    case ShapeKind::RowVector:
    case ShapeKind::ColVector:
    case ShapeKind::Vector1D:
        return InferredType::scalar(args[0].type.dtype);
    case ShapeKind::KnownDims:
        if ((s.rows == 1 && s.cols >= 1) || (s.cols == 1 && s.rows >= 1))
            return InferredType::scalar(args[0].type.dtype);
        return InferredType::dynamic();
    default: return InferredType::dynamic();
    }
}

InferredType normTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt != ValueType::DOUBLE && dt != ValueType::SINGLE
        && dt != ValueType::COMPLEX && dt != ValueType::COMPLEX_SINGLE)
        return InferredType::dynamic();
    const Shape &s = args[0].type.shape;
    const bool okVec = s.kind == ShapeKind::Scalar || s.kind == ShapeKind::RowVector
                       || s.kind == ShapeKind::ColVector || s.kind == ShapeKind::Vector1D
                       || (s.kind == ShapeKind::KnownDims && (s.rows == 1 || s.cols == 1));
    if (!okVec) return InferredType::dynamic();
    const ValueType outDt = (dt == ValueType::SINGLE || dt == ValueType::COMPLEX_SINGLE)
                                ? ValueType::SINGLE
                                : ValueType::DOUBLE;
    return InferredType::scalar(outDt);
}

// sum / prod / mean: 1-arg over a vector -> scalar; 1-arg over a 2-D matrix -> 1-D vector
// (column-wise); 2-arg sum(A, dim) with a 2-D matrix and literal dim 1|2 -> 1-D vector.
InferredType sumProdMeanTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt != ValueType::DOUBLE && dt != ValueType::SINGLE
        && dt != ValueType::COMPLEX && dt != ValueType::COMPLEX_SINGLE)
        return InferredType::dynamic();
    const Shape &s    = args[0].type.shape;
    const bool   is2D = (s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
                      || (s.kind == ShapeKind::NDims && s.nd.size() == 2);
    if (args.size() == 1) {
        switch (s.kind) {
        case ShapeKind::Scalar:
        case ShapeKind::RowVector:
        case ShapeKind::ColVector:
        case ShapeKind::Vector1D:
            return InferredType::scalar(args[0].type.dtype);
        case ShapeKind::KnownDims:
            if ((s.rows == 1 && s.cols >= 1) || (s.cols == 1 && s.rows >= 1))
                return InferredType::scalar(args[0].type.dtype);
            if (is2D) return InferredType::concrete(args[0].type.dtype, Shape::rowVector());
            return InferredType::dynamic();
        case ShapeKind::NDims:
            if (is2D) return InferredType::concrete(args[0].type.dtype, Shape::rowVector());
            return InferredType::dynamic();
        default: return InferredType::dynamic();
        }
    }
    keel::usize dim = 0;
    if (args.size() == 2 && is2D && args[1].constant.asDim(dim) && (dim == 1 || dim == 2))
        return InferredType::concrete(args[0].type.dtype,
                                      dim == 1 ? Shape::rowVector() : Shape::colVector());
    return InferredType::dynamic();
}

// max / min: BOTH the 1-arg vector reduction (-> scalar, as vectorReductionTransfer) AND the
// 2-arg ELEMENTWISE form max(a,b) / min(a,b). 2-arg max/min ignore NaN (the result
// is the non-NaN operand) -- bit-identical to std::fmax/std::fmin, so the emitter lowers them
// via binaryMathStd (scalar) and the elementwise fill (arrays). REAL DOUBLE operands only
// (complex max is by magnitude; integer/single/object differ) -> else Dynamic (bridged). The
// 2-arg result is typed concrete ONLY for equal shapes or a scalar broadcast; any other shape
// mismatch (row vs col, vector vs matrix -> implicit expansion) -> Dynamic, so the
// runtime does the broadcast (never a wrong-shape miscompile). 3-arg max(x,[],dim) -> Dynamic.
InferredType maxMinTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    const bool okRedDt = dt == ValueType::DOUBLE || dt == ValueType::SINGLE
                         || dt == ValueType::COMPLEX || dt == ValueType::COMPLEX_SINGLE
                         || dt == ValueType::LOGICAL || isIntegerType(dt);
    if (!okRedDt) return InferredType::dynamic();
    if (args.size() == 1) {  // reduction
        switch (args[0].type.shape.kind) {
        case ShapeKind::Scalar:
        case ShapeKind::RowVector:
        case ShapeKind::ColVector:
        case ShapeKind::Vector1D:
            return InferredType::scalar(dt);
        case ShapeKind::KnownDims:
            if ((args[0].type.shape.rows == 1 && args[0].type.shape.cols >= 1)
                || (args[0].type.shape.cols == 1 && args[0].type.shape.rows >= 1))
                return InferredType::scalar(dt);
            if (args[0].type.shape.rows > 1 && args[0].type.shape.cols > 1)
                return InferredType::concrete(dt, Shape::rowVector());
            return InferredType::dynamic();
        case ShapeKind::NDims:
            if (args[0].type.shape.nd.size() == 2)
                return InferredType::concrete(dt, Shape::rowVector());
            return InferredType::dynamic();
        default: return InferredType::dynamic();
        }
    }
    if (args.size() == 2 && args[1].type.isConcrete()) {  // elementwise max(a,b) / min(a,b)
        const ValueType d0 = args[0].type.dtype, d1 = args[1].type.dtype;
        if ((d0 != ValueType::DOUBLE && d0 != ValueType::SINGLE)
            || (d1 != ValueType::DOUBLE && d1 != ValueType::SINGLE))
            return InferredType::dynamic();
        const ValueType outDt = (d0 == ValueType::SINGLE && d1 == ValueType::SINGLE)
                                    ? ValueType::SINGLE
                                    : ValueType::DOUBLE;
        const Shape &sa = args[0].type.shape, &sb = args[1].type.shape;
        if (sa.kind == ShapeKind::Unknown || sb.kind == ShapeKind::Unknown)
            return InferredType::dynamic();
        if (sa == sb)      return InferredType::concrete(outDt, sa);
        if (sa.isScalar()) return InferredType::concrete(outDt, sb);
        if (sb.isScalar()) return InferredType::concrete(outDt, sa);
        return InferredType::dynamic();
    }
    if (args.size() == 3) {
        const Shape &s     = args[0].type.shape;
        const bool   is2D  = (s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
                          || (s.kind == ShapeKind::NDims && s.nd.size() == 2);
        const bool   isND3 = s.kind == ShapeKind::NDims && s.nd.size() == 3;
        keel::usize  dim = 0;
        if (is2D && args[2].constant.asDim(dim) && (dim == 1 || dim == 2))
            return InferredType::concrete(dt, dim == 1 ? Shape::rowVector() : Shape::colVector());
        if (isND3 && args[2].constant.asDim(dim)) {
            if (dim == 1 || dim == 2)
                return InferredType::concrete(dt, Shape::ndShape({0, 0, 0}));
            if (dim == 3) return InferredType::concrete(dt, Shape::ndShape({0, 0}));
        }
    }
    return InferredType::dynamic();
}

// any / all: a VECTOR -> a LOGICAL scalar; a 2-D matrix -> a LOGICAL row vector (column-wise). The
// 2-arg any(A, dim) form with a 2-D matrix A and a LITERAL dim 1|2 -> a LOGICAL 1-D vector (dim 1
// -> 1 x n; dim 2 -> m x 1). The emitter lowers all to native inline loops. N-D / non-literal dim
// -> Dynamic.
InferredType anyAllTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || !args[0].type.isConcrete()) return InferredType::dynamic();
    const Shape &s    = args[0].type.shape;
    const bool   is2D = (s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
                      || (s.kind == ShapeKind::NDims && s.nd.size() == 2);
    if (args.size() == 1) {
        switch (s.kind) {
        case ShapeKind::Scalar:
        case ShapeKind::RowVector:
        case ShapeKind::ColVector:
        case ShapeKind::Vector1D:
            return InferredType::scalar(ValueType::LOGICAL);  // -> scalar
        default:
            if ((s.kind == ShapeKind::KnownDims)
                && ((s.rows == 1 && s.cols >= 1) || (s.cols == 1 && s.rows >= 1)))
                return InferredType::scalar(ValueType::LOGICAL);
            if (is2D) return InferredType::concrete(ValueType::LOGICAL, Shape::rowVector());  // col-wise
            return InferredType::dynamic();
        }
    }
    // any(A, dim) / all(A, dim): a 2-D matrix + a literal dim 1|2 -> a LOGICAL 1-D vector.
    keel::usize dim = 0;
    if (args.size() == 2 && is2D && args[1].constant.asDim(dim) && (dim == 1 || dim == 2))
        return InferredType::concrete(ValueType::LOGICAL,
                                      dim == 1 ? Shape::rowVector() : Shape::colVector());
    // rank-3 reduction: dim 1|2 keep the (non-trailing) singleton -> a LOGICAL rank-3; dim 3 removes
    // the trailing dim entirely -> a LOGICAL rank-2. Both output ranks are deterministic, so sound.
    const bool isND3 = s.kind == ShapeKind::NDims && s.nd.size() == 3;
    if (args.size() == 2 && isND3 && args[1].constant.asDim(dim)) {
        if (dim == 1 || dim == 2)
            return InferredType::concrete(ValueType::LOGICAL, Shape::ndShape({0, 0, 0}));
        if (dim == 3) return InferredType::concrete(ValueType::LOGICAL, Shape::ndShape({0, 0}));
    }
    return InferredType::dynamic();
}

// find(x) -> a 1-D DOUBLE vector of the 1-based positions of the nonzero
// elements. The length is runtime (-> Vector1D shape, still a buffer type); the
// emitter lowers it to a native filter loop.
InferredType findTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    switch (args[0].type.shape.kind) {
    case ShapeKind::Scalar:
    case ShapeKind::RowVector:
    case ShapeKind::ColVector:
    case ShapeKind::Vector1D:
    case ShapeKind::KnownDims:
    case ShapeKind::NDims:
        return InferredType::concrete(ValueType::DOUBLE, Shape::vector1D());
    case ShapeKind::Unknown:
        return InferredType::dynamic();
    }
    return InferredType::dynamic();
}

// diff(x) -> consecutive differences, a 1-D vector of length n-1 (runtime ->
// RowVector / ColVector / Vector1D) preserving the operand dtype.
InferredType diffTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || !args[0].type.isConcrete()) return InferredType::dynamic();
    const Shape &s     = args[0].type.shape;
    const bool   is2D  = (s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
                      || (s.kind == ShapeKind::NDims && s.nd.size() == 2);
    if (args.size() == 1) {
        switch (s.kind) {
        case ShapeKind::RowVector:
            return InferredType::concrete(args[0].type.dtype, Shape::rowVector());
        case ShapeKind::ColVector:
            return InferredType::concrete(args[0].type.dtype, Shape::colVector());
        case ShapeKind::Vector1D:
            return InferredType::concrete(args[0].type.dtype, Shape::vector1D());
        default:
            if (s.kind == ShapeKind::KnownDims && s.rows == 1 && s.cols > 1)
                return InferredType::concrete(args[0].type.dtype, Shape::rowVector());
            if (s.kind == ShapeKind::KnownDims && s.cols == 1 && s.rows > 1)
                return InferredType::concrete(args[0].type.dtype, Shape::colVector());
            if (is2D) return InferredType::concrete(args[0].type.dtype, Shape::ndShape({0, 0}));
            return InferredType::dynamic();
        }
    }
    const bool   isND3 = s.kind == ShapeKind::NDims && s.nd.size() == 3;
    keel::usize  order = 0, dim = 0;
    if (args.size() == 3 && args[1].constant.asDim(order) && order == 1
        && args[2].constant.asDim(dim)) {
        if (is2D && (dim == 1 || dim == 2))
            return InferredType::concrete(args[0].type.dtype, Shape::ndShape({0, 0}));
        if (isND3 && (dim == 1 || dim == 2))
            return InferredType::concrete(args[0].type.dtype, Shape::ndShape({0, 0, 0}));
    }
    return InferredType::dynamic();
}

// dot(a,b) -> scalar inner product (sum of a.*b for real). v1: two 1-D real
// DOUBLE vectors -> a DOUBLE scalar; the emitter lowers it to an accumulation
// loop. Anything else (complex needs conj, matrix, wrong arity) -> Dynamic.
InferredType dotTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete())
        return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt != args[1].type.dtype) return InferredType::dynamic();
    if (dt != ValueType::DOUBLE && dt != ValueType::SINGLE
        && dt != ValueType::COMPLEX && dt != ValueType::COMPLEX_SINGLE)
        return InferredType::dynamic();
    auto isVec = [](const Shape &s) {
        return s.isScalar() || s.isVector1D();
    };
    if (isVec(args[0].type.shape) && isVec(args[1].type.shape))
        return InferredType::scalar(dt);
    return InferredType::dynamic();
}

// sort(x) / sort(x, 'ascend'|'descend') -> same shape AND dtype as x.
InferredType sortTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || args.size() > 3 || !args[0].type.isConcrete()
        || args[0].type.shape.kind == ShapeKind::Unknown)
        return InferredType::dynamic();
    if (args.size() == 1) return args[0].type;  // sort(A): shape-preserving
    if (args.size() == 2 && args[1].type.dtype == ValueType::CHAR) return args[0].type;
    const bool  isND3 = args[0].type.shape.kind == ShapeKind::NDims
                     && args[0].type.shape.nd.size() == 3;
    keel::usize dim   = 0;
    const bool  okDim = isND3 && args[1].constant.asDim(dim) && (dim == 1 || dim == 2 || dim == 3);
    if (args.size() == 2 && okDim) return args[0].type;  // sort(A, dim)
    if (args.size() == 3 && okDim && args[2].type.dtype == ValueType::CHAR)
        return args[0].type;  // sort(A, dim, dir)
    return InferredType::dynamic();
}

// polyval(p, x) -> the polynomial with coefficients p (highest degree first)
// evaluated at each point of x, a DOUBLE result with the SAME shape as x.
InferredType polyvalTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete())
        return InferredType::dynamic();
    if (!args[0].type.shape.isVector1D() && !args[0].type.shape.isScalar())
        return InferredType::dynamic();
    if (args[1].type.shape.isVector1D())
        return InferredType::concrete(ValueType::DOUBLE, args[1].type.shape);
    return InferredType::dynamic();  // scalar / matrix x -> deferred
}

// cross(a, b): the 3-D vector cross product -> a 3-element vector (1-D DOUBLE).
InferredType crossTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete())
        return InferredType::dynamic();
    if (args[0].type.dtype != ValueType::DOUBLE || args[1].type.dtype != ValueType::DOUBLE)
        return InferredType::dynamic();
    if (args[0].type.shape.isVector1D() && args[1].type.shape.isVector1D())
        return InferredType::concrete(ValueType::DOUBLE, Shape::vector1D());
    return InferredType::dynamic();
}

// trace(A): the sum of the diagonal of a 2-D matrix -> a DOUBLE scalar.
InferredType traceTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    if (args[0].type.shape.kind == ShapeKind::KnownDims) return InferredType::scalar(ValueType::DOUBLE);
    return InferredType::dynamic();
}

// diag(A): the diagonal of a 2-D matrix as a 1-D vector (ColVector), or diag(v[,k]) -> N x N matrix.
InferredType diagTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || args.size() > 2 || !args[0].type.isConcrete())
        return InferredType::dynamic();
    if (args[0].type.shape.kind == ShapeKind::KnownDims)
        return args.size() == 1 ? InferredType::concrete(args[0].type.dtype, Shape::colVector())
                                : InferredType::dynamic();
    switch (args[0].type.shape.kind) {
    case ShapeKind::RowVector:
    case ShapeKind::ColVector:
    case ShapeKind::Vector1D:
        if (args.size() == 2
            && (!args[1].constant.isKnown() || args[1].constant.value < 0.0
                || args[1].constant.value != keel::floor(args[1].constant.value)))
            return InferredType::dynamic();
        return InferredType::concrete(args[0].type.dtype, Shape::ndShape({0, 0}));
    default:
        return InferredType::dynamic();
    }
}

// unique(x) -> the sorted distinct values, a 1-D vector of runtime length (-> Vector1D
// shape) preserving the operand dtype.
InferredType uniqueTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    switch (args[0].type.shape.kind) {
    case ShapeKind::Scalar:
    case ShapeKind::RowVector:
    case ShapeKind::ColVector:
    case ShapeKind::Vector1D:
        return InferredType::concrete(args[0].type.dtype, Shape::vector1D());
    case ShapeKind::KnownDims:
        if (args[0].type.shape.rows >= 1 && args[0].type.shape.cols >= 1)
            return InferredType::concrete(args[0].type.dtype, Shape::vector1D());
        return InferredType::dynamic();
    case ShapeKind::NDims:
        if (args[0].type.shape.nd.size() == 2)
            return InferredType::concrete(args[0].type.dtype, Shape::vector1D());
        return InferredType::dynamic();
    default: return InferredType::dynamic();
    }
}

} // namespace

void registerReductionTransfers(TransferRegistry &reg)
{
    reg.addMulti("max", maxMinMultiTransfer);  // [m,i]=max(x) -> {value, 1-based index}
    reg.addMulti("min", maxMinMultiTransfer);  // [m,i]=min(x) -> {value, 1-based index}
    reg.addMulti("sort", sortMultiTransfer);   // [s,i]=sort(x) -> {sorted values, permutation}
    reg.addMulti("unique", uniqueMultiTransfer);  // [u,ia,ic]=unique(x) -> {distinct, first-idx, map}
    reg.addMulti("intersect", intersectMultiTransfer);  // [c,ia,ib]=intersect(a,b) -> {common, a-idx, b-idx}
    reg.addMulti("setdiff", setdiffMultiTransfer);  // [c,ia]=setdiff(a,b) -> {a-not-in-b, a-idx}
    reg.addMulti("union", unionMultiTransfer);  // [u,ia,ib]=union(a,b) -> {distinct, a-idx, b-idx}
    for (const keel::StringRef n : {"sum", "prod", "mean"})
        reg.add(n, sumProdMeanTransfer);
    reg.add("norm", normTransfer);
    for (const keel::StringRef n : {"std", "var", "trapz"})
        reg.add(n, vectorReductionTransfer);
    reg.add("median", statColumnReduceTransfer);
    reg.add("mode", statColumnReduceTransfer);
    reg.add("max", maxMinTransfer);
    reg.add("min", maxMinTransfer);
    for (const keel::StringRef n : {"any", "all"})  // vector -> LOGICAL scalar (native inline loop)
        reg.add(n, anyAllTransfer);
    reg.add("find", findTransfer);  // vector -> 1-D DOUBLE positions (native filter loop)
    reg.add("diff", diffTransfer);  // vector -> 1-D differences, length n-1 (native loop)
    reg.add("dot", dotTransfer);    // (vec, vec) -> DOUBLE scalar inner product (native loop)
    reg.add("diag", diagTransfer);  // diag(A) -> the diagonal of a matrix as a 1-D vector
    reg.add("trace", traceTransfer);  // trace(A) -> sum of the diagonal (DOUBLE scalar)
    reg.add("cross", crossTransfer);  // cross(a,b) -> the 3-D cross product (1-D, len 3)
    reg.add("unique", uniqueTransfer);  // x -> sorted distinct 1-D (native sort + dedup)
    reg.add("union", setopBinaryTransfer);      // union(a,b) -> sorted distinct of [a b]
    reg.add("intersect", setopBinaryTransfer);  // intersect(a,b) -> sorted distinct common values
    reg.add("setdiff", setopBinaryTransfer);    // setdiff(a,b) -> sorted distinct of a not in b
    reg.add("ismember", ismemberTransfer);      // tf=ismember(a,b) -> LOGICAL mask (a in b)
    reg.add("sortrows", sortrowsTransfer);      // sortrows(A) -> rows sorted lexicographically
    reg.add("polyval", polyvalTransfer);  // (p, x) -> p evaluated at x, shape of x (Horner)
    reg.add("sort", sortTransfer);  // sort(x[, 'ascend'|'descend']) -> same shape (native std::sort)
}

} // namespace numkit::codegen
