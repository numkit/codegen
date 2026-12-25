// codegen/src/transfer/shape.cpp
//
// Transfer functions for shape-query, structural, and string-format builtins.

#include <keel/array.h>
#include <keel/core.h>
#include <numkit/codegen/transfer.hpp>

namespace numkit::codegen {

namespace {

// numel / length / ndims: always a scalar double count.
InferredType countTransfer(keel::ArrayRef<ArgInfo> /*args*/)
{
    return InferredType::scalar(ValueType::DOUBLE);
}

// size(A, dim) -> a scalar double (one dimension). size(A) (no dim) -> a
// 1 x rank row vector of the dim sizes. rank follows language rules: 2 for a scalar /
// vector / matrix, the array's rank for N-D. Unknown shape -> unknown rank ->
// Dynamic (the sound fallback). The VALUES are filled by the emitter; this
// transfer only fixes the result SHAPE (1 x rank).
InferredType sizeTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() == 2) return InferredType::scalar(ValueType::DOUBLE);  // size(A, dim)
    if (args.size() != 1) return InferredType::dynamic();
    const Shape &sh = args[0].type.shape;
    keel::usize  rank = 0;
    switch (sh.kind) {
    case ShapeKind::Scalar:
    case ShapeKind::RowVector:
    case ShapeKind::ColVector:
    case ShapeKind::Vector1D:
    case ShapeKind::KnownDims: rank = 2; break;  // scalars / vectors / matrices are 2-D
    case ShapeKind::NDims:     rank = sh.nd.size(); break;
    case ShapeKind::Unknown:   return InferredType::dynamic();  // unknown rank -> sound fallback
    }
    return InferredType::concrete(ValueType::DOUBLE, Shape::dims(1, rank));  // 1 x rank row
}

// [r, c] = size(A): the two-output size idiom. Both outputs are real scalar
// doubles (r = rows, c = the trailing dims folded). size is variadic, but
// applyMulti is nargout-blind, so v1 models exactly the supported two-output
// arity; the emitter computes the VALUES (folding the trailing dims into c)
// and refuses other nargout. Modelling only the supported shape keeps the
// fallback sound (an unsupported arity -> Dynamic / explicit refusal).
keel::Array<InferredType> sizeMultiTransfer(keel::ArrayRef<ArgInfo> /*args*/)
{
    return {InferredType::scalar(ValueType::DOUBLE), InferredType::scalar(ValueType::DOUBLE)};
}

// transpose (A.') / ctranspose (A'): swap the two dimensions. A row becomes a
// column and vice-versa; a matrix's dims swap; a scalar is unchanged. The
// dtype is preserved (ctranspose conjugates the VALUES of a complex operand
// but the type stays complex; the conjugation is emitted, not inferred). N-D
// transpose is undefined in the language -> Dynamic (the sound fallback). Shared by
// both operators since the shape rule is identical.
InferredType transposeTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1) return InferredType::dynamic();
    const InferredType &t = args[0].type;
    if (!t.isConcrete()) return InferredType::dynamic();
    switch (t.shape.kind) {
    case ShapeKind::Scalar:    return InferredType::concrete(t.dtype, Shape::scalar());
    case ShapeKind::RowVector: return InferredType::concrete(t.dtype, Shape::colVector());
    case ShapeKind::ColVector: return InferredType::concrete(t.dtype, Shape::rowVector());
    case ShapeKind::Vector1D:  return InferredType::concrete(t.dtype, Shape::vector1D());
    case ShapeKind::KnownDims:
        return InferredType::concrete(t.dtype, Shape::dims(t.shape.cols, t.shape.rows));
    case ShapeKind::NDims:
        // A rank-2 matrix (incl. a runtime-dim 2-D) -> swap the two dims. ndShape keeps
        // it NDims when a dim is runtime, or canonicalises to KnownDims if both are now
        // known. A true N-D (rank>=3) transpose is undefined -> Dynamic.
        if (t.shape.nd.size() == 2)
            return InferredType::concrete(t.dtype,
                                          Shape::ndShape({t.shape.nd[1], t.shape.nd[0]}));
        return InferredType::dynamic();
    case ShapeKind::Unknown: return InferredType::dynamic();
    }
    return InferredType::dynamic();
}

// rot90(A): rotate a 2-D matrix 90 degrees -> the dims SWAP (m x n -> n x m), like
// transpose. Only the 1-arg matrix forms are typed (KnownDims rank-2 / NDims rank-2); a
// vector / scalar / the rot90(A,k) 2-arg form -> Dynamic (bridged) -- the emit handles the
// 1-arg 2-D case only.
InferredType rot90Transfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || args.size() > 2 || !args[0].type.isConcrete())
        return InferredType::dynamic();
    const Shape &s = args[0].type.shape;
    // 90/270-degree rotations swap the first two dims; 0/180 keep the shape.
    auto swapped = [&]() -> InferredType {
        if (s.kind == ShapeKind::KnownDims)
            return InferredType::concrete(args[0].type.dtype, Shape::dims(s.cols, s.rows));
        if (s.kind == ShapeKind::NDims && s.nd.size() == 2)
            return InferredType::concrete(args[0].type.dtype, Shape::ndShape({s.nd[1], s.nd[0]}));
        if (s.kind == ShapeKind::NDims && s.nd.size() == 3)  // rank-3: per-page, dim 3 fixed
            return InferredType::concrete(args[0].type.dtype,
                                          Shape::ndShape({s.nd[1], s.nd[0], s.nd[2]}));
        return InferredType::dynamic();
    };
    auto same = [&]() -> InferredType {
        if (s.kind == ShapeKind::KnownDims
            || (s.kind == ShapeKind::NDims && (s.nd.size() == 2 || s.nd.size() == 3)))
            return args[0].type;
        return InferredType::dynamic();
    };
    if (args.size() == 1) return swapped();  // rot90(A) -> 90 CCW
    // rot90(A, k) with a non-negative LITERAL k: k%4 == 0/2 keeps the shape, 1/3 swaps it. A
    // non-literal / negative k -> Dynamic (bridged).
    if (!args[1].constant.isKnown() || args[1].constant.value < 0) return InferredType::dynamic();
    const keel::usize r = keel::as<keel::usize>(args[1].constant.value) % 4;
    return (r == 0 || r == 2) ? same() : swapped();
}

// kron(A,B): Kronecker product. A m x n, B p x q -> (m*p) x (n*q). Both operands must be
// 2-D matrices (KnownDims rank-2 or runtime-dim NDims rank-2), DOUBLE; the result is a
// runtime-dim 2-D (ndShape({0,0})). Vector / scalar / non-DOUBLE operands -> Dynamic
// (bridged); kron ships in the linalg toolbox, so the bridge handles those.
InferredType kronTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete())
        return InferredType::dynamic();
    auto isMat = [](const Shape &s) {
        return (s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
               || (s.kind == ShapeKind::NDims && s.nd.size() == 2);
    };
    if (isMat(args[0].type.shape) && isMat(args[1].type.shape)
        && args[0].type.dtype == ValueType::DOUBLE && args[1].type.dtype == ValueType::DOUBLE)
        return InferredType::concrete(ValueType::DOUBLE, Shape::ndShape({0, 0}));
    return InferredType::dynamic();
}

// cat(dim, A, B): concatenate along dim -- dim==1 vertical (like [A;B]), dim==2 horizontal
// (like [A B]). v1: a LITERAL dim 1|2 and exactly two 2-D DOUBLE matrix operands -> a
// runtime-dim 2-D result (ndShape({0,0})). A runtime dim / >2 operands / vector / non-DOUBLE
// -> Dynamic (bridged).
InferredType catTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() < 3) return InferredType::dynamic();  // dim + >=2 arrays
    keel::usize dim = 0;
    if (!args[0].constant.asDim(dim) || dim < 1 || dim > 4) return InferredType::dynamic();
    auto isMat = [](const Shape &s) {
        return (s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
               || (s.kind == ShapeKind::NDims && s.nd.size() == 2);
    };
    // dim 1/2 -> a rank-2 result (vert/horz concat) of two 2-D matrices. dim 3 -> a rank-3
    // result, dim 4 -> a rank-4 result: stack/append along the (new) trailing dim (a contiguous
    // buffer append). dim 3 accepts 2-D OR rank-3 operands; dim 4 accepts rank-3 OR rank-4.
    auto okDim3 = [](const Shape &s) {
        return (s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
               || (s.kind == ShapeKind::NDims && (s.nd.size() == 2 || s.nd.size() == 3));
    };
    auto okDim4 = [](const Shape &s) {
        return s.kind == ShapeKind::NDims && (s.nd.size() == 3 || s.nd.size() == 4);
    };
    // N-operand (>2) cat is supported for dim 3 AND dim 4 -- the trailing-dim contiguous
    // append (M = op0 slabs ++ op1 slabs ++ ...), which generalizes cleanly to any operand
    // count. dim 3: every operand 2-D or rank-3 DOUBLE -> a rank-3 result; dim 4: every operand
    // rank-3 or rank-4 DOUBLE -> a rank-4 result. dim 1/2 with >2 operands stay Dynamic
    // (bridged): the [A B C]/[A;B;C] bracket forms already cover those.
    if (args.size() > 3) {
        if (dim != 3 && dim != 4) return InferredType::dynamic();
        for (keel::usize i = 1; i < args.size(); ++i) {
            const bool shapeOk = dim == 3 ? okDim3(args[i].type.shape) : okDim4(args[i].type.shape);
            if (!(args[i].type.isConcrete() && args[i].type.dtype == ValueType::DOUBLE && shapeOk))
                return InferredType::dynamic();
        }
        return InferredType::concrete(
            ValueType::DOUBLE, Shape::ndShape(keel::Array<keel::usize>(dim == 4 ? 4 : 3, 0)));
    }
    const bool bothOk = dim == 4 ? (okDim4(args[1].type.shape) && okDim4(args[2].type.shape))
                        : dim == 3 ? (okDim3(args[1].type.shape) && okDim3(args[2].type.shape))
                                   : (isMat(args[1].type.shape) && isMat(args[2].type.shape));
    if (args[1].type.isConcrete() && args[2].type.isConcrete() && bothOk
        && args[1].type.dtype == ValueType::DOUBLE && args[2].type.dtype == ValueType::DOUBLE)
        return InferredType::concrete(
            ValueType::DOUBLE, Shape::ndShape(keel::Array<keel::usize>(dim == 4 ? 4 : dim == 3 ? 3
                                                                                              : 2,
                                                                       0)));
    return InferredType::dynamic();
}

// permute(A, perm): reorder A's dimensions per the permutation vector. The result has the SAME
// RANK as A, with its dims permuted -- all runtime (the actual permuted dims need perm's literal
// VALUES, which the emit reads; the transfer only fixes the rank). So a rank-r A -> an NDims of
// rank r with all-runtime dims (ndShape of r zeros). v1: a DOUBLE A that is NDims (rank>=2) or a
// KnownDims 2-D (rank 2), and a vector perm. A scalar/1-D A, a non-vector perm, or a non-DOUBLE
// operand -> Dynamic (bridged). (A LITERAL perm is enforced at emit; a runtime perm -> refusal.)
InferredType permuteTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete())
        return InferredType::dynamic();
    if (args[0].type.dtype != ValueType::DOUBLE) return InferredType::dynamic();
    keel::usize rank = 0;
    if (args[0].type.shape.kind == ShapeKind::NDims) rank = args[0].type.shape.nd.size();
    else if (args[0].type.shape.kind == ShapeKind::KnownDims) rank = 2;
    else return InferredType::dynamic();  // scalar / vector -> permute is ~no-op, bridge
    if (!args[1].type.shape.isVector1D() && args[1].type.shape.kind != ShapeKind::KnownDims)
        return InferredType::dynamic();
    return InferredType::concrete(ValueType::DOUBLE,
                                  Shape::ndShape(keel::Array<keel::usize>(rank, 0)));
}

// strcmp(a,b) -> a LOGICAL scalar (true iff the two arrays are identical: same
// length AND elementwise equal). v1: two concrete array args -> LOGICAL scalar;
// the emitter lowers it to a length + elementwise compare.
InferredType strcmpTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2 || !args[0].type.isConcrete() || !args[1].type.isConcrete())
        return InferredType::dynamic();
    if (args[0].type.shape.kind == ShapeKind::Unknown
        || args[1].type.shape.kind == ShapeKind::Unknown)
        return InferredType::dynamic();
    return InferredType::scalar(ValueType::LOGICAL);
}

// Single-arg type/shape query predicates (isempty / isscalar / isreal): always a
// LOGICAL scalar for a concrete arg.
InferredType logicalQueryTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    if (args[0].type.shape.kind == ShapeKind::Unknown) return InferredType::dynamic();
    return InferredType::scalar(ValueType::LOGICAL);
}

// circshift(x, k) -> same shape AND dtype as x.
InferredType circshiftTransfer(keel::ArrayRef<ArgInfo> args)
{
    if ((args.size() != 2 && args.size() != 3) || !args[0].type.isConcrete()
        || args[0].type.shape.kind == ShapeKind::Unknown)
        return InferredType::dynamic();
    if (args[1].type.isConcrete() && args[1].type.shape.kind != ShapeKind::Scalar)
        return InferredType::dynamic();
    if (args.size() == 3) {
        if (!args[2].constant.isKnown()) return InferredType::dynamic();
        const keel::f64 d     = args[2].constant.value;
        const bool   isND3 = args[0].type.shape.kind == ShapeKind::NDims
                          && args[0].type.shape.nd.size() == 3;
        if (!(d == 1.0 || d == 2.0 || (d == 3.0 && isND3)))
            return InferredType::dynamic();
    }
    return args[0].type;
}

InferredType identityShapeTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()
        || args[0].type.shape.kind == ShapeKind::Unknown)
        return InferredType::dynamic();
    return args[0].type;
}

InferredType trilTriuTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || args.size() > 2 || !args[0].type.isConcrete()
        || args[0].type.shape.kind == ShapeKind::Unknown)
        return InferredType::dynamic();
    return args[0].type;
}

InferredType identityShape1or2Transfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || args.size() > 2 || !args[0].type.isConcrete()
        || args[0].type.shape.kind == ShapeKind::Unknown)
        return InferredType::dynamic();
    return args[0].type;
}

InferredType num2strTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    if (args[0].type.shape.isScalar() || args[0].type.shape.isVector1D())
        return InferredType::concrete(ValueType::CHAR, Shape::rowVector());
    return InferredType::dynamic();
}

InferredType sprintfTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.empty() || !args[0].type.isConcrete()
        || args[0].type.shape.kind == ShapeKind::Unknown)
        return InferredType::dynamic();
    if (args[0].type.dtype != ValueType::CHAR) return InferredType::dynamic();
    for (const auto &a : args)
        if (a.type.isConcrete() && a.type.shape.kind == ShapeKind::Unknown)
            return InferredType::dynamic();
    return InferredType::concrete(ValueType::CHAR, Shape::rowVector());
}

} // namespace

void registerShapeTransfers(TransferRegistry &reg)
{
    reg.add("numel", countTransfer);
    reg.add("length", countTransfer);
    reg.add("ndims", countTransfer);
    reg.add("size", sizeTransfer);
    reg.addMulti("size", sizeMultiTransfer);
    reg.add("transpose", transposeTransfer);   // A.'
    reg.add("ctranspose", transposeTransfer);  // A'
    reg.add("rot90", rot90Transfer);           // rot90(A) -> 90deg rotation (dims swap)
    reg.add("kron", kronTransfer);             // kron(A,B) -> Kronecker product (mp x nq)
    reg.add("cat", catTransfer);               // cat(dim,A,B) literal dim -> vert/horz concat
    reg.add("permute", permuteTransfer);        // permute(A,perm) -> A's dims reordered (same rank)
    reg.add("strcmp", strcmpTransfer);  // (arr, arr) -> LOGICAL scalar string equality (native)
    reg.add("circshift", circshiftTransfer);  // (x, k) -> same shape (native circular shift)
    for (const keel::StringRef n : {"isempty", "isscalar", "isreal", "isrow", "iscolumn", "isvector"})
        reg.add(n, logicalQueryTransfer);
    for (const keel::StringRef n : {"isnumeric", "isfloat", "isinteger", "ischar", "islogical"})
        reg.add(n, logicalQueryTransfer);
    for (const keel::StringRef n : {"fliplr", "flipud", "gradient"})
        reg.add(n, identityShapeTransfer);  // strict 1-arg
    for (const keel::StringRef n : {"flip", "cumsum", "cumprod", "cummax", "cummin"})
        reg.add(n, identityShape1or2Transfer);
    reg.add("tril", trilTriuTransfer);  // tril(A[, k]) -- same shape, optional diag offset
    reg.add("triu", trilTriuTransfer);  // triu(A[, k])
    for (const keel::StringRef n : {"upper", "lower"})  // char case transform (native, same shape)
        reg.add(n, identityShapeTransfer);
    reg.add("num2str", num2strTransfer);  // num2str(scalar/vec) -> CHAR row (bridged; G3)
    reg.add("sprintf", sprintfTransfer);  // sprintf(fmt, args) -> CHAR row (bridged; G3b)
}

} // namespace numkit::codegen
