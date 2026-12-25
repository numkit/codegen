// codegen/src/transfer/elementwise.cpp
//
// Transfer functions for the elementwise family: arithmetic and
// comparison/logical binary operators, sign-preserving unary operators,
// real-preserving elementwise math (sin/cos/exp/…), and abs. These share
// two mechanisms — dtype promotion (language class rules) and shape
// broadcast.
//
// SOUNDNESS CONTRACT (DESIGN.md §10): every transfer over-approximates —
// the runtime type must be ⊑ the predicted type. A transfer claims a
// precise dtype only on the sub-domain where the operation is provably
// closed over it; elsewhere it returns Dynamic. In particular `power` is
// NOT closed over the reals ((-2)^0.5 is complex), so it is real only for
// a provably-integer exponent and Dynamic otherwise.
//
// Deferred / conservative (documented):
//   * full implicit-expansion broadcast with singleton dims (today:
//     equal-or-scalar shapes are precise, other mismatches -> Unknown);
//   * mtimes matrix shapes beyond the scalar and known-dims cases;
//   * can-go-complex math (sqrt/log/asin/…): NOT registered, so they fall
//     back to Dynamic — sound, because sqrt of a possibly-negative real
//     is complex in the language and must not be mistyped as real.

#include <keel/math.h>
#include <numkit/codegen/transfer.hpp>


namespace numkit::codegen {

namespace {

// Arithmetic class promotion (the common cases):
//   any complex            -> complex
//   any integer            -> that integer (integer dominates double)
//   any single             -> single
//   else (double/logical/char under arithmetic) -> double
ValueType promoteArith(ValueType a, ValueType b)
{
    if (a == ValueType::COMPLEX || b == ValueType::COMPLEX
        || a == ValueType::COMPLEX_SINGLE || b == ValueType::COMPLEX_SINGLE) {
        const bool scx = (a == ValueType::SINGLE || a == ValueType::COMPLEX_SINGLE
                          || b == ValueType::SINGLE || b == ValueType::COMPLEX_SINGLE);
        return scx ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
    }
    if (isIntegerType(a)) return a;
    if (isIntegerType(b)) return b;
    if (a == ValueType::SINGLE || b == ValueType::SINGLE) return ValueType::SINGLE;
    return ValueType::DOUBLE;
}

// Mixed distinct integer types (int8 + int16) are an error in the reference engine —
// the caller can't soundly type the result.
bool mixedDistinctIntegers(ValueType a, ValueType b)
{
    return isIntegerType(a) && isIntegerType(b) && a != b;
}

bool isEmpty0x0Shape(const Shape &s)
{
    return s.kind == ShapeKind::KnownDims && s.rows == 0 && s.cols == 0;
}

// Shape broadcast: equal shapes pass through, a scalar takes the other
// operand's shape, and a 2-D matrix paired with a compatible 1-D vector
// (implicit expansion) takes the 2-D matrix's shape; any incompatible
// mismatch collapses to Unknown.
Shape broadcastShape(const Shape &a, const Shape &b)
{
    if (a == b) return a;
    if (a.isScalar()) return b;
    if (b.isScalar()) return a;
    if (isEmpty0x0Shape(a) && b.kind != ShapeKind::Unknown) return b;
    if (isEmpty0x0Shape(b) && a.kind != ShapeKind::Unknown) return a;
    auto is1DRow = [](const Shape &s) {
        return s.kind == ShapeKind::RowVector
               || (s.kind == ShapeKind::KnownDims && s.rows == 1 && s.cols > 1);
    };
    auto is1DCol = [](const Shape &s) {
        return s.kind == ShapeKind::ColVector
               || (s.kind == ShapeKind::KnownDims && s.cols == 1 && s.rows > 1);
    };
    if (is1DRow(a) && is1DRow(b) && (a.kind == ShapeKind::RowVector || b.kind == ShapeKind::RowVector))
        return Shape::rowVector();
    if (is1DCol(a) && is1DCol(b) && (a.kind == ShapeKind::ColVector || b.kind == ShapeKind::ColVector))
        return Shape::colVector();
    if ((a.kind == ShapeKind::Vector1D && b.isVector1D())
        || (b.kind == ShapeKind::Vector1D && a.isVector1D())) {
        // When orientation is erased on at least one operand, elementwise vector ops stay
        // 1-D only when both are orientation-erased (handled above by a == b); a RowVector vs
        // ColVector could implicit-expand to 2-D, so fall through to Unknown.
    }
    auto canBroadcast2DVec = [](const Shape &m, const Shape &v) -> bool {
        if (m.kind == ShapeKind::KnownDims && m.rows > 1 && m.cols > 1) {
            if (v.kind == ShapeKind::RowVector || v.kind == ShapeKind::ColVector)
                return true;
            if (v.kind == ShapeKind::KnownDims) {
                if (v.rows == 1 && v.cols == m.cols) return true;
                if (v.cols == 1 && v.rows == m.rows) return true;
            }
            if (v.kind == ShapeKind::NDims && v.nd.size() == 2
                && (v.nd[0] == 0 || v.nd[0] == m.rows)
                && (v.nd[1] == 0 || v.nd[1] == m.cols))
                return true;
            return false;
        }
        if (m.kind == ShapeKind::NDims && m.nd.size() == 2) {
            if (v.kind == ShapeKind::RowVector || v.kind == ShapeKind::ColVector)
                return true;
            if (v.kind == ShapeKind::KnownDims) {
                if (v.rows == 1 && (m.nd[1] == 0 || v.cols == m.nd[1])) return true;
                if (v.cols == 1 && (m.nd[0] == 0 || v.rows == m.nd[0])) return true;
            }
            if (v.kind == ShapeKind::NDims && v.nd.size() == 2) {
                if (v.nd[0] == 1 && (m.nd[1] == 0 || v.nd[1] == 0 || v.nd[1] == m.nd[1])) return true;
                if (v.nd[1] == 1 && (m.nd[0] == 0 || v.nd[0] == 0 || v.nd[0] == m.nd[0])) return true;
            }
            return false;
        }
        return false;
    };
    if (canBroadcast2DVec(a, b)) return a;
    if (canBroadcast2DVec(b, a)) return b;
    return Shape::unknown();
}

// a + b / a .* b / … — promote dtype, broadcast shape.
InferredType arithmeticBinaryTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2) return InferredType::dynamic();
    const InferredType &a = args[0].type, &b = args[1].type;
    if (!a.isConcrete() || !b.isConcrete()) return InferredType::dynamic();
    // An object operand: the operator may be overloaded by the class, so
    // the result type is the class method's, not a numeric promotion ->
    // Dynamic (sound; never claim 'double' for obj OP obj).
    if (a.dtype == ValueType::OBJECT || b.dtype == ValueType::OBJECT)
        return InferredType::dynamic();
    if (mixedDistinctIntegers(a.dtype, b.dtype)) return InferredType::dynamic();
    const ValueType dt = promoteArith(a.dtype, b.dtype);
    return InferredType::concrete(dt, broadcastShape(a.shape, b.shape));
}

// a * b / a ^ b — matrix forms. Scalar operand(s) behave elementwise
// (scalar * X -> X's shape); matrix * matrix -> rows(a) x cols(b) when
// both dims are known; otherwise Unknown shape (dtype still promoted).
InferredType mtimesTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2) return InferredType::dynamic();
    const InferredType &a = args[0].type, &b = args[1].type;
    if (!a.isConcrete() || !b.isConcrete()) return InferredType::dynamic();
    // An object operand: the operator may be overloaded by the class, so
    // the result type is the class method's, not a numeric promotion ->
    // Dynamic (sound; never claim 'double' for obj OP obj).
    if (a.dtype == ValueType::OBJECT || b.dtype == ValueType::OBJECT)
        return InferredType::dynamic();
    if (mixedDistinctIntegers(a.dtype, b.dtype)) return InferredType::dynamic();
    const ValueType dt = promoteArith(a.dtype, b.dtype);
    if (a.shape.isScalar()) return InferredType::concrete(dt, b.shape);
    if (b.shape.isScalar()) return InferredType::concrete(dt, a.shape);
    if (isEmpty0x0Shape(a.shape) && b.shape.kind != ShapeKind::Unknown)
        return InferredType::concrete(dt, b.shape);
    if (isEmpty0x0Shape(b.shape) && a.shape.kind != ShapeKind::Unknown)
        return InferredType::concrete(dt, a.shape);
    if (a.shape.kind == ShapeKind::KnownDims && b.shape.kind == ShapeKind::KnownDims)
        return InferredType::concrete(dt, Shape::dims(a.shape.rows, b.shape.cols));
    // matrix * matrix where at least one operand carries a RUNTIME dim (an NDims rank-2,
    // e.g. a runtime-dim 2-D matrix) -> a runtime-dim m x n result. m = rows(a), n =
    // cols(b); a 0 marks a runtime dim. ndShape keeps it NDims while a dim is runtime
    // (the both-KnownDims case returned just above). matrix*vector / col*row outer
    // product fall to their own cases below.
    {
        auto rank2 = [](const Shape &s) {
            return (s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
                   || (s.kind == ShapeKind::NDims && s.nd.size() == 2);
        };
        auto rowsOf = [](const Shape &s) {
            return s.kind == ShapeKind::KnownDims ? s.rows : s.nd[0];
        };
        auto colsOf = [](const Shape &s) {
            return s.kind == ShapeKind::KnownDims ? s.cols : s.nd[1];
        };
        if (rank2(a.shape) && rank2(b.shape))
            return InferredType::concrete(
                dt, Shape::ndShape({rowsOf(a.shape), colsOf(b.shape)}));
    }
    auto isTrueMat = [](const Shape &s) {
        return (s.kind == ShapeKind::KnownDims && s.rows > 1 && s.cols > 1)
               || (s.kind == ShapeKind::NDims && s.nd.size() == 2);
    };
    auto isColVec = [](const Shape &s) {
        return s.kind == ShapeKind::ColVector
               || (s.kind == ShapeKind::KnownDims && s.cols == 1 && s.rows > 1);
    };
    auto isRowVec = [](const Shape &s) {
        return s.kind == ShapeKind::RowVector
               || (s.kind == ShapeKind::KnownDims && s.rows == 1 && s.cols > 1);
    };
    if (isTrueMat(a.shape) && isColVec(b.shape))
        return InferredType::concrete(dt, Shape::colVector());
    if (isRowVec(a.shape) && isTrueMat(b.shape))
        return InferredType::concrete(dt, Shape::rowVector());
    if (isRowVec(a.shape) && isColVec(b.shape))
        return InferredType::scalar(dt);
    if (isColVec(a.shape) && isRowVec(b.shape))
        return InferredType::concrete(dt, Shape::ndShape({0, 0}));
    return InferredType::concrete(dt, Shape::unknown());
}

// A known integer-valued constant (any sign)? Used to decide when
// real^real stays real.
bool isIntegerConst(const ConstVal &c)
{
    return c.isKnown() && keel::is_finite(c.value) && keel::floor(c.value) == c.value;
}

// a .^ b — power is NOT closed over the reals: (-2)^0.5 is complex. So
// the result is real only when (Contract 1, soundness):
//   * an operand is already complex -> complex; OR
//   * the exponent is a provably-integer constant -> real (promoted).
// Otherwise the real result could be real OR complex depending on the
// (statically unknown) sign of the base -> Dynamic (neither real nor
// complex over-approximates both in the flat dtype lattice).
InferredType powerTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2) return InferredType::dynamic();
    const InferredType &a = args[0].type, &b = args[1].type;
    if (!a.isConcrete() || !b.isConcrete()) return InferredType::dynamic();
    // An object operand: the operator may be overloaded by the class, so
    // the result type is the class method's, not a numeric promotion ->
    // Dynamic (sound; never claim 'double' for obj OP obj).
    if (a.dtype == ValueType::OBJECT || b.dtype == ValueType::OBJECT)
        return InferredType::dynamic();
    if (mixedDistinctIntegers(a.dtype, b.dtype)) return InferredType::dynamic();
    if (a.dtype == ValueType::COMPLEX || b.dtype == ValueType::COMPLEX
        || a.dtype == ValueType::COMPLEX_SINGLE || b.dtype == ValueType::COMPLEX_SINGLE)
        return InferredType::concrete(promoteArith(a.dtype, b.dtype),
                                      broadcastShape(a.shape, b.shape));
    if (isIntegerConst(args[1].constant))  // integer exponent -> stays real
        return InferredType::concrete(promoteArith(a.dtype, b.dtype),
                                      broadcastShape(a.shape, b.shape));
    return InferredType::dynamic();  // real base, non-integer exponent -> maybe complex
}

// a ^ b (matrix power). Scalar operands reduce to elementwise power; a
// genuine matrix power needs a square base + integer exponent — deferred.
InferredType mpowerTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2) return InferredType::dynamic();
    const InferredType &a = args[0].type, &b = args[1].type;
    if (!a.isConcrete() || !b.isConcrete()) return InferredType::dynamic();
    // An object operand: the operator may be overloaded by the class, so
    // the result type is the class method's, not a numeric promotion ->
    // Dynamic (sound; never claim 'double' for obj OP obj).
    if (a.dtype == ValueType::OBJECT || b.dtype == ValueType::OBJECT)
        return InferredType::dynamic();
    if (a.shape.isScalar() && b.shape.isScalar()) return powerTransfer(args);
    return InferredType::dynamic();
}

// ==, <, &, … — always logical, shape broadcast.
InferredType comparisonTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2) return InferredType::dynamic();
    const InferredType &a = args[0].type, &b = args[1].type;
    if (!a.isConcrete() || !b.isConcrete()) return InferredType::dynamic();
    // An object operand: the operator may be overloaded by the class, so
    // the result type is the class method's, not a numeric promotion ->
    // Dynamic (sound; never claim 'double' for obj OP obj).
    if (a.dtype == ValueType::OBJECT || b.dtype == ValueType::OBJECT)
        return InferredType::dynamic();
    return InferredType::concrete(ValueType::LOGICAL,
                                  broadcastShape(a.shape, b.shape));
}

// -x / +x — preserve dtype+shape, except logical/char promote to double.
InferredType unaryArithTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    if (args[0].type.dtype == ValueType::OBJECT) return InferredType::dynamic();  // may be overloaded
    ValueType dt = args[0].type.dtype;
    if (dt == ValueType::LOGICAL || dt == ValueType::CHAR) dt = ValueType::DOUBLE;
    return InferredType::concrete(dt, args[0].type.shape);
}

// ~x — logical, same shape.
InferredType notTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    if (args[0].type.dtype == ValueType::OBJECT) return InferredType::dynamic();  // may be overloaded
    return InferredType::concrete(ValueType::LOGICAL, args[0].type.shape);
}

// sin/cos/exp/floor/… — real input stays real, complex stays complex,
// same shape. Integer/logical/char input errors in the language (trig needs
// float) -> Dynamic.
InferredType realMathUnaryTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    if (args[0].type.dtype == ValueType::OBJECT) return InferredType::dynamic();  // may be overloaded
    const ValueType dt = args[0].type.dtype;
    if (dt == ValueType::DOUBLE || dt == ValueType::SINGLE
        || dt == ValueType::COMPLEX || dt == ValueType::COMPLEX_SINGLE)
        return InferredType::concrete(dt, args[0].type.shape);
    return InferredType::dynamic();
}

// atan2/hypot — total on ℝ², no std complex overload. SCALAR real args only
// (the codegen lowers these in scalar context); an array / complex / non-real
// arg -> Dynamic (sound over-approximation). single promotes to double when
// mixed, matching the reference engine.
InferredType realBinaryMathTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2) return InferredType::dynamic();
    const InferredType &a = args[0].type, &b = args[1].type;
    if (!a.isConcrete() || !b.isConcrete()) return InferredType::dynamic();
    if ((a.dtype != ValueType::DOUBLE && a.dtype != ValueType::SINGLE)
        || (b.dtype != ValueType::DOUBLE && b.dtype != ValueType::SINGLE))
        return InferredType::dynamic();
    const ValueType dt = promoteArith(a.dtype, b.dtype);
    return InferredType::concrete(dt, broadcastShape(a.shape, b.shape));
}

InferredType arcTrigTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt == ValueType::COMPLEX || dt == ValueType::COMPLEX_SINGLE)
        return InferredType::concrete(dt, args[0].type.shape);
    if ((dt == ValueType::DOUBLE || dt == ValueType::SINGLE)
        && args[0].constant.isKnown()
        && args[0].constant.value >= -1.0 && args[0].constant.value <= 1.0)
        return InferredType::concrete(dt, args[0].type.shape);
    return InferredType::dynamic();
}

// asinh/erf/erfc/expm1 — total on the reals, but with NO std complex overload,
// so a COMPLEX argument is refused (-> Dynamic) rather than emitting a
// non-compiling std::erf(complex). Real (double/single) -> same shape; else
// Dynamic. (The emitter lowers these to std::<name>; see unaryMathStd.)
InferredType realOnlyMathUnaryTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt == ValueType::DOUBLE || dt == ValueType::SINGLE)
        return InferredType::concrete(dt, args[0].type.shape);
    return InferredType::dynamic();
}

// deg2rad / rad2deg — a real SCALAR scaling by a constant (x * pi/180, x * 180/pi).
// There is no std:: function (the emitter inlines numkit's exact constant) and no clean
// elementwise path (not in unaryMathStd), so this is typed for a real SCALAR only; an
// array / complex / non-real arg -> Dynamic -> bridged (unchanged from before).
InferredType realScalarMathUnaryTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if ((dt == ValueType::DOUBLE || dt == ValueType::SINGLE) && args[0].type.shape.isScalar())
        return InferredType::scalar(dt);
    return InferredType::dynamic();
}

// abs — |complex| is real; logical/char promote to double; numeric stays.
InferredType absTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    if (args[0].type.dtype == ValueType::OBJECT) return InferredType::dynamic();  // may be overloaded
    ValueType dt = args[0].type.dtype;
    if (dt == ValueType::COMPLEX)
        dt = ValueType::DOUBLE;
    else if (dt == ValueType::COMPLEX_SINGLE)
        dt = ValueType::SINGLE;
    else if (dt == ValueType::LOGICAL || dt == ValueType::CHAR)
        dt = ValueType::DOUBLE;
    return InferredType::concrete(dt, args[0].type.shape);
}

// conj — preserves the value class: complex->complex, real->real (identity).
// sqrt(x): closed over COMPLEX, and closed over reals when `x` is a known non-negative
// constant (`sqrt(6)`, `sqrt(2)`). Non-constant provably non-negative expressions
// (`sqrt(gx.^2 + gy.^2)`, `sqrt(abs(...))`) are refined by `inferExpr` in `inference.cpp`;
// possibly-negative real inputs stay `Dynamic` so complex promotion is preserved.
InferredType sqrtTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt == ValueType::COMPLEX || dt == ValueType::COMPLEX_SINGLE)
        return InferredType::concrete(dt, args[0].type.shape);
    if ((dt == ValueType::DOUBLE || dt == ValueType::SINGLE || dt == ValueType::LOGICAL
         || isIntegerType(dt))
        && args[0].constant.isKnown() && args[0].constant.value >= 0.0) {
        const ValueType outDt = (dt == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
        return InferredType::concrete(outDt, args[0].type.shape);
    }
    return InferredType::dynamic();
}

// conj(z): complex -> complex, real -> real, preserving shape; integer/logical -> Dynamic.
InferredType conjTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt == ValueType::COMPLEX || dt == ValueType::COMPLEX_SINGLE
        || dt == ValueType::DOUBLE || dt == ValueType::SINGLE)
        return InferredType::concrete(dt, args[0].type.shape);
    return InferredType::dynamic();
}

// real / imag / angle — the real part / imag part / phase: complex -> real
// (DOUBLE or SINGLE), a real input keeps its real class (real(3.0)=3, imag(3.0)=0). Same
// shape. (std::real / std::imag / std::arg accept double + complex.)
InferredType realPartTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    ValueType dt = args[0].type.dtype;
    if (dt == ValueType::COMPLEX)
        dt = ValueType::DOUBLE;
    else if (dt == ValueType::COMPLEX_SINGLE)
        dt = ValueType::SINGLE;
    else if (dt != ValueType::DOUBLE && dt != ValueType::SINGLE) return InferredType::dynamic();
    return InferredType::concrete(dt, args[0].type.shape);
}

// fft / ifft — a complex transform; the 1-arg form preserves shape (fft of a
// 1xN vector is a 1xN COMPLEX vector). The emitter has no native form, so the
// call BRIDGES to numkit::fft; this transfer only fixes the result type +
// shape (Contract 1). A real (or zero-imag) ifft result is fine — the complex
// unbox handles a narrowed-to-real result (imag 0). The (x, N) form and the
// matrix-along-dim forms are deferred (-> Dynamic, the sound fallback).
InferredType fftTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt != ValueType::DOUBLE && dt != ValueType::SINGLE
        && dt != ValueType::COMPLEX && dt != ValueType::COMPLEX_SINGLE)
        return InferredType::dynamic();
    return InferredType::concrete(ValueType::COMPLEX, args[0].type.shape);
}

bool isNumericOrLogicalOrChar(ValueType dt)
{
    return dt == ValueType::DOUBLE || dt == ValueType::SINGLE || dt == ValueType::LOGICAL
           || dt == ValueType::CHAR || isIntegerType(dt);
}

// double(x): real/integer/logical/char -> DOUBLE; complex -> COMPLEX; object/other -> Dynamic.
InferredType doubleCastTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt == ValueType::COMPLEX || dt == ValueType::COMPLEX_SINGLE)
        return InferredType::concrete(ValueType::COMPLEX, args[0].type.shape);
    if (isNumericOrLogicalOrChar(dt))
        return InferredType::concrete(ValueType::DOUBLE, args[0].type.shape);
    return InferredType::dynamic();
}

// single(x): real/integer/logical/char -> SINGLE; complex -> COMPLEX_SINGLE; object -> Dynamic.
InferredType singleCastTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt == ValueType::COMPLEX || dt == ValueType::COMPLEX_SINGLE)
        return InferredType::concrete(ValueType::COMPLEX_SINGLE, args[0].type.shape);
    if (isNumericOrLogicalOrChar(dt))
        return InferredType::concrete(ValueType::SINGLE, args[0].type.shape);
    return InferredType::dynamic();
}

// complex(re) or complex(re, im): constructs double complex or single complex.
InferredType complexTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() == 1) {
        const InferredType &a = args[0].type;
        if (!a.isConcrete()) return InferredType::dynamic();
        if (a.dtype == ValueType::DOUBLE || a.dtype == ValueType::SINGLE
            || a.dtype == ValueType::COMPLEX || a.dtype == ValueType::COMPLEX_SINGLE) {
            const ValueType outDt = (a.dtype == ValueType::SINGLE || a.dtype == ValueType::COMPLEX_SINGLE)
                                        ? ValueType::COMPLEX_SINGLE
                                        : ValueType::COMPLEX;
            return InferredType::concrete(outDt, a.shape);
        }
        return InferredType::dynamic();
    }
    if (args.size() == 2) {
        const InferredType &a = args[0].type, &b = args[1].type;
        if (!a.isConcrete() || !b.isConcrete()) return InferredType::dynamic();
        if ((a.dtype == ValueType::DOUBLE || a.dtype == ValueType::SINGLE)
            && (b.dtype == ValueType::DOUBLE || b.dtype == ValueType::SINGLE)) {
            const ValueType outDt = (a.dtype == ValueType::SINGLE || b.dtype == ValueType::SINGLE)
                                        ? ValueType::COMPLEX_SINGLE
                                        : ValueType::COMPLEX;
            return InferredType::concrete(outDt, broadcastShape(a.shape, b.shape));
        }
        return InferredType::dynamic();
    }
    return InferredType::dynamic();
}

// intN / uintN / logical(x): real/integer/logical/char -> TargetVT; complex/object -> Dynamic.
template <ValueType TargetVT>
InferredType realCastTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (isNumericOrLogicalOrChar(dt))
        return InferredType::concrete(TargetVT, args[0].type.shape);
    return InferredType::dynamic();
}

InferredType mldivideTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2) return InferredType::dynamic();
    const InferredType &a = args[0].type, &b = args[1].type;
    if (!a.isConcrete() || !b.isConcrete()) return InferredType::dynamic();
    if (a.dtype == ValueType::OBJECT || b.dtype == ValueType::OBJECT)
        return InferredType::dynamic();
    if (mixedDistinctIntegers(a.dtype, b.dtype)) return InferredType::dynamic();
    if (a.shape.isScalar())
        return InferredType::concrete(promoteArith(a.dtype, b.dtype), b.shape);
    ValueType dt = promoteArith(a.dtype, b.dtype);
    if (isIntegerType(dt) || dt == ValueType::LOGICAL || dt == ValueType::CHAR)
        dt = ValueType::DOUBLE;
    if (a.shape.kind == ShapeKind::KnownDims && b.shape.kind == ShapeKind::KnownDims)
        return InferredType::concrete(dt, Shape::dims(a.shape.cols, b.shape.cols));
    if (b.shape.kind == ShapeKind::ColVector
        || (b.shape.kind == ShapeKind::KnownDims && b.shape.cols == 1))
        return InferredType::concrete(dt, Shape::colVector());
    return InferredType::concrete(dt, Shape::ndShape({0, 0}));
}

InferredType mrdivideTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 2) return InferredType::dynamic();
    const InferredType &a = args[0].type, &b = args[1].type;
    if (!a.isConcrete() || !b.isConcrete()) return InferredType::dynamic();
    if (a.dtype == ValueType::OBJECT || b.dtype == ValueType::OBJECT)
        return InferredType::dynamic();
    if (mixedDistinctIntegers(a.dtype, b.dtype)) return InferredType::dynamic();
    if (b.shape.isScalar())
        return InferredType::concrete(promoteArith(a.dtype, b.dtype), a.shape);
    ValueType dt = promoteArith(a.dtype, b.dtype);
    if (isIntegerType(dt) || dt == ValueType::LOGICAL || dt == ValueType::CHAR)
        dt = ValueType::DOUBLE;
    if (a.shape.kind == ShapeKind::KnownDims && b.shape.kind == ShapeKind::KnownDims)
        return InferredType::concrete(dt, Shape::dims(a.shape.rows, b.shape.rows));
    if (a.shape.kind == ShapeKind::RowVector
        || (a.shape.kind == ShapeKind::KnownDims && a.shape.rows == 1))
        return InferredType::concrete(dt, Shape::rowVector());
    return InferredType::concrete(dt, Shape::ndShape({0, 0}));
}

} // namespace

InferredType predicateMaskTransfer(keel::ArrayRef<ArgInfo> args)
{
    if (args.size() != 1 || !args[0].type.isConcrete()) return InferredType::dynamic();
    const ValueType dt = args[0].type.dtype;
    if (dt != ValueType::DOUBLE && dt != ValueType::SINGLE
        && dt != ValueType::COMPLEX && dt != ValueType::COMPLEX_SINGLE
        && dt != ValueType::LOGICAL && !isIntegerType(dt))
        return InferredType::dynamic();
    return InferredType::concrete(ValueType::LOGICAL, args[0].type.shape);
}

void registerElementwiseTransfers(TransferRegistry &reg)
{
    // arithmetic (elementwise, closed over reals) — broadcast shape
    for (const keel::StringRef n : {"plus", "minus", "times", "rdivide", "ldivide"})
        reg.add(n, arithmeticBinaryTransfer);
    // power is NOT closed over reals -> its own (soundness) rule
    reg.add("power", powerTransfer);
    reg.add("mpower", mpowerTransfer);
    // matrix forms — scalar/known-dims shape
    reg.add("mtimes", mtimesTransfer);
    reg.add("mrdivide", mrdivideTransfer);
    reg.add("mldivide", mldivideTransfer);

    // comparison + logical — always logical
    for (const keel::StringRef n : {"eq", "ne", "lt", "gt", "le", "ge", "and", "or"})
        reg.add(n, comparisonTransfer);

    // unary
    reg.add("uminus", unaryArithTransfer);
    reg.add("uplus", unaryArithTransfer);
    reg.add("not", notTransfer);

    // real-preserving elementwise math
    for (const keel::StringRef n : {"sin", "cos", "tan", "exp", "sinh", "cosh", "tanh",
                          "atan", "floor", "ceil", "round", "fix"})
        reg.add(n, realMathUnaryTransfer);
    reg.add("abs", absTransfer);
    reg.add("sqrt", sqrtTransfer);
    reg.add("log", sqrtTransfer);
    reg.add("log2", sqrtTransfer);
    reg.add("log10", sqrtTransfer);
    reg.add("asin", arcTrigTransfer);
    reg.add("acos", arcTrigTransfer);
    // complex accessors
    reg.add("conj", conjTransfer);                       // complex->complex, real->real
    for (const keel::StringRef n : {"real", "imag", "angle"})      // complex->real (DOUBLE)
        reg.add(n, realPartTransfer);
    for (const keel::StringRef n : {"fft", "ifft"})                // complex transform (1-arg, bridged)
        reg.add(n, fftTransfer);
    // real-only elementwise math (no std complex overload). gammaln = std::lgamma
    // (real-total: poles at non-positive integers -> +Inf, matching numkit).
    for (const keel::StringRef n : {"asinh", "erf", "erfc", "expm1", "gammaln"})
        reg.add(n, realOnlyMathUnaryTransfer);
    // sign(x): real signum -> -1 / 0 / 1 (sign(0)=0, sign(NaN)=NaN). The emitter inlines
    // the formula (not a std fn). Complex sign = z/|z| has no real formula, so realOnly
    // sends a complex operand Dynamic (bridged) -> the inline emit only ever sees a real.
    reg.add("sign", realOnlyMathUnaryTransfer);
    // gamma(x): the gamma function. std::tgamma differs from the language at the poles (non-positive
    // integers -> +Inf vs NaN), so it is NEVER lowered natively (no bit-identity) --
    // it stays the typed-real-scalar BRIDGE exemplar (scalar -> bridge_scalar; array -> bridged
    // array). Real operand only; gamma of complex is a different continuation -> Dynamic.
    reg.add("gamma", realOnlyMathUnaryTransfer);
    // real scalar scalings (no std fn; the emitter inlines numkit's exact constant)
    for (const keel::StringRef n : {"deg2rad", "rad2deg"})
        reg.add(n, realScalarMathUnaryTransfer);
    // real-only binary math (scalar; no std complex overload). rem(a,b) is real-total
    // (real,real -> real) and the emitter lowers it to std::fmod -- bit-identical to
    // numkit's scalar rem (misc.cpp). (mod is intentionally NOT native: it is the
    // Dynamic-tier exemplar across the codegen test suite, and scalar mod stays
    // correctly bridged; making it native would churn those tier tests for marginal
    // gain. array/complex rem -> Dynamic -> bridged, like atan2/hypot.)
    for (const keel::StringRef n : {"atan2", "hypot", "mod", "rem"})
        reg.add(n, realBinaryMathTransfer);
    for (const keel::StringRef n : {"isnan", "isinf", "isfinite"})
        reg.add(n, predicateMaskTransfer);

    // Numeric & logical type casts (elementwise, shape-preserving).
    reg.add("double",  doubleCastTransfer);
    reg.add("single",  singleCastTransfer);
    reg.add("complex", complexTransfer);
    reg.add("logical", realCastTransfer<ValueType::LOGICAL>);
    reg.add("int8",    realCastTransfer<ValueType::INT8>);
    reg.add("int16",   realCastTransfer<ValueType::INT16>);
    reg.add("int32",   realCastTransfer<ValueType::INT32>);
    reg.add("int64",   realCastTransfer<ValueType::INT64>);
    reg.add("uint8",   realCastTransfer<ValueType::UINT8>);
    reg.add("uint16",  realCastTransfer<ValueType::UINT16>);
    reg.add("uint32",  realCastTransfer<ValueType::UINT32>);
    reg.add("uint64",  realCastTransfer<ValueType::UINT64>);
}

} // namespace numkit::codegen
