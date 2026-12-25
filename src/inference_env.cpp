// codegen/src/inference_env.cpp — TypeEnv, joins, index/struct helpers, isExprNonNeg.

#include "inference_internal.hpp"

#include <numkit/codegen/classinfo.hpp>
#include <numkit/codegen/monomorphize.hpp>

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/format.h>
#include <keel/smart_ptr.h>

namespace numkit::codegen {

namespace inference_detail {

bool isRealNumericOrLogical(ValueType dt) noexcept
{
    return dt == ValueType::DOUBLE || dt == ValueType::SINGLE
           || dt == ValueType::LOGICAL || isIntegerType(dt);
}

} // namespace inference_detail

namespace {

bool autoNonNeg(const AbstractValue &v) noexcept
{
    if (!v.type.isConcrete()) return false;
    if (v.type.dtype == ValueType::LOGICAL || isUnsignedIntegerType(v.type.dtype))
        return true;
    return v.constant.isKnown() && v.constant.value >= 0.0;
}

} // namespace

void TypeEnv::set(keel::StringRef name, AbstractValue v)
{
    const bool markNonNeg = autoNonNeg(v);
    vars_.put(keel::String::from(name), keel::move(v));
    if (markNonNeg) nonNegVars_.insert(keel::String::from(name));
    else nonNegVars_.remove(name);
}

void TypeEnv::setNonNeg(keel::StringRef name, bool isNonNeg)
{
    if (isNonNeg) nonNegVars_.insert(keel::String::from(name));
    else nonNegVars_.remove(name);
}

bool TypeEnv::isNonNeg(keel::StringRef name) const
{
    return nonNegVars_.contains(name);
}

AbstractValue TypeEnv::get(keel::StringRef name) const
{
    const AbstractValue *v = vars_.get(name);
    return v ? *v : AbstractValue::dynamic();
}

bool TypeEnv::has(keel::StringRef name) const
{
    return vars_.contains(name);
}

bool TypeEnv::operator==(const TypeEnv &o) const
{
    if (vars_.size() != o.vars_.size()) return false;
    if (nonNegVars_.size() != o.nonNegVars_.size()) return false;
    for (auto [name, val] : vars_) {
        const AbstractValue *other = o.vars_.get(name);
        if (!other || *other != val) return false;
    }
    for (const auto &k : nonNegVars_) {
        if (!o.nonNegVars_.contains(k)) return false;
    }
    return true;
}

// ── Lattice joins for control-flow merges ─────────────────────────────
AbstractValue join(const AbstractValue &a, const AbstractValue &b)
{
    return {join(a.type, b.type), join(a.constant, b.constant)};
}

TypeEnv joinEnv(const TypeEnv &a, const TypeEnv &b)
{
    TypeEnv out;
    for (auto [name, va] : a.entries()) {
        if (b.has(name)) {
            AbstractValue joined = join(va, b.get(name));
            const bool    bothNonNeg =
                joined.type.isConcrete()
                && inference_detail::isRealNumericOrLogical(joined.type.dtype)
                && a.isNonNeg(name) && b.isNonNeg(name);
            out.set(name, keel::move(joined));
            if (bothNonNeg) out.setNonNeg(name, true);
        } else {
            out.set(name, AbstractValue::dynamic());  // maybe-undef on b
        }
    }
    for (auto [name, vb] : b.entries()) {
        keel::unused(vb);
        if (!a.has(name)) out.set(name, AbstractValue::dynamic());  // maybe-undef on a
    }
    return out;
}


namespace inference_detail {

keel::StringRef opFuncName(keel::StringRef op, bool unary)
{
    if (unary) {
        if (op == "-")  return "uminus";
        if (op == "+")  return "uplus";
        if (op == "~" || op == "!") return "not";
        if (op == "'")  return "ctranspose";
        if (op == ".'") return "transpose";
        return {};
    }
    if (op == "+")  return "plus";
    if (op == "-")  return "minus";
    if (op == "*")  return "mtimes";
    if (op == ".*") return "times";
    if (op == "/")  return "mrdivide";
    if (op == "./") return "rdivide";
    if (op == "\\") return "mldivide";
    if (op == ".\\") return "ldivide";
    if (op == "^")  return "mpower";
    if (op == ".^") return "power";
    if (op == "==") return "eq";
    if (op == "~=" || op == "!=") return "ne";
    if (op == "<")  return "lt";
    if (op == ">")  return "gt";
    if (op == "<=") return "le";
    if (op == ">=") return "ge";
    if (op == "&")  return "and";
    if (op == "|")  return "or";
    return {};  // && / || and anything else -> Dynamic
}

// A scalar-valued abstract value? (used to decide x(i) element access)
bool isScalarValue(const AbstractValue &v)
{
    return v.type.isConcrete() && v.type.shape.isScalar();
}

// Result of indexing a variable `var` with the given argument values:
//   * all-scalar indices on a concrete array -> element access -> scalar
//     of the array's dtype (the hot x(n)-in-a-loop case);
//   * otherwise (sub-array / non-concrete) -> concrete dtype, Unknown
//     shape, or Dynamic if the variable's type isn't known.
AbstractValue indexResult(const AbstractValue &var,
                          keel::ArrayRef<AbstractValue> args)
{
    if (!var.type.isConcrete() || var.type.shape.kind == ShapeKind::Unknown)
        return AbstractValue::dynamic();
    bool allScalar = true;
    for (const auto &a : args)
        if (!isScalarValue(a) || a.type.dtype == ValueType::LOGICAL) { allScalar = false; break; }
    if (allScalar && !args.empty())
        return {InferredType::scalar(var.type.dtype), ConstVal::unknown()};
    if (args.size() == 1) {
        const InferredType &st = args[0].type;
        if (st.isConcrete() && st.dtype == ValueType::LOGICAL && !st.shape.isScalar()) {
            const Shape &bs   = var.type.shape;
            const bool isRow  = bs.kind == ShapeKind::RowVector
                                || (bs.kind == ShapeKind::KnownDims && bs.rows == 1 && bs.cols != 1);
            const bool isCol  = bs.kind == ShapeKind::ColVector
                                || (bs.kind == ShapeKind::KnownDims && bs.rows > 1)
                                || (bs.kind == ShapeKind::NDims && bs.nd.size() >= 2
                                    && !(bs.nd.size() == 2 && bs.nd[0] == 1));
            const Shape outSh = isRow ? Shape::rowVector()
                                      : (isCol ? Shape::colVector() : Shape::vector1D());
            return {InferredType::concrete(var.type.dtype, outSh), ConstVal::unknown()};
        }
        if (st.isConcrete() && st.dtype != ValueType::LOGICAL && !st.shape.isScalar()
            && st.shape.kind != ShapeKind::Unknown) {
            auto isRow1D = [](const Shape &s) {
                return s.kind == ShapeKind::RowVector
                       || (s.kind == ShapeKind::KnownDims && s.rows == 1 && s.cols > 1);
            };
            auto isCol1D = [](const Shape &s) {
                return s.kind == ShapeKind::ColVector
                       || (s.kind == ShapeKind::KnownDims && s.cols == 1 && s.rows > 1);
            };
            if (!st.shape.isVector1D()) {
                // 2-D or N-D numeric index array: output always takes the index array's shape.
                return {InferredType::concrete(var.type.dtype, st.shape), ConstVal::unknown()};
            }
            if (!var.type.shape.isVector1D() && !var.type.shape.isScalar()) {
                // 2-D or N-D source indexed by 1-D vector: output takes the 1-D index orientation.
                const Shape outSh = isRow1D(st.shape) ? Shape::rowVector()
                                    : (isCol1D(st.shape) ? Shape::colVector() : Shape::vector1D());
                return {InferredType::concrete(var.type.dtype, outSh), ConstVal::unknown()};
            }
            if (isRow1D(var.type.shape) && isRow1D(st.shape))
                return {InferredType::concrete(var.type.dtype, Shape::rowVector()),
                        ConstVal::unknown()};
            if (isCol1D(var.type.shape) && isCol1D(st.shape))
                return {InferredType::concrete(var.type.dtype, Shape::colVector()),
                        ConstVal::unknown()};
            return {InferredType::concrete(var.type.dtype, Shape::vector1D()),
                    ConstVal::unknown()};
        }
    }
    return {InferredType::concrete(var.type.dtype, Shape::unknown()), ConstVal::unknown()};
}

AbstractValue indexCallResult(const AbstractValue &base, const ASTNode &expr,
                              keel::ArrayRef<AbstractValue> argVals)
{
    if (!base.type.isConcrete() || base.type.shape.kind == ShapeKind::Unknown)
        return AbstractValue::dynamic();
    const keel::usize nsub = expr.children.size() - 1;
    // Bare colon `A(:)` -> column vector; 1-D colon slice `x(a:b)` / `x(a:s:b)` -> Vector1D.
    if (nsub == 1 && expr.children[1]->type == NodeType::COLON_EXPR) {
        if (expr.children[1]->children.empty())
            return {InferredType::concrete(base.type.dtype, Shape::colVector()),
                    ConstVal::unknown()};
        return {InferredType::concrete(base.type.dtype, Shape::vector1D()), ConstVal::unknown()};
    }
    if (nsub == 1 && argVals[0].type.isConcrete()
        && argVals[0].type.dtype == ValueType::LOGICAL && !argVals[0].type.shape.isScalar()) {
        return indexResult(base, argVals);
    }
    const bool is2DSrc =
        (base.type.shape.kind == ShapeKind::KnownDims && base.type.shape.rows >= 1
         && base.type.shape.cols >= 1)
        || (base.type.shape.kind == ShapeKind::NDims && base.type.shape.nd.size() == 2)
        || base.type.shape.kind == ShapeKind::RowVector
        || base.type.shape.kind == ShapeKind::ColVector
        || base.type.shape.kind == ShapeKind::Vector1D;
    if (is2DSrc && nsub == 2) {
        const bool c1Bare  = expr.children[1]->type == NodeType::COLON_EXPR
                             && expr.children[1]->children.empty();
        const bool c2Bare  = expr.children[2]->type == NodeType::COLON_EXPR
                             && expr.children[2]->children.empty();
        const bool c1Range = (expr.children[1]->type == NodeType::COLON_EXPR
                              && !expr.children[1]->children.empty())
                             || (!c1Bare && argVals[0].type.isConcrete()
                                 && !argVals[0].type.shape.isScalar()
                                 && argVals[0].type.shape.kind != ShapeKind::Unknown);
        const bool c2Range = (expr.children[2]->type == NodeType::COLON_EXPR
                              && !expr.children[2]->children.empty())
                             || (!c2Bare && argVals[1].type.isConcrete()
                                 && !argVals[1].type.shape.isScalar()
                                 && argVals[1].type.shape.kind != ShapeKind::Unknown);
        const bool c1Scal  = expr.children[1]->type != NodeType::COLON_EXPR
                             && isScalarValue(argVals[0])
                             && argVals[0].type.dtype != ValueType::LOGICAL;
        const bool c2Scal  = expr.children[2]->type != NodeType::COLON_EXPR
                             && isScalarValue(argVals[1])
                             && argVals[1].type.dtype != ValueType::LOGICAL;
        if (c1Bare && c2Scal)
            return {InferredType::concrete(base.type.dtype, Shape::colVector()),
                    ConstVal::unknown()};
        if (c1Scal && c2Bare)
            return {InferredType::concrete(base.type.dtype, Shape::rowVector()),
                    ConstVal::unknown()};
        if (c1Range && c2Scal)
            return {InferredType::concrete(base.type.dtype, Shape::colVector()),
                    ConstVal::unknown()};
        if (c1Scal && c2Range)
            return {InferredType::concrete(base.type.dtype, Shape::rowVector()),
                    ConstVal::unknown()};
        if (c1Bare && c2Bare)
            return {InferredType::concrete(base.type.dtype, Shape::ndShape({0, 0})),
                    ConstVal::unknown()};
        if ((c1Bare && c2Range) || (c1Range && c2Bare) || (c1Range && c2Range))
            return {InferredType::concrete(base.type.dtype, Shape::ndShape({0, 0})),
                    ConstVal::unknown()};
    }
    if (base.type.shape.kind == ShapeKind::NDims && base.type.shape.nd.size() >= 3 && nsub == 2) {
        const bool c1Scal = expr.children[1]->type != NodeType::COLON_EXPR
                            && isScalarValue(argVals[0])
                            && argVals[0].type.dtype != ValueType::LOGICAL;
        const bool c2Bare = expr.children[2]->type == NodeType::COLON_EXPR
                            && expr.children[2]->children.empty();
        if (c1Scal && c2Bare)
            return {InferredType::concrete(base.type.dtype, Shape::rowVector()),
                    ConstVal::unknown()};
    }
    if (base.type.shape.kind == ShapeKind::NDims && base.type.shape.nd.size() >= 3
        && nsub == base.type.shape.nd.size()) {
        const keel::usize r = base.type.shape.nd.size();
        bool              pageSlice = true;
        for (keel::usize i = 1; i < r; ++i)
            if (expr.children[i]->type != NodeType::COLON_EXPR
                || !expr.children[i]->children.empty()) {
                pageSlice = false;
                break;
            }
        if (pageSlice && expr.children[r]->type != NodeType::COLON_EXPR
            && isScalarValue(argVals[r - 1]))
            return {InferredType::concrete(
                        base.type.dtype,
                        Shape::ndShape(keel::Array<keel::usize>(r - 1, keel::usize{0}))),
                    ConstVal::unknown()};
        if (pageSlice && expr.children[r]->type == NodeType::COLON_EXPR
            && expr.children[r]->children.size() == 2)
            return {InferredType::concrete(
                        base.type.dtype,
                        Shape::ndShape(keel::Array<keel::usize>(r, keel::usize{0}))),
                    ConstVal::unknown()};
        bool allStep1OrBareColon = true;
        for (keel::usize i = 1; i <= r; ++i) {
            const ASTNode &sub = *expr.children[i];
            if (sub.type != NodeType::COLON_EXPR
                || (!sub.children.empty() && sub.children.size() != 2)) {
                allStep1OrBareColon = false;
                break;
            }
        }
        if (allStep1OrBareColon)
            return {InferredType::concrete(
                        base.type.dtype,
                        Shape::ndShape(keel::Array<keel::usize>(r, keel::usize{0}))),
                    ConstVal::unknown()};
        bool leadScalar = expr.children[1]->type != NodeType::COLON_EXPR
                          && isScalarValue(argVals[0]);
        for (keel::usize i = 2; i <= r && leadScalar; ++i)
            if (expr.children[i]->type != NodeType::COLON_EXPR
                || !expr.children[i]->children.empty())
                leadScalar = false;
        if (leadScalar) {
            keel::Array<keel::usize> d(r, keel::usize{0});
            d[0] = 1;
            return {InferredType::concrete(base.type.dtype, Shape::ndShape(d)),
                    ConstVal::unknown()};
        }
        if (r == 3 && expr.children[1]->type == NodeType::COLON_EXPR
            && expr.children[1]->children.empty()
            && expr.children[2]->type != NodeType::COLON_EXPR
            && isScalarValue(argVals[1])
            && expr.children[3]->type == NodeType::COLON_EXPR
            && expr.children[3]->children.empty())
            return {InferredType::concrete(base.type.dtype, Shape::ndShape({0, 1, 0})),
                    ConstVal::unknown()};
        if (r == 3 && expr.children[1]->type != NodeType::COLON_EXPR
            && isScalarValue(argVals[0]) && expr.children[2]->type != NodeType::COLON_EXPR
            && isScalarValue(argVals[1])
            && expr.children[3]->type == NodeType::COLON_EXPR
            && expr.children[3]->children.empty())
            return {InferredType::concrete(base.type.dtype, Shape::ndShape({1, 1, 0})),
                    ConstVal::unknown()};
        if (r == 3 && expr.children[1]->type != NodeType::COLON_EXPR
            && isScalarValue(argVals[0]) && expr.children[2]->type == NodeType::COLON_EXPR
            && expr.children[2]->children.empty()
            && expr.children[3]->type != NodeType::COLON_EXPR
            && isScalarValue(argVals[2]))
            return {InferredType::concrete(base.type.dtype, Shape::ndShape({1, 0})),
                    ConstVal::unknown()};
        if (r == 3 && expr.children[1]->type == NodeType::COLON_EXPR
            && expr.children[1]->children.empty()
            && expr.children[2]->type != NodeType::COLON_EXPR
            && isScalarValue(argVals[1])
            && expr.children[3]->type != NodeType::COLON_EXPR
            && isScalarValue(argVals[2]))
            return {InferredType::concrete(base.type.dtype, Shape::ndShape({0, 1})),
                    ConstVal::unknown()};
        if (r >= 4) {
            bool allCS   = true;
            keel::i32  lastCol = -1;
            keel::i32  scalarN = 0;
            for (keel::usize kk = 1; kk <= r; ++kk) {
                const bool isCol = expr.children[kk]->type == NodeType::COLON_EXPR
                                   && expr.children[kk]->children.empty();
                if (isCol)
                    lastCol = keel::as<keel::i32>(kk) - 1;
                else if (expr.children[kk]->type != NodeType::COLON_EXPR
                         && isScalarValue(argVals[kk - 1]))
                    ++scalarN;
                else {
                    allCS = false;
                    break;
                }
            }
            if (allCS && lastCol >= 0 && scalarN > 0) {
                const keel::usize keptRank =
                    keel::as<keel::usize>(lastCol) + 1 < 2
                        ? 2u
                        : keel::as<keel::usize>(lastCol) + 1;
                keel::Array<keel::usize> d(keptRank, keel::usize{0});
                for (keel::usize kk = 0; kk < keptRank; ++kk)
                    d[kk] = (expr.children[kk + 1]->type == NodeType::COLON_EXPR
                             && expr.children[kk + 1]->children.empty())
                                ? 0
                                : 1;
                return {InferredType::concrete(base.type.dtype, Shape::ndShape(d)),
                        ConstVal::unknown()};
            }
        }
    }
    return indexResult(base, argVals);
}

// The flattened field-local name for a plain-struct field chain (field-flattening).
// `s.a.b` (a FIELD_ACCESS) -> "_numkit_fld_s_a_b"; "" if the chain is not rooted at a
// plain identifier (a call/expression base) -> not a flattenable struct field. A
// single-level `s.a` gives "_numkit_fld_s_a" (unchanged), so this generalises the old
// hardcoded name to nested access. MUST match emitter.cpp's copy.
keel::String structFieldLocal(const ASTNode &fa)
{
    keel::String   suffix;
    const ASTNode *n = &fa;
    // Walk FIELD_ACCESS (s.a) AND DYNAMIC_FIELD_ACCESS with a CONSTANT string name (s.('a')
    // folds to the same field-local; a runtime name s.(var) -> "" = not flattenable). G2.6.
    // MUST match emitter.cpp's copy.
    for (;;) {
        keel::StringRef field;
        if (n->type == NodeType::FIELD_ACCESS) {
            field = n->strValue;
        } else if (n->type == NodeType::DYNAMIC_FIELD_ACCESS && n->children.size() == 2
                   && n->children[1] && n->children[1]->type == NodeType::STRING_LITERAL) {
            field = n->children[1]->strValue;  // s.('a') : constant field name
        } else {
            break;
        }
        if (n->children.empty() || !n->children[0]) return {};
        suffix = keel::format("_{}{}", field, suffix);
        n      = n->children[0].get();
    }
    if (n->type != NodeType::IDENTIFIER) return {};
    return keel::format("_numkit_fld_{}{}", n->strValue, suffix);
}

bool extractStructFieldChain(const ASTNode &fa, keel::String &rootVar,
                             keel::Array<keel::String> &path)
{
    path.clear();
    const ASTNode *n = &fa;
    for (;;) {
        keel::StringRef field;
        if (n->type == NodeType::FIELD_ACCESS) {
            field = n->strValue;
        } else if (n->type == NodeType::DYNAMIC_FIELD_ACCESS && n->children.size() == 2
                   && n->children[1] && n->children[1]->type == NodeType::STRING_LITERAL) {
            field = n->children[1]->strValue;
        } else {
            break;
        }
        if (n->children.empty() || !n->children[0]) return false;
        path.push_back(keel::String::from(field));
        n = n->children[0].get();
    }
    if (n->type != NodeType::IDENTIFIER || path.empty()) return false;
    keel::reverse(path.begin(), path.end());
    rootVar = n->strValue.clone();
    return true;
}

InferredType setNestedStructField(const InferredType &curStruct,
                                  keel::ArrayRef<keel::String> path,
                                  keel::usize depth,
                                  const InferredType &leafType)
{
    auto layout = keel::make_arc<StructLayout>();
    if (curStruct.isStruct() && curStruct.structLayout)
        layout->fields = curStruct.structLayout->fields.clone();
    const keel::String &fname  = path[depth];
    const bool          isLast = (depth + 1 == path.size());
    bool                found  = false;
    for (auto &fp : layout->fields) {
        if (fp.first == fname) {
            fp.second = isLast ? leafType
                               : setNestedStructField(fp.second, path, depth + 1, leafType);
            found = true;
            break;
        }
    }
    if (!found) {
        const InferredType childType =
            isLast ? leafType
                   : setNestedStructField(InferredType::dynamic(), path, depth + 1, leafType);
        layout->fields.emplace_back(fname, childType);
    }
    return InferredType::structOf(keel::move(layout));
}

const InferredType *lookupNestedStructField(const InferredType &rootStruct,
                                            keel::ArrayRef<keel::String> path)
{
    const InferredType *cur = &rootStruct;
    for (const keel::String &fname : path) {
        if (!cur->isStruct() || !cur->structLayout) return nullptr;
        cur = cur->structLayout->field(fname);
        if (!cur) return nullptr;
    }
    return cur;
}


} // namespace inference_detail

namespace {
using inference_detail::isRealNumericOrLogical;

bool astSamePureExpr(const ASTNode &a, const ASTNode &b, const TypeEnv &env,
                     const TransferRegistry &reg)
{
    if (a.type != b.type || a.children.size() != b.children.size()) return false;
    switch (a.type) {
    case NodeType::NUMBER_LITERAL:
        return a.numValue == b.numValue;
    case NodeType::BOOL_LITERAL:
        return a.boolValue == b.boolValue;
    case NodeType::IDENTIFIER:
        return a.strValue == b.strValue && env.has(a.strValue);
    case NodeType::UNARY_OP:
        if (a.strValue != b.strValue || (a.strValue != "+" && a.strValue != "-")) return false;
        return a.children.size() == 1 && a.children[0] && b.children[0]
               && astSamePureExpr(*a.children[0], *b.children[0], env, reg);
    case NodeType::BINARY_OP:
        if (a.strValue != b.strValue) return false;
        if (a.strValue != "+" && a.strValue != "-" && a.strValue != "*" && a.strValue != ".*"
            && a.strValue != "/" && a.strValue != "./")
            return false;
        return a.children.size() == 2 && a.children[0] && a.children[1] && b.children[0]
               && b.children[1] && astSamePureExpr(*a.children[0], *b.children[0], env, reg)
               && astSamePureExpr(*a.children[1], *b.children[1], env, reg);
    case NodeType::CALL: {
        // Pure indexed read v(i) / A(i, j): callee must be an array variable in env
        // (not an impure function like rand), and all subscript expressions must be equal & pure.
        if (a.children.empty() || !a.children[0] || !b.children[0]) return false;
        if (a.children[0]->type != NodeType::IDENTIFIER
            || b.children[0]->type != NodeType::IDENTIFIER)
            return false;
        if (a.children[0]->strValue != b.children[0]->strValue) return false;
        const keel::String &callee = a.children[0]->strValue;
        if (!env.has(callee)) {
            keel::unused(reg);
            return false;
        }
        for (keel::usize i = 1; i < a.children.size(); ++i) {
            if (!a.children[i] || !b.children[i]
                || !astSamePureExpr(*a.children[i], *b.children[i], env, reg))
                return false;
        }
        return true;
    }
    default:
        return false;
    }
}

} // namespace

bool isExprNonNeg(const ASTNode &n, const TypeEnv &env, const TransferRegistry &reg,
                  const ClassRegistry *classes)
{
    switch (n.type) {
    case NodeType::NUMBER_LITERAL:
        return n.numValue >= 0.0;
    case NodeType::BOOL_LITERAL:
        return true;
    case NodeType::IDENTIFIER:
        if (env.has(n.strValue)) return env.isNonNeg(n.strValue);
        if (n.strValue == "true" || n.strValue == "false") return true;
        if (!(reg.userFunctions() && reg.userFunctions()->has(n.strValue))) {
            if (n.strValue == "pi" || n.strValue == "eps" || n.strValue == "inf"
                || n.strValue == "Inf")
                return true;
        }
        return false;
    case NodeType::COLON_EXPR:
        if (n.children.size() != 2 && n.children.size() != 3) return false;
        for (const auto &c : n.children) {
            if (!c || !isExprNonNeg(*c, env, reg, classes)) return false;
        }
        return true;
    case NodeType::UNARY_OP:
        return n.strValue == "+" && n.children.size() == 1 && n.children[0]
               && isExprNonNeg(*n.children[0], env, reg, classes);
    case NodeType::BINARY_OP: {
        if (n.children.size() != 2 || !n.children[0] || !n.children[1]) return false;
        const AbstractValue la = inferExpr(*n.children[0], env, reg, classes);
        const AbstractValue ra = inferExpr(*n.children[1], env, reg, classes);
        const bool          lhsReal =
            la.type.isConcrete() && isRealNumericOrLogical(la.type.dtype);
        const bool rhsReal = ra.type.isConcrete() && isRealNumericOrLogical(ra.type.dtype);
        if (n.strValue == ".^" || n.strValue == "^") {
            if (!lhsReal || !rhsReal) return false;
            if (n.strValue == "^" && !la.type.shape.isScalar()) return false;
            if (n.children[1]->type == NodeType::NUMBER_LITERAL) {
                const keel::f64 p = n.children[1]->numValue;
                if (p > 0.0 && keel::floor(p) == p && keel::fmod(p, 2.0) == 0.0)
                    return true;
            }
            return isExprNonNeg(*n.children[0], env, reg, classes)
                   && isExprNonNeg(*n.children[1], env, reg, classes);
        }
        if (n.strValue == "*" || n.strValue == ".*") {
            if (!lhsReal || !rhsReal) return false;
            if (astSamePureExpr(*n.children[0], *n.children[1], env, reg)
                && (n.strValue == ".*" || la.type.shape.isScalar() || ra.type.shape.isScalar()))
                return true;
            return isExprNonNeg(*n.children[0], env, reg, classes)
                   && isExprNonNeg(*n.children[1], env, reg, classes);
        }
        if (n.strValue == "+" || n.strValue == "./" || n.strValue == "/") {
            if (!lhsReal || !rhsReal) return false;
            if (n.strValue == "/" && !ra.type.shape.isScalar()) return false;
            return isExprNonNeg(*n.children[0], env, reg, classes)
                   && isExprNonNeg(*n.children[1], env, reg, classes);
        }
        return false;
    }
    case NodeType::CALL: {
        if (n.children.empty() || !n.children[0]
            || n.children[0]->type != NodeType::IDENTIFIER)
            return false;
        const keel::String &fn = n.children[0]->strValue;
        if (env.has(fn) || (reg.userFunctions() && reg.userFunctions()->has(fn)))
            return false;
        if ((fn == "abs" || fn == "exp" || fn == "cosh") && n.children.size() == 2 && n.children[1])
            return true;
        if (fn == "hypot" && n.children.size() == 3) return true;
        if ((fn == "sqrt" || fn == "double" || fn == "single") && n.children.size() == 2
            && n.children[1])
            return isExprNonNeg(*n.children[1], env, reg, classes);
        if (fn == "zeros" || fn == "ones" || fn == "eye" || fn == "rand") return true;
        return false;
    }
    default:
        return false;
    }
}


} // namespace numkit::codegen
