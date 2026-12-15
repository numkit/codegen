// codegen/src/inference.cpp — see inference.hpp.

#include <numkit/codegen/inference.hpp>

#include <numkit/codegen/classinfo.hpp>
#include <numkit/codegen/monomorphize.hpp>  // FunctionTable (user-fn lookup for `c = f(x)`)

#include <keel/array.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/smart_ptr.h>


namespace numkit::codegen {

// ── TypeEnv ───────────────────────────────────────────────────────────
namespace {

bool isRealNumericOrLogical(ValueType dt) noexcept
{
    return dt == ValueType::DOUBLE || dt == ValueType::SINGLE
           || dt == ValueType::LOGICAL || isIntegerType(dt);
}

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
                joined.type.isConcrete() && isRealNumericOrLogical(joined.type.dtype)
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

namespace {

// MATLAB operator -> its function name (the key transfer rules register
// under). Returns empty for an unhandled operator (-> Dynamic). The
// short-circuit operators && / || are intentionally left unmapped.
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
        || (base.type.shape.kind == ShapeKind::NDims && base.type.shape.nd.size() == 2);
    if (is2DSrc && nsub == 2) {
        const bool c1Bare  = expr.children[1]->type == NodeType::COLON_EXPR
                             && expr.children[1]->children.empty();
        const bool c2Bare  = expr.children[2]->type == NodeType::COLON_EXPR
                             && expr.children[2]->children.empty();
        const bool c1Range = expr.children[1]->type == NodeType::COLON_EXPR
                             && expr.children[1]->children.size() == 2;
        const bool c2Range = expr.children[2]->type == NodeType::COLON_EXPR
                             && expr.children[2]->children.size() == 2;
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
        if ((c1Bare && c2Range) || (c1Range && c2Bare) || (c1Range && c2Range)) {
            const bool true2D =
                (base.type.shape.kind == ShapeKind::KnownDims && base.type.shape.rows > 1
                 && base.type.shape.cols > 1)
                || (base.type.shape.kind == ShapeKind::NDims && base.type.shape.nd.size() == 2);
            if (true2D)
                return {InferredType::concrete(base.type.dtype, Shape::ndShape({0, 0})),
                        ConstVal::unknown()};
        }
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

AbstractValue inferExpr(const ASTNode &expr, const TypeEnv &env,
                        const TransferRegistry &reg, const ClassRegistry *classes)
{
    switch (expr.type) {
    case NodeType::NUMBER_LITERAL:
        return {InferredType::scalar(ValueType::DOUBLE), ConstVal::known(expr.numValue)};

    case NodeType::IMAG_LITERAL:
        return {InferredType::scalar(ValueType::COMPLEX), ConstVal::unknown()};

    case NodeType::BOOL_LITERAL:
        return {InferredType::scalar(ValueType::LOGICAL),
                ConstVal::known(expr.boolValue ? 1.0 : 0.0)};

    case NodeType::STRING_LITERAL:
        // single-quoted char row 1 x len
        return {InferredType::concrete(ValueType::CHAR,
                                       Shape::dims(1, expr.strValue.size())),
                ConstVal::unknown()};

    case NodeType::DQSTRING_LITERAL:
        // double-quoted string scalar
        return {InferredType::scalar(ValueType::STRING), ConstVal::unknown()};

    case NodeType::IDENTIFIER:
        if (env.has(expr.strValue)) return env.get(expr.strValue);
        if (expr.strValue == "true")
            return {InferredType::scalar(ValueType::LOGICAL), ConstVal::known(1.0)};
        if (expr.strValue == "false")
            return {InferredType::scalar(ValueType::LOGICAL), ConstVal::known(0.0)};
        if (!(reg.userFunctions() && reg.userFunctions()->has(expr.strValue))) {
            if (expr.strValue == "pi")
                return {InferredType::scalar(ValueType::DOUBLE),
                        ConstVal::known(3.14159265358979323846)};
            if (expr.strValue == "eps")
                return {InferredType::scalar(ValueType::DOUBLE),
                        ConstVal::known(2.2204460492503131e-16)};
            if (expr.strValue == "inf" || expr.strValue == "Inf"
                || expr.strValue == "nan" || expr.strValue == "NaN")
                return {InferredType::scalar(ValueType::DOUBLE), ConstVal::unknown()};
        }
        return env.get(expr.strValue);

    case NodeType::COLON_EXPR:
        // a:b or a:s:b — a double row vector of (statically) unknown
        // length. (Integer-typed colons are a deferred gap.)
        return {InferredType::concrete(ValueType::DOUBLE, Shape::rowVector()),
                ConstVal::unknown()};

    case NodeType::END_VAL:
        // `end` inside an index is a scalar double (the indexed extent). Its VALUE
        // is supplied by the emitter's end-context; here we only fix the TYPE so the
        // index planner classifies e.g. x(end), x(end-1) as a scalar (LinearScalar).
        return {InferredType::scalar(ValueType::DOUBLE), ConstVal::unknown()};

    case NodeType::BINARY_OP: {
        if (expr.children.size() != 2) return AbstractValue::dynamic();
        const keel::StringRef fn = opFuncName(expr.strValue, /*unary=*/false);
        if (fn.empty()) return AbstractValue::dynamic();
        const AbstractValue a  = inferExpr(*expr.children[0], env, reg, classes);
        const AbstractValue b  = inferExpr(*expr.children[1], env, reg, classes);
        const InferredType  rt = reg.apply(fn, {a.asArg(), b.asArg()});
        ConstVal            cv = ConstVal::unknown();
        if (rt.isConcrete() && rt.shape.isScalar() && rt.dtype == ValueType::DOUBLE
            && a.constant.isKnown() && b.constant.isKnown()) {
            if (expr.strValue == "+")
                cv = ConstVal::known(a.constant.value + b.constant.value);
            else if (expr.strValue == "-")
                cv = ConstVal::known(a.constant.value - b.constant.value);
            else if (expr.strValue == "*" || expr.strValue == ".*")
                cv = ConstVal::known(a.constant.value * b.constant.value);
            else if ((expr.strValue == "/" || expr.strValue == "./") && b.constant.value != 0.0)
                cv = ConstVal::known(a.constant.value / b.constant.value);
        }
        return {rt, cv};
    }

    case NodeType::UNARY_OP: {
        if (expr.children.size() != 1) return AbstractValue::dynamic();
        const keel::StringRef fn = opFuncName(expr.strValue, /*unary=*/true);
        if (fn.empty()) return AbstractValue::dynamic();
        const AbstractValue a  = inferExpr(*expr.children[0], env, reg, classes);
        const InferredType  rt = reg.apply(fn, {a.asArg()});
        ConstVal            cv = ConstVal::unknown();
        if (a.constant.isKnown() && rt.isConcrete() && rt.shape.isScalar()) {
            if (expr.strValue == "-")
                cv = ConstVal::known(-a.constant.value);
            else if (expr.strValue == "+")
                cv = ConstVal::known(a.constant.value);
            else if (expr.strValue == "~" || expr.strValue == "!")
                cv = ConstVal::known(a.constant.value == 0.0 ? 1.0 : 0.0);
        }
        return {rt, cv};
    }

    case NodeType::DYNAMIC_FIELD_ACCESS:  // s.('a') : a CONSTANT name folds via structFieldLocal
    case NodeType::FIELD_ACCESS: {
        // obj.field : strValue = field name, children[0] = object expr.
        if (expr.children.empty()) return AbstractValue::dynamic();
        // s(i).a : struct-ARRAY field read (SoA, G2.5) -> the field-array _numkit_fld_s_a's ELEMENT
        // type. The base is CALL(IDENTIFIER s, idx); s itself is not a value (only field-arrays
        // exist), so this is matched BEFORE inferring the base as a normal expression.
        if (expr.children[0]->type == NodeType::CALL && !expr.children[0]->children.empty()
            && expr.children[0]->children[0]->type == NodeType::IDENTIFIER) {
            const keel::StringRef sv  = expr.children[0]->children[0]->strValue;
            const keel::String    fld = keel::format("_numkit_fld_{}_{}", sv, expr.strValue);
            if (env.has(fld)) {
                const InferredType at = env.get(fld).type;  // the field-array (1-D)
                if (at.isConcrete())
                    return {InferredType::scalar(at.dtype), ConstVal::unknown()};
            }
        }
        const AbstractValue base = inferExpr(*expr.children[0], env, reg, classes);
        // Plain struct: a synthesized field-local from a prior `s.f = ...` (field-
        // flattening; no struct type), generalised to a NESTED chain s.a.b via the
        // chain helper. The immediate base being non-object gates struct-vs-object at
        // every level (a sub-struct s.a is itself Dynamic, not a value). Before the
        // classdef path.
        if (!base.type.isObject()) {
            const keel::String fld = structFieldLocal(expr);
            if (!fld.empty()) {
                if (env.has(fld)) return env.get(fld);
                keel::String              rootVar;
                keel::Array<keel::String> path;
                if (extractStructFieldChain(expr, rootVar, path)) {
                    if (const InferredType *ft =
                            lookupNestedStructField(env.get(rootVar).type, path))
                        return {*ft, ConstVal::unknown()};
                }
                return AbstractValue::dynamic();
            }
        }
        // Object field (classdef): typed only with a class registry + known field;
        // otherwise Dynamic (sound — non-class code, or a handle we cannot class).
        if (!classes || !base.type.isObject()) return AbstractValue::dynamic();
        const ClassInfo *ci = classes->byId(base.type.classId);
        if (!ci) return AbstractValue::dynamic();
        const ClassField *f = ci->field(expr.strValue);
        if (!f) return AbstractValue::dynamic();
        return {f->type, ConstVal::unknown()};
    }

    case NodeType::CALL: {
        if (expr.children.empty()) return AbstractValue::dynamic();
        const ASTNode &callee = *expr.children[0];

        // Evaluate the arguments (children[1..]).
        keel::Array<AbstractValue> argVals;
        keel::Array<ArgInfo>       argInfos;
        argVals.reserve(expr.children.size() - 1);
        argInfos.reserve(expr.children.size() - 1);
        for (keel::usize i = 1; i < expr.children.size(); ++i) {
            argVals.push_back(inferExpr(*expr.children[i], env, reg, classes));
            argInfos.push_back(argVals.back().asArg());
        }

        if (callee.type == NodeType::IDENTIFIER) {
            const keel::String &name = callee.strValue;
            // MATLAB ambiguity: `name(...)` is an indexed read when `name`
            // is a variable in scope, otherwise a function call (or a class
            // constructor, registered as a transfer).
            if (env.has(name))
                return indexCallResult(env.get(name), expr, argVals);
            InferredType rt = reg.apply(name, argInfos);
            if ((name == "zeros" || name == "ones")
                && !(reg.userFunctions() && reg.userFunctions()->has(name))) {
                auto classNameDtype = [](keel::StringRef cls, ValueType &vtOut) -> bool {
                    if (cls == "double")  { vtOut = ValueType::DOUBLE;  return true; }
                    if (cls == "single")  { vtOut = ValueType::SINGLE;  return true; }
                    if (cls == "logical") { vtOut = ValueType::LOGICAL; return true; }
                    if (cls == "int8")    { vtOut = ValueType::INT8;    return true; }
                    if (cls == "int16")   { vtOut = ValueType::INT16;   return true; }
                    if (cls == "int32")   { vtOut = ValueType::INT32;   return true; }
                    if (cls == "int64")   { vtOut = ValueType::INT64;   return true; }
                    if (cls == "uint8")   { vtOut = ValueType::UINT8;   return true; }
                    if (cls == "uint16")  { vtOut = ValueType::UINT16;  return true; }
                    if (cls == "uint32")  { vtOut = ValueType::UINT32;  return true; }
                    if (cls == "uint64")  { vtOut = ValueType::UINT64;  return true; }
                    return false;
                };
                auto isStrNode = [](const ASTNode &n) -> bool {
                    return n.type == NodeType::STRING_LITERAL
                           || n.type == NodeType::DQSTRING_LITERAL;
                };
                const keel::usize nargs = argInfos.size();
                keel::usize       dimCount = nargs;
                ValueType         explicitVt = ValueType::DOUBLE;
                bool              hasExplicitVt = false;
                if (nargs >= 2 && expr.children[nargs - 1]
                    && isStrNode(*expr.children[nargs - 1])
                    && expr.children[nargs - 1]->strValue == "like") {
                    if (argVals[nargs - 1].type.isConcrete()
                        && !argVals[nargs - 1].type.isStruct()
                        && !argVals[nargs - 1].type.isObject()) {
                        explicitVt    = argVals[nargs - 1].type.dtype;
                        hasExplicitVt = true;
                        dimCount      = nargs - 2;
                    } else {
                        rt = InferredType::dynamic();
                    }
                } else if (nargs >= 1 && expr.children[nargs]
                           && isStrNode(*expr.children[nargs])
                           && classNameDtype(expr.children[nargs]->strValue, explicitVt)) {
                    hasExplicitVt = true;
                    dimCount      = nargs - 1;
                }
                if (hasExplicitVt) {
                    rt = reg.apply(name, keel::ArrayRef<ArgInfo>(argInfos.data(), dimCount));
                    if (rt.isConcrete())
                        rt.dtype = explicitVt;
                }
                // Preserve exact source shape kind for `zeros(size(V), ...)` / `ones(size(V), ...)`.
                if (rt.isConcrete() && dimCount == 1 && expr.children[1]
                    && expr.children[1]->type == NodeType::CALL
                    && expr.children[1]->children.size() == 2
                    && expr.children[1]->children[0]
                    && expr.children[1]->children[0]->type == NodeType::IDENTIFIER
                    && expr.children[1]->children[0]->strValue == "size"
                    && !env.has("size")
                    && !(reg.userFunctions() && reg.userFunctions()->has("size"))) {
                    const AbstractValue srcAv = inferExpr(*expr.children[1]->children[1], env, reg, classes);
                    if (srcAv.type.isConcrete() && srcAv.type.shape.kind != ShapeKind::Unknown) {
                        if (srcAv.type.shape.kind == ShapeKind::KnownDims) {
                            rt.shape = Shape::ndShape({0, 0});
                        } else if (srcAv.type.shape.kind == ShapeKind::NDims) {
                            rt.shape = Shape::ndShape(
                                keel::Array<keel::usize>(srcAv.type.shape.nd.size(), keel::usize{0}));
                        } else {
                            rt.shape = srcAv.type.shape;
                        }
                    }
                }
            }
            if (rt.isDynamic() && reg.userFunctions() && reg.userFunctions()->has(name)) {
                const keel::Array<InferredType> outs = reg.applyMulti(name, argInfos);
                if (outs.size() > 1) rt = outs[0];
            }
            if (name == "sqrt" && argVals.size() == 1
                && !(reg.userFunctions() && reg.userFunctions()->has("sqrt"))) {
                if (rt.isConcrete() && rt.shape.isScalar() && rt.dtype == ValueType::DOUBLE
                    && argVals[0].constant.isKnown() && argVals[0].constant.value >= 0.0) {
                    return {rt, ConstVal::known(keel::sqrt(argVals[0].constant.value))};
                }
                if (rt.isDynamic() && argVals[0].type.isConcrete()
                    && (argVals[0].type.dtype == ValueType::DOUBLE
                        || argVals[0].type.dtype == ValueType::SINGLE)) {
                    if (expr.children[1]
                        && isExprNonNeg(*expr.children[1], env, reg, classes))
                        rt = InferredType::concrete(argVals[0].type.dtype, argVals[0].type.shape);
                }
            }
            return {rt, ConstVal::unknown()};
        }
        // s.v(k) / s.a.v(k): indexing a struct array FIELD (field-flattening). The callee is
        // FIELD_ACCESS on a non-object base var -> index the field-local array.
        // (An object method obj.m(args) falls through to the method path below.)
        if ((callee.type == NodeType::FIELD_ACCESS
             || callee.type == NodeType::DYNAMIC_FIELD_ACCESS)
            && !callee.children.empty()
            && !inferExpr(*callee.children[0], env, reg, classes).type.isObject()) {
            const keel::String fld = structFieldLocal(callee);
            if (!fld.empty()) {
                if (env.has(fld)) return indexCallResult(env.get(fld), expr, argVals);
                keel::String              rootVar;
                keel::Array<keel::String> path;
                if (extractStructFieldChain(callee, rootVar, path)) {
                    if (const InferredType *ft =
                            lookupNestedStructField(env.get(rootVar).type, path))
                        return indexCallResult({*ft, ConstVal::unknown()}, expr, argVals);
                }
                return AbstractValue::dynamic();
            }
        }
        // Method call `obj.m(args)`: callee is FIELD_ACCESS. Resolve the
        // object's class, prepend the object as the implicit first argument,
        // and dispatch via the "Class::m" transfer (registerClassMethods).
        if (callee.type == NodeType::FIELD_ACCESS && classes && !callee.children.empty()) {
            const AbstractValue base = inferExpr(*callee.children[0], env, reg, classes);
            if (!base.type.isObject()) return AbstractValue::dynamic();
            const ClassInfo *ci = classes->byId(base.type.classId);
            if (!ci || !ci->method(callee.strValue)) return AbstractValue::dynamic();
            keel::Array<ArgInfo> withSelf;
            withSelf.reserve(argInfos.size() + 1);
            withSelf.push_back(base.asArg());
            for (const auto &ai : argInfos) withSelf.push_back(ai);
            const keel::String mkey = keel::format("{}::{}", ci->name, callee.strValue);
            InferredType       rt   = reg.apply(mkey, withSelf);
            if (rt.isDynamic()) {
                const keel::Array<InferredType> outs = reg.applyMulti(mkey, withSelf);
                if (outs.size() > 1) rt = outs[0];
            }
            return {rt, ConstVal::unknown()};
        }
        // Other non-identifier callee (chained / expression callee) — deferred.
        return AbstractValue::dynamic();
    }

    case NodeType::MATRIX_LITERAL: {
        // Multi-row, each row a SINGLE SCALAR -> vertcat of scalars = a 1-D COLUMN of
        // the common dtype (runtime length). [a; b; c]. (Multi-row with array/row
        // operands = a true 2-D stack, deferred -> Dynamic via the fall-through.)
        if (expr.children.size() > 1) {
            ValueType dt = ValueType::EMPTY;
            bool      ok = true;
            for (const auto &rowN : expr.children) {
                if (!rowN || rowN->children.size() != 1) { ok = false; break; }
                const AbstractValue ev = inferExpr(*rowN->children[0], env, reg, classes);
                if (!ev.type.isConcrete() || !ev.type.shape.isScalar()) { ok = false; break; }
                if (dt == ValueType::EMPTY) dt = ev.type.dtype;
                else if (dt != ev.type.dtype) { ok = false; break; }  // no dtype mix
            }
            if (ok && dt != ValueType::EMPTY)
                return {InferredType::concrete(dt, Shape::colVector()), ConstVal::unknown()};
            // Rectangular grid of SCALARS [a b ...; c d ...] -> an R x C 2-D matrix
            // with compile-time KnownDims(R, C).
            if (expr.children[0] && expr.children[0]->children.size() > 1) {
                const keel::usize C   = expr.children[0]->children.size();
                ValueType         gdt = ValueType::EMPTY;
                bool              gok = true;
                for (const auto &rowN : expr.children) {
                    if (!rowN || rowN->children.size() != C) { gok = false; break; }
                    for (const auto &el : rowN->children) {
                        if (!el) { gok = false; break; }
                        const AbstractValue ev = inferExpr(*el, env, reg, classes);
                        if (!ev.type.isConcrete() || !ev.type.shape.isScalar()) {
                            gok = false;
                            break;
                        }
                        if (gdt == ValueType::EMPTY) gdt = ev.type.dtype;
                        else if (gdt != ev.type.dtype) { gok = false; break; }
                    }
                    if (!gok) break;
                }
                if (gok && gdt != ValueType::EMPTY)
                    return {InferredType::concrete(gdt, Shape::dims(expr.children.size(), C)),
                            ConstVal::unknown()};
            }
            // Each row a single ROW VECTOR of a common dtype -> a k x n 2-D matrix
            // (vertcat of rows): rows = k (known), cols = n (the rows' length, taken as
            // runtime -> NDims rank-2 ndShape({k, 0}); a runtime-dim 2-D the emitter
            // materialises as an ndRuntimeLocal). All rows must share length n
            // (precondition; MATLAB errors on a mismatch).
            ValueType rdt     = ValueType::EMPTY;
            bool      rowsOk  = true;
            for (const auto &rowN : expr.children) {
                if (!rowN || rowN->children.size() != 1) { rowsOk = false; break; }
                const AbstractValue ev    = inferExpr(*rowN->children[0], env, reg, classes);
                const bool          isRow =
                    ev.type.isConcrete()
                    && (ev.type.shape.kind == ShapeKind::RowVector
                        || (ev.type.shape.kind == ShapeKind::KnownDims
                            && ev.type.shape.rows == 1));
                if (!isRow) { rowsOk = false; break; }
                if (rdt == ValueType::EMPTY) rdt = ev.type.dtype;
                else if (rdt != ev.type.dtype) { rowsOk = false; break; }  // no dtype mix
            }
            if (rowsOk && rdt != ValueType::EMPTY)
                return {InferredType::concrete(rdt, Shape::ndShape({expr.children.size(), 0})),
                        ConstVal::unknown()};
            // Each row a single 2-D MATRIX or a ROW VECTOR of a common dtype -> vertcat
            // [A; B; ...] / [A; r] (appending a row) = a (sum-of-rows) x n matrix (all share
            // the column count; a row vector contributing one row). A runtime-dim 2-D (NDims
            // rank-2; the emitter sets the dims). A block is a matrix (KnownDims rows>1 &
            // cols>1, or an NDims rank-2) or a 1 x n row vector. (All-row-vector is the
            // vertcat-of-rows case above; this reaches the matrix / mixed cases.)
            ValueType vdt     = ValueType::EMPTY;
            bool      matsOk  = true;
            for (const auto &rowN : expr.children) {
                if (!rowN || rowN->children.size() != 1) { matsOk = false; break; }
                const AbstractValue ev      = inferExpr(*rowN->children[0], env, reg, classes);
                const bool          isBlock =
                    ev.type.isConcrete()
                    && ((ev.type.shape.kind == ShapeKind::KnownDims && ev.type.shape.rows > 1
                         && ev.type.shape.cols > 1)
                        || (ev.type.shape.kind == ShapeKind::NDims
                            && ev.type.shape.nd.size() == 2)
                        || ev.type.shape.kind == ShapeKind::RowVector);  // a 1 x n block
                if (!isBlock) { matsOk = false; break; }
                if (vdt == ValueType::EMPTY) vdt = ev.type.dtype;
                else if (vdt != ev.type.dtype) { matsOk = false; break; }  // no dtype mix
            }
            if (matsOk && vdt != ValueType::EMPTY)
                return {InferredType::concrete(vdt, Shape::ndShape({0, 0})), ConstVal::unknown()};
            // BLOCK-matrix literal [A B; C D]: a multi-row literal whose every row is a
            // HORZCAT of >=1 matrices (the >1-block rows the single-matrix vertcat above
            // does not match). Every element of every row is a 2-D matrix of a common
            // dtype -> a (sum-of-row-heights) x (common-total-cols) runtime-dim 2-D.
            ValueType blkdt = ValueType::EMPTY;
            bool      blkOk = true;
            for (const auto &rowN : expr.children) {
                if (!rowN || rowN->children.empty()) { blkOk = false; break; }
                for (const auto &el : rowN->children) {
                    if (!el) { blkOk = false; break; }
                    const AbstractValue ev    = inferExpr(*el, env, reg, classes);
                    const bool          isMat =
                        ev.type.isConcrete()
                        && ((ev.type.shape.kind == ShapeKind::KnownDims && ev.type.shape.rows > 1
                             && ev.type.shape.cols > 1)
                            || (ev.type.shape.kind == ShapeKind::NDims
                                && ev.type.shape.nd.size() == 2));
                    if (!isMat) { blkOk = false; break; }
                    if (blkdt == ValueType::EMPTY) blkdt = ev.type.dtype;
                    else if (blkdt != ev.type.dtype) { blkOk = false; break; }  // no dtype mix
                }
                if (!blkOk) break;
            }
            if (blkOk && blkdt != ValueType::EMPTY)
                return {InferredType::concrete(blkdt, Shape::ndShape({0, 0})), ConstVal::unknown()};
        }
        // v1: a single-row horzcat [a b ...] -> a 1-D array of the common dtype
        // (runtime length). Each element may be a 1-D array, a char/string literal,
        // or a SCALAR (each contributes its elements). Other multi-row, a 2-D/N-D
        // element, a mixed char/numeric dtype, or empty -> Dynamic.
        if (expr.children.size() != 1 || !expr.children[0]
            || expr.children[0]->children.empty())
            return AbstractValue::dynamic();
        // Single-row literal whose every element is a COLUMN VECTOR (>=2 of them) ->
        // horzcat of columns = an n x k 2-D matrix: cols = k (known), rows = n (the
        // columns' length, taken as runtime -> NDims rank-2 ndShape({0, k}); a runtime-
        // dim 2-D the emitter materialises as an ndRuntimeLocal). All columns must share
        // length n (precondition). Checked before the 1-D horzcat fall-through, which
        // would otherwise flatten columns into a wrong 1-D concatenation.
        if (expr.children[0]->children.size() >= 2) {
            ValueType cdt    = ValueType::EMPTY;
            bool      colsOk = true;
            for (const auto &el : expr.children[0]->children) {
                if (!el) { colsOk = false; break; }
                const AbstractValue ev = inferExpr(*el, env, reg, classes);
                if (!ev.type.isConcrete() || ev.type.shape.kind != ShapeKind::ColVector) {
                    colsOk = false;
                    break;
                }
                if (cdt == ValueType::EMPTY) cdt = ev.type.dtype;
                else if (cdt != ev.type.dtype) { colsOk = false; break; }  // no dtype mix
            }
            if (colsOk && cdt != ValueType::EMPTY)
                return {InferredType::concrete(
                            cdt, Shape::ndShape({0, expr.children[0]->children.size()})),
                        ConstVal::unknown()};
        }
        // Single-row literal whose every element is a 2-D MATRIX or a COLUMN VECTOR (>=2
        // of them, at least one a matrix) -> horizontal concatenation [A B ...] / [A b]
        // (augmented matrix) = a wider matrix (all share the row count; result rows x
        // sum-of-cols, a column vector contributing one column). A runtime-dim 2-D (NDims
        // rank-2; the emitter sets the dims). A block is a matrix (KnownDims rows>1 & cols>1,
        // or an NDims rank-2) or an n x 1 column vector. (All-column-vector is handled by
        // the case above; this reaches the matrix / mixed cases the 1-D horzcat rejects.)
        if (expr.children[0]->children.size() >= 2) {
            ValueType bdt      = ValueType::EMPTY;
            bool      blocksOk = true;
            for (const auto &el : expr.children[0]->children) {
                if (!el) { blocksOk = false; break; }
                const AbstractValue ev = inferExpr(*el, env, reg, classes);
                const bool isBlock =
                    ev.type.isConcrete()
                    && ((ev.type.shape.kind == ShapeKind::KnownDims && ev.type.shape.rows > 1
                         && ev.type.shape.cols > 1)
                        || (ev.type.shape.kind == ShapeKind::NDims
                            && ev.type.shape.nd.size() == 2)
                        || ev.type.shape.kind == ShapeKind::ColVector);  // an n x 1 block
                if (!isBlock) { blocksOk = false; break; }
                if (bdt == ValueType::EMPTY) bdt = ev.type.dtype;
                else if (bdt != ev.type.dtype) { blocksOk = false; break; }  // no dtype mix
            }
            if (blocksOk && bdt != ValueType::EMPTY)
                return {InferredType::concrete(bdt, Shape::ndShape({0, 0})), ConstVal::unknown()};
        }
        ValueType dt     = ValueType::EMPTY;
        bool      allRow = true;
        for (const auto &el : expr.children[0]->children) {
            if (!el) return AbstractValue::dynamic();
            const AbstractValue ev      = inferExpr(*el, env, reg, classes);
            const bool          isMatrix =
                (ev.type.shape.kind == ShapeKind::KnownDims && ev.type.shape.rows > 1
                 && ev.type.shape.cols > 1)
                || ev.type.shape.isNDims()
                || ev.type.shape.kind == ShapeKind::Unknown;
            if (!ev.type.isConcrete() || isMatrix) return AbstractValue::dynamic();
            if (!(ev.type.shape.isScalar() || ev.type.shape.kind == ShapeKind::RowVector
                  || (ev.type.shape.kind == ShapeKind::KnownDims && ev.type.shape.rows == 1)))
                allRow = false;
            if (dt == ValueType::EMPTY) dt = ev.type.dtype;
            else if (dt != ev.type.dtype) return AbstractValue::dynamic();  // no dtype mix
        }
        return {InferredType::concrete(dt, allRow ? Shape::rowVector() : Shape::vector1D()),
                ConstVal::unknown()};
    }

    default:
        return AbstractValue::dynamic();
    }
}

namespace {

// Per-iteration value of a for-loop variable `for v = range`. MATLAB
// iterates the COLUMNS of `range`: a scalar / row / range yields scalars;
// an N-row matrix yields N x 1 columns. A shape we can't pin down yields
// Dynamic (sound).
AbstractValue forIterValue(const InferredType &range)
{
    if (!range.isConcrete()) return AbstractValue::dynamic();
    switch (range.shape.kind) {
    case ShapeKind::Scalar:
    case ShapeKind::RowVector:
        return {InferredType::scalar(range.dtype), ConstVal::unknown()};
    case ShapeKind::KnownDims:
        if (range.shape.rows == 1)  // a row -> scalar per iteration
            return {InferredType::scalar(range.dtype), ConstVal::unknown()};
        return {InferredType::concrete(range.dtype, Shape::dims(range.shape.rows, 1)),
                ConstVal::unknown()};  // columns
    case ShapeKind::ColVector:
        return {InferredType::concrete(range.dtype, Shape::colVector()),
                ConstVal::unknown()};  // single column iteration
    case ShapeKind::Vector1D:
    case ShapeKind::Unknown:
    default:
        return AbstractValue::dynamic();
    }
}

// Fixpoint iteration cap. The lattice has tiny height (a variable can
// only widen Concrete -> Concrete' -> Dynamic), so the monotone sequence
// converges in a handful of steps; this is a defensive backstop.
constexpr keel::i32 kMaxFixpoint = 16;

// Join `t` into a decl-type recorder at variable `name` (Bottom identity
// for a not-yet-present variable). No-op when `declOut` is null.
void recordDecl(DeclTypeRecorder *declOut, keel::StringRef name,
                const InferredType &t)
{
    if (!declOut) return;
    if (InferredType *existing = declOut->get(name)) {
        *existing = join(*existing, t);
    } else {
        declOut->put(keel::String::from(name), t);
    }
}

void seedStructFields(keel::StringRef prefix, const StructLayout &layout,
                      TypeEnv &env, DeclTypeRecorder *declOut)
{
    for (const auto &f : layout.fields) {
        const keel::String fld = keel::format("{}_{}", prefix, f.first);
        env.set(fld, {f.second, ConstVal::unknown()});
        recordDecl(declOut, fld, f.second);
        if (f.second.isStruct() && f.second.structLayout)
            seedStructFields(fld, *f.second.structLayout, env, declOut);
    }
}

void syncIntermediateStructLocals(keel::StringRef rootVar,
                                  keel::ArrayRef<keel::String> path,
                                  const InferredType &rootType,
                                  TypeEnv &env, DeclTypeRecorder *declOut)
{
    keel::String        prefix = keel::format("_numkit_fld_{}", rootVar);
    const InferredType *cur    = &rootType;
    for (keel::usize d = 0; d + 1 < path.size(); ++d) {
        if (!cur->isStruct() || !cur->structLayout) break;
        cur = cur->structLayout->field(path[d]);
        if (!cur) break;
        prefix.push_back('_');
        prefix.append(path[d].as_ref());
        env.set(prefix, {*cur, ConstVal::unknown()});
        recordDecl(declOut, prefix, *cur);
    }
}

// Conservatively mark every variable assigned anywhere within `node` as
// Dynamic (used for statement kinds the straight-line driver does not
// model precisely yet — try/catch, function defs, etc.). Sound.
void markAssignedDynamic(const ASTNode &node, TypeEnv &env,
                         DeclTypeRecorder *declOut = nullptr)
{
    if (node.type == NodeType::ASSIGN && !node.children.empty()
        && node.children[0]->type == NodeType::IDENTIFIER) {
        env.set(node.children[0]->strValue, AbstractValue::dynamic());
        recordDecl(declOut, node.children[0]->strValue, InferredType::dynamic());
    }
    if (node.type == NodeType::MULTI_ASSIGN)
        for (const auto &rn : node.returnNames)
            if (!rn.empty()) {
                env.set(rn, AbstractValue::dynamic());
                recordDecl(declOut, rn, InferredType::dynamic());
            }

    for (const auto &c : node.children)
        if (c) markAssignedDynamic(*c, env, declOut);
    for (const auto &br : node.branches) {
        if (br.cond) markAssignedDynamic(*br.cond, env, declOut);
        if (br.body) markAssignedDynamic(*br.body, env, declOut);
    }
    if (node.elseBranch) markAssignedDynamic(*node.elseBranch, env, declOut);
}

} // namespace

void inferStmt(const ASTNode &stmt, TypeEnv &env, const TransferRegistry &reg,
               DeclTypeRecorder *declOut, const ClassRegistry *classes)
{
    switch (stmt.type) {
    case NodeType::BLOCK:
        for (const auto &c : stmt.children)
            if (c) inferStmt(*c, env, reg, declOut, classes);
        return;

    case NodeType::ASSIGN: {
        if (stmt.children.size() != 2) return;
        const ASTNode &lhs = *stmt.children[0];
        const AbstractValue rhs = inferExpr(*stmt.children[1], env, reg, classes);
        AbstractValue rv = rhs;
        {
            const ASTNode &rn       = *stmt.children[1];
            bool           emptyMat = rn.type == NodeType::MATRIX_LITERAL;
            if (emptyMat)
                for (const auto &row : rn.children)
                    if (row && !row->children.empty()) { emptyMat = false; break; }
            if (emptyMat)
                rv = {InferredType::concrete(ValueType::DOUBLE, Shape::vector1D()),
                      ConstVal::unknown()};
        }
        if (lhs.type == NodeType::IDENTIFIER) {
            const bool rhsNonNeg =
                stmt.children[1] && rv.type.isConcrete() && isRealNumericOrLogical(rv.type.dtype)
                && isExprNonNeg(*stmt.children[1], env, reg, classes);
            env.set(lhs.strValue, rv);
            if (rhsNonNeg) env.setNonNeg(lhs.strValue, true);
            recordDecl(declOut, lhs.strValue, rv.type);
            // A struct-valued assignment (t = structReturningCall() or t = s) also DECLARES
            // all leaf per-field locals (_numkit_fld_t_<f>...) recursively so they hoist and
            // field reads work.
            if (rv.type.isStruct() && rv.type.structLayout) {
                const keel::String pref = keel::format("_numkit_fld_{}", lhs.strValue);
                seedStructFields(pref, *rv.type.structLayout, env, declOut);
            }
        } else if (lhs.type == NodeType::FIELD_ACCESS && !lhs.children.empty()
                   && lhs.children[0]->type == NodeType::CALL
                   && !lhs.children[0]->children.empty()
                   && lhs.children[0]->children[0]->type == NodeType::IDENTIFIER) {
            // s(i).a = v : struct-ARRAY field write (SoA, G2.5). The field-array _numkit_fld_s_a is
            // a 1-D vector of rhs's dtype, GROWABLE via the growth tier (s(i).a=v in a loop
            // builds it). v1: a concrete scalar rhs, a plain-identifier struct-array base s(i).
            if (rhs.type.isConcrete() && rhs.type.shape.isScalar()) {
                const keel::StringRef sv  = lhs.children[0]->children[0]->strValue;
                const keel::String    fld = keel::format("_numkit_fld_{}_{}", sv, lhs.strValue);
                const InferredType    at  = InferredType::concrete(rhs.type.dtype, Shape::vector1D());
                env.set(fld, {at, ConstVal::unknown()});
                recordDecl(declOut, fld, at);
            }
        } else if (lhs.type == NodeType::FIELD_ACCESS
                   || lhs.type == NodeType::DYNAMIC_FIELD_ACCESS) {
            if (!lhs.children.empty() && lhs.children[0]->type == NodeType::IDENTIFIER
                && env.get(lhs.children[0]->strValue).type.isObject()) {
                // Writing a field (`obj.f = rhs`) leaves the object's class
                // unchanged — do NOT clobber the base to Dynamic.
                recordDecl(declOut, lhs.children[0]->strValue,
                           env.get(lhs.children[0]->strValue).type);
            } else if (!lhs.children.empty()
                       && !inferExpr(*lhs.children[0], env, reg, classes).type.isObject()) {
                // Plain struct (single-level `s.f = rhs`, constant dynamic `s.('f') = rhs`, or
                // nested chain `s.a.b = rhs`): flatten to `_numkit_fld_...` and update the root
                // struct's nested StructLayout so wholesale struct passing/returning sees all
                // scalar, array, and nested struct fields.
                keel::String              rootVar;
                keel::Array<keel::String> path;
                const keel::String        fld = structFieldLocal(lhs);
                if (!fld.empty() && extractStructFieldChain(lhs, rootVar, path)
                    && !env.get(rootVar).type.isObject()) {
                    env.set(fld, rv);
                    recordDecl(declOut, fld, rv.type);
                    if (rv.type.isStruct() && rv.type.structLayout)
                        seedStructFields(fld, *rv.type.structLayout, env, declOut);
                    const InferredType st =
                        setNestedStructField(env.get(rootVar).type, path, 0, rv.type);
                    env.set(rootVar, {st, ConstVal::unknown()});
                    recordDecl(declOut, rootVar, st);
                    syncIntermediateStructLocals(rootVar, path, st, env, declOut);
                }
            }
        } else if (!lhs.children.empty()) {
            // Indexed assign: either `x(i) = rhs` on an identifier or `s.v(i) = rhs` / `s.a.v(i,j) = rhs`
            // on a flattened struct array field.
            keel::String              base;
            keel::String              structRoot;
            keel::Array<keel::String> structPath;
            bool                      isStructFld = false;
            if (lhs.children[0]->type == NodeType::IDENTIFIER) {
                base = lhs.children[0]->strValue.clone();
            } else if ((lhs.children[0]->type == NodeType::FIELD_ACCESS
                        || lhs.children[0]->type == NodeType::DYNAMIC_FIELD_ACCESS)
                       && extractStructFieldChain(*lhs.children[0], structRoot, structPath)
                       && !env.get(structRoot).type.isObject()) {
                base        = structFieldLocal(*lhs.children[0]);
                isStructFld = !base.empty();
            }
            if (!base.empty()) {
                const AbstractValue cur = env.get(base);
                auto isCompatibleIndexedStore = [](const InferredType &dst, const InferredType &src) {
                    if (!dst.isConcrete() || !src.isConcrete()) return false;
                    if (dst.dtype == src.dtype)
                        return true;
                    const bool srcRealNumOrLog =
                        src.dtype == ValueType::DOUBLE || src.dtype == ValueType::SINGLE
                        || src.dtype == ValueType::LOGICAL || isIntegerType(src.dtype);
                    // Storing real/single/double/complex values into a COMPLEX container keeps COMPLEX.
                    if ((dst.dtype == ValueType::COMPLEX || dst.dtype == ValueType::COMPLEX_SINGLE)
                        && (srcRealNumOrLog || src.dtype == ValueType::COMPLEX
                            || src.dtype == ValueType::COMPLEX_SINGLE))
                        return true;
                    // Storing real numeric/logical values into a DOUBLE/SINGLE/INT container keeps dst dtype.
                    if ((dst.dtype == ValueType::DOUBLE || dst.dtype == ValueType::SINGLE
                         || isIntegerType(dst.dtype))
                        && srcRealNumOrLog)
                        return true;
                    return false;
                };
                if (isCompatibleIndexedStore(cur.type, rhs.type)) {
                    const keel::usize nidx   = lhs.children.size() - 1;
                    const bool        keep2D = nidx == 2
                                        && cur.type.shape.kind == ShapeKind::KnownDims;
                    const bool keepND =
                        cur.type.shape.isNDims()
                        && (nidx == cur.type.shape.ndRank()
                            || (nidx == 2 && lhs.children[2]
                                && lhs.children[2]->type == NodeType::COLON_EXPR
                                && lhs.children[2]->children.empty()));
                    const bool keepColon = nidx == 1 && lhs.children[1]
                                           && lhs.children[1]->type == NodeType::COLON_EXPR
                                           && lhs.children[1]->children.empty();
                    bool keepMask = false;
                    if (nidx == 1 && lhs.children[1]) {
                        const InferredType st =
                            inferExpr(*lhs.children[1], env, reg, classes).type;
                        keepMask = st.isConcrete() && st.dtype == ValueType::LOGICAL
                                   && !st.shape.isScalar();
                    }
                    const Shape &cs    = cur.type.shape;
                    const bool   isRow = cs.kind == ShapeKind::RowVector
                                       || (cs.kind == ShapeKind::KnownDims && cs.rows == 1 && cs.cols > 1)
                                       || (cs.kind == ShapeKind::NDims && cs.nd.size() == 2
                                           && cs.nd[0] == 1 && cs.nd[1] == 0);
                    const bool   isCol = cs.kind == ShapeKind::ColVector
                                       || (cs.kind == ShapeKind::KnownDims && cs.cols == 1 && cs.rows > 1)
                                       || (cs.kind == ShapeKind::NDims && cs.nd.size() == 2
                                           && cs.nd[1] == 1 && cs.nd[0] == 0);
                    const bool   grow1D = nidx == 1 && (cs.isScalar() || cs.isVector1D());
                    const Shape  vec1D  = isRow ? Shape::rowVector()
                                                : (isCol ? Shape::colVector() : Shape::vector1D());
                    const Shape  sh     = (keep2D || keepND || keepColon || keepMask)
                                              ? cs
                                              : (grow1D ? vec1D : Shape::unknown());
                    const InferredType newT =
                        InferredType::concrete(cur.type.dtype, sh);
                    env.set(base, {newT, ConstVal::unknown()});
                    recordDecl(declOut, base, newT);
                    if (isStructFld) {
                        const InferredType st =
                            setNestedStructField(env.get(structRoot).type, structPath, 0, newT);
                        env.set(structRoot, {st, ConstVal::unknown()});
                        recordDecl(declOut, structRoot, st);
                        syncIntermediateStructLocals(structRoot, structPath, st, env, declOut);
                    }
                } else if (isStructFld && !env.has(base) && lhs.children.size() == 2
                           && rhs.type.isConcrete() && rhs.type.shape.isScalar()) {
                    // Growable 1-D struct array field built by indexed stores `s.v(i) = val`.
                    const InferredType newT =
                        InferredType::concrete(rhs.type.dtype, Shape::vector1D());
                    env.set(base, {newT, ConstVal::unknown()});
                    recordDecl(declOut, base, newT);
                    const InferredType st =
                        setNestedStructField(env.get(structRoot).type, structPath, 0, newT);
                    env.set(structRoot, {st, ConstVal::unknown()});
                    recordDecl(declOut, structRoot, st);
                    syncIntermediateStructLocals(structRoot, structPath, st, env, declOut);
                } else {
                    env.set(base, AbstractValue::dynamic());
                    recordDecl(declOut, base, env.get(base).type);
                }
            }
        }
        return;
    }

    case NodeType::COMMAND_CALL:
    case NodeType::EXPR_STMT:
        // Pure type inference: an expression statement has no binding
        // effect we model (side effects are out of scope).
        return;

    case NodeType::IF_STMT: {
        // Each branch body runs on a copy of the incoming env; the merge
        // joins all branch out-envs, plus the fall-through env when the
        // if is not exhaustive (no else).
        TypeEnv merged;
        bool    have = false;
        auto    mergeIn = [&](const TypeEnv &e) {
            merged = have ? joinEnv(merged, e) : e;
            have = true;
        };
        for (const auto &br : stmt.branches) {
            TypeEnv branchEnv = env;
            if (br.body) inferStmt(*br.body, branchEnv, reg, declOut, classes);
            mergeIn(branchEnv);
        }
        if (stmt.elseBranch) {
            TypeEnv elseEnv = env;
            inferStmt(*stmt.elseBranch, elseEnv, reg, declOut, classes);
            mergeIn(elseEnv);
        } else {
            mergeIn(env);  // no branch taken — fall-through
        }
        if (have) env = merged;
        return;
    }

    case NodeType::SWITCH_STMT: {
        // Like IF: join every case body (+ otherwise / fall-through).
        TypeEnv merged;
        bool    have = false;
        auto    mergeIn = [&](const TypeEnv &e) {
            merged = have ? joinEnv(merged, e) : e;
            have = true;
        };
        for (const auto &br : stmt.branches) {
            TypeEnv caseEnv = env;
            if (br.body) inferStmt(*br.body, caseEnv, reg, declOut, classes);
            mergeIn(caseEnv);
        }
        if (stmt.elseBranch) {
            TypeEnv otherEnv = env;
            inferStmt(*stmt.elseBranch, otherEnv, reg, declOut, classes);
            mergeIn(otherEnv);
        } else {
            mergeIn(env);
        }
        if (have) env = merged;
        return;
    }

    case NodeType::FOR_STMT: {
        // for <strValue> = children[0]; children[1]; end
        if (stmt.children.size() != 2) { markAssignedDynamic(stmt, env, declOut); return; }
        const keel::String &loopVar = stmt.strValue;
        const AbstractValue iterVal = forIterValue(
            inferExpr(*stmt.children[0], env, reg, classes).type);
        const bool rangeNonNeg =
            stmt.children[0] && iterVal.type.isConcrete()
            && isRealNumericOrLogical(iterVal.type.dtype)
            && isExprNonNeg(*stmt.children[0], env, reg, classes);
        const ASTNode &body = *stmt.children[1];

        TypeEnv cur       = env;
        bool    converged = false;
        for (keel::i32 i = 0; i < kMaxFixpoint; ++i) {
            TypeEnv bodyEnv = cur;
            bodyEnv.set(loopVar, iterVal);
            if (rangeNonNeg) bodyEnv.setNonNeg(loopVar, true);
            inferStmt(body, bodyEnv, reg, declOut, classes);
            TypeEnv next = joinEnv(cur, bodyEnv);
            if (next == cur) {
                converged = true;
                break;
            }
            cur = next;
        }
        while (!converged) {
            TypeEnv bodyEnv = cur;
            bodyEnv.set(loopVar, iterVal);
            if (rangeNonNeg) bodyEnv.setNonNeg(loopVar, true);
            inferStmt(body, bodyEnv, reg, declOut, classes);
            TypeEnv next = joinEnv(cur, bodyEnv);
            if (next == cur) {
                converged = true;
                break;
            }
            for (auto [k, av] : next.entries()) {
                if (!cur.has(k) || av != cur.get(k)) {
                    cur.set(k, AbstractValue::dynamic());
                    recordDecl(declOut, k, InferredType::dynamic());
                }
            }
        }
        cur.set(loopVar, iterVal);  // loop var keeps its (last) iteration type
        if (rangeNonNeg) cur.setNonNeg(loopVar, true);
        recordDecl(declOut, loopVar, iterVal.type);
        env = cur;
        return;
    }

    case NodeType::WHILE_STMT: {
        // while children[0]; children[1]; end — fixpoint, no loop var.
        if (stmt.children.size() != 2) { markAssignedDynamic(stmt, env, declOut); return; }
        const ASTNode &body = *stmt.children[1];
        TypeEnv cur       = env;
        bool    converged = false;
        for (keel::i32 i = 0; i < kMaxFixpoint; ++i) {
            TypeEnv bodyEnv = cur;
            inferStmt(body, bodyEnv, reg, declOut, classes);
            TypeEnv next = joinEnv(cur, bodyEnv);
            if (next == cur) {
                converged = true;
                break;
            }
            cur = next;
        }
        while (!converged) {
            TypeEnv bodyEnv = cur;
            inferStmt(body, bodyEnv, reg, declOut, classes);
            TypeEnv next = joinEnv(cur, bodyEnv);
            if (next == cur) {
                converged = true;
                break;
            }
            for (auto [k, av] : next.entries()) {
                if (!cur.has(k) || av != cur.get(k)) {
                    cur.set(k, AbstractValue::dynamic());
                    recordDecl(declOut, k, InferredType::dynamic());
                }
            }
        }
        env = cur;
        return;
    }

    case NodeType::MULTI_ASSIGN: {
        // [a, b, ...] = f(args) or [a, b, ...] = obj.m(args). Type each simple-identifier
        // target from the call's corresponding output. Complex lvalue targets (lhsTargets),
        // or an unrecognized RHS, fall back to conservative Dynamic.
        if (stmt.children.empty() || !stmt.lhsTargets.empty()) {
            markAssignedDynamic(stmt, env, declOut);
            return;
        }
        const ASTNode            &rhs = *stmt.children[0];
        keel::Array<InferredType> outs;
        if (rhs.type == NodeType::CALL && !rhs.children.empty()
            && rhs.children[0]->type == NodeType::IDENTIFIER
            && !env.has(rhs.children[0]->strValue)) {
            if (rhs.children[0]->strValue == "size" && rhs.children.size() == 2
                && stmt.returnNames.size() >= 2
                && !(reg.userFunctions() && reg.userFunctions()->has("size"))) {
                const AbstractValue srcAv = inferExpr(*rhs.children[1], env, reg, classes);
                if (srcAv.type.isConcrete() && srcAv.type.shape.kind != ShapeKind::Unknown) {
                    outs.resize(stmt.returnNames.size(), InferredType::scalar(ValueType::DOUBLE));
                }
            } else {
                keel::Array<ArgInfo> argInfos;
                for (keel::usize i = 1; i < rhs.children.size(); ++i)
                    argInfos.push_back(inferExpr(*rhs.children[i], env, reg, classes).asArg());
                outs = reg.applyMulti(rhs.children[0]->strValue, argInfos);
            }
        } else if (rhs.type == NodeType::CALL && !rhs.children.empty()
                   && rhs.children[0]->type == NodeType::FIELD_ACCESS && classes
                   && !rhs.children[0]->children.empty()) {
            const AbstractValue base = inferExpr(*rhs.children[0]->children[0], env, reg, classes);
            if (base.type.isObject()) {
                const ClassInfo *ci = classes->byId(base.type.classId);
                if (ci && ci->method(rhs.children[0]->strValue)) {
                    keel::Array<ArgInfo> withSelf;
                    withSelf.reserve(rhs.children.size());
                    withSelf.push_back(base.asArg());
                    for (keel::usize i = 1; i < rhs.children.size(); ++i)
                        withSelf.push_back(inferExpr(*rhs.children[i], env, reg, classes).asArg());
                    const keel::String mkey = keel::format("{}::{}", ci->name, rhs.children[0]->strValue);
                    outs = reg.applyMulti(mkey, withSelf);
                }
            }
        }
        for (keel::usize i = 0; i < stmt.returnNames.size(); ++i) {
            const keel::String &rn = stmt.returnNames[i];
            if (rn.empty() || rn == "~") continue;  // ignored output
            const InferredType t = (i < outs.size()) ? outs[i] : InferredType::dynamic();
            env.set(rn, {t, ConstVal::unknown()});
            recordDecl(declOut, rn, t);
            if (t.isStruct() && t.structLayout) {
                const keel::String pref = keel::format("_numkit_fld_{}", rn);
                seedStructFields(pref, *t.structLayout, env, declOut);
            }
        }
        return;
    }

    default:
        // try/catch, function defs, etc. — not modelled precisely. Sound
        // fallback: anything they assign -> Dynamic.
        markAssignedDynamic(stmt, env, declOut);
        return;
    }
}

TypeEnv inferProgram(const ASTNode &root, const TransferRegistry &reg)
{
    TypeEnv env;
    inferStmt(root, env, reg);
    return env;
}

} // namespace numkit::codegen
