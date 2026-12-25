// codegen/src/inference_expr.cpp — inferExpr.

#include "inference_internal.hpp"

#include <numkit/codegen/classinfo.hpp>
#include <numkit/codegen/monomorphize.hpp>

#include <keel/array.h>
#include <keel/format.h>

namespace numkit::codegen {

using namespace inference_detail;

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
        if (expr.strValue == "&&" || expr.strValue == "||") {
            const AbstractValue a = inferExpr(*expr.children[0], env, reg, classes);
            const AbstractValue b = inferExpr(*expr.children[1], env, reg, classes);
            ConstVal cv = ConstVal::unknown();
            if (expr.strValue == "&&") {
                if (a.constant.isKnown() && a.constant.value == 0.0)
                    cv = ConstVal::known(0.0);
                else if (a.constant.isKnown() && b.constant.isKnown())
                    cv = ConstVal::known(b.constant.value != 0.0 ? 1.0 : 0.0);
            } else {
                if (a.constant.isKnown() && a.constant.value != 0.0)
                    cv = ConstVal::known(1.0);
                else if (a.constant.isKnown() && b.constant.isKnown())
                    cv = ConstVal::known(b.constant.value != 0.0 ? 1.0 : 0.0);
            }
            return {InferredType::scalar(ValueType::LOGICAL), cv};
        }
        const keel::StringRef fn = opFuncName(expr.strValue, /*unary=*/false);
        if (fn.empty()) return AbstractValue::dynamic();
        const AbstractValue a  = inferExpr(*expr.children[0], env, reg, classes);
        const AbstractValue b  = inferExpr(*expr.children[1], env, reg, classes);
        const InferredType  rt = reg.apply(fn, {a.asArg(), b.asArg()});
        ConstVal            cv = ConstVal::unknown();
        if (rt.isConcrete() && rt.shape.isScalar()
            && a.constant.isKnown() && b.constant.isKnown()) {
            const keel::f64 av = a.constant.value;
            const keel::f64 bv = b.constant.value;
            if (rt.dtype == ValueType::DOUBLE) {
                if (expr.strValue == "+")
                    cv = ConstVal::known(av + bv);
                else if (expr.strValue == "-")
                    cv = ConstVal::known(av - bv);
                else if (expr.strValue == "*" || expr.strValue == ".*")
                    cv = ConstVal::known(av * bv);
                else if ((expr.strValue == "/" || expr.strValue == "./") && bv != 0.0)
                    cv = ConstVal::known(av / bv);
            } else if (rt.dtype == ValueType::LOGICAL) {
                if (expr.strValue == "<") cv = ConstVal::known(av < bv ? 1.0 : 0.0);
                else if (expr.strValue == "<=") cv = ConstVal::known(av <= bv ? 1.0 : 0.0);
                else if (expr.strValue == ">") cv = ConstVal::known(av > bv ? 1.0 : 0.0);
                else if (expr.strValue == ">=") cv = ConstVal::known(av >= bv ? 1.0 : 0.0);
                else if (expr.strValue == "==") cv = ConstVal::known(av == bv ? 1.0 : 0.0);
                else if (expr.strValue == "~=" || expr.strValue == "!=")
                    cv = ConstVal::known(av != bv ? 1.0 : 0.0);
            }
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
            // Language ambiguity: `name(...)` is an indexed read when `name`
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
            if ((name == "sqrt" || name == "log" || name == "log2" || name == "log10")
                && argVals.size() == 1
                && !(reg.userFunctions() && reg.userFunctions()->has(name))) {
                if (name == "sqrt" && rt.isConcrete() && rt.shape.isScalar() && rt.dtype == ValueType::DOUBLE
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
            // (precondition; the reference engine errors on a mismatch).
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


} // namespace numkit::codegen
