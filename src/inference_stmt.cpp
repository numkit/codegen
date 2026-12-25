// codegen/src/inference_stmt.cpp — inferStmt and inferProgram.

#include "inference_internal.hpp"

#include <numkit/codegen/classinfo.hpp>
#include <numkit/codegen/monomorphize.hpp>

#include <keel/array.h>
#include <keel/format.h>

namespace numkit::codegen {

using namespace inference_detail;

namespace {

// Per-iteration value of a for-loop variable `for v = range`. The language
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
        // Each branch body runs on a copy of the incoming env; skip provably-false
        // branches and stop at the first provably-true branch (constant folding).
        TypeEnv merged;
        bool    have       = false;
        bool    exhaustive = false;
        auto    mergeIn = [&](const TypeEnv &e) {
            merged = have ? joinEnv(merged, e) : e;
            have = true;
        };
        for (const auto &br : stmt.branches) {
            if (br.cond) {
                const AbstractValue condAv = inferExpr(*br.cond, env, reg, classes);
                if (condAv.type.isConcrete() && condAv.type.shape.isScalar()
                    && condAv.constant.isKnown()) {
                    if (condAv.constant.value == 0.0) continue;
                    TypeEnv branchEnv = env;
                    if (br.body) inferStmt(*br.body, branchEnv, reg, declOut, classes);
                    mergeIn(branchEnv);
                    exhaustive = true;
                    break;
                }
            }
            TypeEnv branchEnv = env;
            if (br.body) inferStmt(*br.body, branchEnv, reg, declOut, classes);
            mergeIn(branchEnv);
        }
        if (!exhaustive) {
            if (stmt.elseBranch) {
                TypeEnv elseEnv = env;
                inferStmt(*stmt.elseBranch, elseEnv, reg, declOut, classes);
                mergeIn(elseEnv);
            } else {
                mergeIn(env);  // no branch taken — fall-through
            }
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
