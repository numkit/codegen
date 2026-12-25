// codegen/src/ir/ir_lower_stmt.cpp — AST statement -> Typed Lowering IR.

#include "ir_internal.hpp"

#include <keel/format.h>

namespace numkit::codegen::ir_detail {

namespace {

IrStmtPtr lowerAssignStmt(const ASTNode &stmt, FuncLoweringCtx &ctx)
{
    if (stmt.children.size() != 2u || !stmt.children[0] || !stmt.children[1]) {
        ctx.ms.noteSdk(ctx.fn, stmt.line, "malformed assignment");
        return makeStmt(IrStmtKind::SdkStmt, stmt.line);
    }

    const ASTNode &lhs = *stmt.children[0];
    const ASTNode &rhs = *stmt.children[1];
    const AbstractValue rhsAv = inferExpr(rhs, ctx.env,
                                          ctx.ms.project.registry, ctx.classesPtr());
    IrExprPtr rhsIr = lowerExpr(rhs, ctx);

    // 0. Chained lvalue: `s.a.b = rhs`, `s.(t).TL_at_zr(jj, :) = rhs`, `a{1}.b = rhs`, etc.
    auto isAccessNode = [](NodeType nt) noexcept {
        return nt == NodeType::FIELD_ACCESS || nt == NodeType::DYNAMIC_FIELD_ACCESS
               || nt == NodeType::CALL || nt == NodeType::INDEX
               || nt == NodeType::CELL_INDEX;
    };
    if (isAccessNode(lhs.type) && !lhs.children.empty() && lhs.children[0]
        && lhs.children[0]->type != NodeType::IDENTIFIER) {
        keel::Array<const ASTNode *> chain;
        const ASTNode *cur = &lhs;
        while (cur && isAccessNode(cur->type) && !cur->children.empty()) {
            chain.push_back(cur);
            cur = cur->children[0].get();
        }
        if (cur && cur->type == NodeType::IDENTIFIER && chain.size() >= 2u) {
            // Reverse so chain[0] is outermost access on root, chain.back() is leaf write.
            for (keel::usize l = 0u, r = chain.size() - 1u; l < r; ++l, --r) {
                const ASTNode *tmp = chain[l];
                chain[l] = chain[r];
                chain[r] = tmp;
            }
            const AbstractValue rootAv = ctx.env.get(cur->strValue);
            const IrVar rootVar = ctx.ensureLocal(cur->strValue, rootAv.type).clone();

            // Pure static struct/class field chain: emit direct `s.a.b = rhs;` / `obj->a.b = rhs;`.
            if (!rootVar.type.isDynamic()) {
                bool allFields = true;
                IrType curType = rootVar.type.clone();
                keel::String tgt = rootVar.cppName.clone();
                for (keel::usize d = 0u; d + 1u < chain.size(); ++d) {
                    if (chain[d]->type != NodeType::FIELD_ACCESS
                        || (!curType.isStruct() && !curType.isClass())) {
                        allFields = false;
                        break;
                    }
                    const IrType nextType = lowerFieldTypeOf(curType, chain[d]->strValue, ctx.ms.mod);
                    if (!nextType.isStruct() && !nextType.isClass()) {
                        allFields = false;
                        break;
                    }
                    tgt.append(curType.rep == IrRepKind::ClassHandle ? "->" : ".");
                    tgt.append(sanitizeCppIdent(chain[d]->strValue).as_ref());
                    curType = nextType.clone();
                }
                if (allFields && chain.back()->type == NodeType::FIELD_ACCESS
                    && (curType.isStruct() || curType.isClass())) {
                    const IrType leafType = lowerFieldTypeOf(curType, chain.back()->strValue, ctx.ms.mod);
                    auto ws = makeStmt(IrStmtKind::AssignField, stmt.line);
                    ws->targetCppName = keel::move(tgt);
                    ws->auxName       = chain.back()->strValue.clone();
                    ws->rhs           = coerceExpr(keel::move(rhsIr), leafType, stmt.line);
                    inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
                    return ws;
                }
            }

            if (rootVar.type.isDynamic()) {
                ctx.ms.noteSdk(ctx.fn, stmt.line, "chained dynamic lvalue assignment");
                const keel::usize nTemps = chain.size() - 1u;
                keel::Array<keel::String> temps;
                temps.reserve(nTemps);
                for (keel::usize d = 0u; d < nTemps; ++d) {
                    const keel::String tname = keel::format("__numkit_chain_{}_{}", stmt.line, d);
                    temps.push_back(ctx.ensureLocal(tname, InferredType::dynamic()).cppName.clone());
                }

                auto blk = makeStmt(IrStmtKind::Block, stmt.line);
                auto makeVarRef = [&](keel::StringRef cpp) {
                    auto ref = makeExpr(IrExprKind::VarRef, IrType::dynamicType(), stmt.line);
                    ref->strVal = keel::String::from(cpp);
                    return ref;
                };
                auto emitWriteStep = [&](const ASTNode *step, keel::StringRef tgt, IrExprPtr val) {
                    if (step->type == NodeType::FIELD_ACCESS) {
                        auto ws = makeStmt(IrStmtKind::AssignField, stmt.line);
                        ws->targetCppName = keel::String::from(tgt);
                        ws->auxName = step->strValue.clone();
                        ws->rhs = boxExpr(keel::move(val), stmt.line);
                        return ws;
                    }
                    if (step->type == NodeType::DYNAMIC_FIELD_ACCESS && step->children.size() >= 2u) {
                        auto ws = makeStmt(IrStmtKind::AssignDynField, stmt.line);
                        ws->targetCppName = keel::String::from(tgt);
                        ws->expr = boxExpr(lowerExpr(*step->children[1], ctx), stmt.line);
                        ws->rhs  = boxExpr(keel::move(val), stmt.line);
                        return ws;
                    }
                    if (step->type == NodeType::CELL_INDEX) {
                        auto ws = makeStmt(IrStmtKind::AssignCell, stmt.line);
                        ws->targetCppName = keel::String::from(tgt);
                        for (keel::usize k = 1u; k < step->children.size(); ++k)
                            if (step->children[k])
                                ws->subs.push_back(boxExpr(lowerExpr(*step->children[k], ctx, true), stmt.line));
                        ws->rhs = boxExpr(keel::move(val), stmt.line);
                        return ws;
                    }
                    auto ws = makeStmt(IrStmtKind::AssignIndex, stmt.line);
                    ws->targetCppName = keel::String::from(tgt);
                    ws->indexForm = IndexForm::Runtime;
                    for (keel::usize k = 1u; k < step->children.size(); ++k)
                        if (step->children[k])
                            ws->subs.push_back(boxExpr(lowerExpr(*step->children[k], ctx, true), stmt.line));
                    ws->rhs = boxExpr(keel::move(val), stmt.line);
                    return ws;
                };

                // Forward reads (auto-vivify missing intermediate struct fields).
                for (keel::usize d = 0u; d < nTemps; ++d) {
                    const ASTNode *step = chain[d];
                    const keel::StringRef src = (d == 0u) ? rootVar.cppName.as_ref() : temps[d - 1u].as_ref();
                    auto rs = makeStmt(IrStmtKind::AssignVar, stmt.line);
                    rs->targetCppName = temps[d].clone();
                    if (step->type == NodeType::FIELD_ACCESS) {
                        auto fr = makeExpr(IrExprKind::FieldRead, IrType::dynamicType(), stmt.line);
                        fr->strVal  = step->strValue.clone();
                        fr->boolVal = true;
                        fr->args.push_back(boxExpr(makeVarRef(src), stmt.line));
                        rs->rhs = keel::move(fr);
                    } else if (step->type == NodeType::DYNAMIC_FIELD_ACCESS && step->children.size() >= 2u) {
                        auto dr = makeExpr(IrExprKind::DynFieldRead, IrType::dynamicType(), stmt.line);
                        dr->boolVal = true;
                        dr->args.push_back(boxExpr(makeVarRef(src), stmt.line));
                        dr->args.push_back(boxExpr(lowerExpr(*step->children[1], ctx), stmt.line));
                        rs->rhs = keel::move(dr);
                    } else if (step->type == NodeType::CELL_INDEX) {
                        auto cr = makeExpr(IrExprKind::CellRead, IrType::dynamicType(), stmt.line);
                        cr->args.push_back(boxExpr(makeVarRef(src), stmt.line));
                        for (keel::usize k = 1u; k < step->children.size(); ++k)
                            if (step->children[k])
                                cr->args.push_back(boxExpr(lowerExpr(*step->children[k], ctx, true), stmt.line));
                        rs->rhs = keel::move(cr);
                    } else {
                        auto ir = makeExpr(IrExprKind::IndexRead, IrType::dynamicType(), stmt.line);
                        ir->indexForm = IndexForm::Runtime;
                        ir->args.push_back(boxExpr(makeVarRef(src), stmt.line));
                        for (keel::usize k = 1u; k < step->children.size(); ++k)
                            if (step->children[k])
                                ir->args.push_back(boxExpr(lowerExpr(*step->children[k], ctx, true), stmt.line));
                        rs->rhs = keel::move(ir);
                    }
                    blk->stmts.push_back(keel::move(rs));
                }

                // Leaf mutation
                blk->stmts.push_back(emitWriteStep(chain.back(), temps.back(), keel::move(rhsIr)));

                // Reverse write-backs
                for (keel::usize d = nTemps; d > 0u; --d) {
                    const keel::usize idx = d - 1u;
                    const keel::StringRef tgt = (idx == 0u) ? rootVar.cppName.as_ref() : temps[idx - 1u].as_ref();
                    blk->stmts.push_back(emitWriteStep(chain[idx], tgt, makeVarRef(temps[idx])));
                }
                inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
                return blk;
            }
        }
    }

    // 1. Plain variable assignment: `x = rhs`
    if (lhs.type == NodeType::IDENTIFIER) {
        const IrVar &dst = ctx.ensureLocal(lhs.strValue, rhsAv.type);
        auto st = makeStmt(IrStmtKind::AssignVar, stmt.line);
        st->targetCppName = dst.cppName.clone();
        st->rhs = coerceExpr(keel::move(rhsIr), dst.type, stmt.line);
        inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
        return st;
    }

    // 2. Dynamic field write: `s.(expr) = rhs`
    if (lhs.type == NodeType::DYNAMIC_FIELD_ACCESS && lhs.children.size() == 2u
        && lhs.children[0] && lhs.children[1]) {
        ctx.ms.noteSdk(ctx.fn, stmt.line, "dynamic field assignment");
        auto st = makeStmt(IrStmtKind::AssignDynField, stmt.line);
        if (lhs.children[0]->type == NodeType::IDENTIFIER) {
            const IrVar &dst = ctx.ensureLocal(lhs.children[0]->strValue, InferredType::dynamic());
            st->targetCppName = dst.cppName.clone();
        }
        st->expr = boxExpr(lowerExpr(*lhs.children[1], ctx), stmt.line);
        st->rhs  = boxExpr(keel::move(rhsIr), stmt.line);
        inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
        return st;
    }

    // 3. Static field write: `s.f = rhs` or `obj.f = rhs`
    if (lhs.type == NodeType::FIELD_ACCESS && !lhs.children.empty() && lhs.children[0]) {
        const AbstractValue baseAv = inferExpr(*lhs.children[0], ctx.env,
                                               ctx.ms.project.registry, ctx.classesPtr());
        auto st = makeStmt(IrStmtKind::AssignField, stmt.line);
        st->auxName = lhs.strValue.clone();
        if (lhs.children[0]->type == NodeType::IDENTIFIER) {
            const IrVar &dst = ctx.ensureLocal(lhs.children[0]->strValue, baseAv.type);
            st->targetCppName = dst.cppName.clone();
            if (dst.type.isStruct() || dst.type.isClass()) {
                const IrType fldType = lowerFieldTypeOf(dst.type, lhs.strValue, ctx.ms.mod);
                if (fldType.isDynamic())
                    ctx.ms.noteSdk(ctx.fn, stmt.line, keel::format("dynamic field write '.{}'", lhs.strValue));
                st->rhs = coerceExpr(keel::move(rhsIr), fldType, stmt.line);
            } else {
                ctx.ms.noteSdk(ctx.fn, stmt.line, keel::format("dynamic field write '.{}'", lhs.strValue));
                st->rhs = boxExpr(keel::move(rhsIr), stmt.line);
            }
        } else {
            ctx.ms.noteSdk(ctx.fn, stmt.line, keel::format("dynamic field write '.{}'", lhs.strValue));
            st->expr = boxExpr(lowerExpr(*lhs.children[0], ctx), stmt.line);
            st->rhs  = boxExpr(keel::move(rhsIr), stmt.line);
        }
        inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
        return st;
    }

    // 4. Cell write: `c{i} = rhs`
    if (lhs.type == NodeType::CELL_INDEX && !lhs.children.empty() && lhs.children[0]) {
        ctx.ms.noteSdk(ctx.fn, stmt.line, "cell element assignment");
        auto st = makeStmt(IrStmtKind::AssignCell, stmt.line);
        if (lhs.children[0]->type == NodeType::IDENTIFIER) {
            const IrVar &dst = ctx.ensureLocal(lhs.children[0]->strValue, InferredType::dynamic());
            st->targetCppName = dst.cppName.clone();
        }
        for (keel::usize i = 1u; i < lhs.children.size(); ++i) {
            if (lhs.children[i])
                st->subs.push_back(boxExpr(lowerExpr(*lhs.children[i], ctx, true), stmt.line));
        }
        st->rhs = boxExpr(keel::move(rhsIr), stmt.line);
        inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
        return st;
    }

    // 5. Indexed write: `a(i) = rhs`, `a(i, j) = rhs`
    if ((lhs.type == NodeType::CALL || lhs.type == NodeType::INDEX)
        && !lhs.children.empty() && lhs.children[0]) {
        auto st = makeStmt(IrStmtKind::AssignIndex, stmt.line);
        AbstractValue baseAv = AbstractValue::dynamic();
        IrType targetType = IrType::dynamicType();
        if (lhs.children[0]->type == NodeType::IDENTIFIER) {
            baseAv = ctx.env.get(lhs.children[0]->strValue);
            const IrVar &dst = ctx.ensureLocal(lhs.children[0]->strValue, baseAv.type);
            st->targetCppName = dst.cppName.clone();
            targetType = dst.type.clone();
        }
        keel::Array<AbstractValue> subAvs;
        for (keel::usize i = 1u; i < lhs.children.size(); ++i) {
            if (!lhs.children[i]) continue;
            subAvs.push_back(inferExpr(*lhs.children[i], ctx.env,
                                       ctx.ms.project.registry, ctx.classesPtr()));
            st->subs.push_back(lowerExpr(*lhs.children[i], ctx, /*insideSubscript=*/true));
        }
        if (targetType.isTensor()) {
            const IndexPlan plan = planIndexWrite(baseAv, subAvs.as_ref(), rhsAv);
            st->indexForm = plan.form;
            if (plan.form == IndexForm::Runtime) {
                bool anySubDyn = rhsIr->type.isDynamic();
                for (const auto &s : st->subs)
                    if (!s || s->type.isDynamic()) anySubDyn = true;
                if (st->subs.size() > 2u || anySubDyn)
                    ctx.ms.noteSdk(ctx.fn, stmt.line, "multi-dimensional or dynamic indexed write");
                st->rhs = keel::move(rhsIr);
            } else {
                const IrType elemIr = IrType::scalar(targetType.elemType);
                st->rhs = coerceExpr(keel::move(rhsIr), elemIr, stmt.line);
            }
        } else {
            st->indexForm = IndexForm::Runtime;
            ctx.ms.noteSdk(ctx.fn, stmt.line, "dynamic indexed assignment");
            st->rhs = boxExpr(keel::move(rhsIr), stmt.line);
        }
        inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
        return st;
    }

    ctx.ms.noteSdk(ctx.fn, stmt.line, "unsupported assignment target");
    auto sdk = makeStmt(IrStmtKind::SdkStmt, stmt.line);
    sdk->rhs = boxExpr(keel::move(rhsIr), stmt.line);
    inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
    return sdk;
}

IrStmtPtr lowerMultiAssignStmt(const ASTNode &stmt, FuncLoweringCtx &ctx)
{
    auto st = makeStmt(IrStmtKind::MultiAssign, stmt.line);
    const keel::usize nOut = !stmt.lhsTargets.empty()
                                 ? stmt.lhsTargets.size()
                                 : stmt.returnNames.size();
    for (keel::usize i = 0u; i < nOut; ++i) {
        IrLValue lv;
        if (!stmt.lhsTargets.empty()) {
            const ASTNode *t = stmt.lhsTargets[i].get();
            if (!t) {
                lv.ignored = true;
            } else if (t->type == NodeType::IDENTIFIER) {
                const IrVar &v = ctx.ensureLocal(t->strValue, InferredType::dynamic());
                lv.varCppName = v.cppName.clone();
                lv.varType    = v.type.clone();
            } else {
                ctx.ms.noteSdk(ctx.fn, stmt.line, "complex multi-assign target");
                lv.isCell = (t->type == NodeType::CELL_INDEX);
                if (!t->children.empty() && t->children[0]
                    && t->children[0]->type == NodeType::IDENTIFIER) {
                    const IrVar &v = ctx.ensureLocal(t->children[0]->strValue,
                                                     InferredType::dynamic());
                    lv.varCppName = v.cppName.clone();
                    lv.varType    = v.type.clone();
                }
                if (t->type == NodeType::FIELD_ACCESS)
                    lv.fieldName = t->strValue.clone();
                for (keel::usize k = 1u; k < t->children.size(); ++k) {
                    if (t->children[k])
                        lv.subs.push_back(boxExpr(lowerExpr(*t->children[k], ctx, true), stmt.line));
                }
            }
        } else {
            const keel::String &rn = stmt.returnNames[i];
            if (rn.empty() || rn == "~") {
                lv.ignored = true;
            } else {
                const IrVar &v = ctx.ensureLocal(rn, InferredType::dynamic());
                lv.varCppName = v.cppName.clone();
                lv.varType    = v.type.clone();
            }
        }
        st->multiLhs.push_back(keel::move(lv));
    }

    if (!stmt.children.empty() && stmt.children[0]) {
        const ASTNode &rhs = *stmt.children[0];
        if (rhs.type == NodeType::CALL && !rhs.children.empty() && rhs.children[0]
            && rhs.children[0]->type == NodeType::IDENTIFIER) {
            const keel::StringRef fn = rhs.children[0]->strValue;
            const bool arityOk = (fn == "size" && rhs.children.size() == 2u)
                                 || ((fn == "max" || fn == "min")
                                     && (rhs.children.size() == 2u || rhs.children.size() == 4u))
                                 || (fn == "sort" && rhs.children.size() >= 2u
                                     && rhs.children.size() <= 4u);
            bool lhsOk = (st->multiLhs.size() == 2u);
            for (const auto &lv : st->multiLhs) {
                if (!lv.ignored && (!lv.subs.empty() || !lv.fieldName.empty()
                                    || lv.isCell || lv.varType.isDynamic())) {
                    lhsOk = false;
                }
            }
            if (arityOk && lhsOk
                && !ctx.ms.project.functions.has(fn) && !ctx.vars.contains(fn)) {
                auto call = makeExpr(IrExprKind::BuiltinCall, IrType::dynamicType(), rhs.line);
                call->strVal = keel::String::from(fn);
                keel::Array<ArgInfo> argInfos;
                bool anyDyn = false;
                for (keel::usize k = 1u; k < rhs.children.size(); ++k) {
                    if (!rhs.children[k]) continue;
                    const AbstractValue av = inferExpr(*rhs.children[k], ctx.env,
                                                       ctx.ms.project.registry, ctx.classesPtr());
                    argInfos.push_back(av.asArg());
                    IrExprPtr a = lowerExpr(*rhs.children[k], ctx);
                    if (a->type.isDynamic()) anyDyn = true;
                    call->args.push_back(keel::move(a));
                }
                const auto multiTypes =
                    ctx.ms.project.registry.applyMulti(fn, argInfos.as_ref());
                const bool outsConcrete = (multiTypes.size() == 2u
                                           && multiTypes[0u].isConcrete()
                                           && multiTypes[1u].isConcrete());
                if (!anyDyn && outsConcrete) {
                    for (keel::usize k = 0u; k < 2u; ++k) {
                        if (st->multiLhs[k].ignored)
                            st->multiLhs[k].varType =
                                lowerInferredType(multiTypes[k], ctx.ms.mod, ctx.classesPtr());
                    }
                    st->rhs = keel::move(call);
                    inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
                    return st;
                }
            }
            if (!ctx.ms.project.functions.has(fn) && !ctx.vars.contains(fn)
                && !ctx.ms.project.classes.byName(fn)) {
                ctx.ms.noteSdk(ctx.fn, rhs.line, "multi-output SDK call");
                auto call = makeExpr(IrExprKind::SdkCall, IrType::dynamicType(), rhs.line);
                call->strVal = keel::String::from(fn);
                for (keel::usize k = 1u; k < rhs.children.size(); ++k) {
                    if (rhs.children[k])
                        call->args.push_back(boxExpr(lowerExpr(*rhs.children[k], ctx), rhs.line));
                }
                st->rhs = keel::move(call);
                inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
                return st;
            }
        }
        st->rhs = lowerExpr(rhs, ctx);
        if (st->rhs && st->rhs->kind == IrExprKind::SdkCall)
            ctx.ms.noteSdk(ctx.fn, stmt.line, "multi-output SDK call");
    }
    inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
    return st;
}

IrStmtPtr lowerForStmt(const ASTNode &stmt, FuncLoweringCtx &ctx)
{
    if (stmt.children.size() != 2u || !stmt.children[0] || !stmt.children[1]) {
        ctx.ms.noteSdk(ctx.fn, stmt.line, "malformed for loop");
        return makeStmt(IrStmtKind::SdkStmt, stmt.line);
    }
    const ASTNode &range = *stmt.children[0];
    const IrVar &lv = ctx.ensureLocal(stmt.strValue, InferredType::scalar(ValueType::DOUBLE));

    const bool isSimpleColon =
        range.type == NodeType::COLON_EXPR
        && (range.children.size() == 2u || range.children.size() == 3u)
        && lv.type.isScalar() && lv.type.elemType == ValueType::DOUBLE;

    if (isSimpleColon) {
        IrExprPtr start = lowerExpr(*range.children[0], ctx);
        IrExprPtr step  = (range.children.size() == 3u)
                              ? lowerExpr(*range.children[1], ctx)
                              : nullptr;
        IrExprPtr stop  = lowerExpr(*range.children[range.children.size() - 1u], ctx);
        const bool okScalars = (start->type.isScalar() || start->type.isDynamic())
                               && (stop->type.isScalar() || stop->type.isDynamic())
                               && (!step || step->type.isScalar() || step->type.isDynamic());
        if (okScalars) {
            if (start->type.isDynamic() || stop->type.isDynamic()
                || (step && step->type.isDynamic())) {
                ctx.ms.noteSdk(ctx.fn, stmt.line, "dynamic for-loop bound");
            }
            auto st = makeStmt(IrStmtKind::ForRange, stmt.line);
            st->targetCppName = lv.cppName.clone();
            st->expr          = coerceExpr(keel::move(start), lv.type, stmt.line);
            if (step) st->stepExpr = coerceExpr(keel::move(step), lv.type, stmt.line);
            st->stopExpr      = coerceExpr(keel::move(stop), lv.type, stmt.line);
            inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
            st->elseBody      = lowerStmt(*stmt.children[1], ctx);
            return st;
        }
    }

    IrExprPtr rangeIr = lowerExpr(range, ctx);
    if (rangeIr->type.isDynamic())
        ctx.ms.noteSdk(ctx.fn, stmt.line, "dynamic for-loop range");
    auto st = makeStmt(IrStmtKind::ForEachCol, stmt.line);
    st->targetCppName = lv.cppName.clone();
    st->expr          = keel::move(rangeIr);
    inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
    st->elseBody      = lowerStmt(*stmt.children[1], ctx);
    return st;
}

} // namespace

IrStmtPtr lowerStmt(const ASTNode &stmt, FuncLoweringCtx &ctx)
{
    switch (stmt.type) {
    case NodeType::BLOCK: {
        auto blk = makeStmt(IrStmtKind::Block, stmt.line);
        blk->stmts.reserve(stmt.children.size());
        for (const auto &c : stmt.children) {
            if (!c || c->type == NodeType::FUNCTION_DEF || c->type == NodeType::CLASSDEF_DEF)
                continue;
            blk->stmts.push_back(lowerStmt(*c, ctx));
        }
        return blk;
    }
    case NodeType::EXPR_STMT: {
        auto st = makeStmt(IrStmtKind::ExprStmt, stmt.line);
        st->displayResult = !stmt.suppressOutput;
        if (!stmt.children.empty() && stmt.children[0]) {
            st->expr = lowerExpr(*stmt.children[0], ctx);
            if (st->expr && st->expr->type.isVoid()) st->displayResult = false;
        }
        return st;
    }
    case NodeType::COMMAND_CALL: {
        ctx.ms.noteSdk(ctx.fn, stmt.line, keel::format("command call '{}'", stmt.strValue));
        auto st = makeStmt(IrStmtKind::ExprStmt, stmt.line);
        st->displayResult = false;
        auto call = makeExpr(IrExprKind::SdkCall, IrType::dynamicType(), stmt.line);
        call->strVal = stmt.strValue.clone();
        for (const auto &c : stmt.children) {
            if (c) call->args.push_back(boxExpr(lowerExpr(*c, ctx), stmt.line));
        }
        st->expr = keel::move(call);
        return st;
    }
    case NodeType::ASSIGN:
        return lowerAssignStmt(stmt, ctx);

    case NodeType::DELETE_ASSIGN: {
        auto st = makeStmt(IrStmtKind::DeleteIndex, stmt.line);
        ctx.ms.noteSdk(ctx.fn, stmt.line, "indexed deletion");
        if (!stmt.children.empty() && stmt.children[0]) {
            const ASTNode &lhs = *stmt.children[0];
            if (!lhs.children.empty() && lhs.children[0]
                && lhs.children[0]->type == NodeType::IDENTIFIER) {
                const IrVar &v = ctx.ensureLocal(lhs.children[0]->strValue,
                                                 InferredType::dynamic());
                st->targetCppName = v.cppName.clone();
            }
            for (keel::usize i = 1u; i < lhs.children.size(); ++i) {
                if (lhs.children[i])
                    st->subs.push_back(boxExpr(lowerExpr(*lhs.children[i], ctx, true), stmt.line));
            }
        }
        return st;
    }
    case NodeType::MULTI_ASSIGN:
        return lowerMultiAssignStmt(stmt, ctx);

    case NodeType::IF_STMT: {
        auto isPureCond = [&](const ASTNode &n, auto &&self) -> bool {
            switch (n.type) {
            case NodeType::NUMBER_LITERAL:
            case NodeType::BOOL_LITERAL:
            case NodeType::STRING_LITERAL:
            case NodeType::DQSTRING_LITERAL:
            case NodeType::IDENTIFIER:
                return true;
            case NodeType::UNARY_OP:
            case NodeType::BINARY_OP:
                for (const auto &c : n.children)
                    if (c && !self(*c, self)) return false;
                return true;
            case NodeType::CALL:
                if (n.children.size() == 2u && n.children[0]
                    && n.children[0]->type == NodeType::IDENTIFIER
                    && n.children[0]->strValue == "isempty"
                    && n.children[1] && n.children[1]->type == NodeType::IDENTIFIER)
                    return true;
                return false;
            default:
                return false;
            }
        };
        auto st = makeStmt(IrStmtKind::If, stmt.line);
        bool hitAlwaysTrue = false;
        for (const auto &br : stmt.branches) {
            if (br.cond && isPureCond(*br.cond, isPureCond)) {
                const AbstractValue condAv = inferExpr(*br.cond, ctx.env,
                                                       ctx.ms.project.registry, ctx.classesPtr());
                if (condAv.type.isConcrete() && condAv.type.shape.isScalar()
                    && condAv.constant.isKnown()) {
                    if (condAv.constant.value == 0.0) continue;
                    IrStmtPtr bodyIr = br.body ? lowerStmt(*br.body, ctx)
                                               : makeStmt(IrStmtKind::Block, stmt.line);
                    inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
                    if (st->branches.empty()) return bodyIr;
                    st->elseBody = keel::move(bodyIr);
                    hitAlwaysTrue = true;
                    break;
                }
            }
            IrBranch irBr;
            if (br.cond) {
                IrExprPtr c = lowerExpr(*br.cond, ctx);
                if (c->type.isDynamic())
                    ctx.ms.noteSdk(ctx.fn, br.cond->line, "dynamic if condition");
                irBr.cond = coerceExpr(keel::move(c), IrType::scalar(ValueType::LOGICAL), stmt.line);
            }
            if (br.body) irBr.body = lowerStmt(*br.body, ctx);
            st->branches.push_back(keel::move(irBr));
        }
        if (!hitAlwaysTrue && stmt.elseBranch)
            st->elseBody = lowerStmt(*stmt.elseBranch, ctx);
        if (!hitAlwaysTrue)
            inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
        if (st->branches.empty())
            return st->elseBody ? keel::move(st->elseBody) : makeStmt(IrStmtKind::Block, stmt.line);
        return st;
    }
    case NodeType::SWITCH_STMT: {
        auto st = makeStmt(IrStmtKind::Switch, stmt.line);
        if (!stmt.children.empty() && stmt.children[0]) {
            st->expr = lowerExpr(*stmt.children[0], ctx);
            if (st->expr->type.isDynamic())
                ctx.ms.noteSdk(ctx.fn, stmt.line, "dynamic switch expression");
        }
        for (const auto &br : stmt.branches) {
            IrBranch irBr;
            if (br.cond) irBr.cond = lowerExpr(*br.cond, ctx);
            if (br.body) irBr.body = lowerStmt(*br.body, ctx);
            st->branches.push_back(keel::move(irBr));
        }
        if (stmt.elseBranch) st->elseBody = lowerStmt(*stmt.elseBranch, ctx);
        inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
        return st;
    }
    case NodeType::FOR_STMT:
        return lowerForStmt(stmt, ctx);

    case NodeType::WHILE_STMT: {
        auto st = makeStmt(IrStmtKind::While, stmt.line);
        if (stmt.children.size() >= 1u && stmt.children[0]) {
            IrExprPtr c = lowerExpr(*stmt.children[0], ctx);
            if (c->type.isDynamic())
                ctx.ms.noteSdk(ctx.fn, stmt.children[0]->line, "dynamic while condition");
            st->expr = coerceExpr(keel::move(c), IrType::scalar(ValueType::LOGICAL), stmt.line);
        }
        if (stmt.children.size() >= 2u && stmt.children[1])
            st->elseBody = lowerStmt(*stmt.children[1], ctx);
        inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
        return st;
    }
    case NodeType::TRY_STMT: {
        auto st = makeStmt(IrStmtKind::TryCatch, stmt.line);
        if (!stmt.strValue.empty()) {
            const IrVar &ev = ctx.ensureLocal(stmt.strValue, InferredType::dynamic());
            st->auxName = ev.cppName.clone();
            ctx.ms.noteSdk(ctx.fn, stmt.line, "try/catch exception object");
        }
        if (!stmt.children.empty() && stmt.children[0])
            st->stmts.push_back(lowerStmt(*stmt.children[0], ctx));
        if (stmt.children.size() >= 2u && stmt.children[1])
            st->elseBody = lowerStmt(*stmt.children[1], ctx);
        inferStmt(stmt, ctx.env, ctx.ms.project.registry, nullptr, ctx.classesPtr());
        return st;
    }
    case NodeType::RETURN_STMT:
        return makeStmt(IrStmtKind::Return, stmt.line);
    case NodeType::BREAK_STMT:
        return makeStmt(IrStmtKind::Break, stmt.line);
    case NodeType::CONTINUE_STMT:
        return makeStmt(IrStmtKind::Continue, stmt.line);
    case NodeType::GLOBAL_STMT:
    case NodeType::PERSISTENT_STMT:
        ctx.ms.noteSdk(ctx.fn, stmt.line,
                       stmt.type == NodeType::GLOBAL_STMT ? "global statement" : "persistent statement");
        return makeStmt(IrStmtKind::SdkStmt, stmt.line);
    case NodeType::FUNCTION_DEF:
    case NodeType::CLASSDEF_DEF:
        return makeStmt(IrStmtKind::Block, stmt.line);
    default:
        ctx.ms.noteSdk(ctx.fn, stmt.line, "dynamic statement fallback");
        return makeStmt(IrStmtKind::SdkStmt, stmt.line);
    }
}

} // namespace numkit::codegen::ir_detail
