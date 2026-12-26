// codegen/src/nk/nk_aot_emit_stmt.cpp — Statements, block defer, local fns, borrows, shape checks & slicing.

#include "nk_aot_internal.hpp"

#include <keel/format.h>

namespace numkit::codegen::nk {

namespace {

bool isLocalFnStmt(const NkStmt *s) noexcept {
    return s && s->kind == NkStmtKind::FnDef && s->isLocal;
}

bool exprHasEnd(const NkExpr *e) noexcept {
    if (!e) return false;
    if (e->kind == NkExprKind::EndSentinel) return true;
    if (exprHasEnd(e->lhs.get()) || exprHasEnd(e->mid.get()) || exprHasEnd(e->rhs.get())) return true;
    for (const auto &r : e->argRows) for (const auto &a : r.args) if (exprHasEnd(a.value.get())) return true;
    return false;
}

void emitLocalFnGroup(NkEmitCtx &ctx, const NkBlock &blk, keel::usize startIdx, keel::usize endIdx) {
    auto resolveFnMeta = [&](const NkExpr *fn, NkTypeId &outFnTy, keel::String &outRet,
                             keel::Array<NkTypeId> &outRetTys, keel::String &outSigParams,
                             keel::String &outCppFnType, keel::Array<NkTypeId> &outParamTys) {
        const auto *info = ctx.exprInfo(fn);
        const NkSemType *ft = (info && info->type < ctx.plan.prog->types.typeCount()
                               && ctx.plan.prog->types.get(info->type).kind == NkSemTypeKind::Fn)
            ? &ctx.plan.prog->types.get(info->type) : nullptr;
        outFnTy = ft ? info->type : kNkTypeAny;
        outRet = keel::String::from("void");
        outRetTys.clear();
        outParamTys.clear();
        keel::String typePs;
        outSigParams.clear();
        if (ft) {
            for (NkTypeId rt : ft->returnTypes) outRetTys.push_back(rt);
            for (const auto &fp : ft->fnParams) outParamTys.push_back(fp.type);
        } else {
            for (const auto &rtAst : fn->returnTypes) {
                const NkTypeId rt = ctx.resolveTypeAst(rtAst.get());
                outRetTys.push_back(rt != kNkTypeInvalid ? rt : kNkTypeAny);
            }
            for (const auto &pa : fn->params) {
                const NkTypeId pt = pa.type ? ctx.resolveTypeAst(pa.type.get()) : kNkTypeAny;
                outParamTys.push_back(pt != kNkTypeInvalid ? pt : kNkTypeAny);
            }
        }
        if (outRetTys.size() == 1u) outRet = ctx.cppType(outRetTys[0]);
        else if (outRetTys.size() >= 2u) outRet = ctx.multiRetStructName(outRetTys.as_ref());
        for (keel::usize p = 0u; p < fn->params.size(); ++p) {
            if (p > 0u) { outSigParams.append(", "); typePs.append(", "); }
            const keel::String ptCpp = (p < outParamTys.size()) ? ctx.cppType(outParamTys[p]) : keel::String::from("keel::f64");
            keel::format_into(outSigParams, "{} {}", ptCpp, ctx.sanitize(fn->params[p].name.as_ref()));
            typePs.append(ptCpp.as_ref());
        }
        outCppFnType = keel::format("keel::Function<{}({})>", outRet, typePs);
    };

    // Pre-declare every function in the group for self/mutual recursion.
    for (keel::usize i = startIdx; i < endIdx; ++i) {
        const NkStmt *fs = blk.stmts[i].get();
        if (!fs || !fs->expr) continue;
        NkTypeId fTy = kNkTypeAny;
        keel::String ret, sigPs, cppFnTy;
        keel::Array<NkTypeId> retTys, paramTys;
        resolveFnMeta(fs->expr.get(), fTy, ret, retTys, sigPs, cppFnTy, paramTys);
        const keel::String vc = ctx.sanitize(fs->name.as_ref());
        ctx.line(keel::format("{} {};", cppFnTy, vc));
        ctx.pushLocal(fs->name.as_ref(), vc.as_ref(), fTy, false, false, false, true, ctx.scopeDepth);
    }
    for (keel::usize i = startIdx; i < endIdx; ++i) {
        const NkStmt *fs = blk.stmts[i].get();
        if (!fs || !fs->expr || fs->expr->kind != NkExprKind::FnLit) continue;
        const NkExpr *fn = fs->expr.get();
        NkTypeId fTy = kNkTypeAny;
        keel::String ret, sigPs, cppFnTy;
        keel::Array<NkTypeId> retTys, paramTys;
        resolveFnMeta(fn, fTy, ret, retTys, sigPs, cppFnTy, paramTys);
        const keel::String vc = ctx.sanitize(fs->name.as_ref());
        ctx.line(keel::format("{} = [&]({}) -> {} {{", vc, sigPs, ret));
        NkEmitCtx sub = ctx.forkSubCtx();
        sub.out.clear();
        sub.deferScopes.clear();
        sub.indent = ctx.indent + 1u;
        sub.curRetTypes = retTys.clone();
        sub.curRetStructName = (retTys.size() >= 2u) ? ret.clone() : keel::String{};
        for (keel::usize p = 0u; p < fn->params.size(); ++p) {
            const NkTypeId pt = (p < paramTys.size()) ? paramTys[p] : kNkTypeAny;
            sub.pushLocal(fn->params[p].name.as_ref(), ctx.sanitize(fn->params[p].name.as_ref()).as_ref(),
                          pt, false, false, false, true, sub.scopeDepth);
        }
        nkEmitBlock(sub, fn->body, fn->body.trailingExpr != nullptr);
        ctx.tmpSeq = sub.tmpSeq;
        ctx.out.append(sub.out.as_ref());
        ctx.line("};");
    }
}

void emitMatchArmCond(NkEmitCtx &ctx, const NkMatchArm &arm, keel::StringRef scrut, NkTypeId scrutTy) {
    if (arm.isWildcard) {
        ctx.line("else {");
        return;
    }
    const NkTypePool &types = ctx.plan.prog->types;
    const NkSemType &st = types.get(scrutTy);
    keel::String cond;
    for (keel::usize i = 0u; i < arm.items.size(); ++i) {
        if (i > 0u) cond.append(" || ");
        const auto &it = arm.items[i];
        if (it.kind == NkMatchPatKind::NoneLit) {
            keel::format_into(cond, "(!{}.has_value())", scrut);
        } else if ((it.kind == NkMatchPatKind::ShortVariant || it.kind == NkMatchPatKind::Path) && !it.path.empty()) {
            const keel::StringRef vn = it.path.back().as_ref();
            if (st.kind == NkSemTypeKind::Opt && types.get(st.elemType).kind == NkSemTypeKind::Enum)
                keel::format_into(cond, "({}.has_value() && *{} == {}::{})", scrut, scrut, ctx.cppType(st.elemType), nkSanitizeIdent(vn));
            else if (st.kind == NkSemTypeKind::Enum)
                keel::format_into(cond, "({} == {}::{})", scrut, ctx.cppType(scrutTy), nkSanitizeIdent(vn));
            else
                cond.append("true");
        } else if (it.kind == NkMatchPatKind::BoolLit) {
            keel::format_into(cond, "({} == {})", scrut, it.boolVal ? "true" : "false");
        } else if (it.kind == NkMatchPatKind::IntLit) {
            const keel::i64 val = it.isNegative ? -keel::as<keel::i64>(it.intBits) : keel::as<keel::i64>(it.intBits);
            keel::format_into(cond, "({} == {}LL)", scrut, val);
        } else if (it.kind == NkMatchPatKind::StringLit) {
            keel::format_into(cond, "({} == {})", scrut, nkEscapeStr(it.strVal.as_ref()));
        } else {
            cond.append("true");
        }
    }
    ctx.line(keel::format("if ({}) {{", cond.empty() ? keel::StringRef("true") : cond.as_ref()));
}

void emitMultiAssign(NkEmitCtx &ctx, const NkStmt *st) {
    if (st->exprs.size() == 1u && st->targets.size() >= 2u) {
        const keel::String rv = ctx.fresh("_mr");
        const keel::String rhs = nkEmitExpr(ctx, st->exprs[0].get());
        ctx.line(keel::format("auto {} = {};", rv, rhs));
        for (keel::usize i = 0u; i < st->targets.size(); ++i) {
            const auto &t = st->targets[i];
            if (t.kind == NkAssignTargetKind::Discard) continue;
            const keel::String slot = keel::format("{}.out{}", rv, i);
            if (t.kind == NkAssignTargetKind::TypedVar
                || (t.kind == NkAssignTargetKind::LValue && t.lvalue && t.lvalue->kind == NkExprKind::Ident)) {
                const keel::StringRef vName = (t.kind == NkAssignTargetKind::TypedVar)
                    ? t.varName.as_ref() : t.lvalue->strVal.as_ref();
                const NkTypeId annTy = (t.kind == NkAssignTargetKind::TypedVar && t.varType)
                    ? ctx.resolveTypeAst(t.varType.get()) : kNkTypeInvalid;
                if (const auto *loc = ctx.findLocal(vName)) {
                    ctx.line(keel::format("{} = {};", loc->cppName, ctx.wrapShapeCheck(slot.as_ref(), loc->type)));
                } else {
                    const keel::String vc = ctx.sanitize(vName);
                    if (annTy != kNkTypeInvalid) {
                        ctx.line(keel::format("{} {} = {};", ctx.cppType(annTy), vc, ctx.wrapShapeCheck(slot.as_ref(), annTy)));
                        ctx.pushLocal(vName, vc.as_ref(), annTy, false, false, false, true, ctx.scopeDepth);
                    } else {
                        ctx.line(keel::format("auto {} = {};", vc, slot));
                        ctx.pushLocal(vName, vc.as_ref(), kNkTypeAny, false, false, false, true, ctx.scopeDepth);
                    }
                }
            } else if (t.lvalue) {
                ctx.line(keel::format("{} = {};", nkEmitExpr(ctx, t.lvalue.get()), slot));
            }
        }
        return;
    }

    // 3-phase deterministic parallel assignment (§8.8.2)
    keel::Array<keel::String> rhsTmps;
    rhsTmps.reserve(st->exprs.size());
    for (keel::usize i = 0u; i < st->exprs.size(); ++i) {
        const keel::String tv = ctx.fresh("_pa");
        ctx.line(keel::format("auto {} = {};", tv, nkEmitExpr(ctx, st->exprs[i].get())));
        rhsTmps.push_back(tv.clone());
    }
    for (keel::usize i = 0u; i < st->targets.size() && i < rhsTmps.size(); ++i) {
        const auto &t = st->targets[i];
        if (t.kind == NkAssignTargetKind::Discard) continue;
        if (t.kind == NkAssignTargetKind::TypedVar) {
            const NkTypeId annTy = t.varType ? ctx.resolveTypeAst(t.varType.get()) : kNkTypeInvalid;
            if (const auto *loc = ctx.findLocal(t.varName.as_ref())) {
                ctx.line(keel::format("{} = {};", loc->cppName, ctx.wrapShapeCheck(keel::format("keel::move({})", rhsTmps[i]).as_ref(), loc->type)));
            } else {
                const keel::String vc = ctx.sanitize(t.varName.as_ref());
                if (annTy != kNkTypeInvalid) {
                    ctx.line(keel::format("{} {} = {};", ctx.cppType(annTy), vc, ctx.wrapShapeCheck(keel::format("keel::move({})", rhsTmps[i]).as_ref(), annTy)));
                    ctx.pushLocal(t.varName.as_ref(), vc.as_ref(), annTy, false, false, false, true, ctx.scopeDepth);
                } else {
                    ctx.line(keel::format("auto {} = keel::move({});", vc, rhsTmps[i]));
                    ctx.pushLocal(t.varName.as_ref(), vc.as_ref(), kNkTypeAny, false, false, false, true, ctx.scopeDepth);
                }
            }
        } else if (t.lvalue) {
            ctx.line(keel::format("{} = keel::move({});", nkEmitExpr(ctx, t.lvalue.get()), rhsTmps[i]));
        }
    }
}

void emitIndexedAssign(NkEmitCtx &ctx, const NkExpr *ix, const NkExpr *rhs) {
    const keel::usize nAx = ix->indices.size();
    bool needsSliceNd = (nAx >= 3u);
    for (keel::usize i = 0u; i < nAx; ++i) {
        const NkExpr *a = ix->indices[i].get();
        if (!a || a->kind == NkExprKind::ColonAll || a->kind == NkExprKind::Range || exprHasEnd(a)) {
            needsSliceNd = true;
            break;
        }
    }
    const keel::String rawBase = nkEmitExpr(ctx, ix->lhs.get());
    const keel::String rhsStr = nkEmitExpr(ctx, rhs);
    const NkTypeId baseTy = ctx.effectiveType(ix->lhs.get());
    const auto *bi = ctx.exprInfo(ix->lhs.get());
    const auto &bt = bi ? ctx.plan.prog->types.get(bi->type) : ctx.plan.prog->types.get(kNkTypeAny);
    const bool baseIsBox = (bt.kind == NkSemTypeKind::Box);
    const auto &effBt = baseIsBox ? ctx.plan.prog->types.get(bt.elemType) : bt;
    const keel::String base = baseIsBox ? keel::format("(*({}))", rawBase) : rawBase.clone();

    if (effBt.kind == NkSemTypeKind::List && nAx == 1u) {
        ctx.line(keel::format("{}.at1Mut({}) = {};", base, nkEmitExpr(ctx, ix->indices[0].get()), rhsStr));
        return;
    }
    if (effBt.kind == NkSemTypeKind::Dict && nAx == 1u) {
        ctx.line(keel::format("{}.set({}, {});", base, nkEmitExpr(ctx, ix->indices[0].get()), rhsStr));
        return;
    }
    if ((effBt.kind == NkSemTypeKind::Mat || ctx.isMatType(baseTy)) && !needsSliceNd) {
        if (nAx == 1u) {
            const NkExpr *idx0 = ix->indices[0].get();
            if (ctx.isBoolMatType(ctx.effectiveType(idx0))) {
                if (ctx.isMatType(ctx.effectiveType(rhs)))
                    ctx.line(keel::format("rt::nkMaskSetTensor({}, {}, {});", base, nkEmitExpr(ctx, idx0), rhsStr));
                else {
                    const keel::String elCpp = (effBt.kind == NkSemTypeKind::Mat) ? ctx.cppType(effBt.elemType) : keel::String::from("keel::f64");
                    ctx.line(keel::format("rt::nkMaskSetScalar({}, {}, keel::as<{}>({}));", base, nkEmitExpr(ctx, idx0), elCpp, rhsStr));
                }
                return;
            }
            ctx.line(keel::format("{}.at1Mut(keel::as<keel::f64>({})) = {};", base, nkEmitExpr(ctx, idx0), rhsStr));
            return;
        }
        if (nAx == 2u) {
            ctx.line(keel::format("{}.at2Mut(keel::as<keel::f64>({}), keel::as<keel::f64>({})) = {};",
                                  base, nkEmitExpr(ctx, ix->indices[0].get()), nkEmitExpr(ctx, ix->indices[1].get()), rhsStr));
            return;
        }
    }
    if ((effBt.kind == NkSemTypeKind::Mat || ctx.isMatType(baseTy)) && needsSliceNd) {
        const keel::String bv = ctx.fresh("_sb");
        ctx.line("{"); ++ctx.indent; ctx.line(keel::format("auto &{} = {};", bv, base));
        keel::String axList;
        for (keel::usize i = 0u; i < nAx; ++i) {
            if (i > 0u) axList.append(", ");
            const NkExpr *a = ix->indices[i].get();
            if (!a || a->kind == NkExprKind::ColonAll) axList.append("rt::NkSliceAxis::colon()");
            else {
                ctx.endStack.push_back(NkEndCtx{bv.clone(), i, nAx});
                if (a->kind == NkExprKind::Range) keel::format_into(axList, "rt::NkSliceAxis::range({})", nkEmitExpr(ctx, a));
                else keel::format_into(axList, "rt::NkSliceAxis::scalarF64(keel::as<keel::f64>({}))", nkEmitExpr(ctx, a));
                ctx.endStack.pop_back();
            }
        }
        ctx.line(keel::format("const rt::NkSliceAxis _sa[] = {{{}}};", axList));
        if (ctx.isMatType(ctx.effectiveType(rhs)))
            ctx.line(keel::format("rt::nkIndexSetNdTensor({}, keel::ArrayRef<rt::NkSliceAxis>(_sa, {}u), {});", bv, nAx, rhsStr));
        else {
            const keel::String elCpp = (effBt.kind == NkSemTypeKind::Mat) ? ctx.cppType(effBt.elemType) : keel::String::from("keel::f64");
            ctx.line(keel::format("rt::nkIndexSetNdScalar({}, keel::ArrayRef<rt::NkSliceAxis>(_sa, {}u), keel::as<{}>({}));", bv, nAx, elCpp, rhsStr));
        }
        --ctx.indent; ctx.line("}"); return;
    }
    ctx.line(keel::format("{} = {};", nkEmitExpr(ctx, ix), rhsStr));
}

} // namespace

bool nkBlockHasDirectDefer(const NkBlock &blk) noexcept {
    for (const auto &st : blk.stmts) {
        if (st && st->kind == NkStmtKind::Defer) return true;
    }
    return false;
}

void nkEmitBlock(NkEmitCtx &ctx, const NkBlock &blk, bool emitTrailingExpr, keel::StringRef trailingTarget) {
    const bool pushDefer = nkBlockHasDirectDefer(blk);
    keel::String ds;
    if (pushDefer) {
        ds = ctx.fresh("_nk_defers");
        ctx.line(keel::format("rt::NkDeferScope {};", ds));
        ctx.deferScopes.push_back(ds.clone());
        ctx.line("#if KEEL_HAS_EXCEPTIONS"); ctx.line("try {"); ctx.line("#endif"); ++ctx.indent;
    }
    for (keel::usize i = 0u; i < blk.stmts.size(); ++i) {
        const NkStmt *s = blk.stmts[i].get();
        if (isLocalFnStmt(s)) {
            keel::usize end = i + 1u;
            while (end < blk.stmts.size() && isLocalFnStmt(blk.stmts[end].get())) ++end;
            emitLocalFnGroup(ctx, blk, i, end); i = end - 1u; continue;
        }
        nkEmitStmt(ctx, s);
    }
    keel::String retTmp;
    if (emitTrailingExpr && blk.trailingExpr) {
        const keel::String ex = nkEmitExpr(ctx, blk.trailingExpr.get());
        if (!trailingTarget.empty()) ctx.line(keel::format("{} = {};", trailingTarget, ex));
        else if (pushDefer) { retTmp = ctx.fresh("_tr"); ctx.line(keel::format("auto {} = {};", retTmp, ex)); }
        else ctx.line(keel::format("return {};", ex));
    }
    if (pushDefer) {
        --ctx.indent; ctx.line("#if KEEL_HAS_EXCEPTIONS");
        ctx.line(keel::format("}} catch (rt::NkError &_de) {{ {}.runUnwind(_de); throw _de; }}", ds));
        ctx.line(keel::format("catch (const keel::Exception &_ke) {{ rt::NkError _de(\"nk:runtime_error\", _ke.what()); {}.runUnwind(_de); throw _de; }}", ds));
        ctx.line("#endif"); ctx.line(keel::format("{}.runNormal();", ds));
        if (!retTmp.empty()) ctx.line(keel::format("return {};", retTmp));
        ctx.deferScopes.pop_back();
    }
}

void nkEmitStmt(NkEmitCtx &ctx, const NkStmt *st) {
    if (!st) return;
    switch (st->kind) {
    case NkStmtKind::Empty:
    case NkStmtKind::Use:
    case NkStmtKind::StructDef:
    case NkStmtKind::EnumDef:
    case NkStmtKind::TypeAlias:
    case NkStmtKind::FnDef:
        return;

    case NkStmtKind::PubConst:
    case NkStmtKind::VarDecl: {
        const NkTypeId annTy = st->typeAnn ? ctx.resolveTypeAst(st->typeAnn.get()) : kNkTypeInvalid;
        const auto *info = st->expr ? ctx.exprInfo(st->expr.get()) : nullptr;
        const NkTypeId ty = (annTy != kNkTypeInvalid) ? annTy : (info ? info->type : kNkTypeAny);
        const NkSymbolId *topSid = (ctx.inEntryScript && ctx.mod) ? ctx.mod->allTopSymbols.get(st->name.as_ref()) : nullptr;
        const bool isTopGlobal = topSid && (*topSid < ctx.mod->symbols.size())
            && (ctx.mod->symbols[*topSid].kind == NkSymbolKind::ModuleConst
                || ctx.mod->symbols[*topSid].kind == NkSymbolKind::ScriptVar);
        const keel::String vcpp = isTopGlobal ? ctx.globalCpp(ctx.mod->id, st->name.as_ref())
                                              : ctx.sanitize(st->name.as_ref());
        if (!isTopGlobal && st->expr && nkEmitLocalBorrowDecl(ctx, st->name.as_ref(), ty, st->expr.get()))
            return;
        if (!isTopGlobal) {
            ctx.line(keel::format("{} {} {{}};", ctx.cppType(ty), vcpp));
            ctx.pushLocal(st->name.as_ref(), vcpp.as_ref(), ty, false, false, false, true, ctx.scopeDepth);
        }
        if (st->expr) {
            if (!nkTryEmitFusedAssign(ctx, vcpp.as_ref(), ty, st->expr.get())) {
                const keel::String rhs = ctx.wrapShapeCheck(nkEmitExpr(ctx, st->expr.get(), ty).as_ref(), ty);
                ctx.line(keel::format("{} = {};", vcpp, rhs));
            }
        }
        return;
    }

    case NkStmtKind::Assign: {
        if (st->targets.size() > 1u || st->exprs.size() > 1u) {
            emitMultiAssign(ctx, st);
            return;
        }
        if (st->targets.empty() || st->exprs.empty()) return;
        const auto &t = st->targets[0];
        const NkExpr *rhs = st->exprs[0].get();
        if (t.kind == NkAssignTargetKind::Discard) {
            ctx.line(keel::format("keel::discard({});", nkEmitExpr(ctx, rhs)));
            return;
        }
        if (t.kind == NkAssignTargetKind::TypedVar
            || (t.kind == NkAssignTargetKind::LValue && t.lvalue && t.lvalue->kind == NkExprKind::Ident)) {
            const keel::StringRef vName = (t.kind == NkAssignTargetKind::TypedVar)
                ? t.varName.as_ref() : t.lvalue->strVal.as_ref();
            const NkTypeId annTy = (t.kind == NkAssignTargetKind::TypedVar && t.varType)
                ? ctx.resolveTypeAst(t.varType.get()) : kNkTypeInvalid;
            NkTypeId rTy = (annTy != kNkTypeInvalid) ? annTy : ctx.effectiveType(rhs);
            if ((rTy == kNkTypeInvalid || rTy == kNkTypeAny) && ctx.mod) {
                if (const NkSymbolId *sid = ctx.mod->allTopSymbols.get(vName)) {
                    if (*sid < ctx.mod->symbols.size() && ctx.mod->symbols[*sid].type != kNkTypeInvalid
                        && ctx.mod->symbols[*sid].type != kNkTypeAny)
                        rTy = ctx.mod->symbols[*sid].type;
                }
            }
            if (const auto *loc = ctx.findLocal(vName)) {
                if (!nkTryEmitFusedAssign(ctx, loc->cppName.as_ref(), loc->type, rhs)) {
                    const keel::String rv = ctx.wrapShapeCheck(nkEmitExpr(ctx, rhs, loc->type).as_ref(), loc->type);
                    if (loc->type == kNkTypeStr) ctx.line(keel::format("{} = rt::nkCloneVal({});", loc->cppName, rv));
                    else ctx.line(keel::format("{} = {};", loc->cppName, rv));
                }
            } else {
                const NkSymbolId *topSid = (ctx.inEntryScript && ctx.mod) ? ctx.mod->allTopSymbols.get(vName) : nullptr;
                const bool isTopGlobal = topSid && (*topSid < ctx.mod->symbols.size())
                    && (ctx.mod->symbols[*topSid].kind == NkSymbolKind::ModuleConst
                        || ctx.mod->symbols[*topSid].kind == NkSymbolKind::ScriptVar);
                if (isTopGlobal) {
                    const keel::String g = ctx.globalCpp(ctx.mod->id, vName);
                    const NkTypeId gTy = (annTy != kNkTypeInvalid) ? annTy
                        : (ctx.mod->symbols[*topSid].type != kNkTypeInvalid ? ctx.mod->symbols[*topSid].type : rTy);
                    if (!nkTryEmitFusedAssign(ctx, g.as_ref(), gTy, rhs)) {
                        const keel::String rv = ctx.wrapShapeCheck(nkEmitExpr(ctx, rhs, gTy).as_ref(), gTy);
                        ctx.line(keel::format("{} = {};", g, rv));
                    }
                } else if (!nkEmitLocalBorrowDecl(ctx, vName, rTy, rhs)) {
                    const keel::String vc = ctx.sanitize(vName);
                    ctx.line(keel::format("{} {} {{}};", ctx.cppType(rTy), vc));
                    if (!nkTryEmitFusedAssign(ctx, vc.as_ref(), rTy, rhs)) {
                        const keel::String rv = ctx.wrapShapeCheck(nkEmitExpr(ctx, rhs, rTy).as_ref(), rTy);
                        ctx.line(keel::format("{} = {};", vc, rv));
                    }
                    ctx.pushLocal(vName, vc.as_ref(), rTy, false, false, false, true, ctx.scopeDepth);
                }
            }
            return;
        }
        if (t.lvalue) {
            if (t.lvalue->kind == NkExprKind::Index) {
                emitIndexedAssign(ctx, t.lvalue.get(), rhs);
                return;
            }
            const auto *lvi = ctx.exprInfo(t.lvalue.get());
            const NkTypeId lvTy = lvi ? lvi->type : kNkTypeInvalid;
            const keel::String lv = nkEmitExpr(ctx, t.lvalue.get());
            ctx.line(keel::format("{} = {};", lv, ctx.wrapShapeCheck(nkEmitExpr(ctx, rhs).as_ref(), lvTy)));
        }
        return;
    }

    case NkStmtKind::CompoundAssign: {
        if (!st->expr || !st->iterExpr) return;
        const NkTypeId lTy = ctx.effectiveType(st->expr.get());
        const NkTypeId rTy = ctx.effectiveType(st->iterExpr.get());
        const keel::String lv = nkEmitExpr(ctx, st->expr.get());
        const keel::String rv = nkEmitExpr(ctx, st->iterExpr.get());
        if (ctx.isMatType(lTy) || ctx.isMatType(rTy)) {
            keel::String res;
            switch (st->compoundOp) {
            case NkCompoundOp::AddEq:     res = keel::format("rt::add({}, {})", lv, rv); break;
            case NkCompoundOp::SubEq:     res = keel::format("rt::sub({}, {})", lv, rv); break;
            case NkCompoundOp::MulEq:     res = keel::format("rt::matMul({}, {})", lv, rv); break;
            case NkCompoundOp::DivEq:     res = keel::format("rt::mrdiv({}, {})", lv, rv); break;
            case NkCompoundOp::ElemMulEq: res = keel::format("rt::ewMul({}, {})", lv, rv); break;
            case NkCompoundOp::ElemDivEq: res = keel::format("rt::ewDiv({}, {})", lv, rv); break;
            case NkCompoundOp::ElemPowEq: res = keel::format("rt::ewPow({}, {})", lv, rv); break;
            case NkCompoundOp::AndEq:     res = keel::format("rt::ewAnd({}, {})", lv, rv); break;
            case NkCompoundOp::OrEq:      res = keel::format("rt::ewOr({}, {})", lv, rv); break;
            }
            ctx.line(keel::format("{} = {};", lv, ctx.wrapShapeCheck(res.as_ref(), lTy)));
            return;
        }
        switch (st->compoundOp) {
        case NkCompoundOp::AddEq:     ctx.line(keel::format("{} += {};", lv, rv)); break;
        case NkCompoundOp::SubEq:     ctx.line(keel::format("{} -= {};", lv, rv)); break;
        case NkCompoundOp::MulEq:
        case NkCompoundOp::ElemMulEq: ctx.line(keel::format("{} *= {};", lv, rv)); break;
        case NkCompoundOp::DivEq:
        case NkCompoundOp::ElemDivEq: ctx.line(keel::format("{} /= {};", lv, rv)); break;
        case NkCompoundOp::ElemPowEq:
            ctx.line(keel::format("{} = keel::as<{}>(keel::pow(keel::as<keel::f64>({}), keel::as<keel::f64>({})));",
                                  lv, ctx.cppType(lTy), lv, rv));
            break;
        case NkCompoundOp::AndEq:     ctx.line(keel::format("{} &= {};", lv, rv)); break;
        case NkCompoundOp::OrEq:      ctx.line(keel::format("{} |= {};", lv, rv)); break;
        }
        return;
    }

    case NkStmtKind::If: {
        for (keel::usize i = 0u; i < st->ifBranches.size(); ++i) {
            const auto &br = st->ifBranches[i];
            ctx.line(keel::format("{}if ({}) {{", i == 0u ? "" : "else ", nkEmitExpr(ctx, br.cond.get(), kNkTypeBool)));
            ++ctx.indent;
            ++ctx.scopeDepth;
            nkEmitBlock(ctx, br.body);
            --ctx.scopeDepth;
            while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
            --ctx.indent;
            ctx.line("}");
        }
        if (!st->elseBlock.stmts.empty()) {
            ctx.line("else {");
            ++ctx.indent;
            ++ctx.scopeDepth;
            nkEmitBlock(ctx, st->elseBlock);
            --ctx.scopeDepth;
            while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
            --ctx.indent;
            ctx.line("}");
        }
        return;
    }

    case NkStmtKind::Match: {
        const keel::String sv = ctx.fresh("_ms");
        const auto *si = ctx.exprInfo(st->expr.get());
        const NkTypeId sTy = si ? si->type : kNkTypeAny;
        ctx.line(keel::format("{{ const auto {} = {};", sv, nkEmitExpr(ctx, st->expr.get())));
        ++ctx.indent;
        for (keel::usize i = 0u; i < st->matchArms.size(); ++i) {
            const auto &arm = st->matchArms[i];
            if (i > 0u && !arm.isWildcard) ctx.line("else");
            emitMatchArmCond(ctx, arm, sv.as_ref(), sTy);
            ++ctx.indent;
            ++ctx.scopeDepth;
            nkEmitBlock(ctx, arm.body);
            --ctx.scopeDepth;
            while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
            --ctx.indent;
            ctx.line("}");
        }
        --ctx.indent;
        ctx.line("}");
        return;
    }

    case NkStmtKind::For: {
        if (nkTryEmitZeroAllocFor(ctx, st)) return;
        const auto *itInfo = ctx.exprInfo(st->iterExpr.get());
        if (itInfo && itInfo->type < ctx.plan.prog->types.typeCount()
            && ctx.plan.prog->types.get(itInfo->type).kind == NkSemTypeKind::ExtHandle
            && ctx.plan.prog->types.get(itInfo->type).handleTag == "task.Channel") {
            const auto &ct = ctx.plan.prog->types.get(itInfo->type);
            const NkTypeId elTy = ct.typeArgs.empty() ? kNkTypeF64 : ct.typeArgs[0];
            const keel::String ch = ctx.fresh("_ch");
            const keel::String idx = ctx.fresh("_ci");
            const keel::String opt = ctx.fresh("_cm");
            ctx.line(keel::format("{{ auto {} = {}; keel::i64 {} = 0LL;", ch, nkEmitExpr(ctx, st->iterExpr.get()), idx));
            ctx.line(keel::format("while (auto {} = {}.recv()) {{ ++{};", opt, ch, idx));
            ++ctx.indent;
            ++ctx.scopeDepth;
            const keel::StringRef valNm = st->var2.empty() ? st->name.as_ref() : st->var2.as_ref();
            if (!st->var2.empty() && st->name != "_") {
                const keel::String kc = ctx.sanitize(st->name.as_ref());
                ctx.line(keel::format("const keel::i64 {} = {};", kc, idx));
                ctx.pushLocal(st->name.as_ref(), kc.as_ref(), kNkTypeI64, false, false, false, false, ctx.scopeDepth);
            }
            if (valNm != "_") {
                const keel::String vc = ctx.sanitize(valNm);
                ctx.line(keel::format("auto {} = rt::nkCloneVal(*{});", vc, opt));
                ctx.pushLocal(valNm, vc.as_ref(), elTy, false, false, false, false, ctx.scopeDepth);
            }
            const keel::usize prevLD = ctx.loopDeferBase;
            ctx.loopDeferBase = ctx.deferScopes.size();
            nkEmitBlock(ctx, st->block);
            ctx.loopDeferBase = prevLD;
            --ctx.scopeDepth;
            while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
            --ctx.indent;
            ctx.line("}}");
            return;
        }
        const keel::String src = ctx.fresh("_fv");
        const keel::String idx = ctx.fresh("_fi");
        ctx.line(keel::format("{{ const auto &{} = {};", src, nkEmitExpr(ctx, st->iterExpr.get())));
        ctx.line(keel::format("for (keel::usize {} = 0u; {} < {}.size(); ++{}) {{", idx, idx, src, idx));
        ++ctx.indent;
        const keel::StringRef valNm = st->var2.empty() ? st->name.as_ref() : st->var2.as_ref();
        if (!st->var2.empty() && st->name != "_") {
            const keel::String kc = ctx.sanitize(st->name.as_ref());
            ctx.line(keel::format("const keel::i64 {} = keel::as<keel::i64>({} + 1u);", kc, idx));
            ctx.pushLocal(st->name.as_ref(), kc.as_ref(), kNkTypeI64, false, false, false, false, ctx.scopeDepth + 1u);
        }
        if (valNm != "_") {
            const keel::String vc = ctx.sanitize(valNm);
            ctx.line(keel::format("const auto &{} = {}[{}];", vc, src, idx));
            ctx.pushLocal(valNm, vc.as_ref(), kNkTypeAny, false, false, false, false, ctx.scopeDepth + 1u);
        }
        ++ctx.scopeDepth;
        const keel::usize prevLD = ctx.loopDeferBase;
        ctx.loopDeferBase = ctx.deferScopes.size();
        nkEmitBlock(ctx, st->block);
        ctx.loopDeferBase = prevLD;
        --ctx.scopeDepth;
        while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
        --ctx.indent;
        ctx.line("}}");
        return;
    }

    case NkStmtKind::While: {
        ctx.line(keel::format("while ({}) {{", nkEmitExpr(ctx, st->expr.get(), kNkTypeBool)));
        ++ctx.indent;
        ++ctx.scopeDepth;
        const keel::usize prevLD = ctx.loopDeferBase;
        ctx.loopDeferBase = ctx.deferScopes.size();
        nkEmitBlock(ctx, st->block);
        ctx.loopDeferBase = prevLD;
        --ctx.scopeDepth;
        while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
        --ctx.indent;
        ctx.line("}");
        return;
    }

    case NkStmtKind::Try: {
        ctx.line("try {");
        ++ctx.indent;
        ++ctx.scopeDepth;
        nkEmitBlock(ctx, st->block);
        --ctx.scopeDepth;
        while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
        --ctx.indent;
        ctx.line("} catch (const rt::NkError &_nk_err) {");
        ++ctx.indent;
        if (ctx.plan.usesTask) ctx.line("if (rt::nkShouldPierceCatch(_nk_err)) throw;");
        ++ctx.scopeDepth;
        if (!st->catchVar.empty() && st->catchVar != "_") {
            const keel::String cv = ctx.sanitize(st->catchVar.as_ref());
            ctx.line(keel::format("const rt::NkError &{} = _nk_err;", cv));
            ctx.pushLocal(st->catchVar.as_ref(), cv.as_ref(), kNkTypeErrorStruct, false, false, false, false, ctx.scopeDepth);
        } else {
            ctx.line("keel::unused(_nk_err);");
        }
        nkEmitBlock(ctx, st->elseBlock);
        --ctx.scopeDepth;
        while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
        --ctx.indent;
        ctx.line("} catch (const keel::Exception &_kex) {");
        ++ctx.indent;
        ++ctx.scopeDepth;
        if (!st->catchVar.empty() && st->catchVar != "_") {
            const keel::String cv = ctx.sanitize(st->catchVar.as_ref());
            ctx.line(keel::format("const rt::NkError {} (\"nk:runtime\", _kex.what());", cv));
            ctx.pushLocal(st->catchVar.as_ref(), cv.as_ref(), kNkTypeErrorStruct, false, false, false, false, ctx.scopeDepth);
        } else {
            ctx.line("keel::unused(_kex);");
        }
        nkEmitBlock(ctx, st->elseBlock);
        --ctx.scopeDepth;
        while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
        --ctx.indent;
        ctx.line("}");
        return;
    }

    case NkStmtKind::Defer: {
        const keel::StringRef ds = ctx.deferScopes.empty() ? keel::StringRef("_nk_defers") : ctx.deferScopes.back().as_ref();
        ctx.line(keel::format("{}.push([&]() {{", ds));
        ++ctx.indent;
        const bool prev = ctx.inDefer;
        ctx.inDefer = true;
        if (st->isBlock) nkEmitBlock(ctx, st->block);
        else if (st->expr) ctx.line(keel::format("{};", nkEmitExpr(ctx, st->expr.get())));
        ctx.inDefer = prev;
        --ctx.indent;
        ctx.line("});");
        return;
    }

    case NkStmtKind::Return: {
        if (st->exprs.empty()) {
            nkEmitDeferCleanupRange(ctx, 0u);
            ctx.line("return;");
        } else if (st->exprs.size() == 1u) {
            const NkTypeId rTy = ctx.curRetTypes.empty() ? kNkTypeInvalid : ctx.curRetTypes[0];
            const keel::String ex = ctx.wrapShapeCheck(nkEmitExpr(ctx, st->exprs[0].get(), rTy).as_ref(), rTy);
            if (ctx.deferScopes.empty()) ctx.line(keel::format("return {};", ex));
            else { const keel::String rt = ctx.fresh("_rv"); ctx.line(keel::format("auto {} = {};", rt, ex)); nkEmitDeferCleanupRange(ctx, 0u); ctx.line(keel::format("return {};", rt)); }
        } else {
            keel::String vals;
            for (keel::usize i = 0u; i < st->exprs.size(); ++i) {
                if (i > 0u) vals.append(", ");
                const NkTypeId rTy = (i < ctx.curRetTypes.size()) ? ctx.curRetTypes[i] : kNkTypeInvalid;
                vals.append(ctx.wrapShapeCheck(nkEmitExpr(ctx, st->exprs[i].get(), rTy).as_ref(), rTy).as_ref());
            }
            if (ctx.deferScopes.empty()) ctx.line(keel::format("return {}{{{}}};", ctx.curRetStructName, vals));
            else { const keel::String rt = ctx.fresh("_rv"); ctx.line(keel::format("auto {} = {}{{{}}};", rt, ctx.curRetStructName, vals)); nkEmitDeferCleanupRange(ctx, 0u); ctx.line(keel::format("return {};", rt)); }
        }
        return;
    }

    case NkStmtKind::Break:    nkEmitDeferCleanupRange(ctx, ctx.loopDeferBase); ctx.line("break;"); return;
    case NkStmtKind::Continue: nkEmitDeferCleanupRange(ctx, ctx.loopDeferBase); ctx.line("continue;"); return;

    case NkStmtKind::CallWithBlock: {
        if (st->expr && st->expr->kind == NkExprKind::Call && st->expr->lhs
            && st->expr->lhs->kind == NkExprKind::FieldAccess
            && st->expr->lhs->lhs && st->expr->lhs->lhs->kind == NkExprKind::Ident
            && st->expr->lhs->lhs->strVal == "ui") {
            keel::String out;
            if (nkEmitUiCall(ctx, st->expr->lhs->strVal.as_ref(), st->expr.get(), &st->block, out)) {
                ctx.line(keel::format("{};", out));
                return;
            }
        }
        if (st->expr) ctx.line(keel::format("{};", nkEmitExpr(ctx, st->expr.get())));
        return;
    }

    case NkStmtKind::Expr:
    case NkStmtKind::DeclOrRange:
    case NkStmtKind::AssignOrAlias: {
        if (st->expr) {
            const keel::String ex = nkEmitExpr(ctx, st->expr.get());
            if (!ex.empty()) ctx.line(keel::format("{};", ex));
        }
        return;
    }
    }
}

} // namespace numkit::codegen::nk
