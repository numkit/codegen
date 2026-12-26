// codegen/src/nk/nk_aot_emit_expr.cpp — Core expressions, literals, binary/unary, closures, if/match/try.

#include "nk_aot_internal.hpp"

#include <keel/format.h>

namespace numkit::codegen::nk {

namespace {

keel::String emitBinaryExpr(NkEmitCtx &ctx, const NkExpr *e) {
    keel::String l = nkEmitExpr(ctx, e->lhs.get());
    keel::String r = nkEmitExpr(ctx, e->rhs.get());
    const auto *li = ctx.exprInfo(e->lhs.get());
    const auto *ri = ctx.exprInfo(e->rhs.get());
    const NkTypeId lt = ctx.effectiveType(e->lhs.get());
    const NkTypeId rt = ctx.effectiveType(e->rhs.get());
    const auto &types = ctx.plan.prog->types;
    const bool lRange = (li && types.get(li->type).kind == NkSemTypeKind::Range) || (e->lhs && e->lhs->kind == NkExprKind::Range);
    const bool rRange = (ri && types.get(ri->type).kind == NkSemTypeKind::Range) || (e->rhs && e->rhs->kind == NkExprKind::Range);
    if (lRange) l = keel::format("rt::nkRangeToTensor<keel::f64>({})", l);
    if (rRange) r = keel::format("rt::nkRangeToTensor<keel::f64>({})", r);
    const bool lMat = lRange || ctx.isMatType(lt);
    const bool rMat = rRange || ctx.isMatType(rt);
    const bool lStr = li && types.get(li->type).kind == NkSemTypeKind::Str;

    if (lStr && e->binaryOp == NkBinaryOp::Add)
        return keel::format("rt::nkStrConcat({}, {})", l, r);

    if (lMat || rMat) {
        switch (e->binaryOp) {
        case NkBinaryOp::Add:     return keel::format("rt::add({}, {})", l, r);
        case NkBinaryOp::Sub:     return keel::format("rt::sub({}, {})", l, r);
        case NkBinaryOp::Mul:     return keel::format("rt::matMul({}, {})", l, r);
        case NkBinaryOp::ElemMul: return keel::format("rt::ewMul({}, {})", l, r);
        case NkBinaryOp::Div:     return keel::format("rt::mrdiv({}, {})", l, r);
        case NkBinaryOp::ElemDiv: return keel::format("rt::ewDiv({}, {})", l, r);
        case NkBinaryOp::LeftDiv: return keel::format("rt::mldiv({}, {})", l, r);
        case NkBinaryOp::ElemPow: return keel::format("rt::ewPow({}, {})", l, r);
        case NkBinaryOp::Pow:     return keel::format("rt::mpow({}, {})", l, r);
        case NkBinaryOp::Eq:      return keel::format("rt::cmpEq({}, {})", l, r);
        case NkBinaryOp::Ne:      return keel::format("rt::cmpNe({}, {})", l, r);
        case NkBinaryOp::Lt:      return keel::format("rt::cmpLt({}, {})", l, r);
        case NkBinaryOp::Le:      return keel::format("rt::cmpLe({}, {})", l, r);
        case NkBinaryOp::Gt:      return keel::format("rt::cmpGt({}, {})", l, r);
        case NkBinaryOp::Ge:      return keel::format("rt::cmpGe({}, {})", l, r);
        case NkBinaryOp::ElemAnd: return keel::format("rt::ewAnd({}, {})", l, r);
        case NkBinaryOp::ElemOr:  return keel::format("rt::ewOr({}, {})", l, r);
        default: break;
        }
    }

    switch (e->binaryOp) {
    case NkBinaryOp::Add:     return keel::format("(({}) + ({}))", l, r);
    case NkBinaryOp::Sub:     return keel::format("(({}) - ({}))", l, r);
    case NkBinaryOp::Mul:
    case NkBinaryOp::ElemMul: return keel::format("(({}) * ({}))", l, r);
    case NkBinaryOp::Div:
    case NkBinaryOp::ElemDiv: return keel::format("(keel::as<keel::f64>({}) / keel::as<keel::f64>({}))", l, r);
    case NkBinaryOp::LeftDiv: return keel::format("(keel::as<keel::f64>({}) / keel::as<keel::f64>({}))", r, l);
    case NkBinaryOp::Pow:
    case NkBinaryOp::ElemPow: return keel::format("keel::pow(keel::as<keel::f64>({}), keel::as<keel::f64>({}))", l, r);
    case NkBinaryOp::Eq:      return keel::format("(({}) == ({}))", l, r);
    case NkBinaryOp::Ne:      return keel::format("(({}) != ({}))", l, r);
    case NkBinaryOp::Lt:      return keel::format("(({}) < ({}))", l, r);
    case NkBinaryOp::Le:      return keel::format("(({}) <= ({}))", l, r);
    case NkBinaryOp::Gt:      return keel::format("(({}) > ({}))", l, r);
    case NkBinaryOp::Ge:      return keel::format("(({}) >= ({}))", l, r);
    case NkBinaryOp::ElemAnd: return keel::format("((({}) != 0) && (({}) != 0))", l, r);
    case NkBinaryOp::ElemOr:  return keel::format("((({}) != 0) || (({}) != 0))", l, r);
    case NkBinaryOp::ShortAnd:return keel::format("(({}) && ({}))", l, r);
    case NkBinaryOp::ShortOr: return keel::format("(({}) || ({}))", l, r);
    }
    return keel::format("(({}) + ({}))", l, r);
}

keel::String emitMatLit(NkEmitCtx &ctx, const NkExpr *e) {
    const auto *info = ctx.exprInfo(e);
    const NkTypeId ty = info ? info->type : kNkTypeInvalid;
    NkTypeId elemTy = kNkTypeF64;
    if (ty != kNkTypeInvalid && ty < ctx.plan.prog->types.typeCount()
        && ctx.plan.prog->types.get(ty).kind == NkSemTypeKind::Mat) {
        const NkTypeId et = ctx.plan.prog->types.get(ty).elemType;
        if (et != kNkTypeInvalid && et != kNkTypeAny) elemTy = et;
    }
    const keel::String el = ctx.cppType(elemTy);
    const bool castScalar = ctx.plan.prog->types.isNumeric(elemTy) || elemTy == kNkTypeBool;
    const keel::usize rows = e->matRows.size();
    const keel::usize cols = (rows > 0u) ? e->matRows[0].elems.size() : 0u;
    if (rows == 0u || cols == 0u)
        return keel::format("[&]() {{ const keel::usize _sh[2] = {{0u, 0u}}; return rt::nkZeros<{}>(keel::ArrayRef<keel::usize>(_sh, 2u)); }}()", el);
    keel::String vals;
    for (const auto &row : e->matRows) {
        for (const auto &elE : row.elems) {
            if (!vals.empty()) vals.append(", ");
            const keel::String ev = nkEmitExpr(ctx, elE.get());
            if (castScalar) keel::format_into(vals, "keel::as<{}>({})", el, ev);
            else vals.append(ev.as_ref());
        }
    }
    return keel::format("[&]() {{ const {} _ml[] = {{{}}}; return rt::nkFromRowMajor<{}>({}u, {}u, keel::ArrayRef<{}>(_ml, {}u)); }}()",
                        el, vals, el, rows, cols, el, rows * cols);
}

static void collectUsedIdentsExpr(const NkExpr *e, keel::HashSet<keel::String> &used);
static void collectUsedIdentsBlock(const NkBlock &blk, keel::HashSet<keel::String> &used);

static void collectUsedIdentsStmt(const NkStmt *s, keel::HashSet<keel::String> &used) {
    if (!s) return;
    collectUsedIdentsExpr(s->expr.get(), used);
    collectUsedIdentsExpr(s->iterExpr.get(), used);
    for (const auto &ex : s->exprs) collectUsedIdentsExpr(ex.get(), used);
    for (const auto &t : s->targets) collectUsedIdentsExpr(t.lvalue.get(), used);
    for (const auto &br : s->ifBranches) {
        collectUsedIdentsExpr(br.cond.get(), used);
        collectUsedIdentsBlock(br.body, used);
    }
    for (const auto &arm : s->matchArms) collectUsedIdentsBlock(arm.body, used);
    collectUsedIdentsBlock(s->block, used);
    collectUsedIdentsBlock(s->elseBlock, used);
}

static void collectUsedIdentsBlock(const NkBlock &blk, keel::HashSet<keel::String> &used) {
    for (const auto &st : blk.stmts) collectUsedIdentsStmt(st.get(), used);
    collectUsedIdentsExpr(blk.trailingExpr.get(), used);
}

static void collectUsedIdentsExpr(const NkExpr *e, keel::HashSet<keel::String> &used) {
    if (!e) return;
    if (e->kind == NkExprKind::Ident && !e->strVal.empty()) used.insert(e->strVal.clone());
    collectUsedIdentsExpr(e->lhs.get(), used);
    collectUsedIdentsExpr(e->mid.get(), used);
    collectUsedIdentsExpr(e->rhs.get(), used);
    for (const auto &row : e->argRows) for (const auto &a : row.args) collectUsedIdentsExpr(a.value.get(), used);
    for (const auto &sf : e->structFields) collectUsedIdentsExpr(sf.value.get(), used);
    for (const auto &ix : e->indices) collectUsedIdentsExpr(ix.get(), used);
    for (const auto &mr : e->matRows) for (const auto &el : mr.elems) collectUsedIdentsExpr(el.get(), used);
    for (const auto &br : e->ifBranches) {
        collectUsedIdentsExpr(br.cond.get(), used);
        collectUsedIdentsBlock(br.body, used);
    }
    collectUsedIdentsBlock(e->elseBody, used);
    for (const auto &arm : e->matchArms) collectUsedIdentsBlock(arm.body, used);
    collectUsedIdentsBlock(e->body, used);
}

keel::String emitFnLitExpr(NkEmitCtx &ctx, const NkExpr *e) {
    const auto *info = ctx.exprInfo(e);
    const NkSemType *ft = (info && ctx.plan.prog->types.get(info->type).kind == NkSemTypeKind::Fn)
        ? &ctx.plan.prog->types.get(info->type) : nullptr;
    keel::String ret = keel::String::from("void");
    keel::Array<NkTypeId> retTys;
    if (ft) {
        for (NkTypeId rt : ft->returnTypes) retTys.push_back(rt);
        if (ft->returnTypes.size() == 1u) ret = ctx.cppType(ft->returnTypes[0]);
        else if (ft->returnTypes.size() >= 2u) ret = ctx.multiRetStructName(ft->returnTypes.as_ref());
    }
    if (retTys.empty() && !e->returnTypes.empty()) {
        for (const auto &rtAst : e->returnTypes) {
            const NkTypeId rt = ctx.resolveTypeAst(rtAst.get());
            if (rt != kNkTypeInvalid) retTys.push_back(rt);
        }
        if (retTys.size() == 1u) ret = ctx.cppType(retTys[0]);
        else if (retTys.size() >= 2u) ret = ctx.multiRetStructName(retTys.as_ref());
    }
    keel::String ps;
    keel::HashSet<keel::String> paramNames;
    for (keel::usize i = 0u; i < e->params.size(); ++i) {
        if (i > 0u) ps.append(", ");
        paramNames.insert(e->params[i].name.clone());
        const keel::String pName = ctx.sanitize(e->params[i].name.as_ref());
        if (ft && i < ft->fnParams.size()) {
            keel::format_into(ps, "{} {}", ctx.cppType(ft->fnParams[i].type), pName);
        } else if (e->params[i].type) {
            const NkTypeId pt = ctx.resolveTypeAst(e->params[i].type.get());
            keel::format_into(ps, "{} {}", ctx.cppType(pt), pName);
        } else {
            keel::format_into(ps, "auto {}", pName);
        }
    }
    keel::HashSet<keel::String> used;
    collectUsedIdentsBlock(e->body, used);
    keel::String caps;
    keel::HashSet<keel::String> seenCaps;
    for (const auto &lb : ctx.locals) {
        if (lb.name.empty() || paramNames.contains(lb.name.as_ref()) || !used.contains(lb.name.as_ref()))
            continue;
        if (!seenCaps.insert(lb.cppName.clone())) continue;
        if (!caps.empty()) caps.append(", ");
        if (lb.isRef) {
            keel::format_into(caps, "&{}", lb.cppName);
        } else if (ctx.plan.usesTask && lb.type != kNkTypeInvalid
                   && lb.type < ctx.plan.prog->types.typeCount()
                   && ctx.plan.prog->types.isSendable(lb.type)) {
            keel::format_into(caps, "{} = rt::nkDetachForSend({})", lb.cppName, lb.cppName);
        } else {
            keel::format_into(caps, "{} = rt::nkCloneVal({})", lb.cppName, lb.cppName);
        }
    }
    keel::String lam = keel::format("[{}]({}) -> {} {{\n", caps, ps, ret);
    NkEmitCtx sub = ctx.forkSubCtx();
    sub.out.clear();
    sub.deferScopes.clear();
    sub.loopDeferBase = 0u;
    sub.indent = 1u;
    sub.curRetTypes = retTys.clone();
    sub.curRetStructName = (retTys.size() >= 2u) ? ret.clone() : keel::String{};
    for (keel::usize i = 0u; i < e->params.size(); ++i) {
        NkTypeId pt = (ft && i < ft->fnParams.size()) ? ft->fnParams[i].type : kNkTypeAny;
        sub.pushLocal(e->params[i].name.as_ref(), ctx.sanitize(e->params[i].name.as_ref()).as_ref(),
                      pt, false, false, false, true, sub.scopeDepth);
    }
    nkEmitBlock(sub, e->body, e->body.trailingExpr != nullptr);
    ctx.tmpSeq = sub.tmpSeq;
    lam.append(sub.out.as_ref());
    lam.append("}");
    return lam;
}

} // namespace

keel::String nkEmitExpr(NkEmitCtx &ctx, const NkExpr *e, NkTypeId expected) {
    keel::unused(expected);
    if (!e) return {};
    const auto *info = ctx.exprInfo(e);
    switch (e->kind) {
    case NkExprKind::IntLit:
        if (info && info->type == kNkTypeU64) return keel::format("{}ULL", e->intBits);
        if (info && info->type == kNkTypeU32) return keel::format("{}u", keel::as<keel::u32>(e->intBits));
        if (info && info->type == kNkTypeU8)  return keel::format("keel::u8{{{}u}}", keel::as<keel::u8>(e->intBits));
        if (info && info->type == kNkTypeI32) return keel::format("keel::i32{{{}}}", keel::as<keel::i32>(e->intBits));
        return keel::format("keel::i64{{{}LL}}", keel::as<keel::i64>(e->intBits));
    case NkExprKind::FloatLit:
        if (info && info->type == kNkTypeF32) return keel::format("{:.9g}f", e->floatVal);
        return keel::format("{:.17g}", e->floatVal);
    case NkExprKind::ImagLit:
        return keel::format("rt::c128(0.0, {:.17g})", e->floatVal);
    case NkExprKind::StringLit:
        return keel::format("keel::String::from({})", nkEscapeStr(e->strVal.as_ref()));
    case NkExprKind::BoolLit:
        return keel::String::from(e->boolVal ? "true" : "false");
    case NkExprKind::NoneLit:
        return keel::String::from("keel::kNullOpt");
    case NkExprKind::EndSentinel:
        if (!ctx.endStack.empty()) {
            const auto &ec = ctx.endStack.back();
            return keel::format("rt::nkEndLen({}, {}u, {}u)", ec.baseExpr, ec.axis0, ec.totalAxes);
        }
        return keel::String::from("keel::i64{0LL}");
    case NkExprKind::Ident: {
        if (e->strVal == "pi")  return keel::String::from("keel::kPi");
        if (e->strVal == "inf") return keel::String::from("keel::kInf");
        if (e->strVal == "nan") return keel::String::from("keel::kNaN");
        if (const auto *loc = ctx.findLocal(e->strVal.as_ref())) return loc->cppName.clone();
        if (ctx.mod) {
            if (const NkSymbolId *sid = ctx.mod->allTopSymbols.get(e->strVal.as_ref())) {
                const NkSymbol &sym = ctx.mod->symbols[*sid];
                if (sym.kind == NkSymbolKind::ModuleConst || sym.kind == NkSymbolKind::ScriptVar)
                    return ctx.globalCpp(ctx.mod->id, sym.name.as_ref());
            }
        }
        return ctx.sanitize(e->strVal.as_ref());
    }
    case NkExprKind::ShortEnumLit:
        if (info && ctx.plan.prog->types.get(info->type).kind == NkSemTypeKind::Enum)
            return keel::format("{}::{}", ctx.cppType(info->type), nkSanitizeIdent(e->strVal.as_ref()));
        return nkSanitizeIdent(e->strVal.as_ref());
    case NkExprKind::Unary: {
        const keel::String sub = nkEmitExpr(ctx, e->lhs.get());
        switch (e->unaryOp) {
        case NkUnaryOp::Neg: return keel::format("(-({}))", sub);
        case NkUnaryOp::Pos: return keel::format("(+({}))", sub);
        case NkUnaryOp::Not: return keel::format("(!({}))", sub);
        case NkUnaryOp::Borrow: return sub.clone();
        case NkUnaryOp::Deref: {
            bool lhsIsRef = false;
            if (e->lhs && e->lhs->kind == NkExprKind::Ident) {
                if (const auto *loc = ctx.findLocal(e->lhs->strVal.as_ref()); loc && loc->isRef)
                    lhsIsRef = true;
            }
            if (const auto *li = ctx.exprInfo(e->lhs.get());
                li && li->type < ctx.plan.prog->types.typeCount()
                && ctx.plan.prog->types.get(li->type).kind == NkSemTypeKind::Ref) {
                lhsIsRef = true;
            }
            return lhsIsRef ? sub.clone() : keel::format("(*({}))", sub);
        }
        case NkUnaryOp::TransposeConj: return keel::format("rt::ctranspose({})", sub);
        case NkUnaryOp::TransposeNonConj: return keel::format("rt::transpose({})", sub);
        }
        return sub.clone();
    }
    case NkExprKind::Binary: return emitBinaryExpr(ctx, e);
    case NkExprKind::Range: {
        const NkTypeId elTy = (info && ctx.plan.prog->types.get(info->type).kind == NkSemTypeKind::Range)
            ? ctx.plan.prog->types.get(info->type).elemType : kNkTypeI64;
        const keel::String ec = nkCppScalar(elTy);
        return keel::format("rt::NkRange<{}>{{{}, {}, {}}}", ec,
                            nkEmitExpr(ctx, e->lhs.get()),
                            e->mid ? nkEmitExpr(ctx, e->mid.get()) : keel::String::from(elTy == kNkTypeF64 ? "1.0" : "1"),
                            nkEmitExpr(ctx, e->rhs.get()));
    }
    case NkExprKind::MatLit: return emitMatLit(ctx, e);
    case NkExprKind::Index:  return nkEmitIndexExpr(ctx, e);
    case NkExprKind::FieldAccess: {
        if (e->lhs && e->lhs->kind == NkExprKind::Ident && e->strVal == "null") {
            if (e->lhs->strVal == "ffi") return keel::String::from("rt::kNkFfiNull");
            if (ctx.mod) {
                if (const NkSymbolId *sid = ctx.mod->allTopSymbols.get(e->lhs->strVal.as_ref())) {
                    const NkSymbol &sym = ctx.mod->symbols[*sid];
                    if (sym.kind == NkSymbolKind::ModuleImport && sym.targetModuleId < ctx.plan.prog->modules.size()) {
                        const auto &dep = ctx.plan.prog->modules[sym.targetModuleId];
                        if (dep.kind == NkModuleKind::StdBuiltin && dep.canonicalPath == "ffi")
                            return keel::String::from("rt::kNkFfiNull");
                    }
                }
            }
        }
        const keel::String base = nkEmitExpr(ctx, e->lhs.get());
        const auto *bi = ctx.exprInfo(e->lhs.get());
        NkTypeId declBaseTy = bi ? bi->type : kNkTypeInvalid;
        if (e->lhs && e->lhs->kind == NkExprKind::Ident) {
            if (const auto *loc = ctx.findLocal(e->lhs->strVal.as_ref())) {
                if (loc->type != kNkTypeInvalid) declBaseTy = loc->type;
            } else if (ctx.mod) {
                if (const NkSymbolId *sid = ctx.mod->allTopSymbols.get(e->lhs->strVal.as_ref());
                    sid && *sid < ctx.mod->symbols.size()) {
                    const NkSymbol &sym = ctx.mod->symbols[*sid];
                    if (sym.kind == NkSymbolKind::ModuleConst || sym.kind == NkSymbolKind::ScriptVar)
                        declBaseTy = sym.type;
                }
            }
        }
        if (bi && ctx.plan.prog->types.get(bi->type).kind == NkSemTypeKind::Enum)
            return keel::format("{}::{}", ctx.cppType(bi->type), nkSanitizeIdent(e->strVal.as_ref()));
        if (declBaseTy != kNkTypeInvalid && declBaseTy < ctx.plan.prog->types.typeCount()
            && ctx.plan.prog->types.get(declBaseTy).kind == NkSemTypeKind::Box)
            return keel::format("({})->{}", base, nkSanitizeIdent(e->strVal.as_ref()));
        if (declBaseTy != kNkTypeInvalid && declBaseTy < ctx.plan.prog->types.typeCount()
            && ctx.plan.prog->types.get(declBaseTy).kind == NkSemTypeKind::Opt)
            return keel::format("({}).value().{}", base, nkSanitizeIdent(e->strVal.as_ref()));
        return keel::format("({}).{}", base, nkSanitizeIdent(e->strVal.as_ref()));
    }
    case NkExprKind::StructLit: {
        const NkTypeId sTy = info ? info->type : kNkTypeInvalid;
        return nkEmitStructInit(ctx, sTy, e->structFields.as_ref());
    }
    case NkExprKind::FnLit: return emitFnLitExpr(ctx, e);
    case NkExprKind::Call:  return nkEmitCallOrBroadcast(ctx, e);
    case NkExprKind::IfExpr: {
        keel::String lam = keel::String::from("[&]() {\n");
        NkEmitCtx sub = ctx.forkSubCtx(); sub.out.clear(); sub.indent = 1u;
        for (keel::usize i = 0u; i < e->ifBranches.size(); ++i) {
            sub.line(keel::format("{}if ({}) {{", i == 0u ? "" : "else ", nkEmitExpr(sub, e->ifBranches[i].cond.get())));
            ++sub.indent; nkEmitBlock(sub, e->ifBranches[i].body, true); --sub.indent;
            sub.line("}");
        }
        sub.line("else {");
        ++sub.indent; nkEmitBlock(sub, e->elseBody, true); --sub.indent;
        sub.line("}");
        ctx.tmpSeq = sub.tmpSeq;
        lam.append(sub.out.as_ref());
        lam.append("}()");
        return lam;
    }
    case NkExprKind::MatchExpr: {
        const keel::String sv = ctx.fresh("_ms");
        const auto *si = ctx.exprInfo(e->lhs.get());
        const NkTypeId sTy = si ? si->type : kNkTypeAny;
        const NkSemType &st = ctx.plan.prog->types.get(sTy);
        keel::String lam = keel::format("[&]() {{\n    const auto {} = {};\n", sv, nkEmitExpr(ctx, e->lhs.get()));
        NkEmitCtx sub = ctx.forkSubCtx(); sub.out.clear(); sub.indent = 1u;
        for (keel::usize i = 0u; i < e->matchArms.size(); ++i) {
            const auto &arm = e->matchArms[i];
            if (arm.isWildcard) {
                sub.line("else {");
            } else {
                keel::String cond;
                for (keel::usize j = 0u; j < arm.items.size(); ++j) {
                    if (j > 0u) cond.append(" || ");
                    const auto &it = arm.items[j];
                    if (it.kind == NkMatchPatKind::NoneLit) {
                        keel::format_into(cond, "(!{}.has_value())", sv);
                    } else if ((it.kind == NkMatchPatKind::ShortVariant || it.kind == NkMatchPatKind::Path) && !it.path.empty()) {
                        const keel::StringRef vn = it.path.back().as_ref();
                        if (st.kind == NkSemTypeKind::Opt && ctx.plan.prog->types.get(st.elemType).kind == NkSemTypeKind::Enum)
                            keel::format_into(cond, "({}.has_value() && *{} == {}::{})", sv, sv, ctx.cppType(st.elemType), nkSanitizeIdent(vn));
                        else if (st.kind == NkSemTypeKind::Enum)
                            keel::format_into(cond, "({} == {}::{})", sv, ctx.cppType(sTy), nkSanitizeIdent(vn));
                        else cond.append("true");
                    } else if (it.kind == NkMatchPatKind::BoolLit) {
                        keel::format_into(cond, "({} == {})", sv, it.boolVal ? "true" : "false");
                    } else if (it.kind == NkMatchPatKind::IntLit) {
                        const keel::i64 val = it.isNegative ? -keel::as<keel::i64>(it.intBits) : keel::as<keel::i64>(it.intBits);
                        keel::format_into(cond, "({} == {}LL)", sv, val);
                    } else if (it.kind == NkMatchPatKind::StringLit) {
                        keel::format_into(cond, "({} == {})", sv, nkEscapeStr(it.strVal.as_ref()));
                    } else cond.append("true");
                }
                sub.line(keel::format("{}if ({}) {{", i == 0u ? "" : "else ", cond.empty() ? keel::StringRef("true") : cond.as_ref()));
            }
            ++sub.indent; nkEmitBlock(sub, arm.body, true); --sub.indent;
            sub.line("}");
        }
        ctx.tmpSeq = sub.tmpSeq;
        lam.append(sub.out.as_ref());
        lam.append("}()");
        return lam;
    }
    case NkExprKind::TryExpr: {
        keel::String lam = keel::String::from("[&]() {\n");
        NkEmitCtx sub = ctx.forkSubCtx(); sub.out.clear(); sub.indent = 1u;
        sub.line("try {");
        ++sub.indent; nkEmitBlock(sub, e->body, true); --sub.indent;
        sub.line("} catch (const rt::NkError &_nk_err) {");
        ++sub.indent;
        if (ctx.plan.usesTask) sub.line("if (rt::nkShouldPierceCatch(_nk_err)) throw;");
        ++sub.scopeDepth;
        if (!e->catchVar.empty() && e->catchVar != "_") {
            const keel::String cv = sub.sanitize(e->catchVar.as_ref());
            sub.line(keel::format("const rt::NkError &{} = _nk_err;", cv));
            sub.pushLocal(e->catchVar.as_ref(), cv.as_ref(), kNkTypeErrorStruct, false, false, false, false, sub.scopeDepth);
        } else {
            sub.line("keel::unused(_nk_err);");
        }
        nkEmitBlock(sub, e->elseBody, true);
        --sub.scopeDepth;
        while (!sub.locals.empty() && sub.locals.back().depth > sub.scopeDepth) sub.locals.pop_back();
        --sub.indent;
        sub.line("} catch (const keel::Exception &_kex) {");
        ++sub.indent;
        ++sub.scopeDepth;
        if (!e->catchVar.empty() && e->catchVar != "_") {
            const keel::String cv = sub.sanitize(e->catchVar.as_ref());
            sub.line(keel::format("const rt::NkError {} (\"nk:runtime\", _kex.what());", cv));
            sub.pushLocal(e->catchVar.as_ref(), cv.as_ref(), kNkTypeErrorStruct, false, false, false, false, sub.scopeDepth);
        } else {
            sub.line("keel::unused(_kex);");
        }
        nkEmitBlock(sub, e->elseBody, true);
        --sub.scopeDepth;
        while (!sub.locals.empty() && sub.locals.back().depth > sub.scopeDepth) sub.locals.pop_back();
        --sub.indent;
        sub.line("}");
        ctx.tmpSeq = sub.tmpSeq;
        lam.append(sub.out.as_ref());
        lam.append("}()");
        return lam;
    }
    default:
        return keel::String::from("0");
    }
}

} // namespace numkit::codegen::nk
