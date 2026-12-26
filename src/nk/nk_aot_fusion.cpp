// codegen/src/nk/nk_aot_fusion.cpp — Loop Fusion (__restrict kernels), shape guards & zero-alloc loops.

#include "nk_aot_internal.hpp"

#include <keel/format.h>
#include <keel/hash.h>

namespace numkit::codegen::nk {

namespace {

keel::u64 fusionModNameKey(NkModuleId m, keel::StringRef n) noexcept {
    return (keel::as<keel::u64>(m) << 32) | (keel::fnv1a64_chars(n.data(), n.size()) & 0xFFFFFFFFULL);
}

bool isFusibleUnaryMath(keel::StringRef nm) noexcept {
    return nm == "sin" || nm == "cos" || nm == "tan" || nm == "asin" || nm == "acos" || nm == "atan"
           || nm == "sinh" || nm == "cosh" || nm == "tanh" || nm == "exp" || nm == "log"
           || nm == "log2" || nm == "log10" || nm == "sqrt" || nm == "cbrt" || nm == "abs"
           || nm == "floor" || nm == "ceil" || nm == "round" || nm == "trunc" || nm == "sign";
}

bool isFusibleBinaryOp(NkBinaryOp op) noexcept {
    switch (op) {
    case NkBinaryOp::Add: case NkBinaryOp::Sub: case NkBinaryOp::ElemMul: case NkBinaryOp::ElemDiv:
    case NkBinaryOp::ElemPow: case NkBinaryOp::Eq: case NkBinaryOp::Ne:
    case NkBinaryOp::Lt: case NkBinaryOp::Le: case NkBinaryOp::Gt: case NkBinaryOp::Ge:
    case NkBinaryOp::ElemAnd: case NkBinaryOp::ElemOr:
        return true;
    default:
        return false;
    }
}

bool isScalarValueType(const NkTypePool &types, NkTypeId id) noexcept {
    return id != kNkTypeInvalid && id < types.typeCount()
           && (types.isNumeric(id) || types.get(id).kind == NkSemTypeKind::Bool);
}

const NkAotFnMeta *findFusibleScalarUserFn(const NkEmitCtx &ctx, const NkExpr *call) noexcept {
    if (!call || !call->isBroadcast || ctx.plan.requiresUi || !call->lhs || call->lhs->kind != NkExprKind::Ident)
        return nullptr;
    const auto *info = ctx.exprInfo(call);
    const keel::usize *fi = nullptr;
    if (info && info->monomorphId != kNkInvalidId)
        fi = ctx.plan.fnByMonoId.get(info->monomorphId);
    if (!fi && ctx.mod)
        fi = ctx.plan.fnByModName.get(fusionModNameKey(ctx.mod->id, call->lhs->strVal.as_ref()));
    if (!fi || *fi >= ctx.plan.fns.size()) return nullptr;
    const NkAotFnMeta &fm = ctx.plan.fns[*fi];
    if (!fm.isReachable || fm.ownerStruct != kNkTypeInvalid || fm.fnType == kNkTypeInvalid) return nullptr;
    const NkTypePool &types = ctx.plan.prog->types;
    const NkSemType &ft = types.get(fm.fnType);
    if (ft.kind != NkSemTypeKind::Fn || ft.returnTypes.size() != 1u) return nullptr;
    if (!isScalarValueType(types, ft.returnTypes[0])) return nullptr;
    if (call->argRows.size() != 1u || call->argRows[0].args.size() != ft.fnParams.size()) return nullptr;
    for (const auto &p : ft.fnParams) {
        if (!isScalarValueType(types, p.type)) return nullptr;
    }
    for (const auto &a : call->argRows[0].args) {
        if (!a.name.empty()) return nullptr;
    }
    return &fm;
}

const NkExpr *callArgNode(const NkExpr *call, keel::usize pos, keel::StringRef named = {}) {
    if (!call || call->argRows.empty()) return nullptr;
    const auto &args = call->argRows[0].args;
    if (!named.empty()) {
        for (const auto &a : args) if (a.name == named) return a.value.get();
    }
    keel::usize p = 0u;
    for (const auto &a : args) {
        if (a.name.empty()) {
            if (p == pos) return a.value.get();
            ++p;
        }
    }
    return nullptr;
}

struct FusionInput {
    keel::String objVar;
    keel::String ptrVar;
    keel::String lenVar;
    keel::String decl;
    keel::String srcExpr;
    bool isRange = false;
};

struct FusionCtx {
    NkEmitCtx &emit;
    keel::Array<FusionInput> inputs;
    keel::u32 matInputCount = 0u;
    bool hasNonTrivial = false;

    bool isFusible(const NkExpr *e, keel::u32 depth) const {
        if (!e || depth > 24u) return false;
        const auto *info = emit.exprInfo(e);
        if (!info) return false;
        const NkTypePool &types = emit.plan.prog->types;
        const NkSemType &ty = types.get(info->type);
        switch (e->kind) {
        case NkExprKind::IntLit:
        case NkExprKind::FloatLit:
        case NkExprKind::BoolLit:
            return true;
        case NkExprKind::Ident:
            return types.isNumeric(info->type)
                   || ty.kind == NkSemTypeKind::Bool
                   || (ty.kind == NkSemTypeKind::Mat
                       && (types.isNumeric(ty.elemType) || ty.elemType == kNkTypeBool));
        case NkExprKind::FieldAccess:
            return types.isNumeric(info->type) || ty.kind == NkSemTypeKind::Bool;
        case NkExprKind::Range:
            return true;
        case NkExprKind::Unary:
            if (e->unaryOp == NkUnaryOp::Neg || e->unaryOp == NkUnaryOp::Pos || e->unaryOp == NkUnaryOp::Not)
                return isFusible(e->lhs.get(), depth + 1u);
            return false;
        case NkExprKind::Binary:
            if ((e->binaryOp == NkBinaryOp::Mul || e->binaryOp == NkBinaryOp::Div) && e->lhs && e->rhs) {
                const auto *li = emit.exprInfo(e->lhs.get());
                const auto *ri = emit.exprInfo(e->rhs.get());
                const bool lMat = li && types.get(li->type).kind == NkSemTypeKind::Mat;
                const bool rMat = ri && types.get(ri->type).kind == NkSemTypeKind::Mat;
                if (lMat && rMat) return false;
                return isFusible(e->lhs.get(), depth + 1u) && isFusible(e->rhs.get(), depth + 1u);
            }
            if (!isFusibleBinaryOp(e->binaryOp)) return false;
            return isFusible(e->lhs.get(), depth + 1u) && isFusible(e->rhs.get(), depth + 1u);
        case NkExprKind::Call:
            if (!e->lhs || e->lhs->kind != NkExprKind::Ident || e->argRows.size() != 1u) return false;
            if (isFusibleUnaryMath(e->lhs->strVal.as_ref()) && e->argRows[0].args.size() == 1u
                && e->argRows[0].args[0].name.empty()) {
                return isFusible(e->argRows[0].args[0].value.get(), depth + 1u);
            }
            if (e->lhs->strVal == "where" && e->argRows[0].args.size() == 3u) {
                return isFusible(e->argRows[0].args[0].value.get(), depth + 1u)
                       && isFusible(e->argRows[0].args[1].value.get(), depth + 1u)
                       && isFusible(e->argRows[0].args[2].value.get(), depth + 1u);
            }
            if (findFusibleScalarUserFn(emit, e) != nullptr) {
                for (const auto &a : e->argRows[0].args) {
                    if (!isFusible(a.value.get(), depth + 1u)) return false;
                }
                return true;
            }
            return false;
        default:
            return false;
        }
    }

    keel::String lower(const NkExpr *e, keel::StringRef idxVar) {
        const auto *info = emit.exprInfo(e);
        const NkSemType &ty = emit.plan.prog->types.get(info->type);
        if (e->kind == NkExprKind::IntLit || e->kind == NkExprKind::FloatLit || e->kind == NkExprKind::BoolLit || e->kind == NkExprKind::FieldAccess)
            return nkEmitExpr(emit, e);
        if (e->kind == NkExprKind::Ident) {
            if (ty.kind != NkSemTypeKind::Mat) return nkEmitExpr(emit, e);
            const keel::String expr = nkEmitExpr(emit, e);
            for (const auto &in : inputs) {
                if (!in.isRange && in.srcExpr == expr) {
                    return keel::format("{}[({} == 1u) ? 0u : {}]", in.ptrVar, in.lenVar, idxVar);
                }
            }
            const keel::u32 id = matInputCount++;
            FusionInput fi;
            fi.srcExpr = expr.clone();
            const keel::String el = nkCppScalar(ty.elemType);
            fi.objVar = keel::format("_fo_{}", id);
            fi.ptrVar = keel::format("_fp_{}", id);
            fi.lenVar = keel::format("_fl_{}", id);
            fi.decl = keel::format("const auto &{} = {}; const {} * __restrict {} = {}.raw(); const keel::usize {} = {}.numel();",
                                   fi.objVar, expr, el, fi.ptrVar, fi.objVar, fi.lenVar, fi.objVar);
            keel::String acc = keel::format("{}[({} == 1u) ? 0u : {}]", fi.ptrVar, fi.lenVar, idxVar);
            inputs.push_back(keel::move(fi));
            return acc;
        }
        if (e->kind == NkExprKind::Range) {
            hasNonTrivial = true;
            const keel::String st = nkEmitExpr(emit, e->lhs.get());
            const keel::String sp = e->mid ? nkEmitExpr(emit, e->mid.get()) : keel::String::from("1");
            const keel::String en = nkEmitExpr(emit, e->rhs.get());
            const keel::String rv = emit.fresh("_fr");
            const keel::String el = nkCppScalar(ty.elemType);
            FusionInput fi;
            fi.isRange = true;
            fi.objVar = rv.clone();
            fi.ptrVar = rv.clone();
            fi.lenVar = keel::format("{}.numel()", rv);
            fi.decl = keel::format("const rt::NkRange<{}> {} {{{}, {}, {}}};", el, rv, st, sp, en);
            keel::String acc = keel::format("{}.at0(({} == 1u) ? 0u : {})", rv, fi.lenVar, idxVar);
            inputs.push_back(keel::move(fi));
            return acc;
        }
        if (e->kind == NkExprKind::Unary) {
            hasNonTrivial = true;
            const keel::String sub = lower(e->lhs.get(), idxVar);
            if (e->unaryOp == NkUnaryOp::Neg) return keel::format("(-({}))", sub);
            if (e->unaryOp == NkUnaryOp::Pos) return keel::format("(+({}))", sub);
            return keel::format("(!({}))", sub);
        }
        if (e->kind == NkExprKind::Binary) {
            hasNonTrivial = true;
            const keel::String l = lower(e->lhs.get(), idxVar);
            const keel::String r = lower(e->rhs.get(), idxVar);
            switch (e->binaryOp) {
            case NkBinaryOp::Add: return keel::format("(({}) + ({}))", l, r);
            case NkBinaryOp::Sub: return keel::format("(({}) - ({}))", l, r);
            case NkBinaryOp::Mul:
            case NkBinaryOp::ElemMul: return keel::format("(({}) * ({}))", l, r);
            case NkBinaryOp::Div:
            case NkBinaryOp::ElemDiv: return keel::format("(keel::as<keel::f64>({}) / keel::as<keel::f64>({}))", l, r);
            case NkBinaryOp::ElemPow: return keel::format("keel::pow(keel::as<keel::f64>({}), keel::as<keel::f64>({}))", l, r);
            case NkBinaryOp::Eq: return keel::format("(({}) == ({}))", l, r);
            case NkBinaryOp::Ne: return keel::format("(({}) != ({}))", l, r);
            case NkBinaryOp::Lt: return keel::format("(({}) < ({}))", l, r);
            case NkBinaryOp::Le: return keel::format("(({}) <= ({}))", l, r);
            case NkBinaryOp::Gt: return keel::format("(({}) > ({}))", l, r);
            case NkBinaryOp::Ge: return keel::format("(({}) >= ({}))", l, r);
            case NkBinaryOp::ElemAnd: return keel::format("((({}) != 0) && (({}) != 0))", l, r);
            case NkBinaryOp::ElemOr:  return keel::format("((({}) != 0) || (({}) != 0))", l, r);
            default: return keel::format("(({}) + ({}))", l, r);
            }
        }
        if (e->kind == NkExprKind::Call && e->lhs && e->lhs->kind == NkExprKind::Ident) {
            hasNonTrivial = true;
            const keel::StringRef nm = e->lhs->strVal.as_ref();
            if (nm == "where") {
                const keel::String m = lower(e->argRows[0].args[0].value.get(), idxVar);
                const keel::String a = lower(e->argRows[0].args[1].value.get(), idxVar);
                const keel::String b = lower(e->argRows[0].args[2].value.get(), idxVar);
                return keel::format("((({}) != 0) ? ({}) : ({}))", m, a, b);
            }
            if (const NkAotFnMeta *uf = findFusibleScalarUserFn(emit, e)) {
                const auto &ft = emit.plan.prog->types.get(uf->fnType);
                keel::String args;
                for (keel::usize i = 0u; i < e->argRows[0].args.size(); ++i) {
                    if (i > 0u) args.append(", ");
                    const keel::String pCpp = emit.cppType(ft.fnParams[i].type);
                    keel::format_into(args, "keel::as<{}>({})", pCpp, lower(e->argRows[0].args[i].value.get(), idxVar));
                }
                return keel::format("{}({})", uf->cppName, args);
            }
            const keel::String x = lower(e->argRows[0].args[0].value.get(), idxVar);
            if (nm == "log") return keel::format("keel::log(keel::as<keel::f64>({}))", x);
            if (nm == "log2") return keel::format("keel::log2(keel::as<keel::f64>({}))", x);
            if (nm == "log10") return keel::format("keel::log10(keel::as<keel::f64>({}))", x);
            if (nm == "sign") return keel::format("((({}) > 0) ? 1.0 : ((({}) < 0) ? -1.0 : 0.0))", x, x);
            return keel::format("keel::{}(keel::as<keel::f64>({}))", nm, x);
        }
        return nkEmitExpr(emit, e);
    }
};

keel::String emitShapeGuardDecl(const FusionCtx &fc, keel::StringRef nVar, keel::StringRef refDeclOut,
                                keel::String &outRefExpr) {
    keel::String guard;
    keel::format_into(guard, "keel::SmallArray<keel::usize, 4> _fref; ");
    bool first = true;
    for (const auto &in : fc.inputs) {
        if (!in.isRange) {
            keel::format_into(guard, "{}if ({} > 1u && _fref.empty()) {{ for (keel::usize _k = 0u; _k < {}.dims.size(); ++_k) _fref.push_back({}.dims[_k]); }} ",
                              first ? "" : "", in.lenVar, in.objVar, in.objVar);
        } else {
            keel::format_into(guard, "if ({} > 1u && _fref.empty()) {{ _fref.push_back(1u); _fref.push_back({}); }} ",
                              in.lenVar, in.lenVar);
        }
        first = false;
    }
    keel::unused(nVar, refDeclOut);
    keel::format_into(guard, "if (_fref.empty()) {{ _fref.push_back(1u); _fref.push_back(1u); }} ");
    guard.append("const bool _fok = ");
    for (keel::usize i = 0u; i < fc.inputs.size(); ++i) {
        if (i > 0u) guard.append(" && ");
        keel::format_into(guard, "rt::nkSameFusionDims({}, _fref.as_ref())", fc.inputs[i].objVar);
    }
    guard.append(";");
    outRefExpr = keel::String::from("_fref.as_ref()");
    return guard;
}

} // namespace

bool nkTryEmitFusedAssign(NkEmitCtx &ctx, keel::StringRef targetVar, NkTypeId targetTy, const NkExpr *rhs) {
    if (!rhs || targetTy == kNkTypeInvalid) return false;
    NkTypeId outElemTy = kNkTypeInvalid;
    if (targetTy == 0xFFFFFF01u) outElemTy = kNkTypeF64;
    else if (targetTy == 0xFFFFFF03u) outElemTy = kNkTypeBool;
    else if (targetTy >= ctx.plan.prog->types.typeCount()) return false;
    else {
        const NkSemType &tt = ctx.plan.prog->types.get(targetTy);
        if (tt.kind != NkSemTypeKind::Mat || (!ctx.plan.prog->types.isNumeric(tt.elemType) && tt.elemType != kNkTypeBool))
            return false;
        outElemTy = tt.elemType;
    }
    if (rhs->kind == NkExprKind::Ident || rhs->kind == NkExprKind::IntLit || rhs->kind == NkExprKind::FloatLit)
        return false;

    FusionCtx fc{ctx, {}, 0u, false};
    if (!fc.isFusible(rhs, 0u)) return false;

    const keel::String idx = ctx.fresh("_fk");
    const keel::String body = fc.lower(rhs, idx);
    if (!fc.hasNonTrivial || fc.inputs.empty()) return false;

    const keel::String outElem = nkCppScalar(outElemTy);
    const keel::String outName = ctx.fresh("_fout");
    const keel::String nVar = ctx.fresh("_fn");
    ctx.line("{");
    ++ctx.indent;
    for (const auto &in : fc.inputs) ctx.line(in.decl);

    ctx.line(keel::format("keel::usize {} = 0u;", nVar));
    for (const auto &in : fc.inputs)
        ctx.line(keel::format("if ({} > {}) {} = {};", in.lenVar, nVar, nVar, in.lenVar));

    keel::String refExpr;
    if (fc.inputs.size() >= 2u) {
        ctx.line(emitShapeGuardDecl(fc, nVar, {}, refExpr));
        ctx.line("if (_fok) [[likely]] {");
        ++ctx.indent;
        ctx.line(keel::format("rt::Tensor<{}> {} = rt::nkUninit<{}>({});", outElem, outName, outElem, refExpr));
        ctx.line(keel::format("{} * __restrict _fop = {}.rawMut();", outElem, outName));
        ctx.line(keel::format("for (keel::usize {} = 0u; {} < {}; ++{}) {{", idx, idx, nVar, idx));
        ++ctx.indent;
        ctx.line(keel::format("_fop[{}] = keel::as<{}>({});", idx, outElem, body));
        --ctx.indent;
        ctx.line("}");
        ctx.line(keel::format("{} = {};", targetVar, ctx.wrapShapeCheck(keel::format("keel::move({})", outName).as_ref(), targetTy)));
        --ctx.indent;
        ctx.line("} else {");
        ++ctx.indent;
        ctx.line(keel::format("{} = {};", targetVar, ctx.wrapShapeCheck(nkEmitExpr(ctx, rhs).as_ref(), targetTy)));
        --ctx.indent;
        ctx.line("}");
    } else {
        if (!fc.inputs[0].isRange) {
            ctx.line(keel::format("rt::Tensor<{}> {} = rt::nkUninit<{}>({}.dims.as_ref());", outElem, outName, outElem, fc.inputs[0].objVar));
        } else {
            ctx.line(keel::format("const keel::usize {}_sh[2] = {{1u, {}}};", outName, nVar));
            ctx.line(keel::format("rt::Tensor<{}> {} = rt::nkUninit<{}>(keel::ArrayRef<keel::usize>({}_sh, 2u));", outElem, outName, outElem, outName));
        }
        ctx.line(keel::format("{} * __restrict _fop = {}.rawMut();", outElem, outName));
        ctx.line(keel::format("for (keel::usize {} = 0u; {} < {}; ++{}) {{", idx, idx, nVar, idx));
        ++ctx.indent;
        ctx.line(keel::format("_fop[{}] = keel::as<{}>({});", idx, outElem, body));
        --ctx.indent;
        ctx.line("}");
        ctx.line(keel::format("{} = {};", targetVar, ctx.wrapShapeCheck(keel::format("keel::move({})", outName).as_ref(), targetTy)));
    }
    --ctx.indent;
    ctx.line("}");
    return true;
}

bool nkTryEmitFusedReduction(NkEmitCtx &ctx, keel::StringRef fnName, const NkExpr *arg, keel::String &outExpr) {
    if (!arg || (fnName != "sum" && fnName != "anyof" && fnName != "allof")) return false;
    if (arg->kind == NkExprKind::Ident || arg->kind == NkExprKind::IntLit || arg->kind == NkExprKind::FloatLit)
        return false;
    FusionCtx fc{ctx, {}, 0u, false};
    if (!fc.isFusible(arg, 0u)) return false;

    const keel::String idx = ctx.fresh("_rk");
    const keel::String body = fc.lower(arg, idx);
    if (!fc.hasNonTrivial || fc.inputs.empty()) return false;

    keel::String lam = keel::String::from("[&]() { ");
    for (const auto &in : fc.inputs) { lam.append(in.decl.as_ref()); lam.push_back(' '); }
    lam.append("keel::usize _rn = 0u; ");
    for (const auto &in : fc.inputs)
        keel::format_into(lam, "if ({} > _rn) _rn = {}; ", in.lenVar, in.lenVar);
    if (fc.inputs.size() >= 2u) {
        keel::String refExpr;
        lam.append(emitShapeGuardDecl(fc, "_rn", {}, refExpr).as_ref());
        lam.append(" if (_fok) [[likely]] { ");
    }
    if (fnName == "sum") {
        keel::format_into(lam, "keel::f64 _acc = 0.0; for (keel::usize {} = 0u; {} < _rn; ++{}) _acc += keel::as<keel::f64>({}); return _acc;", idx, idx, idx, body);
    } else if (fnName == "anyof") {
        keel::format_into(lam, "for (keel::usize {} = 0u; {} < _rn; ++{}) if (({}) != 0) return true; return false;", idx, idx, idx, body);
    } else {
        keel::format_into(lam, "for (keel::usize {} = 0u; {} < _rn; ++{}) if (({}) == 0) return false; return true;", idx, idx, idx, body);
    }
    if (fc.inputs.size() >= 2u) {
        const keel::StringRef fb = (fnName == "sum") ? keel::StringRef("rt::fn_sum_all")
                                : (fnName == "anyof") ? keel::StringRef("rt::fn_any_all")
                                                      : keel::StringRef("rt::fn_all_all");
        keel::format_into(lam, " }} return {}({}); }}()", fb, nkEmitExpr(ctx, arg));
    } else {
        lam.append(" }()");
    }
    outExpr = keel::move(lam);
    return true;
}

bool nkTryEmitZeroAllocFor(NkEmitCtx &ctx, const NkStmt *st) {
    if (!st || !st->iterExpr) return false;
    const NkExpr *it = st->iterExpr.get();

    // 1. Direct range loop: `for x in a:b` or `for i, x in a:b` (i is 1-based index, x is element)
    if (it->kind == NkExprKind::Range) {
        const auto *ri = ctx.exprInfo(it);
        const NkTypeId elTy = (ri && ctx.plan.prog->types.get(ri->type).kind == NkSemTypeKind::Range)
            ? ctx.plan.prog->types.get(ri->type).elemType : kNkTypeI64;
        const keel::String elCpp = nkCppScalar(elTy);
        const keel::String rv = ctx.fresh("_rg");
        const keel::String iv = ctx.fresh("_ri");
        const keel::String stE = nkEmitExpr(ctx, it->lhs.get(), elTy);
        const keel::String spE = it->mid ? nkEmitExpr(ctx, it->mid.get(), elTy) : keel::String::from(elTy == kNkTypeF64 ? "1.0" : "1");
        const keel::String enE = nkEmitExpr(ctx, it->rhs.get(), elTy);
        ctx.line("{");
        ++ctx.indent;
        ctx.line(keel::format("const rt::NkRange<{}> {} {{{}, {}, {}}};", elCpp, rv, stE, spE, enE));
        ctx.line(keel::format("const keel::usize {}_n = {}.numel();", rv, rv));
        ctx.line(keel::format("for (keel::usize {} = 0u; {} < {}_n; ++{}) {{", iv, iv, rv, iv));
        ++ctx.indent;
        if (!st->var2.empty()) {
            if (st->name != "_") {
                const keel::String iCpp = ctx.sanitize(st->name.as_ref());
                ctx.line(keel::format("const keel::i64 {} = keel::as<keel::i64>({} + 1u);", iCpp, iv));
                ctx.pushLocal(st->name.as_ref(), iCpp.as_ref(), kNkTypeI64, false, false, false, false, ctx.scopeDepth + 1u);
            }
            if (st->var2 != "_") {
                const keel::String xCpp = ctx.sanitize(st->var2.as_ref());
                ctx.line(keel::format("const {} {} = {}.at0({});", elCpp, xCpp, rv, iv));
                ctx.pushLocal(st->var2.as_ref(), xCpp.as_ref(), elTy, false, false, false, false, ctx.scopeDepth + 1u);
            }
        } else if (st->name != "_") {
            const keel::String xCpp = ctx.sanitize(st->name.as_ref());
            ctx.line(keel::format("const {} {} = {}.at0({});", elCpp, xCpp, rv, iv));
            ctx.pushLocal(st->name.as_ref(), xCpp.as_ref(), elTy, false, false, false, false, ctx.scopeDepth + 1u);
        }
        ++ctx.scopeDepth;
        const keel::usize prevLD = ctx.loopDeferBase;
        ctx.loopDeferBase = ctx.deferScopes.size();
        nkEmitBlock(ctx, st->block);
        ctx.loopDeferBase = prevLD;
        --ctx.scopeDepth;
        while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
        --ctx.indent;
        ctx.line("}");
        --ctx.indent;
        ctx.line("}");
        return true;
    }

    // 2. Zero-alloc `eachcol(M)` / `eachrow(M)` / `eachslice(M, .dim = d)`
    if (it->kind == NkExprKind::Call && it->lhs && it->lhs->kind == NkExprKind::Ident
        && (it->lhs->strVal == "eachcol" || it->lhs->strVal == "eachrow" || it->lhs->strVal == "eachslice")
        && it->argRows.size() == 1u && !it->argRows[0].args.empty()) {
        const NkExpr *matE = it->argRows[0].args[0].value.get();
        const auto *mi = ctx.exprInfo(matE);
        if (!mi || ctx.plan.prog->types.get(mi->type).kind != NkSemTypeKind::Mat) return false;
        const NkTypeId elTy = ctx.plan.prog->types.get(mi->type).elemType;
        const keel::String elCpp = nkCppScalar(elTy);
        const keel::String matVar = ctx.fresh("_fm");
        const keel::String idxVar = ctx.fresh("_fi");
        const keel::String srcStr = nkEmitExpr(ctx, matE);
        const bool isCol = (it->lhs->strVal == "eachcol");
        const bool isSlice = (it->lhs->strVal == "eachslice");
        const keel::StringRef valNm = st->var2.empty() ? st->name.as_ref() : st->var2.as_ref();
        ctx.line("{");
        ++ctx.indent;
        ctx.line(keel::format("const auto &{} = {};", matVar, srcStr));
        if (isSlice) {
            const NkExpr *dimN = callArgNode(it, 1u, "dim");
            const keel::String dimExpr = dimN ? nkEmitExpr(ctx, dimN) : keel::String::from("1");
            ctx.line(keel::format("const keel::i64 {}_dim = keel::as<keel::i64>({});", matVar, dimExpr));
            ctx.line(keel::format("const keel::usize {}_cnt = rt::nkSliceAxisCount({}, {}_dim);", matVar, matVar, matVar));
            ctx.line(keel::format("rt::Tensor<{}> {}_scr;", elCpp, matVar));
        } else {
            ctx.line(keel::format("const keel::usize {}_cnt = {}.{}();", matVar, matVar, isCol ? "cols" : "rows"));
            if (!isCol) ctx.line(keel::format("rt::Tensor<{}> {}_row;", elCpp, matVar));
        }
        ctx.line(keel::format("for (keel::usize {} = 0u; {} < {}_cnt; ++{}) {{", idxVar, idxVar, matVar, idxVar));
        ++ctx.indent;
        if (!st->var2.empty() && st->name != "_") {
            const keel::String kCpp = ctx.sanitize(st->name.as_ref());
            ctx.line(keel::format("const keel::i64 {} = keel::as<keel::i64>({} + 1u);", kCpp, idxVar));
            ctx.pushLocal(st->name.as_ref(), kCpp.as_ref(), kNkTypeI64, false, false, false, false, ctx.scopeDepth + 1u);
        }
        if (valNm != "_") {
            const keel::String vCpp = ctx.sanitize(valNm);
            if (isSlice) ctx.line(keel::format("auto {} = rt::nkEachSliceStep({}, {}_dim, {}, {}_scr);", vCpp, matVar, matVar, idxVar, matVar));
            else if (isCol) ctx.line(keel::format("auto {} = rt::nkColView({}, {});", vCpp, matVar, idxVar));
            else { ctx.line(keel::format("rt::nkReadRowInto({}, {}, {}_row);", matVar, idxVar, matVar)); ctx.line(keel::format("const auto &{} = {}_row;", vCpp, matVar)); }
            ctx.pushLocal(valNm, vCpp.as_ref(), mi->type, false, true, false, false, ctx.scopeDepth + 1u);
        }
        ++ctx.scopeDepth;
        const keel::usize prevLD = ctx.loopDeferBase;
        ctx.loopDeferBase = ctx.deferScopes.size();
        nkEmitBlock(ctx, st->block);
        ctx.loopDeferBase = prevLD;
        --ctx.scopeDepth;
        while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
        --ctx.indent;
        ctx.line("}");
        --ctx.indent;
        ctx.line("}");
        return true;
    }

    // 3. Zero-alloc UTF-8 loops: `s.chars()`, `s.charIndices()`, `s.bytes()` (1-var or 2-var)
    if (it->kind == NkExprKind::Call && it->lhs && it->lhs->kind == NkExprKind::FieldAccess
        && (it->lhs->strVal == "chars" || it->lhs->strVal == "charIndices" || it->lhs->strVal == "bytes")) {
        const keel::String sv = ctx.fresh("_fs");
        const keel::String iv = ctx.fresh("_bp");
        const keel::String src = nkEmitExpr(ctx, it->lhs->lhs.get());
        const keel::StringRef valNm = st->var2.empty() ? st->name.as_ref() : st->var2.as_ref();
        ctx.line("{");
        ++ctx.indent;
        ctx.line(keel::format("const keel::String {} = {};", sv, src));
        ctx.line(keel::format("const keel::StringRef {}_r = {}.as_ref();", sv, sv));
        if (it->lhs->strVal == "bytes") {
            ctx.line(keel::format("for (keel::usize {} = 0u; {} < {}_r.size(); ++{}) {{", iv, iv, sv, iv));
            ++ctx.indent;
            if (!st->var2.empty() && st->name != "_") {
                const keel::String kCpp = ctx.sanitize(st->name.as_ref());
                ctx.line(keel::format("const keel::i64 {} = keel::as<keel::i64>({} + 1u);", kCpp, iv));
                ctx.pushLocal(st->name.as_ref(), kCpp.as_ref(), kNkTypeI64, false, false, false, false, ctx.scopeDepth + 1u);
            }
            if (valNm != "_") {
                const keel::String vCpp = ctx.sanitize(valNm);
                ctx.line(keel::format("const keel::u8 {} = keel::as<keel::u8>({}_r[{}]);", vCpp, sv, iv));
                ctx.pushLocal(valNm, vCpp.as_ref(), kNkTypeU8, false, false, false, false, ctx.scopeDepth + 1u);
            }
        } else {
            const keel::String cpIdx = ctx.fresh("_ci");
            ctx.line(keel::format("keel::usize {} = 0u; keel::usize {} = 0u;", iv, cpIdx));
            ctx.line(keel::format("while ({} < {}_r.size()) {{", iv, sv));
            ++ctx.indent;
            ctx.line(keel::format("const keel::usize {}_start = {};", iv, iv));
            ctx.line(keel::format("const keel::u8 {}_b0 = keel::as<keel::u8>({}_r[{}]);", iv, sv, iv));
            ctx.line(keel::format("const keel::usize {}_w = ({}_b0 < 0x80u) ? 1u : (({}_b0 & 0xE0u) == 0xC0u ? 2u : (({}_b0 & 0xF0u) == 0xE0u ? 3u : 4u));", iv, iv, iv, iv));
            ctx.line(keel::format("{} += ({}_start + {}_w <= {}_r.size()) ? {}_w : ({}_r.size() - {}_start);", iv, iv, iv, sv, iv, sv, iv));
            ctx.line(keel::format("++{};", cpIdx));
            if (!st->var2.empty() && st->name != "_") {
                const keel::String kCpp = ctx.sanitize(st->name.as_ref());
                ctx.line(keel::format("const keel::i64 {} = keel::as<keel::i64>({});", kCpp, cpIdx));
                ctx.pushLocal(st->name.as_ref(), kCpp.as_ref(), kNkTypeI64, false, false, false, false, ctx.scopeDepth + 1u);
            }
            if (valNm != "_") {
                const keel::String vCpp = ctx.sanitize(valNm);
                if (it->lhs->strVal == "charIndices") {
                    ctx.line(keel::format("const keel::i64 {} = keel::as<keel::i64>({}_start + 1u);", vCpp, iv));
                    ctx.pushLocal(valNm, vCpp.as_ref(), kNkTypeI64, false, false, false, false, ctx.scopeDepth + 1u);
                } else {
                    ctx.line(keel::format("const keel::String {} = keel::String::from({}_r.substr({}_start, {} - {}_start));", vCpp, sv, iv, iv, iv));
                    ctx.pushLocal(valNm, vCpp.as_ref(), kNkTypeStr, false, false, false, false, ctx.scopeDepth + 1u);
                }
            }
        }
        ++ctx.scopeDepth;
        const keel::usize prevLD = ctx.loopDeferBase;
        ctx.loopDeferBase = ctx.deferScopes.size();
        nkEmitBlock(ctx, st->block);
        ctx.loopDeferBase = prevLD;
        --ctx.scopeDepth;
        while (!ctx.locals.empty() && ctx.locals.back().depth > ctx.scopeDepth) ctx.locals.pop_back();
        --ctx.indent;
        ctx.line("}");
        --ctx.indent;
        ctx.line("}");
        return true;
    }

    return false;
}

} // namespace numkit::codegen::nk
