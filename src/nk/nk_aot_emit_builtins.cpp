// codegen/src/nk/nk_aot_emit_builtins.cpp — Struct init, N-D indexing, and Prelude builtins.

#include "nk_aot_internal.hpp"

#include <keel/format.h>

namespace numkit::codegen::nk {

namespace {

const NkExpr *argNode(const NkExpr *call, keel::usize pos, keel::StringRef named = {}) {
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

keel::String argExpr(NkEmitCtx &ctx, const NkExpr *call, keel::usize pos, keel::StringRef named = {}) {
    const NkExpr *n = argNode(call, pos, named);
    return n ? nkEmitExpr(ctx, n) : keel::String{};
}

bool exprHasEndSentinel(const NkExpr *e) noexcept {
    if (!e) return false;
    if (e->kind == NkExprKind::EndSentinel) return true;
    if (exprHasEndSentinel(e->lhs.get()) || exprHasEndSentinel(e->mid.get()) || exprHasEndSentinel(e->rhs.get()))
        return true;
    for (const auto &r : e->argRows) for (const auto &a : r.args) if (exprHasEndSentinel(a.value.get())) return true;
    return false;
}

keel::String emitShapeArrayCall(NkEmitCtx &ctx, const NkExpr *call, keel::StringRef fn) {
    keel::String dims;
    if (!call->argRows.empty()) {
        for (keel::usize i = 0u; i < call->argRows[0].args.size(); ++i) {
            if (i > 0u) dims.append(", ");
            keel::format_into(dims, "keel::as<keel::usize>({})", nkEmitExpr(ctx, call->argRows[0].args[i].value.get()));
        }
    }
    if (dims.empty()) dims = keel::String::from("1u, 1u");
    return keel::format("[&]() {{ const keel::usize _sh[] = {{{}}}; return {}(keel::ArrayRef<keel::usize>(_sh, sizeof(_sh)/sizeof(_sh[0]))); }}()", dims, fn);
}

bool isFmtDirectScalarOrStr(const NkTypePool &types, NkTypeId id) noexcept {
    if (id == kNkTypeInvalid || id >= types.typeCount()) return false;
    switch (types.get(id).kind) {
    case NkSemTypeKind::Bool: case NkSemTypeKind::Str:
    case NkSemTypeKind::I8: case NkSemTypeKind::I16: case NkSemTypeKind::I32: case NkSemTypeKind::I64:
    case NkSemTypeKind::U8: case NkSemTypeKind::U16: case NkSemTypeKind::U32: case NkSemTypeKind::U64:
    case NkSemTypeKind::F32: case NkSemTypeKind::F64:
        return true;
    default:
        return false;
    }
}

keel::String emitMatTableCall(NkEmitCtx &ctx, const NkExpr *callExpr) {
    const auto *info = ctx.exprInfo(callExpr);
    NkTypeId elemTy = kNkTypeF64;
    if (info && info->type < ctx.plan.prog->types.typeCount()
        && ctx.plan.prog->types.get(info->type).kind == NkSemTypeKind::Mat) {
        const NkTypeId et = ctx.plan.prog->types.get(info->type).elemType;
        if (et != kNkTypeInvalid && et != kNkTypeAny) elemTy = et;
    }
    const keel::String el = ctx.cppType(elemTy);
    const bool castScalar = ctx.plan.prog->types.isNumeric(elemTy) || elemTy == kNkTypeBool;
    const keel::usize rows = callExpr->argRows.size();
    const keel::usize cols = (rows > 0u) ? callExpr->argRows[0].args.size() : 0u;
    if (rows == 0u || cols == 0u)
        return keel::format("[&]() {{ const keel::usize _sh[2] = {{0u, 0u}}; return rt::nkZeros<{}>(keel::ArrayRef<keel::usize>(_sh, 2u)); }}()", el);
    keel::String vals;
    for (const auto &row : callExpr->argRows) {
        for (const auto &a : row.args) {
            if (!vals.empty()) vals.append(", ");
            const keel::String ev = nkEmitExpr(ctx, a.value.get());
            if (castScalar) keel::format_into(vals, "keel::as<{}>({})", el, ev);
            else vals.append(ev.as_ref());
        }
    }
    return keel::format("[&]() {{ const {} _ml[] = {{{}}}; return rt::nkFromRowMajor<{}>({}u, {}u, keel::ArrayRef<{}>(_ml, {}u)); }}()",
                        el, vals, el, rows, cols, el, rows * cols);
}

keel::String emitDictCtorCall(NkEmitCtx &ctx, const NkExpr *callExpr) {
    const auto *info = ctx.exprInfo(callExpr);
    keel::String kc = keel::String::from("keel::String");
    keel::String vc = keel::String::from("keel::f64");
    if (info && info->type < ctx.plan.prog->types.typeCount()
        && ctx.plan.prog->types.get(info->type).kind == NkSemTypeKind::Dict) {
        const auto &dt = ctx.plan.prog->types.get(info->type);
        kc = ctx.cppType(dt.elemType);
        vc = ctx.cppType(dt.valType);
    }
    if (callExpr->argRows.empty())
        return keel::format("rt::NkDict<{}, {}>{{}}", kc, vc);
    keel::String body = keel::format("[&]() {{ rt::NkDict<{}, {}> _d; ", kc, vc);
    for (const auto &row : callExpr->argRows) {
        if (row.args.size() < 2u) continue;
        keel::format_into(body, "_d.set({}, {}); ",
                          nkEmitExpr(ctx, row.args[0].value.get()),
                          nkEmitExpr(ctx, row.args[1].value.get()));
    }
    body.append("return _d; }()");
    return body;
}

} // namespace

keel::String nkEmitStructInit(NkEmitCtx &ctx, NkTypeId structTy, keel::ArrayRef<NkCallArg> args) {
    const NkTypePool &types = ctx.plan.prog->types;
    if (structTy == kNkTypeInvalid || structTy >= types.typeCount() || types.get(structTy).kind != NkSemTypeKind::Struct)
        return keel::format("{}{{}}", ctx.cppType(structTy));
    const auto &si = types.structInfo(types.get(structTy).defIdx);
    const NkStmt *defStmt = nullptr;
    if (si.moduleId < ctx.plan.prog->modules.size()) {
        const auto &rm = ctx.plan.prog->modules[si.moduleId];
        if (si.defStmtIdx < rm.parse.module.items.size()) defStmt = rm.parse.module.items[si.defStmtIdx].get();
    }
    keel::String init;
    for (keel::usize fi = 0u; fi < si.fields.size(); ++fi) {
        const auto &fd = si.fields[fi];
        const NkExpr *valE = nullptr;
        for (keel::usize ai = 0u; ai < args.size(); ++ai) {
            if (args[ai].name == fd.name) { valE = args[ai].value.get(); break; }
        }
        if (!valE) {
            keel::usize p = 0u;
            for (keel::usize ai = 0u; ai < args.size(); ++ai) {
                if (args[ai].name.empty()) {
                    if (p == fi) { valE = args[ai].value.get(); break; }
                    ++p;
                }
            }
        }
        if (valE) {
            if (!init.empty()) init.append(", ");
            const keel::String vs = ctx.wrapShapeCheck(nkEmitExpr(ctx, valE).as_ref(), fd.type);
            keel::format_into(init, ".{} = {}", nkSanitizeIdent(fd.name.as_ref()), vs);
        } else if (defStmt && fi < defStmt->structFields.size() && defStmt->structFields[fi].defaultExpr) {
            NkEmitCtx sub = ctx.forkSubCtx();
            sub.mod = &ctx.plan.prog->modules[si.moduleId];
            if (!init.empty()) init.append(", ");
            const keel::String vs = ctx.wrapShapeCheck(nkEmitExpr(sub, defStmt->structFields[fi].defaultExpr.get()).as_ref(), fd.type);
            ctx.tmpSeq = sub.tmpSeq;
            keel::format_into(init, ".{} = {}", nkSanitizeIdent(fd.name.as_ref()), vs);
        }
    }
    return keel::format("{}{{{}}}", ctx.cppType(structTy), init);
}

keel::String nkEmitIndexExpr(NkEmitCtx &ctx, const NkExpr *e) {
    const auto *bi = ctx.exprInfo(e->lhs.get());
    const NkTypeId bTy = bi ? bi->type : kNkTypeAny;
    const NkSemType &bt = ctx.plan.prog->types.get(bTy);
    const bool baseIsBox = (bt.kind == NkSemTypeKind::Box);
    const NkSemType &effBt = baseIsBox ? ctx.plan.prog->types.get(bt.elemType) : bt;
    const keel::usize nAx = e->indices.size();

    bool needsTemp = (nAx >= 3u);
    for (keel::usize i = 0u; i < nAx; ++i) {
        const NkExpr *ix = e->indices[i].get();
        if (!ix || ix->kind == NkExprKind::ColonAll || ix->kind == NkExprKind::Range || exprHasEndSentinel(ix)) {
            needsTemp = true;
            break;
        }
    }

    if (!needsTemp) {
        const keel::String rawBase = nkEmitExpr(ctx, e->lhs.get());
        const keel::String base = baseIsBox ? keel::format("(*({}))", rawBase) : rawBase.clone();
        if (effBt.kind == NkSemTypeKind::List && nAx == 1u)
            return keel::format("{}.at1({})", base, nkEmitExpr(ctx, e->indices[0].get()));
        if (effBt.kind == NkSemTypeKind::Dict && nAx == 1u)
            return keel::format("{}.get({})", base, nkEmitExpr(ctx, e->indices[0].get()));
        if (nAx == 1u) {
            const NkExpr *ix = e->indices[0].get();
            if (ctx.isBoolMatType(ctx.effectiveType(ix)))
                return keel::format("rt::nkMaskGet({}, {})", base, nkEmitExpr(ctx, ix));
            return keel::format("{}.at1(keel::as<keel::f64>({}))", base, nkEmitExpr(ctx, ix));
        }
        if (nAx == 2u) {
            return keel::format("{}.at2(keel::as<keel::f64>({}), keel::as<keel::f64>({}))",
                                base, nkEmitExpr(ctx, e->indices[0].get()), nkEmitExpr(ctx, e->indices[1].get()));
        }
        return base.clone();
    }

    const keel::String bv = ctx.fresh("_ib");
    const keel::String rawBaseStr = nkEmitExpr(ctx, e->lhs.get());
    const keel::String baseStr = baseIsBox ? keel::format("(*({}))", rawBaseStr) : rawBaseStr.clone();
    if (effBt.kind == NkSemTypeKind::Str && nAx == 1u && e->indices[0] && e->indices[0]->kind == NkExprKind::Range) {
        const NkExpr *rg = e->indices[0].get();
        ctx.endStack.push_back(NkEndCtx{bv.clone(), 0u, 1u});
        const keel::String s1 = nkEmitExpr(ctx, rg->lhs.get());
        const keel::String s2 = nkEmitExpr(ctx, rg->rhs.get());
        ctx.endStack.pop_back();
        return keel::format("[&]() {{ const auto &{} = {}; return rt::nkStrSlice({}, {}, {}); }}()", bv, baseStr, bv, s1, s2);
    }
    if (effBt.kind == NkSemTypeKind::List && nAx == 1u) {
        ctx.endStack.push_back(NkEndCtx{bv.clone(), 0u, 1u});
        const keel::String i0 = nkEmitExpr(ctx, e->indices[0].get());
        ctx.endStack.pop_back();
        return keel::format("[&]() {{ const auto &{} = {}; return {}.at1({}); }}()", bv, baseStr, bv, i0);
    }

    keel::String axList;
    for (keel::usize i = 0u; i < nAx; ++i) {
        if (i > 0u) axList.append(", ");
        const NkExpr *ix = e->indices[i].get();
        if (!ix || ix->kind == NkExprKind::ColonAll) {
            axList.append("rt::NkSliceAxis::colon()");
        } else {
            ctx.endStack.push_back(NkEndCtx{bv.clone(), i, nAx});
            if (ix->kind == NkExprKind::Range)
                keel::format_into(axList, "rt::NkSliceAxis::range({})", nkEmitExpr(ctx, ix));
            else
                keel::format_into(axList, "rt::NkSliceAxis::scalarF64(keel::as<keel::f64>({}))", nkEmitExpr(ctx, ix));
            ctx.endStack.pop_back();
        }
    }
    return keel::format("[&]() {{ const auto &{} = {}; const rt::NkSliceAxis _sa[] = {{{}}}; return rt::nkIndexGetNd({}, keel::ArrayRef<rt::NkSliceAxis>(_sa, {}u)); }}()",
                        bv, baseStr, axList, bv, nAx);
}

keel::String nkEmitBuiltinCall(NkEmitCtx &ctx, keel::StringRef name, const NkExpr *callExpr) {
    if (name == "zeros")   return emitShapeArrayCall(ctx, callExpr, "rt::nkZeros<keel::f64>");
    if (name == "ones")    return emitShapeArrayCall(ctx, callExpr, "rt::nkOnes<keel::f64>");
    if (name == "rand")    return emitShapeArrayCall(ctx, callExpr, "rt::nkRand");
    if (name == "randn")   return emitShapeArrayCall(ctx, callExpr, "rt::nkRandn");
    if (name == "eye")     return keel::format("rt::nkEye<keel::f64>(keel::as<keel::usize>({}), keel::as<keel::usize>({}))",
                                               argExpr(ctx, callExpr, 0u),
                                               argNode(callExpr, 1u) ? argExpr(ctx, callExpr, 1u) : argExpr(ctx, callExpr, 0u));
    if (name == "mat")     return emitMatTableCall(ctx, callExpr);
    if (name == "dict")    return emitDictCtorCall(ctx, callExpr);
    if (name == "list") {
        keel::String items;
        if (!callExpr->argRows.empty()) {
            for (keel::usize i = 0u; i < callExpr->argRows[0].args.size(); ++i) {
                if (i > 0u) items.append(", ");
                items.append(nkEmitExpr(ctx, callExpr->argRows[0].args[i].value.get()).as_ref());
            }
        }
        const auto *info = ctx.exprInfo(callExpr);
        const NkTypeId elTy = (info && ctx.plan.prog->types.get(info->type).kind == NkSemTypeKind::List)
            ? ctx.plan.prog->types.get(info->type).elemType : kNkTypeAny;
        const keel::String ec = ctx.cppType(elTy);
        if (items.empty()) return keel::format("rt::NkList<{}>{{}}", ec);
        return keel::format("[&]() {{ const {} _li[] = {{{}}}; return rt::NkList<{}>::fromItems(keel::ArrayRef<{}>(_li, sizeof(_li)/sizeof(_li[0]))); }}()", ec, items, ec, ec);
    }
    if (name == "box") {
        const auto *info = ctx.exprInfo(callExpr);
        const NkTypeId elTy = (info && ctx.plan.prog->types.get(info->type).kind == NkSemTypeKind::Box)
            ? ctx.plan.prog->types.get(info->type).elemType : kNkTypeAny;
        const bool *tr = ctx.plan.typeTraceable.get(elTy);
        return keel::format("{}<{}>({})", (tr && *tr) ? "keel::make_traceable_rc" : "keel::make_rc",
                            ctx.cppType(elTy), argExpr(ctx, callExpr, 0u));
    }
    if (name == "unwrapOr") return keel::format("rt::nkUnwrapOr({}, {})", argExpr(ctx, callExpr, 0u), argExpr(ctx, callExpr, 1u));
    if (name == "numel")    return keel::format("rt::nkNumel({})", argExpr(ctx, callExpr, 0u));
    if (name == "ndims")    return keel::format("rt::nkNdims({})", argExpr(ctx, callExpr, 0u));
    if (name == "isempty")  return keel::format("rt::nkIsEmpty({})", argExpr(ctx, callExpr, 0u));
    if (name == "size") {
        if (argNode(callExpr, 1u))
            return keel::format("rt::nkSizeDim({}, keel::as<keel::i64>({}))", argExpr(ctx, callExpr, 0u), argExpr(ctx, callExpr, 1u));
        return keel::format("rt::nkSizeVec({})", argExpr(ctx, callExpr, 0u));
    }
    if (name == "reshape") {
        keel::String dims;
        if (!callExpr->argRows.empty()) {
            for (keel::usize i = 1u; i < callExpr->argRows[0].args.size(); ++i) {
                if (i > 1u) dims.append(", ");
                keel::format_into(dims, "keel::as<keel::usize>({})", nkEmitExpr(ctx, callExpr->argRows[0].args[i].value.get()));
            }
        }
        return keel::format("[&]() {{ const keel::usize _rs[] = {{{}}}; return rt::nkReshape({}, keel::ArrayRef<keel::usize>(_rs, sizeof(_rs)/sizeof(_rs[0]))); }}()",
                            dims, argExpr(ctx, callExpr, 0u));
    }
    if (name == "scalar")   return keel::format("rt::nkScalar({})", argExpr(ctx, callExpr, 0u));
    if (name == "str")      return keel::format("rt::nkFormatVal({})", argExpr(ctx, callExpr, 0u));
    if (name == "fmt") {
        const NkExpr *f0 = argNode(callExpr, 0u);
        keel::String fStr = (f0 && f0->kind == NkExprKind::StringLit)
            ? nkEscapeStr(f0->strVal.as_ref()) : keel::format("({}).as_ref()", argExpr(ctx, callExpr, 0u));
        keel::String rest;
        if (!callExpr->argRows.empty()) {
            for (keel::usize i = 1u; i < callExpr->argRows[0].args.size(); ++i) {
                const NkExpr *an = callExpr->argRows[0].args[i].value.get();
                const NkTypeId at = ctx.effectiveType(an);
                const keel::String ae = nkEmitExpr(ctx, an);
                rest.append(", ");
                if (isFmtDirectScalarOrStr(ctx.plan.prog->types, at)) {
                    if (at == kNkTypeStr) keel::format_into(rest, "({}).as_ref()", ae);
                    else rest.append(ae.as_ref());
                } else {
                    keel::format_into(rest, "rt::nkFormatVal({})", ae);
                }
            }
        }
        return keel::format("keel::format({}{})", fStr, rest);
    }
    if (name == "where")    return keel::format("rt::nkWhere({}, {}, {})", argExpr(ctx, callExpr, 0u), argExpr(ctx, callExpr, 1u), argExpr(ctx, callExpr, 2u));
    if (name == "sum" || name == "anyof" || name == "allof") {
        keel::String fused;
        if (nkTryEmitFusedReduction(ctx, name, argNode(callExpr, 0u), fused)) return fused;
        if (name == "sum")   return keel::format("rt::fn_sum_all({})", argExpr(ctx, callExpr, 0u));
        if (name == "anyof") return keel::format("rt::fn_any_all({})", argExpr(ctx, callExpr, 0u));
        return keel::format("rt::fn_all_all({})", argExpr(ctx, callExpr, 0u));
    }
    if (name == "error") {
        if (argNode(callExpr, 1u))
            return keel::format("rt::nkThrow({}, {})", argExpr(ctx, callExpr, 0u), argExpr(ctx, callExpr, 1u));
        return keel::format("rt::nkThrow(\"nk:error\", {})", argExpr(ctx, callExpr, 0u));
    }
    if (name == "assert") {
        const keel::String msg = argExpr(ctx, callExpr, 1u, "message");
        return keel::format("[&]() {{ if (!({})) rt::nkThrow(\"nk:assert\", {}); }}()",
                            argExpr(ctx, callExpr, 0u),
                            msg.empty() ? keel::StringRef("\"Assertion failed\"") : msg.as_ref());
    }
    if (name == "print") {
        keel::String out = keel::String::from("[&]() { ");
        if (!callExpr->argRows.empty()) {
            for (keel::usize i = 0u; i < callExpr->argRows[0].args.size(); ++i) {
                if (i > 0u) out.append("keel::print(\" \"); ");
                keel::format_into(out, "keel::print(\"{{}}\", rt::nkFormatVal({})); ", nkEmitExpr(ctx, callExpr->argRows[0].args[i].value.get()));
            }
        }
        out.append("keel::println(\"\"); }()");
        return out;
    }
    if (name == "isa") {
        const auto *info = ctx.exprInfo(callExpr);
        if (info && info->staticIsaKnown) return keel::String::from(info->staticIsaResult ? "true" : "false");
        return keel::String::from("true");
    }
    if (name == "swapelems" && argNode(callExpr, 2u))
        return keel::format("rt::nkSwapElems1D({}, {}, {})", argExpr(ctx, callExpr, 0u), argExpr(ctx, callExpr, 1u), argExpr(ctx, callExpr, 2u));
    if (name == "sin" || name == "cos" || name == "tan" || name == "exp" || name == "log"
        || name == "log2" || name == "log10" || name == "sqrt" || name == "abs"
        || name == "floor" || name == "ceil" || name == "round" || name == "real" || name == "imag") {
        const NkExpr *a0 = argNode(callExpr, 0u);
        if (ctx.isMatType(ctx.effectiveType(a0)))
            return keel::format("rt::fn_{}({})", name, argExpr(ctx, callExpr, 0u));
        return keel::format("keel::{}({})", name, argExpr(ctx, callExpr, 0u));
    }
    if (name == "f64" || name == "f32" || name == "i64" || name == "i32" || name == "i16" || name == "i8"
        || name == "u64" || name == "u32" || name == "u16" || name == "u8") {
        const NkExpr *a0 = argNode(callExpr, 0u);
        const keel::String target = keel::format("keel::{}", name);
        if (ctx.isMatType(ctx.effectiveType(a0)))
            return keel::format("rt::castVal<{}>({})", target, argExpr(ctx, callExpr, 0u));
        return keel::format("keel::as<{}>({})", target, argExpr(ctx, callExpr, 0u));
    }
    return {};
}

} // namespace numkit::codegen::nk
