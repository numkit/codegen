// codegen/src/nk/nk_aot_emit_calls.cpp — Borrowing/Rc pinning, named/default calls & broadcast .().

#include "nk_aot_internal.hpp"

#include <keel/format.h>
#include <keel/hash.h>

namespace numkit::codegen::nk {

namespace {

keel::u64 modNameKey(NkModuleId m, keel::StringRef n) noexcept {
    return (keel::as<keel::u64>(m) << 32) | (keel::fnv1a64_chars(n.data(), n.size()) & 0xFFFFFFFFULL);
}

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

keel::String emitBorrowExprForCall(NkEmitCtx &ctx, const NkExpr *lval, keel::Array<keel::String> &prelude) {
    if (!lval) return {};
    const NkTypePool &types = ctx.plan.prog->types;
    // Case 1: `&container[idx]` (including `&(*boxCell)[idx]`).
    if (lval->kind == NkExprKind::Index && lval->lhs) {
        const NkExpr *cont = lval->lhs.get();
        const NkExpr *unwrapped = cont;
        bool throughBox = false;
        if (cont->kind == NkExprKind::Unary && cont->unaryOp == NkUnaryOp::Deref && cont->lhs) {
            const auto *ci = ctx.exprInfo(cont->lhs.get());
            if (ci && ci->type < types.typeCount() && types.get(ci->type).kind == NkSemTypeKind::Box) {
                unwrapped = cont->lhs.get();
                throughBox = true;
            }
        }
        const auto *bi = ctx.exprInfo(cont);
        if (bi && bi->type < types.typeCount()) {
            const auto &bt = types.get(bi->type);
            keel::String baseExpr;
            if (throughBox) {
                const keel::String pinRc = ctx.fresh("_rcp");
                prelude.push_back(keel::format("auto {} = {};", pinRc, nkEmitExpr(ctx, unwrapped)));
                baseExpr = keel::format("(*{})", pinRc);
            } else {
                baseExpr = nkEmitExpr(ctx, cont);
            }
            const keel::String guard = ctx.fresh("_pin");
            if (bt.kind == NkSemTypeKind::List && lval->indices.size() == 1u) {
                prelude.push_back(keel::format("rt::NkListPinGuard<{}> {}({});", ctx.cppType(bt.elemType), guard, baseExpr));
                return keel::format("{}.at1Mut({})", baseExpr, nkEmitExpr(ctx, lval->indices[0].get()));
            }
            if (bt.kind == NkSemTypeKind::Dict && lval->indices.size() == 1u) {
                prelude.push_back(keel::format("rt::NkDictPinGuard<{}, {}> {}({});", ctx.cppType(bt.elemType), ctx.cppType(bt.valType), guard, baseExpr));
                return keel::format("{}.atMutExisting({})", baseExpr, nkEmitExpr(ctx, lval->indices[0].get()));
            }
            if (bt.kind == NkSemTypeKind::Mat && lval->indices.size() == 1u) {
                prelude.push_back(keel::format("rt::NkTensorPinGuard<{}> {}({});", ctx.cppType(bt.elemType), guard, baseExpr));
                return keel::format("{}.at1Mut(keel::as<keel::f64>({}))", baseExpr, nkEmitExpr(ctx, lval->indices[0].get()));
            }
            if (bt.kind == NkSemTypeKind::Mat && lval->indices.size() == 2u) {
                prelude.push_back(keel::format("rt::NkTensorPinGuard<{}> {}({});", ctx.cppType(bt.elemType), guard, baseExpr));
                return keel::format("{}.at2Mut(keel::as<keel::f64>({}), keel::as<keel::f64>({}))",
                                    baseExpr, nkEmitExpr(ctx, lval->indices[0].get()), nkEmitExpr(ctx, lval->indices[1].get()));
            }
        }
    }
    // Case 2: intermediate box<T> Rc pinning (`&cell.field` or `&*cell`).
    if (lval->kind == NkExprKind::FieldAccess && lval->lhs) {
        keel::Array<const NkExpr *> chain;
        const NkExpr *cur = lval;
        while (cur && cur->kind == NkExprKind::FieldAccess) { chain.push_back(cur); cur = cur->lhs.get(); }
        bool anyBox = false;
        for (const NkExpr *step : chain) {
            const auto *si = ctx.exprInfo(step->lhs.get());
            if (si && si->type < types.typeCount() && types.get(si->type).kind == NkSemTypeKind::Box) { anyBox = true; break; }
        }
        if (anyBox) {
            keel::String acc = nkEmitExpr(ctx, cur);
            for (keel::usize i = chain.size(); i > 0u; --i) {
                const NkExpr *step = chain[i - 1u];
                const auto *si = ctx.exprInfo(step->lhs.get());
                const bool isBox = si && si->type < types.typeCount() && types.get(si->type).kind == NkSemTypeKind::Box;
                const bool isOpt = si && si->type < types.typeCount() && types.get(si->type).kind == NkSemTypeKind::Opt;
                if (isBox) {
                    const keel::String pinRc = ctx.fresh("_rcp");
                    prelude.push_back(keel::format("auto {} = {};", pinRc, acc));
                    acc = keel::format("(*{}).{}", pinRc, nkSanitizeIdent(step->strVal.as_ref()));
                } else if (isOpt) {
                    acc = keel::format("({}).value().{}", acc, nkSanitizeIdent(step->strVal.as_ref()));
                } else {
                    acc = keel::format("({}).{}", acc, nkSanitizeIdent(step->strVal.as_ref()));
                }
            }
            return acc;
        }
    }
    if (lval->kind == NkExprKind::Unary && lval->unaryOp == NkUnaryOp::Deref && lval->lhs) {
        const auto *bi = ctx.exprInfo(lval->lhs.get());
        if (bi && bi->type < types.typeCount() && types.get(bi->type).kind == NkSemTypeKind::Box) {
            const keel::String pinRc = ctx.fresh("_rcp");
            prelude.push_back(keel::format("auto {} = {};", pinRc, nkEmitExpr(ctx, lval->lhs.get())));
            return keel::format("(*{})", pinRc);
        }
    }
    return nkEmitExpr(ctx, lval);
}

keel::String emitFnRefArg(NkEmitCtx &ctx, const NkExpr *argVal) {
    if (!argVal) return {};
    if (argVal->kind == NkExprKind::Ident && ctx.mod && !ctx.findLocal(argVal->strVal.as_ref())) {
        if (const keel::usize *fi = ctx.plan.fnByModName.get(modNameKey(ctx.mod->id, argVal->strVal.as_ref()))) {
            const auto &fm = ctx.plan.fns[*fi];
            if (!ctx.plan.requiresUi) return fm.cppName.clone();
            const NkTypePool &types = ctx.plan.prog->types;
            keel::String ps, cs;
            cs.append(ctx.uiHostExpr.empty() ? "_uiHost" : ctx.uiHostExpr.as_ref());
            if (fm.fnType != kNkTypeInvalid && types.get(fm.fnType).kind == NkSemTypeKind::Fn) {
                const auto &ft = types.get(fm.fnType);
                for (keel::usize i = 0u; i < ft.fnParams.size(); ++i) {
                    if (i > 0u) ps.append(", ");
                    keel::format_into(ps, "{} _p{}", ctx.cppType(ft.fnParams[i].type), i);
                    keel::format_into(cs, ", _p{}", i);
                }
            }
            return keel::format("[&]({}) {{ return {}({}); }}", ps, fm.cppName, cs);
        }
    }
    return nkEmitExpr(ctx, argVal);
}

keel::String emitUserCall(NkEmitCtx &ctx, const NkAotFnMeta &fm, const NkExpr *callExpr,
                          const NkExpr *selfRecvExpr) {
    const NkTypePool &types = ctx.plan.prog->types;
    const NkSemType *ft = (fm.fnType != kNkTypeInvalid && fm.fnType < types.typeCount())
        ? &types.get(fm.fnType) : nullptr;
    const keel::usize startP = (fm.ownerStruct != kNkTypeInvalid && (fm.takesSelf || fm.takesSelfRef)) ? 1u : 0u;
    const keel::usize totalP = fm.fnLit ? fm.fnLit->params.size() : 0u;
    const keel::usize userP = (totalP >= startP) ? (totalP - startP) : 0u;

    keel::Array<const NkExpr *> boundArgs;
    boundArgs.resize(userP, nullptr);
    if (callExpr && !callExpr->argRows.empty()) {
        const auto &args = callExpr->argRows[0].args;
        keel::usize pos = 0u;
        for (const auto &a : args) {
            if (!a.name.empty() && fm.fnLit) {
                for (keel::usize pi = 0u; pi < userP; ++pi) {
                    if (fm.fnLit->params[startP + pi].name == a.name) { boundArgs[pi] = a.value.get(); break; }
                }
            } else if (pos < userP) {
                boundArgs[pos++] = a.value.get();
            }
        }
    }

    keel::Array<keel::String> prelude;
    keel::String callArgs;
    if (ctx.plan.requiresUi) callArgs.append(ctx.uiHostExpr.empty() ? "_uiHost" : ctx.uiHostExpr.as_ref());
    if (selfRecvExpr && fm.ownerStruct != kNkTypeInvalid && (fm.takesSelf || fm.takesSelfRef)) {
        if (!callArgs.empty()) callArgs.append(", ");
        if (fm.takesSelfRef) {
            callArgs.append(emitBorrowExprForCall(ctx, selfRecvExpr, prelude).as_ref());
        } else {
            const auto *si = ctx.exprInfo(selfRecvExpr);
            const bool selfIsBox = si && si->type < types.typeCount()
                && types.get(si->type).kind == NkSemTypeKind::Box;
            const keel::String sr = nkEmitExpr(ctx, selfRecvExpr);
            if (selfIsBox) keel::format_into(callArgs, "(*({}))", sr);
            else callArgs.append(sr.as_ref());
        }
    }
    for (keel::usize pi = 0u; pi < userP; ++pi) {
        if (!callArgs.empty()) callArgs.append(", ");
        const keel::usize fpi = startP + pi;
        const NkTypeId pTy = (ft && ft->kind == NkSemTypeKind::Fn && fpi < ft->fnParams.size())
            ? ft->fnParams[fpi].type : kNkTypeInvalid;
        const bool pIsRef = (pTy != kNkTypeInvalid && pTy < types.typeCount() && types.get(pTy).kind == NkSemTypeKind::Ref);
        const bool pIsFnRef = pIsRef && types.get(types.get(pTy).elemType).kind == NkSemTypeKind::Fn;
        const NkExpr *av = boundArgs[pi];
        keel::String exprStr;
        if (av) {
            if (pIsFnRef) {
                exprStr = emitFnRefArg(ctx, av);
            } else if (pIsRef && av->kind == NkExprKind::Unary && av->unaryOp == NkUnaryOp::Borrow) {
                exprStr = emitBorrowExprForCall(ctx, av->lhs.get(), prelude);
                const NkTypeId innerTy = types.get(pTy).elemType;
                if (innerTy < types.typeCount() && types.get(innerTy).kind == NkSemTypeKind::Mat) {
                    const auto &mt = types.get(innerTy);
                    if (mt.dims.size() >= 2u) {
                        bool needsChk = (mt.dims.size() >= 3u);
                        keel::String dc;
                        for (keel::usize k = 0u; k < mt.dims.size(); ++k) {
                            if (k > 0u) dc.append(", ");
                            if (mt.dims[k].kind == NkShapeDimKind::Fixed && mt.dims[k].fixedVal >= 0) {
                                needsChk = true;
                                keel::format_into(dc, "{}LL", mt.dims[k].fixedVal);
                            } else {
                                dc.append("-1LL");
                            }
                        }
                        if (needsChk) {
                            const keel::String dv = ctx.fresh("_ed");
                            prelude.push_back(keel::format("const keel::i64 {}[] = {{{}}}; rt::nkCheckShape({}, {}u, {});",
                                                           dv, dc, exprStr, mt.dims.size(), dv));
                        }
                    }
                }
            } else if (pIsRef) {
                exprStr = nkEmitExpr(ctx, av);
            } else {
                exprStr = ctx.wrapShapeCheck(nkEmitExpr(ctx, av).as_ref(), pTy);
            }
        } else if (fm.fnLit && fm.fnLit->params[fpi].defaultExpr) {
            NkEmitCtx sub = ctx.forkSubCtx();
            sub.mod = fm.mod; sub.mono = fm.mono;
            exprStr = ctx.wrapShapeCheck(nkEmitExpr(sub, fm.fnLit->params[fpi].defaultExpr.get()).as_ref(), pTy);
            ctx.tmpSeq = sub.tmpSeq;
        } else {
            exprStr = keel::String::from("{}");
        }
        callArgs.append(exprStr.as_ref());
    }

    keel::String call = keel::format("{}({})", fm.cppName, callArgs);
    if (prelude.empty()) return call;
    keel::String out = keel::String::from("[&]() { ");
    for (const auto &ps : prelude) { out.append(ps.as_ref()); out.push_back(' '); }
    keel::format_into(out, "return {}; }}()", call);
    return out;
}

keel::String emitBroadcastCall(NkEmitCtx &ctx, const NkExpr *e) {
    const NkTypePool &types = ctx.plan.prog->types;
    const auto *info = ctx.exprInfo(e);
    const NkTypeId outTy = info ? info->type : kNkTypeInvalid;
    const NkSemType *outSem = (outTy != kNkTypeInvalid && outTy < types.typeCount()) ? &types.get(outTy) : nullptr;
    const bool outIsList = (outSem && outSem->kind == NkSemTypeKind::List);
    const keel::String outElem = (outSem && (outSem->kind == NkSemTypeKind::Mat || outSem->kind == NkSemTypeKind::List))
        ? ctx.cppType(outSem->elemType) : keel::String::from("keel::f64");

    if (e->lhs && e->lhs->kind == NkExprKind::FieldAccess) {
        const NkExpr *fa = e->lhs.get();
        const auto *bi = ctx.exprInfo(fa->lhs.get());
        if (bi && bi->type < types.typeCount()) {
            const NkSemType &bt = types.get(bi->type);
            const NkTypeId elTy = (bt.kind == NkSemTypeKind::Mat || bt.kind == NkSemTypeKind::List)
                ? bt.elemType : bi->type;
            if (const keel::usize *fi = ctx.plan.methodByStructName.get(modNameKey(elTy, fa->strVal.as_ref()))) {
                const auto &fm = ctx.plan.fns[*fi];
                const keel::String recvStr = nkEmitExpr(ctx, fa->lhs.get());
                keel::String extraArgs;
                if (!e->argRows.empty()) {
                    for (const auto &a : e->argRows[0].args)
                        keel::format_into(extraArgs, ", {}", nkEmitExpr(ctx, a.value.get()));
                }
                const keel::String uiArg = ctx.plan.requiresUi
                    ? keel::format("{}, ", ctx.uiHostExpr.empty() ? "_uiHost" : ctx.uiHostExpr.as_ref()) : keel::String{};
                if (bt.kind == NkSemTypeKind::List || outIsList) {
                    return keel::format(
                        "[&]() {{ const auto &_br = {}; rt::NkList<{}> _bo; for (keel::usize _bi = 0u; _bi < _br.len(); ++_bi) _bo.push({}({}_br[_bi]{})); return _bo; }}()",
                        recvStr, outElem, fm.cppName, uiArg, extraArgs);
                }
                return keel::format(
                    "[&]() {{ const auto &_br = {}; auto _bo = rt::nkUninit<{}>(_br.dims.as_ref()); _bo.nkRank = _br.nkRank; const keel::usize _bn = _br.numel(); for (keel::usize _bi = 0u; _bi < _bn; ++_bi) _bo.rawMut()[_bi] = {}({}_br.raw()[_bi]{}); return _bo; }}()",
                    recvStr, outElem, fm.cppName, uiArg, extraArgs);
            }
        }
    }

    const keel::usize nArgs = e->argRows.empty() ? 0u : e->argRows[0].args.size();
    keel::String calleeName;
    if (e->lhs && e->lhs->kind == NkExprKind::Ident) {
        const keel::StringRef nm = e->lhs->strVal.as_ref();
        if (info && info->monomorphId != kNkInvalidId) {
            if (const keel::usize *fi = ctx.plan.fnByMonoId.get(info->monomorphId))
                calleeName = ctx.plan.fns[*fi].cppName.clone();
        }
        if (calleeName.empty() && ctx.mod) {
            if (const keel::usize *fi = ctx.plan.fnByModName.get(modNameKey(ctx.mod->id, nm)))
                calleeName = ctx.plan.fns[*fi].cppName.clone();
        }
        if (calleeName.empty() && (nm == "sin" || nm == "cos" || nm == "tan" || nm == "exp" || nm == "log"
            || nm == "log2" || nm == "log10" || nm == "sqrt" || nm == "abs" || nm == "floor" || nm == "ceil"
            || nm == "round" || nm == "real" || nm == "imag" || nm == "atan2" || nm == "hypot" || nm == "mod")) {
            calleeName = keel::format("keel::{}", nm);
        }
        if (calleeName.empty()) calleeName = nkEmitExpr(ctx, e->lhs.get());
    } else {
        calleeName = nkEmitExpr(ctx, e->lhs.get());
    }

    keel::String body = keel::String::from("[&]() { ");
    keel::Array<keel::String> tmpVars;
    keel::Array<bool> isUnpacked, isRange;
    keel::String shapeInit;
    for (keel::usize i = 0u; i < nArgs; ++i) {
        const NkExpr *av = e->argRows[0].args[i].value.get();
        const auto *ai = ctx.exprInfo(av);
        const bool isRg = (av && av->kind == NkExprKind::Range)
            || (ai && ai->type < types.typeCount() && types.get(ai->type).kind == NkSemTypeKind::Range);
        const bool isMat = isRg || ctx.isMatType(ctx.effectiveType(av));
        const bool isLst = ai && ai->type < types.typeCount() && types.get(ai->type).kind == NkSemTypeKind::List;
        const bool maskBit = info && ((info->unpackedArgMask & (1ULL << (i < 63u ? i : 63u))) != 0ULL);
        const bool unp = maskBit || isMat || isLst;
        keel::String tv = keel::format("_ba_{}", i);
        if (isRg) {
            keel::format_into(body, "const auto {} = {}; ", tv, nkEmitExpr(ctx, av));
            if (shapeInit.empty())
                keel::format_into(shapeInit, "keel::SmallArray<keel::usize, 4> _bsh; _bsh.push_back(1u); _bsh.push_back({}.numel()); ", tv);
            else
                keel::format_into(shapeInit, "{{ const keel::usize _rs[2] = {{1u, {}.numel()}}; _bsh = rt::broadcastDimsNd(_bsh.as_ref(), keel::ArrayRef<keel::usize>(_rs, 2u)); }} ", tv);
        } else {
            keel::format_into(body, "const auto &{} = {}; ", tv, nkEmitExpr(ctx, av));
            if (unp && isMat) {
                if (shapeInit.empty())
                    keel::format_into(shapeInit, "keel::SmallArray<keel::usize, 4> _bsh; for (keel::usize _k = 0u; _k < {}.dims.size(); ++_k) _bsh.push_back({}.dims[_k]); ", tv, tv);
                else
                    keel::format_into(shapeInit, "_bsh = rt::broadcastDimsNd(_bsh.as_ref(), {}.dims.as_ref()); ", tv);
            }
        }
        tmpVars.push_back(keel::move(tv)); isUnpacked.push_back(unp); isRange.push_back(isRg);
    }

    if (outIsList) {
        keel::String lenExpr = keel::String::from("0u");
        for (keel::usize i = 0u; i < nArgs; ++i) if (isUnpacked[i]) { lenExpr = keel::format("{}.len()", tmpVars[i]); break; }
        keel::format_into(body, "rt::NkList<{}> _bo; const keel::usize _bn = {}; for (keel::usize _bi = 0u; _bi < _bn; ++_bi) _bo.push({}(", outElem, lenExpr, calleeName);
        for (keel::usize i = 0u; i < nArgs; ++i) {
            if (i > 0u) body.append(", ");
            if (isUnpacked[i]) keel::format_into(body, "{}[_bi]", tmpVars[i]);
            else body.append(tmpVars[i].as_ref());
        }
        body.append(")); return _bo; }()");
        return body;
    }

    if (shapeInit.empty()) shapeInit = keel::String::from("keel::SmallArray<keel::usize, 4> _bsh; _bsh.push_back(1u); _bsh.push_back(1u); ");
    body.append(shapeInit.as_ref());
    keel::format_into(body, "auto _bo = rt::nkUninit<{}>(_bsh.as_ref()); const keel::usize _bn = _bo.numel(); for (keel::usize _bi = 0u; _bi < _bn; ++_bi) {{ ", outElem);
    keel::String callArgs;
    if (ctx.plan.requiresUi) callArgs.append(ctx.uiHostExpr.empty() ? "_uiHost" : ctx.uiHostExpr.as_ref());
    for (keel::usize i = 0u; i < nArgs; ++i) {
        if (!callArgs.empty()) callArgs.append(", ");
        if (!isUnpacked[i]) callArgs.append(tmpVars[i].as_ref());
        else if (isRange[i]) keel::format_into(callArgs, "{}.at0(({}.numel() == 1u) ? 0u : (_bi % {}.numel()))", tmpVars[i], tmpVars[i], tmpVars[i]);
        else {
            const keel::String ix = keel::format("_bx_{}", i);
            keel::format_into(body, "keel::usize {} = 0u; if ({}.numel() > 1u) {{ keel::usize _rem = _bi, _st = 1u; for (keel::usize _k = 0u; _k < _bsh.size(); ++_k) {{ const keel::usize _c = _rem % _bsh[_k]; _rem /= _bsh[_k]; const keel::usize _dk = {}.dim(_k); {} += (_dk == 1u ? 0u : _c) * _st; _st *= _dk; }} }} ",
                              ix, tmpVars[i], tmpVars[i], ix);
            keel::format_into(callArgs, "{}.raw()[{}]", tmpVars[i], ix);
        }
    }
    keel::format_into(body, "_bo.rawMut()[_bi] = {}({}); }} return _bo; }}()", calleeName, callArgs);
    return body;
}

} // namespace

bool nkEmitLocalBorrowDecl(NkEmitCtx &ctx, keel::StringRef vName, NkTypeId ty, const NkExpr *rhs) {
    if (!rhs || rhs->kind != NkExprKind::Unary || rhs->unaryOp != NkUnaryOp::Borrow || !rhs->lhs) return false;
    keel::Array<keel::String> prelude;
    const keel::String refExpr = emitBorrowExprForCall(ctx, rhs->lhs.get(), prelude);
    for (const auto &ps : prelude) ctx.line(ps);
    const keel::String vcpp = ctx.sanitize(vName);
    const NkTypePool &types = ctx.plan.prog->types;
    const NkTypeId innerTy = (ty != kNkTypeInvalid && ty < types.typeCount() && types.get(ty).kind == NkSemTypeKind::Ref)
        ? types.get(ty).elemType : ty;
    ctx.line(keel::format("auto &{} = {};", vcpp, refExpr));
    ctx.pushLocal(vName, vcpp.as_ref(), innerTy, true, false, false, true, ctx.scopeDepth);
    return true;
}

keel::String nkEmitCallOrBroadcast(NkEmitCtx &ctx, const NkExpr *e) {
    if (e->isBroadcast) return emitBroadcastCall(ctx, e);
    const auto *info = ctx.exprInfo(e);

    if (e->lhs && e->lhs->kind == NkExprKind::FieldAccess) {
        const NkExpr *fa = e->lhs.get();
        if (fa->lhs && fa->lhs->kind == NkExprKind::Ident) {
            const keel::StringRef objNm = fa->lhs->strVal.as_ref();
            if (objNm == "ui") {
                keel::String uo;
                if (nkEmitUiCall(ctx, fa->strVal.as_ref(), e, nullptr, uo)) return uo;
            }
            if (objNm == "json" || objNm == "bin" || objNm == "dsp" || objNm == "signal")
                return nkEmitStdCall(ctx, objNm, fa->strVal.as_ref(), e);
            if (objNm == "task" || objNm == "ffi") {
                keel::String tfo;
                if (nkEmitTaskOrFfiCall(ctx, objNm, fa->strVal.as_ref(), e, tfo)) return tfo;
            }
            if (const auto *loc = ctx.findLocal(objNm); loc && loc->cppName == "_cv") {
                keel::String co;
                if (nkEmitCanvasCall(ctx, loc->cppName.as_ref(), fa->strVal.as_ref(), e, co)) return co;
            }
            if (ctx.mod) {
                if (const NkSymbolId *sid = ctx.mod->allTopSymbols.get(objNm)) {
                    const NkSymbol &sym = ctx.mod->symbols[*sid];
                    if (sym.kind == NkSymbolKind::ModuleImport) {
                        if (sym.targetModuleId < ctx.plan.prog->modules.size()) {
                            const auto &dep = ctx.plan.prog->modules[sym.targetModuleId];
                            if (dep.kind == NkModuleKind::StdBuiltin) {
                                const keel::StringRef cp = dep.canonicalPath.as_ref();
                                if (cp == "ui") {
                                    keel::String uo;
                                    if (nkEmitUiCall(ctx, fa->strVal.as_ref(), e, nullptr, uo)) return uo;
                                }
                                if (cp == "json" || cp == "bin" || cp == "dsp" || cp == "signal")
                                    return nkEmitStdCall(ctx, cp, fa->strVal.as_ref(), e);
                                if (cp == "task" || cp == "ffi") {
                                    keel::String tfo;
                                    if (nkEmitTaskOrFfiCall(ctx, cp, fa->strVal.as_ref(), e, tfo)) return tfo;
                                }
                            }
                        }
                        if (const keel::usize *fi = ctx.plan.fnByModName.get(modNameKey(sym.targetModuleId, fa->strVal.as_ref())))
                            return emitUserCall(ctx, ctx.plan.fns[*fi], e, nullptr);
                    } else if (sym.kind == NkSymbolKind::StructType && sym.type != kNkTypeInvalid) {
                        if (const keel::usize *fi = ctx.plan.methodByStructName.get(modNameKey(sym.type, fa->strVal.as_ref())))
                            return emitUserCall(ctx, ctx.plan.fns[*fi], e, nullptr);
                    }
                }
            }
        }
        const auto *bi = ctx.exprInfo(fa->lhs.get());
        if (bi) {
            NkTypeId bTy = bi->type;
            const auto &bt = ctx.plan.prog->types.get(bTy);
            if (bt.kind == NkSemTypeKind::Ref || bt.kind == NkSemTypeKind::Box || bt.kind == NkSemTypeKind::Opt)
                bTy = bt.elemType;
            const auto &eff = ctx.plan.prog->types.get(bTy);
            const keel::StringRef meth = fa->strVal.as_ref();
            const keel::String rawBase = nkEmitExpr(ctx, fa->lhs.get());
            const keel::String base = (bt.kind == NkSemTypeKind::Box) ? keel::format("(*({}))", rawBase)
                                    : (bt.kind == NkSemTypeKind::Opt) ? keel::format("({}).value()", rawBase)
                                                                      : rawBase.clone();
            if (eff.kind == NkSemTypeKind::ExtHandle) {
                keel::String tmo;
                if (nkEmitTaskOrFfiMethod(ctx, eff, base, meth, e, tmo)) return tmo;
            }
            if (eff.kind == NkSemTypeKind::List) {
                if (meth == "push")    return keel::format("{}.push({})", base, argExpr(ctx, e, 0u));
                if (meth == "pop")     return keel::format("{}.pop()", base);
                if (meth == "clear")   return keel::format("{}.clear()", base);
                if (meth == "swap")    return keel::format("{}.swapElems({}, {})", base, argExpr(ctx, e, 0u), argExpr(ctx, e, 1u));
                if (meth == "len")     return keel::format("keel::as<keel::i64>({}.len())", base);
                if (meth == "isEmpty") return keel::format("{}.isEmpty()", base);
            }
            if (eff.kind == NkSemTypeKind::Dict) {
                if (meth == "set")     return keel::format("{}.set({}, {})", base, argExpr(ctx, e, 0u), argExpr(ctx, e, 1u));
                if (meth == "get")     return keel::format("{}.get({})", base, argExpr(ctx, e, 0u));
                if (meth == "tryGet")  return keel::format("{}.tryGet({})", base, argExpr(ctx, e, 0u));
                if (meth == "has")     return keel::format("{}.has({})", base, argExpr(ctx, e, 0u));
                if (meth == "remove")  return keel::format("{}.remove({})", base, argExpr(ctx, e, 0u));
                if (meth == "clear")   return keel::format("{}.clear()", base);
                if (meth == "len")     return keel::format("keel::as<keel::i64>({}.len())", base);
                if (meth == "isEmpty") return keel::format("{}.isEmpty()", base);
            }
            if (eff.kind == NkSemTypeKind::Str) {
                if (meth == "byteLen")    return keel::format("keel::as<keel::i64>({}.size())", base);
                if (meth == "isEmpty")    return keel::format("{}.empty()", base);
                if (meth == "startsWith") return keel::format("{}.as_ref().starts_with({})", base, argExpr(ctx, e, 0u));
                if (meth == "endsWith")   return keel::format("{}.as_ref().ends_with({})", base, argExpr(ctx, e, 0u));
                if (meth == "contains")   return keel::format("({}.as_ref().find({}) != keel::kInvalidIndex)", base, argExpr(ctx, e, 0u));
                if (meth == "trim")       return keel::format("keel::String::from({}.as_ref().trim())", base);
                if (meth == "indexOf")    return keel::format("rt::nkStrIndexOf({}, {})", base, argExpr(ctx, e, 0u));
                if (meth == "parseF64")   return keel::format("rt::nkParseF64({})", base);
                if (meth == "parseI64")   return keel::format("rt::nkParseI64({})", base);
            }
            if (const keel::usize *fi = ctx.plan.methodByStructName.get(modNameKey(bTy, meth)))
                return emitUserCall(ctx, ctx.plan.fns[*fi], e, fa->lhs.get());
        }
    }

    if (e->lhs && e->lhs->kind == NkExprKind::Ident) {
        const keel::StringRef nm = e->lhs->strVal.as_ref();
        if (const auto *loc = ctx.findLocal(nm)) {
            keel::String args;
            if (!e->argRows.empty()) {
                for (keel::usize i = 0u; i < e->argRows[0].args.size(); ++i) {
                    if (i > 0u) args.append(", ");
                    args.append(nkEmitExpr(ctx, e->argRows[0].args[i].value.get()).as_ref());
                }
            }
            return keel::format("{}({})", loc->cppName, args);
        }
        const keel::String builtin = nkEmitBuiltinCall(ctx, nm, e);
        if (!builtin.empty()) return builtin.clone();
        if (ctx.mod) {
            if (const NkSymbolId *sid = ctx.mod->allTopSymbols.get(nm)) {
                const NkSymbol &sym = ctx.mod->symbols[*sid];
                if ((sym.kind == NkSymbolKind::StructType || sym.kind == NkSymbolKind::TypeAlias)
                    && sym.type != kNkTypeInvalid && ctx.plan.prog->types.get(sym.type).kind == NkSemTypeKind::Struct) {
                    return nkEmitStructInit(ctx, sym.type, e->argRows.empty() ? keel::ArrayRef<NkCallArg>{} : e->argRows[0].args.as_ref());
                }
                if (sym.kind == NkSymbolKind::ModuleImport) {
                    for (const auto &mf : ctx.plan.mfiles) {
                        if (mf.modId == sym.targetModuleId) {
                            keel::String args;
                            if (!e->argRows.empty()) {
                                for (keel::usize i = 0u; i < e->argRows[0].args.size(); ++i) {
                                    if (i > 0u) args.append(", ");
                                    args.append(nkEmitExpr(ctx, e->argRows[0].args[i].value.get()).as_ref());
                                }
                            }
                            return keel::format("{}::{}({})", mf.nsName, mf.cppEntryName, args);
                        }
                    }
                }
            }
        }
        if (info && info->monomorphId != kNkInvalidId) {
            if (const keel::usize *fi = ctx.plan.fnByMonoId.get(info->monomorphId))
                return emitUserCall(ctx, ctx.plan.fns[*fi], e, nullptr);
        }
        if (ctx.mod) {
            if (const keel::usize *fi = ctx.plan.fnByModName.get(modNameKey(ctx.mod->id, nm)))
                return emitUserCall(ctx, ctx.plan.fns[*fi], e, nullptr);
        }
    }

    keel::String args;
    if (!e->argRows.empty()) {
        for (keel::usize i = 0u; i < e->argRows[0].args.size(); ++i) {
            if (i > 0u) args.append(", ");
            args.append(nkEmitExpr(ctx, e->argRows[0].args[i].value.get()).as_ref());
        }
    }
    return keel::format("{}({})", nkEmitExpr(ctx, e->lhs.get()), args);
}

} // namespace numkit::codegen::nk
