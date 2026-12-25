// codegen/src/emit/emit_stmt.cpp — Typed IR statement -> pure-keel C++20.

#include "emit_internal.hpp"

#include <keel/format.h>

namespace numkit::codegen::emit_detail {

namespace {

const IrVar *findVarInFn(const IrFunction *fn, keel::StringRef cppName) noexcept
{
    if (!fn) return nullptr;
    for (const auto &v : fn->params) if (v.cppName == cppName) return &v;
    for (const auto &v : fn->locals) if (v.cppName == cppName) return &v;
    return nullptr;
}

keel::String emitAssignFromDyn(const IrLValue &lv, keel::StringRef dynExpr)
{
    if (lv.varType.isDynamic()) return keel::String::from(dynExpr);
    if (lv.varType.isTensor())
        return keel::format("rt::unboxTensor<{}>({})", scalarTypeName(lv.varType.elemType), dynExpr);
    if (lv.varType.isString())
        return keel::format("rt::unboxString({})", dynExpr);
    if (lv.varType.isScalar())
        return keel::format("{}({})", unboxFuncForScalar(lv.varType.elemType), dynExpr);
    return keel::String::from(dynExpr);
}

keel::String emitConvertExpr(const IrType &srcType, const IrType &dstType, keel::StringRef expr)
{
    if (srcType == dstType
        || (srcType.isTensor() && dstType.isTensor() && srcType.elemType == dstType.elemType))
        return keel::String::from(expr);
    if (dstType.isDynamic())
        return srcType.isTensor() ? keel::format("rt::boxTensor({})", expr)
                                  : keel::format("rt::box({})", expr);
    if (srcType.isDynamic()) {
        if (dstType.isTensor())
            return keel::format("rt::unboxTensor<{}>({})", scalarTypeName(dstType.elemType), expr);
        if (dstType.isString())
            return keel::format("rt::unboxString({})", expr);
        if (dstType.isScalar())
            return keel::format("{}({})", unboxFuncForScalar(dstType.elemType), expr);
        return keel::String::from(expr);
    }
    if (srcType.isScalar() && dstType.isScalar())
        return keel::format("rt::castVal<{}>({})", scalarTypeName(dstType.elemType), expr);
    return keel::String::from(expr);
}

void emitReturnStmt(EmitCtx &ctx)
{
    if (!ctx.curFn || ctx.curFn->returns.empty()) {
        ctx.emitLine("return;");
        return;
    }
    if (ctx.curFn->returns.size() == 1u) {
        ctx.emitLine(keel::format("return {};", ctx.curFn->returns[0u].cppName));
        return;
    }
    keel::String vals;
    for (keel::usize i = 0u; i < ctx.curFn->returns.size(); ++i) {
        if (i > 0u) vals.append(", ");
        vals.append(ctx.curFn->returns[i].cppName.as_ref());
    }
    ctx.emitLine(keel::format("return {}_Ret{{{}}};", ctx.curFn->cppName, vals));
}

void emitMultiAssign(const IrStmt &st, EmitCtx &ctx)
{
    if (!st.rhs) return;
    if (st.rhs->kind == IrExprKind::BuiltinCall && st.multiLhs.size() == 2u
        && st.rhs->args.size() >= 1u) {
        const keel::StringRef bn = st.rhs->strVal;
        if (bn == "size" || bn == "max" || bn == "min" || bn == "sort") {
            const keel::String fn = (bn == "size") ? keel::String::from("rt::fn_size2")
                                    : (bn == "max") ? keel::String::from("rt::fn_max2")
                                    : (bn == "min") ? keel::String::from("rt::fn_min2")
                                                    : keel::String::from("rt::fn_sort2");
            const keel::String t0 = st.multiLhs[0u].ignored ? ctx.freshTmp("_m0") : st.multiLhs[0u].varCppName.clone();
            const keel::String t1 = st.multiLhs[1u].ignored ? ctx.freshTmp("_m1") : st.multiLhs[1u].varCppName.clone();
            if (st.multiLhs[0u].ignored) {
                const keel::String ty0 = st.multiLhs[0u].varType.isDynamic()
                                             ? keel::String::from("keel::f64")
                                             : st.multiLhs[0u].varType.cppTypeName(ctx.mod.structs, ctx.mod.classes);
                ctx.emitLine(keel::format("{} {} = {{}};", ty0, t0));
            }
            if (st.multiLhs[1u].ignored) {
                const keel::String ty1 = st.multiLhs[1u].varType.isDynamic()
                                             ? keel::String::from("keel::f64")
                                             : st.multiLhs[1u].varType.cppTypeName(ctx.mod.structs, ctx.mod.classes);
                ctx.emitLine(keel::format("{} {} = {{}};", ty1, t1));
            }
            keel::String argsJoined;
            for (keel::usize i = 0u; i < st.rhs->args.size(); ++i) {
                if (!st.rhs->args[i]) continue;
                if (!argsJoined.empty()) argsJoined.append(", ");
                argsJoined.append(emitExpr(*st.rhs->args[i], ctx).as_ref());
            }
            ctx.emitLine(keel::format("{}({}, {}, {});", fn, argsJoined, t0, t1));
            return;
        }
    }

    if (st.rhs->kind == IrExprKind::SdkCall) {
        const keel::String arr = ctx.freshTmp("_margs");
        const keel::String out = ctx.freshTmp("_mouts");
        keel::String items;
        for (keel::usize i = 0u; i < st.rhs->args.size(); ++i) {
            if (i > 0u) items.append(", ");
            items.append(emitExpr(*st.rhs->args[i], ctx).as_ref());
        }
        if (st.rhs->args.empty()) {
            ctx.emitLine(keel::format("auto {} = sdk.callMulti({}, keel::ArrayRef<rt::Dyn>{{}}, {}u);",
                                      out, escapeCppString(st.rhs->strVal), st.multiLhs.size()));
        } else {
            ctx.emitLine(keel::format("const rt::Dyn {}[] = {{{}}};", arr, items));
            ctx.emitLine(keel::format("auto {} = sdk.callMulti({}, keel::ArrayRef<rt::Dyn>({}, {}u), {}u);",
                                      out, escapeCppString(st.rhs->strVal), arr, st.rhs->args.size(), st.multiLhs.size()));
        }
        for (keel::usize i = 0u; i < st.multiLhs.size(); ++i) {
            if (st.multiLhs[i].ignored || st.multiLhs[i].varCppName.empty()) continue;
            const keel::String slot = keel::format("{}[{}u]", out, i);
            ctx.emitLine(keel::format("{} = {};", st.multiLhs[i].varCppName, emitAssignFromDyn(st.multiLhs[i], slot)));
        }
        return;
    }

    if (st.rhs->kind == IrExprKind::UserCall || st.rhs->kind == IrExprKind::MethodCall) {
        const IrFunction *callee = ctx.findFuncByCppName(st.rhs->strVal);
        const keel::String tmp = ctx.freshTmp("_mret");
        ctx.emitLine(keel::format("auto {} = {};", tmp, emitRawUserOrMethodCall(*st.rhs, ctx)));
        if (!callee || callee->returns.size() <= 1u) {
            const IrType retT = (callee && callee->returns.size() == 1u)
                                    ? callee->returns[0u].type.clone()
                                    : st.rhs->type.clone();
            if (!st.multiLhs.empty() && !st.multiLhs[0u].ignored
                && !st.multiLhs[0u].varCppName.empty()) {
                ctx.emitLine(keel::format("{} = {};",
                                          st.multiLhs[0u].varCppName,
                                          emitConvertExpr(retT, st.multiLhs[0u].varType, tmp)));
            }
            return;
        }
        const keel::usize n = st.multiLhs.size() < callee->returns.size()
                                  ? st.multiLhs.size()
                                  : callee->returns.size();
        for (keel::usize i = 0u; i < n; ++i) {
            if (st.multiLhs[i].ignored || st.multiLhs[i].varCppName.empty()) continue;
            const keel::String slot = keel::format("{}.out{}", tmp, i);
            ctx.emitLine(keel::format("{} = {};",
                                      st.multiLhs[i].varCppName,
                                      emitConvertExpr(callee->returns[i].type,
                                                      st.multiLhs[i].varType, slot)));
        }
        return;
    }

    const keel::String tmp = ctx.freshTmp("_mret");
    ctx.emitLine(keel::format("auto {} = {};", tmp, emitExpr(*st.rhs, ctx)));
    if (st.multiLhs.size() == 1u && !st.multiLhs[0u].ignored) {
        ctx.emitLine(keel::format("{} = {};", st.multiLhs[0u].varCppName, tmp));
        return;
    }
    for (keel::usize i = 0u; i < st.multiLhs.size(); ++i) {
        if (st.multiLhs[i].ignored || st.multiLhs[i].varCppName.empty()) continue;
        ctx.emitLine(keel::format("{} = {}.out{};", st.multiLhs[i].varCppName, tmp, i));
    }
}

void emitAssignIndex(const IrStmt &st, EmitCtx &ctx)
{
    const IrVar *tv = findVarInFn(ctx.curFn, st.targetCppName);
    const keel::String savedBase = ctx.activeIndexBase.clone();
    const keel::usize  savedDim  = ctx.activeIndexDim;
    const bool         savedLin  = ctx.activeIndexLinear;
    ctx.activeIndexBase   = st.targetCppName.clone();
    ctx.activeIndexLinear = (st.subs.size() == 1u);

    bool allSubsStatic = !st.rhs->type.isDynamic();
    for (const auto &s : st.subs) {
        if (!s || s->type.isDynamic()) { allSubsStatic = false; break; }
    }
    if (tv && tv->type.isTensor() && st.subs.size() == 1u && st.indexForm != IndexForm::Runtime) {
        ctx.activeIndexDim = 0u;
        const keel::String s0 = emitExpr(*st.subs[0u], ctx);
        const keel::String r  = emitExpr(*st.rhs, ctx);
        ctx.emitLine(keel::format("{}.setGrow1(keel::as<keel::f64>({}), {});", st.targetCppName, s0, r));
    } else if (tv && tv->type.isTensor() && st.subs.size() == 2u && st.indexForm != IndexForm::Runtime) {
        ctx.activeIndexDim = 0u;
        const keel::String s0 = emitExpr(*st.subs[0u], ctx);
        ctx.activeIndexDim = 1u;
        const keel::String s1 = emitExpr(*st.subs[1u], ctx);
        const keel::String r  = emitExpr(*st.rhs, ctx);
        ctx.emitLine(keel::format("{}.setGrow2(keel::as<keel::f64>({}), keel::as<keel::f64>({}), {});",
                                  st.targetCppName, s0, s1, r));
    } else if (tv && tv->type.isTensor() && allSubsStatic && st.subs.size() == 1u) {
        ctx.activeIndexDim = 0u;
        const keel::String s0 = (st.subs[0u]->kind == IrExprKind::StringLit && st.subs[0u]->strVal == ":")
                                    ? keel::String::from("rt::AllTag{}")
                                    : emitExpr(*st.subs[0u], ctx);
        const keel::String r = emitExpr(*st.rhs, ctx);
        ctx.emitLine(keel::format("rt::setSlice1({}, {}, {});", st.targetCppName, s0, r));
    } else if (tv && tv->type.isTensor() && allSubsStatic && st.subs.size() == 2u) {
        ctx.activeIndexDim = 0u;
        const keel::String s0 = (st.subs[0u]->kind == IrExprKind::StringLit && st.subs[0u]->strVal == ":")
                                    ? keel::String::from("rt::AllTag{}")
                                    : emitExpr(*st.subs[0u], ctx);
        ctx.activeIndexDim = 1u;
        const keel::String s1 = (st.subs[1u]->kind == IrExprKind::StringLit && st.subs[1u]->strVal == ":")
                                    ? keel::String::from("rt::AllTag{}")
                                    : emitExpr(*st.subs[1u], ctx);
        const keel::String r = emitExpr(*st.rhs, ctx);
        ctx.emitLine(keel::format("rt::setSlice2({}, {}, {}, {});", st.targetCppName, s0, s1, r));
    } else {
        const keel::String arr = ctx.freshTmp("_asubs");
        keel::String items;
        for (keel::usize i = 0u; i < st.subs.size(); ++i) {
            if (i > 0u) items.append(", ");
            ctx.activeIndexDim = i;
            const keel::String sub = emitExpr(*st.subs[i], ctx);
            items.append(st.subs[i]->type.isDynamic() ? sub.as_ref()
                         : (st.subs[i]->type.isTensor() ? keel::format("rt::boxTensor({})", sub).as_ref()
                                                        : keel::format("rt::box({})", sub).as_ref()));
        }
        const keel::String r = emitExpr(*st.rhs, ctx);
        const keel::String br = st.rhs->type.isDynamic() ? r.clone()
                                : (st.rhs->type.isTensor() ? keel::format("rt::boxTensor({})", r)
                                                           : keel::format("rt::box({})", r));
        ctx.emitLine(keel::format("const rt::Dyn {}[] = {{{}}};", arr, items));
        ctx.emitLine(keel::format("rt::indexSet({}, keel::ArrayRef<rt::Dyn>({}, {}u), {});",
                                  st.targetCppName, arr, st.subs.size(), br));
    }

    ctx.activeIndexBase   = savedBase.clone();
    ctx.activeIndexDim    = savedDim;
    ctx.activeIndexLinear = savedLin;
}

} // namespace

void emitStmt(const IrStmt &st, EmitCtx &ctx)
{
    switch (st.kind) {
    case IrStmtKind::Block:
        for (const auto &c : st.stmts) {
            if (c) emitStmt(*c, ctx);
        }
        return;

    case IrStmtKind::ExprStmt: {
        if (!st.expr) return;
        if (!st.displayResult && st.expr->kind == IrExprKind::MethodCall && st.expr->boolVal) {
            ctx.emitLine(keel::format("keel::discard({});",
                                      emitDynFieldCallOrIndex(*st.expr, ctx, /*voidCall=*/true)));
            return;
        }
        if (!st.displayResult && st.expr->kind == IrExprKind::SdkCall) {
            if (st.expr->args.empty()) {
                ctx.emitLine(keel::format("sdk.callVoid({}, keel::ArrayRef<rt::Dyn>{{}});",
                                          escapeCppString(st.expr->strVal)));
            } else {
                const keel::String arr = ctx.freshTmp("_vargs");
                keel::String items;
                for (keel::usize i = 0u; i < st.expr->args.size(); ++i) {
                    if (i > 0u) items.append(", ");
                    items.append(emitExpr(*st.expr->args[i], ctx).as_ref());
                }
                ctx.emitLine(keel::format("{{ const rt::Dyn {}[] = {{{}}}; sdk.callVoid({}, keel::ArrayRef<rt::Dyn>({}, {}u)); }}",
                                          arr, items, escapeCppString(st.expr->strVal), arr, st.expr->args.size()));
            }
            return;
        }
        const keel::String ex = emitExpr(*st.expr, ctx);
        if (st.displayResult) {
            if (st.expr->type.isDynamic())
                ctx.emitLine(keel::format("rt::dispValue({});", ex));
            else
                ctx.emitLine(keel::format("rt::disp({});", ex));
        } else if (st.expr->type.isVoid()) {
            ctx.emitLine(keel::format("{};", ex));
        } else {
            ctx.emitLine(keel::format("keel::discard({});", ex));
        }
        return;
    }
    case IrStmtKind::AssignVar:
        ctx.emitLine(keel::format("{} = {};", st.targetCppName, emitExpr(*st.rhs, ctx)));
        return;

    case IrStmtKind::AssignIndex:
        emitAssignIndex(st, ctx);
        return;

    case IrStmtKind::AssignRawPtr:
        ctx.emitLine(keel::format("{}[{}] = {};", st.targetCppName, st.auxName, emitExpr(*st.rhs, ctx)));
        return;

    case IrStmtKind::AssignCell: {
        if (st.subs.size() == 1u)
            ctx.emitLine(keel::format("rt::cellSet1({}, rt::unboxF64({}), {});",
                                      st.targetCppName, emitExpr(*st.subs[0u], ctx), emitExpr(*st.rhs, ctx)));
        else if (st.subs.size() >= 2u)
            ctx.emitLine(keel::format("rt::cellSet2({}, rt::unboxF64({}), rt::unboxF64({}), {});",
                                      st.targetCppName, emitExpr(*st.subs[0u], ctx),
                                      emitExpr(*st.subs[1u], ctx), emitExpr(*st.rhs, ctx)));
        return;
    }
    case IrStmtKind::AssignField: {
        const IrVar *tv = findVarInFn(ctx.curFn, st.targetCppName);
        if (tv && tv->type.rep == IrRepKind::ClassHandle)
            ctx.emitLine(keel::format("{}->{} = {};", st.targetCppName, sanitizeCppIdent(st.auxName), emitExpr(*st.rhs, ctx)));
        else if (tv && (tv->type.isStruct() || tv->type.rep == IrRepKind::ClassValue))
            ctx.emitLine(keel::format("{}.{} = {};", st.targetCppName, sanitizeCppIdent(st.auxName), emitExpr(*st.rhs, ctx)));
        else if (!st.targetCppName.empty())
            ctx.emitLine(keel::format("{}({}, {}, {});",
                                      ctx.mod.requiresSdk ? keel::StringRef("sdk.setField")
                                                          : keel::StringRef("rt::setField"),
                                      st.targetCppName, escapeCppString(st.auxName),
                                      emitExpr(*st.rhs, ctx)));
        return;
    }
    case IrStmtKind::AssignDynField:
        ctx.emitLine(keel::format("rt::setDynField({}, {}, {});",
                                  st.targetCppName, emitExpr(*st.expr, ctx), emitExpr(*st.rhs, ctx)));
        return;

    case IrStmtKind::MultiAssign:
        emitMultiAssign(st, ctx);
        return;

    case IrStmtKind::DeleteIndex:
        if (!st.subs.empty())
            ctx.emitLine(keel::format("rt::deleteIndex1D({}, {});", st.targetCppName, emitExpr(*st.subs[0u], ctx)));
        return;

    case IrStmtKind::If: {
        for (keel::usize i = 0u; i < st.branches.size(); ++i) {
            const keel::String kw = (i == 0u) ? keel::String::from("if") : keel::String::from("} else if");
            const keel::String cond = st.branches[i].cond ? emitExpr(*st.branches[i].cond, ctx) : keel::String::from("false");
            ctx.emitLine(keel::format("{} (rt::condTruthy({})) {{", kw, cond));
            ++ctx.indent;
            if (st.branches[i].body) emitStmt(*st.branches[i].body, ctx);
            --ctx.indent;
        }
        if (st.elseBody) {
            ctx.emitLine("} else {");
            ++ctx.indent;
            emitStmt(*st.elseBody, ctx);
            --ctx.indent;
        }
        ctx.emitLine("}");
        return;
    }
    case IrStmtKind::Switch: {
        if (!st.expr) return;
        const keel::String sw = ctx.freshTmp("_sw");
        const bool isDyn = st.expr->type.isDynamic();
        ctx.emitLine(keel::format("auto {} = {};", sw, emitExpr(*st.expr, ctx)));
        for (keel::usize i = 0u; i < st.branches.size(); ++i) {
            const keel::String kw = (i == 0u) ? keel::String::from("if") : keel::String::from("} else if");
            const keel::String cv = st.branches[i].cond ? emitExpr(*st.branches[i].cond, ctx) : keel::String::from("0.0");
            const keel::String cmp = isDyn
                                         ? keel::format("rt::dynEquals({}, rt::box({}))", sw, cv)
                                         : keel::format("rt::condTruthy(rt::cmpEq({}, {}))", sw, cv);
            ctx.emitLine(keel::format("{} ({}) {{", kw, cmp));
            ++ctx.indent;
            if (st.branches[i].body) emitStmt(*st.branches[i].body, ctx);
            --ctx.indent;
        }
        if (st.elseBody) {
            ctx.emitLine("} else {");
            ++ctx.indent;
            emitStmt(*st.elseBody, ctx);
            --ctx.indent;
        }
        if (!st.branches.empty() || st.elseBody) ctx.emitLine("}");
        return;
    }
    case IrStmtKind::ForRange: {
        if (!st.loopIdxCppName.empty() && !st.hoistedArrays.empty()) {
            const keel::String b = ctx.freshTmp("_b");
            const keel::String n = ctx.freshTmp("_n");
            ctx.emitLine(keel::format("const keel::f64 {} = {};", b, emitAsF64(*st.stopExpr, ctx)));
            ctx.emitLine(keel::format("const keel::usize {} = rt::sliceCount(1.0, 1.0, {});", n, b));
            for (const auto &ha : st.hoistedArrays) {
                if (ha.checkReadBounds) {
                    ctx.emitLine(keel::format("if ({} > 0u && {} > {}.numel()) throw keel::Exception(\"index exceeds array bounds\");",
                                              n, n, ha.varCppName));
                }
                if (ha.isWrite) {
                    ctx.emitLine(keel::format("if ({} > 0u) {}.ensureCapacity1D({});", n, ha.varCppName, n));
                    ctx.emitLine(keel::format("{} * __restrict {} = {}.rawMut();",
                                              scalarTypeName(ha.elemType), ha.ptrCppName, ha.varCppName));
                } else {
                    ctx.emitLine(keel::format("const {} *{} = {}.raw();",
                                              scalarTypeName(ha.elemType), ha.ptrCppName, ha.varCppName));
                }
            }
            ctx.emitLine(keel::format("for (keel::usize {} = 0u; {} < {}; ++{}) {{",
                                      st.loopIdxCppName, st.loopIdxCppName, n, st.loopIdxCppName));
            ++ctx.indent;
            if (!st.omitFloatLoopVarInBody)
                ctx.emitLine(keel::format("{} = 1.0 + keel::as<keel::f64>({});", st.targetCppName, st.loopIdxCppName));
            if (st.elseBody) emitStmt(*st.elseBody, ctx);
            --ctx.indent;
            ctx.emitLine("}");
            if (st.omitFloatLoopVarInBody)
                ctx.emitLine(keel::format("if ({} > 0u) {} = keel::as<keel::f64>({});", n, st.targetCppName, n));
            return;
        }
        const keel::String a = ctx.freshTmp("_a");
        const keel::String s = ctx.freshTmp("_s");
        const keel::String b = ctx.freshTmp("_b");
        const keel::String n = ctx.freshTmp("_n");
        const keel::String idx = ctx.freshTmp("_i");
        ctx.emitLine(keel::format("const keel::f64 {} = {};", a, emitAsF64(*st.expr, ctx)));
        ctx.emitLine(keel::format("const keel::f64 {} = {};", s, st.stepExpr ? emitAsF64(*st.stepExpr, ctx) : keel::String::from("1.0")));
        ctx.emitLine(keel::format("const keel::f64 {} = {};", b, emitAsF64(*st.stopExpr, ctx)));
        ctx.emitLine(keel::format("const keel::usize {} = rt::sliceCount({}, {}, {});", n, a, s, b));
        ctx.emitLine(keel::format("for (keel::usize {} = 0u; {} < {}; ++{}) {{", idx, idx, n, idx));
        ++ctx.indent;
        ctx.emitLine(keel::format("{} = {} + keel::as<keel::f64>({}) * {};", st.targetCppName, a, idx, s));
        if (st.elseBody) emitStmt(*st.elseBody, ctx);
        --ctx.indent;
        ctx.emitLine("}");
        return;
    }
    case IrStmtKind::ForEachCol: {
        const keel::String rg = ctx.freshTmp("_rng");
        const keel::String idx = ctx.freshTmp("_ci");
        const IrVar *tv = findVarInFn(ctx.curFn, st.targetCppName);
        ctx.emitLine(keel::format("auto {} = {};", rg, emitExpr(*st.expr, ctx)));
        if (st.expr && st.expr->type.isTensor()) {
            const keel::String elem = keel::format("{}.raw()[{}]", rg, idx);
            const IrType elemT = IrType::scalar(st.expr->type.elemType);
            const IrType dstT = tv ? tv->type.clone() : elemT.clone();
            ctx.emitLine(keel::format("for (keel::usize {} = 0u; {} < {}.numel(); ++{}) {{", idx, idx, rg, idx));
            ++ctx.indent;
            ctx.emitLine(keel::format("{} = {};", st.targetCppName, emitConvertExpr(elemT, dstT, elem)));
            if (st.elseBody) emitStmt(*st.elseBody, ctx);
            --ctx.indent;
            ctx.emitLine("}");
        } else if (st.expr && st.expr->type.isDynamic()) {
            const keel::String cnt = ctx.freshTmp("_cn");
            const keel::String sub = ctx.freshTmp("_csub");
            const keel::String el  = ctx.freshTmp("_cel");
            const IrType dstT = tv ? tv->type.clone() : IrType::dynamicType();
            ctx.emitLine(keel::format("const keel::usize {} = keel::as<keel::usize>(rt::endExtent({}, 0u, true));", cnt, rg));
            ctx.emitLine(keel::format("for (keel::usize {} = 1u; {} <= {}; ++{}) {{", idx, idx, cnt, idx));
            ++ctx.indent;
            ctx.emitLine(keel::format("const rt::Dyn {}[] = {{rt::box(keel::as<keel::f64>({}))}};", sub, idx));
            ctx.emitLine(keel::format("auto {} = rt::indexGet({}, keel::ArrayRef<rt::Dyn>({}, 1u));", el, rg, sub));
            ctx.emitLine(keel::format("{} = {};", st.targetCppName, emitConvertExpr(IrType::dynamicType(), dstT, el)));
            if (st.elseBody) emitStmt(*st.elseBody, ctx);
            --ctx.indent;
            ctx.emitLine("}");
        } else {
            ctx.emitLine(keel::format("for (keel::usize {} = 0u; {} < 1u; ++{}) {{", idx, idx, idx));
            ++ctx.indent;
            ctx.emitLine(keel::format("{} = {};", st.targetCppName, rg));
            if (st.elseBody) emitStmt(*st.elseBody, ctx);
            --ctx.indent;
            ctx.emitLine("}");
        }
        return;
    }
    case IrStmtKind::While: {
        const keel::String cond = st.expr ? emitExpr(*st.expr, ctx) : keel::String::from("false");
        ctx.emitLine(keel::format("while (rt::condTruthy({})) {{", cond));
        ++ctx.indent;
        if (st.elseBody) emitStmt(*st.elseBody, ctx);
        --ctx.indent;
        ctx.emitLine("}");
        return;
    }
    case IrStmtKind::TryCatch: {
        ctx.emitLine("try {");
        ++ctx.indent;
        for (const auto &c : st.stmts) {
            if (c) emitStmt(*c, ctx);
        }
        --ctx.indent;
        ctx.emitLine("} catch (const keel::Exception &_ex) {");
        ++ctx.indent;
        if (!st.auxName.empty()) {
            ctx.emitLine(keel::format("{} = rt::makeEmptyStruct();", st.auxName));
            ctx.emitLine(keel::format("rt::setField({}, \"message\", rt::box(keel::StringRef(_ex.what())));", st.auxName));
        } else {
            ctx.emitLine("keel::discard(_ex);");
        }
        if (st.elseBody) emitStmt(*st.elseBody, ctx);
        --ctx.indent;
        ctx.emitLine("}");
        return;
    }
    case IrStmtKind::Return:
        emitReturnStmt(ctx);
        return;
    case IrStmtKind::Break:
        ctx.emitLine("break;");
        return;
    case IrStmtKind::Continue:
        ctx.emitLine("continue;");
        return;
    case IrStmtKind::SdkStmt:
        if (st.rhs) ctx.emitLine(keel::format("keel::discard({});", emitExpr(*st.rhs, ctx)));
        return;
    }
}

} // namespace numkit::codegen::emit_detail
