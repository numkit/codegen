// codegen/src/emit/emit_expr.cpp — Typed IR expression -> pure-keel C++20.

#include "emit_internal.hpp"

#include <keel/format.h>
#include <keel/math.h>

namespace numkit::codegen::emit_detail {

keel::String escapeCppString(keel::StringRef raw)
{
    keel::String out;
    out.reserve(raw.size() + 2u);
    out.push_back('"');
    for (keel::usize i = 0u; i < raw.size(); ++i) {
        const char c = raw[i];
        switch (c) {
        case '\\': out.append("\\\\"); break;
        case '"':  out.append("\\\""); break;
        case '\n': out.append("\\n"); break;
        case '\r': out.append("\\r"); break;
        case '\t': out.append("\\t"); break;
        default:   out.push_back(c); break;
        }
    }
    out.push_back('"');
    return out;
}

keel::String formatF64Literal(keel::f64 v)
{
    if (keel::is_nan(v)) return keel::String::from("rt::kNaN");
    if (keel::is_inf(v)) return v < 0.0 ? keel::String::from("(-rt::kInf)") : keel::String::from("rt::kInf");
    keel::String s = keel::format("{:.17g}", v);
    bool hasDotOrExp = false;
    for (keel::usize i = 0u; i < s.size(); ++i) {
        if (s[i] == '.' || s[i] == 'e' || s[i] == 'E') { hasDotOrExp = true; break; }
    }
    if (!hasDotOrExp) s.append(".0");
    return s;
}

keel::String formatF32Literal(keel::f32 v)
{
    if (keel::is_nan(v)) return keel::String::from("keel::as<keel::f32>(rt::kNaN)");
    if (keel::is_inf(v)) return v < 0.0f ? keel::String::from("keel::as<keel::f32>(-rt::kInf)") : keel::String::from("keel::as<keel::f32>(rt::kInf)");
    keel::String s = keel::format("{:.9g}", keel::as<keel::f64>(v));
    bool hasDotOrExp = false;
    for (keel::usize i = 0u; i < s.size(); ++i) {
        if (s[i] == '.' || s[i] == 'e' || s[i] == 'E') { hasDotOrExp = true; break; }
    }
    if (!hasDotOrExp) s.append(".0");
    s.push_back('f');
    return s;
}

keel::String scalarTypeName(ValueType vt)
{
    switch (vt) {
    case ValueType::DOUBLE:         return keel::String::from("keel::f64");
    case ValueType::SINGLE:         return keel::String::from("keel::f32");
    case ValueType::LOGICAL:        return keel::String::from("bool");
    case ValueType::INT8:           return keel::String::from("keel::i8");
    case ValueType::INT16:          return keel::String::from("keel::i16");
    case ValueType::INT32:          return keel::String::from("keel::i32");
    case ValueType::INT64:          return keel::String::from("keel::i64");
    case ValueType::UINT8:          return keel::String::from("keel::u8");
    case ValueType::UINT16:         return keel::String::from("keel::u16");
    case ValueType::UINT32:         return keel::String::from("keel::u32");
    case ValueType::UINT64:         return keel::String::from("keel::u64");
    case ValueType::COMPLEX:        return keel::String::from("rt::c128");
    case ValueType::COMPLEX_SINGLE: return keel::String::from("rt::c64");
    case ValueType::CHAR:           return keel::String::from("char");
    default:                        return keel::String::from("keel::f64");
    }
}

keel::String unboxFuncForScalar(ValueType vt)
{
    switch (vt) {
    case ValueType::DOUBLE:         return keel::String::from("rt::unboxF64");
    case ValueType::SINGLE:         return keel::String::from("rt::unboxF32");
    case ValueType::LOGICAL:        return keel::String::from("rt::unboxBool");
    case ValueType::INT8:           return keel::String::from("rt::unboxI8");
    case ValueType::INT16:          return keel::String::from("rt::unboxI16");
    case ValueType::INT32:          return keel::String::from("rt::unboxI32");
    case ValueType::INT64:          return keel::String::from("rt::unboxI64");
    case ValueType::UINT8:          return keel::String::from("rt::unboxU8");
    case ValueType::UINT16:         return keel::String::from("rt::unboxU16");
    case ValueType::UINT32:         return keel::String::from("rt::unboxU32");
    case ValueType::UINT64:         return keel::String::from("rt::unboxU64");
    case ValueType::COMPLEX:        return keel::String::from("rt::unboxC128");
    case ValueType::COMPLEX_SINGLE: return keel::String::from("rt::unboxC64");
    default:                        return keel::String::from("rt::unboxF64");
    }
}

keel::String defaultInitForType(const IrType &t, const IrModule &mod)
{
    switch (t.rep) {
    case IrRepKind::Scalar:
        if (t.elemType == ValueType::DOUBLE) return keel::String::from("0.0");
        if (t.elemType == ValueType::SINGLE) return keel::String::from("0.0f");
        if (t.elemType == ValueType::LOGICAL) return keel::String::from("false");
        return keel::format("{}{{}}", scalarTypeName(t.elemType));
    case IrRepKind::ClassHandle: {
        for (const auto &cd : mod.classes) {
            if (cd.classId == t.classId)
                return keel::format("keel::make_arc<{}>()", cd.cppName);
        }
        return keel::String::from("{}");
    }
    default:
        return keel::String::from("{}");
    }
}

namespace {

keel::StringRef binOpHelper(keel::StringRef op) noexcept
{
    if (op == "+")  return "rt::add";
    if (op == "-")  return "rt::sub";
    if (op == "*")  return "rt::matMul";
    if (op == ".*") return "rt::ewMul";
    if (op == "/")  return "rt::mrdiv";
    if (op == "./") return "rt::ewDiv";
    if (op == "\\") return "rt::mldiv";
    if (op == ".\\") return "rt::ewLdiv";
    if (op == "^")  return "rt::mpow";
    if (op == ".^") return "rt::ewPow";
    if (op == "==") return "rt::cmpEq";
    if (op == "~=" || op == "!=") return "rt::cmpNe";
    if (op == "<")  return "rt::cmpLt";
    if (op == ">")  return "rt::cmpGt";
    if (op == "<=") return "rt::cmpLe";
    if (op == ">=") return "rt::cmpGe";
    if (op == "&")  return "rt::ewAnd";
    if (op == "|")  return "rt::ewOr";
    return "rt::add";
}

keel::String emitMatrixLit(const IrExpr &ex, EmitCtx &ctx)
{
    if (ex.grid.empty())
        return keel::String::from("rt::Tensor<keel::f64>()");
    const keel::String elemCpp = scalarTypeName(ex.type.elemType);
    const keel::usize nRows = ex.grid.size();
    const keel::usize nCols = ex.grid[0u].size();

    bool rectScalars = (nCols > 0u);
    for (const auto &row : ex.grid) {
        if (row.size() != nCols) { rectScalars = false; break; }
        for (const auto &el : row) {
            if (!el || !el->type.isScalar()) { rectScalars = false; break; }
        }
        if (!rectScalars) break;
    }
    if (rectScalars) {
        const keel::String arr = ctx.freshTmp("_mat");
        keel::String items;
        for (keel::usize r = 0u; r < nRows; ++r) {
            for (keel::usize c = 0u; c < nCols; ++c) {
                if (r > 0u || c > 0u) items.append(", ");
                keel::format_into(items, "keel::as<{}>({})", elemCpp, emitExpr(*ex.grid[r][c], ctx));
            }
        }
        const keel::usize total = nRows * nCols;
        return keel::format("([&]() {{ const {} {}[{}] = {{{}}}; return rt::Tensor<{}>::fromRowMajor({}u, {}u, keel::ArrayRef<{}>({}, {}u)); }}())",
                            elemCpp, arr, total, items, elemCpp, nRows, nCols, elemCpp, arr, total);
    }

    const keel::String rowsArr = ctx.freshTmp("_rows");
    keel::String rowExprs;
    for (keel::usize r = 0u; r < nRows; ++r) {
        if (r > 0u) rowExprs.append(", ");
        const keel::String colsArr = ctx.freshTmp("_cols");
        keel::String colItems;
        for (keel::usize c = 0u; c < ex.grid[r].size(); ++c) {
            if (c > 0u) colItems.append(", ");
            keel::format_into(colItems, "rt::toTensor(rt::castVal<{}>({}))",
                              elemCpp, emitExpr(*ex.grid[r][c], ctx));
        }
        keel::format_into(rowExprs,
                          "([&]() {{ const rt::Tensor<{}> {}[] = {{{}}}; return rt::horzcat(keel::ArrayRef<rt::Tensor<{}>>({}, {}u)); }}())",
                          elemCpp, colsArr, colItems, elemCpp, colsArr, ex.grid[r].size());
    }
    if (nRows == 1u) return rowExprs;
    return keel::format("([&]() {{ const rt::Tensor<{}> {}[] = {{{}}}; return rt::vertcat(keel::ArrayRef<rt::Tensor<{}>>({}, {}u)); }}())",
                        elemCpp, rowsArr, rowExprs, elemCpp, rowsArr, nRows);
}

keel::String emitBoxedExpr(const IrExpr &inner, EmitCtx &ctx)
{
    keel::String v = emitExpr(inner, ctx);
    if (inner.type.isTensor()) return keel::format("rt::boxTensor({})", v);
    if (inner.type.isDynamic()) return v;
    return keel::format("rt::box({})", v);
}

keel::String emitUnboxedExpr(const IrExpr &ex, EmitCtx &ctx)
{
    keel::String inner = emitExpr(*ex.args[0u], ctx);
    if (ex.type.isTensor())
        return keel::format("rt::unboxTensor<{}>({})", scalarTypeName(ex.type.elemType), inner);
    if (ex.type.isString())
        return keel::format("rt::unboxString({})", inner);
    if (ex.type.isScalar())
        return keel::format("{}({})", unboxFuncForScalar(ex.type.elemType), inner);
    return inner;
}

keel::String emitIndexRead(const IrExpr &ex, EmitCtx &ctx)
{
    if (ex.args.empty() || !ex.args[0u])
        return keel::String::from("rt::Dyn()");
    const keel::String base = emitExpr(*ex.args[0u], ctx);
    const keel::String savedBase = ctx.activeIndexBase.clone();
    const keel::usize  savedDim  = ctx.activeIndexDim;
    const bool         savedLin  = ctx.activeIndexLinear;
    ctx.activeIndexBase   = base.clone();
    ctx.activeIndexLinear = (ex.args.size() == 2u);

    keel::String out;
    if (ex.indexForm == IndexForm::LinearScalar && ex.args.size() == 2u) {
        ctx.activeIndexDim = 0u;
        const keel::String s0 = emitExpr(*ex.args[1u], ctx);
        out = ex.args[0u]->type.isScalar()
                  ? keel::format("rt::toTensor({}).at1(keel::as<keel::f64>({}))", base, s0)
                  : keel::format("{}.at1(keel::as<keel::f64>({}))", base, s0);
    } else if (ex.indexForm == IndexForm::Subscript2D && ex.args.size() == 3u) {
        ctx.activeIndexDim = 0u;
        const keel::String r0 = emitExpr(*ex.args[1u], ctx);
        ctx.activeIndexDim = 1u;
        const keel::String c0 = emitExpr(*ex.args[2u], ctx);
        out = keel::format("{}.at2(keel::as<keel::f64>({}), keel::as<keel::f64>({}))", base, r0, c0);
    } else if (ex.type.isTensor() && !ex.args[0u]->type.isDynamic()
               && ex.args.size() == 2u && ex.args[1u] && !ex.args[1u]->type.isDynamic()) {
        ctx.activeIndexDim = 0u;
        if (ex.args[1u]->kind == IrExprKind::StringLit && ex.args[1u]->strVal == ":") {
            out = keel::format("rt::sliceAllCol({})", base);
        } else {
            out = keel::format("rt::slice1({}, {})", base, emitExpr(*ex.args[1u], ctx));
        }
    } else if (ex.type.isTensor() && !ex.args[0u]->type.isDynamic()
               && ex.args.size() == 3u && ex.args[1u] && ex.args[2u]
               && !ex.args[1u]->type.isDynamic() && !ex.args[2u]->type.isDynamic()) {
        auto emitSub = [&](const IrExpr &s, keel::usize d) {
            ctx.activeIndexDim = d;
            if (s.kind == IrExprKind::StringLit && s.strVal == ":")
                return keel::String::from("rt::AllTag{}");
            return emitExpr(s, ctx);
        };
        const keel::String s0 = emitSub(*ex.args[1u], 0u);
        const keel::String s1 = emitSub(*ex.args[2u], 1u);
        out = keel::format("rt::slice2({}, {}, {})", base, s0, s1);
    } else {
        const keel::String bTmp = ctx.freshTmp("_b");
        const keel::String arr = ctx.freshTmp("_subs");
        const keel::String bBase = ex.args[0u]->type.isTensor()
                                       ? keel::format("rt::boxTensor({})", base)
                                       : (ex.args[0u]->type.isDynamic() ? base.clone() : keel::format("rt::box({})", base));
        ctx.activeIndexBase = bTmp.clone();
        keel::String items;
        for (keel::usize i = 1u; i < ex.args.size(); ++i) {
            if (i > 1u) items.append(", ");
            ctx.activeIndexDim = i - 1u;
            items.append(emitBoxedExpr(*ex.args[i], ctx).as_ref());
        }
        const keel::StringRef callFn = ctx.mod.requiresSdk ? keel::StringRef("sdk.indexOrCall")
                                                           : keel::StringRef("rt::indexGet");
        out = keel::format("([&]() {{ auto {} = {}; const rt::Dyn {}[] = {{{}}}; return {}({}, keel::ArrayRef<rt::Dyn>({}, {}u)); }}())",
                           bTmp, bBase, arr, items, callFn, bTmp, arr, ex.args.size() - 1u);
    }

    ctx.activeIndexBase   = savedBase.clone();
    ctx.activeIndexDim    = savedDim;
    ctx.activeIndexLinear = savedLin;
    return out;
}

} // namespace

keel::String emitExpr(const IrExpr &ex, EmitCtx &ctx)
{
    switch (ex.kind) {
    case IrExprKind::NumberLit:
        return formatF64Literal(ex.f64Val);
    case IrExprKind::IntLit:
        return keel::format("keel::as<{}>({}ULL)", scalarTypeName(ex.type.elemType), ex.bitsVal);
    case IrExprKind::BoolLit:
        return keel::String::from(ex.boolVal ? "true" : "false");
    case IrExprKind::ImagLit:
        return keel::format("rt::c128(0.0, {})", formatF64Literal(ex.f64Val));
    case IrExprKind::StringLit: {
        const keel::String lit = escapeCppString(ex.strVal);
        if (ex.type.isString()) return keel::format("keel::String::from({})", lit);
        return keel::format("rt::charRow({})", lit);
    }
    case IrExprKind::VarRef:
        return ex.strVal.clone();
    case IrExprKind::RawPtrRead:
        return keel::format("{}[{}]", ex.strVal, emitExpr(*ex.args[0u], ctx));
    case IrExprKind::EndVal:
        if (ctx.activeIndexBase.empty()) return keel::String::from("1.0");
        return keel::format("rt::endExtent({}, {}u, {})",
                            ctx.activeIndexBase, ctx.activeIndexDim,
                            ctx.activeIndexLinear ? "true" : "false");

    case IrExprKind::UnaryOp: {
        const keel::String arg = ex.args.empty() ? keel::String::from("0.0") : emitExpr(*ex.args[0u], ctx);
        if (ex.strVal == "-")   return keel::format("rt::unaryMinus({})", arg);
        if (ex.strVal == "+")   return keel::format("rt::unaryPlus({})", arg);
        if (ex.strVal == "~" || ex.strVal == "!") return keel::format("rt::unaryNot({})", arg);
        if (ex.strVal == "'")   return keel::format("rt::ctranspose({})", arg);
        if (ex.strVal == ".'")  return keel::format("rt::transpose({})", arg);
        return keel::format("rt::unaryPlus({})", arg);
    }
    case IrExprKind::BinaryOp: {
        if (ex.args.size() != 2u) return keel::String::from("0.0");
        const keel::String a = emitExpr(*ex.args[0u], ctx);
        const keel::String b = emitExpr(*ex.args[1u], ctx);
        if (ex.strVal == "&&")
            return keel::format("(rt::condTruthy({}) && rt::condTruthy({}))", a, b);
        if (ex.strVal == "||")
            return keel::format("(rt::condTruthy({}) || rt::condTruthy({}))", a, b);
        return keel::format("{}({}, {})", binOpHelper(ex.strVal), a, b);
    }
    case IrExprKind::Colon:
        if (ex.args.size() == 2u)
            return keel::format("rt::colon({}, {})",
                                emitAsF64(*ex.args[0u], ctx), emitAsF64(*ex.args[1u], ctx));
        if (ex.args.size() == 3u)
            return keel::format("rt::colonStep({}, {}, {})",
                                emitAsF64(*ex.args[0u], ctx), emitAsF64(*ex.args[1u], ctx),
                                emitAsF64(*ex.args[2u], ctx));
        return keel::String::from("rt::Tensor<keel::f64>()");

    case IrExprKind::MatrixLit:
        return emitMatrixLit(ex, ctx);

    case IrExprKind::CellLit: {
        const keel::String tmp = ctx.freshTmp("_cell");
        const keel::usize rows = ex.grid.size();
        const keel::usize cols = rows > 0u ? ex.grid[0u].size() : 0u;
        keel::String body = keel::format("([&]() {{ auto {} = rt::makeCell({}u, {}u); ", tmp, rows, cols);
        for (keel::usize r = 0u; r < rows; ++r) {
            for (keel::usize c = 0u; c < ex.grid[r].size(); ++c) {
                keel::format_into(body, "rt::cellSet2({}, {}, {}, {}); ",
                                  tmp, formatF64Literal(keel::as<keel::f64>(r + 1u)),
                                  formatF64Literal(keel::as<keel::f64>(c + 1u)),
                                  emitBoxedExpr(*ex.grid[r][c], ctx));
            }
        }
        keel::format_into(body, "return {}; }}())", tmp);
        return body;
    }
    case IrExprKind::IndexRead:
        return emitIndexRead(ex, ctx);

    case IrExprKind::CellRead: {
        if (ex.args.size() == 2u)
            return keel::format("rt::cellGet1({}, keel::as<keel::f64>(rt::unboxF64({})))",
                                emitExpr(*ex.args[0u], ctx), emitBoxedExpr(*ex.args[1u], ctx));
        if (ex.args.size() >= 3u)
            return keel::format("rt::cellGet2({}, keel::as<keel::f64>(rt::unboxF64({})), keel::as<keel::f64>(rt::unboxF64({})))",
                                emitExpr(*ex.args[0u], ctx), emitBoxedExpr(*ex.args[1u], ctx),
                                emitBoxedExpr(*ex.args[2u], ctx));
        return keel::String::from("rt::Dyn()");
    }
    case IrExprKind::FieldRead: {
        if (ex.args.empty()) return keel::String::from("rt::Dyn()");
        const keel::String base = emitExpr(*ex.args[0u], ctx);
        if (ex.args[0u]->type.rep == IrRepKind::ClassHandle)
            return keel::format("{}->{}", base, sanitizeCppIdent(ex.strVal));
        if (ex.args[0u]->type.isStruct() || ex.args[0u]->type.rep == IrRepKind::ClassValue)
            return keel::format("{}.{}", base, sanitizeCppIdent(ex.strVal));
        const keel::StringRef fn = ex.boolVal
                                       ? keel::StringRef("rt::getFieldForAssign")
                                       : (ctx.mod.requiresSdk ? keel::StringRef("sdk.getField")
                                                              : keel::StringRef("rt::getField"));
        return keel::format("{}({}, {})", fn, base, escapeCppString(ex.strVal));
    }
    case IrExprKind::DynFieldRead: {
        if (ex.args.size() < 2u) return keel::String::from("rt::Dyn()");
        return keel::format("{}({}, {})",
                            ex.boolVal ? keel::StringRef("rt::getDynFieldForAssign")
                                       : keel::StringRef("rt::getDynField"),
                            emitExpr(*ex.args[0u], ctx), emitExpr(*ex.args[1u], ctx));
    }
    case IrExprKind::BuiltinCall:
        return emitBuiltinExpr(ex, ctx);

    case IrExprKind::MethodCall:
        if (ex.boolVal)
            return emitDynFieldCallOrIndex(ex, ctx, /*voidCall=*/false);
        [[fallthrough]];
    case IrExprKind::UserCall: {
        keel::String call = emitRawUserOrMethodCall(ex, ctx);
        const IrFunction *callee = ctx.findFuncByCppName(ex.strVal);
        if (callee && callee->returns.size() > 1u)
            call.append(".out0");
        return call;
    }
    case IrExprKind::ClassCtor: {
        if (!ex.strVal.empty())
            return emitRawUserOrMethodCall(ex, ctx);
        keel::String cppCls;
        for (const auto &cd : ctx.mod.classes) {
            if (cd.classId == ex.type.classId) {
                cppCls = cd.cppName.clone();
                break;
            }
        }
        if (cppCls.empty()) return keel::String::from("rt::Dyn()");
        if (ex.type.rep == IrRepKind::ClassHandle)
            return keel::format("keel::make_arc<{}>()", cppCls);
        return keel::format("{}{{}}", cppCls);
    }

    case IrExprKind::SdkCall: {
        if (ex.args.empty())
            return keel::format("sdk.call({}, keel::ArrayRef<rt::Dyn>{{}})", escapeCppString(ex.strVal));
        const keel::String arr = ctx.freshTmp("_args");
        keel::String items;
        for (keel::usize i = 0u; i < ex.args.size(); ++i) {
            if (i > 0u) items.append(", ");
            items.append(emitExpr(*ex.args[i], ctx).as_ref());
        }
        return keel::format("([&]() {{ const rt::Dyn {}[] = {{{}}}; return sdk.call({}, keel::ArrayRef<rt::Dyn>({}, {}u)); }}())",
                            arr, items, escapeCppString(ex.strVal), arr, ex.args.size());
    }
    case IrExprKind::SdkEval:
        if (ex.args.empty())
            return keel::format("sdk.eval({})", escapeCppString(ex.strVal));
        {
            keel::String body = keel::String::from("([&]() { ");
            for (keel::usize i = 0u; i + 1u < ex.args.size(); i += 2u) {
                keel::format_into(body, "sdk.setVar({}, {}); ",
                                  escapeCppString(ex.args[i]->strVal),
                                  emitExpr(*ex.args[i + 1u], ctx));
            }
            keel::format_into(body, "return sdk.eval({}); }}())", escapeCppString(ex.strVal));
            return body;
        }
    case IrExprKind::Box:
        return ex.args.empty() ? keel::String::from("rt::Dyn()") : emitBoxedExpr(*ex.args[0u], ctx);
    case IrExprKind::Unbox:
        return ex.args.empty() ? defaultInitForType(ex.type, ctx.mod) : emitUnboxedExpr(ex, ctx);
    }
    return keel::String::from("rt::Dyn()");
}

keel::String emitAsF64(const IrExpr &ex, EmitCtx &ctx)
{
    if (ex.type.isDynamic())
        return keel::format("rt::unboxF64({})", emitExpr(ex, ctx));
    return keel::format("keel::as<keel::f64>({})", emitExpr(ex, ctx));
}

keel::String emitRawUserOrMethodCall(const IrExpr &ex, EmitCtx &ctx)
{
    keel::String argsStr = ctx.sdkArgPrefix();
    for (keel::usize i = 0u; i < ex.args.size(); ++i) {
        if (!argsStr.empty()) argsStr.append(", ");
        argsStr.append(emitExpr(*ex.args[i], ctx).as_ref());
    }
    return keel::format("{}({})", ex.strVal, argsStr);
}

keel::String emitDynFieldCallOrIndex(const IrExpr &ex, EmitCtx &ctx, bool voidCall)
{
    if (ex.args.empty() || !ex.args[0u])
        return keel::String::from("rt::Dyn()");
    const keel::String tTmp = ctx.freshTmp("_t");
    const keel::String bTmp = ctx.freshTmp("_b");
    const keel::String mArr = ctx.freshTmp("_margs");
    const keel::String sArr = ctx.freshTmp("_subs");
    const keel::String baseStr = emitExpr(*ex.args[0u], ctx);
    const keel::usize  nSubs = ex.args.size() - 1u;

    if (nSubs == 0u) {
        return keel::format(
            "([&]() {{ auto {} = {}; if ({}.isObject()) return sdk.fieldCallOrIndex({}, {}, keel::ArrayRef<rt::Dyn>{{}}, {}); return sdk.getField({}, {}); }}())",
            tTmp, baseStr, tTmp, tTmp, escapeCppString(ex.strVal),
            voidCall ? "true" : "false", tTmp, escapeCppString(ex.strVal));
    }

    const keel::String savedBase = ctx.activeIndexBase.clone();
    const keel::usize  savedDim  = ctx.activeIndexDim;
    const bool         savedLin  = ctx.activeIndexLinear;

    keel::String objArgs;
    ctx.activeIndexBase   = tTmp.clone();
    ctx.activeIndexLinear = (nSubs == 1u);
    for (keel::usize i = 0u; i < nSubs; ++i) {
        if (i > 0u) objArgs.append(", ");
        ctx.activeIndexDim = i;
        objArgs.append(emitExpr(*ex.args[1u + i], ctx).as_ref());
    }

    keel::String structSubs;
    ctx.activeIndexBase   = bTmp.clone();
    ctx.activeIndexLinear = (nSubs == 1u);
    for (keel::usize i = 0u; i < nSubs; ++i) {
        if (i > 0u) structSubs.append(", ");
        ctx.activeIndexDim = i;
        structSubs.append(emitExpr(*ex.args[1u + i], ctx).as_ref());
    }

    ctx.activeIndexBase   = savedBase.clone();
    ctx.activeIndexDim    = savedDim;
    ctx.activeIndexLinear = savedLin;

    return keel::format(
        "([&]() {{ auto {} = {}; if ({}.isObject()) {{ const rt::Dyn {}[] = {{{}}}; return sdk.fieldCallOrIndex({}, {}, keel::ArrayRef<rt::Dyn>({}, {}u), {}); }} auto {} = sdk.getField({}, {}); const rt::Dyn {}[] = {{{}}}; return sdk.indexOrCall({}, keel::ArrayRef<rt::Dyn>({}, {}u)); }}())",
        tTmp, baseStr, tTmp, mArr, objArgs, tTmp, escapeCppString(ex.strVal), mArr, nSubs,
        voidCall ? "true" : "false",
        bTmp, tTmp, escapeCppString(ex.strVal), sArr, structSubs, bTmp, sArr, nSubs);
}

} // namespace numkit::codegen::emit_detail
