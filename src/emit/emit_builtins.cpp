// codegen/src/emit/emit_builtins.cpp — pure-keel builtin expression emission.

#include "emit_internal.hpp"

#include <keel/format.h>

namespace numkit::codegen::emit_detail {

namespace {

keel::String emitArgList(const IrExpr &ex, EmitCtx &ctx)
{
    keel::String s;
    for (keel::usize i = 0u; i < ex.args.size(); ++i) {
        if (i > 0u) s.append(", ");
        if (ex.args[i]) s.append(emitExpr(*ex.args[i], ctx).as_ref());
    }
    return s;
}

bool isDtypeName(keel::StringRef s, keel::String &outCpp)
{
    if (s == "double")  { outCpp = keel::String::from("keel::f64"); return true; }
    if (s == "single")  { outCpp = keel::String::from("keel::f32"); return true; }
    if (s == "logical") { outCpp = keel::String::from("bool"); return true; }
    if (s == "int8")    { outCpp = keel::String::from("keel::i8"); return true; }
    if (s == "int16")   { outCpp = keel::String::from("keel::i16"); return true; }
    if (s == "int32")   { outCpp = keel::String::from("keel::i32"); return true; }
    if (s == "int64")   { outCpp = keel::String::from("keel::i64"); return true; }
    if (s == "uint8")   { outCpp = keel::String::from("keel::u8"); return true; }
    if (s == "uint16")  { outCpp = keel::String::from("keel::u16"); return true; }
    if (s == "uint32")  { outCpp = keel::String::from("keel::u32"); return true; }
    if (s == "uint64")  { outCpp = keel::String::from("keel::u64"); return true; }
    return false;
}

keel::String emitAllocBuiltin(keel::StringRef baseFn, const IrExpr &ex, EmitCtx &ctx)
{
    keel::String elemCpp = keel::String::from("keel::f64");
    keel::usize dimCount = ex.args.size();
    if (dimCount >= 1u && ex.args[dimCount - 1u]
        && ex.args[dimCount - 1u]->kind == IrExprKind::StringLit) {
        keel::String parsed;
        if (isDtypeName(ex.args[dimCount - 1u]->strVal, parsed)) {
            elemCpp = keel::move(parsed);
            --dimCount;
        }
    }
    if (dimCount == 0u)
        return keel::format("rt::{}2<{}>(1.0, 1.0)", baseFn, elemCpp);
    if (dimCount == 1u) {
        const keel::String a0 = emitExpr(*ex.args[0u], ctx);
        if (ex.args[0u]->type.isTensor()) {
            const keel::String tmp = ctx.freshTmp("_sz");
            return keel::format("([&]() {{ auto {} = {}; return rt::{}2<{}>(keel::as<keel::f64>({}.at1(1.0)), keel::as<keel::f64>({}.at1(2.0))); }}())",
                                tmp, a0, baseFn, elemCpp, tmp, tmp);
        }
        return keel::format("rt::{}1<{}>(keel::as<keel::f64>({}))", baseFn, elemCpp, a0);
    }
    if (dimCount == 2u) {
        return keel::format("rt::{}2<{}>(keel::as<keel::f64>({}), keel::as<keel::f64>({}))",
                            baseFn, elemCpp,
                            emitExpr(*ex.args[0u], ctx),
                            emitExpr(*ex.args[1u], ctx));
    }
    keel::String arr = ctx.freshTmp("_dims");
    keel::String items;
    for (keel::usize i = 0u; i < dimCount; ++i) {
        if (i > 0u) items.append(", ");
        keel::format_into(items, "rt::toDim(keel::as<keel::f64>({}))", emitExpr(*ex.args[i], ctx));
    }
    return keel::format("([&]() {{ const keel::usize {}[] = {{{}}}; return rt::{}Nd<{}>(keel::ArrayRef<keel::usize>({}, {}u)); }}())",
                        arr, items, baseFn, elemCpp, arr, dimCount);
}

} // namespace

keel::String emitBuiltinExpr(const IrExpr &ex, EmitCtx &ctx)
{
    const keel::StringRef name = ex.strVal;

    if (name == "cast_scalar" && ex.args.size() == 1u)
        return keel::format("rt::castVal<{}>({})",
                            scalarTypeName(ex.type.elemType),
                            emitExpr(*ex.args[0u], ctx));

    if (name == "zeros")  return emitAllocBuiltin("zeros", ex, ctx);
    if (name == "uninit") return emitAllocBuiltin("uninit", ex, ctx);
    if (name == "ones")   return emitAllocBuiltin("ones", ex, ctx);
    if (name == "eye") {
        if (ex.args.size() == 1u)
            return keel::format("rt::eye1(keel::as<keel::f64>({}))", emitExpr(*ex.args[0u], ctx));
        if (ex.args.size() >= 2u)
            return keel::format("rt::eye2(keel::as<keel::f64>({}), keel::as<keel::f64>({}))",
                                emitExpr(*ex.args[0u], ctx), emitExpr(*ex.args[1u], ctx));
        return keel::String::from("rt::eye1(1.0)");
    }
    if (name == "linspace" || name == "logspace") {
        if (ex.args.size() == 2u)
            return keel::format("rt::{}(keel::as<keel::f64>({}), keel::as<keel::f64>({}))",
                                name, emitExpr(*ex.args[0u], ctx), emitExpr(*ex.args[1u], ctx));
        if (ex.args.size() >= 3u)
            return keel::format("rt::{}(keel::as<keel::f64>({}), keel::as<keel::f64>({}), rt::toDim(keel::as<keel::f64>({})))",
                                name, emitExpr(*ex.args[0u], ctx), emitExpr(*ex.args[1u], ctx),
                                emitExpr(*ex.args[2u], ctx));
    }

    if ((name == "sum" || name == "prod" || name == "mean"
         || name == "any" || name == "all" || name == "min" || name == "max")
        && ex.args.size() == 1u) {
        const keel::String a0 = emitExpr(*ex.args[0u], ctx);
        if (ex.type.isScalar())
            return keel::format("rt::fn_{}_all({})", name, a0);
        if (name == "min" || name == "max")
            return keel::format("rt::fn_{}_dim({})", name, a0);
        return keel::format("rt::fn_{}({})", name, a0);
    }

    if (name == "transpose")  return keel::format("rt::transpose({})", emitArgList(ex, ctx));
    if (name == "ctranspose") return keel::format("rt::ctranspose({})", emitArgList(ex, ctx));
    if (name == "disp")       return keel::format("rt::disp({})", emitArgList(ex, ctx));

    // Type cast builtins: double(x), single(x), logical(x), int32(x), ...
    keel::String castElem;
    if (isDtypeName(name, castElem) && ex.args.size() == 1u)
        return keel::format("rt::castVal<{}>({})", castElem, emitExpr(*ex.args[0u], ctx));

    // All remaining pure-keel builtins map 1:1 to rt::fn_<name>(...).
    static constexpr keel::StringRef kDirectFns[] = {
        "numel", "length", "size", "ndims",
        "isempty", "isscalar", "isrow", "iscolumn", "isvector",
        "isreal", "isnumeric", "islogical", "isnan", "isinf", "isfinite",
        "abs", "sqrt", "exp", "log", "log2", "log10",
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh",
        "floor", "ceil", "round", "fix", "mod", "rem", "sign",
        "real", "imag", "conj", "angle", "hypot",
        "max", "min", "sum", "prod", "mean", "dot", "norm", "any", "all",
        "find", "diff", "sort",
        "reshape", "repmat", "error",
    };
    for (keel::StringRef k : kDirectFns) {
        if (name == k)
            return keel::format("rt::fn_{}({})", name, emitArgList(ex, ctx));
    }

    return keel::format("rt::fn_{}({})", name, emitArgList(ex, ctx));
}

} // namespace numkit::codegen::emit_detail
