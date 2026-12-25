// codegen/src/ir/ir_types.cpp — type lowering, C++ naming, and IR helpers.

#include "ir_internal.hpp"

#include <keel/format.h>

namespace numkit::codegen {

namespace {

bool isAsciiAlpha(char c) noexcept
{
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool isAsciiDigit(char c) noexcept
{
    return c >= '0' && c <= '9';
}

bool isReservedCppIdent(keel::StringRef s) noexcept
{
    static constexpr keel::StringRef kReserved[] = {
        "int", "double", "float", "bool", "char", "void", "long", "short", "unsigned",
        "class", "struct", "union", "enum", "return", "for", "while", "do",
        "if", "else", "switch", "case", "default", "break", "continue", "goto",
        "try", "catch", "throw", "namespace", "using", "template", "typename",
        "auto", "const", "constexpr", "static", "extern", "inline", "virtual",
        "operator", "new", "delete", "this", "true", "false", "nullptr",
        "public", "private", "protected", "friend", "mutable", "volatile",
        "main", "rt", "sdk", "keel", "numkit", "std",
    };
    for (keel::StringRef r : kReserved) {
        if (s == r) return true;
    }
    return false;
}

keel::StringRef repKindName(IrRepKind rep) noexcept
{
    switch (rep) {
    case IrRepKind::Void:        return "void";
    case IrRepKind::Scalar:      return "scalar";
    case IrRepKind::String:      return "string";
    case IrRepKind::Tensor:      return "tensor";
    case IrRepKind::Struct:      return "struct";
    case IrRepKind::ClassValue:  return "class_val";
    case IrRepKind::ClassHandle: return "class_handle";
    case IrRepKind::Dynamic:     return "dynamic";
    }
    return "dynamic";
}

keel::StringRef modeName(LowerMode m) noexcept
{
    switch (m) {
    case LowerMode::PureKeel:      return "PureKeel";
    case LowerMode::SdkExecutable: return "SdkExecutable";
    case LowerMode::Plugin:        return "Plugin";
    case LowerMode::JitKernel:     return "JitKernel";
    }
    return "SdkExecutable";
}

bool isCastableScalar(const IrType &t) noexcept
{
    if (!t.isScalar()) return false;
    switch (t.elemType) {
    case ValueType::DOUBLE:
    case ValueType::SINGLE:
    case ValueType::LOGICAL:
    case ValueType::INT8:
    case ValueType::INT16:
    case ValueType::INT32:
    case ValueType::INT64:
    case ValueType::UINT8:
    case ValueType::UINT16:
    case ValueType::UINT32:
    case ValueType::UINT64:
    case ValueType::CHAR:
        return true;
    default:
        return false;
    }
}

void countStmtNodes(const IrStmt *st, keel::usize &stmtCount, keel::usize &exprCount);

void countExprNodes(const IrExpr *ex, keel::usize &exprCount)
{
    if (!ex) return;
    ++exprCount;
    for (const auto &a : ex->args) countExprNodes(a.get(), exprCount);
    for (const auto &row : ex->grid) {
        for (const auto &el : row) countExprNodes(el.get(), exprCount);
    }
}

void countStmtNodes(const IrStmt *st, keel::usize &stmtCount, keel::usize &exprCount)
{
    if (!st) return;
    ++stmtCount;
    countExprNodes(st->expr.get(), exprCount);
    countExprNodes(st->stepExpr.get(), exprCount);
    countExprNodes(st->stopExpr.get(), exprCount);
    countExprNodes(st->rhs.get(), exprCount);
    for (const auto &s : st->subs) countExprNodes(s.get(), exprCount);
    for (const auto &lv : st->multiLhs) {
        for (const auto &s : lv.subs) countExprNodes(s.get(), exprCount);
    }
    for (const auto &c : st->stmts) countStmtNodes(c.get(), stmtCount, exprCount);
    for (const auto &br : st->branches) {
        countExprNodes(br.cond.get(), exprCount);
        countStmtNodes(br.body.get(), stmtCount, exprCount);
    }
    countStmtNodes(st->elseBody.get(), stmtCount, exprCount);
}

} // namespace

keel::String sanitizeCppIdent(keel::StringRef raw)
{
    if (raw.empty()) return keel::String::from("numkit_unnamed");
    keel::String out;
    out.reserve(raw.size() + 4u);
    for (keel::usize i = 0u; i < raw.size(); ++i) {
        const char c = raw[i];
        if (isAsciiAlpha(c) || isAsciiDigit(c) || c == '_') out.push_back(c);
        else out.push_back('_');
    }
    if (out.empty()) return keel::String::from("numkit_unnamed");
    if (isAsciiDigit(out[0u]) || isReservedCppIdent(out.as_ref()))
        return keel::format("numkit_{}", out);
    return out;
}

namespace ir_detail {

keel::String elemCppName(ValueType vt)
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
    case ValueType::STRING:         return keel::String::from("keel::String");
    default:                        return keel::String::from("rt::Dyn");
    }
}

keel::String typeSpecKey(const InferredType &t)
{
    if (!t.isConcrete()) return keel::String::from("dyn");
    if (t.isObject()) return keel::format("obj{}", t.classId);
    if (t.isStruct()) {
        if (!t.structLayout) return keel::String::from("st_empty");
        keel::String k = keel::String::from("st{");
        for (keel::usize i = 0u; i < t.structLayout->fields.size(); ++i) {
            if (i > 0u) k.push_back(',');
            keel::format_into(k, "{}:{}",
                              t.structLayout->fields[i].first,
                              typeSpecKey(t.structLayout->fields[i].second));
        }
        k.push_back('}');
        return k;
    }
    const keel::String dt = keel::String::from(t.str());
    return sanitizeCppIdent(dt.as_ref());
}

keel::StringRef opToFuncName(keel::StringRef op, bool unary) noexcept
{
    if (unary) {
        if (op == "-")  return "uminus";
        if (op == "+")  return "uplus";
        if (op == "~" || op == "!") return "not";
        if (op == "'")  return "ctranspose";
        if (op == ".'") return "transpose";
        return {};
    }
    if (op == "+")  return "plus";
    if (op == "-")  return "minus";
    if (op == "*")  return "mtimes";
    if (op == ".*") return "times";
    if (op == "/")  return "mrdivide";
    if (op == "./") return "rdivide";
    if (op == "\\") return "mldivide";
    if (op == ".\\") return "ldivide";
    if (op == "^")  return "mpower";
    if (op == ".^") return "power";
    if (op == "==") return "eq";
    if (op == "~=" || op == "!=") return "ne";
    if (op == "<")  return "lt";
    if (op == ">")  return "gt";
    if (op == "<=") return "le";
    if (op == ">=") return "ge";
    if (op == "&")  return "and";
    if (op == "|")  return "or";
    return {};
}

bool isPureNativeBuiltin(keel::StringRef name, keel::ArrayRef<IrExprPtr> args) noexcept
{
    for (const auto &a : args) {
        if (!a || a->type.isDynamic()) return false;
    }
    static constexpr keel::StringRef kNative[] = {
        "zeros", "ones", "eye", "linspace", "logspace",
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
        "transpose", "ctranspose", "reshape", "repmat",
        "double", "single", "logical",
        "int8", "int16", "int32", "int64",
        "uint8", "uint16", "uint32", "uint64",
        "disp", "error",
    };
    for (keel::StringRef n : kNative) {
        if (name == n) return true;
    }
    return false;
}

IrExprPtr makeExpr(IrExprKind kind, IrType type, keel::i32 line)
{
    auto e = keel::make_unique<IrExpr>();
    e->kind = kind;
    e->type = keel::move(type);
    e->line = line;
    return e;
}

IrStmtPtr makeStmt(IrStmtKind kind, keel::i32 line)
{
    auto s = keel::make_unique<IrStmt>();
    s->kind = kind;
    s->line = line;
    return s;
}

IrExprPtr boxExpr(IrExprPtr expr, keel::i32 line)
{
    if (!expr || expr->type.isDynamic()) return expr;
    auto b = makeExpr(IrExprKind::Box, IrType::dynamicType(), line ? line : expr->line);
    b->args.push_back(keel::move(expr));
    return b;
}

IrExprPtr coerceExpr(IrExprPtr expr, const IrType &target, keel::i32 line)
{
    if (!expr) return nullptr;
    if (expr->type == target) return expr;
    if (expr->type.isTensor() && target.isTensor() && expr->type.elemType == target.elemType)
        return expr;
    if (target.isDynamic())
        return boxExpr(keel::move(expr), line);
    if (expr->type.isDynamic()) {
        auto u = makeExpr(IrExprKind::Unbox, target.clone(), line ? line : expr->line);
        u->args.push_back(keel::move(expr));
        return u;
    }
    if (isCastableScalar(expr->type) && isCastableScalar(target)) {
        auto c = makeExpr(IrExprKind::BuiltinCall, target.clone(), line ? line : expr->line);
        c->strVal = keel::String::from("cast_scalar");
        c->args.push_back(keel::move(expr));
        return c;
    }
    return expr;
}

} // namespace ir_detail

keel::String IrType::cppTypeName(keel::ArrayRef<IrStructDef> structs,
                                 keel::ArrayRef<IrClassDef> classes) const
{
    switch (rep) {
    case IrRepKind::Void:
        return keel::String::from("void");
    case IrRepKind::Scalar:
        return ir_detail::elemCppName(elemType);
    case IrRepKind::String:
        return keel::String::from("keel::String");
    case IrRepKind::Tensor:
        return keel::format("rt::Tensor<{}>", ir_detail::elemCppName(elemType));
    case IrRepKind::Struct:
        for (const auto &sd : structs) {
            if (sd.id == structId) return sd.cppName.clone();
        }
        return keel::String::from("rt::Dyn");
    case IrRepKind::ClassValue:
        for (const auto &cd : classes) {
            if (cd.classId == classId) return cd.cppName.clone();
        }
        return keel::String::from("rt::Dyn");
    case IrRepKind::ClassHandle:
        for (const auto &cd : classes) {
            if (cd.classId == classId) return keel::format("rt::Handle<{}>", cd.cppName);
        }
        return keel::String::from("rt::Dyn");
    case IrRepKind::Dynamic:
        return keel::String::from("rt::Dyn");
    }
    return keel::String::from("rt::Dyn");
}

IrType lowerInferredType(const InferredType &t, IrModule &mod, const ClassRegistry *classes)
{
    if (!t.isConcrete()) return IrType::dynamicType();
    if (t.isObject()) {
        if (!classes) return IrType::dynamicType();
        const ClassInfo *ci = classes->byId(t.classId);
        if (!ci) return IrType::dynamicType();
        bool found = false;
        for (const auto &cd : mod.classes) {
            if (cd.classId == t.classId) { found = true; break; }
        }
        if (!found) {
            IrClassDef def;
            def.classId  = ci->id;
            def.name     = ci->name.clone();
            def.cppName  = keel::format("NumkitClass_{}", sanitizeCppIdent(ci->name));
            def.isHandle = ci->isHandle;
            for (const auto &f : ci->fields) {
                def.fields.push_back(IrVar(f.name, sanitizeCppIdent(f.name),
                                           lowerInferredType(f.type, mod, classes)));
            }
            mod.classes.push_back(keel::move(def));
        }
        return IrType(ci->isHandle ? IrRepKind::ClassHandle : IrRepKind::ClassValue,
                      ValueType::OBJECT, Shape::scalar(), -1, ci->id);
    }
    if (t.isStruct()) {
        if (!t.structLayout || t.structLayout->fields.empty()
            || mod.mode == LowerMode::SdkExecutable)
            return IrType::dynamicType();
        keel::Array<IrVar> fields;
        fields.reserve(t.structLayout->fields.size());
        for (const auto &fp : t.structLayout->fields) {
            IrType ft = lowerInferredType(fp.second, mod, classes);
            if (ft.isDynamic())
                return IrType::dynamicType();
            fields.push_back(IrVar(fp.first, sanitizeCppIdent(fp.first), keel::move(ft)));
        }
        for (const auto &existing : mod.structs) {
            if (existing.fields.size() != fields.size()) continue;
            bool match = true;
            for (keel::usize k = 0u; k < fields.size(); ++k) {
                if (existing.fields[k].name != fields[k].name
                    || existing.fields[k].type != fields[k].type) {
                    match = false;
                    break;
                }
            }
            if (match)
                return IrType(IrRepKind::Struct, ValueType::STRUCT, Shape::scalar(), existing.id, -1);
        }
        const keel::i32 id = keel::as<keel::i32>(mod.structs.size());
        IrStructDef sd;
        sd.id      = id;
        sd.cppName = keel::format("NumkitStruct_{}", id);
        sd.fields  = keel::move(fields);
        mod.structs.push_back(keel::move(sd));
        return IrType(IrRepKind::Struct, ValueType::STRUCT, Shape::scalar(), id, -1);
    }
    if (t.dtype == ValueType::STRING && t.shape.isScalar())
        return IrType::stringType();
    if (t.dtype == ValueType::CELL || t.dtype == ValueType::FUNC_HANDLE
        || t.dtype == ValueType::EMPTY || t.dtype == ValueType::CSL
        || t.dtype == ValueType::NONE)
        return IrType::dynamicType();
    if (t.isUnboxableScalar())
        return IrType::scalar(t.dtype);
    return IrType::tensor(t.dtype, t.shape.clone());
}

keel::String IrModule::dumpSummary() const
{
    keel::String out;
    keel::format_into(out, "IrModule '{}' mode={} requiresSdk={} structs={} classes={} functions={}\n",
                      moduleName, modeName(mode), requiresSdk ? "true" : "false",
                      structs.size(), classes.size(), functions.size());
    for (const auto &fn : functions) {
        keel::usize stmts = 0u;
        keel::usize exprs = 0u;
        countStmtNodes(fn.body.get(), stmts, exprs);
        keel::format_into(out, "  fn {} (src='{}') sdk={} params={} returns={} locals={} stmts={} exprs={}\n",
                          fn.cppName, fn.sourceName, fn.usesSdk ? "true" : "false",
                          fn.params.size(), fn.returns.size(), fn.locals.size(), stmts, exprs);
        for (const auto &lv : fn.locals) {
            keel::format_into(out, "    local {}: {} ({})\n",
                              lv.cppName, repKindName(lv.type.rep),
                              lv.type.cppTypeName(structs.as_ref(), classes.as_ref()));
        }
    }
    for (const auto &r : sdkReasons) {
        keel::format_into(out, "  sdkReason: {}\n", r);
    }
    return out;
}

} // namespace numkit::codegen
