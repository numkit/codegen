// codegen/src/ir/ir_lower_expr.cpp — AST expression -> Typed Lowering IR.

#include "ir_internal.hpp"

#include <keel/format.h>
#include <keel/fs.h>

namespace numkit::codegen::ir_detail {

namespace {

IrExprPtr tryFoldMfilename(keel::StringRef modeArg, const FuncLoweringCtx &ctx, keel::i32 line)
{
    if (ctx.fn.sourceFilePath.empty() || ctx.fn.sourceFilePath == "<source>"
        || ctx.fn.sourceFilePath == "<jit>")
        return nullptr;
    keel::String val;
    if (modeArg == "class") {
        val = {};
    } else if (modeArg == "fullpath") {
        const keel::StringRef p = ctx.fn.sourceFilePath.as_ref();
        keel::usize slash = keel::kInvalidIndex;
        for (keel::usize i = p.size(); i > 0u; --i) {
            if (p[i - 1u] == '/' || p[i - 1u] == '\\') { slash = i - 1u; break; }
        }
        const keel::usize baseStart = (slash == keel::kInvalidIndex) ? 0u : slash + 1u;
        const keel::StringRef base = p.substr(baseStart);
        const keel::usize dot = base.rfind('.');
        val = (dot != keel::kInvalidIndex && dot > 0u)
                  ? keel::String::from(p.substr(0u, baseStart + dot))
                  : keel::String::from(p);
    } else if (modeArg.empty()) {
        const keel::StringRef base = keel::path_basename(ctx.fn.sourceFilePath);
        const keel::usize dot = base.rfind('.');
        val = (dot != keel::kInvalidIndex && dot > 0u)
                  ? keel::String::from(base.substr(0u, dot))
                  : keel::String::from(base);
    } else {
        return nullptr;
    }
    auto e = makeExpr(IrExprKind::StringLit,
                      IrType::tensor(ValueType::CHAR, Shape::dims(1u, val.size())),
                      line);
    e->strVal = keel::move(val);
    return e;
}

IrExprPtr lowerSdkCall(keel::StringRef name, keel::Array<IrExprPtr> rawArgs,
                       FuncLoweringCtx &ctx, keel::i32 line, keel::StringRef reason)
{
    ctx.ms.noteSdk(ctx.fn, line, reason);
    auto call = makeExpr(IrExprKind::SdkCall, IrType::dynamicType(), line);
    call->strVal = keel::String::from(name);
    call->args.reserve(rawArgs.size());
    for (auto &a : rawArgs)
        call->args.push_back(boxExpr(keel::move(a), line));
    return call;
}

IrExprPtr lowerIdentifier(const ASTNode &node, FuncLoweringCtx &ctx)
{
    const keel::StringRef name = node.strValue;
    if (const IrVar *var = ctx.vars.get(name)) {
        auto e = makeExpr(IrExprKind::VarRef, var->type.clone(), node.line);
        e->strVal = var->cppName.clone();
        return e;
    }
    if (name == "true" || name == "false") {
        auto e = makeExpr(IrExprKind::BoolLit, IrType::scalar(ValueType::LOGICAL), node.line);
        e->boolVal = (name == "true");
        return e;
    }
    if (name == "mfilename" && !ctx.ms.project.functions.has(name)) {
        if (auto folded = tryFoldMfilename("", ctx, node.line)) return folded;
    }
    if (name == "nargin" && !ctx.ms.project.functions.has(name)) {
        const AbstractValue av = ctx.env.get("nargin");
        if (av.constant.isKnown()) {
            auto e = makeExpr(IrExprKind::NumberLit, IrType::scalar(ValueType::DOUBLE), node.line);
            e->f64Val = av.constant.value;
            return e;
        }
    }
    if (!(ctx.ms.project.functions.has(name))) {
        if (name == "pi") {
            auto e = makeExpr(IrExprKind::NumberLit, IrType::scalar(ValueType::DOUBLE), node.line);
            e->f64Val = 3.14159265358979323846;
            return e;
        }
        if (name == "eps") {
            auto e = makeExpr(IrExprKind::NumberLit, IrType::scalar(ValueType::DOUBLE), node.line);
            e->f64Val = 2.2204460492503131e-16;
            return e;
        }
        if (name == "i" || name == "j") {
            auto e = makeExpr(IrExprKind::ImagLit, IrType::scalar(ValueType::COMPLEX), node.line);
            e->f64Val = 1.0;
            return e;
        }
        if (name == "inf" || name == "Inf" || name == "nan" || name == "NaN") {
            auto e = makeExpr(IrExprKind::VarRef, IrType::scalar(ValueType::DOUBLE), node.line);
            e->strVal = (name == "inf" || name == "Inf")
                            ? keel::String::from("rt_inf")
                            : keel::String::from("rt_nan");
            return e;
        }
    }
    if (const ASTNode *fnDef = ctx.ms.project.functions.find(name)) {
        if (fnDef->paramNames.empty()) {
            bool isVararg = false;
            for (const auto &rn : fnDef->returnNames) if (rn == "varargout") isVararg = true;
            if (!isVararg) {
                IrType irRet = fnDef->returnNames.empty()
                                   ? IrType::voidType()
                                   : lowerInferredType(ctx.ms.project.registry.apply(name, {}),
                                                       ctx.ms.mod, ctx.classesPtr());
                auto call = makeExpr(IrExprKind::UserCall, keel::move(irRet), node.line);
                call->strVal = ctx.ms.requestUserFunc(*fnDef, {});
                return call;
            }
        }
    }
    if (isPureNativeBuiltin(name, {})) {
        const InferredType rt = ctx.ms.project.registry.apply(name, {});
        if (rt.isConcrete()) {
            auto call = makeExpr(IrExprKind::BuiltinCall,
                                 lowerInferredType(rt, ctx.ms.mod, ctx.classesPtr()),
                                 node.line);
            call->strVal = keel::String::from(name);
            return call;
        }
    }
    return lowerSdkCall(name, {}, ctx, node.line,
                        keel::format("dynamic symbol or call '{}'", name));
}

IrExprPtr lowerIndexReadNode(IrExprPtr baseExpr, const AbstractValue &baseAv,
                             const ASTNode &expr, keel::usize firstSubIdx,
                             FuncLoweringCtx &ctx)
{
    keel::Array<AbstractValue> subAvs;
    keel::Array<IrExprPtr>     subIr;
    subAvs.reserve(expr.children.size() - firstSubIdx);
    subIr.reserve(expr.children.size() - firstSubIdx);
    for (keel::usize i = firstSubIdx; i < expr.children.size(); ++i) {
        if (!expr.children[i]) continue;
        subAvs.push_back(inferExpr(*expr.children[i], ctx.env,
                                   ctx.ms.project.registry, ctx.classesPtr()));
        subIr.push_back(lowerExpr(*expr.children[i], ctx, /*insideSubscript=*/true));
    }

    const AbstractValue resAv = inferExpr(expr, ctx.env,
                                          ctx.ms.project.registry, ctx.classesPtr());
    IrType resType = lowerInferredType(resAv.type, ctx.ms.mod, ctx.classesPtr());
    IndexPlan plan;
    if (!baseExpr->type.isDynamic()) {
        plan = planIndexRead(baseAv, subAvs.as_ref());
        if (plan.form == IndexForm::Runtime && subIr.size() > 2u) {
            ctx.ms.noteSdk(ctx.fn, expr.line, "multi-dimensional runtime indexing");
            resType = IrType::dynamicType();
        }
    } else {
        plan.form = IndexForm::Runtime;
        resType   = IrType::dynamicType();
        ctx.ms.noteSdk(ctx.fn, expr.line, "dynamic array indexing");
    }

    auto ir = makeExpr(IrExprKind::IndexRead, keel::move(resType), expr.line);
    ir->indexForm     = plan.form;
    ir->boundsChecked = plan.boundsChecked;
    ir->args.push_back(keel::move(baseExpr));
    for (auto &s : subIr) {
        if (ir->type.isDynamic()) ir->args.push_back(boxExpr(keel::move(s), expr.line));
        else ir->args.push_back(keel::move(s));
    }
    return ir;
}

IrExprPtr lowerCallNode(const ASTNode &expr, FuncLoweringCtx &ctx)
{
    if (expr.children.empty() || !expr.children[0])
        return lowerSdkCall("eval", {}, ctx, expr.line, "empty call node");

    const ASTNode &callee = *expr.children[0];
    if (callee.type == NodeType::IDENTIFIER) {
        const keel::StringRef name = callee.strValue;
        // 1. Variable in scope -> indexed read.
        if (const IrVar *var = ctx.vars.get(name)) {
            auto baseRef = makeExpr(IrExprKind::VarRef, var->type.clone(), expr.line);
            baseRef->strVal = var->cppName.clone();
            const AbstractValue baseAv = ctx.env.get(name);
            return lowerIndexReadNode(keel::move(baseRef), baseAv, expr, 1u, ctx);
        }

        // 1b. Compile-time mfilename() / mfilename('fullpath') / mfilename('class') folding.
        if (name == "mfilename" && !ctx.ms.project.functions.has(name)) {
            if (expr.children.size() == 1u) {
                if (auto folded = tryFoldMfilename("", ctx, expr.line)) return folded;
            } else if (expr.children.size() == 2u && expr.children[1u]
                       && (expr.children[1u]->type == NodeType::STRING_LITERAL
                           || expr.children[1u]->type == NodeType::DQSTRING_LITERAL)) {
                const keel::StringRef optRaw = expr.children[1u]->strValue.as_ref();
                const keel::StringRef opt = optRaw.equals_ignore_ascii_case("fullpath")
                                                ? keel::StringRef("fullpath")
                                                : (optRaw.equals_ignore_ascii_case("class")
                                                       ? keel::StringRef("class")
                                                       : keel::StringRef("?"));
                if (auto folded = tryFoldMfilename(opt, ctx, expr.line)) return folded;
            }
        }

        // Evaluate arguments once.
        keel::Array<IrExprPtr>     irArgs;
        keel::Array<ArgInfo>       argInfos;
        keel::Array<InferredType>  argTypes;
        irArgs.reserve(expr.children.size() - 1u);
        argInfos.reserve(expr.children.size() - 1u);
        argTypes.reserve(expr.children.size() - 1u);
        for (keel::usize i = 1u; i < expr.children.size(); ++i) {
            if (!expr.children[i]) continue;
            const AbstractValue av = inferExpr(*expr.children[i], ctx.env,
                                               ctx.ms.project.registry, ctx.classesPtr());
            argInfos.push_back(av.asArg());
            argTypes.push_back(av.type.clone());
            irArgs.push_back(lowerExpr(*expr.children[i], ctx));
        }

        // 2. Class constructor.
        if (const ClassInfo *ci = ctx.ms.project.classes.byName(name)) {
            const keel::i32 irIdx = ctx.ms.internClass(ci->id);
            keel::unused(irIdx);
            const IrRepKind rep = ci->isHandle ? IrRepKind::ClassHandle : IrRepKind::ClassValue;
            auto ctor = makeExpr(IrExprKind::ClassCtor,
                                 IrType(rep, ValueType::OBJECT, Shape::scalar(), -1, ci->id),
                                 expr.line);
            if (const ASTNode *ctorFn = ci->method(ci->name);
                ctorFn && argTypes.size() <= ctorFn->paramNames.size()) {
                ctor->strVal = ctx.ms.requestMethod(ci->id, ci->name, *ctorFn, argTypes.as_ref());
                for (keel::usize i = 0u; i < irArgs.size(); ++i) {
                    const IrType paramIr = lowerInferredType(argTypes[i], ctx.ms.mod, ctx.classesPtr());
                    ctor->args.push_back(coerceExpr(keel::move(irArgs[i]), paramIr, expr.line));
                }
            }
            return ctor;
        }

        // 3. Co-compiled user function.
        if (const ASTNode *fnDef = ctx.ms.project.functions.find(name)) {
            bool hasVararg = false;
            for (const auto &pn : fnDef->paramNames) if (pn == "varargin") hasVararg = true;
            for (const auto &rn : fnDef->returnNames) if (rn == "varargout") hasVararg = true;
            if (!hasVararg && argTypes.size() <= fnDef->paramNames.size()) {
                IrType retType = fnDef->returnNames.empty()
                                     ? IrType::voidType()
                                     : lowerInferredType(
                                           ctx.ms.project.registry.apply(name, argInfos.as_ref()),
                                           ctx.ms.mod, ctx.classesPtr());
                const keel::String specCpp = ctx.ms.requestUserFunc(*fnDef, argTypes.as_ref());
                auto call = makeExpr(IrExprKind::UserCall, keel::move(retType), expr.line);
                call->strVal = specCpp.clone();
                for (keel::usize i = 0u; i < irArgs.size(); ++i) {
                    const IrType paramIr = lowerInferredType(argTypes[i], ctx.ms.mod, ctx.classesPtr());
                    call->args.push_back(coerceExpr(keel::move(irArgs[i]), paramIr, expr.line));
                }
                return call;
            }
        }

        // 4. Pure-keel native builtin.
        if (isPureNativeBuiltin(name, irArgs.as_ref())) {
            if (name == "disp" || name == "error") {
                auto call = makeExpr(IrExprKind::BuiltinCall, IrType::voidType(), expr.line);
                call->strVal = keel::String::from(name);
                for (auto &a : irArgs) call->args.push_back(keel::move(a));
                return call;
            }
            const AbstractValue av = inferExpr(expr, ctx.env,
                                               ctx.ms.project.registry, ctx.classesPtr());
            if (av.type.isConcrete()) {
                IrType retType = lowerInferredType(av.type, ctx.ms.mod, ctx.classesPtr());
                auto call = makeExpr(IrExprKind::BuiltinCall, keel::move(retType), expr.line);
                call->strVal = keel::String::from(name);
                for (auto &a : irArgs) call->args.push_back(keel::move(a));
                return call;
            }
        }

        // 5. Hybrid SDK fallback.
        return lowerSdkCall(name, keel::move(irArgs), ctx, expr.line,
                            keel::format("call to dynamic/external function '{}'", name));
    }

    // Class method call: `obj.method(args)`
    if (callee.type == NodeType::FIELD_ACCESS && !callee.children.empty() && callee.children[0]) {
        const AbstractValue baseAv = inferExpr(*callee.children[0], ctx.env,
                                               ctx.ms.project.registry, ctx.classesPtr());
        if (baseAv.type.isObject() && ctx.classesPtr()) {
            if (const ClassInfo *ci = ctx.classesPtr()->byId(baseAv.type.classId)) {
                if (const ASTNode *mdef = ci->method(callee.strValue)) {
                    keel::Array<InferredType> withSelf;
                    withSelf.push_back(baseAv.type.clone());
                    keel::Array<ArgInfo> argInfos;
                    argInfos.push_back(baseAv.asArg());
                    keel::Array<IrExprPtr> irArgs;
                    for (keel::usize i = 1u; i < expr.children.size(); ++i) {
                        if (!expr.children[i]) continue;
                        const AbstractValue av = inferExpr(*expr.children[i], ctx.env,
                                                           ctx.ms.project.registry, ctx.classesPtr());
                        withSelf.push_back(av.type.clone());
                        argInfos.push_back(av.asArg());
                        irArgs.push_back(lowerExpr(*expr.children[i], ctx));
                    }
                    const keel::String mkey = keel::format("{}::{}", ci->name, callee.strValue);
                    const InferredType rt = ctx.ms.project.registry.apply(mkey, argInfos.as_ref());
                    const keel::String specCpp =
                        ctx.ms.requestMethod(ci->id, callee.strValue, *mdef, withSelf.as_ref());
                    IrType retIr = mdef->returnNames.empty()
                                       ? IrType::voidType()
                                       : lowerInferredType(rt, ctx.ms.mod, ctx.classesPtr());
                    auto mc = makeExpr(IrExprKind::MethodCall, keel::move(retIr), expr.line);
                    mc->strVal = specCpp.clone();
                    const IrType selfIr = lowerInferredType(withSelf[0u], ctx.ms.mod, ctx.classesPtr());
                    mc->args.push_back(coerceExpr(lowerExpr(*callee.children[0], ctx), selfIr, expr.line));
                    for (keel::usize i = 0u; i < irArgs.size(); ++i) {
                        const IrType pIr = lowerInferredType(withSelf[1u + i], ctx.ms.mod, ctx.classesPtr());
                        mc->args.push_back(coerceExpr(keel::move(irArgs[i]), pIr, expr.line));
                    }
                    return mc;
                }
            }
        }
    }

    // Dynamic field call or indexing: `obj.method(args)` / `s.field(idx)`
    if (callee.type == NodeType::FIELD_ACCESS && !callee.children.empty() && callee.children[0]) {
        IrExprPtr base = lowerExpr(*callee.children[0], ctx);
        if (base->type.isDynamic()) {
            ctx.ms.noteSdk(ctx.fn, expr.line,
                           keel::format("dynamic field call or index '.{}'", callee.strValue));
            auto mc = makeExpr(IrExprKind::MethodCall, IrType::dynamicType(), expr.line);
            mc->strVal  = callee.strValue.clone();
            mc->boolVal = true;
            mc->args.push_back(keel::move(base));
            for (keel::usize i = 1u; i < expr.children.size(); ++i) {
                if (expr.children[i])
                    mc->args.push_back(boxExpr(lowerExpr(*expr.children[i], ctx, /*insideSubscript=*/true),
                                               expr.line));
            }
            return mc;
        }
        const AbstractValue baseAv = inferExpr(callee, ctx.env,
                                               ctx.ms.project.registry, ctx.classesPtr());
        IrExprPtr fieldRead = makeExpr(IrExprKind::FieldRead,
                                       lowerFieldTypeOf(base->type, callee.strValue, ctx.ms.mod),
                                       callee.line);
        fieldRead->strVal = callee.strValue.clone();
        fieldRead->args.push_back(keel::move(base));
        return lowerIndexReadNode(keel::move(fieldRead), baseAv, expr, 1u, ctx);
    }

    // Chained expression indexing: `s.(k)(end)`, `a{1}(2)`, `f()(i)`
    if (callee.type == NodeType::DYNAMIC_FIELD_ACCESS
        || callee.type == NodeType::CALL || callee.type == NodeType::INDEX
        || callee.type == NodeType::CELL_INDEX) {
        IrExprPtr base = lowerExpr(callee, ctx);
        const AbstractValue baseAv = inferExpr(callee, ctx.env,
                                               ctx.ms.project.registry, ctx.classesPtr());
        return lowerIndexReadNode(keel::move(base), baseAv, expr, 1u, ctx);
    }

    // Other indirect/expression call -> SDK fallback.
    keel::Array<IrExprPtr> fallbackArgs;
    for (keel::usize i = 1u; i < expr.children.size(); ++i) {
        if (expr.children[i]) fallbackArgs.push_back(lowerExpr(*expr.children[i], ctx));
    }
    return lowerSdkCall("feval", keel::move(fallbackArgs), ctx, expr.line,
                        "indirect or expression call");
}

} // namespace

IrType lowerFieldTypeOf(const IrType &baseType, keel::StringRef fieldName,
                        const IrModule &mod)
{
    if (baseType.isStruct()) {
        for (const auto &sd : mod.structs) {
            if (sd.id != baseType.structId) continue;
            for (const auto &f : sd.fields) {
                if (f.name == fieldName) return f.type.clone();
            }
        }
    } else if (baseType.isClass()) {
        for (const auto &cd : mod.classes) {
            if (cd.classId != baseType.classId) continue;
            for (const auto &f : cd.fields) {
                if (f.name == fieldName) return f.type.clone();
            }
        }
    }
    return IrType::dynamicType();
}

IrExprPtr lowerExpr(const ASTNode &node, FuncLoweringCtx &ctx, bool insideSubscript)
{
    switch (node.type) {
    case NodeType::NUMBER_LITERAL: {
        if (node.isIntLiteral) {
            auto e = makeExpr(IrExprKind::IntLit, IrType::scalar(node.intLiteralType), node.line);
            e->bitsVal = node.intLiteralBits;
            e->f64Val  = node.numValue;
            return e;
        }
        auto e = makeExpr(IrExprKind::NumberLit, IrType::scalar(ValueType::DOUBLE), node.line);
        e->f64Val = node.numValue;
        return e;
    }
    case NodeType::IMAG_LITERAL: {
        auto e = makeExpr(IrExprKind::ImagLit, IrType::scalar(ValueType::COMPLEX), node.line);
        e->f64Val = node.numValue;
        return e;
    }
    case NodeType::BOOL_LITERAL: {
        auto e = makeExpr(IrExprKind::BoolLit, IrType::scalar(ValueType::LOGICAL), node.line);
        e->boolVal = node.boolValue;
        return e;
    }
    case NodeType::STRING_LITERAL: {
        auto e = makeExpr(IrExprKind::StringLit,
                          IrType::tensor(ValueType::CHAR, Shape::dims(1u, node.strValue.size())),
                          node.line);
        e->strVal = node.strValue.clone();
        return e;
    }
    case NodeType::DQSTRING_LITERAL: {
        auto e = makeExpr(IrExprKind::StringLit, IrType::stringType(), node.line);
        e->strVal = node.strValue.clone();
        return e;
    }
    case NodeType::END_VAL: {
        return makeExpr(IrExprKind::EndVal, IrType::scalar(ValueType::DOUBLE), node.line);
    }
    case NodeType::IDENTIFIER:
        return lowerIdentifier(node, ctx);

    case NodeType::COLON_EXPR: {
        if (node.children.empty() && insideSubscript) {
            auto e = makeExpr(IrExprKind::StringLit,
                              IrType::tensor(ValueType::CHAR, Shape::dims(1u, 1u)),
                              node.line);
            e->strVal = keel::String::from(":");
            return e;
        }
        auto e = makeExpr(IrExprKind::Colon,
                          IrType::tensor(ValueType::DOUBLE, Shape::rowVector()),
                          node.line);
        const IrType f64Type = IrType::scalar(ValueType::DOUBLE);
        for (const auto &c : node.children) {
            if (!c) continue;
            IrExprPtr ce = lowerExpr(*c, ctx);
            if (ce->type.isDynamic())
                ctx.ms.noteSdk(ctx.fn, node.line, "dynamic colon bound");
            e->args.push_back(coerceExpr(keel::move(ce), f64Type, node.line));
        }
        return e;
    }
    case NodeType::UNARY_OP: {
        if (node.children.empty() || !node.children[0])
            return lowerSdkCall("unary_op", {}, ctx, node.line, "malformed unary op");
        IrExprPtr operand = lowerExpr(*node.children[0], ctx);
        const AbstractValue av = inferExpr(node, ctx.env,
                                           ctx.ms.project.registry, ctx.classesPtr());
        if (operand->type.isDynamic() || !av.type.isConcrete()) {
            keel::Array<IrExprPtr> a;
            a.push_back(keel::move(operand));
            const keel::StringRef fn = opToFuncName(node.strValue, true);
            return lowerSdkCall(fn.empty() ? keel::StringRef("uplus") : fn,
                                keel::move(a), ctx, node.line,
                                keel::format("dynamic unary op '{}'", node.strValue));
        }
        auto e = makeExpr(IrExprKind::UnaryOp,
                          lowerInferredType(av.type, ctx.ms.mod, ctx.classesPtr()),
                          node.line);
        e->strVal = node.strValue.clone();
        e->args.push_back(keel::move(operand));
        return e;
    }
    case NodeType::BINARY_OP: {
        if (node.children.size() != 2u || !node.children[0] || !node.children[1])
            return lowerSdkCall("binary_op", {}, ctx, node.line, "malformed binary op");
        IrExprPtr lhs = lowerExpr(*node.children[0], ctx);
        IrExprPtr rhs = lowerExpr(*node.children[1], ctx);
        if (node.strValue == "&&" || node.strValue == "||") {
            if (lhs->type.isDynamic() || rhs->type.isDynamic()) {
                ctx.ms.noteSdk(ctx.fn, node.line,
                               keel::format("dynamic short-circuit op '{}'", node.strValue));
                auto e = makeExpr(IrExprKind::BinaryOp, IrType::scalar(ValueType::LOGICAL), node.line);
                e->strVal = node.strValue.clone();
                e->args.push_back(coerceExpr(keel::move(lhs), IrType::scalar(ValueType::LOGICAL), node.line));
                e->args.push_back(coerceExpr(keel::move(rhs), IrType::scalar(ValueType::LOGICAL), node.line));
                return e;
            }
            auto e = makeExpr(IrExprKind::BinaryOp, IrType::scalar(ValueType::LOGICAL), node.line);
            e->strVal = node.strValue.clone();
            e->args.push_back(keel::move(lhs));
            e->args.push_back(keel::move(rhs));
            return e;
        }
        const AbstractValue av = inferExpr(node, ctx.env,
                                           ctx.ms.project.registry, ctx.classesPtr());
        if (lhs->type.isDynamic() || rhs->type.isDynamic() || !av.type.isConcrete()) {
            keel::Array<IrExprPtr> a;
            a.push_back(keel::move(lhs));
            a.push_back(keel::move(rhs));
            const keel::StringRef fn = opToFuncName(node.strValue, false);
            return lowerSdkCall(fn.empty() ? keel::StringRef("plus") : fn,
                                keel::move(a), ctx, node.line,
                                keel::format("dynamic binary op '{}'", node.strValue));
        }
        auto e = makeExpr(IrExprKind::BinaryOp,
                          lowerInferredType(av.type, ctx.ms.mod, ctx.classesPtr()),
                          node.line);
        e->strVal = node.strValue.clone();
        e->args.push_back(keel::move(lhs));
        e->args.push_back(keel::move(rhs));
        return e;
    }
    case NodeType::MATRIX_LITERAL: {
        bool isEmpty = true;
        for (const auto &row : node.children) {
            if (row && !row->children.empty()) { isEmpty = false; break; }
        }
        if (isEmpty) {
            return makeExpr(IrExprKind::MatrixLit,
                            IrType::tensor(ValueType::DOUBLE, Shape::dims(0u, 0u)),
                            node.line);
        }
        const AbstractValue av = inferExpr(node, ctx.env,
                                           ctx.ms.project.registry, ctx.classesPtr());
        keel::Array<keel::Array<IrExprPtr>> rows;
        bool anyDynamic = false;
        rows.reserve(node.children.size());
        for (const auto &rowN : node.children) {
            keel::Array<IrExprPtr> rowIr;
            if (rowN) {
                rowIr.reserve(rowN->children.size());
                for (const auto &el : rowN->children) {
                    if (!el) continue;
                    IrExprPtr elIr = lowerExpr(*el, ctx);
                    if (elIr->type.isDynamic()) anyDynamic = true;
                    rowIr.push_back(keel::move(elIr));
                }
            }
            rows.push_back(keel::move(rowIr));
        }
        if (!anyDynamic && av.type.isConcrete()) {
            auto m = makeExpr(IrExprKind::MatrixLit,
                              lowerInferredType(av.type, ctx.ms.mod, ctx.classesPtr()),
                              node.line);
            m->grid = keel::move(rows);
            return m;
        }
        ctx.ms.noteSdk(ctx.fn, node.line, "dynamic matrix concatenation");
        auto sdkMat = makeExpr(IrExprKind::SdkCall, IrType::dynamicType(), node.line);
        sdkMat->strVal = keel::String::from(rows.size() > 1u ? "vertcat" : "horzcat");
        for (auto &rowIr : rows) {
            for (auto &elIr : rowIr) sdkMat->args.push_back(boxExpr(keel::move(elIr), node.line));
        }
        return sdkMat;
    }
    case NodeType::CELL_LITERAL: {
        ctx.ms.noteSdk(ctx.fn, node.line, "cell literal");
        auto cell = makeExpr(IrExprKind::CellLit, IrType::dynamicType(), node.line);
        for (const auto &rowN : node.children) {
            keel::Array<IrExprPtr> rowIr;
            if (rowN) {
                for (const auto &el : rowN->children) {
                    if (el) rowIr.push_back(boxExpr(lowerExpr(*el, ctx), node.line));
                }
            }
            cell->grid.push_back(keel::move(rowIr));
        }
        return cell;
    }
    case NodeType::FIELD_ACCESS: {
        IrExprPtr base = (!node.children.empty() && node.children[0])
                             ? lowerExpr(*node.children[0], ctx)
                             : makeExpr(IrExprKind::SdkEval, IrType::dynamicType(), node.line);
        IrType fieldType = lowerFieldTypeOf(base->type, node.strValue, ctx.ms.mod);
        if (fieldType.isDynamic())
            ctx.ms.noteSdk(ctx.fn, node.line, keel::format("dynamic field read '.{}'", node.strValue));
        auto fr = makeExpr(IrExprKind::FieldRead, keel::move(fieldType), node.line);
        fr->strVal = node.strValue.clone();
        fr->args.push_back(keel::move(base));
        return fr;
    }
    case NodeType::DYNAMIC_FIELD_ACCESS: {
        ctx.ms.noteSdk(ctx.fn, node.line, "dynamic field access");
        auto dr = makeExpr(IrExprKind::DynFieldRead, IrType::dynamicType(), node.line);
        if (node.children.size() >= 1u && node.children[0])
            dr->args.push_back(boxExpr(lowerExpr(*node.children[0], ctx), node.line));
        if (node.children.size() >= 2u && node.children[1])
            dr->args.push_back(boxExpr(lowerExpr(*node.children[1], ctx), node.line));
        return dr;
    }
    case NodeType::INDEX: {
        if (node.children.empty() || !node.children[0])
            return lowerSdkCall("subsref", {}, ctx, node.line, "malformed index node");
        IrExprPtr base = lowerExpr(*node.children[0], ctx);
        const AbstractValue baseAv = inferExpr(*node.children[0], ctx.env,
                                               ctx.ms.project.registry, ctx.classesPtr());
        return lowerIndexReadNode(keel::move(base), baseAv, node, 1u, ctx);
    }
    case NodeType::CALL:
        return lowerCallNode(node, ctx);
    case NodeType::CELL_INDEX: {
        ctx.ms.noteSdk(ctx.fn, node.line, "cell indexing");
        auto cr = makeExpr(IrExprKind::CellRead, IrType::dynamicType(), node.line);
        for (const auto &c : node.children) {
            if (c) cr->args.push_back(boxExpr(lowerExpr(*c, ctx, /*insideSubscript=*/true), node.line));
        }
        return cr;
    }
    case NodeType::ANON_FUNC: {
        ctx.ms.noteSdk(ctx.fn, node.line, "anonymous function handle");
        auto ev = makeExpr(IrExprKind::SdkEval, IrType::dynamicType(), node.line);
        ev->strVal = formatAstExprToM(node);
        keel::Array<keel::String> freeVars;
        collectFreeVarsInAst(node, ctx.vars, node.paramNames.as_ref(), freeVars);
        for (const auto &vn : freeVars) {
            const IrVar *iv = ctx.vars.get(vn);
            if (!iv) continue;
            auto nameLit = makeExpr(IrExprKind::StringLit, IrType::stringType(), node.line);
            nameLit->strVal = vn.clone();
            auto ref = makeExpr(IrExprKind::VarRef, iv->type.clone(), node.line);
            ref->strVal = iv->cppName.clone();
            ev->args.push_back(keel::move(nameLit));
            ev->args.push_back(boxExpr(keel::move(ref), node.line));
        }
        return ev;
    }
    default: {
        ctx.ms.noteSdk(ctx.fn, node.line, "dynamic expression fallback");
        auto ev = makeExpr(IrExprKind::SdkEval, IrType::dynamicType(), node.line);
        ev->strVal = node.strValue.clone();
        return ev;
    }
    }
}

} // namespace numkit::codegen::ir_detail
