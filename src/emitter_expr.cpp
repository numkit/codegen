// codegen/src/emitter_expr.cpp — expression, dynamic, builtin/user/method calls, elementwise.

#include <keel/core.h>
#include <keel/math.h>
#include <keel/array.h>
#include "emitter_internal.hpp"

namespace numkit::codegen::detail {

// MATLAB unary-math name -> std:: name. Restricted to functions that BOTH
// have a registered transfer (so the result types to a concrete scalar and
// this lowering is actually reachable) AND have an exact std equivalent.
// Builtins outside this set (sqrt/log/asin/… not yet typed; sign no clean
// std form) hit the explicit boundary in emitBuiltinCall and throw — never
// silently wrong, never dead-but-unreachable speculation.
keel::StringRef unaryMathStd(keel::StringRef name)
{
    static constexpr struct { keel::StringRef k; keel::StringRef v; } kMap[] = {
        {"sin", "sin"},     {"cos", "cos"},   {"tan", "tan"},   {"atan", "atan"},
        {"sinh", "sinh"},   {"cosh", "cosh"}, {"tanh", "tanh"}, {"exp", "exp"},
        {"floor", "floor"}, {"ceil", "ceil"}, {"round", "round"},
        {"abs", "abs"},     {"fix", "trunc"},
        // total-on-ℝ, real-only (transfer refuses complex) — see
        // realOnlyMathUnaryTransfer
        {"asinh", "asinh"}, {"erf", "erf"}, {"erfc", "erfc"}, {"expm1", "expm1"},
        {"gammaln", "lgamma"}};  // nk gammaln(x) == std::lgamma(x) (bit-identical)
    for (const auto &e : kMap)
        if (e.k == name) return e.v;
    return {};
}

// Reference engine unary-math name -> keel::vmath SIMD function name
// (<keel/vmath.h>), for the opt-in kernel tier. Restricted to the real-total
// transcendentals (no complex-domain decline) that codegen also lowers inline —
// so routing here is a faithful, faster swap (inline std::<fn> does not
// auto-vectorise on MSVC). floor/ceil/round/abs/fix/erf/erfc are NOT here
// (cheap or no SIMD kernel) -> they stay inline.
keel::StringRef opsTranscendentalFn(keel::StringRef name)
{
    static constexpr struct { keel::StringRef k; keel::StringRef v; } kMap[] = {
        {"sin", "sin"},     {"cos", "cos"},   {"tan", "tan"},
        {"atan", "atan"},   {"sinh", "sinh"}, {"cosh", "cosh"},
        {"tanh", "tanh"},   {"exp", "exp"},   {"asinh", "asinh"},
        {"expm1", "expm1"}};
    for (const auto &e : kMap)
        if (e.k == name) return e.v;
    return {};
}

// MATLAB binary-math name -> std:: name. Total on ℝ², typed scalar->scalar by
// realBinaryMathTransfer (complex/array -> Dynamic, so this only fires for a
// real scalar result).
keel::StringRef binaryMathStd(keel::StringRef name)
{
    static constexpr struct { keel::StringRef k; keel::StringRef v; } kMap[] = {
        {"atan2", "atan2"}, {"hypot", "hypot"},
        {"rem", "fmod"},   // nk rem(a,b) == std::fmod(a,b) (bit-identical)
        // MATLAB's 2-arg max/min ignore NaN (the result is the non-NaN operand), which is
        // bit-identical to std::fmax/std::fmin. The 1-arg reduction max(x)/min(x) is a
        // different arity (handled at the statement level), so it never reaches this 2-arg
        // path. maxMinTransfer types the 2-arg form (real DOUBLE) for the elementwise fill.
        {"max", "fmax"}, {"min", "fmin"}};
    for (const auto &e : kMap)
        if (e.k == name) return e.v;
    return {};
}

keel::String Emitter::emitExpr(const ASTNode &e)
{
    if (!nodeOverrideExpr_.empty()) {
        if (const keel::String *ov = nodeOverrideExpr_.get(&e))
            return ov->clone();
    }
    switch (e.type) {
    case NodeType::NUMBER_LITERAL:
        return formatDoubleLiteral(e.numValue);
    case NodeType::IMAG_LITERAL:
        return "std::complex<double>(0.0, " + formatDoubleLiteral(e.numValue) + ")";
    case NodeType::BOOL_LITERAL:
        return keel::String::from(e.boolValue ? "true" : "false");
    case NodeType::STRING_LITERAL:
        // A 1x1 char literal ('a') is a uint16 code-unit scalar. A multi-char
        // literal is a char ARRAY -> handled at the statement level (emitAssign);
        // it cannot be a C++ scalar expression, so refuse it here.
        if (e.strValue.size() != 1)
            unsupported("multi-char string literal in expression position (char array)");
        return "std::uint16_t("
               + toStr(keel::as<keel::u32>(keel::as<keel::u8>(e.strValue[0])))
               + ")";
    case NodeType::IDENTIFIER:
        if (isArrayVar(e.strValue)) {
            const ArrayInfo &ai = arrayAt(e.strValue);
            if (ai.isEmpty0x0)
                return "numkit_rt::req_scalar(" + ai.dataExpr + ", " + ai.lenVar + ")";
            // Inside an elementwise-array fill loop a whole array means its
            // current element; in any other (scalar) context it is an error.
            if (const keel::String *idx = elementIdxMap_.get(e.strValue))
                return ai.dataExpr + "[" + *idx + "]";
            if (!elementCtx_.empty())
                return ai.dataExpr + "[" + elementCtx_ + "]";
            unsupported("bare array identifier '" + e.strValue + "' in scalar context");
        }
        if (!types_.has(e.strValue) && !dynamicLocals_.contains(e.strValue)) {
            if (e.strValue == "true") return keel::String::from("true");
            if (e.strValue == "false") return keel::String::from("false");
            const bool userFn = ctx_ && ctx_->funcs && ctx_->funcs->has(e.strValue);
            if (!userFn) {
                if (e.strValue == "pi") return formatDoubleLiteral(3.14159265358979323846);
                if (e.strValue == "eps") return keel::String::from("std::numeric_limits<double>::epsilon()");
                if (e.strValue == "inf" || e.strValue == "Inf")
                    return keel::String::from("std::numeric_limits<double>::infinity()");
                if (e.strValue == "nan" || e.strValue == "NaN")
                    return keel::String::from("std::numeric_limits<double>::quiet_NaN()");
            }
        }
        return cppIdent(e.strValue);
    case NodeType::COLON_EXPR: {
        if (elementCtx_.empty() || elementLen_.empty()
            || (e.children.size() != 2 && e.children.size() != 3))
            unsupported("colon expression outside 1-D elementwise or assignment context");
        const bool three = e.children.size() == 3;
        keel::String savedCtx = keel::move(elementCtx_);
        keel::String savedLen = keel::move(elementLen_);
        elementCtx_.clear();
        elementLen_.clear();
        const keel::String startE = emitExpr(*e.children[0]);
        const keel::String stepE  = three ? emitExpr(*e.children[1]) : keel::String::from("1.0");
        const keel::String stopE  = emitExpr(*e.children[three ? 2 : 1]);
        elementCtx_ = keel::move(savedCtx);
        elementLen_ = keel::move(savedLen);
        return "numkit_rt::colon_at(" + startE + ", " + stepE + ", " + stopE + ", "
               + elementCtx_ + ", (" + elementLen_ + "))";
    }
    case NodeType::END_VAL:
        // `end` inside an index -> the current indexed array's extent (pushed by
        // emitIndexRead as a 1-D length). MATLAB `end` is a scalar; emit it as a
        // double so it composes in index arithmetic (end-1, end/2, ...). Outside an
        // index context the stack is empty -> refuse (sound; never a wrong value).
        if (endStack_.empty())
            unsupported("'end' outside an indexing context");
        return "static_cast<double>(" + endStack_.back() + ")";
    case NodeType::BINARY_OP: {
        if (e.children.size() != 2) unsupported("binary op arity");
        const InferredType lt = inferExpr(*e.children[0], types_, reg_, classes_).type;
        const InferredType rt = inferExpr(*e.children[1], types_, reg_, classes_).type;
        const keel::String l  = emitExpr(*e.children[0]);
        const keel::String r  = emitExpr(*e.children[1]);
        const bool anyComplex =
            (lt.isConcrete()
             && (lt.dtype == ValueType::COMPLEX || lt.dtype == ValueType::COMPLEX_SINGLE))
            || (rt.isConcrete()
                && (rt.dtype == ValueType::COMPLEX || rt.dtype == ValueType::COMPLEX_SINGLE));
        if (anyComplex) {
            const keel::StringRef op = e.strValue;
            const bool nativeDoubleCx =
                lt.isConcrete() && rt.isConcrete()
                && (lt.dtype == ValueType::COMPLEX || lt.dtype == ValueType::DOUBLE)
                && (rt.dtype == ValueType::COMPLEX || rt.dtype == ValueType::DOUBLE);
            if (!elementCtx_.empty() && (op == "*" || op == ".*"))
                return "numkit_rt::cx_mul_fast(" + l + ", " + r + ")";
            if (!nativeDoubleCx || op == "^" || op == ".^") {
                if (op == "^" || op == ".^") {
                    if (!nativeDoubleCx || lt.dtype != rt.dtype)
                        return "numkit_rt::cx_pow(" + l + ", " + r + ")";
                } else {
                    if (op == "+")                 return "numkit_rt::cx_add(" + l + ", " + r + ")";
                    if (op == "-")                 return "numkit_rt::cx_sub(" + l + ", " + r + ")";
                    if (op == "*" || op == ".*")   return "numkit_rt::cx_mul(" + l + ", " + r + ")";
                    if (op == "/" || op == "./")   return "numkit_rt::cx_div(" + l + ", " + r + ")";
                    if (op == ".\\")               return "numkit_rt::cx_div(" + r + ", " + l + ")";
                    if (op == "==")                return "numkit_rt::cx_eq(" + l + ", " + r + ")";
                    if (op == "~=" || op == "!=")  return "numkit_rt::cx_ne(" + l + ", " + r + ")";
                }
            }
        }
        return emitBinOpJoin(e.strValue, l, r);
    }
    case NodeType::UNARY_OP:
        if (e.children.size() != 1) unsupported("unary op arity");
        if (e.strValue == "'" || e.strValue == ".'") {
            if (!elementCtx_.empty() && !elementLen_.empty()
                && e.children[0]->type == NodeType::COLON_EXPR) {
                return emitExpr(*e.children[0]);
            }
            const AbstractValue a = inferExpr(*e.children[0], types_, reg_, classes_);
            if (!a.type.shape.isScalar())
                unsupported("transpose of a non-scalar sub-expression");
            keel::String inner = emitExpr(*e.children[0]);
            return (e.strValue == "'"
                    && (a.type.dtype == ValueType::COMPLEX
                        || a.type.dtype == ValueType::COMPLEX_SINGLE))
                       ? ("std::conj(" + inner + ")")
                       : keel::move(inner);
        }
        return emitUnOpJoin(e.strValue, emitExpr(*e.children[0]));
    case NodeType::CALL: {
        if (e.children.empty()) unsupported("empty call");
        const ASTNode &callee = *e.children[0];
        if (callee.type == NodeType::FIELD_ACCESS
            || callee.type == NodeType::DYNAMIC_FIELD_ACCESS) {
            const keel::String fld = resolveArrayVar(callee);
            if (!fld.empty()) return emitIndexRead(fld, e);
            if (callee.type == NodeType::FIELD_ACCESS && classes_)
                return emitMethodCall(e);  // obj.method(args)
        }
        if (callee.type != NodeType::IDENTIFIER)
            unsupported("non-identifier callee");
        if (isArrayVar(callee.strValue))
            return emitIndexRead(callee.strValue, e);
        // A class name (not a variable in scope) -> construction.
        if (classes_ && !types_.has(callee.strValue) && classes_->has(callee.strValue))
            return emitConstruct(callee.strValue, e);
        // A user function (not a variable in scope) takes priority over a
        // same-named builtin (the reference engine's path shadowing) when emitting a program.
        if (ctx_ && ctx_->funcs && !types_.has(callee.strValue)
            && ctx_->funcs->has(callee.strValue))
            return emitUserCall(callee.strValue, e);
        return emitBuiltinCall(callee.strValue, e);
    }
    case NodeType::DYNAMIC_FIELD_ACCESS:  // s.('a') : a CONSTANT name folds via structFieldLocal
    case NodeType::FIELD_ACCESS: {  // obj.field read -> obj.field / obj->field
        if (e.children.empty()) unsupported("field access arity");
        // s(i).a : struct-ARRAY field read (SoA, G2.5) -> index the field-array _numkit_fld_s_a at
        // i (s is not a value; only its field-arrays exist). Matched before inferring the base.
        if (e.children[0]->type == NodeType::CALL && !e.children[0]->children.empty()
            && e.children[0]->children[0]->type == NodeType::IDENTIFIER) {
            const keel::String &sv = e.children[0]->children[0]->strValue;
            const keel::String fld = "_numkit_fld_" + sv + "_" + e.strValue;
            if (isArrayVar(fld) && !types_.has(sv))
                return emitIndexRead(fld, *e.children[0]);  // _numkit_fld_s_a indexed by s(i)'s subscript
        }
        const AbstractValue base = inferExpr(*e.children[0], types_, reg_, classes_);
        // Plain struct: the synthesized field-local (field-flattening), generalised
        // to a NESTED chain s.a.b via the chain helper. The immediate base being
        // non-object gates struct-vs-object at every level.
        if (!base.type.isObject()) {
            keel::String fld = structFieldLocal(e);
            if (!fld.empty()) {
                if (isArrayVar(fld)) {
                    if (const keel::String *idx = elementIdxMap_.get(fld))
                        return arrayAt(fld).dataExpr + "[" + *idx + "]";
                    if (!elementCtx_.empty())
                        return arrayAt(fld).dataExpr + "[" + elementCtx_ + "]";
                }
                return fld;
            }
        }
        if (!base.type.isObject() || !classes_)
            unsupported("field access on a non-object value");
        const ClassInfo *ci = classes_->byId(base.type.classId);
        if (!ci || !ci->field(e.strValue))
            unsupported("unknown field '" + e.strValue + "'");
        return emitExpr(*e.children[0]) + (ci->isHandle ? "->" : ".") + cppIdent(e.strValue);
    }
    default:
        unsupported("expression node kind");
    }
}

// Collect identifiers referenced in `n` (value / callee position) into `out`, for
// the anonymous-function capture check (G5b). A FIELD_ACCESS contributes only its
// base (the field NAME, in strValue, is not a variable). A nested ANON_FUNC sets
// `nestedAnon` (refused — its own param scope is not modeled here). Everything else
// recurses into all children (so a CALL callee and a DYNAMIC_FIELD_ACCESS name expr
// are both collected, which is what the capture check wants).
static void collectAnonRefIds(const ASTNode &n, keel::HashSet<keel::String> &out, bool &nestedAnon)
{
    switch (n.type) {
    case NodeType::ANON_FUNC:
        nestedAnon = true;
        return;
    case NodeType::IDENTIFIER:
        out.insert(n.strValue.clone());
        return;
    case NodeType::FIELD_ACCESS:  // s.field — the field name is not a variable
        if (!n.children.empty() && n.children[0])
            collectAnonRefIds(*n.children[0], out, nestedAnon);
        return;
    default:
        for (const auto &c : n.children)
            if (c) collectAnonRefIds(*c, out, nestedAnon);
        return;
    }
}

// Dynamic tier (DESIGN.md §10 C1): emit `e` as an numkit_rt::val expression. An
// operand the inference DID type is boxed at the boundary (val::scalar); a
// Dynamic operand is already a val (binds by const-ref into binop/unop); an
// un-typeable builtin result stays boxed (call_dyn). v1 covers real-double
// scalars + Dynamic values — a complex/array operand, a Dynamic call argument,
// or short-circuit && / || is an explicit boundary (A3/A4/A5), never wrong code.
keel::String Emitter::emitDynamicExpr(const ASTNode &e)
{
    switch (e.type) {
    case NodeType::NUMBER_LITERAL:
        return "numkit_rt::val::scalar(" + formatDoubleLiteral(e.numValue) + ")";
    case NodeType::IDENTIFIER: {
        if (isArrayVar(e.strValue)) {
            // Box a typed array at the boundary (shape-preserving, column-major).
            const ArrayInfo &ai = arrayAt(e.strValue);
            if (ai.dtype == ValueType::DOUBLE) {
                if (ai.is2D)
                    return "numkit_rt::val::matrix(" + ai.dataExpr + ", " + ai.rowsVar + ", "
                           + ai.colsVar + ")";
                if (ai.isND) {
                    keel::String dims;
                    for (keel::usize k = 0; k < ai.ndDims.size(); ++k)
                        dims += (k ? ", " : "") + ai.ndDims[k];
                    return "numkit_rt::val::array_nd(" + ai.dataExpr + ", {" + dims + "})";
                }
                return "numkit_rt::val::array(" + ai.dataExpr + ", " + ai.lenVar + ")";  // 1-D
            }
            if (ai.dtype == ValueType::COMPLEX || ai.dtype == ValueType::COMPLEX_SINGLE) {
                const keel::StringRef pfx =
                    (ai.dtype == ValueType::COMPLEX_SINGLE) ? "single_complex" : "complex";
                if (ai.is2D)
                    return "numkit_rt::val::" + pfx + "_matrix(" + ai.dataExpr + ", " + ai.rowsVar + ", "
                           + ai.colsVar + ")";
                if (ai.isND) {
                    keel::String dims;
                    for (keel::usize k = 0; k < ai.ndDims.size(); ++k)
                        dims += (k ? ", " : "") + ai.ndDims[k];
                    return "numkit_rt::val::" + pfx + "_array_nd(" + ai.dataExpr + ", {" + dims + "})";
                }
                return "numkit_rt::val::" + pfx + "_array(" + ai.dataExpr + ", " + ai.lenVar + ")";
            }
            unsupported("Dynamic tier: array operand '" + e.strValue + "' unsupported dtype (v1)");
        }
        if (dynamicLocals_.contains(e.strValue))
            return cppIdent(e.strValue);
        if (bridge_ && !types_.has(e.strValue)
            && !(ctx_ && ctx_->funcs && ctx_->funcs->has(e.strValue))
            && e.strValue == "tic") {
            return keel::String::from("numkit_rt::call_dyn(\"tic\", {})");
        }
        const AbstractValue av = inferExpr(e, types_, reg_, classes_);
        if (av.type.isDynamic())
            return cppIdent(e.strValue);  // an existing Dynamic local (already an numkit_rt::val)
        if (av.type.dtype == ValueType::DOUBLE && av.type.shape.isScalar())
            return "numkit_rt::val::scalar(" + emitExpr(e) + ")";  // box a typed double scalar
        unsupported("Dynamic tier: non-double-scalar operand '" + e.strValue + "' (v1)");
    }
    case NodeType::BINARY_OP:
        if (e.children.size() != 2) unsupported("Dynamic tier: binary op arity");
        if (e.strValue == "&&" || e.strValue == "||")
            unsupported("Dynamic tier: short-circuit && / || operand (v1, A5)");
        return "numkit_rt::binop(\"" + e.strValue + "\", " + emitDynamicExpr(*e.children[0]) + ", "
               + emitDynamicExpr(*e.children[1]) + ")";
    case NodeType::UNARY_OP:
        if (e.children.size() != 1) unsupported("Dynamic tier: unary op arity");
        if (e.strValue == "'" || e.strValue == ".'")
            unsupported("Dynamic tier: transpose operand (v1)");
        return "numkit_rt::unop(\"" + e.strValue + "\", " + emitDynamicExpr(*e.children[0]) + ")";
    case NodeType::CALL: {
        // An un-typeable builtin result, kept boxed. A plain builtin name; each
        // argument is a real-double scalar, a Dynamic value (A3), or a 1-D double
        // array (A4) — emitDynamicExpr is the gatekeeper that boxes/refuses each.
        // Index reads and method calls are not this path.
        if (e.children.empty()) unsupported("Dynamic tier: empty call");
        const ASTNode &callee = *e.children[0];
        if (callee.type != NodeType::IDENTIFIER)
            unsupported("Dynamic tier: non-identifier callee");
        // Indexing a Dynamic value: z(i) where z is a Dynamic VARIABLE in scope
        // (not a builtin, not a typed array). `z(i)` is index/call-ambiguous —
        // the runtime (numkit_index) resolves it. v1: a single subscript.
        if ((types_.has(callee.strValue)
             && inferExpr(callee, types_, reg_, classes_).type.isDynamic())
            || dynamicLocals_.contains(callee.strValue)) {
            if (e.children.size() < 2)
                unsupported("Dynamic tier: index with no subscript");
            keel::String subs;
            for (keel::usize k = 1; k < e.children.size(); ++k)
                subs += (k > 1 ? ", " : "") + emitDynamicExpr(*e.children[k]);
            return "numkit_rt::index_dyn(" + cppIdent(callee.strValue) + ", {" + subs + "})";
        }
        if (isArrayVar(callee.strValue))
            unsupported("Dynamic tier: index read '" + callee.strValue + "' (v1, A4)");
        // A boxed-result call to a CO-COMPILED user function (in this program's
        // function table) cannot use the call_dyn-by-NAME ABI. When inference proves
        // a concrete scalar numeric/logical return type, emit the compiled specialisation
        // directly and box its result; otherwise (e.g. recursion, which breaks to
        // Dynamic), refuse explicitly instead of miscompiling.
        if (ctx_ && ctx_->funcs && !types_.has(callee.strValue)
            && ctx_->funcs->has(callee.strValue)) {
            const AbstractValue callAv = inferExpr(e, types_, reg_, classes_);
            const bool          isBoxableRealScalar =
                callAv.type.isConcrete() && callAv.type.shape.isScalar()
                && (callAv.type.dtype == ValueType::DOUBLE || callAv.type.dtype == ValueType::SINGLE
                    || callAv.type.dtype == ValueType::LOGICAL
                    || isIntegerType(callAv.type.dtype));
            if (isBoxableRealScalar) {
                const keel::String emittedCall = emitExpr(e);
                return (callAv.type.dtype == ValueType::DOUBLE)
                           ? ("numkit_rt::val::scalar(" + emittedCall + ")")
                           : ("numkit_rt::val::scalar(static_cast<double>(" + emittedCall + "))");
            }
            unsupported("Dynamic tier: boxed result of a co-compiled user call '"
                        + callee.strValue + "' (e.g. recursion) — the compiled "
                        "specialisation is not resolvable by name in the runtime registry (v1)");
        }
        bool allDoubleScalar = true;
        for (keel::usize i = 1; i < e.children.size(); ++i) {
            if (e.children[i]->type == NodeType::IDENTIFIER
                && dynamicLocals_.contains(e.children[i]->strValue)) {
                allDoubleScalar = false;
                continue;
            }
            const AbstractValue av = inferExpr(*e.children[i], types_, reg_, classes_);
            if (!(av.type.isConcrete() && av.type.dtype == ValueType::DOUBLE
                  && av.type.shape.isScalar()))
                allDoubleScalar = false;  // Dynamic / array arg -> call_dynv (emitDynamicExpr boxes)
        }
        keel::String args;
        for (keel::usize i = 1; i < e.children.size(); ++i)
            args += (i > 1 ? ", " : "")
                    + (allDoubleScalar ? emitExpr(*e.children[i]) : emitDynamicExpr(*e.children[i]));
        // All real-double scalars -> call_dyn (boxes doubles directly, fewer
        // allocations); any Dynamic arg -> call_dynv (each arg is a boxed val).
        return allDoubleScalar
                   ? ("numkit_rt::call_dyn(\"" + callee.strValue + "\", {" + args + "})")
                   : ("numkit_rt::call_dynv(\"" + callee.strValue + "\", {" + args + "})");
    }
    case NodeType::STRING_LITERAL:
    case NodeType::DQSTRING_LITERAL: {
        // a char/string literal as a Dynamic value -> box via numkit_box_string (printable
        // ASCII only; cEscape refuses a non-printable byte, sound).
        bool              ok  = false;
        const keel::String esc = cEscape(e.strValue, ok);
        if (!ok) unsupported("Dynamic tier: char-literal with a non-printable byte (v1)");
        return "numkit_rt::val::string(\"" + esc + "\")";
    }
    case NodeType::CELL_LITERAL: {
        // a brace literal {...} -> a Dynamic cell. Each element is boxed by
        // emitDynamicExpr (scalar / Dynamic / array / string), so the whole tier
        // is reused with no per-element type tracking. The structure MIRRORS the
        // interpreter's execCellLiteral: empty {} -> 0x0; children[0] not a BLOCK
        // -> a 1xN row of direct elements; else each child is a row BLOCK (a 2-D
        // {a,b; c,d} builds an RxC cell, column-major; a ragged literal -- a MATLAB
        // error -- refuses to interpreted fallback).
        if (e.children.empty()) return keel::String::from("numkit_rt::val::cell({})");  // {}
        auto boxRow = [&](const keel::Array<ASTNodePtr> &els, keel::String &out) {
            for (const auto &el : els) {
                if (!el) unsupported("Dynamic tier: null cell element (v1)");
                out += (out.empty() ? "" : ", ") + emitDynamicExpr(*el);
            }
        };
        if (e.children[0]->type != NodeType::BLOCK) {  // children are elements directly (1 row)
            keel::String elems;
            boxRow(e.children, elems);
            return "numkit_rt::val::cell({" + elems + "})";
        }
        // row-block structure: validate rectangular, then emit ROW-MAJOR.
        const keel::usize R = e.children.size();
        const keel::usize C = e.children[0]->children.size();
        for (const auto &row : e.children)
            if (!row || row->type != NodeType::BLOCK || row->children.size() != C)
                unsupported("Dynamic tier: ragged / malformed cell literal (v1)");
        keel::String elems;
        for (const auto &row : e.children) boxRow(row->children, elems);
        if (R == 1) return "numkit_rt::val::cell({" + elems + "})";  // 1 x C
        return "numkit_rt::val::cell_2d({" + elems + "}, " + toStr(R) + ", "
               + toStr(C) + ")";
    }
    case NodeType::CELL_INDEX: {
        // c{i} or c{i,j} content extraction. v1: one or two unboxed-scalar
        // subscripts (a CSL c{:} / c{vec} is multi-value -> refused -> interpreted
        // fallback). The base is boxed (a Dynamic cell local).
        const keel::usize nsub = e.children.empty() ? 0 : e.children.size() - 1;
        if (nsub != 1 && nsub != 2)
            unsupported("Dynamic tier: cell content index supports 1 or 2 subscripts (v1)");
        for (keel::usize k = 1; k <= nsub; ++k)
            if (!isUnboxableScalarType(inferExpr(*e.children[k], types_, reg_, classes_).type))
                unsupported("Dynamic tier: cell content index must be unboxed scalar(s) (v1)");
        const keel::String base = emitDynamicExpr(*e.children[0]);
        if (nsub == 1)
            return "numkit_rt::cell_get(" + base + ", " + emitExpr(*e.children[1]) + ")";
        return "numkit_rt::cell_get_2d(" + base + ", " + emitExpr(*e.children[1]) + ", "
               + emitExpr(*e.children[2]) + ")";
    }
    case NodeType::ANON_FUNC: {
        // @funcName -> a named function handle (G5a): NO body child. The name
        // resolves in the runtime registry; a co-compiled user spec is NOT there.
        if (e.children.empty()) {
            if (e.strValue.empty())
                unsupported("Dynamic tier: anonymous function handle with no name");
            if (ctx_ && ctx_->funcs && ctx_->funcs->has(e.strValue))
                unsupported("Dynamic tier: @" + e.strValue + " names a co-compiled user function "
                            "(not resolvable by name in the runtime registry) (v1)");
            return "numkit_rt::make_handle(\"" + e.strValue + "\")";
        }
        // @(params)expr -> a CAPTURE-FREE closure (G5b). The parser stored the
        // func2str-normalized source in strValue; create it via the interpreter
        // (make_closure -> numkit_eval), which owns anon-fn semantics. SOUND ONLY when
        // the body captures nothing the runtime workspace can't bind: REFUSE if any
        // free identifier is an enclosing local (types_/arrays_) or a co-compiled
        // user function (ctx_->funcs) -- those are not in the runtime workspace, so
        // numkit_eval would resolve them differently than the interpreter would capture
        // them. A nested anonymous function is also refused (v1). Each such case
        // falls back to the fully-interpreted tier (which captures correctly).
        keel::HashSet<keel::String> freeIds;
        bool                  nestedAnon = false;
        collectAnonRefIds(*e.children[0], freeIds, nestedAnon);
        if (nestedAnon)
            unsupported("Dynamic tier: nested anonymous function (v1)");
        keel::HashSet<keel::String> params;
        for (const auto &pn : e.paramNames) params.insert(pn.clone());
        // Free identifiers (excluding the anon's own params) split three ways: a
        // co-compiled USER fn reference -> REFUSE (the runtime cannot resolve the
        // compiled spec by name inside the closure); a captured enclosing LOCAL ->
        // bind it by value (G5c); a builtin / global -> resolved by the runtime at
        // call time (nothing to capture). v1 captures UNBOXABLE-SCALAR locals only
        // (an array / Dynamic capture refuses -> interpreted fallback, sound).
        keel::Array<keel::String> captures;
        for (const keel::String &id : sortedKeys(freeIds)) {
            if (params.contains(id)) continue;  // bound by the anon's own params
            if (ctx_ && ctx_->funcs && ctx_->funcs->has(id))
                unsupported("Dynamic tier: closure references a co-compiled user function '" + id
                            + "' (not resolvable by name in the runtime) (v1)");
            if (isArrayVar(id))
                unsupported("Dynamic tier: closure captures a non-scalar local '" + id + "' (v1)");
            if (types_.has(id)) {
                if (!isUnboxableScalarType(types_.get(id).type))
                    unsupported("Dynamic tier: closure captures a non-scalar local '" + id
                                + "' (v1)");
                captures.push_back(id.clone());  // an unboxable-scalar captured local
            }
            // else: a builtin / global -> resolved at call time (no capture).
        }
        if (e.strValue.empty())
            unsupported("Dynamic tier: anonymous function with no reconstructed source");
        bool              ok  = false;
        const keel::String esc = cEscape(e.strValue, ok);
        if (!ok)
            unsupported("Dynamic tier: anonymous function source has a non-printable byte (v1)");
        if (captures.empty())
            return "numkit_rt::make_closure(\"" + esc + "\")";  // capture-free (G5b)
        // capturing (G5c): box each captured scalar local + bind it by name.
        keel::String names, vals;
        for (const keel::String &id : captures) {
            names += (names.empty() ? "" : ", ") + ("\"" + id + "\"");
            vals  += (vals.empty() ? "" : ", ") + ("numkit_rt::val::scalar(" + cppIdent(id) + ")");
        }
        return "numkit_rt::make_closure_captured(\"" + esc + "\", {" + names + "}, {" + vals + "})";
    }
    case NodeType::MATRIX_LITERAL: {
        if (e.children.empty())
            return keel::String::from("numkit_rt::val::matrix(nullptr, 0, 0)");
        const keel::usize R = e.children.size();
        const keel::usize C = e.children[0] ? e.children[0]->children.size() : 0;
        if (C == 0)
            return keel::String::from("numkit_rt::val::matrix(nullptr, 0, 0)");
        bool rectDoubleScalar = true;
        for (const auto &rowN : e.children) {
            if (!rowN || rowN->children.size() != C) {
                rectDoubleScalar = false;
                break;
            }
            for (const auto &el : rowN->children) {
                if (!el) unsupported("Dynamic tier: null matrix element");
                const AbstractValue ev = inferExpr(*el, types_, reg_, classes_);
                if (!ev.type.isConcrete() || !ev.type.shape.isScalar()
                    || ev.type.dtype != ValueType::DOUBLE) {
                    rectDoubleScalar = false;
                    break;
                }
            }
            if (!rectDoubleScalar) break;
        }
        if (!rectDoubleScalar) {
            keel::String rowVals;
            for (const auto &rowN : e.children) {
                if (!rowN || rowN->children.empty())
                    unsupported("Dynamic tier: empty matrix row");
                keel::String rowExpr;
                if (rowN->children.size() == 1) {
                    rowExpr = emitDynamicExpr(*rowN->children[0]);
                } else {
                    keel::String cols;
                    for (const auto &el : rowN->children) {
                        if (!el) unsupported("Dynamic tier: null matrix element");
                        cols += (cols.empty() ? "" : ", ") + emitDynamicExpr(*el);
                    }
                    rowExpr = "numkit_rt::call_dynv(\"horzcat\", {" + cols + "})";
                }
                rowVals += (rowVals.empty() ? "" : ", ") + rowExpr;
            }
            if (e.children.size() == 1) return rowVals;
            return "numkit_rt::call_dynv(\"vertcat\", {" + rowVals + "})";
        }
        keel::String elems;
        for (keel::usize c = 0; c < C; ++c) {
            for (keel::usize r = 0; r < R; ++r) {
                if (!elems.empty()) elems += ", ";
                elems += emitExpr(*e.children[r]->children[c]);
            }
        }
        return "([&]() { const double _numkit_m[] = {" + elems
               + "}; return numkit_rt::val::matrix(_numkit_m, " + toStr(R) + ", "
               + toStr(C) + "); }())";
    }
    default:
        unsupported("Dynamic tier: expression node kind");
    }
}

keel::String Emitter::emitCondition(const ASTNode &c)
{
    const AbstractValue cv = inferExpr(c, types_, reg_, classes_);
    // Dynamic tier (DESIGN.md §10 C1): a Dynamic condition reduces to MATLAB
    // truthiness via the runtime — the non-poisoning sink that lets an
    // un-typeable value steer control flow while the branches stay typed.
    if (bridge_ && cv.type.isDynamic())
        return emitDynamicExpr(c) + ".truth()";
    return emitExpr(c);
}

keel::String Emitter::emitBuiltinCall(keel::StringRef name, const ASTNode &call)
{
    const keel::usize nargs = call.children.size() - 1;

    // numel / length / ndims of an array variable (or struct array field). 1-D: the length
    // companion. 2-D: numel = rows*cols; length = max(rows,cols). N-D: product / max of dims.
    if ((name == "numel" || name == "length" || name == "ndims") && nargs == 1) {
        const keel::String arrVar = resolveArrayVar(*call.children[1]);
        if (!arrVar.empty()) {
            const ArrayInfo &ai = arrayAt(arrVar);
            if (name == "ndims")
                return "static_cast<double>("
                       + toStr(ai.isND ? ai.ndDims.size() : keel::usize{2}) + ")";
            if (ai.isND) {
                keel::String e = ai.ndDims[0].clone();
                for (keel::usize i = 1; i < ai.ndDims.size(); ++i)
                    e = name == "numel" ? (e + " * " + ai.ndDims[i])
                                        : ("(" + e + " > " + ai.ndDims[i] + " ? " + e + " : "
                                           + ai.ndDims[i] + ")");  // length = max dim
                return "static_cast<double>(" + e + ")";
            }
            if (!ai.is2D)
                return "static_cast<double>(" + ai.lenVar + ")";
            if (name == "numel")
                return "static_cast<double>(" + ai.rowsVar + " * " + ai.colsVar + ")";
            return "static_cast<double>(" + ai.rowsVar + " > " + ai.colsVar + " ? " + ai.rowsVar
                   + " : " + ai.colsVar + ")";  // length = max(rows, cols)
        }
    }

    // Type/shape query predicates -> a LOGICAL scalar. Pure expressions (no loop /
    // no bridge) -> they compose in any context, incl. an `if` condition.
    //   isempty(x)  : numel == 0   (a scalar is never empty   -> "false")
    //   isscalar(x) : numel == 1   (a scalar has one element  -> "true")
    // An array var lowers to a numel compare (1-D length, 2-D rows*cols, N-D
    // product of dims); a scalar operand to a compile-time constant. A non-array /
    // non-scalar (Dynamic) arg falls through to the boundary (refuse, never
    // miscompile).
    if ((name == "isempty" || name == "isscalar") && nargs == 1) {
        const ASTNode    &arg    = *call.children[1];
        const keel::StringRef cmp    = name == "isempty" ? ") == 0)" : ") == 1)";
        const keel::String arrVar = resolveArrayVar(arg);
        if (!arrVar.empty()) {
            const ArrayInfo &ai = arrayAt(arrVar);
            keel::String     n  = ai.lenVar.clone();
            if (ai.isND) {
                n = ai.ndDims[0].clone();
                for (keel::usize i = 1; i < ai.ndDims.size(); ++i) n += " * " + ai.ndDims[i];
            } else if (ai.is2D) {
                n = ai.rowsVar + " * " + ai.colsVar;
            }
            return "((" + n + cmp;
        }
        if (inferExpr(arg, types_, reg_, classes_).type.shape.kind == ShapeKind::Scalar)
            return keel::String::from(name == "isempty" ? "false" : "true");
    }

    // isreal(x): true iff x has no imaginary part. A codegen value's complexity is
    // fixed by its STATIC dtype, so this is a compile-time constant -- a COMPLEX
    // operand -> "false", any other concrete dtype -> "true". A Dynamic arg falls
    // through to the boundary.
    if (name == "isreal" && nargs == 1) {
        const InferredType at = inferExpr(*call.children[1], types_, reg_, classes_).type;
        if (at.isConcrete())
            return keel::String::from(
                (at.dtype == ValueType::COMPLEX || at.dtype == ValueType::COMPLEX_SINGLE)
                    ? "false"
                    : "true");
    }

    // isrow / iscolumn / isvector: 2-D orientation predicates -> a LOGICAL scalar.
    if ((name == "isrow" || name == "iscolumn" || name == "isvector") && nargs == 1) {
        const ASTNode    &arg    = *call.children[1];
        const keel::String arrVar = resolveArrayVar(arg);
        if (!arrVar.empty()) {
            const ArrayInfo &ai = arrayAt(arrVar);
            if (ai.isND)
                return keel::String::from("false");  // ndims >= 3 -> not a row / column / vector
            if (ai.is2D) {
                if (name == "isrow")    return "((" + ai.rowsVar + ") == 1)";
                if (name == "iscolumn") return "((" + ai.colsVar + ") == 1)";
                return "((" + ai.rowsVar + ") == 1 || (" + ai.colsVar + ") == 1)";
            }
            if (ai.isEmpty0x0)
                return keel::String::from("false");
            if (name == "isvector")
                return keel::String::from("true");  // a 1-D buffer is always a vector
            if (ai.orient == VecOrient::Row)
                return name == "isrow" ? keel::String::from("true") : ("(" + ai.lenVar + " == 1)");
            if (ai.orient == VecOrient::Col)
                return name == "iscolumn" ? keel::String::from("true") : ("(" + ai.lenVar + " == 1)");
            // orientation erased -> can't decide isrow/iscolumn -> fall through (boundary)
        } else if (inferExpr(arg, types_, reg_, classes_).type.shape.kind == ShapeKind::Scalar) {
            return keel::String::from("true");  // a 1x1 scalar is a row, a column, and a vector
        }
    }

    // dtype-classification predicates -> a LOGICAL scalar. A codegen value's dtype
    // is STATIC, so each is a compile-time constant from the operand's dtype:
    //   isnumeric : float (double/single) | integer (int*/uint*) | complex
    //   isfloat   : double | single | complex
    //   isinteger : int* | uint*
    //   ischar    : char        islogical : logical
    // A Dynamic arg falls through to the boundary (refuse, never miscompile).
    if ((name == "isnumeric" || name == "isfloat" || name == "isinteger"
         || name == "ischar" || name == "islogical")
        && nargs == 1) {
        const InferredType at = inferExpr(*call.children[1], types_, reg_, classes_).type;
        if (at.isConcrete()) {
            const ValueType dt = at.dtype;
            bool             v;
            if (name == "isnumeric")
                v = isIntegerType(dt) || isFloatType(dt) || dt == ValueType::COMPLEX
                    || dt == ValueType::COMPLEX_SINGLE;
            else if (name == "isfloat")
                v = isFloatType(dt) || dt == ValueType::COMPLEX || dt == ValueType::COMPLEX_SINGLE;
            else if (name == "isinteger")
                v = isIntegerType(dt);
            else if (name == "ischar")
                v = dt == ValueType::CHAR;
            else  // islogical
                v = dt == ValueType::LOGICAL;
            return keel::String::from(v ? "true" : "false");
        }
    }

    // size(A, dim) with a compile-time literal dim: the dim's size (2-D
    // rows/cols, N-D the dim, out-of-range -> 1).
    if (name == "size" && nargs == 2 && call.children[2]->type == NodeType::NUMBER_LITERAL) {
        const keel::String arrVar = resolveArrayVar(*call.children[1]);
        if (!arrVar.empty()) {
            const ArrayInfo &ai  = arrayAt(arrVar);
            const keel::f64     kd  = call.children[2]->numValue;
            const auto       k   = keel::as<keel::usize>(kd);
            const bool       kok = kd >= 1.0 && keel::as<keel::f64>(k) == kd;
            if (kok && ai.isEmpty0x0)
                return keel::String::from(k <= 2u ? "0.0" : "1.0");
            if (kok && (ai.isND || ai.is2D || ai.orient != VecOrient::Unknown)) {
                const keel::usize aRank = ai.isND ? ai.ndDims.size() : (ai.is2D ? 2u : 2u);
                if (hasPermView() && !ai.isLocal && (ai.is2D || ai.isND)
                    && aRank == permView_.size() && k >= 1u && k <= permView_.size()) {
                    return "static_cast<double>(" + dimExpr(ai, permView_[k - 1u]) + ")";
                }
                return "static_cast<double>(" + dimExpr(ai, k - 1) + ")";
            }
        }
    }

    // Complex accessors: real/imag/angle/conj (scalar). std::real / std::imag /
    // std::arg accept both double and complex; conj of a REAL value is the
    // identity (std::conj(double) would return a std::complex, mismatching the
    // real-preserving transfer), so emit the bare value there.
    if (nargs == 1
        && (name == "real" || name == "imag" || name == "angle" || name == "conj")) {
        const keel::String arg = emitExpr(*call.children[1]);
        if (name == "real")  return "std::real(" + arg + ")";
        if (name == "imag")  return "std::imag(" + arg + ")";
        if (name == "angle") return "std::arg(" + arg + ")";
        const ValueType adt = inferExpr(*call.children[1], types_, reg_, classes_).type.dtype;
        return (adt == ValueType::COMPLEX || adt == ValueType::COMPLEX_SINGLE)
                   ? ("std::conj(" + arg + ")")
                   : ("(" + arg + ")");  // conj
    }

    // deg2rad / rad2deg: a real scalar scaling. No std:: fn -> emit nk's exact
    // constant (misc.cpp: x * k, k computed from these literals as pi/180 or 180/pi) so
    // it is bit-identical to the interpreter. Typed scalar-only (realScalarMathUnary-
    // Transfer); an array / complex arg is Dynamic -> bridged.
    if (nargs == 1 && (name == "deg2rad" || name == "rad2deg")) {
        const keel::String x = emitExpr(*call.children[1]);
        return name == "deg2rad" ? "((" + x + ") * (3.14159265358979323846 / 180.0))"
                                 : "((" + x + ") * (180.0 / 3.14159265358979323846))";
    }

    if (!elementCtx_.empty() && !elementRows_.empty() && !elementCols_.empty()
        && (nargs == 1 || nargs == 2) && (name == "zeros" || name == "ones")) {
        auto dimArg = [&](const ASTNode &n) -> keel::String {
            if (n.type == NodeType::NUMBER_LITERAL && n.numValue >= 0.0
                && keel::floor(n.numValue) == n.numValue)
                return toStr(keel::as<keel::usize>(n.numValue));
            return "numkit_rt::dim(" + emitExpr(n) + ")";
        };
        const keel::String    rExpr = dimArg(*call.children[1]);
        const keel::String    cExpr = nargs == 2 ? dimArg(*call.children[2]) : rExpr.clone();
        const keel::StringRef val   = name == "zeros" ? "0.0" : "1.0";
        if (rExpr == elementRows_ && cExpr == elementCols_) return keel::String::from(val);
        return "([&]() -> double { if ((" + rExpr + ") != (" + elementRows_ + ") || (" + cExpr
               + ") != (" + elementCols_
               + ")) throw std::out_of_range(\"numkit: array dimensions must match\"); return " + val
               + "; }())";
    }

    // sign(x): MATLAB's signum for a REAL operand -> 1 / -1 / 0, with sign(0)=0 and
    // sign(NaN)=NaN. Not a std:: fn; inline via a single-eval IIFE. realOnlyMathUnary-
    // Transfer types sign for real DOUBLE/SINGLE only (complex -> Dynamic -> bridged), so
    // the operand here is always real. Lights up the scalar form AND the elementwise fill
    // (collectElementwise recognises sign), e.g. C = sign(A).
    if (nargs == 1 && name == "sign") {
        const keel::String x = emitExpr(*call.children[1]);
        return "([](double _numkit_x){ return _numkit_x > 0.0 ? 1.0 : (_numkit_x < 0.0 ? -1.0 "
               ": (_numkit_x != _numkit_x ? _numkit_x : 0.0)); })(" + x + ")";
    }

    // any(<expr>) / all(<expr>) over a single 1-D array -> a LOGICAL scalar, as an IIFE so it
    // works in ANY expression position (an if-condition, a sub-expression, a whole rhs):
    // any short-circuits to true on the first nonzero, all to false on the first zero. EXACT +
    // order-independent. The arg is FUSED (elementCtx_ makes the whole array emit arr[_numkit_aa_i]
    // -- a fresh loop var, save/restore so a nesting fusion is unaffected). SINGLE-array 1-D
    // elementwise only; a 2-D any(A) is column-wise (a ROW VECTOR, not a scalar -> the scalar
    // gate fails -> bridged). A bare-VAR arg works too (collectElementwise of a whole array).
    auto resolveBareColonVec = [&](const ASTNode &arg, keel::String &outArr,
                                   keel::String &outNumel) -> bool {
        if (arg.type != NodeType::CALL || arg.children.size() != 2 || !arg.children[0]
            || !arg.children[1] || arg.children[1]->type != NodeType::COLON_EXPR
            || !arg.children[1]->children.empty())
            return false;
        outArr = resolveArrayVar(*arg.children[0]);
        if (outArr.empty()) return false;
        const ArrayInfo &ca = arrayAt(outArr);
        if (ca.isND) {
            outNumel = ca.ndDims[0].clone();
            for (keel::usize i = 1; i < ca.ndDims.size(); ++i) outNumel += " * " + ca.ndDims[i];
        } else if (ca.is2D) {
            outNumel = ca.rowsVar + " * " + ca.colsVar;
        } else {
            outNumel = ca.lenVar.clone();
        }
        return true;
    };

    if (nargs == 1 && (name == "any" || name == "all")) {
        keel::String colonArr, colonNumel;
        if (resolveBareColonVec(*call.children[1], colonArr, colonNumel)
            && arrayAt(colonArr).dtype != ValueType::COMPLEX
            && arrayAt(colonArr).dtype != ValueType::COMPLEX_SINGLE
            && inferExpr(call, types_, reg_, classes_).type.shape.isScalar()) {
            const ArrayInfo &ca    = arrayAt(colonArr);
            const bool       isAny = name == "any";
            return "([&]() -> bool { const std::size_t _numkit_n = (" + colonNumel
                   + "); for (std::size_t _numkit_aa_i = 0; _numkit_aa_i < _numkit_n; ++_numkit_aa_i) if (("
                   + ca.dataExpr + "[_numkit_aa_i]) "
                   + (isAny ? "!= 0) return true; return false; }())"
                            : "== 0) return false; return true; }())");
        }
        keel::HashSet<keel::String> srcArrays;
        const bool            pureEw = collectElementwise(*call.children[1], srcArrays);
        if (pureEw && srcArrays.size() == 1 && !arrayAt(*srcArrays.begin()).is2D
            && !arrayAt(*srcArrays.begin()).isND
            && inferExpr(call, types_, reg_, classes_).type.shape.isScalar()) {
            const ArrayInfo  &ba       = arrayAt(*srcArrays.begin());
            const bool        isAny    = name == "any";
            keel::String      saved     = keel::move(elementCtx_);
            keel::String      savedRows = keel::move(elementRows_);
            keel::String      savedCols = keel::move(elementCols_);
            auto              savedMap  = keel::move(elementIdxMap_);
            elementIdxMap_.clear();
            elementRows_               = ba.orient == VecOrient::Col ? ba.lenVar.clone() : keel::String::from("1");
            elementCols_               = ba.orient == VecOrient::Row ? ba.lenVar.clone() : keel::String::from("1");
            elementCtx_.assign("_numkit_aa_i");  // whole array in the arg -> arr[_numkit_aa_i]
            const keel::String maskExpr = emitExpr(*call.children[1]);
            elementCtx_                = keel::move(saved);
            elementRows_               = keel::move(savedRows);
            elementCols_               = keel::move(savedCols);
            elementIdxMap_             = keel::move(savedMap);
            return "([&]() -> bool { for (std::size_t _numkit_aa_i = 0; _numkit_aa_i < (" + ba.lenVar
                   + "); ++_numkit_aa_i) if ((" + maskExpr + ") "
                   + (isAny ? "!= 0) return true; return false; }())"
                            : "== 0) return false; return true; }())");
        }
    }

    // min(<expr>) / max(<expr>) over a single 1-D DOUBLE array (or A(:) on any non-complex
    // 1D/2D/ND array) -> a scalar, as an IIFE (works in any expr position).
    if (nargs == 1 && (name == "min" || name == "max")) {
        keel::String colonArr, colonNumel;
        if (resolveBareColonVec(*call.children[1], colonArr, colonNumel)
            && arrayAt(colonArr).dtype != ValueType::COMPLEX
            && arrayAt(colonArr).dtype != ValueType::COMPLEX_SINGLE
            && inferExpr(call, types_, reg_, classes_).type.shape.isScalar()) {
            const ArrayInfo      &ca        = arrayAt(colonArr);
            const keel::String    cType     = cppScalarType(ca.dtype);
            const keel::StringRef cmp       = name == "max" ? ">" : "<";
            const bool            isFloat   = ca.dtype == ValueType::DOUBLE || ca.dtype == ValueType::SINGLE;
            const keel::StringRef nanClause = isFloat ? " || _numkit_acc != _numkit_acc" : "";
            return "([&]() -> " + cType + " { const std::size_t _numkit_n = (" + colonNumel
                   + "); if (_numkit_n == 0) throw std::out_of_range(\"numkit: min/max of empty array requires array output\"); "
                   + cType + " _numkit_acc = " + ca.dataExpr
                   + "[0]; for (std::size_t _numkit_aa_i = 1; _numkit_aa_i < _numkit_n; ++_numkit_aa_i) { "
                   + cType + " _numkit_v = " + ca.dataExpr + "[_numkit_aa_i]; if (_numkit_v " + cmp
                   + " _numkit_acc" + nanClause + ") _numkit_acc = _numkit_v; } return _numkit_acc; }())";
        }
        keel::HashSet<keel::String> srcArrays;
        const bool            pureEw = collectElementwise(*call.children[1], srcArrays);
        if (pureEw && srcArrays.size() == 1 && !arrayAt(*srcArrays.begin()).is2D
            && !arrayAt(*srcArrays.begin()).isND
            && arrayAt(*srcArrays.begin()).dtype == ValueType::DOUBLE
            && inferExpr(call, types_, reg_, classes_).type.shape.isScalar()) {
            const ArrayInfo     &ba       = arrayAt(*srcArrays.begin());
            const keel::StringRef cmp     = name == "max" ? ">" : "<";
            keel::String         saved     = keel::move(elementCtx_);
            keel::String         savedRows = keel::move(elementRows_);
            keel::String         savedCols = keel::move(elementCols_);
            auto                 savedMap  = keel::move(elementIdxMap_);
            elementIdxMap_.clear();
            elementRows_               = ba.orient == VecOrient::Col ? ba.lenVar.clone() : keel::String::from("1");
            elementCols_               = ba.orient == VecOrient::Row ? ba.lenVar.clone() : keel::String::from("1");
            elementCtx_.assign("0");  // seed: expr at element 0
            const keel::String seed     = emitExpr(*call.children[1]);
            elementCtx_.assign("_numkit_aa_i");  // body: expr at the loop index
            const keel::String bodyE    = emitExpr(*call.children[1]);
            elementCtx_                = keel::move(saved);
            elementRows_               = keel::move(savedRows);
            elementCols_               = keel::move(savedCols);
            elementIdxMap_             = keel::move(savedMap);
            return "([&]() -> double { if ((" + ba.lenVar
                   + ") == 0) throw std::out_of_range(\"numkit: min/max of empty array requires array output\"); double _numkit_acc = ("
                   + seed + "); for (std::size_t _numkit_aa_i = 1; _numkit_aa_i < (" + ba.lenVar
                   + "); ++_numkit_aa_i) { double _numkit_v = (" + bodyE + "); if (_numkit_v " + cmp
                   + " _numkit_acc || _numkit_acc != _numkit_acc) _numkit_acc = _numkit_v; } return _numkit_acc; }())";
        }
    }

    if (!bridge_ && nargs == 1 && (name == "sum" || name == "prod" || name == "mean")) {
        keel::String colonArr, colonNumel;
        if (resolveBareColonVec(*call.children[1], colonArr, colonNumel)
            && arrayAt(colonArr).dtype == ValueType::DOUBLE
            && inferExpr(call, types_, reg_, classes_).type.shape.isScalar()) {
            const ArrayInfo      &ca     = arrayAt(colonArr);
            const bool            isProd = name == "prod";
            const bool            isMean = name == "mean";
            const keel::StringRef init   = isProd ? "1.0" : "0.0";
            const keel::StringRef op     = isProd ? "*=" : "+=";
            const keel::StringRef ret    = isMean
                                               ? "_numkit_acc / static_cast<double>(_numkit_n)"
                                               : "_numkit_acc";
            return "([&]() -> double { const std::size_t _numkit_n = (" + colonNumel
                   + "); double _numkit_acc = " + init
                   + "; for (std::size_t _numkit_aa_i = 0; _numkit_aa_i < _numkit_n; ++_numkit_aa_i) { _numkit_acc "
                   + op + " " + ca.dataExpr + "[_numkit_aa_i]; } return " + ret + "; }())";
        }
        keel::HashSet<keel::String> srcArrays;
        const bool            pureEw = collectElementwise(*call.children[1], srcArrays);
        if (pureEw && srcArrays.size() == 1 && !arrayAt(*srcArrays.begin()).is2D
            && !arrayAt(*srcArrays.begin()).isND
            && arrayAt(*srcArrays.begin()).dtype == ValueType::DOUBLE
            && inferExpr(call, types_, reg_, classes_).type.shape.isScalar()) {
            const ArrayInfo  &ba       = arrayAt(*srcArrays.begin());
            const bool        isProd   = name == "prod";
            const bool        isMean   = name == "mean";
            keel::String      saved     = keel::move(elementCtx_);
            keel::String      savedRows = keel::move(elementRows_);
            keel::String      savedCols = keel::move(elementCols_);
            auto              savedMap  = keel::move(elementIdxMap_);
            elementIdxMap_.clear();
            elementRows_               = ba.orient == VecOrient::Col ? ba.lenVar.clone() : keel::String::from("1");
            elementCols_               = ba.orient == VecOrient::Row ? ba.lenVar.clone() : keel::String::from("1");
            elementCtx_.assign("_numkit_aa_i");
            const keel::String bodyE    = emitExpr(*call.children[1]);
            elementCtx_                = keel::move(saved);
            elementRows_               = keel::move(savedRows);
            elementCols_               = keel::move(savedCols);
            elementIdxMap_             = keel::move(savedMap);
            const keel::StringRef init = isProd ? "1.0" : "0.0";
            const keel::StringRef op   = isProd ? "*=" : "+=";
            const keel::String    ret  = isMean
                                             ? ("_numkit_acc / static_cast<double>(" + ba.lenVar + ")")
                                             : keel::String::from("_numkit_acc");
            return "([&]() -> double { double _numkit_acc = " + init
                   + "; for (std::size_t _numkit_aa_i = 0; _numkit_aa_i < (" + ba.lenVar
                   + "); ++_numkit_aa_i) { _numkit_acc " + op + " (" + bodyE
                   + "); } return " + ret + "; }())";
        }
    }

    // strcmp(a, b) in expression position (e.g. `if strcmp(mode, 'phase')`).
    if (name == "strcmp" && nargs == 2) {
        const ASTNode &a1 = *call.children[1];
        const ASTNode &a2 = *call.children[2];
        const bool l1 = (a1.type == NodeType::STRING_LITERAL || a1.type == NodeType::DQSTRING_LITERAL);
        const bool l2 = (a2.type == NodeType::STRING_LITERAL || a2.type == NodeType::DQSTRING_LITERAL);
        if (l1 && l2)
            return keel::String::from(a1.strValue == a2.strValue ? "true" : "false");
        const keel::String v1 = resolveArrayVar(a1);
        const keel::String v2 = resolveArrayVar(a2);
        const bool arr1 = !v1.empty() && !arrayAt(v1).is2D && !arrayAt(v1).isND;
        const bool arr2 = !v2.empty() && !arrayAt(v2).is2D && !arrayAt(v2).isND;
        if (arr1 && l2 && arrayAt(v1).dtype == ValueType::CHAR) {
            const ArrayInfo &A = arrayAt(v1);
            return "numkit_rt::char_eq_lit(" + A.dataExpr + ", " + A.lenVar + ", \""
                   + cEscapeUtf8(a2.strValue) + "\", " + toStr(a2.strValue.size()) + ")";
        }
        if (l1 && arr2 && arrayAt(v2).dtype == ValueType::CHAR) {
            const ArrayInfo &B = arrayAt(v2);
            return "numkit_rt::char_eq_lit(" + B.dataExpr + ", " + B.lenVar + ", \""
                   + cEscapeUtf8(a1.strValue) + "\", " + toStr(a1.strValue.size()) + ")";
        }
        if (arr1 && arr2 && arrayAt(v1).dtype == arrayAt(v2).dtype) {
            const ArrayInfo &A = arrayAt(v1);
            const ArrayInfo &B = arrayAt(v2);
            return "numkit_rt::arr_eq_1d(" + A.dataExpr + ", " + A.lenVar + ", " + B.dataExpr
                   + ", " + B.lenVar + ")";
        }
        const InferredType t1 = inferExpr(a1, types_, reg_, classes_).type;
        const InferredType t2 = inferExpr(a2, types_, reg_, classes_).type;
        if (t1.isConcrete() && t1.dtype == ValueType::CHAR && t1.shape.isScalar() && l2) {
            if (a2.strValue.size() != 1) return keel::String::from("false");
            return "((" + emitExpr(a1) + ") == std::uint16_t("
                   + toStr(keel::as<keel::u32>(keel::as<keel::u8>(a2.strValue[0]))) + "))";
        }
        if (l1 && t2.isConcrete() && t2.dtype == ValueType::CHAR && t2.shape.isScalar()) {
            if (a1.strValue.size() != 1) return keel::String::from("false");
            return "(std::uint16_t("
                   + toStr(keel::as<keel::u32>(keel::as<keel::u8>(a1.strValue[0]))) + ") == ("
                   + emitExpr(a2) + "))";
        }
    }

    {
        ValueType castVt = ValueType::EMPTY;
        if (nargs == 1 && numericCastTarget(name, castVt)) {
            const keel::String inner = emitExpr(*call.children[1]);
            if (castVt == ValueType::DOUBLE)
                return "numkit_rt::cast_double(" + inner + ")";
            if (castVt == ValueType::SINGLE)
                return "numkit_rt::cast_single(" + inner + ")";
            if (castVt == ValueType::LOGICAL)
                return "numkit_rt::to_logical(" + inner + ")";
            return "numkit_rt::sat_cast<" + cppScalarType(castVt) + ">(" + inner + ")";
        }
    }

    if (name == "complex" && (nargs == 1 || nargs == 2)) {
        const InferredType rt = inferExpr(call, types_, reg_, classes_).type;
        if (rt.isConcrete()
            && (rt.dtype == ValueType::COMPLEX || rt.dtype == ValueType::COMPLEX_SINGLE)) {
            const keel::StringRef rT =
                (rt.dtype == ValueType::COMPLEX_SINGLE) ? "float" : "double";
            if (nargs == 1)
                return "numkit_rt::make_cx1<" + rT + ">(" + emitExpr(*call.children[1]) + ")";
            return "numkit_rt::make_cx2<" + rT + ">(" + emitExpr(*call.children[1]) + ", "
                   + emitExpr(*call.children[2]) + ")";
        }
    }

    if (nargs == 1 && name == "sqrt" && inferExpr(call, types_, reg_, classes_).type.isConcrete())
        return "std::sqrt(" + emitExpr(*call.children[1]) + ")";

    if (nargs == 1)
        if (const keel::StringRef fn = unaryMathStd(name); !fn.empty())
            return keel::String::from("std::") + fn + "(" + emitExpr(*call.children[1]) + ")";

    if (nargs == 2)
        if (const keel::StringRef fn = binaryMathStd(name); !fn.empty())
            return keel::String::from("std::") + fn + "(" + emitExpr(*call.children[1]) + ", "
                   + emitExpr(*call.children[2]) + ")";

    // Bridged fallback (opt-in, DESIGN.md §6a): a builtin the emitter cannot
    // lower goes through the C-ABI to the runtime — but ONLY when inference
    // proves the result is an unboxed real scalar (Contract 2: the fast form
    // is emitted under a proven precondition; otherwise we still throw).
    if (bridge_) {
        const AbstractValue res = inferExpr(call, types_, reg_, classes_);
        if (res.type.isUnboxableScalar() && res.type.dtype != ValueType::COMPLEX
            && res.type.dtype != ValueType::COMPLEX_SINGLE) {
            bool allScalarArgs = true;
            for (keel::usize i = 1; i < call.children.size(); ++i) {
                const InferredType at = inferExpr(*call.children[i], types_, reg_, classes_).type;
                if (!isUnboxableScalarType(at) || at.dtype == ValueType::COMPLEX
                    || at.dtype == ValueType::COMPLEX_SINGLE) {
                    allScalarArgs = false;
                    break;
                }
            }
            if (allScalarArgs) {
                keel::String out = "numkit_rt::bridge_scalar(\"" + name + "\", {";
                for (keel::usize i = 1; i < call.children.size(); ++i)
                    out += (i > 1 ? ", " : "") + emitExpr(*call.children[i]);
                out += "})";
                return out;
            }
            keel::String dynArgs;
            for (keel::usize i = 1; i < call.children.size(); ++i)
                dynArgs += (i > 1 ? ", " : "") + emitDynamicExpr(*call.children[i]);
            const keel::StringRef unbox =
                res.type.dtype == ValueType::LOGICAL ? ".truth()" : ".to_scalar()";
            return "numkit_rt::call_dynv(\"" + name + "\", {" + dynArgs + "})" + unbox;
        }
    }

    unsupported("builtin call '" + name + "' (arity " + toStr(nargs) + ")");
}

void Emitter::appendStructCallArgs(keel::StringRef prefix, const StructLayout &layout,
                                   keel::String &argList)
{
    for (const auto &f : layout.fields) {
        const keel::String   fld = prefix + "_" + f.first;
        const InferredType &ft  = f.second;
        if (isUnboxableScalarType(ft) || ft.isObject()) {
            if (!argList.empty()) argList += ", ";
            argList += cppIdent(fld);
        } else if (is2DMatrixType(ft) && isArrayVar(fld)) {
            const ArrayInfo     &ai     = arrayAt(fld);
            const StrPair       *alias  = callAliasInputs_.get(fld);
            const keel::StringRef ptr   = alias ? alias->first.as_ref() : ai.dataExpr.as_ref();
            if (!argList.empty()) argList += ", ";
            argList += ptr + ", " + ai.rowsVar + ", " + ai.colsVar;
        } else if (ft.isConcrete() && ft.shape.isNDims() && isArrayVar(fld)) {
            const ArrayInfo     &ai     = arrayAt(fld);
            const StrPair       *alias  = callAliasInputs_.get(fld);
            const keel::StringRef ptr   = alias ? alias->first.as_ref() : ai.dataExpr.as_ref();
            if (!argList.empty()) argList += ", ";
            argList += ptr;
            for (const keel::String &dv : ai.ndDims) argList += ", " + dv;
        } else if (isBufferArrayType(ft) && isArrayVar(fld)) {
            const ArrayInfo     &ai     = arrayAt(fld);
            const StrPair       *alias  = callAliasInputs_.get(fld);
            const keel::StringRef ptr   = alias ? alias->first.as_ref() : ai.dataExpr.as_ref();
            const keel::StringRef len   = alias ? alias->second.as_ref() : ai.lenVar.as_ref();
            if (!argList.empty()) argList += ", ";
            argList += ptr + ", " + len;
        } else if (ft.isStruct() && ft.structLayout && !ft.structLayout->fields.empty()) {
            appendStructCallArgs(fld, *ft.structLayout, argList);
        } else {
            unsupported("struct call argument field '" + fld + "' has an unsupported type");
        }
    }
}

void Emitter::appendStructOutArgs(keel::StringRef prefix, const StructLayout &layout,
                                  keel::String &argList)
{
    for (const auto &f : layout.fields) {
        const keel::String   fld = prefix + "_" + f.first;
        const InferredType &ft  = f.second;
        if (isUnboxableScalarType(ft) || ft.isObject() || isBufferArrayType(ft)) {
            if (!argList.empty()) argList += ", ";
            argList += cppIdent(fld);
            types_.set(fld, {ft, ConstVal::unknown()});
        } else if (ft.isStruct() && ft.structLayout && !ft.structLayout->fields.empty()) {
            types_.set(fld, {ft, ConstVal::unknown()});
            appendStructOutArgs(fld, *ft.structLayout, argList);
        } else {
            unsupported("struct-return field '" + fld + "' has an unsupported type");
        }
    }
}

void Emitter::collectStructOutRefArrays(keel::StringRef prefix, const StructLayout &layout,
                                        keel::HashSet<keel::String> &out) const
{
    for (const auto &f : layout.fields) {
        const keel::String   fld = prefix + "_" + f.first;
        const InferredType &ft  = f.second;
        if (isBufferArrayType(ft) && isArrayVar(fld)) {
            out.insert(fld.clone());
        } else if (ft.isStruct() && ft.structLayout) {
            collectStructOutRefArrays(fld, *ft.structLayout, out);
        }
    }
}

void Emitter::prepareCallInputAliases(const ASTNode &call, keel::usize firstArgIdx,
                                      const keel::HashSet<keel::String> &outRefArrays,
                                      keel::Array<keel::String> &aliasDecls)
{
    callAliasInputs_.clear();
    if (outRefArrays.empty()) return;
    auto aliasOne = [&](keel::StringRef arrVar) {
        if (!outRefArrays.contains(arrVar) || callAliasInputs_.contains(arrVar)) return;
        const ArrayInfo &ai = arrayAt(arrVar);
        if (!ai.isLocal) return;
        const keel::String tmp = "_numkit_in_alias_" + toStr(aliasCounter_++);
        aliasDecls.push_back("const auto " + tmp + " = " + cppIdent(arrVar) + ";");
        callAliasInputs_.put(keel::String::from(arrVar), StrPair(tmp + ".data()", tmp + ".size()"));
    };
    auto walkStructIn = [&](auto &self, keel::StringRef prefix,
                            const StructLayout &layout) -> void {
        for (const auto &f : layout.fields) {
            const keel::String   fld = prefix + "_" + f.first;
            const InferredType &ft  = f.second;
            if (isBufferArrayType(ft) && isArrayVar(fld)) {
                aliasOne(fld);
            } else if (ft.isStruct() && ft.structLayout) {
                self(self, fld, *ft.structLayout);
            }
        }
    };
    for (keel::usize i = firstArgIdx; i < call.children.size(); ++i) {
        const ASTNode      &arg    = *call.children[i];
        const keel::String  arrVar = resolveArrayVar(arg);
        const AbstractValue av     = inferExpr(arg, types_, reg_, classes_);
        if (!arrVar.empty()) {
            aliasOne(arrVar);
        } else if (av.type.isStruct() && av.type.structLayout) {
            keel::String prefix;
            if (arg.type == NodeType::IDENTIFIER)
                prefix = "_numkit_fld_" + arg.strValue;
            else if (arg.type == NodeType::FIELD_ACCESS
                     || arg.type == NodeType::DYNAMIC_FIELD_ACCESS)
                prefix = structFieldLocal(arg);
            if (!prefix.empty()) walkStructIn(walkStructIn, prefix, *av.type.structLayout);
        }
    }
}

void Emitter::appendIgnoreOutArg(keel::StringRef tmpName, const InferredType &ot,
                                 keel::Array<keel::String> &ignoreDecls, keel::String &argList)
{
    if (isUnboxableScalarType(ot)) {
        ignoreDecls.push_back(cppScalarType(ot.dtype) + " " + tmpName + " = "
                              + zeroLiteral(ot.dtype) + ";");
        if (!argList.empty()) argList += ", ";
        argList += tmpName;
    } else if (ot.isObject()) {
        const ClassInfo *oci = classes_ ? classes_->byId(ot.classId) : nullptr;
        if (!oci) unsupported("ignored object output with no class registry");
        const keel::String clsName = cppGlobalIdent(oci->name);
        ignoreDecls.push_back(oci->isHandle ? ("numkit_rt::handle<" + clsName + "> " + tmpName + ";")
                                            : (clsName + " " + tmpName + "{};"));
        if (!argList.empty()) argList += ", ";
        argList += tmpName;
    } else if (isBufferArrayType(ot)) {
        ignoreDecls.push_back("std::vector<" + cppArrayElemType(ot.dtype) + "> " + tmpName + ";");
        if (!argList.empty()) argList += ", ";
        argList += tmpName;
    } else if (ot.isStruct() && ot.structLayout && !ot.structLayout->fields.empty()) {
        for (const auto &f : ot.structLayout->fields)
            appendIgnoreOutArg(tmpName + "_" + f.first, f.second, ignoreDecls, argList);
    } else {
        unsupported("ignored / unrequested multi-output has an unsupported type");
    }
}

void Emitter::emitStructCopy(keel::StringRef dstPrefix, keel::StringRef srcPrefix,
                             const StructLayout &layout)
{
    for (const auto &f : layout.fields) {
        const keel::String   dstFld = dstPrefix + "_" + f.first;
        const keel::String   srcFld = srcPrefix + "_" + f.first;
        const InferredType &ft     = f.second;
        if (isUnboxableScalarType(ft) || ft.isObject()) {
            line(cppIdent(dstFld) + " = " + cppIdent(srcFld) + ";");
            types_.set(dstFld, {ft, ConstVal::unknown()});
        } else if (isBufferArrayType(ft) && isArrayVar(dstFld) && isArrayVar(srcFld)) {
            const ArrayInfo &A = arrayAt(srcFld);
            const ArrayInfo &B = arrayAt(dstFld);
            keel::String     numel;
            if (A.isND) {
                numel = A.ndDims[0].clone();
                for (keel::usize i = 1; i < A.ndDims.size(); ++i) numel += " * " + A.ndDims[i];
            } else if (A.is2D) {
                numel = A.rowsVar + " * " + A.colsVar;
            } else {
                numel = A.lenVar.clone();
            }
            if (B.isND && B.ndRuntimeLocal)
                for (keel::usize k = 0; k < B.ndDims.size(); ++k)
                    line(B.ndDims[k] + " = " + dimExpr(A, k) + ";");
            line(cppIdent(dstFld) + ".assign(" + A.dataExpr + ", " + A.dataExpr + " + (" + numel + "));");
            types_.set(dstFld, {ft, ConstVal::unknown()});
        } else if (ft.isStruct() && ft.structLayout) {
            types_.set(dstFld, {ft, ConstVal::unknown()});
            emitStructCopy(dstFld, srcFld, *ft.structLayout);
        } else {
            unsupported("struct copy field '" + dstFld + "' has an unsupported type");
        }
    }
}

keel::String Emitter::emitMultiCallExpr(keel::StringRef mangled, keel::StringRef argList,
                                        keel::ArrayRef<InferredType> outs)
{
    if (outs.empty()) unsupported("multi-output call with no outputs");
    const InferredType &out0        = outs[0];
    const bool          out0ByValue = isByValueReturnArrayType(out0);
    keel::String        retCpp;
    if (isUnboxableScalarType(out0))
        retCpp = cppScalarType(out0.dtype);
    else if (out0.isObject())
        retCpp = cppObjectType(out0.classId, classes_);
    else if (out0ByValue)
        retCpp = "std::vector<" + cppArrayElemType(out0.dtype) + ">";
    else
        unsupported("expression-context multi-output call '" + mangled
                    + "' requires a scalar, object, or by-value array first output");

    const keel::i32                id       = multiCallCounter_++;
    keel::String             callArgs = keel::String::from(argList);
    keel::Array<keel::String> decls;
    const keel::String       out0Tmp  = "_numkit_mc_" + toStr(id) + "_0";
    for (keel::usize i = (out0ByValue ? 1 : 0); i < outs.size(); ++i) {
        const keel::String tmp = "_numkit_mc_" + toStr(id) + "_" + toStr(i);
        appendIgnoreOutArg(tmp, outs[i], decls, callArgs);
    }
    keel::String joinedDecls;
    for (const keel::String &d : decls) joinedDecls += d + " ";
    if (out0ByValue)
        return "([&]() -> " + retCpp + " { " + joinedDecls + "return " + mangled + "(" + callArgs
               + "); }())";
    return "([&]() -> " + retCpp + " { " + joinedDecls + mangled + "(" + callArgs + "); return "
           + out0Tmp + "; }())";
}

// Append one interprocedural call argument: a scalar or object is passed by
// value (one C++ arg); an array VARIABLE is passed as `ptr, len` / `ptr, rows, cols` /
// `ptr, d0, ...`; a struct is recursively exploded into its field arguments.
void Emitter::appendCallArg(const ASTNode &arg, keel::Array<InferredType> &argTypes,
                            keel::String &argList)
{
    const AbstractValue av     = inferExpr(arg, types_, reg_, classes_);
    const keel::String  arrVar = resolveArrayVar(arg);
    if (isUnboxableScalarType(av.type) || av.type.isObject()) {
        if (!argList.empty()) argList += ", ";
        argList += emitExpr(arg);
    } else if (is2DMatrixType(av.type) && !arrVar.empty()) {
        const ArrayInfo      &ai    = arrayAt(arrVar);
        const StrPair        *alias = callAliasInputs_.get(arrVar);
        const keel::StringRef ptr   = alias ? alias->first.as_ref() : ai.dataExpr.as_ref();
        if (!argList.empty()) argList += ", ";
        argList += ptr + ", " + ai.rowsVar + ", " + ai.colsVar;
    } else if (av.type.isConcrete() && av.type.shape.isNDims() && !arrVar.empty()) {
        const ArrayInfo      &ai    = arrayAt(arrVar);
        const StrPair        *alias = callAliasInputs_.get(arrVar);
        const keel::StringRef ptr   = alias ? alias->first.as_ref() : ai.dataExpr.as_ref();
        if (!argList.empty()) argList += ", ";
        argList += ptr;
        for (const keel::String &dv : ai.ndDims) argList += ", " + dv;
    } else if (isBufferArrayType(av.type) && !arrVar.empty()) {
        const ArrayInfo      &ai    = arrayAt(arrVar);
        const StrPair        *alias = callAliasInputs_.get(arrVar);
        const keel::StringRef ptr   = alias ? alias->first.as_ref() : ai.dataExpr.as_ref();
        const keel::StringRef len   = alias ? alias->second.as_ref() : ai.lenVar.as_ref();
        if (!argList.empty()) argList += ", ";
        argList += ptr + ", " + len;  // ptr + len (local: .data()/.size())
    } else if (av.type.isStruct()) {
        keel::String prefix;
        if (arg.type == NodeType::IDENTIFIER)
            prefix = "_numkit_fld_" + arg.strValue;
        else if (arg.type == NodeType::FIELD_ACCESS || arg.type == NodeType::DYNAMIC_FIELD_ACCESS)
            prefix = structFieldLocal(arg);
        if (prefix.empty() || !av.type.structLayout || av.type.structLayout->fields.empty())
            unsupported("struct call argument has no fields");
        appendStructCallArgs(prefix, *av.type.structLayout, argList);
    } else if (av.type.isConcrete() && !av.type.shape.isScalar()
               && av.type.dtype != ValueType::CHAR) {
        keel::HashSet<keel::String> srcArrays;
        if (!collectElementwise(arg, srcArrays) || srcArrays.size() != 1)
            unsupported("call argument must be a scalar, object, struct, or array variable (v1)");
        const ArrayInfo &ba = arrayAt(*srcArrays.begin());
        keel::String     numel;
        if (ba.isND) {
            numel = ba.ndDims[0].clone();
            for (keel::usize i = 1; i < ba.ndDims.size(); ++i) numel += " * " + ba.ndDims[i];
        } else if (ba.is2D) {
            numel = ba.rowsVar + " * " + ba.colsVar;
        } else {
            numel = ba.lenVar.clone();
        }
        keel::String savedCtx  = keel::move(elementCtx_);
        keel::String savedRows = keel::move(elementRows_);
        keel::String savedCols = keel::move(elementCols_);
        auto         savedMap  = keel::move(elementIdxMap_);
        elementIdxMap_.clear();
        elementRows_ = dimExpr(ba, 0);
        elementCols_ = dimExpr(ba, 1);
        elementCtx_.assign("_numkit_ca_i");
        const keel::String bodyE = emitExpr(arg);
        elementCtx_    = keel::move(savedCtx);
        elementRows_   = keel::move(savedRows);
        elementCols_   = keel::move(savedCols);
        elementIdxMap_ = keel::move(savedMap);
        const keel::String iifePtr =
            "([&]() { std::vector<" + cppArrayElemType(av.type) + "> _numkit_ca(" + numel
            + "); for (std::size_t _numkit_ca_i = 0; _numkit_ca_i < (" + numel
            + "); ++_numkit_ca_i) _numkit_ca[_numkit_ca_i] = " + bodyE
            + "; return _numkit_ca; }()).data()";
        if (!argList.empty()) argList += ", ";
        if (is2DMatrixType(av.type)) {
            argList += iifePtr + ", " + dimExpr(ba, 0) + ", " + dimExpr(ba, 1);
        } else if (av.type.shape.isNDims()) {
            argList += iifePtr;
            for (keel::usize k = 0; k < av.type.shape.nd.size(); ++k)
                argList += ", " + dimExpr(ba, k);
        } else if (isBufferArrayType(av.type)) {
            argList += iifePtr + ", " + numel;
        } else {
            unsupported("call argument must be a scalar, object, struct, or array variable (v1)");
        }
    } else {
        unsupported("call argument must be a scalar, object, struct, or array variable (v1)");
    }
    argTypes.push_back(av.type);
}

// A call to a user-defined function within a program (ctx_ set). Arguments
// may be scalars, objects, structs, or array variables. Emits a direct call
// to the monomorphised specialisation and queues it for emission.
keel::String Emitter::emitUserCall(keel::StringRef name, const ASTNode &call)
{
    const ASTNode *def = ctx_->funcs->find(name);
    if (!def) unsupported("user call to unknown function '" + name + "'");

    keel::Array<InferredType> argTypes;
    keel::String              argList;
    for (keel::usize i = 1; i < call.children.size(); ++i)
        appendCallArg(*call.children[i], argTypes, argList);
    if (argTypes.size() != def->paramNames.size())
        unsupported("arity mismatch calling '" + name + "'");

    const keel::usize  nout    = def->returnNames.size();
    const keel::String mangled = mangle(name, argTypes);
    if (nout >= 2) {
        const keel::Array<InferredType> outs = reg_.applyMulti(name, toArgInfos(argTypes));
        if (outs.size() != nout)
            unsupported("multi-output call '" + name + "' has unknown output types");
        if (ctx_->seen.insert(mangled.clone()))
            ctx_->pending.push_back(CallSite(def, keel::move(argTypes), mangled.clone()));
        return emitMultiCallExpr(mangled, argList, outs);
    }
    if (nout == 1) {  // 0 -> void function, result discarded
        const InferredType ret = reg_.apply(name, toArgInfos(argTypes));
        const bool arrayByValue = isByValueReturnArrayType(ret);
        if (!isUnboxableScalarType(ret) && !ret.isObject() && !arrayByValue)
            unsupported("interprocedural call result must be an unboxed scalar, object, or a 1-D / "
                        "2-D / fully-known-N-D double/complex array (v1): '" + name + "'");
    }

    if (ctx_->seen.insert(mangled.clone()))
        ctx_->pending.push_back(CallSite(def, keel::move(argTypes), mangled.clone()));
    return mangled + "(" + argList + ")";
}

// A method call `obj.m(args)` (ctx_ set). The object is the implicit first
// argument; dispatch is monomorphic (the exact class is known). Emits a
// direct call to the specialisation `Class__m(self, args)` and queues it.
keel::String Emitter::emitMethodCall(const ASTNode &call)
{
    const ASTNode &callee = *call.children[0];  // FIELD_ACCESS: method on object
    if (callee.children.empty()) unsupported("method call arity");
    if (!ctx_) unsupported("method call requires program emission (emitProgram)");

    const AbstractValue base = inferExpr(*callee.children[0], types_, reg_, classes_);
    if (!base.type.isObject() || !classes_) unsupported("method call on a non-object");
    const ClassInfo *ci = classes_->byId(base.type.classId);
    const ASTNode   *md = ci ? ci->method(callee.strValue) : nullptr;
    if (!md) unsupported("unknown method '" + callee.strValue + "'");

    keel::Array<InferredType> argTypes;
    argTypes.push_back(base.type);                        // self is arg 0
    keel::String argList = emitExpr(*callee.children[0]);  // the object expr
    for (keel::usize i = 1; i < call.children.size(); ++i)
        appendCallArg(*call.children[i], argTypes, argList);
    if (argTypes.size() != md->paramNames.size())
        unsupported("arity mismatch calling method '" + callee.strValue + "'");

    const keel::usize  nout    = md->returnNames.size();
    const keel::String mkey    = ci->name + "::" + callee.strValue;
    const keel::String mangled = mangle(ci->name + "__" + callee.strValue, argTypes);
    if (nout >= 2) {
        const keel::Array<InferredType> outs = reg_.applyMulti(mkey, toArgInfos(argTypes));
        if (outs.size() != nout)
            unsupported("multi-output method '" + callee.strValue + "' has unknown output types");
        if (ctx_->seen.insert(mangled.clone()))
            ctx_->pending.push_back(CallSite(md, keel::move(argTypes), mangled.clone()));
        return emitMultiCallExpr(mangled, argList, outs);
    }
    if (nout == 1) {  // 0 -> void method (in-place mutator), result discarded
        const InferredType ret = reg_.apply(mkey, toArgInfos(argTypes));
        if (!isUnboxableScalarType(ret) && !ret.isObject() && !isByValueReturnArrayType(ret))
            unsupported("method result must be an unboxed scalar, object, or array (v1): '"
                        + callee.strValue + "'");
    }

    if (ctx_->seen.insert(mangled.clone()))
        ctx_->pending.push_back(CallSite(md, keel::move(argTypes), mangled.clone()));
    return mangled + "(" + argList + ")";
}

// Object construction `Name(args)`. 1a: default construction only — a
// value class -> Name{} (fields default-initialised), a handle class ->
// numkit_rt::handle<Name>::make(). An explicit constructor (1b) and
// argument-taking construction are refused for now.
keel::String Emitter::emitConstruct(keel::StringRef name, const ASTNode &call)
{
    const ClassInfo *ci = classes_->byName(name);
    if (!ci) unsupported("construction of unknown class '" + name + "'");
    const keel::usize nargs = call.children.size() - 1;
    const ASTNode    *ctor  = ci->method(name);

    if (ctor) {
        // Explicit constructor: emit a call to its specialisation, whose
        // OUTPUT object is seeded as Object(this class) so its field writes
        // type (the object can't be inferred from field writes alone).
        if (!ctx_) unsupported("constructor call requires program emission (emitProgram)");
        if (ctor->returnNames.size() != 1)
            unsupported("constructor of '" + name + "' must have one output");
        if (ctor->paramNames.size() != nargs)
            unsupported("constructor of '" + name + "' arity mismatch");
        keel::Array<InferredType> argTypes;
        keel::String              argList;
        for (keel::usize i = 1; i < call.children.size(); ++i) {
            const AbstractValue av = inferExpr(*call.children[i], types_, reg_, classes_);
            if (!isUnboxableScalarType(av.type))
                unsupported("constructor arg must be an unboxed scalar (v1): '" + name + "'");
            argTypes.push_back(av.type);
            argList += (i > 1 ? ", " : "") + emitExpr(*call.children[i]);
        }
        const keel::String mangled = mangle(ci->name + "__ctor", argTypes);
        if (ctx_->seen.insert(mangled.clone())) {
            CallSite cs;
            cs.def      = ctor;
            cs.argTypes = keel::move(argTypes);
            cs.mangled  = mangled.clone();
            cs.extraSeed.push_back(ParamSpec(ctor->returnNames[0], InferredType::object(ci->id)));
            ctx_->pending.push_back(keel::move(cs));
        }
        return mangled + "(" + argList + ")";
    }

    // No explicit constructor: default construction.
    if (nargs != 0)
        unsupported("class '" + name + "' has no constructor accepting arguments");
    const keel::String clsName = cppGlobalIdent(ci->name);
    return ci->isHandle ? ("numkit_rt::handle<" + clsName + ">::make()") : (clsName + "{}");
}

bool Emitter::collectElementwise(const ASTNode &e, keel::HashSet<keel::String> &arrays) const
{
    switch (e.type) {
    case NodeType::NUMBER_LITERAL:
    case NodeType::BOOL_LITERAL:
    case NodeType::IMAG_LITERAL:
        return true;
    case NodeType::IDENTIFIER:
        if (isArrayVar(e.strValue) && !arrayAt(e.strValue).isEmpty0x0)
            arrays.insert(e.strValue.clone());
        return true;  // a scalar var, or a whole array (recorded)
    case NodeType::FIELD_ACCESS:
    case NodeType::DYNAMIC_FIELD_ACCESS: {
        if (e.children.empty() || !e.children[0]) return false;
        const AbstractValue base = inferExpr(*e.children[0], types_, reg_, classes_);
        if (base.type.isObject()) return false;
        const keel::String fld = structFieldLocal(e);
        if (fld.empty()) return false;
        if (isArrayVar(fld)) arrays.insert(fld.clone());
        return true;
    }
    case NodeType::BINARY_OP: {
        // Operator SYMBOLS (the AST stores the symbol; inference maps it to the
        // transfer name). Unconditionally elementwise: + - .* ./ .\ .^. The
        // matrix forms * / are elementwise ONLY in their scalar-scaling cases —
        // mtimes (*) when EITHER operand is scalar (s*X == s.*X), mrdivide (/)
        // when the DENOMINATOR is scalar (X/s == X./s); s/X is a matrix divide.
        if (e.children.size() != 2) return false;
        static constexpr keel::StringRef kElementwise[] = {
            "+", "-", ".*", "./", ".\\", ".^",
            // Relational + elementwise-logical ops: the same broadcast shape rules
            // as arithmetic, a LOGICAL result. (Short-circuit && / || are
            // scalar-only and stay excluded.)
            "<", ">", "<=", ">=", "==", "~=", "&", "|"};
        auto inElementwise = [](keel::StringRef op) {
            for (const keel::StringRef s : kElementwise)
                if (s == op) return true;
            return false;
        };
        auto isScalarArg = [&](const ASTNode &n) {
            const Shape s = inferExpr(n, types_, reg_, classes_).type.shape;
            return s.isScalar() || (s.kind == ShapeKind::KnownDims && s.rows == 0 && s.cols == 0);
        };
        if (e.strValue == "*") {
            if (!isScalarArg(*e.children[0]) && !isScalarArg(*e.children[1])) return false;
        } else if (e.strValue == "/") {
            if (!isScalarArg(*e.children[1])) return false;
        } else if (!inElementwise(e.strValue)) {
            return false;
        }
        // MATLAB integer arithmetic is saturating; refuse wrap-around C++ integer binary ops.
        const InferredType binType = inferExpr(e, types_, reg_, classes_).type;
        if (binType.isConcrete() && isIntegerType(binType.dtype)) return false;
        return collectElementwise(*e.children[0], arrays)
               && collectElementwise(*e.children[1], arrays);
    }
    case NodeType::COLON_EXPR: {
        if (e.children.size() != 2 && e.children.size() != 3) return false;
        for (const auto &c : e.children) {
            if (!c) return false;
            if (!inferExpr(*c, types_, reg_, classes_).type.shape.isScalar()) return false;
            keel::HashSet<keel::String> subArr;
            if (!collectElementwise(*c, subArr) || !subArr.empty()) return false;
        }
        return true;
    }
    case NodeType::UNARY_OP: {
        const InferredType unType = inferExpr(e, types_, reg_, classes_).type;
        if (unType.isConcrete() && isIntegerType(unType.dtype)) return false;
        if ((e.strValue == "'" || e.strValue == ".'") && e.children.size() == 1 && e.children[0]
            && e.children[0]->type == NodeType::COLON_EXPR) {
            return collectElementwise(*e.children[0], arrays);
        }
        return (e.strValue == "-" || e.strValue == "+" || e.strValue == "~")
               && e.children.size() == 1 && collectElementwise(*e.children[0], arrays);
    }
    case NodeType::CALL: {
        if (e.children.empty() || e.children[0]->type != NodeType::IDENTIFIER) return false;
        const keel::String &callee = e.children[0]->strValue;
        const keel::usize   nargs  = e.children.size() - 1;
        if (isArrayVar(callee)) {
            // 1-arg numeric array gather `A(idxExpr)` inside an elementwise expression:
            // `A` is the lookup table (NOT added to `arrays`), while `idxExpr` defines
            // the elementwise iteration domain. Disallow `end` inside `idxExpr`.
            if (nargs != 1 || !e.children[1] || e.children[1]->type == NodeType::COLON_EXPR)
                return false;
            auto hasEndVal = [](auto &self, const ASTNode &n) -> bool {
                if (n.type == NodeType::END_VAL) return true;
                for (const auto &c : n.children)
                    if (c && self(self, *c)) return true;
                return false;
            };
            if (hasEndVal(hasEndVal, *e.children[1])) return false;
            const InferredType idxT = inferExpr(*e.children[1], types_, reg_, classes_).type;
            if (!idxT.isConcrete() || idxT.dtype == ValueType::LOGICAL || idxT.shape.isScalar()
                || idxT.shape.kind == ShapeKind::Unknown)
                return false;
            return collectElementwise(*e.children[1], arrays);
        }
        ValueType castVt = ValueType::EMPTY;
        const bool isCast = (nargs == 1 && numericCastTarget(callee, castVt));
        const bool isMath = isCast
                            || (nargs == 1
                                && (!unaryMathStd(callee).empty() || callee == "sign"
                                    || callee == "real" || callee == "imag"
                                    || callee == "angle" || callee == "conj"
                                    || (callee == "sqrt"
                                        && inferExpr(e, types_, reg_, classes_).type.isConcrete())))
                            || (nargs == 2 && !binaryMathStd(callee).empty())
                            || (callee == "complex" && (nargs == 1 || nargs == 2)
                                && inferExpr(e, types_, reg_, classes_).type.isConcrete());
        if (!isMath) {
            if ((nargs == 1 || nargs == 2) && (callee == "zeros" || callee == "ones")) {
                for (keel::usize i = 1; i < e.children.size(); ++i)
                    if (!inferExpr(*e.children[i], types_, reg_, classes_).type.shape.isScalar())
                        return false;
                return true;
            }
            if (nargs == 1
                && (callee == "sum" || callee == "prod" || callee == "mean"
                    || callee == "min" || callee == "max" || callee == "any"
                    || callee == "all" || callee == "numel" || callee == "length")
                && inferExpr(e, types_, reg_, classes_).type.shape.isScalar()) {
                const ASTNode &a1 = *e.children[1];
                if (a1.type == NodeType::CALL && a1.children.size() == 2 && a1.children[0]
                    && a1.children[1] && a1.children[1]->type == NodeType::COLON_EXPR
                    && a1.children[1]->children.empty()) {
                    const keel::String colonArr = resolveArrayVar(*a1.children[0]);
                    if (!colonArr.empty()) {
                        const ValueType dt = arrayAt(colonArr).dtype;
                        if ((callee == "min" || callee == "max" || callee == "any" || callee == "all")
                            && dt != ValueType::COMPLEX && dt != ValueType::COMPLEX_SINGLE)
                            return true;
                        if (!bridge_ && (callee == "sum" || callee == "prod" || callee == "mean")
                            && dt == ValueType::DOUBLE)
                            return true;
                    }
                }
                keel::HashSet<keel::String> innerArrays;
                if (collectElementwise(*e.children[1], innerArrays) && innerArrays.size() == 1
                    && !arrayAt(*innerArrays.begin()).is2D
                    && !arrayAt(*innerArrays.begin()).isND) {
                    return true;
                }
            }
            return false;
        }
        for (keel::usize i = 1; i < e.children.size(); ++i)
            if (!collectElementwise(*e.children[i], arrays)) return false;
        return true;
    }
    default:
        return false;  // indexing / fields / non-math calls -> not pure elementwise
    }
}

keel::String Emitter::dimExpr(const ArrayInfo &a, keel::usize k) const
{
    if (a.isND) return k < a.ndDims.size() ? a.ndDims[k].clone() : keel::String::from("1");
    if (a.is2D) return k == 0 ? a.rowsVar.clone() : k == 1 ? a.colsVar.clone() : keel::String::from("1");
    if (a.orient == VecOrient::Row) return k == 1 ? a.lenVar.clone() : keel::String::from("1");
    if (a.orient == VecOrient::Col) return k == 0 ? a.lenVar.clone() : keel::String::from("1");
    return keel::String::from("1");
}

bool Emitter::collectRowSliceExpr(const ASTNode &e, keel::Array<RowSliceRef> &slices,
                                  keel::HashSet<keel::String> &vec1Ds) const
{
    switch (e.type) {
    case NodeType::NUMBER_LITERAL:
    case NodeType::BOOL_LITERAL:
    case NodeType::IMAG_LITERAL:
        return true;
    case NodeType::IDENTIFIER: {
        if (!isArrayVar(e.strValue)) {
            const InferredType t = inferExpr(e, types_, reg_, classes_).type;
            return isUnboxableScalarType(t);
        }
        const ArrayInfo &ai = arrayAt(e.strValue);
        if (ai.is2D || ai.isND || ai.dtype != ValueType::DOUBLE) return false;
        vec1Ds.insert(e.strValue.clone());
        return true;
    }
    case NodeType::BINARY_OP: {
        if (e.children.size() != 2) return false;
        static constexpr keel::StringRef kEw[] = {
            "+", "-", ".*", "./", ".\\", ".^", "<", ">", "<=", ">=", "==", "~=", "&", "|"};
        bool okOp = false;
        for (const keel::StringRef s : kEw)
            if (s == e.strValue) { okOp = true; break; }
        auto isSc = [&](const ASTNode &n) {
            return inferExpr(n, types_, reg_, classes_).type.shape.isScalar();
        };
        if (e.strValue == "*")
            okOp = isSc(*e.children[0]) || isSc(*e.children[1]);
        else if (e.strValue == "/")
            okOp = isSc(*e.children[1]);
        if (!okOp) return false;
        const InferredType bt = inferExpr(e, types_, reg_, classes_).type;
        if (!bt.isConcrete() || isIntegerType(bt.dtype)) return false;
        return collectRowSliceExpr(*e.children[0], slices, vec1Ds)
               && collectRowSliceExpr(*e.children[1], slices, vec1Ds);
    }
    case NodeType::UNARY_OP: {
        const InferredType ut = inferExpr(e, types_, reg_, classes_).type;
        if (!ut.isConcrete() || isIntegerType(ut.dtype)) return false;
        return (e.strValue == "-" || e.strValue == "+" || e.strValue == "~")
               && e.children.size() == 1
               && collectRowSliceExpr(*e.children[0], slices, vec1Ds);
    }
    case NodeType::CALL: {
        if (e.children.empty() || e.children[0]->type != NodeType::IDENTIFIER) return false;
        const keel::String &callee = e.children[0]->strValue;
        const keel::usize   nargs  = e.children.size() - 1;
        if (isArrayVar(callee)) {
            const ArrayInfo &ai = arrayAt(callee);
            if (nargs == 2 && (ai.is2D || (ai.isND && ai.ndDims.size() == 2))
                && ai.dtype == ValueType::DOUBLE
                && e.children[1]->type != NodeType::COLON_EXPR
                && e.children[2]->type == NodeType::COLON_EXPR
                && e.children[2]->children.empty()
                && inferExpr(*e.children[1], types_, reg_, classes_).type.shape.isScalar()) {
                slices.push_back(RowSliceRef(callee.clone(), &e, e.children[1].get()));
                return true;
            }
            return inferExpr(e, types_, reg_, classes_).type.shape.isScalar();
        }
        ValueType castVt = ValueType::EMPTY;
        const bool isCast = (nargs == 1 && numericCastTarget(callee, castVt));
        const bool isMath = isCast
                            || (nargs == 1
                                && (!unaryMathStd(callee).empty() || callee == "sign"
                                    || (callee == "sqrt"
                                        && inferExpr(e, types_, reg_, classes_).type.isConcrete())))
                            || (nargs == 2 && !binaryMathStd(callee).empty());
        if (isMath) {
            for (keel::usize i = 1; i < e.children.size(); ++i)
                if (!collectRowSliceExpr(*e.children[i], slices, vec1Ds)) return false;
            return true;
        }
        return inferExpr(e, types_, reg_, classes_).type.shape.isScalar();
    }
    default:
        return false;
    }
}

bool Emitter::collectAxisSliceExpr(const ASTNode &e, keel::usize expectedRank,
                                   keel::i32 &inOutAxis, ValueType expectedDtype,
                                   const keel::HashSet<keel::String> &knownSliceTemps,
                                   keel::Array<RowSliceRef> &slices,
                                   keel::HashSet<keel::String> &sliceTempsUsed,
                                   keel::Array<const ASTNode *> *floatCastNodes) const
{
    switch (e.type) {
    case NodeType::NUMBER_LITERAL:
        if (expectedDtype == ValueType::SINGLE && floatCastNodes)
            floatCastNodes->push_back(&e);
        return true;
    case NodeType::BOOL_LITERAL:
        return true;
    case NodeType::IDENTIFIER: {
        if (!isArrayVar(e.strValue)) {
            const InferredType t = inferExpr(e, types_, reg_, classes_).type;
            if (!isUnboxableScalarType(t) || t.dtype == ValueType::COMPLEX
                || t.dtype == ValueType::COMPLEX_SINGLE)
                return false;
            if (expectedDtype == ValueType::SINGLE && t.dtype != ValueType::SINGLE && floatCastNodes)
                floatCastNodes->push_back(&e);
            return true;
        }
        if (!knownSliceTemps.contains(e.strValue))
            return false;
        sliceTempsUsed.insert(e.strValue.clone());
        return true;
    }
    case NodeType::BINARY_OP: {
        if (e.children.size() != 2) return false;
        static constexpr keel::StringRef kEw[] = {
            "+", "-", ".*", "./", ".\\", ".^", "<", ">", "<=", ">=", "==", "~=", "&", "|"};
        bool okOp = false;
        for (const keel::StringRef s : kEw)
            if (s == e.strValue) { okOp = true; break; }
        auto isSc = [&](const ASTNode &n) {
            return inferExpr(n, types_, reg_, classes_).type.shape.isScalar();
        };
        if (e.strValue == "*")
            okOp = isSc(*e.children[0]) || isSc(*e.children[1]);
        else if (e.strValue == "/")
            okOp = isSc(*e.children[1]);
        if (!okOp) return false;
        const InferredType bt = inferExpr(e, types_, reg_, classes_).type;
        if (!bt.isConcrete() || isIntegerType(bt.dtype)
            || bt.dtype == ValueType::COMPLEX || bt.dtype == ValueType::COMPLEX_SINGLE)
            return false;
        return collectAxisSliceExpr(*e.children[0], expectedRank, inOutAxis, expectedDtype,
                                    knownSliceTemps, slices, sliceTempsUsed, floatCastNodes)
               && collectAxisSliceExpr(*e.children[1], expectedRank, inOutAxis, expectedDtype,
                                       knownSliceTemps, slices, sliceTempsUsed, floatCastNodes);
    }
    case NodeType::UNARY_OP: {
        const InferredType ut = inferExpr(e, types_, reg_, classes_).type;
        if (!ut.isConcrete() || isIntegerType(ut.dtype)
            || ut.dtype == ValueType::COMPLEX || ut.dtype == ValueType::COMPLEX_SINGLE)
            return false;
        return (e.strValue == "-" || e.strValue == "+" || e.strValue == "~")
               && e.children.size() == 1
               && collectAxisSliceExpr(*e.children[0], expectedRank, inOutAxis, expectedDtype,
                                       knownSliceTemps, slices, sliceTempsUsed, floatCastNodes);
    }
    case NodeType::CALL: {
        if (e.children.empty() || e.children[0]->type != NodeType::IDENTIFIER) return false;
        const keel::String &callee = e.children[0]->strValue;
        const keel::usize   nargs  = e.children.size() - 1u;
        if (isArrayVar(callee)) {
            const ArrayInfo  &ai    = arrayAt(callee);
            const keel::usize aRank = ai.isND ? ai.ndDims.size() : (ai.is2D ? 2u : 0u);
            if (expectedRank >= 2u && aRank == expectedRank && ai.dtype == expectedDtype) {
                if (nargs == expectedRank) {
                    keel::i32 foundAx = -1;
                    bool      valid   = true;
                    for (keel::usize q = 0u; q < expectedRank; ++q) {
                        const ASTNode &sub = *e.children[q + 1u];
                        if (sub.type == NodeType::COLON_EXPR && sub.children.empty())
                            continue;
                        if (sub.type != NodeType::COLON_EXPR && foundAx < 0
                            && inferExpr(sub, types_, reg_, classes_).type.shape.isScalar()) {
                            foundAx = keel::as<keel::i32>(q);
                        } else {
                            valid = false;
                            break;
                        }
                    }
                    if (valid && foundAx >= 0) {
                        if (inOutAxis >= 0 && inOutAxis != foundAx)
                            return false;
                        inOutAxis = foundAx;
                        slices.push_back(RowSliceRef(
                            callee.clone(), &e,
                            e.children[keel::as<keel::usize>(foundAx) + 1u].get()));
                        return true;
                    }
                } else if (nargs == 2u && expectedRank >= 3u
                           && e.children[1]->type != NodeType::COLON_EXPR
                           && e.children[2]->type == NodeType::COLON_EXPR
                           && e.children[2]->children.empty()
                           && inferExpr(*e.children[1], types_, reg_, classes_).type.shape.isScalar()) {
                    if (inOutAxis >= 0 && inOutAxis != 0)
                        return false;
                    inOutAxis = 0;
                    slices.push_back(RowSliceRef(callee.clone(), &e, e.children[1].get()));
                    return true;
                }
            }
            const InferredType scT = inferExpr(e, types_, reg_, classes_).type;
            if (!scT.shape.isScalar() || scT.dtype == ValueType::COMPLEX
                || scT.dtype == ValueType::COMPLEX_SINGLE)
                return false;
            if (expectedDtype == ValueType::SINGLE && scT.dtype != ValueType::SINGLE && floatCastNodes)
                floatCastNodes->push_back(&e);
            return true;
        }
        ValueType castVt = ValueType::EMPTY;
        const bool isCast = (nargs == 1u && numericCastTarget(callee, castVt));
        const bool isMath = isCast
                            || (nargs == 1u
                                && (!unaryMathStd(callee).empty() || callee == "sign"
                                    || (callee == "sqrt"
                                        && inferExpr(e, types_, reg_, classes_).type.isConcrete())))
                            || (nargs == 2u && !binaryMathStd(callee).empty());
        if (isMath) {
            for (keel::usize i = 1u; i < e.children.size(); ++i)
                if (!collectAxisSliceExpr(*e.children[i], expectedRank, inOutAxis, expectedDtype,
                                          knownSliceTemps, slices, sliceTempsUsed, floatCastNodes))
                    return false;
            return true;
        }
        const InferredType rt = inferExpr(e, types_, reg_, classes_).type;
        if (!rt.shape.isScalar() || rt.dtype == ValueType::COMPLEX
            || rt.dtype == ValueType::COMPLEX_SINGLE)
            return false;
        if (expectedDtype == ValueType::SINGLE && rt.dtype != ValueType::SINGLE && floatCastNodes)
            floatCastNodes->push_back(&e);
        return true;
    }
    default:
        return false;
    }
}

} // namespace numkit::codegen::detail
