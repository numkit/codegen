// codegen/src/ir/ir_ast_format.cpp — AST expression -> source reconstruction & free-var scan.

#include "ir_internal.hpp"

#include <keel/format.h>
#include <keel/math.h>

namespace numkit::codegen::ir_detail {

namespace {

void appendQuotedSingle(keel::String &out, keel::StringRef raw)
{
    out.push_back('\'');
    for (keel::usize i = 0u; i < raw.size(); ++i) {
        if (raw[i] == '\'') out.append("''");
        else out.push_back(raw[i]);
    }
    out.push_back('\'');
}

void appendQuotedDouble(keel::String &out, keel::StringRef raw)
{
    out.push_back('"');
    for (keel::usize i = 0u; i < raw.size(); ++i) {
        if (raw[i] == '"') out.append("\"\"");
        else out.push_back(raw[i]);
    }
    out.push_back('"');
}

void formatExprInto(const ASTNode &n, keel::String &out)
{
    switch (n.type) {
    case NodeType::NUMBER_LITERAL:
        if (keel::is_nan(n.numValue)) out.append("NaN");
        else if (keel::is_inf(n.numValue)) out.append(n.numValue < 0.0 ? "-Inf" : "Inf");
        else keel::format_into(out, "{:.17g}", n.numValue);
        return;
    case NodeType::IMAG_LITERAL:
        keel::format_into(out, "{:.17g}i", n.numValue);
        return;
    case NodeType::BOOL_LITERAL:
        out.append(n.boolValue ? "true" : "false");
        return;
    case NodeType::STRING_LITERAL:
        appendQuotedSingle(out, n.strValue);
        return;
    case NodeType::DQSTRING_LITERAL:
        appendQuotedDouble(out, n.strValue);
        return;
    case NodeType::IDENTIFIER:
        out.append(n.strValue);
        return;
    case NodeType::END_VAL:
        out.append("end");
        return;
    case NodeType::COLON_EXPR:
        if (n.children.empty()) {
            out.push_back(':');
            return;
        }
        out.push_back('(');
        for (keel::usize i = 0u; i < n.children.size(); ++i) {
            if (i > 0u) out.push_back(':');
            if (n.children[i]) formatExprInto(*n.children[i], out);
        }
        out.push_back(')');
        return;
    case NodeType::UNARY_OP:
        out.push_back('(');
        if (n.strValue == "'" || n.strValue == ".'") {
            if (!n.children.empty() && n.children[0]) formatExprInto(*n.children[0], out);
            out.append(n.strValue);
        } else {
            out.append(n.strValue);
            if (!n.children.empty() && n.children[0]) formatExprInto(*n.children[0], out);
        }
        out.push_back(')');
        return;
    case NodeType::BINARY_OP:
        out.push_back('(');
        if (n.children.size() >= 1u && n.children[0]) formatExprInto(*n.children[0], out);
        keel::format_into(out, " {} ", n.strValue);
        if (n.children.size() >= 2u && n.children[1]) formatExprInto(*n.children[1], out);
        out.push_back(')');
        return;
    case NodeType::MATRIX_LITERAL:
    case NodeType::CELL_LITERAL: {
        const bool isCell = (n.type == NodeType::CELL_LITERAL);
        out.push_back(isCell ? '{' : '[');
        for (keel::usize r = 0u; r < n.children.size(); ++r) {
            if (r > 0u) out.append("; ");
            if (!n.children[r]) continue;
            for (keel::usize c = 0u; c < n.children[r]->children.size(); ++c) {
                if (c > 0u) out.append(", ");
                if (n.children[r]->children[c]) formatExprInto(*n.children[r]->children[c], out);
            }
        }
        out.push_back(isCell ? '}' : ']');
        return;
    }
    case NodeType::FIELD_ACCESS:
        if (!n.children.empty() && n.children[0]) formatExprInto(*n.children[0], out);
        out.push_back('.');
        out.append(n.strValue);
        return;
    case NodeType::DYNAMIC_FIELD_ACCESS:
        if (n.children.size() >= 1u && n.children[0]) formatExprInto(*n.children[0], out);
        out.append(".(");
        if (n.children.size() >= 2u && n.children[1]) formatExprInto(*n.children[1], out);
        out.push_back(')');
        return;
    case NodeType::CALL:
    case NodeType::INDEX:
    case NodeType::CELL_INDEX: {
        const bool isCell = (n.type == NodeType::CELL_INDEX);
        if (!n.children.empty() && n.children[0]) formatExprInto(*n.children[0], out);
        out.push_back(isCell ? '{' : '(');
        for (keel::usize i = 1u; i < n.children.size(); ++i) {
            if (i > 1u) out.append(", ");
            if (n.children[i]) formatExprInto(*n.children[i], out);
        }
        out.push_back(isCell ? '}' : ')');
        return;
    }
    case NodeType::ANON_FUNC:
        if (!n.strValue.empty() && n.children.empty()) {
            out.push_back('@');
            out.append(n.strValue);
            return;
        }
        out.append("@(");
        for (keel::usize i = 0u; i < n.paramNames.size(); ++i) {
            if (i > 0u) out.append(", ");
            out.append(n.paramNames[i]);
        }
        out.append(") ");
        if (!n.children.empty() && n.children[0]) formatExprInto(*n.children[0], out);
        return;
    default:
        out.append(n.strValue);
        return;
    }
}

bool containsStr(keel::ArrayRef<keel::String> list, keel::StringRef s) noexcept
{
    for (const auto &item : list) {
        if (item == s) return true;
    }
    return false;
}

void collectVarsRec(const ASTNode &n,
                    const keel::HashMap<keel::String, IrVar> &scopeVars,
                    keel::ArrayRef<keel::String> boundParams,
                    keel::Array<keel::String> &outVars)
{
    if (n.type == NodeType::IDENTIFIER) {
        const keel::StringRef nm = n.strValue;
        if (scopeVars.contains(nm) && !containsStr(boundParams, nm)
            && !containsStr(outVars.as_ref(), nm)) {
            outVars.push_back(keel::String::from(nm));
        }
        return;
    }
    if (n.type == NodeType::ANON_FUNC) {
        keel::Array<keel::String> innerBound;
        for (const auto &b : boundParams) innerBound.push_back(b.clone());
        for (const auto &p : n.paramNames) innerBound.push_back(p.clone());
        for (const auto &c : n.children) {
            if (c) collectVarsRec(*c, scopeVars, innerBound.as_ref(), outVars);
        }
        return;
    }
    if (n.type == NodeType::FIELD_ACCESS) {
        if (!n.children.empty() && n.children[0])
            collectVarsRec(*n.children[0], scopeVars, boundParams, outVars);
        return;
    }
    for (const auto &c : n.children) {
        if (c) collectVarsRec(*c, scopeVars, boundParams, outVars);
    }
}

} // namespace

keel::String formatAstExprToM(const ASTNode &node)
{
    keel::String out;
    formatExprInto(node, out);
    return out;
}

void collectFreeVarsInAst(const ASTNode &node,
                          const keel::HashMap<keel::String, IrVar> &scopeVars,
                          keel::ArrayRef<keel::String> boundParams,
                          keel::Array<keel::String> &outVars)
{
    collectVarsRec(node, scopeVars, boundParams, outVars);
}

} // namespace numkit::codegen::ir_detail
