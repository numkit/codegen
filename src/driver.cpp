// codegen/src/driver.cpp — see driver.hpp.

#include <numkit/codegen/driver.hpp>

#include <numkit/codegen/classinfo.hpp>
#include <numkit/codegen/monomorphize.hpp>
#include <numkit/codegen/transfer.hpp>

#include <numkit/core/ast.hpp>
#include <numkit/core/lexer.hpp>
#include <numkit/core/parser.hpp>

#include <keel/format.h>
#include <keel/exception.h>
#include <keel/smart_ptr.h>
#include <keel/utf8.h>

namespace numkit::codegen::driver {

namespace {

keel::StringRef trim(keel::StringRef s)
{
    keel::usize a = 0, b = s.size();
    while (a < b && keel::is_ascii_space(s[a])) ++a;
    while (b > a && keel::is_ascii_space(s[b - 1])) --b;
    return s.substr(a, b - a);
}

ValueType dtypeFromString(keel::StringRef name, bool &singleCxOut)
{
    singleCxOut = false;
    if (name == "double")         return ValueType::DOUBLE;
    if (name == "single")         return ValueType::SINGLE;
    if (name == "complex")        return ValueType::COMPLEX;
    if (name == "single_complex") { singleCxOut = true; return ValueType::COMPLEX; }
    if (name == "logical")        return ValueType::LOGICAL;
    if (name == "char")           return ValueType::CHAR;
    if (name == "int8")           return ValueType::INT8;
    if (name == "int16")          return ValueType::INT16;
    if (name == "int32")          return ValueType::INT32;
    if (name == "int64")          return ValueType::INT64;
    if (name == "uint8")          return ValueType::UINT8;
    if (name == "uint16")         return ValueType::UINT16;
    if (name == "uint32")         return ValueType::UINT32;
    if (name == "uint64")         return ValueType::UINT64;
    throw keel::Exception(keel::format("numkit build: unknown argument type '{}'", name).c_str());
}

bool parseUnsignedDim(keel::StringRef s, keel::usize &out)
{
    s = trim(s);
    if (s.empty()) return false;
    keel::usize v = 0;
    for (keel::usize i = 0; i < s.size(); ++i) {
        const char ch = s[i];
        if (ch < '0' || ch > '9') return false;
        v = v * 10 + keel::as<keel::usize>(ch - '0');
    }
    out = v;
    return true;
}

Shape parseBracketShape(keel::StringRef inner)
{
    inner = trim(inner);
    if (inner.empty() || inner == ":" || inner == "*")
        return Shape::rowVector();

    keel::Array<keel::usize> dims;
    keel::Array<bool>        isWildcard;
    keel::usize              pos = 0;
    while (pos <= inner.size()) {
        keel::usize sep = keel::kInvalidIndex;
        for (keel::usize k = pos; k < inner.size(); ++k) {
            if (inner[k] == 'x' || inner[k] == 'X' || inner[k] == ',') {
                sep = k;
                break;
            }
        }
        const keel::StringRef part = trim(inner.substr(
            pos, sep == keel::kInvalidIndex ? keel::kInvalidIndex : sep - pos));
        if (part.empty())
            throw keel::Exception("numkit build: empty dimension in shape spec");
        if (part == ":" || part == "*") {
            dims.push_back(0);
            isWildcard.push_back(true);
        } else {
            keel::usize dv = 0;
            if (!parseUnsignedDim(part, dv))
                throw keel::Exception(
                    keel::format("numkit build: invalid dimension '{}' in shape spec", part).c_str());
            dims.push_back(dv);
            isWildcard.push_back(false);
        }
        if (sep == keel::kInvalidIndex) break;
        pos = sep + 1;
    }

    if (dims.size() == 1)
        return isWildcard[0] ? Shape::rowVector() : Shape::dims(1, dims[0]);
    if (dims.size() == 2) {
        if (isWildcard[0] && !isWildcard[1] && dims[1] == 1)
            return Shape::colVector();
        if (!isWildcard[0] && dims[0] == 1 && isWildcard[1])
            return Shape::rowVector();
        if (!isWildcard[0] && !isWildcard[1])
            return Shape::dims(dims[0], dims[1]);
    }
    return Shape::ndShape(dims);
}

} // namespace

keel::Array<InferredType> parseTypeSpec(keel::StringRef spec)
{
    keel::Array<InferredType> out;
    const keel::StringRef     s = trim(spec);
    if (s.empty()) return out;  // nullary entry

    keel::usize pos = 0;
    while (pos <= s.size()) {
        keel::i32   depth = 0;
        keel::usize comma = keel::kInvalidIndex;
        for (keel::usize k = pos; k < s.size(); ++k) {
            if (s[k] == '[') ++depth;
            else if (s[k] == ']' && depth > 0) --depth;
            else if (s[k] == ',' && depth == 0) {
                comma = k;
                break;
            }
        }
        if (depth != 0)
            throw keel::Exception("numkit build: unmatched '[' in argument type spec");

        keel::StringRef tok = trim(s.substr(
            pos, comma == keel::kInvalidIndex ? keel::kInvalidIndex : comma - pos));
        if (tok.empty())
            throw keel::Exception("numkit build: empty argument type in spec");

        if (tok == "dynamic") {
            out.push_back(InferredType::dynamic());
        } else {
            const keel::usize lbr = tok.find('[');
            if (lbr != keel::kInvalidIndex) {
                if (tok[tok.size() - 1] != ']')
                    throw keel::Exception(
                        keel::format("numkit build: malformed array type '{}'", tok).c_str());
                const keel::StringRef dtPart    = trim(tok.substr(0, lbr));
                const keel::StringRef shapePart = tok.substr(lbr + 1, tok.size() - lbr - 2);
                bool                  scx       = false;
                const ValueType       dt        = dtypeFromString(dtPart, scx);
                out.push_back(InferredType::concrete(dt, parseBracketShape(shapePart), scx));
            } else {
                bool            scx = false;
                const ValueType dt  = dtypeFromString(tok, scx);
                out.push_back(InferredType::scalar(dt, scx));
            }
        }

        if (comma == keel::kInvalidIndex) break;
        pos = comma + 1;
    }
    return out;
}

namespace {

// Parse `source`, register transfers/user-functions/classes, resolve the entry
// (named or sole), arity-check, build the ParamSpec list, then invoke `emit`
// WHILE everything is still alive. Nothing borrowing escapes — the registry's
// user-function transfers reference these locals, so emission must run inside
// this scope (shared by both transpileSource and transpileToPlugin).
template <class Emit>
auto withPrepared(keel::StringRef source, keel::StringRef entry,
                  keel::ArrayRef<InferredType> paramTypes, Emit &&emit)
{
    Lexer  lex(source);
    Parser parser(lex.tokenize());
    auto   root = parser.parse();
    if (!root) throw keel::Exception("numkit build: failed to parse source");

    TransferRegistry reg;
    registerStandardTransfers(reg);
    ClassRegistry classes;
    collectClasses(*root, classes, reg);
    FunctionTable table;
    collectFunctions(*root, table);
    registerUserFunctions(reg, table);
    if (classes.size() > 0) {
        registerClassMethods(reg, classes);
        registerClassConstructors(reg, classes);
    }
    const ClassRegistry *classesPtr = classes.size() > 0 ? &classes : nullptr;

    ASTNode syntheticScriptFn;
    if (entry.empty() && root->type == NodeType::BLOCK) {
        auto scriptBody = keel::make_unique<ASTNode>();
        scriptBody->type = NodeType::BLOCK;
        for (auto &c : root->children) {
            if (c && c->type != NodeType::FUNCTION_DEF && c->type != NodeType::CLASSDEF_DEF) {
                scriptBody->children.push_back(keel::move(c));
            }
        }
        if (!scriptBody->children.empty()) {
            syntheticScriptFn.type = NodeType::FUNCTION_DEF;
            syntheticScriptFn.strValue = keel::String::from("numkit_script_main");
            syntheticScriptFn.children.push_back(keel::move(scriptBody));
        }
    }

    const ASTNode *fn = nullptr;
    if (!entry.empty()) {
        fn = table.find(entry);
        if (!fn)
            throw keel::Exception(
                keel::format("numkit build: no function named '{}'", entry).c_str());
    } else if (!syntheticScriptFn.children.empty()) {
        fn = &syntheticScriptFn;
    } else if (table.size() == 1) {
        for (auto [k, v] : table.entries()) {
            (void)k;
            fn = v;
            break;
        }
    } else {
        throw keel::Exception(
            keel::format("numkit build: source has {} functions — specify the entry with --entry",
                         table.size()).c_str());
    }

    if (paramTypes.size() != fn->paramNames.size())
        throw keel::Exception(
            keel::format("numkit build: entry '{}' takes {} argument(s) but the type spec has {}",
                         fn->strValue, fn->paramNames.size(), paramTypes.size()).c_str());

    keel::Array<ParamSpec> params;
    params.reserve(paramTypes.size());
    for (keel::usize i = 0; i < paramTypes.size(); ++i)
        params.push_back(ParamSpec(fn->paramNames[i], paramTypes[i]));

    return emit(*fn, params, reg, table, classesPtr);
}

} // namespace

EmittedFunction transpileSource(keel::StringRef source, keel::StringRef entry,
                                keel::ArrayRef<InferredType> paramTypes,
                                const BridgeOptions &bridge,
                                const OpsKernelOptions &opsKernels)
{
    return withPrepared(source, entry, paramTypes,
                        [&](const ASTNode &fn, keel::ArrayRef<ParamSpec> params,
                            const TransferRegistry &reg, const FunctionTable &table,
                            const ClassRegistry *classes) {
                            return emitProgram(fn, params, table, reg, classes, bridge, opsKernels);
                        });
}

keel::String transpileToPlugin(keel::StringRef source, keel::StringRef entry,
                               keel::ArrayRef<InferredType> paramTypes,
                               keel::StringRef exportName, keel::StringRef abiHeaderPath)
{
    return withPrepared(source, entry, paramTypes,
                        [&](const ASTNode &fn, keel::ArrayRef<ParamSpec> params,
                            const TransferRegistry &reg, const FunctionTable &,
                            const ClassRegistry *classes) {
                            return emitScalarPlugin(fn, params, reg, exportName, abiHeaderPath,
                                                    classes);
                        });
}

keel::String transpilePlugin(keel::StringRef source, keel::StringRef entry,
                             keel::ArrayRef<InferredType> paramTypes,
                             keel::StringRef exportName, keel::StringRef abiHeaderPath,
                             const BridgeOptions &bridge,
                             const OpsKernelOptions &opsKernels,
                             bool transpose2DView,
                             keel::StringRef permViewSpec)
{
    return withPrepared(source, entry, paramTypes,
                        [&](const ASTNode &fn, keel::ArrayRef<ParamSpec> params,
                            const TransferRegistry &reg, const FunctionTable &table,
                            const ClassRegistry *classes) {
                            return emitPlugin(fn, params, table, reg, exportName, abiHeaderPath,
                                              classes, bridge, opsKernels, transpose2DView,
                                              permViewSpec);
                        });
}

// Parse the return type out of an EmittedFunction signature of the form
// `<retty> <name>(<params>)`. The emitter uses fixed-width / single-token
// types (double, float, std::complex<double>, bool, int8_t..int64_t,
// uint8_t..uint64_t, void) — none contain spaces — so the return type is the
// substring before the last space that precedes the first `(`.
namespace {
keel::StringRef parseRetType(keel::StringRef signature)
{
    const keel::usize paren = signature.find('(');
    if (paren == keel::kInvalidIndex) return {};
    const keel::StringRef head = signature.substr(0, paren);  // "<retty> <name>"
    const keel::usize     sp   = head.rfind(' ');
    if (sp == keel::kInvalidIndex) return {};
    return head.substr(0, sp);
}
} // namespace

keel::String buildHarnessMain(const EmittedFunction &em)
{
    const keel::StringRef retty = parseRetType(em.signature);
    keel::String          body;
    if (retty == "void") {
        body = keel::format("    {}();\n", em.name);
    } else if (retty == "double" || retty == "float" || retty == "bool" ||
               retty == "int8_t" || retty == "int16_t" || retty == "int32_t" ||
               retty == "int64_t" || retty == "uint8_t" || retty == "uint16_t" ||
               retty == "uint32_t" || retty == "uint64_t") {
        body = keel::format("    {} _r = {}();\n"
                            "    std::printf(\"%.17g\\n\", static_cast<double>(_r));\n",
                            retty, em.name);
    } else if (retty == "std::complex<double>") {
        body = keel::format("    std::complex<double> _r = {}();\n"
                            "    std::printf(\"%.17g%+.17gi\\n\", _r.real(), _r.imag());\n",
                            em.name);
    } else if (retty == "std::complex<float>") {
        body = keel::format("    std::complex<float> _r = {}();\n"
                            "    std::printf(\"%.9g%+.9gi\\n\", static_cast<double>(_r.real()), static_cast<double>(_r.imag()));\n",
                            em.name);
    } else {
        throw keel::Exception(
            keel::format("numkit build: cannot build a run harness for return type '{}' "
                         "(v1 supports only scalar / complex / void returns). Use `coder` / "
                         "`-o` to get the C++ and write your own main().",
                         retty).c_str());
    }
    return keel::format("#include <cstdio>\n"
                        "#include <complex>\n"
                        "int main() {\n"
                        "{}"
                        "    return 0;\n"
                        "}\n",
                        body);
}

} // namespace numkit::codegen::driver
