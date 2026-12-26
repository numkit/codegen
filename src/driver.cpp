// codegen/src/driver.cpp — see numkit/codegen/driver.hpp.

#include <numkit/codegen/driver.hpp>
#include "nk/nk_aot.hpp"

#include <keel/exception.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/utf8.h>

namespace numkit::codegen::driver {

namespace {

keel::StringRef trim(keel::StringRef s) noexcept
{
    keel::usize a = 0u, b = s.size();
    while (a < b && keel::is_ascii_space(s[a])) ++a;
    while (b > a && keel::is_ascii_space(s[b - 1u])) --b;
    return s.substr(a, b - a);
}

ValueType dtypeFromString(keel::StringRef name)
{
    if (name == "double")         return ValueType::DOUBLE;
    if (name == "single")         return ValueType::SINGLE;
    if (name == "complex")        return ValueType::COMPLEX;
    if (name == "single_complex") return ValueType::COMPLEX_SINGLE;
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

bool parseUnsignedDim(keel::StringRef s, keel::usize &out) noexcept
{
    s = trim(s);
    if (s.empty()) return false;
    keel::usize v = 0u;
    for (keel::usize i = 0u; i < s.size(); ++i) {
        const char ch = s[i];
        if (ch < '0' || ch > '9') return false;
        v = v * 10u + keel::as<keel::usize>(ch - '0');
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
    keel::usize              pos = 0u;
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
            dims.push_back(0u);
            isWildcard.push_back(true);
        } else {
            keel::usize dv = 0u;
            if (!parseUnsignedDim(part, dv))
                throw keel::Exception(
                    keel::format("numkit build: invalid dimension '{}' in shape spec", part).c_str());
            dims.push_back(dv);
            isWildcard.push_back(false);
        }
        if (sep == keel::kInvalidIndex) break;
        pos = sep + 1u;
    }

    if (dims.size() == 1u)
        return isWildcard[0u] ? Shape::rowVector() : Shape::dims(1u, dims[0u]);
    if (dims.size() == 2u) {
        if (isWildcard[0u] && !isWildcard[1u] && dims[1u] == 1u) return Shape::colVector();
        if (!isWildcard[0u] && dims[0u] == 1u && isWildcard[1u]) return Shape::rowVector();
        if (!isWildcard[0u] && !isWildcard[1u]) return Shape::dims(dims[0u], dims[1u]);
    }
    return Shape::ndShape(dims);
}

KeelEmitResult lowerAndEmit(const ProjectGraph &pg, const BuildOptions &opts)
{
    IrModule mod = lowerProjectToIr(pg, opts.paramTypes.as_ref(), opts.mode);
    KeelEmitOptions eopts;
    eopts.mode            = opts.mode;
    eopts.exportName      = opts.exportName.clone();
    eopts.pluginNamespace = opts.pluginNamespace.clone();
    eopts.emitMain        = opts.emitMain;
    KeelEmitResult res = emitKeelCpp(mod, eopts);
    if (opts.enforceKeelGuidelines) {
        const keel::String diag = aot::validateGeneratedKeelGuidelines(res.cppSource);
        if (!diag.empty())
            throw keel::Exception(
                keel::format("generated C++ violates keel guidelines: {}", diag).c_str());
    }
    return res;
}

ProjectOptions toProjectOptions(const BuildOptions &opts)
{
    ProjectOptions popts;
    popts.entryName   = opts.entryName.clone();
    popts.recursive   = opts.recursiveSearch;
    popts.searchPaths = opts.searchPaths.clone();
    return popts;
}

void cleanupBuildArtifacts(keel::StringRef outPath)
{
    keel::discard(keel::fs_remove(keel::format("{}.cpp", outPath)));
    keel::discard(keel::fs_remove(keel::format("{}.obj", outPath)));
    keel::discard(keel::fs_remove(keel::format("{}.build.bat", outPath)));
}

} // namespace

keel::Array<InferredType> parseTypeSpec(keel::StringRef spec)
{
    keel::Array<InferredType> out;
    const keel::StringRef s = trim(spec);
    if (s.empty()) return out;

    keel::usize pos = 0u;
    while (pos <= s.size()) {
        keel::i32   depth = 0;
        keel::usize comma = keel::kInvalidIndex;
        for (keel::usize k = pos; k < s.size(); ++k) {
            if (s[k] == '[') ++depth;
            else if (s[k] == ']' && depth > 0) --depth;
            else if (s[k] == ',' && depth == 0) { comma = k; break; }
        }
        if (depth != 0)
            throw keel::Exception("numkit build: unmatched '[' in argument type spec");

        const keel::StringRef tok = trim(s.substr(
            pos, comma == keel::kInvalidIndex ? keel::kInvalidIndex : comma - pos));
        if (tok.empty())
            throw keel::Exception("numkit build: empty argument type in spec");

        if (tok == "dynamic") {
            out.push_back(InferredType::dynamic());
        } else {
            const keel::usize lbr = tok.find('[');
            if (lbr != keel::kInvalidIndex) {
                if (tok[tok.size() - 1u] != ']')
                    throw keel::Exception(
                        keel::format("numkit build: malformed array type '{}'", tok).c_str());
                const keel::StringRef dtPart    = trim(tok.substr(0u, lbr));
                const keel::StringRef shapePart = tok.substr(lbr + 1u, tok.size() - lbr - 2u);
                out.push_back(InferredType::concrete(dtypeFromString(dtPart),
                                                     parseBracketShape(shapePart)));
            } else {
                out.push_back(InferredType::scalar(dtypeFromString(tok)));
            }
        }
        if (comma == keel::kInvalidIndex) break;
        pos = comma + 1u;
    }
    return out;
}

KeelEmitResult transpileFile(keel::StringRef filePath, const BuildOptions &opts)
{
    if (nk::isNkPath(filePath)) {
        nk::NkAotOptions nopts;
        nopts.mode                  = opts.mode;
        nopts.exportName            = opts.exportName.clone();
        nopts.emitMain              = opts.emitMain;
        nopts.enforceKeelGuidelines = opts.enforceKeelGuidelines;
        const nk::NkAotResult nr = nk::transpileNkFile(filePath, nopts);
        KeelEmitResult kr;
        kr.cppSource    = nr.cppSource.clone();
        kr.entryCppName = nr.entryCppName.clone();
        kr.exportName   = nr.exportName.clone();
        kr.requiresSdk  = nr.requiresSdk;
        return kr;
    }
    const ProjectGraph pg = buildProjectGraphFromFile(filePath, toProjectOptions(opts));
    return lowerAndEmit(pg, opts);
}

KeelEmitResult transpileSource(keel::StringRef source, const BuildOptions &opts,
                               keel::StringRef virtualName)
{
    if (nk::isNkPath(virtualName)) {
        nk::NkAotOptions nopts;
        nopts.mode                  = opts.mode;
        nopts.exportName            = opts.exportName.clone();
        nopts.emitMain              = opts.emitMain;
        nopts.enforceKeelGuidelines = opts.enforceKeelGuidelines;
        const nk::NkAotResult nr = nk::transpileNkSource(source, nopts, virtualName);
        KeelEmitResult kr;
        kr.cppSource    = nr.cppSource.clone();
        kr.entryCppName = nr.entryCppName.clone();
        kr.exportName   = nr.exportName.clone();
        kr.requiresSdk  = nr.requiresSdk;
        return kr;
    }
    const ProjectGraph pg = buildProjectGraphFromSource(source, virtualName, toProjectOptions(opts));
    return lowerAndEmit(pg, opts);
}

aot::CompileResult compileFileToExecutable(keel::StringRef filePath,
                                           keel::StringRef outExePath,
                                           const BuildOptions &opts)
{
    if (nk::isNkPath(filePath)) {
        nk::NkAotOptions nopts;
        nopts.mode                  = (opts.mode == LowerMode::PureKeel) ? LowerMode::PureKeel : LowerMode::SdkExecutable;
        nopts.emitMain              = true;
        nopts.enforceKeelGuidelines = opts.enforceKeelGuidelines;
        const nk::NkAotResult nr = nk::transpileNkFile(filePath, nopts);
        aot::CompileOptions copts = aot::defaultNkCompileOptions(
            nr.requiresSdk, nr.requiresUi, nr.usesJson, nr.usesDsp);
        for (const auto &fl : nr.ffiLinkLibs) copts.linkLibs.push_back(fl.clone());
        const aot::CompileResult cr = (opts.targetArch == aot::TargetArch::Wasm32)
            ? aot::compileToWasm32(nr.cppSource, outExePath, copts, nr.requiresUi, nr.usesJson, nr.usesDsp)
            : aot::compileToExecutable(nr.cppSource, outExePath, copts);
        cleanupBuildArtifacts(outExePath);
        return cr;
    }
    BuildOptions effective = opts;
    if (effective.mode != LowerMode::PureKeel)
        effective.mode = LowerMode::SdkExecutable;
    effective.emitMain = true;
    const KeelEmitResult em = transpileFile(filePath, effective);
    const aot::CompileOptions copts =
        (effective.mode == LowerMode::PureKeel || !em.requiresSdk)
            ? aot::defaultKeelCompileOptions()
            : aot::defaultSdkCompileOptions();
    const aot::CompileResult cr = (effective.targetArch == aot::TargetArch::Wasm32)
        ? aot::compileToWasm32(em.cppSource, outExePath, copts)
        : aot::compileToExecutable(em.cppSource, outExePath, copts);
    cleanupBuildArtifacts(outExePath);
    return cr;
}

aot::CompileResult compileFileToPlugin(keel::StringRef filePath,
                                       keel::StringRef outLibPath,
                                       const BuildOptions &opts)
{
    BuildOptions effective = opts;
    effective.mode     = LowerMode::Plugin;
    effective.emitMain = false;
    if (effective.exportName.empty())
        effective.exportName = keel::String::from(keel::path_stem(filePath));
    const KeelEmitResult em = transpileFile(filePath, effective);
    const aot::CompileOptions copts = aot::defaultPluginCompileOptions(em.requiresSdk);
    const aot::CompileResult cr = aot::compileToSharedLibrary(em.cppSource, outLibPath, copts);
    cleanupBuildArtifacts(outLibPath);
    return cr;
}

} // namespace numkit::codegen::driver
