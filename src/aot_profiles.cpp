// codegen/src/aot_profiles.cpp — pure-keel & hybrid SDK AOT profiles
// and generated-code keel guideline validator.

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/aot_config.hpp>
#include <numkit/sys/env.hpp>

#include <keel/array.h>
#include <keel/exception.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/string.h>
#include <keel/utf8.h>

namespace numkit::codegen::aot {

namespace {

bool isIdentStart(char c) noexcept
{
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

bool isIdentChar(char c) noexcept
{
    return isIdentStart(c) || (c >= '0' && c <= '9');
}

void pushUnique(keel::Array<keel::String> &list, keel::StringRef item)
{
    if (item.empty()) return;
    for (const auto &existing : list) {
        if (existing == item) return;
    }
    list.push_back(keel::String::from(item));
}

keel::String findStaticLib(keel::ArrayRef<keel::String> roots, keel::StringRef baseName)
{
    const keel::String winName   = keel::format("{}.lib", baseName);
    const keel::String posixName = keel::format("lib{}.a", baseName);

    for (const auto &root : roots) {
        if (root.empty() || !keel::fs_exists(root)) continue;
        const keel::String directCandidates[] = {
            keel::path_join(root, "Release", winName),
            keel::path_join(root, winName),
            keel::path_join(root, "lib", "Release", winName),
            keel::path_join(root, "lib", winName),
            keel::path_join(root, "Release", posixName),
            keel::path_join(root, posixName),
            keel::path_join(root, "lib", "Release", posixName),
            keel::path_join(root, "lib", posixName),
        };
        for (const auto &p : directCandidates) {
            if (keel::fs_is_file(p))
                return p.clone();
        }
        keel::String match;
        keel::discard(keel::fs_walk_dir(root, [&](const keel::DirEntry &entry) -> bool {
            if (!entry.is_file) return true;
            if (entry.name == winName || entry.name == posixName) {
                match = keel::String::from(entry.full_path);
                return false;
            }
            return true;
        }));
        if (!match.empty())
            return match;
    }
    return {};
}

struct PrefixInfo {
    keel::String prefix;
    bool         hermetic = false;
};

PrefixInfo detectPrefix()
{
    PrefixInfo info;
    const keel::String envPrefix = sys::envGet("NUMKIT_PREFIX");
    if (!envPrefix.empty()) {
        info.prefix   = keel::path_normalize(envPrefix);
        info.hermetic = true;
        return info;
    }

    if (auto exeDir = keel::fs_exe_dir();
        exeDir.is_ok() && !exeDir->empty() && keel::path_basename(*exeDir) == "bin") {
        keel::String cand = keel::path_normalize(keel::path_join(*exeDir, ".."));
        if (!keel::fs_exists(keel::path_join(cand, "CMakeCache.txt"))
            && (keel::fs_exists(keel::path_join(cand, "include", "numkit"))
                || keel::fs_exists(keel::path_join(cand, "modules"))
                || keel::fs_exists(keel::path_join(cand, "LICENSE"))
                || keel::fs_exists(keel::path_join(cand, "VERSION")))) {
            info.prefix   = keel::move(cand);
            info.hermetic = true;
            return info;
        }
    }

    auto homeRes = keel::fs_home_dir();
    const keel::StringRef home =
        (homeRes.is_ok() && !homeRes->empty()) ? homeRes->as_ref() : keel::StringRef{};
    info.prefix = home.empty() ? keel::String::from(".numkit")
                             : keel::path_join(home, ".numkit");
    info.hermetic = false;
#ifdef NUMKIT_CODEGEN_INCLUDE_DIR
    if (keel::StringRef(NUMKIT_CODEGEN_INCLUDE_DIR).empty()
        || !keel::fs_is_dir(NUMKIT_CODEGEN_INCLUDE_DIR)) {
        info.hermetic = true;
    }
#else
    info.hermetic = true;
#endif
    return info;
}

bool addFirstIncludeWithProbe(keel::Array<keel::String> &out,
                              const keel::String *cands, keel::usize nCands,
                              keel::StringRef p1, keel::StringRef p2,
                              keel::StringRef p3 = {}, keel::StringRef p4 = {})
{
    for (keel::usize i = 0u; i < nCands; ++i) {
        const keel::String &c = cands[i];
        if (c.empty()) continue;
        keel::String probe = keel::path_join(c, p1, p2);
        if (!p3.empty()) probe = keel::path_join(probe, p3);
        if (!p4.empty()) probe = keel::path_join(probe, p4);
        if (keel::fs_exists(probe)) {
            pushUnique(out, c);
            return true;
        }
    }
    return false;
}

void collectSearchRoots(keel::Array<keel::String> &roots, const PrefixInfo &pi)
{
    if (pi.hermetic) {
        pushUnique(roots, keel::path_join(pi.prefix, "lib"));
        pushUnique(roots, keel::path_join(pi.prefix, "lib64"));
        return;
    }
#ifdef NUMKIT_CODEGEN_BUILD_DIR
    if (!keel::StringRef(NUMKIT_CODEGEN_BUILD_DIR).empty()) {
        const keel::StringRef bdir(NUMKIT_CODEGEN_BUILD_DIR);
        pushUnique(roots, bdir);
        const keel::StringRef bparent = keel::path_dirname(bdir);
        if (bparent != "." && bparent != bdir && keel::path_basename(bparent) == "modules")
            pushUnique(roots, keel::path_dirname(bparent));
    }
#endif
#ifdef NUMKIT_CODEGEN_PREBUILT_DIR
    if (!keel::StringRef(NUMKIT_CODEGEN_PREBUILT_DIR).empty())
        pushUnique(roots, keel::StringRef(NUMKIT_CODEGEN_PREBUILT_DIR));
#endif
    pushUnique(roots, keel::path_join(pi.prefix, "lib"));
    pushUnique(roots, keel::path_join(pi.prefix, "lib64"));
    pushUnique(roots, keel::path_join(pi.prefix, "src", "bundle", "build"));
}

// Strip C++ comments, string literals, raw strings, and char literals while
// preserving newline counts so line diagnostics stay accurate.
keel::String stripCommentsAndLiterals(keel::StringRef src)
{
    keel::String out;
    out.reserve(src.size());
    const keel::usize n = src.size();
    keel::usize i = 0u;
    while (i < n) {
        const char c = src[i];
        const char next = (i + 1u < n) ? src[i + 1u] : '\0';
        // Line comment
        if (c == '/' && next == '/') {
            i += 2u;
            while (i < n && src[i] != '\n') ++i;
            continue;
        }
        // Block comment
        if (c == '/' && next == '*') {
            i += 2u;
            while (i + 1u < n && !(src[i] == '*' && src[i + 1u] == '/')) {
                if (src[i] == '\n') out.push_back('\n');
                ++i;
            }
            if (i + 1u < n) i += 2u;
            out.push_back(' ');
            continue;
        }
        // Raw string R"delim(...)delim"
        if (c == 'R' && next == '"') {
            keel::usize dstart = i + 2u;
            keel::usize dend = dstart;
            while (dend < n && src[dend] != '(' && src[dend] != '\n') ++dend;
            if (dend < n && src[dend] == '(') {
                const keel::StringRef delim = src.substr(dstart, dend - dstart);
                i = dend + 1u;
                while (i < n) {
                    if (src[i] == '\n') out.push_back('\n');
                    if (src[i] == ')' && i + 1u + delim.size() < n
                        && src.substr(i + 1u, delim.size()) == delim
                        && src[i + 1u + delim.size()] == '"') {
                        i += 2u + delim.size();
                        break;
                    }
                    ++i;
                }
                out.push_back(' ');
                continue;
            }
        }
        // Normal string literal
        if (c == '"') {
            ++i;
            while (i < n && src[i] != '"') {
                if (src[i] == '\\' && i + 1u < n) {
                    if (src[i + 1u] == '\n') out.push_back('\n');
                    i += 2u;
                    continue;
                }
                if (src[i] == '\n') out.push_back('\n');
                ++i;
            }
            if (i < n) ++i;
            out.push_back(' ');
            continue;
        }
        // Char literal
        if (c == '\'') {
            ++i;
            while (i < n && src[i] != '\'') {
                if (src[i] == '\\' && i + 1u < n) { i += 2u; continue; }
                if (src[i] == '\n') out.push_back('\n');
                ++i;
            }
            if (i < n) ++i;
            out.push_back(' ');
            continue;
        }
        out.push_back(c);
        ++i;
    }
    return out;
}

bool isBannedRawTypeToken(keel::StringRef tok) noexcept
{
    static constexpr keel::StringRef kBanned[] = {
        "int", "long", "short", "unsigned", "double", "float",
        "size_t", "ptrdiff_t",
        "int8_t", "int16_t", "int32_t", "int64_t",
        "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    };
    for (keel::StringRef b : kBanned) {
        if (tok == b) return true;
    }
    return false;
}

bool isAllowedHeader(keel::StringRef hdr) noexcept
{
    return hdr.starts_with("keel/") || hdr.starts_with("numkit/") || hdr.starts_with("stem/");
}

bool isMainEntrySignature(keel::StringRef stripped, keel::usize tokEnd) noexcept
{
    const keel::usize n = stripped.size();
    keel::usize p = tokEnd;
    while (p < n && (stripped[p] == ' ' || stripped[p] == '\t')) ++p;
    if (p + 4u > n || stripped.substr(p, 4u) != "main") return false;
    p += 4u;
    if (p < n && isIdentChar(stripped[p])) return false;
    while (p < n && (stripped[p] == ' ' || stripped[p] == '\t')) ++p;
    return p < n && stripped[p] == '(';
}

} // namespace

CompileOptions defaultKeelCompileOptions()
{
    CompileOptions opts;
    const PrefixInfo pi = detectPrefix();
    const keel::String prefixInc = keel::path_join(pi.prefix, "include");
    bool ok = true;

    if (pi.hermetic) {
        const keel::String one[1] = {prefixInc.clone()};
        ok = addFirstIncludeWithProbe(opts.includeDirs, one, 1u, "numkit", "codegen", "rt_keel.hpp") && ok;
        ok = addFirstIncludeWithProbe(opts.includeDirs, one, 1u, "keel", "core.h") && ok;
        ok = addFirstIncludeWithProbe(opts.includeDirs, one, 1u, "keel", "vmath.h") && ok;
        ok = addFirstIncludeWithProbe(opts.includeDirs, one, 1u, "keel", "linalg", "blas3.h") && ok;
    } else {
        const keel::String codegenIncCands[] = {
#ifdef NUMKIT_CODEGEN_INCLUDE_DIR
            keel::String::from(NUMKIT_CODEGEN_INCLUDE_DIR),
#endif
            prefixInc.clone(),
            keel::path_join(keel::path_join(pi.prefix, "src", "bundle", "modules"), "codegen", "include"),
        };
        ok = addFirstIncludeWithProbe(opts.includeDirs, codegenIncCands,
                                      sizeof(codegenIncCands) / sizeof(codegenIncCands[0]),
                                      "numkit", "codegen", "rt_keel.hpp") && ok;

        const keel::String keelCands[] = {
#ifdef NUMKIT_CODEGEN_KEEL_INCLUDE_DIR
            keel::String::from(NUMKIT_CODEGEN_KEEL_INCLUDE_DIR),
#endif
            prefixInc.clone(),
        };
        ok = addFirstIncludeWithProbe(opts.includeDirs, keelCands,
                                      sizeof(keelCands) / sizeof(keelCands[0]),
                                      "keel", "core.h") && ok;

        const keel::String vmathCands[] = {
#ifdef NUMKIT_CODEGEN_KEEL_VMATH_INCLUDE_DIR
            keel::String::from(NUMKIT_CODEGEN_KEEL_VMATH_INCLUDE_DIR),
#endif
            prefixInc.clone(),
        };
        ok = addFirstIncludeWithProbe(opts.includeDirs, vmathCands,
                                      sizeof(vmathCands) / sizeof(vmathCands[0]),
                                      "keel", "vmath.h") && ok;

        const keel::String linalgCands[] = {
#ifdef NUMKIT_CODEGEN_KEEL_LINALG_INCLUDE_DIR
            keel::String::from(NUMKIT_CODEGEN_KEEL_LINALG_INCLUDE_DIR),
#endif
            prefixInc.clone(),
        };
        ok = addFirstIncludeWithProbe(opts.includeDirs, linalgCands,
                                      sizeof(linalgCands) / sizeof(linalgCands[0]),
                                      "keel", "linalg", "blas3.h") && ok;
    }

    if (!ok || opts.includeDirs.empty()) {
        throw keel::Exception(
            keel::format("numkit build: SDK headers are not installed in '{}' (install the full NumKit SDK package)",
                         pi.prefix).c_str());
    }

    keel::Array<keel::String> roots;
    collectSearchRoots(roots, pi);
    static constexpr keel::StringRef kKeelLibs[] = {
        "keel_linalg", "keel_vmath", "hwy", "keel",
    };
    for (keel::StringRef lib : kKeelLibs) {
        keel::String found = findStaticLib(roots, lib);
        if (!found.empty()) opts.linkLibs.push_back(keel::move(found));
    }
    return opts;
}

CompileOptions defaultSdkCompileOptions()
{
    CompileOptions opts = defaultKeelCompileOptions();
    const PrefixInfo pi = detectPrefix();
    const keel::String prefixInc = keel::path_join(pi.prefix, "include");
    bool bundleOk = false;

    if (pi.hermetic) {
        const keel::String one[1] = {prefixInc.clone()};
        bundleOk = addFirstIncludeWithProbe(opts.includeDirs, one, 1u,
                                            "numkit", "bundle", "standard_library.hpp");
    } else {
        const keel::String bundleIncCands[] = {
#ifdef NUMKIT_BUNDLE_ROOT_DIR
            keel::StringRef(NUMKIT_BUNDLE_ROOT_DIR).empty()
                ? keel::String{}
                : keel::path_join(NUMKIT_BUNDLE_ROOT_DIR, "include"),
#endif
            prefixInc.clone(),
        };
        bundleOk = addFirstIncludeWithProbe(opts.includeDirs, bundleIncCands,
                                            sizeof(bundleIncCands) / sizeof(bundleIncCands[0]),
                                            "numkit", "bundle", "standard_library.hpp");

        // Ensure core module headers (value, sys, engine) are also searchable in-tree.
#ifdef NUMKIT_BUNDLE_ROOT_DIR
        if (!keel::StringRef(NUMKIT_BUNDLE_ROOT_DIR).empty()) {
            const keel::StringRef broot(NUMKIT_BUNDLE_ROOT_DIR);
            const keel::StringRef modNames[] = {"value", "sys", "engine"};
            for (keel::StringRef m : modNames) {
                const keel::String inc = keel::path_join(broot, "modules", m, "include");
                if (keel::fs_is_dir(inc)) pushUnique(opts.includeDirs, inc);
            }
        }
#endif
    }

    keel::Array<keel::String> roots;
    collectSearchRoots(roots, pi);
    if (!bundleOk || findStaticLib(roots, "numkit").empty()) {
        throw keel::Exception(
            keel::format("numkit build: SDK libraries or headers are not installed in '{}' (install the full NumKit SDK package)",
                         pi.prefix).c_str());
    }

    opts.linkLibs.clear();
    static constexpr keel::StringRef kSdkLibs[] = {
        "numkit_codegen_core", "numkit", "numkit_graphics", "numkit_pkg",
        "numkit_engine", "numkit_crypto", "numkit_table", "numkit_time",
        "numkit_str", "numkit_hdf5", "numkit_io", "numkit_dsp",
        "numkit_optim", "numkit_ode", "numkit_linalg", "numkit_math",
        "numkit_sys", "numkit_value",
        "stem_signal", "stem_stats", "stem_poly", "stem_optim",
        "stem_quad", "stem_ode", "stem_interp", "stem_geom",
        "stem_specfun", "stem_image",
        "keel_matfile", "keel_hdf5", "keel_xls", "keel_csv",
        "keel_json", "keel_http", "keel_net", "keel_font",
        "keel_ipc", "keel_imagefile", "keel_compress", "keel_fft",
        "keel_sparse", "keel_random", "keel_regex", "keel_linalg",
        "keel_vmath", "hwy", "keel_crypto", "keel_bignum", "keel",
    };
    for (keel::StringRef lib : kSdkLibs) {
        keel::String found = findStaticLib(roots, lib);
        if (!found.empty()) opts.linkLibs.push_back(keel::move(found));
    }
    bool hasGraphicsLib = false;
    for (const auto &lib : opts.linkLibs) {
        if (lib.as_ref().ends_with("numkit_graphics.lib")
            || lib.as_ref().ends_with("libnumkit_graphics.a")) {
            hasGraphicsLib = true;
            break;
        }
    }
    if (hasGraphicsLib) {
        bool gfxOk = false;
        if (pi.hermetic) {
            const keel::String one[1] = {prefixInc.clone()};
            gfxOk = addFirstIncludeWithProbe(opts.includeDirs, one, 1u,
                                             "numkit", "graphics", "library.hpp");
        } else {
            const keel::String gfxCands[] = {
#ifdef NUMKIT_BUNDLE_ROOT_DIR
                keel::StringRef(NUMKIT_BUNDLE_ROOT_DIR).empty()
                    ? keel::String{}
                    : keel::path_join(NUMKIT_BUNDLE_ROOT_DIR, "modules", "graphics", "include"),
#endif
                prefixInc.clone(),
            };
            gfxOk = addFirstIncludeWithProbe(opts.includeDirs, gfxCands,
                                             sizeof(gfxCands) / sizeof(gfxCands[0]),
                                             "numkit", "graphics", "library.hpp");
        }
        if (gfxOk) {
            opts.defines.push_back(keel::String::from("NUMKIT_SDK_WITH_GRAPHICS=1"));
        }
    }
    return opts;
}

CompileOptions defaultPluginCompileOptions(bool withSdk)
{
    if (withSdk) {
        CompileOptions opts = defaultSdkCompileOptions();
        opts.defines.push_back(keel::String::from("NUMKIT_PLUGIN_BUILD=1"));
        return opts;
    }

    CompileOptions opts = defaultKeelCompileOptions();
    const PrefixInfo pi = detectPrefix();
    const keel::String prefixInc = keel::path_join(pi.prefix, "include");
    bool sysOk = false;
    bool valOk = false;

    if (pi.hermetic) {
        const keel::String one[1] = {prefixInc.clone()};
        sysOk = addFirstIncludeWithProbe(opts.includeDirs, one, 1u,
                                         "numkit", "sys", "plugin.hpp");
        valOk = addFirstIncludeWithProbe(opts.includeDirs, one, 1u,
                                         "numkit", "value", "value.hpp");
    } else {
        const keel::String sysIncCands[] = {
#ifdef NUMKIT_BUNDLE_ROOT_DIR
            keel::StringRef(NUMKIT_BUNDLE_ROOT_DIR).empty()
                ? keel::String{}
                : keel::path_join(NUMKIT_BUNDLE_ROOT_DIR, "modules", "sys", "include"),
#endif
            prefixInc.clone(),
        };
        sysOk = addFirstIncludeWithProbe(opts.includeDirs, sysIncCands,
                                         sizeof(sysIncCands) / sizeof(sysIncCands[0]),
                                         "numkit", "sys", "plugin.hpp");

        const keel::String valIncCands[] = {
#ifdef NUMKIT_BUNDLE_ROOT_DIR
            keel::StringRef(NUMKIT_BUNDLE_ROOT_DIR).empty()
                ? keel::String{}
                : keel::path_join(NUMKIT_BUNDLE_ROOT_DIR, "modules", "value", "include"),
#endif
            prefixInc.clone(),
        };
        valOk = addFirstIncludeWithProbe(opts.includeDirs, valIncCands,
                                         sizeof(valIncCands) / sizeof(valIncCands[0]),
                                         "numkit", "value", "value.hpp");
    }

    if (!sysOk || !valOk) {
        throw keel::Exception(
            keel::format("numkit build: SDK plugin headers are not installed in '{}' (install the full NumKit SDK package)",
                         pi.prefix).c_str());
    }

    opts.defines.push_back(keel::String::from("NUMKIT_PLUGIN_BUILD=1"));

    keel::Array<keel::String> roots;
    collectSearchRoots(roots, pi);
    opts.linkLibs.clear();
    static constexpr keel::StringRef kPlugLibs[] = {
        "numkit_codegen_core",
        "numkit_sys",
        "numkit_value",
        "keel_sparse",
        "keel_linalg",
        "keel_vmath",
        "hwy",
        "keel",
    };
    for (keel::StringRef lib : kPlugLibs) {
        keel::String found = findStaticLib(roots, lib);
        if (!found.empty()) opts.linkLibs.push_back(keel::move(found));
    }
    return opts;
}

keel::String validateGeneratedKeelGuidelines(keel::StringRef cppSource)
{
    // 1. Check raw #include <...> directives before stripping string literals.
    keel::usize lineNo = 1u;
    keel::usize pos = 0u;
    while (pos < cppSource.size()) {
        keel::usize lineEnd = cppSource.find('\n', pos);
        const keel::StringRef line = (lineEnd == keel::kInvalidIndex)
                                         ? cppSource.substr(pos)
                                         : cppSource.substr(pos, lineEnd - pos);
        keel::usize k = 0u;
        while (k < line.size() && (line[k] == ' ' || line[k] == '\t')) ++k;
        if (k < line.size() && line[k] == '#') {
            ++k;
            while (k < line.size() && (line[k] == ' ' || line[k] == '\t')) ++k;
            if (line.substr(k).starts_with("include")) {
                k += 7u;
                while (k < line.size() && (line[k] == ' ' || line[k] == '\t')) ++k;
                if (k < line.size() && line[k] == '<') {
                    const keel::usize close = line.find('>', k + 1u);
                    if (close != keel::kInvalidIndex) {
                        const keel::StringRef hdr = line.substr(k + 1u, close - k - 1u);
                        if (!isAllowedHeader(hdr))
                            return keel::format("line {}: disallowed STL/system header <{}>",
                                                lineNo, hdr);
                    }
                }
            }
        }
        if (lineEnd == keel::kInvalidIndex) break;
        pos = lineEnd + 1u;
        ++lineNo;
    }

    // 2. Scan stripped code for std::, banned raw types, and (void) casts.
    const keel::String stripped = stripCommentsAndLiterals(cppSource);
    const keel::StringRef s = stripped.as_ref();
    lineNo = 1u;
    for (keel::usize i = 0u; i < s.size();) {
        if (s[i] == '\n') { ++lineNo; ++i; continue; }
        // Check (void) cast
        if (s[i] == '(') {
            keel::usize k = i + 1u;
            while (k < s.size() && (s[k] == ' ' || s[k] == '\t')) ++k;
            if (s.substr(k).starts_with("void")) {
                keel::usize after = k + 4u;
                while (after < s.size() && (s[after] == ' ' || s[after] == '\t')) ++after;
                if (after < s.size() && s[after] == ')')
                    return keel::format("line {}: disallowed C-style (void) cast", lineNo);
            }
        }
        if (isIdentStart(s[i])) {
            const keel::usize start = i;
            while (i < s.size() && isIdentChar(s[i])) ++i;
            const keel::StringRef tok = s.substr(start, i - start);
            if (tok == "std" && i + 1u < s.size() && s[i] == ':' && s[i + 1u] == ':')
                return keel::format("line {}: disallowed std:: token", lineNo);
            if (isBannedRawTypeToken(tok)) {
                const bool precededByScope = (start >= 2u && s[start - 1u] == ':' && s[start - 2u] == ':');
                const bool precededByDot   = (start >= 1u && (s[start - 1u] == '.' || s[start - 1u] == '>'));
                if (!precededByScope && !precededByDot) {
                    if (tok == "int" && isMainEntrySignature(s, i))
                        continue;
                    return keel::format("line {}: disallowed raw C++ type '{}'", lineNo, tok);
                }
            }
            continue;
        }
        ++i;
    }
    return {};
}

} // namespace numkit::codegen::aot
