// codegen/src/aot.cpp — see aot.hpp.

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/aot_config.hpp>
#include <numkit/sys/toolchain.hpp>
#include <numkit/sys/env.hpp>

#include <keel/format.h>
#include <keel/fs.h>
#include <keel/hash_set.h>
#include <keel/process.h>
#include <keel/array.h>

namespace numkit::codegen::aot {

namespace {

keel::String toNative(keel::StringRef s)
{
    keel::String out = keel::String::from(s);
#ifdef _WIN32
    for (keel::usize i = 0; i < out.size(); ++i)
        if (out[i] == '/') out[i] = '\\';
#endif
    return out;
}

keel::String shellQuotePosix(keel::StringRef s)
{
    keel::String out = keel::String::from("'");
    for (char c : s) {
        if (c == '\'') out.append("'\\''");
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

bool isValidDefine(keel::StringRef d)
{
    if (d.empty()) return false;
    const keel::usize eq = d.find('=');
    const keel::StringRef name = (eq == keel::kInvalidIndex) ? d : d.substr(0, eq);
    if (name.empty()) return false;
    const char first = name[0];
    if (!((first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z') || first == '_'))
        return false;
    for (char ch : name) {
        if (!((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z')
              || (ch >= '0' && ch <= '9') || ch == '_'))
            return false;
    }
    for (char ch : d) {
        const keel::u8 c = keel::as<keel::u8>(ch);
        if (c < 0x20 || c == 0x7f) return false;
#ifdef _WIN32
        if (c == '"' || c == '&' || c == '|' || c == '<' || c == '>' || c == '^' || c == '%')
            return false;
#endif
    }
    return true;
}

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
bool isPosixSharedLibraryPath(keel::StringRef p)
{
    if (p.empty() || p.back() == '/' || p.back() == '\\') return false;
    if (p.find('/') == keel::kInvalidIndex && p.find('\\') == keel::kInvalidIndex) return false;
    const keel::StringRef fn = keel::path_basename(p);
    if (fn.ends_with(".so")) return true;
    if (fn.contains(".so.")) return true;
    if (fn.ends_with(".dylib")) return true;
    return false;
}
#endif

bool writeFile(keel::StringRef path, keel::StringRef content)
{
    return keel::fs_write_text(path, content).is_ok();
}

bool fileExists(keel::StringRef path)
{
    return keel::fs_is_file(path);
}

// Quote a compiler specification that may carry a trailing subcommand such as
// `zig c++` or `C:\Users\...\.numkit\toolchain\zig\zig.exe c++`.
keel::String quoteCompilerCmd(keel::StringRef cxx, bool winQuote)
{
    keel::StringRef exe = cxx;
    keel::StringRef subcmd;
    if (exe.size() > 4 && exe.ends_with(" c++")) {
        subcmd = " c++";
        exe    = exe.substr(0, exe.size() - 4);
    } else if (exe.size() > 3 && exe.ends_with(" cc")) {
        subcmd = " cc";
        exe    = exe.substr(0, exe.size() - 3);
    }
    if (winQuote) {
        return keel::format("\"{}\"{}", toNative(exe), subcmd);
    }
    return keel::format("{}{}", shellQuotePosix(exe), subcmd);
}

// The C++ compiler used at runtime:
//   1. NUMKIT_CXX env override (highest priority)
//   2. NUMKIT_USE_ZIG=1 -> portable/system `zig c++` via numkit::sys::findZig()
//   3. Build-time compiler (NUMKIT_CODEGEN_AOT_CXX) when still available on disk
//   4. Runtime toolchain discovery (`~/.numkit/toolchain/zig`, clang++, g++)
keel::String resolveCxx()
{
    keel::String env = sys::envGet("NUMKIT_CXX");
    if (!env.empty())
        return env;

    if (sys::envGet("NUMKIT_USE_ZIG") == "1") {
        auto zig = sys::findZig();
        if (zig.found)
            return keel::format("{} c++", zig.path);
    }

    if (NUMKIT_CODEGEN_AOT_AVAILABLE != 0) {
        if (NUMKIT_CODEGEN_AOT_IS_MSVC != 0) {
            if (fileExists(NUMKIT_CODEGEN_AOT_VCVARS))
                return keel::String::from(NUMKIT_CODEGEN_AOT_CXX);
        } else if (!keel::StringRef(NUMKIT_CODEGEN_AOT_CXX).empty()) {
            return keel::String::from(NUMKIT_CODEGEN_AOT_CXX);
        }
    }

    auto discovered = sys::findCxxCompiler();
    if (discovered.found && discovered.name != "msvc") {
        if (!discovered.extraArgs.empty())
            return keel::format("{} {}", discovered.path, discovered.extraArgs);
        return keel::move(discovered.path);
    }
    return {};
}

// True when the build-time compiler is MSVC AND we are using that exact compiler.
bool useMsvcVcvars(keel::StringRef cxx)
{
    return NUMKIT_CODEGEN_AOT_IS_MSVC != 0
        && cxx == NUMKIT_CODEGEN_AOT_CXX
        && fileExists(NUMKIT_CODEGEN_AOT_VCVARS);
}

} // namespace

bool available() { return !resolveCxx().empty(); }

namespace {

keel::String findStaticLibInRoots(keel::ArrayRef<keel::String> roots,
                                  keel::StringRef baseName)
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
            keel::path_join(root, "lib", posixName)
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

} // namespace

CompileOptions defaultBridgeCompileOptions()
{
    CompileOptions opts;

    auto homeRes = keel::fs_home_dir();
    const keel::StringRef home = (homeRes.is_ok() && !homeRes->empty()) ? homeRes->as_ref() : keel::StringRef{};
    keel::String envPrefix = sys::envGet("NUMKIT_PREFIX");
    keel::String exePrefix;
    if (auto exeDir = keel::fs_exe_dir(); exeDir.is_ok() && !exeDir->empty()) {
        keel::String cand = keel::path_normalize(keel::path_join(*exeDir, ".."));
        if (keel::fs_exists(keel::path_join(cand, "include", "numkit_codegen_rt.h"))) {
            exePrefix = keel::move(cand);
        }
    }
    const bool preferInstalledPrefix = !envPrefix.empty() || !exePrefix.empty();
    const keel::String prefix = !envPrefix.empty()
                                    ? keel::path_normalize(envPrefix)
                                    : (!exePrefix.empty()
                                           ? keel::move(exePrefix)
                                           : (home.empty() ? keel::String::from(".numkit")
                                                           : keel::path_join(home, ".numkit")));

    // 1. Locate bridge header directory (numkit_codegen_rt.h)
    const keel::String bridgeCandidates[] = {
        preferInstalledPrefix ? keel::path_join(prefix, "include") : keel::String{},
#ifdef NUMKIT_CODEGEN_BRIDGE_DIR
        keel::String::from(NUMKIT_CODEGEN_BRIDGE_DIR),
#endif
        keel::path_join(prefix, "include"),
        keel::path_join(keel::path_join(prefix, "src", "bundle", "modules"), "codegen", "bridge")
    };
    for (const auto &b : bridgeCandidates) {
        if (!b.empty() && keel::fs_exists(keel::path_join(b, "numkit_codegen_rt.h"))) {
            opts.includeDirs.push_back(b.clone());
            break;
        }
    }

#ifdef NUMKIT_CODEGEN_BRIDGE_DIR
    const keel::StringRef bridgeDirRef(NUMKIT_CODEGEN_BRIDGE_DIR);
    const keel::StringRef bridgeUp2 = bridgeDirRef.empty()
                                          ? keel::StringRef{}
                                          : keel::path_dirname(keel::path_dirname(bridgeDirRef));
    const keel::StringRef bridgeUp3 = bridgeUp2.empty() ? keel::StringRef{} : keel::path_dirname(bridgeUp2);
    const keel::StringRef bridgeUp4 = bridgeUp3.empty() ? keel::StringRef{} : keel::path_dirname(bridgeUp3);
#endif

    // 1b. Locate keel, keel_vmath, and keel_linalg header directories
    auto addFirstIncludeDir = [&](const keel::String *candidates, keel::usize nCands,
                                  keel::StringRef probe1, keel::StringRef probe2,
                                  keel::StringRef probe3 = {}) {
        for (keel::usize i = 0; i < nCands; ++i) {
            const keel::String &cand = candidates[i];
            if (cand.empty()) continue;
            const keel::String probe = probe3.empty()
                                           ? keel::path_join(cand, probe1, probe2)
                                           : keel::path_join(cand, probe1, probe2, probe3);
            if (!keel::fs_exists(probe)) continue;
            bool seen = false;
            for (const auto &existing : opts.includeDirs) {
                if (existing == cand) { seen = true; break; }
            }
            if (!seen) opts.includeDirs.push_back(cand.clone());
            break;
        }
    };

    const keel::String keelCandidates[] = {
        preferInstalledPrefix ? keel::path_join(prefix, "include") : keel::String{},
#ifdef NUMKIT_CODEGEN_KEEL_INCLUDE_DIR
        keel::String::from(NUMKIT_CODEGEN_KEEL_INCLUDE_DIR),
#endif
#ifdef NUMKIT_CODEGEN_BRIDGE_DIR
        bridgeUp4.empty() ? keel::String{} : keel::path_join(bridgeUp4, "keelcpp", "keel", "include"),
        bridgeUp3.empty() ? keel::String{} : keel::path_join(bridgeUp3, "keelcpp", "keel", "include"),
#endif
        keel::path_join(prefix, "include")
    };
    addFirstIncludeDir(keelCandidates, sizeof(keelCandidates) / sizeof(keelCandidates[0]), "keel", "core.h");

    const keel::String vmathCandidates[] = {
        preferInstalledPrefix ? keel::path_join(prefix, "include") : keel::String{},
#ifdef NUMKIT_CODEGEN_KEEL_VMATH_INCLUDE_DIR
        keel::String::from(NUMKIT_CODEGEN_KEEL_VMATH_INCLUDE_DIR),
#endif
#ifdef NUMKIT_CODEGEN_BRIDGE_DIR
        bridgeUp4.empty() ? keel::String{} : keel::path_join(bridgeUp4, "keelcpp", "vmath", "include"),
        bridgeUp3.empty() ? keel::String{} : keel::path_join(bridgeUp3, "keelcpp", "vmath", "include"),
#endif
        keel::path_join(prefix, "include")
    };
    addFirstIncludeDir(vmathCandidates, sizeof(vmathCandidates) / sizeof(vmathCandidates[0]), "keel", "vmath.h");

    const keel::String linalgCandidates[] = {
        preferInstalledPrefix ? keel::path_join(prefix, "include") : keel::String{},
#ifdef NUMKIT_CODEGEN_KEEL_LINALG_INCLUDE_DIR
        keel::String::from(NUMKIT_CODEGEN_KEEL_LINALG_INCLUDE_DIR),
#endif
#ifdef NUMKIT_CODEGEN_BRIDGE_DIR
        bridgeUp4.empty() ? keel::String{} : keel::path_join(bridgeUp4, "keelcpp", "linalg", "include"),
        bridgeUp3.empty() ? keel::String{} : keel::path_join(bridgeUp3, "keelcpp", "linalg", "include"),
#endif
        keel::path_join(prefix, "include")
    };
    addFirstIncludeDir(linalgCandidates, sizeof(linalgCandidates) / sizeof(linalgCandidates[0]),
                       "keel", "linalg", "blas3.h");

    // 2. Locate static runtime libraries
    keel::Array<keel::String> searchRoots;
    if (preferInstalledPrefix) {
        searchRoots.push_back(keel::path_join(prefix, "lib"));
        searchRoots.push_back(keel::path_join(prefix, "lib64"));
    }
#ifdef NUMKIT_CODEGEN_BUILD_DIR
    if (!keel::StringRef(NUMKIT_CODEGEN_BUILD_DIR).empty()) {
        const keel::StringRef bdir(NUMKIT_CODEGEN_BUILD_DIR);
        searchRoots.push_back(keel::String::from(bdir));
        const keel::StringRef bparent = keel::path_dirname(bdir);
        if (bparent != "." && bparent != bdir && keel::path_basename(bparent) == "modules") {
            searchRoots.push_back(keel::String::from(keel::path_dirname(bparent)));
        }
    }
#endif
#ifdef NUMKIT_CODEGEN_PREBUILT_DIR
    if (!keel::StringRef(NUMKIT_CODEGEN_PREBUILT_DIR).empty()) {
        searchRoots.push_back(keel::String::from(NUMKIT_CODEGEN_PREBUILT_DIR));
    }
#endif
    searchRoots.push_back(keel::path_join(prefix, "lib"));
    searchRoots.push_back(keel::path_join(prefix, "lib64"));
    searchRoots.push_back(keel::path_join(prefix, "src", "bundle", "build"));

    const keel::StringRef requiredLibs[] = {
        "numkit_codegen_core",
        "numkit",
        "numkit_graphics",
        "numkit_pkg",
        "numkit_engine",
        "numkit_crypto",
        "numkit_table",
        "numkit_time",
        "numkit_str",
        "numkit_hdf5",
        "numkit_io",
        "numkit_dsp",
        "numkit_optim",
        "numkit_ode",
        "numkit_linalg",
        "numkit_math",
        "numkit_sys",
        "numkit_value",
        "stem_signal",
        "stem_stats",
        "stem_poly",
        "stem_optim",
        "stem_quad",
        "stem_ode",
        "stem_interp",
        "stem_geom",
        "stem_specfun",
        "stem_image",
        "keel_matfile",
        "keel_hdf5",
        "keel_xls",
        "keel_csv",
        "keel_json",
        "keel_http",
        "keel_font",
        "keel_ipc",
        "keel_imagefile",
        "keel_compress",
        "keel_fft",
        "keel_sparse",
        "keel_random",
        "keel_regex",
        "keel_linalg",
        "keel_vmath",
        "hwy",
        "keel_crypto",
        "keel"
    };
    for (const keel::StringRef libName : requiredLibs) {
        keel::String found = findStaticLibInRoots(searchRoots, libName);
        if (!found.empty()) {
            opts.linkLibs.push_back(keel::move(found));
        }
    }
    return opts;
}

namespace {

keel::String resolvePlatformExePath(keel::StringRef path)
{
#ifdef _WIN32
    if (path.size() >= 4) {
        keel::StringRef tail = path.substr(path.size() - 4);
        if (tail[0] == '.'
            && (tail[1] == 'e' || tail[1] == 'E')
            && (tail[2] == 'x' || tail[2] == 'X')
            && (tail[3] == 'e' || tail[3] == 'E')) {
            return keel::String::from(path);
        }
    }
    return keel::format("{}.exe", path);
#else
    return keel::String::from(path);
#endif
}

// Shared compile core for the executable and shared-library forms; the
// only difference is the output kind (an extra /LD for MSVC, -shared
// -fPIC otherwise).
CompileResult compileImpl(keel::StringRef cppSource, keel::StringRef outPath,
                          bool sharedLib, const CompileOptions &opts)
{
    CompileResult r;
    const keel::String cxx = resolveCxx();
    if (cxx.empty()) {
        r.status = CompileStatus::Unavailable;
        return r;
    }

    const keel::String src = keel::format("{}.cpp", outPath);
    for (const auto &d : opts.defines) {
        if (!isValidDefine(d)) {
            r.status = CompileStatus::CompileError;
            r.log    = keel::format("aot: invalid preprocessor define: {}", d);
            return r;
        }
    }
    if (!writeFile(src, cppSource)) {
        r.status = CompileStatus::CompileError;
        r.log    = keel::format("aot: failed to write source file {}", src);
        return r;
    }

    const bool   isMsvc = useMsvcVcvars(cxx);
    keel::String cmd;

    const bool portable = !numkit::sys::envGet("NUMKIT_AOT_PORTABLE").empty();
#ifdef _WIN32
    // A .bat carries the (optional) vcvars call + compile, so the test
    // process needs no developer-prompt environment and we dodge cmd's
    // nested-quote hazards.
    const keel::String bat = keel::format("{}.build.bat", outPath);
    keel::String       b   = keel::String::from("@echo off\r\n");
    if (isMsvc) {
        keel::String inc, def, libs;
        for (const auto &d : opts.includeDirs) keel::format_into(inc, " /I\"{}\"", toNative(d));
        for (const auto &d : opts.defines) keel::format_into(def, " /D{}", d);
        for (const auto &l : opts.linkLibs) keel::format_into(libs, " \"{}\"", toNative(l));
        if (!opts.linkLibs.empty()) {
            libs.append(" user32.lib gdi32.lib winhttp.lib advapi32.lib");
        }
        keel::StringRef archFlags;
#if defined(_M_X64) || defined(__x86_64__)
        archFlags = portable ? keel::StringRef{} : keel::StringRef("/arch:AVX2 /Gw ");
#else
        keel::unused(portable);
#endif
        keel::format_into(b, "call \"{}\" >nul 2>&1\r\n", toNative(NUMKIT_CODEGEN_AOT_VCVARS));
        keel::format_into(b, "cl /nologo /O2 /EHsc /MD /std:c++20 {}{}{}{} \"{}\" /Fe:\"{}\" /Fo:\"{}.obj\"",
                          sharedLib ? "/LD " : "", archFlags, inc, def, toNative(src), toNative(outPath),
                          toNative(outPath));
        if (!libs.empty()) keel::format_into(b, " /link{}", libs);
        b.append("\r\n");
    } else {
        keel::String inc, def, libs;
        for (const auto &d : opts.includeDirs) keel::format_into(inc, " -I\"{}\"", toNative(d));
        for (const auto &d : opts.defines) keel::format_into(def, " -D{}", d);
        for (const auto &l : opts.linkLibs) keel::format_into(libs, " \"{}\"", toNative(l));
        if (!opts.linkLibs.empty()) {
            libs.append(" -luser32 -lgdi32 -lwinhttp -ladvapi32");
        }
        keel::StringRef nativeFlag;
        if (!portable) {
            nativeFlag = (cxx.find("zig") != keel::kInvalidIndex) ? keel::StringRef("-mcpu=native ")
                                                                  : keel::StringRef("-march=native ");
        }
        keel::format_into(b, "{} -O3 -fno-math-errno -ffp-contract=off -std=c++20 {}{}{}{} \"{}\" -o \"{}\"{}\r\n",
                          quoteCompilerCmd(cxx, /*winQuote=*/true),
                          sharedLib ? "-shared -fPIC " : "", nativeFlag, inc, def, toNative(src),
                          toNative(outPath), libs);
    }
    b.append("exit /b %ERRORLEVEL%\r\n");
    if (!writeFile(bat, b)) {
        r.status = CompileStatus::CompileError;
        r.log    = keel::format("aot: failed to write build script {}", bat);
        return r;
    }
    cmd = keel::format("\"{}\"", toNative(bat));
#else
    keel::unused(isMsvc);
    keel::String inc, def, libs;
    for (const auto &d : opts.includeDirs) keel::format_into(inc, " -I{}", shellQuotePosix(d));
    for (const auto &d : opts.defines) {
        const keel::String defFlag = keel::format("-D{}", d);
        keel::format_into(def, " {}", shellQuotePosix(defFlag));
    }
    keel::HashSet<keel::String> rpaths;
    bool inStaticGroup = false;
    for (const auto &l : opts.linkLibs) {
#  if defined(__linux__) && !defined(__EMSCRIPTEN__)
        const bool isStaticArchive = l.as_ref().ends_with(".a");
        if (isStaticArchive && !inStaticGroup) {
            libs.append(" -Wl,--start-group");
            inStaticGroup = true;
        } else if (!isStaticArchive && inStaticGroup) {
            libs.append(" -Wl,--end-group");
            inStaticGroup = false;
        }
#  endif
        keel::format_into(libs, " {}", shellQuotePosix(l));
#  ifndef __EMSCRIPTEN__
        if (isPosixSharedLibraryPath(l)) {
            const keel::StringRef dir = keel::path_dirname(l);
            if (!dir.empty() && rpaths.insert(keel::String::from(dir))) {
                const keel::String rpathFlag = keel::format("-Wl,-rpath,{}", dir);
                keel::format_into(libs, " {}", shellQuotePosix(rpathFlag));
            }
        }
#  endif
    }
    if (inStaticGroup) {
        libs.append(" -Wl,--end-group");
    }
#  ifndef __EMSCRIPTEN__
    if (!opts.linkLibs.empty()) {
        libs.append(" -pthread -ldl -lm");
#    if defined(NUMKIT_CODEGEN_LINK_CURL) && NUMKIT_CODEGEN_LINK_CURL != 0
        libs.append(" -lcurl");
#    endif
    }
#  endif
    keel::StringRef nativeFlag;
    if (!portable) {
        nativeFlag = (cxx.find("zig") != keel::kInvalidIndex) ? keel::StringRef("-mcpu=native ")
                                                              : keel::StringRef("-march=native ");
    }
    cmd = keel::format("{} -O3 -fno-math-errno -ffp-contract=off -std=c++20 {}{}{}{} {} -o {}{}",
                       quoteCompilerCmd(cxx, /*winQuote=*/false),
                       sharedLib ? "-shared -fPIC " : "",
                       nativeFlag,
                       inc, def, shellQuotePosix(src),
                       shellQuotePosix(outPath), libs);
#endif

    r.command = cmd.clone();
    keel::ProcessOptions procOpts;
    procOpts.capture_stdout = true;
    procOpts.capture_stderr = true;
    procOpts.merge_stderr = true;
    auto procRes = keel::process_run_shell(cmd, procOpts);
    if (procRes.is_err()) {
        r.log = keel::format("aot: compiler launch failed: {}", keel::error_message(procRes.error()));
        r.status = CompileStatus::CompileError;
        return r;
    }
    r.log = keel::move(procRes->stdout_text);
    const keel::String producedPath = sharedLib ? keel::String::from(outPath)
                                                : resolvePlatformExePath(outPath);
    r.status = (procRes->ok() && (fileExists(outPath) || fileExists(producedPath)))
                   ? CompileStatus::Ok
                   : CompileStatus::CompileError;
    return r;
}

} // namespace

CompileResult compileToExecutable(keel::StringRef cppSource, keel::StringRef exePath,
                                  const CompileOptions &opts)
{
    return compileImpl(cppSource, exePath, /*sharedLib=*/false, opts);
}

CompileResult compileToSharedLibrary(keel::StringRef cppSource, keel::StringRef libPath,
                                      const CompileOptions &opts)
{
    return compileImpl(cppSource, libPath, /*sharedLib=*/true, opts);
}

RunResult runExecutable(keel::StringRef exePath)
{
    RunResult r;
#ifdef __EMSCRIPTEN__
    keel::unused(exePath);
    r.log = keel::String::from("aot: runExecutable is not available under Emscripten — a native "
                               "process cannot be spawned from a WASM module. Use the desktop IDE "
                               "or the native `nk` CLI for compile-and-run.");
    return r;
#else
    keel::String resolvedExe = keel::String::from(exePath);
    if (!fileExists(resolvedExe))
        resolvedExe = resolvePlatformExePath(exePath);
    if (resolvedExe.empty() || !fileExists(resolvedExe)) {
        r.log = keel::format("aot: executable not found: {}", exePath);
        return r;
    }
    const keel::StringRef argv[] = {resolvedExe.as_ref()};
    keel::ProcessOptions opts;
    opts.capture_stdout = true;
    opts.capture_stderr = true;
    opts.merge_stderr = true;
    auto res = keel::process_run(keel::ArrayRef<keel::StringRef>(argv, 1), opts);
    if (res.is_err()) {
        r.log = keel::format("aot: failed to launch executable: {} ({})",
                             exePath, keel::error_message(res.error()));
        return r;
    }
    r.exitCode = res->exit_code;
    r.log = keel::move(res->stdout_text);
    return r;
#endif
}

} // namespace numkit::codegen::aot
