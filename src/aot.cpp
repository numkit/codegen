// codegen/src/aot.cpp — see aot.hpp.

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/aot_config.hpp>
#include <numkit/sys/toolchain.hpp>
#include <numkit/sys/env.hpp>
#include <numkit/sys/process.hpp>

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

struct ResolvedCompiler {
    keel::String cxx;
    keel::String vcvars;
    bool         isMsvc = false;
};

#ifdef _WIN32
keel::String findLocalMsvcVcvars()
{
    const keel::String envVc = sys::envGet("NUMKIT_VCVARS");
    if (!envVc.empty() && fileExists(envVc))
        return envVc.clone();

    if constexpr (NUMKIT_CODEGEN_AOT_IS_MSVC != 0) {
        if (fileExists(NUMKIT_CODEGEN_AOT_VCVARS))
            return keel::String::from(NUMKIT_CODEGEN_AOT_VCVARS);
    }

    const keel::Array<sys::ToolInfo> all = sys::findAllCxxCompilers();
    for (const auto &ti : all) {
        if (ti.name == "msvc" && !ti.path.empty()) {
            keel::String cand = keel::path_join(keel::path_join(ti.path, "VC", "Auxiliary"), "Build", "vcvars64.bat");
            if (fileExists(cand)) return cand;
        }
    }

    static constexpr keel::StringRef kVsFallbacks[] = {
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Professional\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Enterprise\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\Professional\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\Enterprise\\VC\\Auxiliary\\Build\\vcvars64.bat",
    };
    for (keel::StringRef fb : kVsFallbacks) {
        if (fileExists(fb)) return keel::String::from(fb);
    }
    return {};
}
#endif

// Runtime C++ compiler selection matched to the build ABI:
//   1. NUMKIT_CXX env override (highest priority)
//   2. NUMKIT_USE_ZIG=1 -> portable/system `zig c++` via numkit::sys::findZig()
//   3. MSVC-ABI build -> local MSVC via NUMKIT_VCVARS / build-time vcvars / vswhere
//   4. Itanium-ABI build -> build-time compiler, then zig c++ / clang++ / g++
ResolvedCompiler resolveCompiler(bool hasLinkLibs)
{
    ResolvedCompiler out;
    keel::String env = sys::envGet("NUMKIT_CXX");
    if (!env.empty()) {
        out.cxx = keel::move(env);
#ifdef _WIN32
        const keel::String envVc = sys::envGet("NUMKIT_VCVARS");
        if (!envVc.empty() && fileExists(envVc)) {
            out.vcvars = envVc.clone();
            out.isMsvc = true;
        } else if (NUMKIT_CODEGEN_AOT_IS_MSVC != 0
                   && out.cxx == NUMKIT_CODEGEN_AOT_CXX
                   && fileExists(NUMKIT_CODEGEN_AOT_VCVARS)) {
            out.vcvars = keel::String::from(NUMKIT_CODEGEN_AOT_VCVARS);
            out.isMsvc = true;
        }
#endif
        return out;
    }

    if (sys::envGet("NUMKIT_USE_ZIG") == "1") {
        auto zig = sys::findZig();
        if (zig.found) {
            out.cxx = keel::format("{} c++", zig.path);
            return out;
        }
    }

    if constexpr (NUMKIT_CODEGEN_ABI_MSVC != 0) {
#ifdef _WIN32
        keel::String vc = findLocalMsvcVcvars();
        if (!vc.empty()) {
            out.cxx    = keel::String::from("cl");
            out.vcvars = keel::move(vc);
            out.isMsvc = true;
            return out;
        }
#endif
        if (!hasLinkLibs) {
            const keel::Array<sys::ToolInfo> all = sys::findAllCxxCompilers();
            for (const auto &ti : all) {
                if (ti.found && ti.name != "msvc") {
                    out.cxx = ti.extraArgs.empty() ? ti.path.clone()
                                                   : keel::format("{} {}", ti.path, ti.extraArgs);
                    return out;
                }
            }
        }
        return out;
    } else {
        if constexpr (NUMKIT_CODEGEN_AOT_AVAILABLE != 0) {
            if (!keel::StringRef(NUMKIT_CODEGEN_AOT_CXX).empty()
                && (fileExists(NUMKIT_CODEGEN_AOT_CXX) || sys::isCommandAvailable(NUMKIT_CODEGEN_AOT_CXX))) {
                out.cxx = keel::String::from(NUMKIT_CODEGEN_AOT_CXX);
                return out;
            }
        }
        const keel::Array<sys::ToolInfo> all = sys::findAllCxxCompilers();
        for (const auto &ti : all) {
            if (ti.found && ti.name != "msvc") {
                out.cxx = ti.extraArgs.empty() ? ti.path.clone()
                                               : keel::format("{} {}", ti.path, ti.extraArgs);
                return out;
            }
        }
        return out;
    }
}

} // namespace

bool available() { return !resolveCompiler(/*hasLinkLibs=*/true).cxx.empty(); }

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
    const ResolvedCompiler resolved = resolveCompiler(!opts.linkLibs.empty());
    if (resolved.cxx.empty()) {
        r.status = CompileStatus::Unavailable;
        return r;
    }
    const keel::String &cxx = resolved.cxx;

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

    const bool   isMsvc = resolved.isMsvc;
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
            libs.append(" user32.lib gdi32.lib opengl32.lib shell32.lib ole32.lib winhttp.lib advapi32.lib ws2_32.lib secur32.lib crypt32.lib ncrypt.lib bcrypt.lib");
        }
        keel::StringRef archFlags;
#if defined(_M_X64) || defined(__x86_64__)
        archFlags = portable ? keel::StringRef{} : keel::StringRef("/arch:AVX2 /Gw ");
#else
        keel::unused(portable);
#endif
        keel::format_into(b, "call \"{}\" >nul 2>&1\r\n", toNative(resolved.vcvars));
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
            libs.append(" -luser32 -lgdi32 -lopengl32 -lshell32 -lole32 -lwinhttp -ladvapi32 -lws2_32 -lsecur32 -lcrypt32 -lncrypt -lbcrypt");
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
                               "or the native `numkit` CLI for compile-and-run.");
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
