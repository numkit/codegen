// codegen/src/aot_nk_targets.cpp — .nk AOT compile profiles & wasm32 backend (em++ / zig c++).

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/aot_config.hpp>
#include <numkit/sys/env.hpp>
#include <numkit/sys/process.hpp>
#include <numkit/sys/toolchain.hpp>

#include <keel/array.h>
#include <keel/exception.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/process.h>
#include <keel/string.h>

namespace numkit::codegen::aot {

namespace {

void pushUniqueStr(keel::Array<keel::String> &list, keel::StringRef item)
{
    if (item.empty()) return;
    for (const auto &ex : list) {
        if (ex == item) return;
    }
    list.push_back(keel::String::from(item));
}

keel::String toNativePath(keel::StringRef s)
{
    keel::String out = keel::String::from(s);
#ifdef _WIN32
    for (keel::usize i = 0u; i < out.size(); ++i)
        if (out[i] == '/') out[i] = '\\';
#endif
    return out;
}

keel::String findLibByName(keel::ArrayRef<keel::String> roots, keel::StringRef baseName)
{
    const keel::String winName   = keel::format("{}.lib", baseName);
    const keel::String posixName = keel::format("lib{}.a", baseName);
    for (const auto &root : roots) {
        if (root.empty() || !keel::fs_exists(root)) continue;
        const keel::String cands[] = {
            keel::path_join(root, "Release", winName),
            keel::path_join(root, winName),
            keel::path_join(root, "lib", "Release", winName),
            keel::path_join(root, "lib", winName),
            keel::path_join(root, "Release", posixName),
            keel::path_join(root, posixName),
            keel::path_join(root, "lib", "Release", posixName),
            keel::path_join(root, "lib", posixName),
        };
        for (const auto &p : cands) {
            if (keel::fs_is_file(p)) return p.clone();
        }
        keel::String match;
        keel::discard(keel::fs_walk_dir(root, [&](const keel::DirEntry &e) -> bool {
            if (!e.is_file) return true;
            if (e.name == winName || e.name == posixName) {
                match = keel::String::from(e.full_path);
                return false;
            }
            return true;
        }));
        if (!match.empty()) return match;
    }
    return {};
}

keel::Array<keel::String> nkSearchRoots()
{
    keel::Array<keel::String> roots;
    const keel::String envPfx = sys::envGet("NUMKIT_PREFIX");
    if (!envPfx.empty()) {
        pushUniqueStr(roots, keel::path_join(envPfx, "lib"));
        pushUniqueStr(roots, keel::path_join(envPfx, "lib64"));
        return roots;
    }
#ifdef NUMKIT_CODEGEN_BUILD_DIR
    if (!keel::StringRef(NUMKIT_CODEGEN_BUILD_DIR).empty()) {
        const keel::StringRef bdir(NUMKIT_CODEGEN_BUILD_DIR);
        pushUniqueStr(roots, bdir);
        const keel::StringRef bp = keel::path_dirname(bdir);
        if (bp != "." && bp != bdir && keel::path_basename(bp) == "modules")
            pushUniqueStr(roots, keel::path_dirname(bp));
    }
#endif
    if (auto exeDir = keel::fs_exe_dir(); exeDir.is_ok() && !exeDir->empty() && keel::path_basename(*exeDir) == "bin") {
        const keel::String pfx = keel::path_normalize(keel::path_join(*exeDir, ".."));
        pushUniqueStr(roots, keel::path_join(pfx, "lib"));
        pushUniqueStr(roots, keel::path_join(pfx, "lib64"));
    }
    auto home = keel::fs_home_dir();
    if (home.is_ok() && !home->empty()) {
        const keel::String nk = keel::path_join(*home, ".numkit");
        pushUniqueStr(roots, keel::path_join(nk, "lib"));
        pushUniqueStr(roots, keel::path_join(nk, "lib64"));
    }
    return roots;
}

void addIncIfDir(keel::Array<keel::String> &out, keel::StringRef dir)
{
    if (!dir.empty() && keel::fs_is_dir(dir)) pushUniqueStr(out, dir);
}

void collectKeelWasiSources(keel::Array<keel::String> &srcs, bool usesJson, bool usesDsp)
{
    auto addSrcDir = [&](keel::StringRef incDir, const keel::StringRef *skip, keel::usize nSkip) {
        if (incDir.empty()) return;
        const keel::String srcDir = keel::path_join(keel::path_dirname(incDir), "src");
        if (!keel::fs_is_dir(srcDir)) return;
        keel::discard(keel::fs_walk_dir(srcDir, [&](const keel::DirEntry &e) -> bool {
            if (!e.is_file || keel::path_extension(e.name) != ".cpp") return true;
            if (e.name.contains("unity") || e.name.contains("_win32") || e.name.contains("_macos")
                || e.name.contains("_metal") || e.name.contains("_dx") || e.name.contains("_test")
                || e.name.contains("_highway") || e.name == "os_signal.cpp" || e.name == "mmap.cpp"
                || e.name == "fs.cpp") {
                return true;
            }
            for (keel::usize i = 0u; i < nSkip; ++i) {
                if (e.name == skip[i]) return true;
            }
            srcs.push_back(keel::String::from(e.full_path));
            return true;
        }));
    };
#ifdef NUMKIT_CODEGEN_KEEL_INCLUDE_DIR
    static constexpr keel::StringRef kSkipKeel[] = {"rc.cpp", "process.cpp", "thread.cpp", "sync.cpp", "socket.cpp", "dll.cpp"};
    // Include rc.cpp explicitly so Bacon-Rajan cycle collector links in WASI too.
    const keel::String rcCpp = keel::path_join(keel::path_dirname(NUMKIT_CODEGEN_KEEL_INCLUDE_DIR), "src", "rc.cpp");
    if (keel::fs_is_file(rcCpp)) pushUniqueStr(srcs, rcCpp);
    addSrcDir(NUMKIT_CODEGEN_KEEL_INCLUDE_DIR, kSkipKeel, sizeof(kSkipKeel) / sizeof(kSkipKeel[0]));
#endif
#ifdef NUMKIT_CODEGEN_KEEL_VMATH_INCLUDE_DIR
    addSrcDir(NUMKIT_CODEGEN_KEEL_VMATH_INCLUDE_DIR, nullptr, 0u);
#endif
#ifdef NUMKIT_CODEGEN_KEEL_LINALG_INCLUDE_DIR
    addSrcDir(NUMKIT_CODEGEN_KEEL_LINALG_INCLUDE_DIR, nullptr, 0u);
#endif
    if (usesJson) {
#ifdef NUMKIT_CODEGEN_KEEL_JSON_INCLUDE_DIR
        addSrcDir(NUMKIT_CODEGEN_KEEL_JSON_INCLUDE_DIR, nullptr, 0u);
#endif
    }
    if (usesDsp) {
#ifdef NUMKIT_CODEGEN_KEEL_FFT_INCLUDE_DIR
        addSrcDir(NUMKIT_CODEGEN_KEEL_FFT_INCLUDE_DIR, nullptr, 0u);
#endif
#ifdef NUMKIT_CODEGEN_KEEL_RANDOM_INCLUDE_DIR
        addSrcDir(NUMKIT_CODEGEN_KEEL_RANDOM_INCLUDE_DIR, nullptr, 0u);
#endif
#ifdef NUMKIT_CODEGEN_STEM_SIGNAL_INCLUDE_DIR
        addSrcDir(NUMKIT_CODEGEN_STEM_SIGNAL_INCLUDE_DIR, nullptr, 0u);
#endif
    }
}

} // namespace

CompileOptions defaultNkCompileOptions(bool requiresSdk, bool requiresUi,
                                       bool usesJson, bool usesDsp)
{
    CompileOptions opts = requiresSdk ? defaultSdkCompileOptions() : defaultKeelCompileOptions();
#ifdef NUMKIT_CODEGEN_KEEL_JSON_INCLUDE_DIR
    if (usesJson) addIncIfDir(opts.includeDirs, NUMKIT_CODEGEN_KEEL_JSON_INCLUDE_DIR);
#endif
#ifdef NUMKIT_CODEGEN_KEEL_FFT_INCLUDE_DIR
    if (usesDsp) addIncIfDir(opts.includeDirs, NUMKIT_CODEGEN_KEEL_FFT_INCLUDE_DIR);
#endif
#ifdef NUMKIT_CODEGEN_KEEL_RANDOM_INCLUDE_DIR
    if (usesDsp) addIncIfDir(opts.includeDirs, NUMKIT_CODEGEN_KEEL_RANDOM_INCLUDE_DIR);
#endif
#ifdef NUMKIT_CODEGEN_STEM_SIGNAL_INCLUDE_DIR
    if (usesDsp) addIncIfDir(opts.includeDirs, NUMKIT_CODEGEN_STEM_SIGNAL_INCLUDE_DIR);
#endif
    if (requiresUi) {
#ifdef NUMKIT_CODEGEN_ENGINE_INCLUDE_DIR
        addIncIfDir(opts.includeDirs, NUMKIT_CODEGEN_ENGINE_INCLUDE_DIR);
#endif
#ifdef NUMKIT_CODEGEN_BUNDLE_INCLUDE_DIR
        addIncIfDir(opts.includeDirs, NUMKIT_CODEGEN_BUNDLE_INCLUDE_DIR);
#endif
    }

    if (!requiresSdk) {
        const keel::Array<keel::String> roots = nkSearchRoots();
        if (usesJson) {
            if (keel::String lib = findLibByName(roots, "keel_json"); !lib.empty())
                pushUniqueStr(opts.linkLibs, lib);
        }
        if (usesDsp) {
            static constexpr keel::StringRef kDspLibs[] = {"stem_signal", "keel_fft", "keel_random"};
            for (keel::StringRef nm : kDspLibs) {
                if (keel::String lib = findLibByName(roots, nm); !lib.empty())
                    pushUniqueStr(opts.linkLibs, lib);
            }
        }
        if (requiresUi) {
            static constexpr keel::StringRef kUiLibs[] = {
                "numkit_ui_native", "guikit_native", "guikit_gl", "guikit_text", "guikit_core",
                "keel_font", "keel_imagefile", "keel_compress", "keel_json", "keel_linalg", "keel_vmath", "keel",
            };
            keel::Array<keel::String> ordered;
            for (keel::StringRef nm : kUiLibs) {
                if (keel::String lib = findLibByName(roots, nm); !lib.empty())
                    pushUniqueStr(ordered, lib);
            }
            for (const auto &ex : opts.linkLibs) pushUniqueStr(ordered, ex);
            opts.linkLibs = keel::move(ordered);
        }
    }
    return opts;
}

CompileResult compileToWasm32(keel::StringRef cppSource, keel::StringRef wasmPath,
                              const CompileOptions &opts, bool requiresUi,
                              bool usesJson, bool usesDsp)
{
    CompileResult r;
    const bool hasEmxx = sys::isCommandAvailable("em++");
    auto zig = sys::findZig();
    if (!hasEmxx && !zig.found) {
        r.status = CompileStatus::Unavailable;
        r.log    = keel::String::from("wasm32: neither `em++` nor `zig` found on PATH or ~/.numkit/toolchain");
        return r;
    }
    if (requiresUi && !hasEmxx) {
        r.status = CompileStatus::CompileError;
        r.log    = keel::String::from(
            "wasm32: target uses `use(\"ui\")`, which requires Emscripten (`em++`) with WebGPU/WebGL; "
            "install emsdk or compile a headless/compute .nk module with `zig c++ -target wasm32-wasi`.");
        return r;
    }

    const keel::String srcPath = keel::format("{}.cpp", wasmPath);
    if (keel::fs_write_text(srcPath, cppSource).is_err()) {
        r.status = CompileStatus::CompileError;
        r.log    = keel::format("wasm32: failed to write {}", srcPath);
        return r;
    }

    keel::String inc;
    for (const auto &d : opts.includeDirs) keel::format_into(inc, " -I\"{}\"", toNativePath(d));
    keel::String def;
    for (const auto &d : opts.defines) keel::format_into(def, " -D{}", d);

    keel::Array<keel::String> extraSrcs;
    collectKeelWasiSources(extraSrcs, usesJson, usesDsp);
    keel::String extra;
    for (const auto &es : extraSrcs) keel::format_into(extra, " \"{}\"", toNativePath(es));

    keel::String cmd;
    keel::String abiPath;
    if (hasEmxx) {
        cmd = keel::format("em++ -std=c++20 -O2 -fno-exceptions -fno-rtti -DKEEL_NO_EXCEPTIONS_RTTI=1{}{} \"{}\" {} -o \"{}\"",
                           inc, def, toNativePath(srcPath), extra, toNativePath(wasmPath));
    } else {
        abiPath = keel::format("{}.wasi_abi.cpp", wasmPath);
        static constexpr keel::StringRef kWasiAbiShim =
            "#include <stdint.h>\n"
            "#include <keel/atomic.h>\n"
            "#include <keel/sync.h>\n"
            "extern \"C\" int __cxa_guard_acquire(uint64_t *g) { return (*reinterpret_cast<uint8_t *>(g) == 0u) ? 1 : 0; }\n"
            "extern \"C\" void __cxa_guard_release(uint64_t *g) { *reinterpret_cast<uint8_t *>(g) = 1u; }\n"
            "extern \"C\" void __cxa_guard_abort(uint64_t *) {}\n"
            "extern \"C\" void __cxa_pure_virtual() { __builtin_trap(); }\n"
            "extern \"C\" int __cxa_thread_atexit(void (*)(void *), void *, void *) { return 0; }\n"
            "namespace keel {\n"
            "Mutex::Mutex() noexcept = default;\n"
            "void Mutex::lock() noexcept {}\n"
            "void Mutex::unlock() noexcept {}\n"
            "bool Mutex::try_lock() noexcept { return true; }\n"
            "u64 thread_id() noexcept { return 1ULL; }\n"
            "namespace detail {\n"
            "void once_flag_wait(Atomic<u32> &) noexcept {}\n"
            "void once_flag_wake(Atomic<u32> &) noexcept {}\n"
            "}\n"
            "}\n";
        if (keel::fs_write_text(abiPath, kWasiAbiShim).is_err()) {
            r.status = CompileStatus::CompileError;
            r.log    = keel::format("wasm32: failed to write {}", abiPath);
            return r;
        }
        // Step 1: compile each .cpp with `zig c++ -target wasm32-wasi -c` (gets Zig's configured libc++ headers).
        // Step 2: link with `zig cc -target wasm32-wasi` (skips Zig 0.13's broken WASI libc++ thread sources).
        const keel::String objDir = keel::format("{}.wasi_objs", wasmPath);
        keel::discard(keel::fs_remove_all(objDir));
        keel::discard(keel::fs_create_dirs(objDir));
        keel::Array<keel::String> allSrcs;
        allSrcs.push_back(srcPath.clone());
        allSrcs.push_back(abiPath.clone());
        for (const auto &es : extraSrcs) allSrcs.push_back(es.clone());
        keel::String objList;
        keel::String logAll;
        bool compileOk = true;
        for (keel::usize i = 0u; i < allSrcs.size(); ++i) {
            const keel::String objPath = keel::path_join(objDir, keel::format("u{}.o", i));
            const keel::String ccmd = keel::format(
                "\"{}\" c++ -target wasm32-wasi -std=c++20 -O2 -fno-exceptions -fno-rtti -DKEEL_NO_EXCEPTIONS_RTTI=1 -D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS{}{} -c \"{}\" -o \"{}\"",
                toNativePath(zig.path), inc, def, toNativePath(allSrcs[i]), toNativePath(objPath));
            keel::ProcessOptions cpopts;
            cpopts.capture_stdout = true;
            cpopts.capture_stderr = true;
            cpopts.merge_stderr = true;
            auto cpr = keel::process_run_shell(ccmd, cpopts);
            if (cpr.is_err() || !cpr->ok()) {
                compileOk = false;
                if (cpr.is_ok()) logAll.append(cpr->stdout_text.as_ref());
                else logAll.append(keel::error_message(cpr.error()));
                r.command = ccmd.clone();
                break;
            }
            keel::format_into(objList, " \"{}\"", toNativePath(objPath));
        }
        keel::discard(keel::fs_remove(abiPath));
        if (!compileOk) {
            keel::discard(keel::fs_remove_all(objDir));
            r.status = CompileStatus::CompileError;
            r.log = keel::move(logAll);
            return r;
        }
        cmd = keel::format("\"{}\" cc -target wasm32-wasi -O2{} -o \"{}\"",
                           toNativePath(zig.path), objList, toNativePath(wasmPath));
        r.command = cmd.clone();
        keel::ProcessOptions lpopts;
        lpopts.capture_stdout = true;
        lpopts.capture_stderr = true;
        lpopts.merge_stderr = true;
        auto lpr = keel::process_run_shell(cmd, lpopts);
        keel::discard(keel::fs_remove_all(objDir));
        if (lpr.is_err()) {
            r.status = CompileStatus::CompileError;
            r.log = keel::format("wasm32: failed to launch linker: {}", keel::error_message(lpr.error()));
            return r;
        }
        r.log = keel::move(lpr->stdout_text);
        r.status = (lpr->ok() && keel::fs_is_file(wasmPath)) ? CompileStatus::Ok : CompileStatus::CompileError;
        return r;
    }
    r.command = cmd.clone();

    keel::ProcessOptions popts;
    popts.capture_stdout = true;
    popts.capture_stderr = true;
    popts.merge_stderr = true;
    auto pr = keel::process_run_shell(cmd, popts);
    if (!abiPath.empty()) keel::discard(keel::fs_remove(abiPath));
    if (pr.is_err()) {
        r.status = CompileStatus::CompileError;
        r.log    = keel::format("wasm32: failed to launch compiler: {}", keel::error_message(pr.error()));
        return r;
    }
    r.log = keel::move(pr->stdout_text);
    r.status = (pr->ok() && keel::fs_is_file(wasmPath)) ? CompileStatus::Ok : CompileStatus::CompileError;
    return r;
}

} // namespace numkit::codegen::aot
