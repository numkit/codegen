// codegen/src/driver_cli.cpp — pure-keel CLI entrypoint (`numkit build` / `codegen`).

#include <numkit/codegen/driver.hpp>

#include <keel/exception.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/process.h>
#include <keel/string.h>

namespace numkit::codegen::driver {

namespace {

constexpr keel::StringRef sharedLibExt() noexcept
{
#if defined(_WIN32)
    return ".dll";
#elif defined(__APPLE__)
    return ".dylib";
#else
    return ".so";
#endif
}

bool hasBinaryExtension(keel::StringRef p) noexcept
{
    const keel::StringRef ext = keel::path_extension(p);
    return ext == ".exe" || ext == ".EXE" || ext == ".out";
}

void printCliUsage(keel::StringRef prog) noexcept
{
    keel::eprintln(
        "usage: {} <file.m|file.nk> [options]\n"
        "  -o <path>            output C++ file, executable, wasm module, or plugin shared library\n"
        "  --build              compile to native executable (or shared lib with --plugin)\n"
        "  --target <arch>      target architecture: host (default) or wasm32\n"
        "  --run                compile and run immediately\n"
        "  --pure-keel          reject dynamic constructs; emit zero-Engine pure-keel C++20\n"
        "  --plugin [name]      emit/build canonical ABI v3 NumKit plugin module\n"
        "  --namespace <ns>     plugin namespace passed to PluginContext::registerFunction\n"
        "  --entry <name>       entry function name\n"
        "  --args \"<spec>\"      entry parameter types (e.g. \"double[], double\")\n"
        "  -I <dir>             additional .m project search directory\n",
        prog);
}

struct TempDirGuard {
    keel::String dir;
    ~TempDirGuard() noexcept
    {
        if (!dir.empty())
            keel::discard(keel::fs_remove_all(dir));
    }
};

} // namespace

keel::i32 runCodegenCli(keel::StringRef progName,
                        keel::ArrayRef<keel::StringRef> args,
                        bool defaultBuild)
{
    keel::String file, outPath, argsSpec, entry, pluginExport, pluginNs, targetStr;
    keel::Array<keel::String> searchPaths;
    bool buildFlag = defaultBuild;
    bool runFlag   = false;
    bool pureKeel  = false;
    bool pluginSet = false;

    for (keel::usize i = 0u; i < args.size(); ++i) {
        const keel::StringRef a = args[i];
        auto needVal = [&](keel::StringRef flag) -> keel::String {
            if (i + 1u >= args.size())
                throw keel::Exception(keel::format("missing value for {}", flag).c_str());
            return keel::String::from(args[++i]);
        };
        if (a == "-h" || a == "--help") {
            printCliUsage(progName);
            return 0;
        } else if (a == "--build") {
            buildFlag = true;
        } else if (a == "--target") {
            targetStr = needVal("--target");
            buildFlag = true;
        } else if (a.starts_with("--target=")) {
            targetStr = keel::String::from(a.substr(9u));
            buildFlag = true;
        } else if (a == "--run") {
            runFlag = true;
        } else if (a == "--pure-keel") {
            pureKeel = true;
        } else if (a == "--plugin") {
            pluginSet = true;
            if (i + 1u < args.size() && !args[i + 1u].empty() && args[i + 1u][0u] != '-') {
                // Only treat next arg as export name if we already have an input file or it is not a .m file.
                const keel::StringRef nxt = args[i + 1u];
                if (!file.empty() || (!nxt.ends_with(".m") && !nxt.ends_with(".nk")))
                    pluginExport = keel::String::from(args[++i]);
            }
        } else if (a == "--namespace") {
            pluginNs = needVal("--namespace");
        } else if (a == "--entry") {
            entry = needVal("--entry");
        } else if (a == "--args") {
            argsSpec = needVal("--args");
        } else if (a == "-o") {
            outPath = needVal("-o");
        } else if (a == "-I") {
            searchPaths.push_back(needVal("-I"));
        } else if (a == "--ops-kernels" || a == "--bridge") {
            // Accepted for backwards CLI compatibility; pure-keel pipeline enables both by default.
        } else if (!a.empty() && a[0u] == '-') {
            keel::eprintln("error: unknown option {}", a);
            printCliUsage(progName);
            return 2;
        } else if (file.empty()) {
            file = keel::String::from(a);
        } else {
            keel::eprintln("error: unexpected extra argument {}", a);
            return 2;
        }
    }

    if (file.empty()) {
        keel::eprintln("error: no input file");
        printCliUsage(progName);
        return 2;
    }
    if (!outPath.empty() && hasBinaryExtension(outPath) && !pluginSet)
        buildFlag = true;
    if (pureKeel && pluginSet) {
        keel::eprintln("error: --pure-keel and --plugin are mutually exclusive");
        return 2;
    }

    try {
        BuildOptions opts;
        if (!targetStr.empty()) {
            if (targetStr == "wasm32" || targetStr == "wasm") opts.targetArch = aot::TargetArch::Wasm32;
            else if (targetStr == "host" || targetStr == "native") opts.targetArch = aot::TargetArch::Host;
            else {
                keel::eprintln("error: unknown --target '{}' (expected host or wasm32)", targetStr);
                return 2;
            }
        }
        opts.entryName       = entry.clone();
        opts.pluginNamespace = pluginNs.clone();
        opts.searchPaths     = searchPaths.clone();
        opts.paramTypes      = parseTypeSpec(argsSpec);
        if (pluginSet) {
            opts.mode       = LowerMode::Plugin;
            opts.emitMain   = false;
            opts.exportName = pluginExport.empty()
                                  ? keel::String::from(keel::path_stem(file))
                                  : pluginExport.clone();
        } else if (pureKeel) {
            opts.mode = LowerMode::PureKeel;
        } else {
            opts.mode = LowerMode::SdkExecutable;
        }

        if (buildFlag || runFlag) {
            if (!aot::available()) {
                keel::eprintln("error: no C++ compiler configured (set NUMKIT_CXX or install zig/clang/msvc)");
                return 1;
            }
            if (pluginSet) {
                keel::String libOut = outPath.empty()
                                          ? keel::format("{}{}", keel::path_stem(file), sharedLibExt())
                                          : outPath.clone();
                const aot::CompileResult cr = compileFileToPlugin(file, libOut, opts);
                if (!cr.ok()) {
                    keel::eprintln("error: plugin compilation failed:\n{}", cr.log);
                    return 1;
                }
                keel::eprintln("numkit_codegen: built plugin -> {}", libOut);
                return 0;
            }

            TempDirGuard tempDir;
            keel::String exeOut;
            const bool isWasm = (opts.targetArch == aot::TargetArch::Wasm32);
            if (buildFlag) {
                exeOut = outPath.empty()
                             ? keel::format("{}{}", keel::path_stem(file),
                                            isWasm ? keel::StringRef(".wasm") : keel::process_exe_extension())
                             : outPath.clone();
                if (keel::path_extension(exeOut).empty()) {
                    if (isWasm) exeOut.append(".wasm");
                    else if (!keel::process_exe_extension().empty()) exeOut.append(keel::process_exe_extension());
                }
            } else {
                auto tmp = keel::fs_create_temp_dir("numkit_aot_");
                if (tmp.is_err()) {
                    keel::eprintln("error: failed to create temporary directory");
                    return 1;
                }
                tempDir.dir = keel::move(*tmp);
                exeOut = keel::path_join(tempDir.dir,
                                         keel::format("app{}", keel::process_exe_extension()));
            }

            const aot::CompileResult cr = compileFileToExecutable(file, exeOut, opts);
            if (!cr.ok()) {
                keel::eprintln("error: compilation failed:\n{}", cr.log);
                return 1;
            }
            if (buildFlag)
                keel::eprintln("numkit_codegen: built executable -> {}", exeOut);
            if (!runFlag)
                return 0;

            const aot::RunResult rr = aot::runExecutable(exeOut);
            if (!rr.log.empty())
                keel::print("{}", rr.log);
            return rr.exitCode;
        }

        const KeelEmitResult em = transpileFile(file, opts);
        if (outPath.empty()) {
            keel::print("{}", em.cppSource);
        } else {
            if (keel::fs_write_text(outPath, em.cppSource).is_err()) {
                keel::eprintln("error: failed writing {}", outPath);
                return 1;
            }
        }
        keel::eprintln("numkit_codegen: emitted '{}' (sdk={})",
                       em.entryCppName, em.requiresSdk ? "true" : "false");
        return 0;
    } catch (const keel::Exception &ex) {
        keel::eprintln("error: {}", ex.what());
        return 1;
    }
}

} // namespace numkit::codegen::driver
