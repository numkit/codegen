// codegen/tests/wave_c4_differential_e2e_test.cpp
//
// Wave C4 differential end-to-end tests comparing compiled pure-keel / hybrid
// executables and plugins against StandardEngine.

#include <gtest/gtest.h>

#include <numkit/bundle/standard_engine.hpp>
#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/driver.hpp>
#include <numkit/engine/plugin_loader.hpp>

#include <keel/fs.h>
#include <keel/process.h>
#include <keel/string.h>

namespace {

using namespace numkit::codegen;

keel::StringRef sharedLibExt() noexcept
{
#if defined(_WIN32)
    return ".dll";
#elif defined(__APPLE__)
    return ".dylib";
#else
    return ".so";
#endif
}

TEST(WaveC4, ChainedDynamicLvaluesAndAnonClosureMatchEngine)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const auto tmp = keel::fs_temp_dir();
    ASSERT_TRUE(tmp.is_ok());
    const keel::String root = keel::path_join(*tmp, "numkit_wave_c4_dyn_closure");
    ASSERT_TRUE(keel::fs_create_dirs(root).is_ok());
    const keel::String scriptPath = keel::path_join(root, "case_dyn.m");

    const keel::StringRef src =
        "a = 2.5;\n"
        "b = 1.0;\n"
        "fn = @(f) a .* f + b;\n"
        "tags = {'alpha', 'beta'};\n"
        "cache = struct();\n"
        "vals = struct();\n"
        "for idx = 1:numel(tags)\n"
        "    t = tags{idx};\n"
        "    cache.(t).grid = zeros(2, 3);\n"
        "    row = fn([1.0 2.0 3.0] + idx);\n"
        "    cache.(t).grid(2, :) = row;\n"
        "    vals.(t) = [10.0 20.0 30.0 + idx];\n"
        "end\n"
        "fprintf('OUT=%.2f,%.2f,%.2f\\n', cache.alpha.grid(2, 3), cache.beta.grid(2, 2), vals.beta(end));\n";

    ASSERT_TRUE(keel::fs_write_text(scriptPath, src).is_ok());

    // Reference: StandardEngine.
    numkit::StandardEngine refEng;
    const auto ev = refEng.evalSafe(src);
    ASSERT_TRUE(ev.ok) << ev.errorMessage.c_str();
    const auto refA = refEng.eval("cache.alpha.grid(2, 3)", true).toScalar();
    const auto refB = refEng.eval("cache.beta.grid(2, 2)", true).toScalar();
    const auto refC = refEng.eval("vals.beta(end)", true).toScalar();

    // Compiled hybrid executable.
    const keel::String exePath = keel::path_join(
        root, keel::format("case_dyn{}", keel::process_exe_extension()));
    driver::BuildOptions opts;
    opts.mode = LowerMode::SdkExecutable;
    const aot::CompileResult cr = driver::compileFileToExecutable(scriptPath, exePath, opts);
    ASSERT_TRUE(cr.ok()) << cr.log.c_str();

    const aot::RunResult rr = aot::runExecutable(exePath);
    EXPECT_EQ(rr.exitCode, 0) << rr.log.c_str();
    const keel::String expectedLine = keel::format("OUT={:.2f},{:.2f},{:.2f}", refA, refB, refC);
    EXPECT_NE(rr.log.find(expectedLine), keel::kInvalidIndex)
        << "expected: " << expectedLine.c_str() << "\ngot: " << rr.log.c_str();

    keel::discard(keel::fs_remove_all(root));
}

TEST(WaveC4, MultiOutputRecursionClassesAndScriptOrigin)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const auto tmp = keel::fs_temp_dir();
    ASSERT_TRUE(tmp.is_ok());
    const keel::String root = keel::path_join(*tmp, "numkit_wave_c4_oop_rec");
    ASSERT_TRUE(keel::fs_create_dirs(root).is_ok());

    const keel::String valCls = keel::path_join(root, "PairBox.m");
    const keel::String hndCls = keel::path_join(root, "AccCounter.m");
    const keel::String script = keel::path_join(root, "run_all.m");

    ASSERT_TRUE(keel::fs_write_text(
                    valCls,
                    "classdef PairBox\n"
                    "    properties\n"
                    "        x\n"
                    "    end\n"
                    "    methods\n"
                    "        function obj = PairBox(v)\n"
                    "            obj.x = v;\n"
                    "        end\n"
                    "        function r = scaled(obj, k)\n"
                    "            r = obj.x * k;\n"
                    "        end\n"
                    "    end\n"
                    "end\n").is_ok());

    ASSERT_TRUE(keel::fs_write_text(
                    hndCls,
                    "classdef AccCounter < handle\n"
                    "    properties\n"
                    "        n\n"
                    "    end\n"
                    "    methods\n"
                    "        function obj = AccCounter(init)\n"
                    "            obj.n = init;\n"
                    "        end\n"
                    "        function add(obj, d)\n"
                    "            obj.n = obj.n + d;\n"
                    "        end\n"
                    "    end\n"
                    "end\n").is_ok());

    ASSERT_TRUE(keel::fs_write_text(
                    script,
                    "p = PairBox(7);\n"
                    "c = AccCounter(3);\n"
                    "c.add(5);\n"
                    "[f5, d5] = fact_and_double(5);\n"
                    "announce_void(f5 + d5);\n"
                    "fp = mfilename('fullpath');\n"
                    "[fdir, nm, ~] = fileparts(fp);\n"
                    "fprintf('RES=%d,%d,%d,%d,%d,%s\\n', p.scaled(2), c.n, f5, d5, ~isempty(fdir), nm);\n"
                    "function [fv, dv] = fact_and_double(k)\n"
                    "    if k <= 1\n"
                    "        fv = 1;\n"
                    "    else\n"
                    "        [sub, ~] = fact_and_double(k - 1);\n"
                    "        fv = k * sub;\n"
                    "    end\n"
                    "    dv = 2 * k;\n"
                    "end\n"
                    "function announce_void(v)\n"
                    "    fprintf('VOID=%d\\n', v);\n"
                    "end\n").is_ok());

    const keel::String exePath = keel::path_join(
        root, keel::format("run_all{}", keel::process_exe_extension()));
    driver::BuildOptions opts;
    opts.mode = LowerMode::SdkExecutable;
    const aot::CompileResult cr = driver::compileFileToExecutable(script, exePath, opts);
    ASSERT_TRUE(cr.ok()) << cr.log.c_str();

    const aot::RunResult rr = aot::runExecutable(exePath);
    EXPECT_EQ(rr.exitCode, 0) << rr.log.c_str();
    EXPECT_NE(rr.log.find("VOID=130"), keel::kInvalidIndex) << rr.log.c_str();
    EXPECT_NE(rr.log.find("RES=14,8,120,10,1,run_all"), keel::kInvalidIndex) << rr.log.c_str();

    keel::discard(keel::fs_remove_all(root));
}

TEST(WaveC4, CliPureKeelAndPluginBuildE2E)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const auto tmp = keel::fs_temp_dir();
    ASSERT_TRUE(tmp.is_ok());
    const keel::String root = keel::path_join(*tmp, "numkit_wave_c4_cli");
    ASSERT_TRUE(keel::fs_create_dirs(root).is_ok());

    const keel::String pureScript = keel::path_join(root, "pure_sum.m");
    const keel::String pureExe = keel::path_join(
        root, keel::format("pure_sum{}", keel::process_exe_extension()));
    ASSERT_TRUE(keel::fs_write_text(
                    pureScript,
                    "s = 0;\n"
                    "for k = 1:10\n"
                    "    s = s + k;\n"
                    "end\n"
                    "disp(s);\n").is_ok());

    const keel::StringRef pureArgs[5] = {
        pureScript.as_ref(), "--pure-keel", "--build", "-o", pureExe.as_ref()
    };
    ASSERT_EQ(driver::runCodegenCli("numkit", pureArgs, true), 0);
    const aot::RunResult rr = aot::runExecutable(pureExe);
    EXPECT_EQ(rr.exitCode, 0) << rr.log.c_str();
    EXPECT_NE(rr.log.find("55"), keel::kInvalidIndex) << rr.log.c_str();

    // Build and load a plugin via CLI.
    const keel::String plugSrc = keel::path_join(root, "dot_gain.m");
    const keel::String plugLib = keel::path_join(
        root, keel::format("dot_gain{}", sharedLibExt()));
    ASSERT_TRUE(keel::fs_write_text(
                    plugSrc,
                    "function r = dot_gain(x, y, g)\n"
                    "    r = sum(x .* y) * g;\n"
                    "end\n").is_ok());

    const keel::StringRef plugArgs[9] = {
        plugSrc.as_ref(), "--plugin", "dot_gain", "--namespace", "c4cli",
        "--args", "double[], double[], double", "-o", plugLib.as_ref()
    };
    ASSERT_EQ(driver::runCodegenCli("numkit", plugArgs, true), 0);

    auto eng = numkit::makeStandardEngine();
    ASSERT_TRUE(eng->pluginLoader().loadModule(plugLib, "c4cli"));
    const auto ev = eng->evalSafe("out = c4cli.dot_gain([1 2 3], [4 5 6], 2.0);");
    ASSERT_TRUE(ev.ok) << ev.errorMessage.c_str();
    const numkit::Value *outVal = eng->getVariable("out");
    ASSERT_NE(outVal, nullptr);
    EXPECT_DOUBLE_EQ(outVal->toScalar(), 64.0);

    keel::discard(keel::fs_remove_all(root));
}

} // namespace
