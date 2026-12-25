// codegen/tests/wave_c3_emitter_test.cpp — Wave C3 Pure-keel C++20 emitter E2E tests.

#include <gtest/gtest.h>

#include <numkit/bundle/standard_library.hpp>
#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/ir.hpp>
#include <numkit/codegen/keel_emitter.hpp>
#include <numkit/codegen/project_graph.hpp>
#include <numkit/engine/engine.hpp>
#include <numkit/engine/plugin_loader.hpp>

#include <keel/dynlib.h>
#include <keel/fs.h>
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

TEST(WaveC3, PureKeelMultiFuncAndMatrixE2E)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const keel::StringRef src =
        "A = [1 2; 3 4];\n"
        "B = [5 6; 7 8];\n"
        "C = A * B;\n"
        "acc = 0.0;\n"
        "for k = 1:4\n"
        "    acc = add_scaled(acc, C(k), 1.0);\n"
        "end\n"
        "v = [1.0 2.0 3.0 4.0];\n"
        "total = acc + sum(v);\n"
        "disp(total);\n"
        "function out = add_scaled(a, b, s)\n"
        "    out = a + b * s;\n"
        "end\n";

    ProjectGraph pg = buildProjectGraphFromSource(src, "pure_mat_demo.m");
    IrModule mod = lowerProjectToIr(pg, {}, LowerMode::PureKeel);
    EXPECT_FALSE(mod.requiresSdk) << mod.dumpSummary().c_str();

    KeelEmitOptions eopts;
    eopts.mode = LowerMode::PureKeel;
    eopts.emitMain = true;
    KeelEmitResult em = emitKeelCpp(mod, eopts);
    EXPECT_FALSE(em.requiresSdk);

    const keel::String gdiag = aot::validateGeneratedKeelGuidelines(em.cppSource);
    ASSERT_TRUE(gdiag.empty()) << gdiag.c_str() << "\n" << em.cppSource.c_str();

    const auto tmp = keel::fs_temp_dir();
    ASSERT_TRUE(tmp.is_ok());
    const keel::String exe = keel::path_join(*tmp, "numkit_wave_c3_pure_mat");
    const auto cr = aot::compileToExecutable(em.cppSource, exe, aot::defaultKeelCompileOptions());
    ASSERT_TRUE(cr.ok()) << cr.log.c_str() << "\nSOURCE:\n" << em.cppSource.c_str();

    const auto rr = aot::runExecutable(exe);
    EXPECT_EQ(rr.exitCode, 0) << rr.log.c_str();
    // C = [19 22; 43 50], sum(C) = 134, sum(v) = 10 -> 144
    EXPECT_NE(rr.log.find("144"), keel::kInvalidIndex) << rr.log.c_str();
}

TEST(WaveC3, SdkHybridMultiFileScriptE2E)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const auto tmp = keel::fs_temp_dir();
    ASSERT_TRUE(tmp.is_ok());
    const keel::String root = keel::path_join(*tmp, "numkit_wave_c3_hybrid_proj");
    const keel::String helpers = keel::path_join(root, "helpers");
    ASSERT_TRUE(keel::fs_create_dirs(helpers).is_ok());

    const keel::String entryFile = keel::path_join(root, "run_job.m");
    const keel::String helperFile = keel::path_join(helpers, "energy_norm.m");

    ASSERT_TRUE(keel::fs_write_text(
                    helperFile,
                    "function e = energy_norm(x)\n"
                    "    e = sum(x .* x);\n"
                    "end\n").is_ok());
    ASSERT_TRUE(keel::fs_write_text(
                    entryFile,
                    "x = [3.0 4.0];\n"
                    "val = energy_norm(x);\n"
                    "fname = 'score';\n"
                    "cfg.(fname) = val;\n"
                    "labels = {'alpha', 'beta'};\n"
                    "try\n"
                    "    fprintf('%s=%.1f\\n', labels{1}, cfg.(fname));\n"
                    "catch err\n"
                    "    disp(err.message);\n"
                    "end\n").is_ok());

    ProjectOptions popts;
    popts.recursive = true;
    ProjectGraph pg = buildProjectGraphFromFile(entryFile, popts);
    ASSERT_TRUE(pg.functions.has("energy_norm"));

    IrModule mod = lowerProjectToIr(pg, {}, LowerMode::SdkExecutable);
    EXPECT_TRUE(mod.requiresSdk);

    KeelEmitOptions eopts;
    eopts.mode = LowerMode::SdkExecutable;
    eopts.emitMain = true;
    KeelEmitResult em = emitKeelCpp(mod, eopts);

    const keel::String gdiag = aot::validateGeneratedKeelGuidelines(em.cppSource);
    ASSERT_TRUE(gdiag.empty()) << gdiag.c_str() << "\n" << em.cppSource.c_str();

    const keel::String exe = keel::path_join(*tmp, "numkit_wave_c3_sdk_hybrid");
    const auto cr = aot::compileToExecutable(em.cppSource, exe, aot::defaultSdkCompileOptions());
    ASSERT_TRUE(cr.ok()) << cr.log.c_str() << "\nSOURCE:\n" << em.cppSource.c_str();

    const auto rr = aot::runExecutable(exe);
    EXPECT_EQ(rr.exitCode, 0) << rr.log.c_str();
    EXPECT_NE(rr.log.find("alpha=25.0"), keel::kInvalidIndex) << rr.log.c_str();
}

TEST(WaveC3, CanonicalPluginAbiV3LoadModuleE2E)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const keel::StringRef src =
        "function [total, peak] = fast_metrics(x, gain)\n"
        "    y = x .* gain;\n"
        "    total = sum(y);\n"
        "    peak = max(y);\n"
        "end\n";

    ProjectOptions popts;
    popts.entryName = keel::String::from("fast_metrics");
    ProjectGraph pg = buildProjectGraphFromSource(src, "fast_metrics.m", popts);

    const InferredType entryArgs[2] = {
        InferredType::concrete(numkit::ValueType::DOUBLE, Shape::rowVector()),
        InferredType::scalar(numkit::ValueType::DOUBLE),
    };
    IrModule mod = lowerProjectToIr(pg, keel::ArrayRef<InferredType>(entryArgs, 2u),
                                    LowerMode::Plugin);
    EXPECT_FALSE(mod.requiresSdk) << mod.dumpSummary().c_str();

    KeelEmitOptions eopts;
    eopts.mode = LowerMode::Plugin;
    eopts.exportName = keel::String::from("fast_metrics");
    eopts.pluginNamespace = keel::String::from("c3plug");
    KeelEmitResult em = emitKeelCpp(mod, eopts);

    const keel::String gdiag = aot::validateGeneratedKeelGuidelines(em.cppSource);
    ASSERT_TRUE(gdiag.empty()) << gdiag.c_str() << "\n" << em.cppSource.c_str();

    const auto tmp = keel::fs_temp_dir();
    ASSERT_TRUE(tmp.is_ok());
    const keel::String libPath = keel::path_join(
        *tmp, keel::format("numkit_wave_c3_plugin{}", sharedLibExt()));
    const auto cr = aot::compileToSharedLibrary(
        em.cppSource, libPath, aot::defaultPluginCompileOptions(/*withSdk=*/false));
    ASSERT_TRUE(cr.ok()) << cr.log.c_str() << "\nSOURCE:\n" << em.cppSource.c_str();

    auto eng = numkit::makeStandardEngine();
    ASSERT_TRUE(eng->pluginLoader().loadModule(libPath, "c3plug"));
    auto res = eng->evalSafe("[t, p] = c3plug.fast_metrics([1 2 3 4], 2.5);");
    ASSERT_TRUE(res.ok) << res.errorMessage.c_str();
    const numkit::Value *t = eng->getVariable("t");
    const numkit::Value *p = eng->getVariable("p");
    ASSERT_NE(t, nullptr);
    ASSERT_NE(p, nullptr);
    EXPECT_DOUBLE_EQ(t->toScalar(), 25.0);
    EXPECT_DOUBLE_EQ(p->toScalar(), 10.0);
}

TEST(WaveC3, JitKernelDirectCallE2E)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const keel::StringRef src =
        "function y = axpy_kern(a, x, b)\n"
        "    y = a .* x + b;\n"
        "end\n";

    ProjectOptions popts;
    popts.entryName = keel::String::from("axpy_kern");
    ProjectGraph pg = buildProjectGraphFromSource(src, "axpy_kern.m", popts);

    const InferredType entryArgs[3] = {
        InferredType::scalar(numkit::ValueType::DOUBLE),
        InferredType::concrete(numkit::ValueType::DOUBLE, Shape::rowVector()),
        InferredType::concrete(numkit::ValueType::DOUBLE, Shape::rowVector()),
    };
    IrModule mod = lowerProjectToIr(pg, keel::ArrayRef<InferredType>(entryArgs, 3u),
                                    LowerMode::JitKernel);
    EXPECT_FALSE(mod.requiresSdk) << mod.dumpSummary().c_str();

    KeelEmitOptions eopts;
    eopts.mode = LowerMode::JitKernel;
    eopts.exportName = keel::String::from("axpy_kern");
    KeelEmitResult em = emitKeelCpp(mod, eopts);

    const keel::String gdiag = aot::validateGeneratedKeelGuidelines(em.cppSource);
    ASSERT_TRUE(gdiag.empty()) << gdiag.c_str() << "\n" << em.cppSource.c_str();

    const auto tmp = keel::fs_temp_dir();
    ASSERT_TRUE(tmp.is_ok());
    const keel::String libPath = keel::path_join(
        *tmp, keel::format("numkit_wave_c3_jit{}", sharedLibExt()));
    const auto cr = aot::compileToSharedLibrary(
        em.cppSource, libPath, aot::defaultPluginCompileOptions(/*withSdk=*/false));
    ASSERT_TRUE(cr.ok()) << cr.log.c_str() << "\nSOURCE:\n" << em.cppSource.c_str();

    auto libRes = keel::DynLib::open(libPath);
    ASSERT_TRUE(libRes.is_ok()) << keel::String::from(keel::error_message(libRes.error())).c_str();
    keel::DynLib lib = keel::move(*libRes);
    using JitFn = bool (*)(const numkit::Value *, keel::usize, keel::usize,
                           numkit::Value *, keel::Allocator *);
    auto fn = lib.symbol<JitFn>("numkit_jit_call");
    ASSERT_NE(fn, nullptr);

    numkit::Value args[3];
    args[0] = numkit::Value::scalar(3.0);
    args[1] = numkit::Value({1.0, 2.0, 3.0});
    args[2] = numkit::Value({1.0, 1.0, 1.0});
    numkit::Value outs[1];
    ASSERT_TRUE(fn(args, 3u, 1u, outs, nullptr));
    ASSERT_EQ(outs[0].numel(), 3u);
    EXPECT_DOUBLE_EQ(outs[0].data<keel::f64>()[0], 4.0);
    EXPECT_DOUBLE_EQ(outs[0].data<keel::f64>()[1], 7.0);
    EXPECT_DOUBLE_EQ(outs[0].data<keel::f64>()[2], 10.0);
}

} // namespace
