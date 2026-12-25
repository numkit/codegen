// codegen/tests/tiered_test.cpp
//
// Tiered Native JIT tests over the pure-keel pipeline (`numkit_jit_call` + ABI v3).

#include <numkit/bundle/standard_engine.hpp>
#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/driver.hpp>
#include <numkit/codegen/jit.hpp>
#include <numkit/engine/engine.hpp>
#include <numkit/value/value.hpp>

#include <keel/fs.h>
#include <keel/string.h>

#include <gtest/gtest.h>

using numkit::ValueType;
using namespace numkit::codegen;

TEST(CodegenTiered, ScalarFunctionRegisteredMatchesInterpreter)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const keel::StringRef src =
        "function y = numkit_hot(a, b)\n"
        "  y = a * a + b * 3;\n"
        "end\n";

    auto cacheDirRes = keel::fs_create_temp_dir("numkit_jit_c4_scalar_");
    ASSERT_TRUE(cacheDirRes.is_ok());
    const keel::String cacheDir = keel::move(*cacheDirRes);

    jit::JitOptions opts;
    opts.cacheDir = cacheDir.clone();
    jit::JitSession session(opts);

    numkit::StandardEngine jitEngine;
    numkit::StandardEngine refEngine;
    refEngine.eval(src);

    const auto spec = driver::parseTypeSpec("double, double");
    const auto cs = session.registerCompiledFunction(
        jitEngine, src, "numkit_hot", spec, "numkit_hot");
    EXPECT_FALSE(cs.cacheHit);
    EXPECT_EQ(cs.cacheKey.size(), 64u);

    jitEngine.eval("r = numkit_hot(3, 4);", true);
    refEngine.eval("r = numkit_hot(3, 4);", true);

    const numkit::Value *got = jitEngine.getVariable("r");
    const numkit::Value *ref = refEngine.getVariable("r");
    ASSERT_NE(got, nullptr);
    ASSERT_NE(ref, nullptr);
    EXPECT_DOUBLE_EQ(got->toScalar(), ref->toScalar());
    EXPECT_DOUBLE_EQ(got->toScalar(), 21.0);
    EXPECT_GE(session.stats().nativeCalls, 1u);

    keel::discard(keel::fs_remove_all(cacheDir));
}

TEST(CodegenTiered, ArrayInputScalarOutputAndArrayOutputParity)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const keel::StringRef src =
        "function s = numkit_sum_vec(v)\n"
        "  n = numel(v);\n"
        "  s = 0;\n"
        "  for k = 1:n\n"
        "    s = s + v(k);\n"
        "  end\n"
        "end\n"
        "function y = numkit_scale_vec(v, gain)\n"
        "  y = v .* gain + 1.5;\n"
        "end\n";

    auto cacheDirRes = keel::fs_create_temp_dir("numkit_jit_c4_arr_");
    ASSERT_TRUE(cacheDirRes.is_ok());
    const keel::String cacheDir = keel::move(*cacheDirRes);

    jit::JitOptions opts;
    opts.cacheDir = cacheDir.clone();
    jit::JitSession session(opts);

    numkit::StandardEngine jitEngine;
    numkit::StandardEngine refEngine;
    refEngine.eval(src);

    keel::discard(session.registerCompiledFunction(
        jitEngine, src, "numkit_sum_vec", driver::parseTypeSpec("double[]"), "numkit_sum_vec"));
    keel::discard(session.registerCompiledFunction(
        jitEngine, src, "numkit_scale_vec", driver::parseTypeSpec("double[], double"), "numkit_scale_vec"));

    const keel::StringRef expr =
        "v = [1.0 2.0 3.0 4.0 5.0];\n"
        "s = numkit_sum_vec(v);\n"
        "y = numkit_scale_vec(v, 2.0);\n";
    jitEngine.eval(expr, true);
    refEngine.eval(expr, true);

    EXPECT_DOUBLE_EQ(jitEngine.getVariable("s")->toScalar(), 15.0);
    EXPECT_DOUBLE_EQ(jitEngine.getVariable("s")->toScalar(), refEngine.getVariable("s")->toScalar());

    const numkit::Value *gotY = jitEngine.getVariable("y");
    const numkit::Value *refY = refEngine.getVariable("y");
    ASSERT_NE(gotY, nullptr);
    ASSERT_NE(refY, nullptr);
    ASSERT_EQ(gotY->dims(), refY->dims());
    for (keel::usize i = 0u; i < gotY->numel(); ++i)
        EXPECT_DOUBLE_EQ(gotY->data<keel::f64>()[i], refY->data<keel::f64>()[i]);

    keel::discard(keel::fs_remove_all(cacheDir));
}

TEST(CodegenTiered, MultiOutputAndSubfunctionParity)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const keel::StringRef src =
        "function [total, peak] = scale_and_peak(v, gain)\n"
        "  x = helper_affine(v, gain, 2.5);\n"
        "  total = sum(x);\n"
        "  peak = max(x);\n"
        "end\n"
        "function y = helper_affine(a, g, b)\n"
        "  y = a .* g + b;\n"
        "end\n";

    auto cacheDirRes = keel::fs_create_temp_dir("numkit_jit_c4_multi_");
    ASSERT_TRUE(cacheDirRes.is_ok());
    const keel::String cacheDir = keel::move(*cacheDirRes);

    jit::JitOptions opts;
    opts.cacheDir = cacheDir.clone();
    jit::JitSession session(opts);

    numkit::StandardEngine jitEngine;
    numkit::StandardEngine refEngine;
    refEngine.eval(src);

    keel::discard(session.registerCompiledFunction(
        jitEngine, src, "scale_and_peak", driver::parseTypeSpec("double[], double")));

    const keel::StringRef callExpr =
        "v = [1.0 4.0 2.0 8.0];\n"
        "[t, p] = scale_and_peak(v, 1.5);\n";
    jitEngine.eval(callExpr, true);
    refEngine.eval(callExpr, true);

    EXPECT_DOUBLE_EQ(jitEngine.getVariable("t")->toScalar(),
                     refEngine.getVariable("t")->toScalar());
    EXPECT_DOUBLE_EQ(jitEngine.getVariable("p")->toScalar(),
                     refEngine.getVariable("p")->toScalar());

    keel::discard(keel::fs_remove_all(cacheDir));
}

TEST(CodegenTiered, PersistentDiskCacheAndDynamicFallback)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    const keel::StringRef src =
        "function z = poly_entry(a, s)\n"
        "  if iscell(a)\n"
        "    z = a{1} + s;\n"
        "    return;\n"
        "  end\n"
        "  z = a .* 2.0 + s;\n"
        "end\n";

    auto cacheDirRes = keel::fs_create_temp_dir("numkit_jit_c4_cache_");
    ASSERT_TRUE(cacheDirRes.is_ok());
    const keel::String cacheDir = keel::move(*cacheDirRes);

    const keel::StringRef workload =
        "m = [1.0 2.0 3.0; 4.0 5.0 6.0];\n"
        "r1 = poly_entry(m, 4.0);\n"
        "r2 = poly_entry({42.0}, 8.0);\n";

    numkit::StandardEngine refEngine;
    refEngine.eval(src);
    refEngine.eval(workload, true);

    // Session 1: cold disk cache -> compile miss for matrix specialization,
    // clean VM fallback for cell argument `{42.0}`.
    {
        jit::JitOptions opts;
        opts.cacheDir                = cacheDir.clone();
        opts.hotThreshold            = 1u;
        opts.largeArrayElemThreshold = 1u;
        jit::JitSession s1(opts);

        numkit::StandardEngine eng1;
        s1.attachToEngine(eng1);
        eng1.eval(src);
        eng1.eval(workload, true);
        jit::JitSession::detachFromEngine(eng1);

        EXPECT_DOUBLE_EQ(eng1.getVariable("r2")->toScalar(), 50.0);
        const numkit::Value *got = eng1.getVariable("r1");
        const numkit::Value *ref = refEngine.getVariable("r1");
        ASSERT_NE(got, nullptr);
        ASSERT_EQ(got->dims(), ref->dims());
        for (keel::usize i = 0u; i < got->numel(); ++i)
            EXPECT_DOUBLE_EQ(got->data<keel::f64>()[i], ref->data<keel::f64>()[i]);
        EXPECT_GE(s1.stats().vmFallbackCalls, 1u);
    }

    // Session 2: fresh session against same cacheDir.
    {
        jit::JitOptions opts;
        opts.cacheDir                = cacheDir.clone();
        opts.hotThreshold            = 1u;
        opts.largeArrayElemThreshold = 1u;
        jit::JitSession s2(opts);

        const auto cs = s2.compilePluginCached(
            "function y = fast_add(a, b)\n  y = a + b;\nend\n",
            "fast_add", driver::parseTypeSpec("double, double"));
        EXPECT_FALSE(cs.cacheHit);

        const auto cs2 = s2.compilePluginCached(
            "function y = fast_add(a, b)\n  y = a + b;\nend\n",
            "fast_add", driver::parseTypeSpec("double, double"));
        EXPECT_TRUE(cs2.cacheHit);
        EXPECT_EQ(s2.stats().cacheHits, 1u);
    }

    keel::discard(keel::fs_remove_all(cacheDir));
}

TEST(CodegenTiered, LruEvictionAndClearDiskCache)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";

    auto cacheDirRes = keel::fs_create_temp_dir("numkit_jit_c4_lru_");
    ASSERT_TRUE(cacheDirRes.is_ok());
    const keel::String cacheDir = keel::move(*cacheDirRes);

    jit::JitOptions opts;
    opts.cacheDir          = cacheDir.clone();
    opts.maxDiskCacheFiles = 2u;
    jit::JitSession session(opts);

    const auto spec = driver::parseTypeSpec("double[]");
    keel::discard(session.compilePluginCached("function y = fa(x)\n y = x .* 2 + 1;\nend\n", "fa", spec));
    keel::discard(session.compilePluginCached("function y = fb(x)\n y = x .* 3 + 2;\nend\n", "fb", spec));
    keel::discard(session.compilePluginCached("function y = fc(x)\n y = x .* 5 + 4;\nend\n", "fc", spec));

    keel::usize cachedLibs = 0u;
    keel::discard(keel::fs_read_dir(cacheDir, [&](const keel::DirEntry &de) -> bool {
        if (de.is_file && de.name.find(".tmp.") == keel::kInvalidIndex)
            ++cachedLibs;
        return true;
    }));
    EXPECT_LE(cachedLibs, 2u);

    const keel::usize removed = session.clearDiskCache();
    EXPECT_EQ(removed, cachedLibs);

    keel::discard(keel::fs_remove_all(cacheDir));
}
