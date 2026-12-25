// codegen/tests/driver_test.cpp
//
// Unit tests for the unified pure-keel codegen driver (`driver.hpp`).

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/driver.hpp>
#include <numkit/engine/engine.hpp>
#include <numkit/bundle/standard_library.hpp>

#include <keel/exception.h>
#include <keel/fs.h>
#include <keel/string.h>

#include <gtest/gtest.h>

using numkit::ValueType;
using namespace numkit::codegen;

TEST(Driver, ParseTypeSpecScalarsAndArrays)
{
    const auto t = driver::parseTypeSpec("double[], double, single, uint16[32x48], dynamic");
    ASSERT_EQ(t.size(), 5u);
    EXPECT_EQ(t[0].dtype, ValueType::DOUBLE);
    EXPECT_FALSE(t[0].shape.isScalar());
    EXPECT_EQ(t[1].dtype, ValueType::DOUBLE);
    EXPECT_TRUE(t[1].shape.isScalar());
    EXPECT_EQ(t[2].dtype, ValueType::SINGLE);
    EXPECT_TRUE(t[2].shape.isScalar());
    EXPECT_EQ(t[3].dtype, ValueType::UINT16);
    EXPECT_EQ(t[3].shape.rows, 32u);
    EXPECT_EQ(t[3].shape.cols, 48u);
    EXPECT_TRUE(t[4].isDynamic());
}

TEST(Driver, ParseTypeSpecEmptyIsNullary)
{
    EXPECT_TRUE(driver::parseTypeSpec("").empty());
    EXPECT_TRUE(driver::parseTypeSpec("   ").empty());
}

TEST(Driver, ParseTypeSpecBadTypeThrows)
{
    EXPECT_THROW(keel::discard(driver::parseTypeSpec("notatype")), keel::Exception);
    EXPECT_THROW(keel::discard(driver::parseTypeSpec("double, ")), keel::Exception);
    EXPECT_THROW(keel::discard(driver::parseTypeSpec("double[10x")), keel::Exception);
}

TEST(Driver, TranspileSolePureKeelScalarFunction)
{
    driver::BuildOptions opts;
    opts.mode       = LowerMode::PureKeel;
    opts.paramTypes = driver::parseTypeSpec("double, double");
    opts.emitMain   = false;
    const KeelEmitResult em = driver::transpileSource(
        "function y = f(a, b)\n  y = a + b;\nend\n", opts, "f.m");
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_NE(em.cppSource.find("return "), keel::kInvalidIndex);
    EXPECT_EQ(em.cppSource.find("rt_sdk.hpp"), keel::kInvalidIndex);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(em.cppSource).empty());
}

TEST(Driver, TranspileNamedEntryWithArrayArg)
{
    driver::BuildOptions opts;
    opts.mode       = LowerMode::PureKeel;
    opts.entryName  = keel::String::from("biquad");
    opts.paramTypes = driver::parseTypeSpec("double[], double");
    opts.emitMain   = false;
    const KeelEmitResult em = driver::transpileSource(
        "function y = biquad(x, b0)\n  n = numel(x);\n  y = zeros(1, n);\n"
        "  for k = 1:n\n    y(k) = b0 * x(k);\n  end\nend\n",
        opts, "biquad.m");
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_NE(em.cppSource.find("biquad"), keel::kInvalidIndex);
    EXPECT_NE(em.cppSource.find("rt::Tensor<keel::f64>"), keel::kInvalidIndex);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(em.cppSource).empty());
}

TEST(Driver, ArityMismatchThrows)
{
    driver::BuildOptions opts;
    opts.mode       = LowerMode::PureKeel;
    opts.paramTypes = driver::parseTypeSpec("double, double");
    EXPECT_THROW(keel::discard(driver::transpileSource(
                     "function y = f(a)\n  y = a;\nend\n", opts, "f.m")),
                 keel::Exception);
}

TEST(Driver, MultiFunctionRequiresExplicitEntryOrSelectsFirst)
{
    const keel::StringRef src =
        "function y = f(a)\n  y = a;\nend\n"
        "function z = g(a)\n  z = a * 2;\nend\n";
    driver::BuildOptions opts;
    opts.mode       = LowerMode::PureKeel;
    opts.entryName  = keel::String::from("g");
    opts.paramTypes = driver::parseTypeSpec("double");
    opts.emitMain   = false;
    const KeelEmitResult em = driver::transpileSource(src, opts, "multi.m");
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_NE(em.entryCppName.find("g"), keel::kInvalidIndex);

    opts.entryName = keel::String::from("nope");
    EXPECT_THROW(keel::discard(driver::transpileSource(src, opts, "multi.m")),
                 keel::Exception);
}

TEST(Driver, PureKeelRefusesDynamicConstruct)
{
    driver::BuildOptions opts;
    opts.mode = LowerMode::PureKeel;
    EXPECT_THROW(keel::discard(driver::transpileSource(
                     "fname = 'x';\n"
                     "s.(fname) = 42;\n"
                     "disp(s.(fname));\n",
                     opts, "dyn.m")),
                 keel::Exception);
}

TEST(Driver, HybridScriptUsesSdkFallbackCleanly)
{
    driver::BuildOptions opts;
    opts.mode     = LowerMode::SdkExecutable;
    opts.emitMain = true;
    const KeelEmitResult em = driver::transpileSource(
        "fname = 'score';\n"
        "s.(fname) = 19;\n"
        "disp(s.(fname));\n",
        opts, "hybrid.m");
    EXPECT_TRUE(em.requiresSdk);
    EXPECT_NE(em.cppSource.find("rt_sdk.hpp"), keel::kInvalidIndex);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(em.cppSource).empty());
}

TEST(Driver, TranspileToPluginEmitsAbiV3Hook)
{
    driver::BuildOptions opts;
    opts.mode            = LowerMode::Plugin;
    opts.exportName      = keel::String::from("my_sum");
    opts.pluginNamespace = keel::String::from("drvns");
    opts.paramTypes      = driver::parseTypeSpec("double[]");
    opts.emitMain        = false;
    const KeelEmitResult em = driver::transpileSource(
        "function s = mysum(v)\n  n = numel(v);\n  s = 0;\n"
        "  for k = 1:n\n    s = s + v(k);\n  end\nend\n",
        opts, "mysum.m");
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_NE(em.cppSource.find("numkit_plugin_abi_version"), keel::kInvalidIndex);
    EXPECT_NE(em.cppSource.find("numkit_plugin_init"), keel::kInvalidIndex);
    EXPECT_NE(em.cppSource.find("my_sum"), keel::kInvalidIndex);
    EXPECT_NE(em.cppSource.find("drvns"), keel::kInvalidIndex);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(em.cppSource).empty());
}

TEST(Driver, TranspileToPluginAllowsArrayOutput)
{
    driver::BuildOptions opts;
    opts.mode       = LowerMode::Plugin;
    opts.exportName = keel::String::from("scale2");
    opts.paramTypes = driver::parseTypeSpec("double[]");
    opts.emitMain   = false;
    const KeelEmitResult em = driver::transpileSource(
        "function y = f(v)\n  y = v .* 2;\nend\n", opts, "f.m");
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_NE(em.cppSource.find("numkit_plugin_init"), keel::kInvalidIndex);
}

TEST(Driver, TranspileFileWithSearchPaths)
{
    const auto tmp = keel::fs_temp_dir();
    ASSERT_TRUE(tmp.is_ok());
    const keel::String root = keel::path_join(*tmp, "numkit_driver_search_test");
    const keel::String libDir = keel::path_join(root, "extra_lib");
    ASSERT_TRUE(keel::fs_create_dirs(libDir).is_ok());

    const keel::String entryFile = keel::path_join(root, "main_job.m");
    const keel::String helperFile = keel::path_join(libDir, "cube_plus.m");
    ASSERT_TRUE(keel::fs_write_text(
                    helperFile,
                    "function r = cube_plus(x)\n  r = x * x * x + 1;\nend\n").is_ok());
    ASSERT_TRUE(keel::fs_write_text(
                    entryFile,
                    "y = cube_plus(3.0);\n"
                    "disp(y);\n").is_ok());

    driver::BuildOptions opts;
    opts.mode            = LowerMode::PureKeel;
    opts.recursiveSearch = false;
    opts.searchPaths.push_back(libDir.clone());
    const KeelEmitResult em = driver::transpileFile(entryFile, opts);
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_NE(em.cppSource.find("cube_plus"), keel::kInvalidIndex);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(em.cppSource).empty());

    keel::discard(keel::fs_remove_all(root));
}

TEST(Driver, RunCodegenCliRejectsInvalidCombinations)
{
    const keel::StringRef argsMutEx[3] = {"foo.m", "--pure-keel", "--plugin"};
    EXPECT_EQ(driver::runCodegenCli("numkit", argsMutEx), 2);

    const keel::StringRef argsNoFile[1] = {"--pure-keel"};
    EXPECT_EQ(driver::runCodegenCli("numkit", argsNoFile), 2);

    const keel::StringRef argsHelp[1] = {"--help"};
    EXPECT_EQ(driver::runCodegenCli("numkit", argsHelp), 0);
}
