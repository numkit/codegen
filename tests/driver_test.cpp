// codegen/tests/driver_test.cpp
//
// The `numkit build` driver core (DESIGN.md §8 M4): the CLI-independent
// pieces — the -args type-spec parser and the parse->emit transpile step.
// (Compilation of the emitted TU is covered by the e2e tests.)

#include <numkit/codegen/driver.hpp>
#include <keel/exception.h>

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

using numkit::ValueType;
using namespace numkit::codegen;

TEST(Driver, ParseTypeSpecScalarsAndArrays)
{
    const auto t = driver::parseTypeSpec("double[], double, single");
    ASSERT_EQ(t.size(), 3u);
    EXPECT_EQ(t[0].dtype, ValueType::DOUBLE);
    EXPECT_FALSE(t[0].shape.isScalar());  // [] -> row vector
    EXPECT_EQ(t[1].dtype, ValueType::DOUBLE);
    EXPECT_TRUE(t[1].shape.isScalar());
    EXPECT_EQ(t[2].dtype, ValueType::SINGLE);
    EXPECT_TRUE(t[2].shape.isScalar());
}

TEST(Driver, ParseTypeSpecEmptyIsNullary)
{
    EXPECT_TRUE(driver::parseTypeSpec("").empty());
    EXPECT_TRUE(driver::parseTypeSpec("   ").empty());
}

TEST(Driver, ParseTypeSpecBadTypeThrows)
{
    EXPECT_THROW(driver::parseTypeSpec("notatype"), keel::Exception);
    EXPECT_THROW(driver::parseTypeSpec("double, "), keel::Exception);  // empty token
}

TEST(Driver, TranspileSoleScalarFunction)
{
    const EmittedFunction em = driver::transpileSource(
        "function y = f(a, b)\n  y = a + b;\nend\n", "", driver::parseTypeSpec("double, double"));
    EXPECT_EQ(em.signature, "double f_1d_1d(double a, double b)");  // mangled program entry
    EXPECT_NE(em.source.find("return y;"), std::string::npos);
}

TEST(Driver, TranspileNamedEntryWithArrayArg)
{
    const EmittedFunction em = driver::transpileSource(
        "function y = biquad(x, b0)\n  n = numel(x);\n  y = zeros(1, n);\n"
        "  for k = 1:n\n    y(k) = b0 * x(k);\n  end\nend\n",
        "biquad", driver::parseTypeSpec("double[], double"));
    EXPECT_NE(em.source.find("biquad"), std::string::npos);
    EXPECT_NE(em.signature.find("const double* x, std::size_t _numkit_x_len"), std::string::npos);
}

TEST(Driver, ArityMismatchThrows)
{
    EXPECT_THROW(driver::transpileSource("function y = f(a)\n  y = a;\nend\n", "",
                                         driver::parseTypeSpec("double, double")),
                 keel::Exception);
}

TEST(Driver, MultiFunctionRequiresExplicitEntry)
{
    const char *src = "function y = f(a)\n  y = a;\nend\n"
                      "function z = g(a)\n  z = a;\nend\n";
    EXPECT_THROW(driver::transpileSource(src, "", driver::parseTypeSpec("double")),
                 keel::Exception);
    // ...but naming one works.
    const EmittedFunction em = driver::transpileSource(src, "g", driver::parseTypeSpec("double"));
    EXPECT_NE(em.source.find("g_1d"), std::string::npos);
}

TEST(Driver, UnknownEntryThrows)
{
    EXPECT_THROW(driver::transpileSource("function y = f(a)\n  y = a;\nend\n", "nope",
                                         driver::parseTypeSpec("double")),
                 keel::Exception);
}

TEST(Driver, BridgeOptionEmitsBridgedCall)
{
    BridgeOptions b;
    b.enabled       = true;
    b.runtimeHeader = keel::String::from("numkit_codegen_rt.h");
    const EmittedFunction em = driver::transpileSource(
        "function y = f(x)\n  y = gamma(x);\nend\n", "", driver::parseTypeSpec("double"), b);
    EXPECT_NE(em.source.find("numkit_rt::bridge_scalar(\"gamma\""), std::string::npos);
}

TEST(Driver, TranspileToPluginEmitsRegisterHook)
{
    const keel::String tu = driver::transpileToPlugin(
        "function s = mysum(v)\n  n = numel(v);\n  s = 0;\n"
        "  for k = 1:n\n    s = s + v(k);\n  end\nend\n",
        "", driver::parseTypeSpec("double[]"), "my_sum", "numkit_plugin.h");
    EXPECT_NE(tu.find("#include \"numkit_plugin.h\""), std::string::npos);
    EXPECT_NE(tu.find("numkit_plugin_register"), std::string::npos);
    EXPECT_NE(tu.find("register_fn(\"my_sum\""), std::string::npos);
}

TEST(Driver, TranspileToPluginRefusesArrayOutput)
{
    // array OUTPUT isn't tierable yet -> emitScalarPlugin refuses.
    EXPECT_THROW(driver::transpileToPlugin("function y = f(v)\n  y = v * 2;\nend\n", "",
                                           driver::parseTypeSpec("double[]"), "f", "numkit_plugin.h"),
                 keel::Exception);
}

TEST(Driver, TranspileTopLevelScriptWithDispAndFprintf)
{
    const EmittedFunction em = driver::transpileSource(
        "clear;\n"
        "s = 0;\n"
        "for k = 1:100\n"
        "  s = s + k;\n"
        "end\n"
        "disp(s);\n"
        "fprintf('sum=%d\\n', s);\n",
        "", {});
    EXPECT_EQ(em.name, "numkit_0script_0main_1v");
    EXPECT_NE(em.source.find("numkit_rt::disp(s);"), std::string::npos);
    EXPECT_NE(em.source.find("std::fprintf(stdout, \"sum=%lld\\n\", static_cast<long long>(s));"),
              std::string::npos);
}

TEST(Driver, TranspileScriptWithLocalHelperFunction)
{
    const EmittedFunction em = driver::transpileSource(
        "y = sq(7);\n"
        "disp(y);\n"
        "function r = sq(x)\n"
        "  r = x * x;\n"
        "end\n",
        "", {});
    EXPECT_EQ(em.name, "numkit_0script_0main_1v");
    EXPECT_NE(em.source.find("sq_1d(7.0)"), std::string::npos);
    EXPECT_NE(em.source.find("numkit_rt::disp(y);"), std::string::npos);
}

TEST(Driver, TranspileBridgedScriptWithMatrixAndRuntimeCalls)
{
    BridgeOptions b;
    b.enabled       = true;
    b.runtimeHeader = keel::String::from("numkit_codegen_rt.h");
    const EmittedFunction em = driver::transpileSource(
        "A = [1 2; 3 4];\n"
        "B = A * A;\n"
        "disp(B);\n"
        "[U, S, V] = svd(A);\n"
        "disp(S);\n",
        "", {}, b);
    EXPECT_EQ(em.name, "numkit_0script_0main_1v");
    EXPECT_NE(em.source.find("numkit_rt::disp_mat"), std::string::npos);
    EXPECT_NE(em.source.find("numkit_rt::call_void(\"disp\""), std::string::npos);
}

TEST(Driver, TranspilePure2DMatrixSlicesBroadcastAndOpsKernels)
{
    OpsKernelOptions ops;
    ops.enabled = true;
    const EmittedFunction em = driver::transpileSource(
        "A = [1 2 3; 4 5 6];\n"
        "A(end, end) = 10;\n"
        "A(:, 2) = [20; 50];\n"
        "mu = mean(A);\n"
        "B = A - mu;\n"
        "C = B';\n"
        "D = A * C;\n"
        "disp(D(1, 1));\n",
        "", {}, BridgeOptions{}, ops);
    EXPECT_EQ(em.name, "numkit_0script_0main_1v");
    EXPECT_EQ(em.source.find("numkit_codegen_rt.h"), std::string::npos);
    EXPECT_NE(em.source.find("keel::linalg::blas::gemm<keel::f64>"), std::string::npos);
}

