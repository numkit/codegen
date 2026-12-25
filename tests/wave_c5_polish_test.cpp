// tests/wave_c5_polish_test.cpp — tests for Wave C5 reference polish:
// BLAS/LAPACK, complex .^ & vmath, pure-keel 2D slices & Laplacian stencil,
// optional-arg nargin < N monomorphization, mfilename folding, zero-copy
// COW unboxTensorView, and SdkSession tiered JIT.

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/driver.hpp>
#include <numkit/codegen/rt_keel_math.hpp>
#include <numkit/codegen/rt_sdk.hpp>
#include <numkit/bundle/standard_library.hpp>
#include <numkit/engine/engine.hpp>
#include <numkit/value/value.hpp>

#include <gtest/gtest.h>

#include <keel/dynlib.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/math.h>
#include <keel/string.h>

namespace {

using namespace numkit;
using namespace numkit::codegen;
using JitCallFn = bool (*)(const Value *, keel::usize, keel::usize, Value *, keel::Allocator *);

keel::String makeScratchDir(keel::StringRef tag)
{
    auto tmp = keel::fs_temp_dir();
    EXPECT_TRUE(tmp.is_ok());
    const keel::String dir = keel::path_join(tmp.value(), "numkit_codegen_c5", tag);
    EXPECT_TRUE(keel::fs_create_dirs(dir).is_ok());
    return dir.clone();
}

keel::String libExt()
{
#ifdef _WIN32
    return keel::String::from(".dll");
#else
    return keel::String::from(".so");
#endif
}

bool runPureKeelPlugin(keel::StringRef src, keel::StringRef entry,
                       keel::StringRef typeSpec, keel::ArrayRef<Value> args,
                       Value &out, keel::StringRef tag,
                       bool *outRequiresSdk = nullptr)
{
    driver::BuildOptions opts;
    opts.mode       = LowerMode::JitKernel;
    opts.exportName = keel::String::from(entry);
    opts.paramTypes = driver::parseTypeSpec(typeSpec);
    const KeelEmitResult em = driver::transpileSource(src, opts, keel::format("{}.m", entry));
    if (outRequiresSdk) *outRequiresSdk = em.requiresSdk;
    const keel::String gdiag = aot::validateGeneratedKeelGuidelines(em.cppSource);
    EXPECT_TRUE(gdiag.empty()) << gdiag.c_str();
    if (!gdiag.empty()) return false;

    const keel::String dir = makeScratchDir(tag);
    const keel::String libPath = keel::path_join(dir, keel::format("{}{}", entry, libExt()));
    const auto cr = aot::compileToSharedLibrary(
        em.cppSource, libPath, aot::defaultPluginCompileOptions(em.requiresSdk));
    EXPECT_TRUE(cr.ok()) << cr.log.c_str();
    if (!cr.ok()) return false;

    auto dl = keel::DynLib::open(libPath);
    EXPECT_TRUE(dl.is_ok());
    if (!dl.is_ok()) return false;
    auto fn = dl.value().symbol<JitCallFn>("numkit_jit_call");
    EXPECT_NE(fn, nullptr);
    if (!fn) return false;
    Value outs[1];
    // Pass the host allocator so returned heap Value buffers do not reference
    // the DLL's static default_allocator() after DynLib unloads.
    const bool ok = fn(args.data(), args.size(), 1u, outs, keel::default_allocator());
    EXPECT_TRUE(ok);
    out = keel::move(outs[0u]);
    return ok;
}

TEST(WaveC5Polish, ZeroCopyTensorViewAndCowSafety)
{
    Value v = Value::matrix(2u, 3u, ValueType::DOUBLE, nullptr);
    keel::f64 *raw = v.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < 6u; ++i) raw[i] = keel::as<keel::f64>(i + 1u);

    rt::Tensor<keel::f64> t1 = rt::unboxTensorView<keel::f64>(v);
    EXPECT_EQ(t1.raw(), v.data<keel::f64>());
    EXPECT_TRUE(t1.isBorrowed());
    EXPECT_EQ(t1.rows(), 2u);
    EXPECT_EQ(t1.cols(), 3u);

    rt::Tensor<keel::f64> t2 = t1;
    EXPECT_EQ(t2.raw(), v.data<keel::f64>());
    EXPECT_TRUE(t2.isBorrowed());

    t2.setGrow1(1.0, 99.0);
    EXPECT_NE(t2.raw(), v.data<keel::f64>());
    EXPECT_DOUBLE_EQ(t2.at1(1.0), 99.0);
    EXPECT_DOUBLE_EQ(t1.at1(1.0), 1.0);
    EXPECT_DOUBLE_EQ(v.data<keel::f64>()[0u], 1.0);

    // O(1) COW on owned Tensor copies + MatRef interoperability.
    rt::Tensor<keel::f64> ownedA = rt::Tensor<keel::f64>::fill(2u, 3u, 4.0);
    rt::Tensor<keel::f64> ownedB = ownedA;
    EXPECT_EQ(ownedA.raw(), ownedB.raw());
    EXPECT_EQ(ownedA.useCount(), 2u);
    const keel::MatRef<keel::f64> mref = ownedA.matRef();
    EXPECT_EQ(mref.rows(), 2u);
    EXPECT_EQ(mref.cols(), 3u);
    EXPECT_EQ(mref.data(), ownedA.raw());
    ownedB.setGrow1(1.0, 11.0);
    EXPECT_NE(ownedA.raw(), ownedB.raw());
    EXPECT_EQ(ownedA.useCount(), 1u);
    EXPECT_DOUBLE_EQ(ownedA.at1(1.0), 4.0);
    EXPECT_DOUBLE_EQ(ownedB.at1(1.0), 11.0);

    // 2D slice mutation also triggers COW without touching borrowed Value buffer.
    rt::Tensor<keel::f64> t3 = t1;
    const rt::Tensor<keel::f64> row = rt::Tensor<keel::f64>::fill(1u, 3u, 7.0);
    rt::setSlice2(t3, 2.0, rt::AllTag{}, row);
    EXPECT_NE(t3.raw(), v.data<keel::f64>());
    EXPECT_DOUBLE_EQ(t3.at2(2.0, 1.0), 7.0);
    EXPECT_DOUBLE_EQ(t1.at2(2.0, 1.0), 2.0);
    EXPECT_DOUBLE_EQ(v.data<keel::f64>()[1u], 2.0);

    // Tensor::borrow rejects mismatched shape/length and null pointer with non-zero length.
    const keel::usize badShape[2] = {2u, 4u};
    EXPECT_THROW(keel::discard(rt::Tensor<keel::f64>::borrow(
                     v.data<keel::f64>(), 6u, keel::ArrayRef<keel::usize>(badShape, 2u))),
                 keel::Exception);
    const keel::usize okShape[2] = {2u, 3u};
    EXPECT_THROW(keel::discard(rt::Tensor<keel::f64>::borrow(
                     nullptr, 6u, keel::ArrayRef<keel::usize>(okShape, 2u))),
                 keel::Exception);
}

TEST(WaveC5Polish, BlasGemmAndLapackSolvePureKeel)
{
    if (!aot::available()) GTEST_SKIP() << "no AOT compiler configured";

    constexpr keel::StringRef kSrc =
        "function y = solve_demo(A, b, B)\n"
        "  x = A \\ b;\n"
        "  C = A * B;\n"
        "  r = (b' / A')';\n"
        "  y = sum(x) + sum(sum(C)) + sum(r);\n"
        "end\n";

    Value A = Value::matrix(3u, 3u, ValueType::DOUBLE, nullptr);
    const keel::f64 aVals[9] = {4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0};
    for (keel::usize i = 0u; i < 9u; ++i) A.dataMut<keel::f64>()[i] = aVals[i];

    Value b = Value::matrix(3u, 1u, ValueType::DOUBLE, nullptr);
    b.dataMut<keel::f64>()[0u] = 1.0;
    b.dataMut<keel::f64>()[1u] = 2.0;
    b.dataMut<keel::f64>()[2u] = 3.0;

    Value B = Value::matrix(3u, 2u, ValueType::DOUBLE, nullptr);
    const keel::f64 bMat[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    for (keel::usize i = 0u; i < 6u; ++i) B.dataMut<keel::f64>()[i] = bMat[i];

    auto eng = makeStandardEngine();
    eng->eval(kSrc, true);
    eng->setVariable("A", A);
    eng->setVariable("b", b);
    eng->setVariable("B", B);
    const Value expected = eng->eval("solve_demo(A, b, B)", true);

    Value actual;
    bool reqSdk = true;
    const Value args[3] = {A, b, B};
    ASSERT_TRUE(runPureKeelPlugin(kSrc, "solve_demo", "double[3,3], double[3,1], double[3,2]",
                                  keel::ArrayRef<Value>(args, 3u), actual, "blas_lapack", &reqSdk));
    EXPECT_FALSE(reqSdk);
    EXPECT_NEAR(actual.data<keel::f64>()[0u], expected.data<keel::f64>()[0u], 1e-11);
}

TEST(WaveC5Polish, ComplexPowerAndVmathPureKeel)
{
    if (!aot::available()) GTEST_SKIP() << "no AOT compiler configured";

    constexpr keel::StringRef kSrc =
        "function y = cpx_kernel(z, w, x)\n"
        "  p = z .^ w;\n"
        "  v = exp(1i * x) + sin(x) + cos(x) + sinh(x) + cosh(x);\n"
        "  y = sum(abs(p)) + sum(abs(v));\n"
        "end\n";

    Value z = Value::matrix(1u, 3u, ValueType::COMPLEX, nullptr);
    Value w = Value::matrix(1u, 3u, ValueType::COMPLEX, nullptr);
    Value x = Value::matrix(1u, 3u, ValueType::DOUBLE, nullptr);
    auto *zd = z.dataMut<keel::c64>();
    auto *wd = w.dataMut<keel::c64>();
    auto *xd = x.dataMut<keel::f64>();
    zd[0u] = keel::c64(1.0, 2.0); zd[1u] = keel::c64(-0.5, 1.5); zd[2u] = keel::c64(2.0, -1.0);
    wd[0u] = keel::c64(0.5, -0.25); wd[1u] = keel::c64(1.2, 0.3); wd[2u] = keel::c64(-0.4, 0.8);
    xd[0u] = 0.25; xd[1u] = 1.0; xd[2u] = 2.5;

    auto eng = makeStandardEngine();
    eng->eval(kSrc, true);
    eng->setVariable("z", z);
    eng->setVariable("w", w);
    eng->setVariable("x", x);
    const Value expected = eng->eval("cpx_kernel(z, w, x)", true);

    Value actual;
    bool reqSdk = true;
    const Value args[3] = {z, w, x};
    ASSERT_TRUE(runPureKeelPlugin(kSrc, "cpx_kernel", "complex[], complex[], double[]",
                                  keel::ArrayRef<Value>(args, 3u), actual, "cpx_vmath", &reqSdk));
    EXPECT_FALSE(reqSdk);
    EXPECT_NEAR(actual.data<keel::f64>()[0u], expected.data<keel::f64>()[0u], 1e-11);
}

TEST(WaveC5Polish, Native2DSlicesAndLaplacianStencilPureKeel)
{
    if (!aot::available()) GTEST_SKIP() << "no AOT compiler configured";

    constexpr keel::StringRef kSrc =
        "function y = stencil2d(U)\n"
        "  W = U;\n"
        "  r2 = W(2, :);\n"
        "  c2 = W(:, 2);\n"
        "  W(2, :) = r2 + 1;\n"
        "  W(:, 3) = c2 * 2;\n"
        "  W(2:3, 2:3) = W(2:3, 2:3) + 0.5;\n"
        "  L = W(1:end-2, 2:end-1) + W(3:end, 2:end-1) + W(2:end-1, 1:end-2) + W(2:end-1, 3:end) - 4 * W(2:end-1, 2:end-1);\n"
        "  y = sum(sum(L));\n"
        "end\n";

    Value U = Value::matrix(5u, 5u, ValueType::DOUBLE, nullptr);
    keel::f64 *ud = U.dataMut<keel::f64>();
    for (keel::usize j = 0u; j < 5u; ++j)
        for (keel::usize i = 0u; i < 5u; ++i)
            ud[j * 5u + i] = keel::as<keel::f64>((i + 1u) * (j + 2u));

    auto eng = makeStandardEngine();
    eng->eval(kSrc, true);
    eng->setVariable("U", U);
    const Value expected = eng->eval("stencil2d(U)", true);

    Value actual;
    bool reqSdk = true;
    const Value args[1] = {U};
    ASSERT_TRUE(runPureKeelPlugin(kSrc, "stencil2d", "double[5,5]",
                                  keel::ArrayRef<Value>(args, 1u), actual, "stencil2d", &reqSdk));
    EXPECT_FALSE(reqSdk);
    EXPECT_NEAR(actual.data<keel::f64>()[0u], expected.data<keel::f64>()[0u], 1e-11);
}

TEST(WaveC5Polish, OptionalArgMonomorphizationAndMfilename)
{
    const keel::String dir = makeScratchDir("opt_mfile");
    const keel::String helperPath = keel::path_join(dir, "opt_helper.m");
    const keel::String entryPath  = keel::path_join(dir, "opt_entry.m");

    ASSERT_TRUE(keel::fs_write_text(
        helperPath,
        "function out = opt_helper(x, alpha, beta)\n"
        "  if nargin < 2\n"
        "    alpha = 3;\n"
        "  end\n"
        "  if nargin < 3\n"
        "    beta = 10;\n"
        "  end\n"
        "  out = x * alpha + beta;\n"
        "end\n").is_ok());
    ASSERT_TRUE(keel::fs_write_text(
        entryPath,
        "function s = opt_entry(x)\n"
        "  a = opt_helper(x);\n"
        "  b = opt_helper(x, 5);\n"
        "  c = opt_helper(x, 5, 20);\n"
        "  s = a + b + c;\n"
        "end\n").is_ok());

    ProjectGraph pg = buildProjectGraphFromFile(entryPath);
    const InferredType ptypes[1] = {InferredType::scalar(ValueType::DOUBLE)};
    const IrModule ir = lowerProjectToIr(pg, keel::ArrayRef<InferredType>(ptypes, 1u),
                                         LowerMode::PureKeel);
    EXPECT_FALSE(ir.requiresSdk);
    // entry + 3 distinct specializations (1-arg, 2-arg, 3-arg).
    EXPECT_EQ(ir.functions.size(), 4u);

    // mfilename folding inside defining helper unit (zero SDK).
    const keel::String mfHelper = keel::path_join(dir, "mf_helper.m");
    const keel::String mfEntry  = keel::path_join(dir, "mf_entry.m");
    ASSERT_TRUE(keel::fs_write_text(
        mfHelper,
        "function p = mf_helper()\n"
        "  p = mfilename('fullpath');\n"
        "end\n").is_ok());
    ASSERT_TRUE(keel::fs_write_text(
        mfEntry,
        "function p = mf_entry()\n"
        "  p = mf_helper();\n"
        "end\n").is_ok());
    ProjectGraph pgMf = buildProjectGraphFromFile(mfEntry);
    const IrModule irMf = lowerProjectToIr(pgMf, {}, LowerMode::PureKeel);
    EXPECT_FALSE(irMf.requiresSdk);
    KeelEmitOptions eopts;
    eopts.mode       = LowerMode::PureKeel;
    eopts.exportName = keel::String::from("mf_entry");
    eopts.emitMain   = false;
    const KeelEmitResult emMf = emitKeelCpp(irMf, eopts);
    EXPECT_NE(emMf.cppSource.find("mf_helper"), keel::kInvalidIndex);
}

TEST(WaveC5Polish, SdkSessionEnableJitAcceleratesHandles)
{
    if (!aot::available()) GTEST_SKIP() << "no AOT compiler configured";

    rt::SdkSession sdk;
    sdk.enableJit(1u, /*enableBridge=*/false);
    sdk.registerEmbeddedM(
        "function y = jit_hdl_fn(x)\n"
        "  y = x * x + 2 * x + 1;\n"
        "end\n");
    const Value h = sdk.eval("@jit_hdl_fn");
    ASSERT_TRUE(h.isFuncHandle());
    const Value arg = Value::scalar(4.0);
    const Value r1 = sdk.indexOrCall(h, keel::ArrayRef<Value>(&arg, 1u));
    const Value r2 = sdk.indexOrCall(h, keel::ArrayRef<Value>(&arg, 1u));
    EXPECT_DOUBLE_EQ(r1.data<keel::f64>()[0u], 25.0);
    EXPECT_DOUBLE_EQ(r2.data<keel::f64>()[0u], 25.0);
}

TEST(WaveC5Polish, LoopHoistingBoundsCheckAndGrowthParity)
{
    if (!aot::available()) GTEST_SKIP() << "no AOT compiler configured";

    constexpr keel::StringRef kSrc =
        "function s = hoist_loop(x, n)\n"
        "  y = [];\n"
        "  acc = 0;\n"
        "  for k = 1:n\n"
        "    v = x(k) * 2.0;\n"
        "    y(k) = v + acc;\n"
        "    acc = v;\n"
        "  end\n"
        "  s = sum(y) + k;\n"
        "end\n";

    driver::BuildOptions opts;
    opts.mode       = LowerMode::JitKernel;
    opts.exportName = keel::String::from("hoist_loop");
    opts.paramTypes = driver::parseTypeSpec("double[], double");
    const KeelEmitResult em = driver::transpileSource(kSrc, opts, "hoist_loop.m");
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_NE(em.cppSource.find("ensureCapacity1D"), keel::kInvalidIndex);

    Value x = Value::matrix(1u, 5u, ValueType::DOUBLE, nullptr);
    for (keel::usize i = 0u; i < 5u; ++i) x.dataMut<keel::f64>()[i] = keel::as<keel::f64>(i + 1u);

    auto eng = makeStandardEngine();
    eng->eval(kSrc, true);
    eng->setVariable("x", x);
    const Value expected = eng->eval("hoist_loop(x, 5)", true);

    Value actual;
    bool reqSdk = true;
    const Value argsOk[2] = {x, Value::scalar(5.0)};
    ASSERT_TRUE(runPureKeelPlugin(kSrc, "hoist_loop", "double[], double",
                                  keel::ArrayRef<Value>(argsOk, 2u), actual, "hoist_loop", &reqSdk));
    EXPECT_FALSE(reqSdk);
    EXPECT_NEAR(actual.data<keel::f64>()[0u], expected.data<keel::f64>()[0u], 1e-12);

    // Out-of-bounds read must fail safely instead of reading past buffer end.
    const keel::String dir = makeScratchDir("hoist_loop");
    auto dl = keel::DynLib::open(keel::path_join(dir, keel::format("hoist_loop{}", libExt())));
    ASSERT_TRUE(dl.is_ok());
    auto fn = dl.value().symbol<JitCallFn>("numkit_jit_call");
    ASSERT_NE(fn, nullptr);
    const Value argsOob[2] = {x, Value::scalar(10.0)};
    Value outOob[1];
    EXPECT_FALSE(fn(argsOob, 2u, 1u, outOob, nullptr));

    // Conditional read on a short vector must NOT throw in a hoisted prologue.
    constexpr keel::StringRef kCondReadSrc =
        "function s = cond_read(v, n)\n"
        "  s = 0;\n"
        "  for k = 1:n\n"
        "    if k <= 3\n"
        "      s = s + v(k);\n"
        "    end\n"
        "  end\n"
        "end\n";
    Value v3 = Value::matrix(1u, 3u, ValueType::DOUBLE, nullptr);
    v3.dataMut<keel::f64>()[0u] = 2.0;
    v3.dataMut<keel::f64>()[1u] = 5.0;
    v3.dataMut<keel::f64>()[2u] = 7.0;
    eng->eval(kCondReadSrc, true);
    eng->setVariable("v3", v3);
    const Value expCond = eng->eval("cond_read(v3, 5)", true);
    Value actCond;
    const Value argsCond[2] = {v3, Value::scalar(5.0)};
    ASSERT_TRUE(runPureKeelPlugin(kCondReadSrc, "cond_read", "double[], double",
                                  keel::ArrayRef<Value>(argsCond, 2u), actCond, "cond_read"));
    EXPECT_DOUBLE_EQ(actCond.data<keel::f64>()[0u], expCond.data<keel::f64>()[0u]);

    // In-place read-before-write on a shorter vector must fail safely.
    constexpr keel::StringRef kRbwSrc =
        "function y = rbw_loop(y, n)\n"
        "  for k = 1:n\n"
        "    y(k) = y(k) + 1.0;\n"
        "  end\n"
        "end\n";
    Value y2 = Value::matrix(1u, 2u, ValueType::DOUBLE, nullptr);
    y2.dataMut<keel::f64>()[0u] = 1.0;
    y2.dataMut<keel::f64>()[1u] = 2.0;
    Value rbwOk;
    const Value argsRbwOk[2] = {y2, Value::scalar(2.0)};
    ASSERT_TRUE(runPureKeelPlugin(kRbwSrc, "rbw_loop", "double[], double",
                                  keel::ArrayRef<Value>(argsRbwOk, 2u), rbwOk, "rbw_loop"));
    const keel::String rbwDir = makeScratchDir("rbw_loop");
    auto dlRbw = keel::DynLib::open(keel::path_join(rbwDir, keel::format("rbw_loop{}", libExt())));
    ASSERT_TRUE(dlRbw.is_ok());
    auto fnRbw = dlRbw.value().symbol<JitCallFn>("numkit_jit_call");
    ASSERT_NE(fnRbw, nullptr);
    const Value argsRbwOob[2] = {y2, Value::scalar(5.0)};
    Value outRbwOob[1];
    EXPECT_FALSE(fnRbw(argsRbwOob, 2u, 1u, outRbwOob, nullptr));

    // 1D linear growth on a non-vector 2x2 matrix must fail safely (match Engine).
    constexpr keel::StringRef kGrow2DSrc =
        "function a = grow_2d(n)\n"
        "  a = ones(2, 2);\n"
        "  for k = 1:n\n"
        "    a(k) = k;\n"
        "  end\n"
        "end\n";
    Value growOk;
    const Value argsGrowOk[1] = {Value::scalar(4.0)};
    ASSERT_TRUE(runPureKeelPlugin(kGrow2DSrc, "grow_2d", "double",
                                  keel::ArrayRef<Value>(argsGrowOk, 1u), growOk, "grow_2d"));
    const keel::String gDir = makeScratchDir("grow_2d");
    auto dlG = keel::DynLib::open(keel::path_join(gDir, keel::format("grow_2d{}", libExt())));
    ASSERT_TRUE(dlG.is_ok());
    auto fnG = dlG.value().symbol<JitCallFn>("numkit_jit_call");
    ASSERT_NE(fnG, nullptr);
    const Value argsGrowOob[1] = {Value::scalar(5.0)};
    Value outGrowOob[1];
    EXPECT_FALSE(fnG(argsGrowOob, 1u, 1u, outGrowOob, nullptr));

    // Preallocated zeros(1, n) overwritten unconditionally eliminates dead zero-fill and adds __restrict.
    constexpr keel::StringRef kUninitSrc =
        "function y = dead_zero_fill(x)\n"
        "  n = numel(x);\n"
        "  y = zeros(1, n);\n"
        "  for k = 1:n\n"
        "    y(k) = x(k) * 2.0;\n"
        "  end\n"
        "end\n";
    driver::BuildOptions uopts;
    uopts.mode       = LowerMode::PureKeel;
    uopts.exportName = keel::String::from("dead_zero_fill");
    uopts.paramTypes = driver::parseTypeSpec("double[]");
    const KeelEmitResult emU = driver::transpileSource(kUninitSrc, uopts, "dead_zero_fill.m");
    EXPECT_FALSE(emU.requiresSdk);
    EXPECT_NE(emU.cppSource.find("rt::uninit2"), keel::kInvalidIndex);
    EXPECT_NE(emU.cppSource.find("__restrict"), keel::kInvalidIndex);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(emU.cppSource).empty());
}

TEST(WaveC5Polish, OrthogonalVmathLogAtan2ModAnglePureKeel)
{
    if (!aot::available()) GTEST_SKIP() << "no AOT compiler configured";

    constexpr keel::StringRef kSrc =
        "function y = vmath_orth(z, x, w)\n"
        "  a = 20 * log10(abs(z) + eps) + angle(z);\n"
        "  b = atan2(w, x) + atan2(w, 2.0) + atan2(2.0, x) + hypot(x, w) + hypot(x, 3.0) + hypot(3.0, w) + mod(x, 1.5) + rem(w, 0.7);\n"
        "  c = real(asin(z)) + imag(acos(z));\n"
        "  y = sum(a) + sum(b) + sum(c);\n"
        "end\n";

    Value z = Value::matrix(1u, 3u, ValueType::COMPLEX, nullptr);
    Value x = Value::matrix(1u, 3u, ValueType::DOUBLE, nullptr);
    Value w = Value::matrix(1u, 3u, ValueType::DOUBLE, nullptr);
    auto *zd = z.dataMut<keel::c64>();
    auto *xd = x.dataMut<keel::f64>();
    auto *wd = w.dataMut<keel::f64>();
    zd[0u] = keel::c64(0.3, 0.4); zd[1u] = keel::c64(-0.5, 0.2); zd[2u] = keel::c64(1.2, -0.7);
    xd[0u] = -2.3; xd[1u] = 0.5; xd[2u] = 3.7;
    wd[0u] = 1.1;  wd[1u] = -0.8; wd[2u] = 2.4;

    auto eng = makeStandardEngine();
    eng->eval(kSrc, true);
    eng->setVariable("z", z);
    eng->setVariable("x", x);
    eng->setVariable("w", w);
    const Value expected = eng->eval("vmath_orth(z, x, w)", true);

    Value actual;
    bool reqSdk = true;
    const Value args[3] = {z, x, w};
    ASSERT_TRUE(runPureKeelPlugin(kSrc, "vmath_orth", "complex[], double[], double[]",
                                  keel::ArrayRef<Value>(args, 3u), actual, "vmath_orth", &reqSdk));
    EXPECT_FALSE(reqSdk);
    EXPECT_NEAR(actual.data<keel::f64>()[0u], expected.data<keel::f64>()[0u], 1e-11);
}

TEST(WaveC5Polish, HermeticInstalledSdkPrefixCheck)
{
    if (!aot::available()) GTEST_SKIP() << "no AOT compiler configured";

    const keel::String src = keel::String::from(
        "function y = sdk_smoke(x)\n"
        "  y = sum(hypot(x, 3.0));\n"
        "end\n");
    driver::BuildOptions opts;
    opts.mode       = LowerMode::PureKeel;
    opts.exportName = keel::String::from("sdk_smoke");
    opts.paramTypes = driver::parseTypeSpec("double[]");
    const KeelEmitResult em = driver::transpileSource(src, opts, "sdk_smoke.m");
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(em.cppSource).empty());
    EXPECT_NE(em.cppSource.find("rt::fn_hypot"), keel::kInvalidIndex);

    // Direct pure-keel runtime check: zerosNd must zero-initialize all elements.
    const keel::usize zShape[3] = {2u, 3u, 4u};
    const rt::Tensor<keel::f64> z = rt::zerosNd<keel::f64>(keel::ArrayRef<keel::usize>(zShape, 3u));
    ASSERT_EQ(z.numel(), 24u);
    for (keel::usize i = 0u; i < z.numel(); ++i)
        EXPECT_DOUBLE_EQ(z.raw()[i], 0.0);

    constexpr keel::StringRef kZerosNdSrc =
        "function s = zeros_nd_check()\n"
        "  z = zeros(2, 3, 4);\n"
        "  s = numel(z);\n"
        "end\n";
    Value zOut;
    bool zReqSdk = true;
    ASSERT_TRUE(runPureKeelPlugin(kZerosNdSrc, "zeros_nd_check", "",
                                  {}, zOut, "zeros_nd_check", &zReqSdk));
    EXPECT_FALSE(zReqSdk);
    EXPECT_DOUBLE_EQ(zOut.data<keel::f64>()[0u], 24.0);
}

TEST(WaveC5Polish, RtKeelDelegatesToVmathAndLinalgParity)
{
    if (!aot::available()) GTEST_SKIP() << "no AOT compiler configured";

    constexpr keel::StringRef kSrc =
        "function s = vmath_deleg_parity(A, xNan, z, w, v)\n"
        "  [mn, mni] = min(xNan);\n"
        "  [mx, mxi] = max(xNan);\n"
        "  cs = sum(A);\n"
        "  cp = prod(A);\n"
        "  cm = mean(A);\n"
        "  rmx = max(A);\n"
        "  rmn2 = min(A, [], 2);\n"
        "  mask = (A > 0) & ~(A == 99);\n"
        "  ca = any(mask);\n"
        "  cl = all(mask);\n"
        "  T = A.' + repmat([1.0; 2.0], 1, 3);\n"
        "  bc = A + [10.0, 20.0];\n"
        "  cd = real(dot(z, w)) + imag(dot(z, w));\n"
        "  cn = sum(double(isnan(z))) + sum(double(isinf(z))) + sum(double(isfinite(z)));\n"
        "  ct = sum(sum(real(z' * w)));\n"
        "  lg = sum(logspace(0, 2, 5));\n"
        "  nm = norm(v);\n"
        "  fi = sum(find(v > 1.0));\n"
        "  df = sum(diff(v));\n"
        "  [sv, si] = sort(v, 'descend');\n"
        "  s = mn + mni + mx + mxi + sum(cs) + sum(cp) + sum(cm) + sum(rmx) + sum(rmn2)\n"
        "      + sum(double(ca)) + sum(double(cl)) + sum(sum(T)) + sum(sum(bc))\n"
        "      + cd + cn + ct + lg + nm + fi + df + sum(sv) + sum(si);\n"
        "end\n";

    Value A = Value::matrix(3u, 2u, ValueType::DOUBLE, nullptr);
    const keel::f64 aVals[6] = {1.0, -2.0, 3.0, 4.0, 5.0, 6.0};
    for (keel::usize i = 0u; i < 6u; ++i) A.dataMut<keel::f64>()[i] = aVals[i];

    Value xNan = Value::matrix(1u, 4u, ValueType::DOUBLE, nullptr);
    xNan.dataMut<keel::f64>()[0u] = keel::Limits<keel::f64>::quiet_nan();
    xNan.dataMut<keel::f64>()[1u] = 5.0;
    xNan.dataMut<keel::f64>()[2u] = -2.0;
    xNan.dataMut<keel::f64>()[3u] = 8.0;

    Value z = Value::matrix(1u, 3u, ValueType::COMPLEX, nullptr);
    Value w = Value::matrix(1u, 3u, ValueType::COMPLEX, nullptr);
    z.dataMut<keel::c64>()[0u] = keel::c64(1.0, 2.0);
    z.dataMut<keel::c64>()[1u] = keel::c64(keel::Limits<keel::f64>::quiet_nan(), 1.0);
    z.dataMut<keel::c64>()[2u] = keel::c64(3.0, -1.0);
    w.dataMut<keel::c64>()[0u] = keel::c64(0.5, -1.0);
    w.dataMut<keel::c64>()[1u] = keel::c64(2.0, 3.0);
    w.dataMut<keel::c64>()[2u] = keel::c64(-1.0, 4.0);

    Value v = Value::matrix(1u, 5u, ValueType::DOUBLE, nullptr);
    const keel::f64 vVals[5] = {3.0, -1.0, 4.0, 1.5, 2.0};
    for (keel::usize i = 0u; i < 5u; ++i) v.dataMut<keel::f64>()[i] = vVals[i];

    // Direct 3-D broadcasting check on rt::Tensor<f64>.
    const keel::usize s3a[3] = {2u, 1u, 3u};
    const keel::usize s3b[3] = {1u, 2u, 1u};
    rt::Tensor<keel::f64> t3a = rt::Tensor<keel::f64>::fill(2u, 3u, 2.0);
    t3a.dims.clear(); for (keel::usize d : s3a) t3a.dims.push_back(d);
    rt::Tensor<keel::f64> t3b = rt::Tensor<keel::f64>::fill(1u, 2u, 5.0);
    t3b.dims.clear(); for (keel::usize d : s3b) t3b.dims.push_back(d);
    const rt::Tensor<keel::f64> t3sum = rt::add(t3a, t3b);
    EXPECT_EQ(t3sum.ndim(), 3u);
    EXPECT_EQ(t3sum.dim(0u), 2u);
    EXPECT_EQ(t3sum.dim(1u), 2u);
    EXPECT_EQ(t3sum.dim(2u), 3u);
    EXPECT_DOUBLE_EQ(rt::fn_sum_all(t3sum), 84.0);

    // Complex scalar isnan/isinf/isfinite check (IEEE-754).
    const rt::c128 zInf(1.0, keel::Limits<keel::f64>::infinity());
    const rt::c128 zNan(keel::Limits<keel::f64>::quiet_nan(), 0.0);
    EXPECT_TRUE(rt::fn_isnan(zNan));
    EXPECT_FALSE(rt::fn_isfinite(zNan));
    EXPECT_TRUE(rt::fn_isinf(zInf));
    EXPECT_FALSE(rt::fn_isfinite(zInf));

    auto eng = makeStandardEngine();
    eng->eval(kSrc, true);
    eng->setVariable("A", A);
    eng->setVariable("xNan", xNan);
    eng->setVariable("z", z);
    eng->setVariable("w", w);
    eng->setVariable("v", v);
    const Value expected = eng->eval("vmath_deleg_parity(A, xNan, z, w, v)", true);

    Value actual;
    bool reqSdk = true;
    const Value args[5] = {A, xNan, z, w, v};
    ASSERT_TRUE(runPureKeelPlugin(kSrc, "vmath_deleg_parity",
                                  "double[3,2], double[], complex[], complex[], double[]",
                                  keel::ArrayRef<Value>(args, 5u), actual,
                                  "vmath_deleg_parity", &reqSdk));
    EXPECT_FALSE(reqSdk);
    EXPECT_NEAR(actual.data<keel::f64>()[0u], expected.data<keel::f64>()[0u], 1e-10);

    // 3-D diff along dim 3 must not write out of bounds after trimTrailingOnes.
    const keel::usize d3Shape[3] = {2u, 2u, 3u};
    rt::Tensor<keel::f64> t3d = rt::Tensor<keel::f64>::uninitNd(keel::ArrayRef<keel::usize>(d3Shape, 3u));
    for (keel::usize i = 0u; i < 12u; ++i) t3d.rawMut()[i] = keel::as<keel::f64>(i * i);
    const rt::Tensor<keel::f64> df3 = rt::fn_diff(t3d, 1.0, 3.0);
    EXPECT_EQ(df3.ndim(), 3u);
    EXPECT_EQ(df3.dim(0u), 2u);
    EXPECT_EQ(df3.dim(1u), 2u);
    EXPECT_EQ(df3.dim(2u), 2u);
    EXPECT_DOUBLE_EQ(df3.raw()[0u], 16.0);

    // 3-D integer isnan/isinf/isfinite preserve N-D shape; min(f32, f32) keeps f32.
    const rt::Tensor<keel::i32> ti3 = rt::zerosNd<keel::i32>(keel::ArrayRef<keel::usize>(d3Shape, 3u));
    EXPECT_EQ(rt::fn_isnan(ti3).ndim(), 3u);
    EXPECT_EQ(rt::fn_isinf(ti3).ndim(), 3u);
    const rt::Tensor<bool> fin3 = rt::fn_isfinite(ti3);
    EXPECT_EQ(fin3.ndim(), 3u);
    EXPECT_TRUE(rt::fn_all_all(fin3));
    rt::Tensor<keel::f32> tf32 = rt::Tensor<keel::f32>::fill(1u, 3u, 1.25f);
    tf32.rawMut()[1u] = 0.25f;
    const rt::Tensor<keel::f32> m32 = rt::fn_min(tf32, 0.5f);
    EXPECT_FLOAT_EQ(m32.raw()[0u], 0.5f);
    EXPECT_FLOAT_EQ(m32.raw()[1u], 0.25f);
    // Complex disp compiles cleanly.
    const auto dispCpx = &rt::disp<rt::c128>;
    EXPECT_NE(dispCpx, nullptr);
    // Pure-keel fn_norm rejects 2-D matrices rather than silently returning Frobenius norm.
    const rt::Tensor<keel::f64> mat2x2 = rt::Tensor<keel::f64>::ones(2u, 2u);
    EXPECT_THROW(keel::discard(rt::fn_norm(mat2x2)), keel::Exception);

    // First non-singleton axis reduction on runtime-dim 1 x 6 row, [~, si] = sort,
    // complex [zs, zi] = sort, [rmx, rmxi] = max(A, [], 2), and real norm(z).
    constexpr keel::StringRef kEdgeSrc =
        "function out = rt_edge_parity(A, z, v)\n"
        "  row = repmat([1.0, 2.0], 1, 3);\n"
        "  rs = sum(row);\n"
        "  [~, si] = sort(v, 'descend');\n"
        "  [zs, zi] = sort(z);\n"
        "  [rmx, rmxi] = max(A, [], 2);\n"
        "  nz = norm(z);\n"
        "  out = rs + sum(si) + sum(real(zs)) + sum(imag(zs)) + sum(zi)\n"
        "        + sum(rmx) + sum(rmxi) + nz;\n"
        "end\n";
    Value zFin = Value::matrix(1u, 3u, ValueType::COMPLEX, nullptr);
    zFin.dataMut<keel::c64>()[0u] = keel::c64(3.0, 4.0);
    zFin.dataMut<keel::c64>()[1u] = keel::c64(0.0, 1.0);
    zFin.dataMut<keel::c64>()[2u] = keel::c64(1.0, -2.0);
    eng->eval(kEdgeSrc, true);
    eng->setVariable("zFin", zFin);
    const Value expEdge = eng->eval("rt_edge_parity(A, zFin, v)", true);
    Value actEdge;
    bool edgeSdk = true;
    const Value edgeArgs[3] = {A, zFin, v};
    ASSERT_TRUE(runPureKeelPlugin(kEdgeSrc, "rt_edge_parity",
                                  "double[3,2], complex[], double[]",
                                  keel::ArrayRef<Value>(edgeArgs, 3u), actEdge,
                                  "rt_edge_parity", &edgeSdk));
    EXPECT_FALSE(edgeSdk);
    EXPECT_NEAR(actEdge.data<keel::f64>()[0u], expEdge.data<keel::f64>()[0u], 1e-10);

    // 3-output [r, c, p] = size(A) must fall back cleanly to SdkCall (not invalid fn_size2).
    constexpr keel::StringRef kSize3Src =
        "function s = size3_fallback(A)\n"
        "  [r, c, p] = size(A);\n"
        "  s = r + c + p;\n"
        "end\n";
    driver::BuildOptions s3Opts;
    s3Opts.mode       = LowerMode::SdkExecutable;
    s3Opts.exportName = keel::String::from("size3_fallback");
    s3Opts.paramTypes = driver::parseTypeSpec("double[3,2]");
    const KeelEmitResult emS3 = driver::transpileSource(kSize3Src, s3Opts, "size3_fallback.m");
    EXPECT_TRUE(emS3.requiresSdk);
    EXPECT_EQ(emS3.cppSource.find("rt::fn_size2"), keel::kInvalidIndex);
    EXPECT_NE(emS3.cppSource.find("sdk.callMulti"), keel::kInvalidIndex);
}

} // namespace
