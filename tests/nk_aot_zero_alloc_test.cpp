// codegen/tests/nk_aot_zero_alloc_test.cpp
//
// Stage 3 zero-heap-allocation & Loop Fusion tests for `.nk` AOT C++20 codegen.

#include <gtest/gtest.h>

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/driver.hpp>
#include <numkit/codegen/rt_nk_tensor.hpp>

#include <keel/fs.h>
#include <keel/memory_diag.h>
#include <keel/process.h>
#include <keel/string.h>

namespace {

using namespace numkit::codegen;

TEST(NkAotZeroAlloc, EmitsFusedRestrictKernelAndFusedSum)
{
    const keel::StringRef src =
        "sq = fn(x: f64) f64 { return x * x + 1.0; }\n"
        "n = 1024;\n"
        "sr = 48000.0;\n"
        "t = (0 : n - 1) / sr;\n"
        "y = sin(2.0 * pi * 120.0 * t) + 0.5 * t;\n"
        "z = sq.(0 : n - 1);\n"
        "s = sum((0 : n - 1) / sr);\n"
        "print(s, sum(z));\n";

    driver::BuildOptions opts;
    opts.mode = LowerMode::PureKeel;
    opts.emitMain = true;
    opts.enforceKeelGuidelines = true;
    const KeelEmitResult em = driver::transpileSource(src, opts, "fusion.nk");
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(em.cppSource).empty());
    // Loop fusion emits __restrict raw pointers and uninit output buffers.
    EXPECT_NE(em.cppSource.find("__restrict"), keel::kInvalidIndex) << em.cppSource.c_str();
    EXPECT_NE(em.cppSource.find("rt::nkUninit"), keel::kInvalidIndex) << em.cppSource.c_str();
    // Fused sum((0:n-1)/sr) computes scalar accumulator directly over NkRange.
    EXPECT_NE(em.cppSource.find("_acc +="), keel::kInvalidIndex) << em.cppSource.c_str();
    EXPECT_EQ(em.cppSource.find("nkRangeToTensor"), keel::kInvalidIndex) << em.cppSource.c_str();
}

TEST(NkAotZeroAlloc, RuntimeRangeEachcolEachsliceAndBiquadAllocateZeroBytes)
{
    using namespace numkit::codegen::rt;

    // 1. Range iteration allocates 0 bytes.
    const auto m0 = keel::memory_stats();
    keel::f64 acc = 0.0;
    const NkRange<keel::i64> rg{0, 1, 9999};
    const keel::usize rn = rg.numel();
    for (keel::usize i = 0u; i < rn; ++i) {
        acc += keel::as<keel::f64>(rg.at0(i)) / 48000.0;
    }
    const auto m1 = keel::memory_stats();
    EXPECT_EQ(m1.heap_live_blocks, m0.heap_live_blocks);
    EXPECT_EQ(m1.heap_total_allocs, m0.heap_total_allocs);
    EXPECT_NEAR(acc, 9999.0 * 10000.0 * 0.5 / 48000.0, 1e-6);

    // 2. Column view iteration (`eachcol`) allocates 0 bytes per column.
    const keel::usize sh[2] = {16u, 32u};
    Tensor<keel::f64> mat = nkOnes<keel::f64>(keel::ArrayRef<keel::usize>(sh, 2u));
    const auto mc0 = keel::memory_stats();
    keel::f64 colSum = 0.0;
    for (keel::usize c = 0u; c < mat.cols(); ++c) {
        Tensor<keel::f64> cv = nkColView(mat, c);
        for (keel::usize r = 0u; r < cv.numel(); ++r) colSum += cv.raw()[r];
    }
    const auto mc1 = keel::memory_stats();
    EXPECT_EQ(mc1.heap_total_allocs, mc0.heap_total_allocs);
    EXPECT_DOUBLE_EQ(colSum, 512.0);

    // 3. Row scratch reuse (`eachrow`) allocates 0 bytes after warmup.
    Tensor<keel::f64> rowScratch;
    nkReadRowInto(mat, 0u, rowScratch);
    const auto mr0 = keel::memory_stats();
    keel::f64 rowSum = 0.0;
    for (keel::usize r = 0u; r < mat.rows(); ++r) {
        nkReadRowInto(mat, r, rowScratch);
        for (keel::usize c = 0u; c < rowScratch.numel(); ++c) rowSum += rowScratch.raw()[c];
    }
    const auto mr1 = keel::memory_stats();
    EXPECT_EQ(mr1.heap_total_allocs, mr0.heap_total_allocs);
    EXPECT_DOUBLE_EQ(rowSum, 512.0);

    // 4. `eachslice` trailing axis (0 allocs total) and interior axis (0 allocs after warmup).
    const keel::usize sh3[3] = {4u, 5u, 6u};
    Tensor<keel::f64> vol = nkOnes<keel::f64>(keel::ArrayRef<keel::usize>(sh3, 3u));
    Tensor<keel::f64> slScratch;
    const auto ms0 = keel::memory_stats();
    keel::f64 slSum = 0.0;
    for (keel::usize k = 0u; k < nkSliceAxisCount(vol, 3); ++k) {
        const Tensor<keel::f64> sl = nkEachSliceStep(vol, 3, k, slScratch);
        for (keel::usize i = 0u; i < sl.numel(); ++i) slSum += sl.raw()[i];
    }
    const auto ms1 = keel::memory_stats();
    EXPECT_EQ(ms1.heap_total_allocs, ms0.heap_total_allocs);
    EXPECT_DOUBLE_EQ(slSum, 120.0);

    // Warmup interior axis slice (dim = 2), then verify zero allocations on subsequent steps.
    keel::discard(nkEachSliceStep(vol, 2, 0u, slScratch));
    const auto mi0 = keel::memory_stats();
    keel::f64 midSum = 0.0;
    for (keel::usize k = 0u; k < nkSliceAxisCount(vol, 2); ++k) {
        const Tensor<keel::f64> sl = nkEachSliceStep(vol, 2, k, slScratch);
        for (keel::usize i = 0u; i < sl.numel(); ++i) midSum += sl.raw()[i];
    }
    const auto mi1 = keel::memory_stats();
    EXPECT_EQ(mi1.heap_total_allocs, mi0.heap_total_allocs);
    EXPECT_DOUBLE_EQ(midSum, 120.0);

    // 5. 10k-sample biquad loop allocates 0 bytes.
    const auto mb0 = keel::memory_stats();
    keel::f64 z1 = 0.0, z2 = 0.0, last = 0.0;
    const keel::f64 b0 = 0.2, b1 = 0.3, b2 = 0.2, a1 = -0.5, a2 = 0.1;
    for (keel::i64 i = 0; i < 10000; ++i) {
        const keel::f64 x = (i == 0) ? 1.0 : 0.0;
        const keel::f64 y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        last = y;
    }
    const auto mb1 = keel::memory_stats();
    EXPECT_EQ(mb1.heap_total_allocs, mb0.heap_total_allocs);
    EXPECT_TRUE(keel::is_finite(last));
}

TEST(NkAotZeroAlloc, HotLoopEachcolAndCharsCompileCleanly)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    auto tmp = keel::fs_create_temp_dir("nk_aot_za_");
    ASSERT_TRUE(tmp.is_ok());
    const keel::String nkPath = keel::path_join(*tmp, "za.nk");
    const keel::StringRef src =
        "m = ones(4, 8);\n"
        "s = 0.0;\n"
        "for col in eachcol(m) {\n"
        "    s += col[1];\n"
        "}\n"
        "cnt = 0;\n"
        "for ch in \"αβγ\".bytes() {\n"
        "    cnt += 1;\n"
        "}\n"
        "print(s, cnt);\n";
    ASSERT_TRUE(keel::fs_write_text(nkPath, src).is_ok());
    const keel::String exePath = keel::path_join(*tmp, keel::format("za{}", keel::process_exe_extension()));
    driver::BuildOptions opts;
    opts.mode = LowerMode::PureKeel;
    opts.emitMain = true;
    const aot::CompileResult cr = driver::compileFileToExecutable(nkPath, exePath, opts);
    EXPECT_TRUE(cr.ok()) << cr.log.c_str();
    if (cr.ok()) {
        const aot::RunResult rr = aot::runExecutable(exePath);
        EXPECT_EQ(rr.exitCode, 0) << rr.log.c_str();
        EXPECT_NE(rr.log.find("8 6"), keel::kInvalidIndex) << rr.log.c_str();
    }
    keel::discard(keel::fs_remove_all(*tmp));
}

} // namespace
