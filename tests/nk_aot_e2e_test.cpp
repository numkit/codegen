// codegen/tests/nk_aot_e2e_test.cpp
//
// Stage 3 end-to-end differential tests for `.nk` AOT C++20 transpilation:
//   - keel guidelines compliance on emitted pure-keel TUs
//   - VM vs AOT executable parity (structs, methods, enums, match, opt, generics,
//     shape checks, multi-return, 3-phase parallel assign, try/catch, block-scoped defer,
//     box<T> Rc/TraceableRc, borrow pinning from .nk source, json/bin round-trips,
//     unified .nk + .m, broadcast .(), loop fusion safety, FunctionRef, local rec fn,
//     named/default args, fmt, dict, N-D slicing, eachslice, .*= / .^=)

#include <gtest/gtest.h>

#include <numkit/bundle/standard_engine.hpp>
#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/driver.hpp>
#include <numkit/codegen/rt_nk_types.hpp>

#include <keel/fs.h>
#include <keel/process.h>
#include <keel/rc.h>
#include <keel/string.h>

namespace {

using namespace numkit::codegen;

struct TempNkDir {
    keel::String dir;
    explicit TempNkDir(keel::StringRef tag)
    {
        auto t = keel::fs_create_temp_dir(tag);
        if (t.is_ok()) dir = keel::move(*t);
    }
    ~TempNkDir() noexcept
    {
        if (!dir.empty()) keel::discard(keel::fs_remove_all(dir));
    }
    keel::String writeFile(keel::StringRef name, keel::StringRef src) const
    {
        keel::String p = keel::path_join(dir, name);
        keel::discard(keel::fs_write_text(p, src));
        return p;
    }
};

keel::String compileAndRunNk(const TempNkDir &tmp, keel::StringRef fileName, keel::StringRef src,
                             bool expectZeroExit = true, keel::String *outCpp = nullptr)
{
    const keel::String nkPath = tmp.writeFile(fileName, src);
    driver::BuildOptions opts;
    opts.mode = LowerMode::PureKeel;
    opts.emitMain = true;
    opts.enforceKeelGuidelines = true;
    const KeelEmitResult em = driver::transpileFile(nkPath, opts);
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(em.cppSource).empty());
    if (outCpp) *outCpp = em.cppSource.clone();

    const keel::String exePath = keel::path_join(
        tmp.dir, keel::format("{}{}", keel::path_stem(fileName), keel::process_exe_extension()));
    const aot::CompileResult cr = driver::compileFileToExecutable(nkPath, exePath, opts);
    EXPECT_TRUE(cr.ok()) << "compile failed:\n" << cr.log.c_str() << "\ncpp:\n" << em.cppSource.c_str();
    if (!cr.ok()) return {};

    const aot::RunResult rr = aot::runExecutable(exePath);
    if (expectZeroExit) {
        EXPECT_EQ(rr.exitCode, 0) << rr.log.c_str();
    } else {
        EXPECT_NE(rr.exitCode, 0) << rr.log.c_str();
    }
    return rr.log.clone();
}

TEST(NkAotE2E, StructsEnumsMatchOptAndParallelAssign)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    TempNkDir tmp("nk_aot_core_");
    const keel::StringRef src =
        "Mode = enum<i32> { Low = 1; Mid = 2; High = 5; }\n"
        "BigCfg = struct {\n"
        "    a: f64;\n"
        "    b: f64;\n"
        "    c: f64;\n"
        "    scale = fn(self, x: f64) f64 { return (self.a + self.b + self.c) * x; }\n"
        "}\n"
        "sumBig = fn(cfg: BigCfg) f64 { return cfg.a + cfg.b + cfg.c; }\n"
        "swap2 = fn(x: i64, y: i64) (i64, i64) { return y, x; }\n"
        "modeWeight = fn(m: Mode) i64 {\n"
        "    return match m {\n"
        "        .Low { 10 }\n"
        "        .Mid { 20 }\n"
        "        .High { 50 }\n"
        "        _ { 0 }\n"
        "    };\n"
        "}\n"
        "c = BigCfg(.a = 1.0, .b = 2.0, .c = 3.0);\n"
        "x = 11;\n"
        "y = 22;\n"
        "x, y = y, x;\n"
        "p, q = swap2(x, y);\n"
        "ov: opt<i64> = none;\n"
        "print(sumBig(c), c.scale(2.0), modeWeight(.High), x, y, p, q, unwrapOr(ov, 99));\n";

    keel::String cpp;
    const keel::String out = compileAndRunNk(tmp, "core.nk", src, true, &cpp);
    EXPECT_NE(cpp.find("const NkStruct_"), keel::kInvalidIndex) << cpp.c_str();
    EXPECT_NE(out.find("6 12 50 22 11 11 22 99"), keel::kInvalidIndex) << out.c_str();
}

TEST(NkAotE2E, DeferLifoAndTryCatch)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    TempNkDir tmp("nk_aot_eh_");
    const keel::StringRef src =
        "order = list<i64>();\n"
        "work = fn() {\n"
        "    defer { print(2); }\n"
        "    defer { print(1); }\n"
        "    error(\"nk:boom\", \"bad\");\n"
        "}\n"
        "try {\n"
        "    work();\n"
        "} catch e {\n"
        "    print(e.id);\n"
        "}\n";

    const keel::String out = compileAndRunNk(tmp, "eh.nk", src, true);
    const keel::usize p1 = out.find("1");
    const keel::usize p2 = out.find("2");
    const keel::usize pb = out.find("nk:boom");
    EXPECT_NE(p1, keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(p2, keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(pb, keel::kInvalidIndex) << out.c_str();
    EXPECT_LT(p1, p2);
    EXPECT_LT(p2, pb);
}

TEST(NkAotE2E, BoxCycleCollectorAndAcyclicRc)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    TempNkDir tmp("nk_aot_box_");
    const keel::StringRef src =
        "Leaf = struct { v: i64; }\n"
        "Node = struct {\n"
        "    id: i64;\n"
        "    next: opt<box<Node>> = none;\n"
        "}\n"
        "lf = box(Leaf(.v = 7));\n"
        "n1 = box(Node(.id = 1));\n"
        "n2 = box(Node(.id = 2));\n"
        "n1.next = n2;\n"
        "n2.next = n1;\n"
        "print(lf.v, n1.id, n2.id);\n";

    keel::String cpp;
    const keel::String out = compileAndRunNk(tmp, "box_test.nk", src, true, &cpp);
    EXPECT_NE(cpp.find("keel::make_rc<"), keel::kInvalidIndex) << cpp.c_str();
    EXPECT_NE(cpp.find("keel::make_traceable_rc<"), keel::kInvalidIndex) << cpp.c_str();
    EXPECT_NE(out.find("7 1 2"), keel::kInvalidIndex) << out.c_str();
}

TEST(NkAotE2E, BorrowPinSnapshotAndMutationGuardFromNk)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    TempNkDir tmp("nk_aot_pin_");
    const keel::StringRef src =
        "mutateCell = fn(c: box<list<i64>>, elem: ref<i64>) {\n"
        "    snap = *c;\n"
        "    *elem = 99;\n"
        "    print(snap[1]);\n"
        "    try {\n"
        "        c.push(30);\n"
        "    } catch e {\n"
        "        print(e.id);\n"
        "    }\n"
        "}\n"
        "cell = box(list(10, 20));\n"
        "mutateCell(cell, &(*cell)[1]);\n"
        "cell.push(30);\n"
        "print(cell[1], numel(cell));\n";

    keel::String cpp;
    const keel::String out = compileAndRunNk(tmp, "pin.nk", src, true, &cpp);
    EXPECT_NE(cpp.find("NkListPinGuard"), keel::kInvalidIndex) << cpp.c_str();
    EXPECT_NE(out.find("10"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("nk:pinned_container_mutation"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("99 3"), keel::kInvalidIndex) << out.c_str();
}

TEST(NkAotE2E, JsonAndBinRoundTrip)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    TempNkDir tmp("nk_aot_serde_");
    const keel::StringRef src =
        "json = use(\"json\");\n"
        "bin = use(\"bin\");\n"
        "Kind = enum<u8> { A = 1; B = 2; }\n"
        "Packet = struct {\n"
        "    kind: Kind;\n"
        "    count: u16;\n"
        "    gain: f64;\n"
        "}\n"
        "p = Packet(.kind = .B, .count = 42, .gain = 1.5);\n"
        "s = json.encode(p);\n"
        "p2 = json.decode<Packet>(s);\n"
        "raw = bin.pack(p, .endian = .Big, .align = .Packed);\n"
        "p3, nextOff = bin.unpack<Packet>(raw, .offset = 1, .endian = .Big, .align = .Packed);\n"
        "print(p2.count, p2.gain, p3.count, p3.gain, nextOff);\n";

    const keel::String out = compileAndRunNk(tmp, "serde.nk", src, true);
    EXPECT_NE(out.find("42 1.5 42 1.5 12"), keel::kInvalidIndex) << out.c_str();
}

TEST(NkAotE2E, UnifiedNkAndMFileSingleTu)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    TempNkDir tmp("nk_aot_minterop_");
    keel::discard(tmp.writeFile("add_bias.m",
        "function y = add_bias(x)\n"
        "  y = x + 3.5;\n"
        "end\n"));
    const keel::StringRef nkSrc =
        "add_bias = use(\"./add_bias.m\");\n"
        "print(add_bias(6.5));\n";
    keel::String cpp;
    const keel::String out = compileAndRunNk(tmp, "main.nk", nkSrc, true, &cpp);
    EXPECT_NE(cpp.find("namespace nk_m_"), keel::kInvalidIndex) << cpp.c_str();
    EXPECT_NE(out.find("10"), keel::kInvalidIndex) << out.c_str();
}

TEST(NkAotE2E, GenericsAndStaticShapeMismatch)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    TempNkDir tmp("nk_aot_gen_");
    const keel::StringRef src =
        "dbl<T> = fn(x: T) T { return x + x; }\n"
        "mkRow = fn(n: i64) mat<f64, 1, _> { return ones(1, n); }\n"
        "v: mat<f64, 1, 4> = mkRow(4);\n"
        "print(dbl(21), dbl(2.5), numel(v));\n"
        "try {\n"
        "    bad: mat<f64, 1, 4> = mkRow(3);\n"
        "    print(numel(bad));\n"
        "} catch e {\n"
        "    print(e.id);\n"
        "}\n";
    const keel::String out = compileAndRunNk(tmp, "gen.nk", src, true);
    EXPECT_NE(out.find("42 5 4"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("nk:shape_mismatch"), keel::kInvalidIndex) << out.c_str();
}

TEST(NkAotE2E, BroadcastDot2DMatrixAndLoopFusionSafety)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    TempNkDir tmp("nk_aot_bcast_");
    const keel::StringRef src =
        "sq = fn(x: f64) f64 { return x * x + 1.0; }\n"
        "Pt = struct {\n"
        "    x: f64;\n"
        "    y: f64;\n"
        "    norm2 = fn(self) f64 { return self.x * self.x + self.y * self.y; }\n"
        "}\n"
        "normPt = fn(p: Pt) f64 { return p.norm2(); }\n"
        "A = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0];\n"
        "b = [10.0; 20.0];\n"
        "C = A + b;\n"
        "t = 1:4;\n"
        "y = sq.(t);\n"
        "pts = [Pt(.x = 3.0, .y = 4.0), Pt(.x = 1.0, .y = 2.0)];\n"
        "ns = normPt.(pts);\n"
        "print(sum(C), sum(y), ns[1], ns[2]);\n";

    keel::String cpp;
    const keel::String out = compileAndRunNk(tmp, "bcast.nk", src, true, &cpp);
    EXPECT_NE(cpp.find("nkSameFusionDims"), keel::kInvalidIndex) << cpp.c_str();
    EXPECT_NE(cpp.find("nkUninit"), keel::kInvalidIndex) << cpp.c_str();
    EXPECT_NE(out.find("111 34 25 5"), keel::kInvalidIndex) << out.c_str();
}

TEST(NkAotE2E, BlockScopedDeferClosureDeferAndShortDefer)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    TempNkDir tmp("nk_aot_bdefer_");
    const keel::StringRef src =
        "logEnd = fn() { print(99); }\n"
        "for i in 1:3 {\n"
        "    defer { print(i * 10); }\n"
        "    print(i);\n"
        "}\n"
        "runClos = fn() {\n"
        "    cb = fn() {\n"
        "        defer logEnd();\n"
        "        print(5);\n"
        "    };\n"
        "    cb();\n"
        "}\n"
        "runClos();\n";

    const keel::String out = compileAndRunNk(tmp, "bdefer.nk", src, true);
    const keel::usize p1 = out.find("1");
    const keel::usize p10 = out.find("10");
    const keel::usize p2 = out.find("2", p10);
    const keel::usize p20 = out.find("20");
    const keel::usize p3 = out.find("3", p20);
    const keel::usize p30 = out.find("30");
    const keel::usize p5 = out.find("5", p30);
    const keel::usize p99 = out.find("99", p5);
    ASSERT_NE(p1, keel::kInvalidIndex) << out.c_str();
    ASSERT_NE(p10, keel::kInvalidIndex) << out.c_str();
    ASSERT_NE(p2, keel::kInvalidIndex) << out.c_str();
    ASSERT_NE(p20, keel::kInvalidIndex) << out.c_str();
    ASSERT_NE(p3, keel::kInvalidIndex) << out.c_str();
    ASSERT_NE(p30, keel::kInvalidIndex) << out.c_str();
    ASSERT_NE(p5, keel::kInvalidIndex) << out.c_str();
    ASSERT_NE(p99, keel::kInvalidIndex) << out.c_str();
    EXPECT_LT(p1, p10);
    EXPECT_LT(p10, p2);
    EXPECT_LT(p2, p20);
    EXPECT_LT(p20, p3);
    EXPECT_LT(p3, p30);
    EXPECT_LT(p30, p5);
    EXPECT_LT(p5, p99);
}

TEST(NkAotE2E, NamedDefaultArgsLocalRecFnFmtDictAndSlicing)
{
    if (!aot::available()) GTEST_SKIP() << "no external C++ compiler configured";
    TempNkDir tmp("nk_aot_feats_");
    const keel::StringRef src =
        "Packet = struct { tag: i64 = 7; }\n"
        "addScale = fn(x: f64, k: f64 = 2.0, b: f64 = 1.0) f64 { return x * k + b; }\n"
        "applyFn = fn(v: f64, f: ref<fn(f64) f64>) f64 { return f(v); }\n"
        "idxSum = 0;\n"
        "valSum = 0;\n"
        "for i, x in 10:10:30 {\n"
        "    idxSum += i;\n"
        "    valSum += x;\n"
        "}\n"
        "slCnt = 0;\n"
        "slSum = 0.0;\n"
        "for k, sl in eachslice(ones(2, 3, 4), .dim = 3) {\n"
        "    slCnt += k;\n"
        "    slSum += sum(sl);\n"
        "}\n"
        "recDemo = fn(n: i64) i64 {\n"
        "    fact = fn(k: i64) i64 {\n"
        "        if k <= 1 { return 1; }\n"
        "        return k * fact(k - 1);\n"
        "    }\n"
        "    return fact(n);\n"
        "}\n"
        "M = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0];\n"
        "col2 = M[:, 2];\n"
        "tail = col2[2:end];\n"
        "v = 2.0;\n"
        "v .*= 3.0;\n"
        "v .^= 2.0;\n"
        "d = dict(\"a\", 10; \"b\", 20);\n"
        "op: opt<Packet> = none;\n"
        "sFmt = fmt(\"{:.1f}\", 3.25);\n"
        "ap = applyFn(4.0, fn(z: f64) f64 { return z + 0.5; });\n"
        "print(idxSum, valSum, slCnt, slSum, recDemo(5), addScale(3.0, .b = 5.0), tail[1], v, d.get(\"b\"), unwrapOr(op, Packet()).tag, sFmt, ap);\n";

    keel::String cpp;
    const keel::String out = compileAndRunNk(tmp, "feats.nk", src, true, &cpp);
    EXPECT_NE(cpp.find("keel::FunctionRef<"), keel::kInvalidIndex) << cpp.c_str();
    EXPECT_NE(out.find("6 60 10 24 120 11 5 36 20 7 3.2 4.5"), keel::kInvalidIndex) << "ACTUAL_OUT=[" << out.c_str() << "]";
}

TEST(NkAotE2E, Wasm32TargetEmitsValidWasmBinary)
{
    TempNkDir tmp("nk_aot_wasm_");
    const keel::String nkPath = tmp.writeFile("compute.nk",
        "sumRange = fn(n: i64, sr: f64) f64 {\n"
        "    return sum((0 : n - 1) / sr);\n"
        "}\n"
        "print(sumRange(10, 2.0));\n");
    const keel::String wasmPath = keel::path_join(tmp.dir, "compute.wasm");
    driver::BuildOptions opts;
    opts.mode = LowerMode::PureKeel;
    opts.targetArch = aot::TargetArch::Wasm32;
    const aot::CompileResult cr = driver::compileFileToExecutable(nkPath, wasmPath, opts);
    if (cr.status == aot::CompileStatus::Unavailable)
        GTEST_SKIP() << cr.log.c_str();
    ASSERT_TRUE(cr.ok()) << cr.log.c_str();
    auto bytes = keel::fs_read_file(wasmPath);
    ASSERT_TRUE(bytes.is_ok());
    ASSERT_GE(bytes->size(), 8u);
    const keel::u8 expected[8] = {0x00u, 0x61u, 0x73u, 0x6Du, 0x01u, 0x00u, 0x00u, 0x00u};
    for (keel::usize i = 0u; i < 8u; ++i)
        EXPECT_EQ((*bytes)[i], expected[i]);
}

} // namespace
