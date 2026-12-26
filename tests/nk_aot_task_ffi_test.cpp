// codegen/tests/nk_aot_task_ffi_test.cpp
// Stage 4 pure-keel AOT C++20 differential tests for use("task") and use("ffi").
#include <gtest/gtest.h>

#include <keel/atomic.h>
#include <keel/dynlib.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/process.h>
#include <keel/string.h>
#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/driver.hpp>
#include <numkit/codegen/rt_nk_task.hpp>
#include "../src/nk/nk_aot.hpp"

namespace {

using namespace numkit::codegen;

struct TempDir {
    keel::String dir;
    explicit TempDir(keel::StringRef tag) {
        auto t = keel::fs_create_temp_dir(tag);
        if (t.is_ok()) dir = keel::move(*t);
    }
    ~TempDir() noexcept { if (!dir.empty()) keel::discard(keel::fs_remove_all(dir)); }
    keel::String writeFile(keel::StringRef name, keel::StringRef src) const {
        keel::String p = keel::path_join(dir, name);
        keel::discard(keel::fs_write_text(p, src));
        return p;
    }
};

keel::String testLibPathNormalized() {
#ifdef NK_FFI_TESTLIB_PATH
    keel::String s = keel::String::from(NK_FFI_TESTLIB_PATH);
    for (keel::usize i = 0u; i < s.size(); ++i) if (s[i] == '\\') s[i] = '/';
    return s;
#else
    return {};
#endif
}

struct CountingAlloc {
    keel::Atomic<keel::usize> allocs{0u};
    keel::Allocator *base = keel::default_allocator();
    keel::Allocator iface{};
    CountingAlloc() {
        iface.ctx = this;
        iface.alloc = [](void *c, keel::usize sz, keel::usize al) noexcept -> void * {
            static_cast<CountingAlloc *>(c)->allocs.fetch_add(1u, keel::MemoryOrder::Relaxed);
            return static_cast<CountingAlloc *>(c)->base->try_alloc_bytes(sz, al);
        };
        iface.realloc = [](void *c, void *p, keel::usize os, keel::usize ns, keel::usize al) noexcept -> void * {
            static_cast<CountingAlloc *>(c)->allocs.fetch_add(1u, keel::MemoryOrder::Relaxed);
            return static_cast<CountingAlloc *>(c)->base->try_realloc_bytes(p, os, ns, al);
        };
        iface.free = [](void *c, void *p, keel::usize sz, keel::usize al) noexcept {
            static_cast<CountingAlloc *>(c)->base->free_bytes(p, sz, al);
        };
    }
};

keel::String compileAndRunAot(const TempDir &tmp, keel::StringRef fileName, keel::StringRef src) {
    const keel::String nkPath = tmp.writeFile(fileName, src);
    driver::BuildOptions opts;
    opts.mode = LowerMode::PureKeel;
    opts.emitMain = true;
    opts.enforceKeelGuidelines = true;
    const KeelEmitResult em = driver::transpileFile(nkPath, opts);
    EXPECT_FALSE(em.requiresSdk);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(em.cppSource).empty());
    if (!aot::available()) return keel::String::from("<skip>");
    const keel::String exePath = keel::path_join(
        tmp.dir, keel::format("{}{}", keel::path_stem(fileName), keel::process_exe_extension()));
    const aot::CompileOptions copts = aot::defaultNkCompileOptions(false, false, false, false);
    const aot::CompileResult cr = aot::compileToExecutable(em.cppSource, exePath, copts);
    EXPECT_TRUE(cr.ok()) << cr.log.c_str() << "\nCPP:\n" << em.cppSource.c_str();
    if (!cr.ok()) return {};
    const aot::RunResult rr = aot::runExecutable(exePath);
    EXPECT_EQ(rr.exitCode, 0) << rr.log.c_str();
    return rr.log.clone();
}

TEST(NkAotTaskFfi, MpmcRingZeroAllocHotPath) {
    CountingAlloc ca;
    keel::MpmcRing<keel::i64> ring(64u, &ca.iface);
    const keel::usize before = ca.allocs.load(keel::MemoryOrder::Relaxed);
    keel::i64 sum = 0;
    for (keel::i64 i = 1; i <= 1000; ++i) {
        ASSERT_TRUE(ring.try_push(keel::i64{i}));
        keel::i64 v = 0;
        ASSERT_TRUE(ring.try_pop(v));
        sum += v;
    }
    EXPECT_EQ(sum, 500500);
    EXPECT_EQ(ca.allocs.load(keel::MemoryOrder::Relaxed), before);
}

TEST(NkAotTaskFfi, PureKeelTaskSpawnChannelParMapMutexAndCancel) {
    if (!aot::available()) GTEST_SKIP() << "AOT compiler unavailable";
    TempDir tmp("nk_aot_task_");
    const keel::String out = compileAndRunAot(tmp, "task_demo.nk", R"(
task = use("task");
tag: str = "worker";
ch = task.Channel<i64>(.capacity = 16);
p = task.spawn(fn() {
    if tag == "worker" {
        for i in 1:20 { ch.send(i64(i)); }
    }
    ch.close();
});
sumCh: i64 = 0;
for x in ch { sumCh += x; }
p.join();

matCh = task.Channel<mat<f64>>(.capacity = 4);
big = mat<f64>(1.0, 2.0; 3.0, 4.0);
sub = big[:, 1];
matCh.send(sub);
sub[1] = 999.0;
gotMat = matCh.recv();

sq = task.parMap(1:6, fn(x: i64) i64 { return x * x; });
m = task.Mutex<i64>(10);
m.withLock(fn(s: ref<i64>) { *s += 32; });
mv: i64 = m.withLock(fn(s: ref<i64>) i64 { return *s; });

log = task.Channel<i64>(.capacity = 4);
h = task.spawn(fn() {
    defer {
        try { error("cleanup:ignored", "local err"); } catch _ { log.send(i64(2)); }
    }
    try {
        while true { task.sleep(0.01); task.checkCancel(); }
    } catch _ {
        print("BAD_CATCH");
    }
});
task.sleep(0.02);
h.cancel();
caughtCancel: bool = false;
try { h.join(); } catch e { caughtCancel = (e.id == "task:cancelled"); }
log.close();
lv = log.recv();
print(sumCh, mv, caughtCancel, lv != none, gotMat != none);
)");
    EXPECT_NE(out.find("210"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("42"), keel::kInvalidIndex) << out.c_str();
    EXPECT_EQ(out.find("BAD_CATCH"), keel::kInvalidIndex) << out.c_str();
}

TEST(NkAotTaskFfi, PureKeelTaskDeferCancelSuppressedAndStructDetach) {
    if (!aot::available()) GTEST_SKIP() << "AOT compiler unavailable";
    TempDir tmp("nk_aot_task_defer_");
    const keel::String out = compileAndRunAot(tmp, "task_defer_demo.nk", R"(
task = use("task");
Pkt = struct { data: mat<f64>; };
ch = task.Channel<Pkt>(.capacity = 4);
big = mat<f64>(1.0, 2.0; 3.0, 4.0);
sub = big[:, 1];
ch.send(Pkt(.data = sub));
sub[1] = 999.0;
got = ch.recv();
structOk: bool = false;
if got != none { structOk = (got.data[1] == 1.0); }

// Secondary error inside defer during cancel unwind:
//  - local try/catch inside defer catches task.checkCancel()
//  - uncaught secondary error inherits isCancelSignal and records suppressed primary in stack
inner = fn() {
    defer {
        try { task.checkCancel(); } catch _ { print("DEFER_CHECK_CAUGHT"); }
        error("defer:secondary", "boom");
    }
    while true { task.sleep(0.01); task.checkCancel(); }
};
h = task.spawn(fn() {
    try { inner(); } catch _ { print("BAD_OUTER_CATCH"); }
});
task.sleep(0.03);
h.cancel();
parentId: str = "";
hasSuppressed: bool = false;
try { h.join(); } catch e {
    parentId = e.id;
    for s in e.stack {
        if s.contains("suppressed [") { hasSuppressed = true; }
    }
}

// return / break / continue run block defers LIFO
dlog = task.Channel<i64>(.capacity = 16);
testRet = fn() i64 {
    defer dlog.send(i64(10));
    defer dlog.send(i64(20));
    return i64(77);
};
rv: i64 = testRet();
for k in 1:3 {
    defer dlog.send(i64(k));
    if k == 2 { break; }
}
dlog.close();
d1 = dlog.recv();
d2 = dlog.recv();
d3 = dlog.recv();
d4 = dlog.recv();
d5 = dlog.recv();
if structOk && parentId == "defer:secondary" && hasSuppressed && rv == 77 && d1 == 20 && d2 == 10 && d3 == 1 && d4 == 2 && d5 == none {
    print("ALL_AOT_DEFER_OK");
}
)");
    EXPECT_NE(out.find("DEFER_CHECK_CAUGHT"), keel::kInvalidIndex) << out.c_str();
    EXPECT_EQ(out.find("BAD_OUTER_CATCH"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("ALL_AOT_DEFER_OK"), keel::kInvalidIndex) << out.c_str();
}

TEST(NkAotTaskFfi, PureKeelFfiDynamicBindAndCallbackAndManifest) {
    const keel::String libPath = testLibPathNormalized();
    if (libPath.empty() || !aot::available()) GTEST_SKIP() << "AOT compiler or testlib unavailable";
    TempDir tmp("nk_aot_ffi_");
    tmp.writeFile("numkit.toml", "[ffi]\nlibs = [\"dummy_static_ref\"]\n");
    const keel::String crtLibPath = keel::path_join(tmp.dir, keel::format("aot_crt_alloc{}", keel::dynlib_extension()));
    const aot::CompileOptions libOpts;
    const aot::CompileResult libRes = aot::compileToSharedLibrary(
        "#include <cstdlib>\n"
        "#include <cstdint>\n"
        "#if defined(_WIN32)\n#define EXP extern \"C\" __declspec(dllexport)\n#else\n#define EXP extern \"C\"\n#endif\n"
        "EXP void *aot_malloc_buf(std::int64_t n) { return n > 0 ? std::malloc(static_cast<std::size_t>(n)) : nullptr; }\n",
        crtLibPath, libOpts);
    ASSERT_TRUE(libRes.ok()) << libRes.log.c_str();
    keel::String crtLibNorm = crtLibPath.clone();
    for (keel::usize i = 0u; i < crtLibNorm.size(); ++i) if (crtLibNorm[i] == '\\') crtLibNorm[i] = '/';

    const keel::String src = keel::format(R"(
ffi = use("ffi");
CPoint2D = struct {{
    x: f64;
    y: f64;
    tag: i32;
    pad: i32;
}}
CFir4 = struct {{
    gain: f32;
    taps: mat<f32, 1, 4>;
}}
lib = ffi.open("{}");
addI32 = lib.bind<fn(i32, i32) i32>("c_add_i32");
scaleC64 = lib.bind<fn(c64, f64) c64>("c_scale_c64");
sumF64 = lib.bind<fn(ffi.CPtr<f64>, i64) f64>("c_sum_f64");
scaleIn = lib.bind<fn(ffi.CPtr<f64>, i64, f64)>("c_scale_inplace_f64");
strChk = lib.bind<fn(ffi.Ptr) u32>("c_str_checksum");
xformPt = lib.bind<fn(CPoint2D, f64) CPoint2D>("c_transform_pt");
scaleFir = lib.bind<fn(CFir4, f32) CFir4>("c_scale_fir4");
applyCb = lib.bind<fn(f64, ffi.Callback<fn(f64, i32) f64>, i32) f64>("c_apply_callback");
allocBuf = lib.bind<fn(i64) ffi.Ptr>("c_alloc_buffer");
freeBuf = lib.bind<fn(ffi.Ptr)>("c_free_buffer");
isNullFn = lib.bind<fn(ffi.Ptr) i32>("c_is_null");
lib.close();

crtLib = ffi.open("{}");
crtAlloc = crtLib.bind<fn(i64) ffi.Ptr>("aot_malloc_buf");
crtLib.close();

M = mat<f64>(1.0, 2.0, 3.0);
scaleIn(ffi.mutPtr(&M), i64(3), 2.0);
z1 = scaleC64(1.0 + 2.0i, 3.0);
p0 = CPoint2D(.x = 2.0, .y = 5.0, .tag = i32(7), .pad = i32(0));
p1 = xformPt(p0, 3.0);
f0 = CFir4(.gain = f32(2.0), .taps = f32([1.0, 2.0, 3.0, 4.0]));
f1 = scaleFir(f0, f32(3.0));
cb = ffi.callback<fn(f64, i32) f64>(fn(x: f64, k: i32) f64 {{ return x * f64(k) + 0.5; }});
defer cb.close();
raw = allocBuf(i64(64));
nullOk = (isNullFn(ffi.null) == i32(1)) && (raw != ffi.null);
freeBuf(raw);
sameCrtRaw = crtAlloc(i64(64));
crtOk = (sameCrtRaw != ffi.null);
ffi.free(sameCrtRaw);
print(addI32(i32(19), i32(23)), sumF64(ffi.ptr(M), i64(3)), strChk(ffi.cstr("ABC")), applyCb(4.0, cb, i32(5)), p1.x, p1.y, p1.tag, f1.gain, f1.taps[4], real(z1), imag(z1), nullOk && crtOk);
)", libPath, crtLibNorm);
    const keel::String nkPath = tmp.writeFile("ffi_demo.nk", src.as_ref());
    const nk::NkAotResult mr = nk::transpileNkFile(nkPath);
    EXPECT_FALSE(mr.requiresSdk);
    EXPECT_TRUE(mr.usesFfi);
    ASSERT_EQ(mr.ffiLinkLibs.size(), 1u);
    EXPECT_EQ(mr.ffiLinkLibs[0].as_ref(), "dummy_static_ref");

    const keel::String out = compileAndRunAot(tmp, "ffi_demo.nk", src.as_ref());
    EXPECT_NE(out.find("42"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("12"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("198"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("20.5"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("17"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("13"), keel::kInvalidIndex) << out.c_str();
    EXPECT_NE(out.find("6"), keel::kInvalidIndex) << out.c_str();
}

TEST(NkAotTaskFfi, PureKeelFfiStaticManifestLinking) {
    if (!aot::available()) GTEST_SKIP() << "AOT compiler unavailable";
    TempDir tmp("nk_aot_static_ffi_");
    const keel::String helperDll = keel::path_join(tmp.dir, keel::format("static_dot2{}", keel::dynlib_extension()));
    const aot::CompileResult hr = aot::compileToSharedLibrary(
        "#include <cstdint>\n"
        "extern \"C\" std::int32_t c_static_dot2(std::int32_t a, std::int32_t b) { return a * 10 + b; }\n",
        helperDll, aot::CompileOptions{});
    ASSERT_TRUE(hr.ok()) << hr.log.c_str();
    const keel::String objPath = keel::format("{}.obj", helperDll);
    if (!keel::fs_exists(objPath.as_ref())) GTEST_SKIP() << "Compiler did not emit .obj artifact";
    const keel::String staticObj = keel::path_join(tmp.dir, "static_dot2.obj");
    ASSERT_TRUE(keel::fs_rename(objPath, staticObj).is_ok());
    keel::discard(keel::fs_remove(helperDll));

    tmp.writeFile("numkit.toml", "[ffi]\nlibs = [\"static_dot2.obj\"]\n");
    const keel::String nkPath = tmp.writeFile("static_ffi_demo.nk", R"(
ffi = use("ffi");
slib = ffi.open("static_dot2");
dot2 = slib.bind<fn(i32, i32) i32>("c_static_dot2");
slib.close();
closedErr: bool = false;
try {
    slib.bind<fn(i32, i32) i32>("c_static_dot2");
} catch e {
    closedErr = (e.id == "ffi:lib_closed");
}
print(dot2(i32(4), i32(2)), closedErr);
)");
    const keel::String exePath = keel::path_join(
        tmp.dir, keel::format("static_ffi_demo{}", keel::process_exe_extension()));
    driver::BuildOptions bopts;
    bopts.mode = LowerMode::PureKeel;
    bopts.emitMain = true;
    bopts.enforceKeelGuidelines = true;
    const aot::CompileResult cr = driver::compileFileToExecutable(nkPath, exePath, bopts);
    ASSERT_TRUE(cr.ok()) << cr.log.c_str();
    const aot::RunResult rr = aot::runExecutable(exePath);
    EXPECT_EQ(rr.exitCode, 0) << rr.log.c_str();
    EXPECT_NE(rr.log.find("42"), keel::kInvalidIndex) << rr.log.c_str();
    EXPECT_NE(rr.log.find("true"), keel::kInvalidIndex) << rr.log.c_str();
}

TEST(NkAotTaskFfi, Wasm32TaskParMapTranspilesAndCompilesCleanly) {
    TempDir tmp("nk_aot_wasm_task_");
    const keel::String nkPath = tmp.writeFile("wasm_task.nk", R"(
task = use("task");
sq = task.parMap(1:6, fn(x: i64) i64 { return x * x; });
print(sq[1]);
)");
    const nk::NkAotResult nr = nk::transpileNkFile(nkPath);
    EXPECT_FALSE(nr.requiresSdk);
    EXPECT_TRUE(nr.usesTask);
    EXPECT_TRUE(aot::validateGeneratedKeelGuidelines(nr.cppSource).empty());
    EXPECT_NE(nr.cppSource.find("rt::nkParMap"), keel::kInvalidIndex);

    const keel::String wasmOut = keel::path_join(tmp.dir, "wasm_task.wasm");
    const aot::CompileOptions copts = aot::defaultNkCompileOptions(false, false, false, false);
    const aot::CompileResult wr = aot::compileToWasm32(nr.cppSource, wasmOut, copts, false, false, false);
    if (wr.status == aot::CompileStatus::Unavailable) {
        GTEST_SKIP() << "zig/em++ wasm32 toolchain unavailable";
    }
    EXPECT_TRUE(wr.ok()) << wr.log.c_str();
}

} // namespace
