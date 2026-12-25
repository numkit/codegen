// benchmarks/biquad_codegen_bench.cpp
//
// Benchmark comparing hand-written Value-container biquad recurrence against
// the pure-keel C++20 kernel generated from biquad.m and loaded via numkit_jit_call.

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/driver.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

#include <keel/core.h>
#include <keel/dynlib.h>
#include <keel/fs.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <benchmark/benchmark.h>

namespace {

constexpr keel::usize kN  = 1u << 17u;
constexpr keel::f64   kB0 = 0.0675;
constexpr keel::f64   kB1 = 0.1349;
constexpr keel::f64   kB2 = 0.0675;
constexpr keel::f64   kA1 = -1.1430;
constexpr keel::f64   kA2 = 0.4128;

using BiquadFn = bool (*)(const numkit::Value *, keel::usize, keel::usize,
                          numkit::Value *, keel::Allocator *);

struct LoadedBiquad {
    keel::DynLib lib;
    BiquadFn     fn = nullptr;
};

void BM_Biquad_Codegen_ValueIO(benchmark::State &state)
{
    numkit::Value x = numkit::Value::matrix(1u, kN, numkit::ValueType::DOUBLE, nullptr);
    numkit::Value y = numkit::Value::matrix(1u, kN, numkit::ValueType::DOUBLE, nullptr);
    keel::f64 *xd = x.dataMut<keel::f64>();
    for (keel::usize n = 0u; n < kN; ++n)
        xd[n] = keel::sin(0.01 * keel::as<keel::f64>(n + 1u));

    for (auto _ : state) {
        keel::discard(_);
        const keel::f64 *xp = x.data<keel::f64>();
        keel::f64 *yp = y.dataMut<keel::f64>();
        keel::f64 x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;
        for (keel::usize n = 0u; n < kN; ++n) {
            const keel::f64 xn = xp[n];
            const keel::f64 yn = kB0 * xn + kB1 * x1 + kB2 * x2 - kA1 * y1 - kA2 * y2;
            yp[n] = yn;
            x2 = x1;
            x1 = xn;
            y2 = y1;
            y1 = yn;
        }
        benchmark::DoNotOptimize(yp);
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(keel::as<keel::i64>(state.iterations()) * keel::as<keel::i64>(kN));
}
BENCHMARK(BM_Biquad_Codegen_ValueIO);

BiquadFn loadGeneratedBiquad()
{
    using namespace numkit::codegen;
    static LoadedBiquad loaded;
    if (loaded.fn != nullptr) return loaded.fn;
    if (!aot::available()) return nullptr;

    constexpr keel::StringRef kSrcM =
        "function y = biquad(x, b0, b1, b2, a1, a2)\n"
        "  n = numel(x);\n"
        "  y = zeros(1, n);\n"
        "  x1 = 0; x2 = 0; y1 = 0; y2 = 0;\n"
        "  for k = 1:n\n"
        "    xn = x(k);\n"
        "    yn = b0*xn + b1*x1 + b2*x2 - a1*y1 - a2*y2;\n"
        "    y(k) = yn;\n"
        "    x2 = x1; x1 = xn;\n"
        "    y2 = y1; y1 = yn;\n"
        "  end\n"
        "end\n";

    driver::BuildOptions opts;
    opts.mode       = LowerMode::JitKernel;
    opts.exportName = keel::String::from("biquad");
    opts.paramTypes = driver::parseTypeSpec("double[], double, double, double, double, double");
    const KeelEmitResult em = driver::transpileSource(kSrcM, opts, "biquad.m");

    auto tmpDir = keel::fs_temp_dir();
    if (!tmpDir.is_ok()) return nullptr;
    const keel::String base = keel::path_join(tmpDir.value(), "numkit_codegen_bench");
    if (keel::fs_create_dirs(base).is_err()) return nullptr;
#ifdef _WIN32
    const keel::String libPath = keel::path_join(base, "numkit_biquad_gen.dll");
#else
    const keel::String libPath = keel::path_join(base, "libnumkit_biquad_gen.so");
#endif
    if (!aot::compileToSharedLibrary(em.cppSource, libPath,
                                     aot::defaultPluginCompileOptions(em.requiresSdk)).ok()) {
        return nullptr;
    }

    auto opened = keel::DynLib::open(libPath);
    if (!opened.is_ok()) return nullptr;
    loaded.lib = keel::move(opened.value());
    loaded.fn = loaded.lib.symbol<BiquadFn>("numkit_jit_call");
    return loaded.fn;
}

void BM_Biquad_Codegen_Generated(benchmark::State &state)
{
    static BiquadFn fn = loadGeneratedBiquad();
    if (fn == nullptr) {
        state.SkipWithError("codegen AOT unavailable or compile failed");
        return;
    }

    numkit::Value x = numkit::Value::matrix(1u, kN, numkit::ValueType::DOUBLE, nullptr);
    keel::f64 *xd = x.dataMut<keel::f64>();
    for (keel::usize n = 0u; n < kN; ++n)
        xd[n] = keel::sin(0.01 * keel::as<keel::f64>(n + 1u));

    numkit::Value args[6] = {
        x,
        numkit::Value::scalar(kB0),
        numkit::Value::scalar(kB1),
        numkit::Value::scalar(kB2),
        numkit::Value::scalar(kA1),
        numkit::Value::scalar(kA2),
    };
    numkit::Value outs[1];

    for (auto _ : state) {
        keel::discard(_);
        fn(args, 6u, 1u, outs, nullptr);
        benchmark::DoNotOptimize(outs[0].data<keel::f64>());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(keel::as<keel::i64>(state.iterations()) * keel::as<keel::i64>(kN));
}
BENCHMARK(BM_Biquad_Codegen_Generated);

} // namespace
