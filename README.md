# `numkit/codegen`

Pure-`keel` C++20 ahead-of-time compiler and tiered JIT backend for NumKit `.m` programs.

## Pipeline

```text
ProjectGraph (multi-file .m & classdef discovery)
  -> Lattice Type & Shape Inference + Optional-Argument Monomorphization
  -> Typed Lowering IR (IrModule)
  -> Pure-keel C++20 Emitter (emitKeelCpp)
  -> Native Toolchain Driver (aot / jit: MSVC, clang++, g++, portable zig c++)
```

Every emitted pure-`keel` translation unit obeys `keel` guidelines strictly:
- Zero STL headers / zero `std::`
- Zero raw integer or floating-point keywords (`keel::usize`, `keel::i32`, `keel::f64`, ...)
- Zero `(void)` casts (`keel::unused` / `keel::discard`)

## Compilation Modes (`LowerMode`)

| Mode | CLI Flag | Runtime | Output |
|---|---|---|---|
| `PureKeel` | `--pure-keel` | `rt_keel*.hpp` + `keel` / `keel_vmath` / `keel_linalg` | Standalone native executable; rejects dynamic constructs |
| `SdkExecutable` | *(default)* | Pure-`keel` hot paths + `rt_sdk.hpp` (`SdkSession`) | Standalone native executable supporting full dynamic language, graphics, and toolboxes |
| `Plugin` | `--plugin` | ABI v3 `numkit_plugin_init` | Loadable `.dll` / `.so` plugin module |
| `JitKernel` | `numkit --jit` | `numkit_jit_call` + SHA-256 disk cache | Hot-function tiered native specialization |

## Runtime Headers

- `include/numkit/codegen/rt_keel.hpp` — `rt::Tensor<T>` with zero-copy borrowed views and copy-on-write ownership (`ensureOwned`), `linspace`, `colon`, `charRow`, `disp`.
- `include/numkit/codegen/rt_keel_ops.hpp` — Elementwise arithmetic, logical, comparison, and `keel::vmath::pow` operators (including complex `.^`).
- `include/numkit/codegen/rt_keel_linalg.hpp` — `keel::linalg::blas::gemm` matrix multiply, `keel::linalg::lapack::la_solve` (`A \ B`, `B / A`), concatenation, and native 1D/2D tensor slicing (`slice1`, `slice2`, `setSlice1`, `setSlice2`).
- `include/numkit/codegen/rt_keel_math.hpp` — Constructors, shape queries, reductions, and Highway-SIMD `keel::vmath` elementary math kernels.
- `include/numkit/codegen/rt_sdk.hpp` — Zero-copy `unboxTensorView<T>`, boxing/unboxing, and thread-safe per-instance `SdkSession` (with optional `enableJit` / `NUMKIT_JIT=1`).

## Build & Test

```bash
cmake -B build -DNUMKIT_BUILD_TESTS=ON -DNUMKIT_BUILD_BENCHMARKS=ON
cmake --build build --target numkit_codegen_core numkit_codegen numkit_codegen_test numkit_biquad_codegen_bench KeelCheckGuidelines
./build/numkit_codegen_test
./build/numkit_biquad_codegen_bench --benchmark_min_time=0.05s
```

CLI usage:

```bash
numkit build script.m -o app.exe
numkit build --pure-keel kernel.m --types "double[], double" -o kernel.exe
numkit build --plugin helper.m --types "double[]" -o helper.dll
```
