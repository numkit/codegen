# `numkit/codegen` Architecture Design

## Overview

`numkit/codegen` compiles multi-file NumKit `.m` projects into guideline-clean C++20 backed by the `keel` runtime stack (`keel`, `keel_vmath`, `keel_linalg`). Legacy C89 bridge code, `emitter.hpp`, and `numkit/ops` dependencies have been completely removed.

## Stages

1. **Project Graph (`project_graph.hpp`, `src/project_graph.cpp`)**
   - Discovers helper `.m` and `classdef` files across search paths starting from an entry script or function.
   - Records each unit's source path (`findFunctionUnitPath`) so `mfilename` / `mfilename('fullpath')` can be folded accurately per defining unit and subdirectory paths can be added to `SdkSession`.
2. **Type, Shape & Constant Inference (`type_lattice.hpp`, `transfer.hpp`, `inference.hpp`, `monomorphize.hpp`)**
   - Product lattice: dtype + shape (`Scalar`, `RowVector`, `ColVector`, `Vector1D`, `KnownDims`, `NDims`, `Unknown`) + real scalar constant (`ConstVal`).
   - Short-circuit `&&`/`||` and comparison constant folding enable dead-branch pruning inside `if` statements.
   - Interprocedural specialization supports omitted trailing optional arguments (`args.size() <= paramNames.size()` when `varargin` is absent), seeding `nargin` as a known constant.
   - Bottom-up struct layout interning deduplicates struct definitions; class definitions register typed constructors and methods.
3. **Typed Lowering IR (`ir.hpp`, `src/ir/*.cpp`)**
   - Explicit representation kind (`Void`, `Scalar`, `String`, `Tensor`, `Struct`, `ClassValue`, `ClassHandle`, `Dynamic`) for every expression and variable.
   - Passed arguments become `IrFunction::params`; omitted trailing parameters become initialized `IrFunction::locals`.
   - 1D and 2D concrete slice reads/writes lower natively without marking `requiresSdk`.
   - Unsupported dynamic constructs (`cell`, `eval`, anonymous closures, dynamic field dispatch) lower explicitly to `SdkCall` / `SdkEval` with recorded diagnostics in `IrModule::sdkReasons`.
4. **Pure-`keel` C++20 Emitter (`keel_emitter.hpp`, `src/emit/*.cpp`)**
   - Generates self-contained C++20 validated by `aot::validateGeneratedKeelGuidelines`.
   - Boundary wrappers (`Plugin` and `JitKernel` ABI v3) borrow dense input buffers via `rt::unboxTensorView<T>` with zero allocation and copy-on-write safety on first mutation.
5. **Toolchain Driver & Tiered JIT (`aot.hpp`, `jit.hpp`, `src/aot*.cpp`, `src/jit.cpp`)**
   - Supports MSVC (`vcvars64.bat`), `clang++`, `g++`, and portable `zig c++` (`NUMKIT_CXX` / `NUMKIT_USE_ZIG=1`).
   - `JitSession` caches compiled `numkit_jit_call` shared libraries by SHA-256 of source, ABI version, compiler, bridge flag, entry name, and inferred parameter types, with LRU byte/file pruning.
   - `SdkSession` can attach a `JitSession` explicitly via `enableJit()` or automatically via `NUMKIT_JIT=1` to accelerate indirect `@handle` calls.

## Runtime Stack

- `rt_keel.hpp` — `rt::Tensor<T>` (`O(1)` COW `keel::Arc<keel::Array<T>>`, borrowed view, `.matRef()` / `.mutMatRef()`), column-major indexing, `linspace` / `logspace` (`keel::vmath`), `colon`, `charRow`, `disp` (real & complex).
- `rt_keel_ops.hpp` — `keel::vmath` SIMD elementwise arithmetic, `broadcast_nd`, `broadcast_2d_colmajor`, comparisons (`cmp_vv`/`cmp_vs`/`cmp_complex_vv`), logical ops (`logical_binary_u8`/`logical_not_u8`), `pow` fast paths.
- `rt_keel_linalg.hpp` — `keel::linalg::blas::gemm` (`matMul`) & `nrm2` (`fn_norm`, 1-D vector only), `keel::linalg::lapack::la_solve` / `la_solve_square_ieee` (`mldiv`, `mrdiv`), `keel::transpose_bytes_2d`, `keel::concat_bytes_bno`, `mpow`, `horzcat`, `vertcat`, native 1D/2D tensor slicing.
- `rt_keel_math.hpp` — Array constructors, shape queries, Highway-SIMD `keel::vmath` real/complex elementary math, IEEE-754 complex `isnan`/`isinf`/`isfinite`, `keel::linalg::repmat_3d_f64` (`fn_repmat`).
- `rt_keel_reduce.hpp` — `B × N × O` reductions via `keel::vmath` (`sum`/`prod`/`mean`/`any`/`all`/`min`/`max` with `omit_nan = true`, orthogonal `dot`/`dot_conj`, `find`, `diff`, `sort`, generalized `sort2`).
- `rt_sdk.hpp` — Thread-safe `SdkSession`, `unboxTensorView<T>`, dynamic struct/cell/field/object helpers.

## Layering & Verification

- Layer L3 (`codegen`): depends only on `numkit` + `keel` (`keel_vmath`, `keel_linalg`, `keel::crypto`). Never includes graphics, IDE, or plugin toolbox headers.
- All public headers stay within 300 code lines; all `.cpp` files stay within 700 total lines (`scripts/check_layering.py`).
- Differential E2E tests compare compiled native outputs directly against `numkit::Engine`.
