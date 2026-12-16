// codegen/include/numkit/codegen/jit.hpp
//
// Array-capable Tiered Native JIT with persistent SHA-256 disk cache (Stage 6).
//
// Specialises hot / array-intensive MATLAB functions (including file-private
// subfunctions) at runtime from live `numkit::Value` arguments, transpiles them
// via `driver::transpilePlugin` (zero-copy N-D RawBuffer ABI + parallel_for),
// compiles native shared libraries into a content-addressed SHA-256 disk cache
// (`$NUMKIT_JIT_CACHE_DIR` or `<os_cache_dir>/numkit/jit`), and dispatches
// subsequent calls natively while falling back transparently to the Bytecode VM
// on dynamic / unsupported constructs.

#pragma once

#include <numkit/codegen/emitter.hpp>
#include <numkit/engine/engine.hpp>
#include <numkit/value/value.hpp>

#include <keel/array.h>
#include <keel/core.h>
#include <keel/hash_map.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

namespace numkit::codegen::jit {

struct JitOptions {
    // Directory storing `<sha256>.so` / `.dll` / `.dylib` artifacts.
    // Empty -> `$NUMKIT_JIT_CACHE_DIR`, else `<keel::fs_cache_dir()>/numkit/jit`.
    keel::String cacheDir;
    // Optional explicit path to `numkit_plugin.h` (empty -> build-configured path).
    keel::String abiHeaderPath;
    // Persist & reuse compiled shared libraries on disk across sessions/processes.
    bool enableDiskCache = true;
    // Enable C-ABI runtime bridging (`numkit_codegen_rt`) inside compiled plugins.
    bool enableBridge = false;
    // Enable keel::linalg / kernel facade lowering inside compiled plugins.
    bool enableOpsKernels = false;
    // Number of calls with an unseen `(function, argTypes)` signature before
    // triggering a cold C++ compilation (warm disk-cache hits load on call #1).
    keel::usize hotThreshold = 2;
    // Immediate tier-up threshold: if any argument has `numel() >= largeArrayElemThreshold`,
    // compile on call #1 even on a cold cache miss (`0` disables size-based eager tier-up).
    keel::usize largeArrayElemThreshold = 65536;
    // Disk cache LRU capacity limits (`0` = unlimited). Oldest `.so`/`.dll`/`.dylib`
    // artifacts by `mtime` are evicted automatically after new compilations.
    keel::usize maxDiskCacheBytes = 256u * 1024u * 1024u;
    keel::usize maxDiskCacheFiles = 512u;

    JitOptions() noexcept = default;
    JitOptions(const JitOptions &o)
        : cacheDir(o.cacheDir.clone()),
          abiHeaderPath(o.abiHeaderPath.clone()),
          enableDiskCache(o.enableDiskCache),
          enableBridge(o.enableBridge),
          enableOpsKernels(o.enableOpsKernels),
          hotThreshold(o.hotThreshold),
          largeArrayElemThreshold(o.largeArrayElemThreshold),
          maxDiskCacheBytes(o.maxDiskCacheBytes),
          maxDiskCacheFiles(o.maxDiskCacheFiles)
    {}
    JitOptions &operator=(const JitOptions &o)
    {
        if (this != &o) {
            cacheDir                = o.cacheDir.clone();
            abiHeaderPath           = o.abiHeaderPath.clone();
            enableDiskCache         = o.enableDiskCache;
            enableBridge            = o.enableBridge;
            enableOpsKernels        = o.enableOpsKernels;
            hotThreshold            = o.hotThreshold;
            largeArrayElemThreshold = o.largeArrayElemThreshold;
            maxDiskCacheBytes       = o.maxDiskCacheBytes;
            maxDiskCacheFiles       = o.maxDiskCacheFiles;
        }
        return *this;
    }
    JitOptions(JitOptions &&) noexcept = default;
    JitOptions &operator=(JitOptions &&) noexcept = default;
    ~JitOptions() noexcept = default;
};

struct JitStats {
    keel::usize cacheHits       = 0;  // Precompiled `.so` loaded from disk without compiler
    keel::usize cacheMisses     = 0;  // Fresh C++ -> `.so` compilation completed
    keel::usize compileFailures = 0;  // Clean decline -> VM fallback cached for signature
    keel::usize nativeCalls     = 0;  // Calls executed via native compiled specialization
    keel::usize vmFallbackCalls = 0;  // Calls executed on Bytecode VM (warmup or fallback)
};

struct CompiledSpecialization {
    keel::String cacheKey;     // 64-char SHA-256 hex key
    keel::String libraryPath;  // Absolute path to compiled `.so` / `.dll` / `.dylib`
    bool         cacheHit = false;

    CompiledSpecialization() noexcept = default;
    CompiledSpecialization(keel::String key, keel::String path, bool hit) noexcept
        : cacheKey(keel::move(key)), libraryPath(keel::move(path)), cacheHit(hit)
    {}
    CompiledSpecialization(const CompiledSpecialization &o)
        : cacheKey(o.cacheKey.clone()), libraryPath(o.libraryPath.clone()), cacheHit(o.cacheHit)
    {}
    CompiledSpecialization &operator=(const CompiledSpecialization &o)
    {
        if (this != &o) {
            cacheKey    = o.cacheKey.clone();
            libraryPath = o.libraryPath.clone();
            cacheHit    = o.cacheHit;
        }
        return *this;
    }
    CompiledSpecialization(CompiledSpecialization &&) noexcept = default;
    CompiledSpecialization &operator=(CompiledSpecialization &&) noexcept = default;
    ~CompiledSpecialization() noexcept = default;
};

// Derive the codegen `InferredType` specialization descriptor for a runtime Value:
//   - 1x1 numeric/logical/char/complex -> `Scalar`
//   - 1xN / Nx1 vector                 -> `RowVector` / `ColVector` (length-generic!)
//   - RxC 2-D matrix                   -> `NDims({0, 0})` (shape-polymorphic across all RxC!)
//   - rank>=3 N-D tensor               -> `NDims({0, ..., 0})` (shape-polymorphic across all dims!)
//   - cell / struct / handle / object  -> `Dynamic`
InferredType inferArgType(const Value &v);

// Compute the deterministic 64-hex-char SHA-256 cache key for a specialization.
keel::String computeCacheKey(keel::StringRef mSource,
                             keel::StringRef entryName,
                             keel::ArrayRef<InferredType> paramTypes,
                             bool enableBridge = false,
                             bool enableOpsKernels = false,
                             bool transpose2DView = false,
                             keel::StringRef permViewSpec = {});

struct JitSessionImpl;

class JitSession {
public:
    explicit JitSession(JitOptions opts = {});
    ~JitSession();

    JitSession(const JitSession &) = delete;
    JitSession &operator=(const JitSession &) = delete;
    JitSession(JitSession &&) noexcept;
    JitSession &operator=(JitSession &&) noexcept;

    [[nodiscard]] const JitOptions &options() const noexcept;
    [[nodiscard]] const keel::String &cacheDir() const noexcept;
    [[nodiscard]] JitStats stats() const noexcept;
    void resetStats() noexcept;

    // Remove all cached shared libraries from `cacheDir()`. Returns files removed.
    keel::usize clearDiskCache();

    // Compile (or load from the persistent SHA-256 disk cache) a specialized
    // native plugin for `entryName` in `mSource` with `paramTypes`. Throws
    // `keel::Exception` if transpilation or C++ compilation fails.
    CompiledSpecialization compilePluginCached(keel::StringRef mSource,
                                               keel::StringRef entryName,
                                               keel::ArrayRef<InferredType> paramTypes);

    // Compile (or load from cache) and bind directly into `engine` under
    // `registerAs` (defaults to `entryName`).
    CompiledSpecialization registerCompiledFunction(Engine &engine,
                                                    keel::StringRef mSource,
                                                    keel::StringRef entryName,
                                                    keel::ArrayRef<InferredType> paramTypes,
                                                    keel::StringRef registerAs = "");

    // Attach automatic polymorphic Tiered Native JIT dispatch to `engine`
    // (intercepts both top-level `.m` functions and file-private subfunctions,
    // caching native `.so` specializations per `(ValueType, Shape)` and falling
    // back seamlessly to the Bytecode VM when unsupported).
    void attachToEngine(Engine &engine);

    // Detach any TieredJitHook installed on `engine`.
    static void detachFromEngine(Engine &engine);

private:
    keel::Arc<JitSessionImpl> impl_;
};

} // namespace numkit::codegen::jit
