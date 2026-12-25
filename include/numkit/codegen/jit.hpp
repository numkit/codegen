#pragma once
// numkit/codegen/jit.hpp
//
// Tiered Native JIT powered by the pure-keel pipeline:
//   ProjectGraph -> Typed Lowering IR -> Pure-keel C++20 (`numkit_jit_call`) -> SHA-256 disk cache.

#include <numkit/codegen/type_lattice.hpp>
#include <numkit/engine/engine.hpp>
#include <numkit/value/value.hpp>

#include <keel/array.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

namespace numkit::codegen::jit {

struct JitOptions {
    keel::String cacheDir;
    bool         enableDiskCache         = true;
    bool         enableBridge            = false;
    keel::usize  hotThreshold            = 2u;
    keel::usize  largeArrayElemThreshold = 65536u;
    keel::usize  maxDiskCacheBytes       = 256u * 1024u * 1024u;
    keel::usize  maxDiskCacheFiles       = 512u;

    JitOptions() noexcept = default;
    JitOptions(const JitOptions &o)
        : cacheDir(o.cacheDir.clone()),
          enableDiskCache(o.enableDiskCache), enableBridge(o.enableBridge),
          hotThreshold(o.hotThreshold),
          largeArrayElemThreshold(o.largeArrayElemThreshold),
          maxDiskCacheBytes(o.maxDiskCacheBytes), maxDiskCacheFiles(o.maxDiskCacheFiles)
    {}
    JitOptions &operator=(const JitOptions &o)
    {
        if (this != &o) {
            cacheDir                = o.cacheDir.clone();
            enableDiskCache         = o.enableDiskCache;
            enableBridge            = o.enableBridge;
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
    keel::usize cacheHits       = 0u;
    keel::usize cacheMisses     = 0u;
    keel::usize compileFailures = 0u;
    keel::usize nativeCalls     = 0u;
    keel::usize vmFallbackCalls = 0u;
};

struct CompiledSpecialization {
    keel::String cacheKey;
    keel::String libraryPath;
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

[[nodiscard]] InferredType inferArgType(const Value &v);

[[nodiscard]] keel::String computeCacheKey(keel::StringRef mSource,
                                           keel::StringRef entryName,
                                           keel::ArrayRef<InferredType> paramTypes,
                                           bool enableBridge = false);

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

    keel::usize clearDiskCache();

    CompiledSpecialization compilePluginCached(keel::StringRef mSource,
                                               keel::StringRef entryName,
                                               keel::ArrayRef<InferredType> paramTypes);

    CompiledSpecialization registerCompiledFunction(Engine &engine,
                                                    keel::StringRef mSource,
                                                    keel::StringRef entryName,
                                                    keel::ArrayRef<InferredType> paramTypes,
                                                    keel::StringRef registerAs = "");

    void attachToEngine(Engine &engine);
    static void detachFromEngine(Engine &engine);

private:
    keel::Arc<JitSessionImpl> impl_;
};

} // namespace numkit::codegen::jit
