// codegen/src/jit.cpp — Tiered Native JIT & persistent SHA-256 disk cache (Stage 6).

#include <numkit/codegen/jit.hpp>

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/aot_config.hpp>
#include <numkit/codegen/driver.hpp>
#include <numkit/sys/env.hpp>

#include "numkit_plugin_host.hpp"

#include <keel/algo.h>
#include <keel/atomic.h>
#include <keel/core.h>
#include <keel/crypto/digest.h>
#include <keel/dynlib.h>
#include <keel/exception.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/hash.h>
#include <keel/hash_map.h>
#include <keel/small_array.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <keel/sync.h>
#include <keel/time.h>
#include <keel/array.h>

namespace numkit::codegen::jit {

namespace {

constexpr keel::StringRef sharedLibExt() noexcept
{
#if defined(_WIN32)
    return ".dll";
#elif defined(__APPLE__)
    return ".dylib";
#else
    return ".so";
#endif
}

bool isSupportedConcreteDtype(ValueType vt) noexcept
{
    switch (vt) {
    case ValueType::DOUBLE:
    case ValueType::SINGLE:
    case ValueType::COMPLEX:
    case ValueType::COMPLEX_SINGLE:
    case ValueType::LOGICAL:
    case ValueType::CHAR:
    case ValueType::INT8:
    case ValueType::INT16:
    case ValueType::INT32:
    case ValueType::INT64:
    case ValueType::UINT8:
    case ValueType::UINT16:
    case ValueType::UINT32:
    case ValueType::UINT64:
        return true;
    default:
        return false;
    }
}

bool isSupportedDenseConcreteValue(const Value &v) noexcept
{
    if (v.isSparse() || v.isUnset() || v.isDeleted())
        return false;
    return isSupportedConcreteDtype(v.type());
}

keel::String resolveDefaultCacheDir(keel::StringRef explicitDir)
{
    if (!explicitDir.empty())
        return keel::String::from(explicitDir);
    keel::String envDir = numkit::sys::envGet("NUMKIT_JIT_CACHE_DIR");
    if (!envDir.empty())
        return envDir;
    auto osCache = keel::fs_cache_dir();
    if (osCache.is_ok() && !osCache->empty())
        return keel::path_join(osCache->as_ref(), "numkit", "jit");
    auto tmp = keel::fs_temp_dir();
    return keel::path_join(tmp.is_ok() ? tmp->as_ref() : keel::StringRef("/tmp"),
                           "numkit_jit_cache");
}

// Resolve `numkit_plugin.h` when explicitly requested or when `enableBridge` needs
// `numkit_codegen_rt.h` from the bridge include directory. Otherwise returns empty
// string so `emitPlugin` embeds the standalone C-ABI v2 prelude directly (zero
// disk header dependency for deployed binaries).
keel::String resolvePluginHeaderPath(keel::StringRef explicitHeader, bool enableBridge)
{
    if (!explicitHeader.empty() && keel::fs_exists(explicitHeader))
        return keel::String::from(explicitHeader);
    if (!enableBridge)
        return {};

    const aot::CompileOptions bridgeOpts = aot::defaultBridgeCompileOptions();
    for (const keel::String &inc : bridgeOpts.includeDirs) {
        keel::String cand = keel::path_join(inc, "numkit_plugin.h");
        if (keel::fs_exists(cand))
            return cand;
    }
    keel::String fallback = keel::path_join(NUMKIT_CODEGEN_BRIDGE_DIR, "numkit_plugin.h");
    if (keel::fs_exists(fallback))
        return fallback;
    return {};
}

keel::StringRef extractLeafFunctionName(keel::StringRef qualifiedFuncName) noexcept
{
    const keel::usize gt = qualifiedFuncName.rfind('>');
    if (gt != keel::kInvalidIndex && gt + 1 < qualifiedFuncName.size())
        return qualifiedFuncName.substr(gt + 1);
    const keel::usize dot = qualifiedFuncName.rfind('.');
    if (dot != keel::kInvalidIndex && dot + 1 < qualifiedFuncName.size())
        return qualifiedFuncName.substr(dot + 1);
    return qualifiedFuncName;
}

keel::String formatHexSha256(const keel::StaticArray<keel::u8, 32u> &digest)
{
    static constexpr char kHex[] = "0123456789abcdef";
    keel::String          out    = keel::String::with_capacity(64);
    for (keel::usize i = 0; i < 32u; ++i) {
        const keel::u8 b = digest[i];
        out.push_back(kHex[(b >> 4u) & 0x0Fu]);
        out.push_back(kHex[b & 0x0Fu]);
    }
    return out;
}

keel::u64 nextTempSequence() noexcept
{
    static keel::Atomic<keel::u64> seq{1};
    return seq.fetch_add(1, keel::MemoryOrder::Relaxed);
}

struct LoadedModule {
    keel::String         cacheKey;
    keel::String         libraryPath;
    rt_host::PluginFnPtr fn = nullptr;

    LoadedModule() noexcept = default;
    LoadedModule(const LoadedModule &o)
        : cacheKey(o.cacheKey.clone()), libraryPath(o.libraryPath.clone()), fn(o.fn)
    {}
    LoadedModule &operator=(const LoadedModule &o)
    {
        if (this != &o) {
            cacheKey    = o.cacheKey.clone();
            libraryPath = o.libraryPath.clone();
            fn          = o.fn;
        }
        return *this;
    }
    LoadedModule(LoadedModule &&) noexcept = default;
    LoadedModule &operator=(LoadedModule &&) noexcept = default;
    ~LoadedModule() noexcept = default;
};

struct DispatchSlot {
    keel::usize          callCount    = 0;
    bool                 uncompilable = false;
    bool                 diskChecked  = false;
    rt_host::PluginFnPtr nativeFn     = nullptr;
    keel::String         cacheKey;
};

void appendHexU64Fixed(keel::String &out, keel::u64 val)
{
    static constexpr char kHex[] = "0123456789abcdef";
    for (keel::usize shift = 60u;; shift -= 4u) {
        out.push_back(kHex[(val >> shift) & 0x0Fu]);
        if (shift == 0u)
            break;
    }
}

void appendUsizeDecimal(keel::String &out, keel::usize v)
{
    char rev[24];
    keel::usize n = 0u;
    do {
        rev[n++] = keel::as<char>('0' + (v % 10u));
        v /= 10u;
    } while (v != 0u);
    while (n-- > 0u)
        out.push_back(rev[n]);
}

keel::usize writeHexU64FixedBuf(char *dst, keel::u64 val) noexcept
{
    static constexpr char kHex[] = "0123456789abcdef";
    for (keel::usize i = 0u; i < 16u; ++i)
        dst[i] = kHex[(val >> (60u - i * 4u)) & 0x0Fu];
    return 16u;
}

keel::usize writeArgCompactSigBuf(char *dst, const Value &v) noexcept
{
    if (!isSupportedDenseConcreteValue(v)) {
        dst[0] = 'D';
        return 1u;
    }
    const ValueType vt = v.type();
    static constexpr char kHex[] = "0123456789abcdef";
    const keel::u8 code = keel::as<keel::u8>(vt);
    dst[0] = kHex[(code >> 4u) & 0x0Fu];
    dst[1] = kHex[code & 0x0Fu];
    const Dims &d = v.dims();
    if (d.isScalar()) {
        dst[2] = 's';
        return 3u;
    }
    const keel::i32 nd = d.ndim();
    if (nd <= 2) {
        const keel::usize r = d.rows();
        const keel::usize c = d.cols();
        if (r == 0u && c == 0u)
            dst[2] = 'z';
        else if (r == 1u && c > 1u)
            dst[2] = 'r';
        else if (c == 1u && r > 1u)
            dst[2] = 'c';
        else
            dst[2] = 'm';
        return 3u;
    }
    dst[2] = 'n';
    char rev[24];
    keel::usize rem = keel::as<keel::usize>(nd);
    keel::usize n = 0u;
    do {
        rev[n++] = keel::as<char>('0' + (rem % 10u));
        rem /= 10u;
    } while (rem != 0u);
    for (keel::usize i = 0u; i < n; ++i)
        dst[3u + i] = rev[n - 1u - i];
    return 3u + n;
}

keel::String buildSlowSlotKey(keel::u64 srcFp, keel::StringRef funcName, keel::ArrayRef<Value> args)
{
    keel::String key = keel::String::with_capacity(20u + funcName.size() + args.size() * 4u);
    appendHexU64Fixed(key, srcFp);
    key.push_back('|');
    key.append(funcName);
    key.push_back('|');
    char tmp[32];
    for (keel::usize i = 0u; i < args.size(); ++i) {
        if (i > 0u)
            key.push_back(',');
        const keel::usize w = writeArgCompactSigBuf(tmp, args[i]);
        key.append(keel::StringRef(tmp, w));
    }
    return key;
}

struct CachedArtifactFile {
    keel::String path;
    keel::u64    sizeBytes = 0;
    keel::i64    mtimeNs   = 0;

    CachedArtifactFile() noexcept = default;
    CachedArtifactFile(keel::String p, keel::u64 sz, keel::i64 mt) noexcept
        : path(keel::move(p)), sizeBytes(sz), mtimeNs(mt)
    {}
    CachedArtifactFile(CachedArtifactFile &&) noexcept = default;
    CachedArtifactFile &operator=(CachedArtifactFile &&) noexcept = default;
};

bool isCachedArtifactName(keel::StringRef name, keel::StringRef ext) noexcept
{
    if (name.size() <= ext.size())
        return false;
    if (name.substr(name.size() - ext.size()) != ext)
        return false;
    return name.find(".tmp.") == keel::kInvalidIndex;
}

} // namespace

struct JitSessionImpl {
    JitOptions                                       opts;
    keel::String                                     resolvedCacheDir;
    keel::String                                     resolvedAbiHeader;
    mutable keel::Mutex                              mtx;
    JitStats                                         stats;
    keel::HashMap<keel::String, LoadedModule>        modulesByKey;
    keel::HashMap<keel::String, DispatchSlot>        dispatchSlots;
    bool                                             aotAvailable = false;

    explicit JitSessionImpl(JitOptions o)
        : opts(keel::move(o)),
          resolvedCacheDir(resolveDefaultCacheDir(opts.cacheDir)),
          resolvedAbiHeader(resolvePluginHeaderPath(opts.abiHeaderPath, opts.enableBridge)),
          aotAvailable(aot::available())
    {
        if (opts.enableDiskCache && !resolvedCacheDir.empty())
            keel::discard(keel::fs_create_dirs(resolvedCacheDir));
    }

    bool loadModuleFromDiskLocked(keel::StringRef cacheKey, keel::StringRef libPath,
                                  LoadedModule &outMod, keel::String &outErr)
    {
        if (const LoadedModule *already = modulesByKey.get(cacheKey)) {
            outMod = *already;
            return true;
        }
        keel::DynLib         lib;
        rt_host::PluginFnPtr capturedFn = nullptr;
        const bool ok = rt_host::loadPluginIsolated(
            libPath, lib,
            [&capturedFn](keel::StringRef, rt_host::PluginFnPtr fn) noexcept -> bool {
                capturedFn = fn;
                return fn != nullptr;
            },
            outErr);
        if (!ok || !capturedFn) {
            if (outErr.empty())
                outErr = keel::String::from("plugin registered no entry function");
            return false;
        }
        // Refresh LRU mtime on hit and keep shared library mapped for the process lifetime.
        keel::discard(keel::fs_set_mtime_now(libPath));
        keel::discard(lib.release());
        outMod.cacheKey    = keel::String::from(cacheKey);
        outMod.libraryPath = keel::String::from(libPath);
        outMod.fn          = capturedFn;
        modulesByKey.put(keel::String::from(cacheKey), outMod);
        return true;
    }

    void pruneDiskCache(keel::StringRef protectedPath)
    {
        if (!opts.enableDiskCache || resolvedCacheDir.empty())
            return;
        if (opts.maxDiskCacheBytes == 0 && opts.maxDiskCacheFiles == 0)
            return;
        if (!keel::fs_is_dir(resolvedCacheDir))
            return;

        const keel::StringRef           ext = sharedLibExt();
        keel::Array<CachedArtifactFile> files;
        keel::u64                       totalBytes = 0;

        keel::discard(keel::fs_read_dir(resolvedCacheDir, [&](const keel::DirEntry &de) -> bool {
            if (de.is_file && de.name.find(".tmp.evict") != keel::kInvalidIndex) {
                keel::discard(keel::fs_remove(de.full_path));
                return true;
            }
            if (!de.is_file || !isCachedArtifactName(de.name, ext))
                return true;
            auto st = keel::fs_stat(de.full_path);
            if (st.is_ok()) {
                totalBytes += st->size;
                files.push_back(CachedArtifactFile(
                    keel::String::from(de.full_path), st->size, st->mtime_ns));
            }
            return true;
        }));

        const bool overFiles = opts.maxDiskCacheFiles > 0 && files.size() > opts.maxDiskCacheFiles;
        const bool overBytes = opts.maxDiskCacheBytes > 0
                               && totalBytes > keel::as<keel::u64>(opts.maxDiskCacheBytes);
        if (!overFiles && !overBytes)
            return;

        keel::sort(files.begin(), files.end(),
                   [](const CachedArtifactFile &a, const CachedArtifactFile &b) noexcept {
                       return a.mtimeNs < b.mtimeNs;
                   });

        keel::usize remainingFiles = files.size();
        for (const CachedArtifactFile &f : files) {
            const bool stillOverFiles =
                opts.maxDiskCacheFiles > 0 && remainingFiles > opts.maxDiskCacheFiles;
            const bool stillOverBytes =
                opts.maxDiskCacheBytes > 0
                && totalBytes > keel::as<keel::u64>(opts.maxDiskCacheBytes);
            if (!stillOverFiles && !stillOverBytes)
                break;
            if (!protectedPath.empty() && f.path.as_ref() == protectedPath && remainingFiles > 1)
                continue;
            bool evicted = keel::fs_remove(f.path).is_ok();
            if (!evicted)
                evicted = keel::fs_rename(f.path, keel::format("{}.tmp.evict", f.path)).is_ok();
            if (evicted) {
                totalBytes = (totalBytes >= f.sizeBytes) ? (totalBytes - f.sizeBytes) : 0;
                --remainingFiles;
            }
        }
    }

    CompiledSpecialization compileOrLoad(keel::StringRef mSource,
                                         keel::StringRef entryName,
                                         keel::ArrayRef<InferredType> paramTypes,
                                         rt_host::PluginFnPtr *outFn = nullptr,
                                         bool transpose2DView = false,
                                         keel::StringRef permViewSpec = {})
    {
        if (!aot::available())
            throw keel::Exception("numkit jit: no external C++ compiler available");

        const keel::String key = computeCacheKey(
            mSource, entryName, paramTypes, opts.enableBridge, opts.enableOpsKernels,
            transpose2DView, permViewSpec);
        const keel::String libFileName  = keel::format("{}{}", key, sharedLibExt());
        const keel::String finalLibPath = keel::path_join(resolvedCacheDir, libFileName);

        // 1. Check in-memory map & persistent disk cache under lock.
        {
            keel::LockGuard<keel::Mutex> lock(mtx);
            if (const LoadedModule *existing = modulesByKey.get(key)) {
                if (outFn) *outFn = existing->fn;
                ++stats.cacheHits;
                return CompiledSpecialization(
                    key.clone(), existing->libraryPath.clone(), /*hit=*/true);
            }
            if (!resolvedCacheDir.empty())
                keel::discard(keel::fs_create_dirs(resolvedCacheDir));
            if (opts.enableDiskCache && keel::fs_is_file(finalLibPath)) {
                LoadedModule mod;
                keel::String loadErr;
                if (loadModuleFromDiskLocked(key, finalLibPath, mod, loadErr)) {
                    if (outFn) *outFn = mod.fn;
                    ++stats.cacheHits;
                    return CompiledSpecialization(key.clone(), finalLibPath.clone(), /*hit=*/true);
                }
                keel::discard(keel::fs_remove(finalLibPath));
            }
        }

        // 2. Cache Miss: transpile + compile outside lock so concurrent threads never block!
        BridgeOptions bridgeOpts;
        bridgeOpts.enabled       = opts.enableBridge;
        bridgeOpts.runtimeHeader = keel::String::from("numkit_codegen_rt.h");
        OpsKernelOptions opsOpts;
        opsOpts.enabled = opts.enableOpsKernels;

        const keel::String exportSym = keel::format("__numkit_jit_{}", key.substr(0, 16));
        const keel::String pluginCpp = driver::transpilePlugin(
            mSource, entryName, paramTypes, exportSym, resolvedAbiHeader, bridgeOpts, opsOpts,
            transpose2DView, permViewSpec);

        const keel::u64    ticks   = keel::monotonic_ns();
        const keel::u64    seq     = nextTempSequence();
        const keel::String tmpBase =
            keel::format("{}.tmp.{}.{}{}", key, ticks, seq, sharedLibExt());
        const keel::String tmpLibPath = keel::path_join(resolvedCacheDir, tmpBase);

        aot::CompileOptions compileOpts =
            (opts.enableBridge || opts.enableOpsKernels)
                ? aot::defaultBridgeCompileOptions()
                : aot::CompileOptions{};
        const aot::CompileResult cr =
            aot::compileToSharedLibrary(pluginCpp, tmpLibPath, compileOpts);

        keel::discard(keel::fs_remove(keel::format("{}.cpp", tmpLibPath)));
        keel::discard(keel::fs_remove(keel::format("{}.obj", tmpLibPath)));
        keel::discard(keel::fs_remove(keel::format("{}.build.bat", tmpLibPath)));

        if (!cr.ok()) {
            keel::discard(keel::fs_remove(tmpLibPath));
            throw keel::Exception(
                keel::format("numkit jit: C++ compilation failed for '{}': {}", entryName, cr.log)
                    .c_str());
        }

        keel::String loadTarget = tmpLibPath.clone();
        if (opts.enableDiskCache) {
            if (keel::fs_rename(tmpLibPath, finalLibPath).is_ok()
                || keel::fs_is_file(finalLibPath)) {
                keel::discard(keel::fs_remove(tmpLibPath));
                loadTarget = finalLibPath.clone();
            }
        }

        // 3. Load module & enforce disk cache LRU quotas under lock.
        {
            keel::LockGuard<keel::Mutex> lock(mtx);
            LoadedModule mod;
            keel::String loadErr;
            if (!loadModuleFromDiskLocked(key, loadTarget, mod, loadErr)) {
                if (!opts.enableDiskCache)
                    keel::discard(keel::fs_remove(loadTarget));
                throw keel::Exception(
                    keel::format("numkit jit: failed loading compiled plugin '{}': {}",
                                 loadTarget, loadErr)
                        .c_str());
            }
            if (outFn) *outFn = mod.fn;
            ++stats.cacheMisses;
            pruneDiskCache(loadTarget);
            return CompiledSpecialization(key.clone(), loadTarget.clone(), /*hit=*/false);
        }
    }
};

InferredType inferArgType(const Value &v)
{
    if (!isSupportedDenseConcreteValue(v))
        return InferredType::dynamic();
    const ValueType vt = v.type();

    const Dims &d = v.dims();
    if (d.isScalar())
        return InferredType::scalar(vt);

    const keel::i32 nd = d.ndim();
    if (nd <= 2) {
        const keel::usize r = d.rows();
        const keel::usize c = d.cols();
        if (r == 0 && c == 0)
            return InferredType::concrete(vt, Shape::dims(0, 0));
        if (r == 1 && c > 1)
            return InferredType::concrete(vt, Shape::rowVector());
        if (c == 1 && r > 1)
            return InferredType::concrete(vt, Shape::colVector());
        return InferredType::concrete(vt, Shape::ndShape({0, 0}));
    }

    keel::Array<keel::usize> ext(keel::as<keel::usize>(nd), keel::usize{0});
    return InferredType::concrete(vt, Shape::ndShape(ext));
}

keel::String computeCacheKey(keel::StringRef mSource,
                             keel::StringRef entryName,
                             keel::ArrayRef<InferredType> paramTypes,
                             bool enableBridge,
                             bool enableOpsKernels,
                             bool transpose2DView,
                             keel::StringRef permViewSpec)
{
    keel::crypto::Sha256 sha;
    sha.update(keel::StringRef("numkit-jit-cache-v8|"));
    const keel::String cxxEnv = numkit::sys::envGet("NUMKIT_CXX");
    const keel::StringRef cxxId = cxxEnv.empty()
                                      ? keel::StringRef(NUMKIT_CODEGEN_AOT_CXX)
                                      : cxxEnv.as_ref();
    const keel::StringRef effPerm =
        !permViewSpec.empty() ? permViewSpec : (transpose2DView ? keel::StringRef("21") : keel::StringRef(""));
    const keel::String header = keel::format(
        "abi={}|cxx={}|portable={}|bridge={}|ops={}|pview={}|entry={}|params=",
        rt_host::pluginAbiVersion(),
        cxxId,
        numkit::sys::envGet("NUMKIT_AOT_PORTABLE"),
        enableBridge ? 1 : 0,
        enableOpsKernels ? 1 : 0,
        effPerm,
        entryName);
    sha.update(header.as_ref());
    for (keel::usize i = 0; i < paramTypes.size(); ++i) {
        if (i > 0) sha.update(keel::StringRef(","));
        const keel::String ts = paramTypes[i].str();
        sha.update(ts.as_ref());
    }
    sha.update(keel::StringRef("|src="));
    sha.update(mSource);
    return formatHexSha256(sha.finalize());
}

JitSession::JitSession(JitOptions opts)
    : impl_(keel::make_arc<JitSessionImpl>(keel::move(opts)))
{}

JitSession::~JitSession() = default;
JitSession::JitSession(JitSession &&) noexcept = default;
JitSession &JitSession::operator=(JitSession &&) noexcept = default;

const JitOptions &JitSession::options() const noexcept
{
    return impl_->opts;
}

const keel::String &JitSession::cacheDir() const noexcept
{
    return impl_->resolvedCacheDir;
}

JitStats JitSession::stats() const noexcept
{
    keel::LockGuard<keel::Mutex> lock(impl_->mtx);
    return impl_->stats;
}

void JitSession::resetStats() noexcept
{
    keel::LockGuard<keel::Mutex> lock(impl_->mtx);
    impl_->stats = JitStats{};
}

keel::usize JitSession::clearDiskCache()
{
    keel::LockGuard<keel::Mutex> lock(impl_->mtx);
    keel::usize                  removed = 0;
    if (impl_->resolvedCacheDir.empty() || !keel::fs_is_dir(impl_->resolvedCacheDir))
        return 0;
    const keel::StringRef     ext = sharedLibExt();
    keel::Array<keel::String> toRemove;
    keel::discard(keel::fs_read_dir(impl_->resolvedCacheDir, [&](const keel::DirEntry &de) -> bool {
        if (de.is_file && isCachedArtifactName(de.name, ext)) {
            toRemove.push_back(keel::String::from(de.full_path));
        }
        return true;
    }));
    for (const keel::String &p : toRemove) {
        if (keel::fs_remove(p).is_ok())
            ++removed;
    }
    return removed;
}

CompiledSpecialization JitSession::compilePluginCached(keel::StringRef mSource,
                                                       keel::StringRef entryName,
                                                       keel::ArrayRef<InferredType> paramTypes)
{
    return impl_->compileOrLoad(mSource, entryName, paramTypes, nullptr);
}

CompiledSpecialization JitSession::registerCompiledFunction(
    Engine &engine,
    keel::StringRef mSource,
    keel::StringRef entryName,
    keel::ArrayRef<InferredType> paramTypes,
    keel::StringRef registerAs)
{
    rt_host::PluginFnPtr   fn = nullptr;
    CompiledSpecialization cs = impl_->compileOrLoad(mSource, entryName, paramTypes, &fn);
    const keel::StringRef  regName = registerAs.empty() ? entryName : registerAs;
    keel::Arc<JitSessionImpl> keepAlive = impl_;
    engine.registerDynamicFunction(
        regName,
        [keepAlive, fn](keel::ArrayRef<Value> args, keel::usize nargout,
                        keel::MutArrayRef<Value> outs, CallContext &ctx) {
            {
                keel::LockGuard<keel::Mutex> lock(keepAlive->mtx);
                ++keepAlive->stats.nativeCalls;
            }
            rt_host::invokePluginFnOnEngine(coreEngine(ctx), fn, args, nargout, outs);
        });
    return cs;
}

void JitSession::attachToEngine(Engine &engine)
{
    keel::Arc<JitSessionImpl> state = impl_;
    engine.setTieredJitFastHook(
        [state](Engine &eng, keel::StringRef funcName, keel::StringRef sourceText,
                keel::u64 sourceFp, keel::ArrayRef<Value> args, keel::usize nargout,
                keel::MutArrayRef<Value> outs) -> bool {
            if (!state->aotAvailable) {
                keel::LockGuard<keel::Mutex> lock(state->mtx);
                ++state->stats.vmFallbackCalls;
                return false;
            }

            // Fast argument eligibility + max element count scan with zero heap allocation.
            const bool enableBridge = state->opts.enableBridge;
            keel::usize maxNumel = 0;
            for (const Value &a : args) {
                if (!enableBridge && !isSupportedDenseConcreteValue(a)) {
                    keel::LockGuard<keel::Mutex> lock(state->mtx);
                    ++state->stats.vmFallbackCalls;
                    return false;
                }
                const keel::usize nm = a.numel();
                if (nm > maxNumel) maxNumel = nm;
            }

            // Format dispatch lookup key onto the stack when small (zero heap allocations on hot hit).
            const keel::u64 srcFp = (sourceFp != 0u)
                                        ? sourceFp
                                        : keel::fnv1a64_chars(sourceText.data(), sourceText.size());
            char keyBuf[256];
            keel::String heapKey;
            keel::StringRef slotKeyRef;
            // Upper bound per arg: ',' + 2 hex chars + 'n' + up to 20 digits = 24 chars.
            if (18u + funcName.size() + args.size() * 24u <= sizeof(keyBuf)) {
                keel::usize pos = writeHexU64FixedBuf(keyBuf, srcFp);
                keyBuf[pos++] = '|';
                for (keel::usize i = 0u; i < funcName.size(); ++i)
                    keyBuf[pos++] = funcName[i];
                keyBuf[pos++] = '|';
                for (keel::usize i = 0u; i < args.size(); ++i) {
                    if (i > 0u) keyBuf[pos++] = ',';
                    pos += writeArgCompactSigBuf(keyBuf + pos, args[i]);
                }
                slotKeyRef = keel::StringRef(keyBuf, pos);
            } else {
                heapKey = buildSlowSlotKey(srcFp, funcName, args);
                slotKeyRef = heapKey.as_ref();
            }

            rt_host::PluginFnPtr fastFn = nullptr;
            bool                 shouldCompile = false;
            keel::StringRef      entryName;
            bool                 transpose2DView = false;
            keel::StringRef      permViewSpec;
            keel::SmallArray<InferredType, 8> paramTypes;
            {
                keel::LockGuard<keel::Mutex> lock(state->mtx);
                DispatchSlot *slot = state->dispatchSlots.get(slotKeyRef);

                // 1. Hot in-memory specialization hit or known uncompilable: unlock / bail immediately!
                if (slot && slot->nativeFn != nullptr) {
                    fastFn = slot->nativeFn;
                    ++state->stats.nativeCalls;
                } else if (slot && slot->uncompilable) {
                    ++state->stats.vmFallbackCalls;
                    return false;
                } else {
                    if (!slot) {
                        DispatchSlot init;
                        slot = &state->dispatchSlots.try_insert(
                            keel::String::from(slotKeyRef), keel::move(init)).value[0];
                    }
                    ++slot->callCount;

                    // Compute specialization metadata only on cold/warmup path.
                    keel::StringRef baseFuncName = funcName;
                    const keel::usize hashPos = funcName.rfind('#');
                    if (hashPos != keel::kInvalidIndex) {
                        const keel::StringRef tag = funcName.substr(hashPos);
                        if (tag == "#T") {
                            transpose2DView = true;
                            permViewSpec    = keel::StringRef("21");
                            baseFuncName    = funcName.substr(0, hashPos);
                        } else if (tag.size() >= 4u && tag.size() <= 10u && tag[1] == 'P') {
                            permViewSpec = tag.substr(2u);
                            baseFuncName = funcName.substr(0, hashPos);
                        }
                    }
                    entryName = extractLeafFunctionName(baseFuncName);
                    paramTypes.reserve(args.size());
                    for (const Value &a : args)
                        paramTypes.push_back(inferArgType(a));

                    if (slot->cacheKey.empty()) {
                        slot->cacheKey = computeCacheKey(
                            sourceText, entryName, paramTypes.as_ref(),
                            state->opts.enableBridge, state->opts.enableOpsKernels,
                            transpose2DView, permViewSpec);
                    }

                    // 2. Shared in-memory module or persistent disk cache check (at most once per slot).
                    if (const LoadedModule *inMem = state->modulesByKey.get(slot->cacheKey)) {
                        slot->nativeFn = inMem->fn;
                        fastFn         = inMem->fn;
                        ++state->stats.cacheHits;
                        ++state->stats.nativeCalls;
                    } else if (!slot->diskChecked && state->opts.enableDiskCache
                               && !state->resolvedCacheDir.empty()) {
                        slot->diskChecked = true;
                        const keel::String diskLib = keel::path_join(
                            state->resolvedCacheDir,
                            keel::format("{}{}", slot->cacheKey, sharedLibExt()));
                        if (keel::fs_is_file(diskLib)) {
                            LoadedModule mod;
                            keel::String loadErr;
                            if (state->loadModuleFromDiskLocked(
                                    slot->cacheKey, diskLib, mod, loadErr)) {
                                slot->nativeFn = mod.fn;
                                fastFn         = mod.fn;
                                ++state->stats.cacheHits;
                                ++state->stats.nativeCalls;
                            } else {
                                keel::discard(keel::fs_remove(diskLib));
                            }
                        }
                    }

                    if (!fastFn) {
                        const bool eagerBySize =
                            (state->opts.largeArrayElemThreshold > 0
                             && maxNumel >= state->opts.largeArrayElemThreshold);
                        if (!eagerBySize && slot->callCount < state->opts.hotThreshold) {
                            ++state->stats.vmFallbackCalls;
                            return false;
                        }
                        shouldCompile = true;
                    }
                }
            }

            if (fastFn) {
                rt_host::invokePluginFnOnEngine(eng, fastFn, args, nargout, outs);
                return true;
            }

            if (!shouldCompile)
                return false;

            // 3. Cold cache miss: compile outside mutex!
            rt_host::PluginFnPtr compiledFn = nullptr;
            bool                 okCompile  = false;
            try {
                keel::discard(state->compileOrLoad(
                    sourceText, entryName, paramTypes.as_ref(), &compiledFn, transpose2DView,
                    permViewSpec));
                okCompile = (compiledFn != nullptr);
            } catch (...) {
                okCompile = false;
            }

            {
                keel::LockGuard<keel::Mutex> lock(state->mtx);
                DispatchSlot *slot = state->dispatchSlots.get(slotKeyRef);
                if (!okCompile) {
                    if (slot) slot->uncompilable = true;
                    ++state->stats.compileFailures;
                    ++state->stats.vmFallbackCalls;
                    return false;
                }
                if (slot) slot->nativeFn = compiledFn;
                ++state->stats.nativeCalls;
            }

            rt_host::invokePluginFnOnEngine(eng, compiledFn, args, nargout, outs);
            return true;
        });
}

void JitSession::detachFromEngine(Engine &engine)
{
    engine.setTieredJitHook({});
}

} // namespace numkit::codegen::jit
