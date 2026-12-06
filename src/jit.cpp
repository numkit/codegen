// codegen/src/jit.cpp — Tiered Native JIT & persistent SHA-256 disk cache (Stage 6).

#include <numkit/codegen/jit.hpp>

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/aot_config.hpp>
#include <numkit/codegen/driver.hpp>
#include <numkit/sys/env.hpp>

#include "numkit_plugin_host.hpp"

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
#include <keel/time.h>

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

keel::String resolvePluginHeaderPath(keel::StringRef explicitHeader)
{
    if (!explicitHeader.empty() && keel::fs_exists(explicitHeader))
        return keel::String::from(explicitHeader);

    const aot::CompileOptions bridgeOpts = aot::defaultBridgeCompileOptions();
    for (const keel::String &inc : bridgeOpts.includeDirs) {
        keel::String cand = keel::path_join(inc, "numkit_plugin.h");
        if (keel::fs_exists(cand))
            return cand;
    }
    return keel::path_join(NUMKIT_CODEGEN_BRIDGE_DIR, "numkit_plugin.h");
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
    rt_host::PluginFnPtr nativeFn     = nullptr;
    keel::String         cacheKey;
};

} // namespace

struct JitSessionImpl {
    JitOptions                                       opts;
    keel::String                                     resolvedCacheDir;
    keel::String                                     resolvedAbiHeader;
    JitStats                                         stats;
    keel::HashMap<keel::String, LoadedModule>        modulesByKey;
    keel::HashMap<keel::String, DispatchSlot>        dispatchSlots;
    keel::HashMap<keel::usize, keel::u64>            sourcePtrHashes;

    explicit JitSessionImpl(JitOptions o)
        : opts(keel::move(o)),
          resolvedCacheDir(resolveDefaultCacheDir(opts.cacheDir)),
          resolvedAbiHeader(resolvePluginHeaderPath(opts.abiHeaderPath))
    {
        if (opts.enableDiskCache && !resolvedCacheDir.empty())
            (void)keel::fs_create_dirs(resolvedCacheDir);
    }

    keel::u64 sourceFingerprint(keel::StringRef src)
    {
        const keel::usize key = reinterpret_cast<keel::usize>(src.data()) ^ (src.size() << 1u);
        if (const keel::u64 *cached = sourcePtrHashes.get(key))
            return *cached;
        const keel::u64 h = keel::fnv1a64_chars(src.data(), src.size());
        sourcePtrHashes.put(key, h);
        return h;
    }

    bool loadModuleFromDisk(keel::StringRef cacheKey, keel::StringRef libPath,
                            LoadedModule &outMod, keel::String &outErr)
    {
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
        // Keep shared library mapped for the process lifetime so any Engine closure
        // holding `capturedFn` stays valid permanently.
        (void)lib.release();
        outMod.cacheKey    = keel::String::from(cacheKey);
        outMod.libraryPath = keel::String::from(libPath);
        outMod.fn          = capturedFn;
        modulesByKey.put(keel::String::from(cacheKey), outMod);
        return true;
    }

    CompiledSpecialization compileOrLoad(keel::StringRef mSource,
                                         keel::StringRef entryName,
                                         keel::ArrayRef<InferredType> paramTypes,
                                         rt_host::PluginFnPtr *outFn = nullptr)
    {
        if (!aot::available())
            throw keel::Exception("numkit jit: no external C++ compiler available");

        const keel::String key = computeCacheKey(
            mSource, entryName, paramTypes, opts.enableBridge, opts.enableOpsKernels);

        if (const LoadedModule *existing = modulesByKey.get(key)) {
            if (outFn) *outFn = existing->fn;
            ++stats.cacheHits;
            return CompiledSpecialization(key.clone(), existing->libraryPath.clone(), /*hit=*/true);
        }

        if (!resolvedCacheDir.empty())
            (void)keel::fs_create_dirs(resolvedCacheDir);

        const keel::String libFileName = keel::format("{}{}", key, sharedLibExt());
        const keel::String finalLibPath = keel::path_join(resolvedCacheDir, libFileName);

        // 1. Persistent Disk Cache Hit: load directly via dlopen without invoking compiler!
        if (opts.enableDiskCache && keel::fs_is_file(finalLibPath)) {
            LoadedModule mod;
            keel::String loadErr;
            if (loadModuleFromDisk(key, finalLibPath, mod, loadErr)) {
                if (outFn) *outFn = mod.fn;
                ++stats.cacheHits;
                return CompiledSpecialization(key.clone(), finalLibPath.clone(), /*hit=*/true);
            }
            // Corrupted / mismatched cached artifact: remove and recompile cleanly.
            (void)keel::fs_remove(finalLibPath);
        }

        // 2. Cache Miss: transpile -> compile to unique sibling temp -> atomic rename -> load.
        BridgeOptions bridgeOpts;
        bridgeOpts.enabled       = opts.enableBridge;
        bridgeOpts.runtimeHeader = keel::String::from("numkit_codegen_rt.h");
        OpsKernelOptions opsOpts;
        opsOpts.enabled = opts.enableOpsKernels;

        const keel::String exportSym = keel::format("__numkit_jit_{}", key.substr(0, 16));
        const keel::String pluginCpp = driver::transpilePlugin(
            mSource, entryName, paramTypes, exportSym, resolvedAbiHeader, bridgeOpts, opsOpts);

        const keel::u64    ticks  = keel::monotonic_ns();
        const keel::u64    seq    = nextTempSequence();
        const keel::String tmpBase =
            keel::format("{}.tmp.{}.{}{}", key, ticks, seq, sharedLibExt());
        const keel::String tmpLibPath = keel::path_join(resolvedCacheDir, tmpBase);

        aot::CompileOptions compileOpts =
            (opts.enableBridge || opts.enableOpsKernels)
                ? aot::defaultBridgeCompileOptions()
                : aot::CompileOptions{};
        const aot::CompileResult cr =
            aot::compileToSharedLibrary(pluginCpp, tmpLibPath, compileOpts);

        (void)keel::fs_remove(keel::format("{}.cpp", tmpLibPath));
        (void)keel::fs_remove(keel::format("{}.obj", tmpLibPath));
        (void)keel::fs_remove(keel::format("{}.build.bat", tmpLibPath));

        if (!cr.ok()) {
            (void)keel::fs_remove(tmpLibPath);
            throw keel::Exception(
                keel::format("numkit jit: C++ compilation failed for '{}': {}", entryName, cr.log)
                    .c_str());
        }

        keel::String loadTarget = tmpLibPath.clone();
        if (opts.enableDiskCache) {
            if (keel::fs_rename(tmpLibPath, finalLibPath).is_ok() || keel::fs_is_file(finalLibPath)) {
                (void)keel::fs_remove(tmpLibPath);
                loadTarget = finalLibPath.clone();
            }
        }

        LoadedModule mod;
        keel::String loadErr;
        if (!loadModuleFromDisk(key, loadTarget, mod, loadErr)) {
            if (!opts.enableDiskCache)
                (void)keel::fs_remove(loadTarget);
            throw keel::Exception(
                keel::format("numkit jit: failed loading compiled plugin '{}': {}",
                             loadTarget, loadErr)
                    .c_str());
        }

        if (outFn) *outFn = mod.fn;
        ++stats.cacheMisses;
        return CompiledSpecialization(key.clone(), loadTarget.clone(), /*hit=*/false);
    }
};

InferredType inferArgType(const Value &v)
{
    const ValueType vt = v.type();
    if (!isSupportedConcreteDtype(vt))
        return InferredType::dynamic();

    const Dims &d = v.dims();
    if (d.isScalar())
        return InferredType::scalar(vt);

    const keel::i32 nd = d.ndim();
    if (nd <= 2) {
        const keel::usize r = d.rows();
        const keel::usize c = d.cols();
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
                             bool enableOpsKernels)
{
    keel::crypto::Sha256 sha;
    sha.update(keel::StringRef("numkit-jit-cache-v3|"));
    const keel::String cxxEnv = numkit::sys::envGet("NUMKIT_CXX");
    const keel::StringRef cxxId = cxxEnv.empty()
                                      ? keel::StringRef(NUMKIT_CODEGEN_AOT_CXX)
                                      : cxxEnv.as_ref();
    const keel::String header = keel::format(
        "abi={}|cxx={}|portable={}|bridge={}|ops={}|entry={}|params=",
        rt_host::pluginAbiVersion(),
        cxxId,
        numkit::sys::envGet("NUMKIT_AOT_PORTABLE"),
        enableBridge ? 1 : 0,
        enableOpsKernels ? 1 : 0,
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

const JitStats &JitSession::stats() const noexcept
{
    return impl_->stats;
}

void JitSession::resetStats() noexcept
{
    impl_->stats = JitStats{};
}

keel::usize JitSession::clearDiskCache()
{
    keel::usize removed = 0;
    if (impl_->resolvedCacheDir.empty() || !keel::fs_is_dir(impl_->resolvedCacheDir))
        return 0;
    const keel::StringRef ext = sharedLibExt();
    keel::Array<keel::String> toRemove;
    (void)keel::fs_read_dir(impl_->resolvedCacheDir, [&](const keel::DirEntry &de) -> bool {
        if (de.is_file && de.name.size() > ext.size()
            && de.name.substr(de.name.size() - ext.size()) == ext) {
            toRemove.push_back(keel::String::from(de.full_path));
        }
        return true;
    });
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
    rt_host::PluginFnPtr fn   = nullptr;
    CompiledSpecialization cs = impl_->compileOrLoad(mSource, entryName, paramTypes, &fn);
    const keel::StringRef regName = registerAs.empty() ? entryName : registerAs;
    keel::Arc<JitSessionImpl> keepAlive = impl_;
    engine.registerFunction(
        regName,
        [keepAlive, fn](keel::ArrayRef<Value> args, keel::usize nargout,
                        keel::MutArrayRef<Value> outs, CallContext &ctx) {
            ++keepAlive->stats.nativeCalls;
            rt_host::invokePluginFnOnEngine(coreEngine(ctx), fn, args, nargout, outs);
        });
    return cs;
}

void JitSession::attachToEngine(Engine &engine)
{
    keel::Arc<JitSessionImpl> state = impl_;
    engine.setTieredJitHook(
        [state](Engine &eng, keel::StringRef funcName, keel::StringRef sourceText,
                keel::ArrayRef<Value> args, keel::usize nargout,
                keel::MutArrayRef<Value> outs) -> bool {
            if (!aot::available()) {
                ++state->stats.vmFallbackCalls;
                return false;
            }

            // Fast argument eligibility + max element count scan (~15 ns).
            keel::SmallArray<InferredType, 8> paramTypes;
            paramTypes.reserve(args.size());
            keel::usize maxNumel = 0;
            for (const Value &a : args) {
                if (!state->opts.enableBridge && !isSupportedConcreteDtype(a.type())) {
                    ++state->stats.vmFallbackCalls;
                    return false;
                }
                const keel::usize nm = a.numel();
                if (nm > maxNumel) maxNumel = nm;
                paramTypes.push_back(inferArgType(a));
            }

            // Build fast polymorphic dispatch key: (sourceFingerprint, funcName, paramTypes).
            const keel::u64 srcFp = state->sourceFingerprint(sourceText);
            keel::String    slotKey = keel::format("{:x}|{}|", srcFp, funcName);
            for (keel::usize i = 0; i < paramTypes.size(); ++i) {
                if (i > 0) slotKey.push_back(',');
                slotKey.append(paramTypes[i].str().as_ref());
            }

            DispatchSlot *slot = state->dispatchSlots.get(slotKey);
            if (!slot) {
                DispatchSlot init;
                slot = &state->dispatchSlots.try_insert(slotKey.clone(), keel::move(init)).value[0];
            }

            // 1. Hot in-memory specialization hit: direct zero-copy native call!
            if (slot->nativeFn != nullptr) {
                ++state->stats.nativeCalls;
                rt_host::invokePluginFnOnEngine(eng, slot->nativeFn, args, nargout, outs);
                return true;
            }
            if (slot->uncompilable) {
                ++state->stats.vmFallbackCalls;
                return false;
            }

            ++slot->callCount;
            const keel::StringRef entryName = extractLeafFunctionName(funcName);

            // 2. Check persistent disk cache on call #1 (instant <0.3 ms load without compiler).
            if (slot->cacheKey.empty()) {
                slot->cacheKey = computeCacheKey(
                    sourceText, entryName, paramTypes.as_ref(),
                    state->opts.enableBridge, state->opts.enableOpsKernels);
            }

            if (const LoadedModule *inMem = state->modulesByKey.get(slot->cacheKey)) {
                slot->nativeFn = inMem->fn;
                ++state->stats.cacheHits;
                ++state->stats.nativeCalls;
                rt_host::invokePluginFnOnEngine(eng, slot->nativeFn, args, nargout, outs);
                return true;
            }

            if (state->opts.enableDiskCache && !state->resolvedCacheDir.empty()) {
                const keel::String diskLib = keel::path_join(
                    state->resolvedCacheDir,
                    keel::format("{}{}", slot->cacheKey, sharedLibExt()));
                if (keel::fs_is_file(diskLib)) {
                    LoadedModule mod;
                    keel::String loadErr;
                    if (state->loadModuleFromDisk(slot->cacheKey, diskLib, mod, loadErr)) {
                        slot->nativeFn = mod.fn;
                        ++state->stats.cacheHits;
                        ++state->stats.nativeCalls;
                        rt_host::invokePluginFnOnEngine(eng, slot->nativeFn, args, nargout, outs);
                        return true;
                    }
                    (void)keel::fs_remove(diskLib);
                }
            }

            // 3. Cold cache miss: compile when hot (`callCount >= hotThreshold`) OR
            //    immediately on large array kernels (`maxNumel >= largeArrayElemThreshold`).
            const bool eagerBySize =
                (state->opts.largeArrayElemThreshold > 0
                 && maxNumel >= state->opts.largeArrayElemThreshold);
            if (!eagerBySize && slot->callCount < state->opts.hotThreshold) {
                ++state->stats.vmFallbackCalls;
                return false;
            }

            rt_host::PluginFnPtr compiledFn = nullptr;
            try {
                (void)state->compileOrLoad(sourceText, entryName, paramTypes.as_ref(), &compiledFn);
            } catch (...) {
                slot->uncompilable = true;
                ++state->stats.compileFailures;
                ++state->stats.vmFallbackCalls;
                return false;
            }

            if (!compiledFn) {
                slot->uncompilable = true;
                ++state->stats.compileFailures;
                ++state->stats.vmFallbackCalls;
                return false;
            }

            slot->nativeFn = compiledFn;
            ++state->stats.nativeCalls;
            rt_host::invokePluginFnOnEngine(eng, slot->nativeFn, args, nargout, outs);
            return true;
        });
}

void JitSession::detachFromEngine(Engine &engine)
{
    engine.setTieredJitHook({});
}

} // namespace numkit::codegen::jit
