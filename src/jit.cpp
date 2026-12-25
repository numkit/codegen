// codegen/src/jit.cpp — Tiered Native JIT over pure-keel IR/emitter (`numkit_jit_call`).

#include <numkit/codegen/jit.hpp>

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/aot_config.hpp>
#include <numkit/codegen/ir.hpp>
#include <numkit/codegen/keel_emitter.hpp>
#include <numkit/codegen/project_graph.hpp>
#include <numkit/sys/env.hpp>
#include <numkit/sys/plugin.hpp>

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/crypto/digest.h>
#include <keel/dynlib.h>
#include <keel/exception.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/hash.h>
#include <keel/hash_map.h>
#include <keel/small_array.h>
#include <keel/string.h>
#include <keel/sync.h>
#include <keel/time.h>

namespace numkit::codegen::jit {

namespace {

using JitCallFn = bool (*)(const numkit::Value *, keel::usize, keel::usize,
                           numkit::Value *, keel::Allocator *);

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
    return !v.isSparse() && !v.isUnset() && !v.isDeleted()
           && isSupportedConcreteDtype(v.type());
}

keel::String resolveDefaultCacheDir(keel::StringRef explicitDir)
{
    if (!explicitDir.empty()) return keel::String::from(explicitDir);
    keel::String envDir = sys::envGet("NUMKIT_JIT_CACHE_DIR");
    if (!envDir.empty()) return envDir;
    auto osCache = keel::fs_cache_dir();
    if (osCache.is_ok() && !osCache->empty())
        return keel::path_join(osCache->as_ref(), "numkit", "jit");
    auto tmp = keel::fs_temp_dir();
    return keel::path_join(tmp.is_ok() ? tmp->as_ref() : keel::StringRef("/tmp"),
                           "numkit_jit_cache");
}

keel::StringRef extractLeafFunctionName(keel::StringRef qualifiedName) noexcept
{
    const keel::usize gt = qualifiedName.rfind('>');
    if (gt != keel::kInvalidIndex && gt + 1u < qualifiedName.size())
        return qualifiedName.substr(gt + 1u);
    const keel::usize dot = qualifiedName.rfind('.');
    if (dot != keel::kInvalidIndex && dot + 1u < qualifiedName.size())
        return qualifiedName.substr(dot + 1u);
    return qualifiedName;
}

keel::String formatHexSha256(const keel::StaticArray<keel::u8, 32u> &digest)
{
    static constexpr char kHex[] = "0123456789abcdef";
    keel::String out = keel::String::with_capacity(64u);
    for (keel::usize i = 0u; i < 32u; ++i) {
        const keel::u8 b = digest[i];
        out.push_back(kHex[(b >> 4u) & 0x0Fu]);
        out.push_back(kHex[b & 0x0Fu]);
    }
    return out;
}

keel::u64 nextTempSequence() noexcept
{
    static keel::Atomic<keel::u64> seq{1u};
    return seq.fetch_add(1u, keel::MemoryOrder::Relaxed);
}

struct LoadedModule {
    keel::String cacheKey;
    keel::String libraryPath;
    JitCallFn    fn = nullptr;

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
    keel::usize  callCount    = 0u;
    bool         uncompilable = false;
    bool         diskChecked  = false;
    JitCallFn    nativeFn     = nullptr;
    keel::String cacheKey;
};

keel::usize writeHexU64Buf(char *dst, keel::u64 val) noexcept
{
    static constexpr char kHex[] = "0123456789abcdef";
    for (keel::usize i = 0u; i < 16u; ++i)
        dst[i] = kHex[(val >> (60u - i * 4u)) & 0x0Fu];
    return 16u;
}

keel::usize writeArgSigBuf(char *dst, const Value &v) noexcept
{
    if (!isSupportedDenseConcreteValue(v)) { dst[0] = 'D'; return 1u; }
    static constexpr char kHex[] = "0123456789abcdef";
    const keel::u8 code = keel::as<keel::u8>(v.type());
    dst[0] = kHex[(code >> 4u) & 0x0Fu];
    dst[1] = kHex[code & 0x0Fu];
    const Dims &d = v.dims();
    if (d.isScalar()) { dst[2] = 's'; return 3u; }
    const keel::i32 nd = d.ndim();
    if (nd <= 2) {
        const keel::usize r = d.rows(), c = d.cols();
        dst[2] = (r == 0u && c == 0u) ? 'z' : ((r == 1u && c > 1u) ? 'r' : ((c == 1u && r > 1u) ? 'c' : 'm'));
        return 3u;
    }
    dst[2] = 'n';
    char rev[24];
    keel::usize rem = keel::as<keel::usize>(nd), n = 0u;
    do { rev[n++] = keel::as<char>('0' + (rem % 10u)); rem /= 10u; } while (rem != 0u);
    for (keel::usize i = 0u; i < n; ++i) dst[3u + i] = rev[n - 1u - i];
    return 3u + n;
}

keel::String buildSlowSlotKey(keel::u64 srcFp, keel::StringRef funcName, keel::ArrayRef<Value> args)
{
    keel::String key;
    char buf[32];
    key.append(keel::StringRef(buf, writeHexU64Buf(buf, srcFp)));
    key.push_back('|');
    key.append(funcName);
    key.push_back('|');
    for (keel::usize i = 0u; i < args.size(); ++i) {
        if (i > 0u) key.push_back(',');
        key.append(keel::StringRef(buf, writeArgSigBuf(buf, args[i])));
    }
    return key;
}

bool isCachedArtifactName(keel::StringRef name, keel::StringRef ext) noexcept
{
    return name.size() > ext.size()
           && name.substr(name.size() - ext.size()) == ext
           && name.find(".tmp.") == keel::kInvalidIndex;
}

bool invokeJitFn(JitCallFn fn, Engine &eng, keel::ArrayRef<Value> args,
                 keel::usize nargout, keel::MutArrayRef<Value> outs)
{
    const keel::usize cap = outs.size() > 0u ? outs.size() : (nargout > 0u ? nargout : 1u);
    keel::SmallArray<Value, 4> tmp;
    tmp.resize(cap);
    if (!fn(args.data(), args.size(), nargout, tmp.data(), eng.allocator()))
        return false;
    const keel::usize copyN = nargout < outs.size() ? nargout : outs.size();
    for (keel::usize i = 0u; i < copyN; ++i)
        outs[i] = keel::move(tmp[i]);
    return true;
}

struct CachedArtifactFile {
    keel::String path;
    keel::u64    sizeBytes = 0u;
    keel::i64    mtimeNs   = 0;

    CachedArtifactFile() noexcept = default;
    CachedArtifactFile(keel::String p, keel::u64 sz, keel::i64 mt) noexcept
        : path(keel::move(p)), sizeBytes(sz), mtimeNs(mt)
    {}
    CachedArtifactFile(CachedArtifactFile &&) noexcept = default;
    CachedArtifactFile &operator=(CachedArtifactFile &&) noexcept = default;
};

} // namespace

struct JitSessionImpl {
    JitOptions                                opts;
    keel::String                              resolvedCacheDir;
    mutable keel::Mutex                       mtx;
    JitStats                                  stats;
    keel::HashMap<keel::String, LoadedModule> modulesByKey;
    keel::HashMap<keel::String, DispatchSlot> dispatchSlots;
    bool                                      aotAvailable = false;

    explicit JitSessionImpl(JitOptions o)
        : opts(keel::move(o)),
          resolvedCacheDir(resolveDefaultCacheDir(opts.cacheDir)),
          aotAvailable(aot::available())
    {
        if (opts.enableDiskCache && !resolvedCacheDir.empty())
            keel::discard(keel::fs_create_dirs(resolvedCacheDir));
    }

    bool validateLibraryOnDisk(keel::StringRef libPath, keel::String &outErr)
    {
        auto libRes = keel::DynLib::open(libPath);
        if (libRes.is_err()) {
            outErr = keel::String::from(keel::error_message(libRes.error()));
            return false;
        }
        keel::DynLib lib = keel::move(*libRes);
        auto abiFn = lib.symbol<NumkitPluginAbiVersionFn>("numkit_plugin_abi_version");
        if (!abiFn || abiFn() != NUMKIT_PLUGIN_ABI_VERSION) {
            outErr = keel::String::from("incompatible plugin ABI version");
            return false;
        }
        auto fn = lib.symbol<JitCallFn>("numkit_jit_call");
        if (!fn) {
            outErr = keel::String::from("missing numkit_jit_call symbol");
            return false;
        }
        keel::discard(keel::fs_set_mtime_now(libPath));
        return true;
    }

    bool loadModuleFromDiskLocked(keel::StringRef cacheKey, keel::StringRef libPath,
                                  LoadedModule &outMod, keel::String &outErr)
    {
        if (const LoadedModule *already = modulesByKey.get(cacheKey)) {
            outMod = *already;
            return true;
        }
        auto libRes = keel::DynLib::open(libPath);
        if (libRes.is_err()) {
            outErr = keel::String::from(keel::error_message(libRes.error()));
            return false;
        }
        keel::DynLib lib = keel::move(*libRes);
        auto abiFn = lib.symbol<NumkitPluginAbiVersionFn>("numkit_plugin_abi_version");
        if (!abiFn || abiFn() != NUMKIT_PLUGIN_ABI_VERSION) {
            outErr = keel::String::from("incompatible plugin ABI version");
            return false;
        }
        auto fn = lib.symbol<JitCallFn>("numkit_jit_call");
        if (!fn) {
            outErr = keel::String::from("missing numkit_jit_call symbol");
            return false;
        }
        keel::discard(keel::fs_set_mtime_now(libPath));
        keel::discard(lib.release());
        outMod.cacheKey    = keel::String::from(cacheKey);
        outMod.libraryPath = keel::String::from(libPath);
        outMod.fn          = fn;
        modulesByKey.put(keel::String::from(cacheKey), outMod);
        return true;
    }

    void pruneDiskCache(keel::StringRef protectedPath)
    {
        if (!opts.enableDiskCache || resolvedCacheDir.empty()) return;
        if (opts.maxDiskCacheBytes == 0u && opts.maxDiskCacheFiles == 0u) return;
        if (!keel::fs_is_dir(resolvedCacheDir)) return;

        const keel::StringRef ext = sharedLibExt();
        keel::Array<CachedArtifactFile> files;
        keel::u64 totalBytes = 0u;
        keel::discard(keel::fs_read_dir(resolvedCacheDir, [&](const keel::DirEntry &de) -> bool {
            if (!de.is_file || !isCachedArtifactName(de.name, ext)) return true;
            auto st = keel::fs_stat(de.full_path);
            if (st.is_ok()) {
                totalBytes += st->size;
                files.push_back(CachedArtifactFile(keel::String::from(de.full_path),
                                                   st->size, st->mtime_ns));
            }
            return true;
        }));
        if ((opts.maxDiskCacheFiles == 0u || files.size() <= opts.maxDiskCacheFiles)
            && (opts.maxDiskCacheBytes == 0u || totalBytes <= keel::as<keel::u64>(opts.maxDiskCacheBytes)))
            return;

        keel::sort(files.begin(), files.end(),
                   [](const CachedArtifactFile &a, const CachedArtifactFile &b) noexcept {
                       return a.mtimeNs < b.mtimeNs;
                   });
        keel::usize remaining = files.size();
        for (const auto &f : files) {
            const bool overF = opts.maxDiskCacheFiles > 0u && remaining > opts.maxDiskCacheFiles;
            const bool overB = opts.maxDiskCacheBytes > 0u && totalBytes > keel::as<keel::u64>(opts.maxDiskCacheBytes);
            if (!overF && !overB) break;
            if (!protectedPath.empty() && f.path.as_ref() == protectedPath && remaining > 1u) continue;
            if (keel::fs_remove(f.path).is_ok()) {
                totalBytes = totalBytes >= f.sizeBytes ? totalBytes - f.sizeBytes : 0u;
                --remaining;
            }
        }
    }

    CompiledSpecialization compileOrLoad(keel::StringRef mSource,
                                         keel::StringRef entryName,
                                         keel::ArrayRef<InferredType> paramTypes,
                                         JitCallFn *outFn = nullptr)
    {
        if (!aot::available())
            throw keel::Exception("numkit jit: no external C++ compiler available");

        const keel::String key = computeCacheKey(
            mSource, entryName, paramTypes, opts.enableBridge);
        const keel::String finalLibPath = keel::path_join(
            resolvedCacheDir, keel::format("{}{}", key, sharedLibExt()));

        {
            keel::LockGuard<keel::Mutex> lock(mtx);
            if (const LoadedModule *existing = modulesByKey.get(key)) {
                if (outFn) *outFn = existing->fn;
                ++stats.cacheHits;
                return CompiledSpecialization(key.clone(), existing->libraryPath.clone(), true);
            }
            if (!resolvedCacheDir.empty())
                keel::discard(keel::fs_create_dirs(resolvedCacheDir));
            if (opts.enableDiskCache && keel::fs_is_file(finalLibPath)) {
                keel::String err;
                if (outFn != nullptr) {
                    LoadedModule mod;
                    if (loadModuleFromDiskLocked(key, finalLibPath, mod, err)) {
                        *outFn = mod.fn;
                        ++stats.cacheHits;
                        return CompiledSpecialization(key.clone(), finalLibPath.clone(), true);
                    }
                } else if (validateLibraryOnDisk(finalLibPath, err)) {
                    ++stats.cacheHits;
                    return CompiledSpecialization(key.clone(), finalLibPath.clone(), true);
                }
                keel::discard(keel::fs_remove(finalLibPath));
            }
        }

        ProjectOptions popts;
        popts.entryName = keel::String::from(entryName);
        ProjectGraph pg = buildProjectGraphFromSource(mSource, "<jit>", popts);
        IrModule irMod  = lowerProjectToIr(pg, paramTypes, LowerMode::JitKernel);
        if (irMod.requiresSdk && !opts.enableBridge)
            throw keel::Exception("numkit jit: dynamic construct declined");

        KeelEmitOptions eopts;
        eopts.mode       = LowerMode::JitKernel;
        eopts.exportName = keel::format("__numkit_jit_{}", key.substr(0u, 16u));
        KeelEmitResult em = emitKeelCpp(irMod, eopts);
        const keel::String gdiag = aot::validateGeneratedKeelGuidelines(em.cppSource);
        if (!gdiag.empty())
            throw keel::Exception(keel::format("numkit jit: guideline violation: {}", gdiag).c_str());

        const keel::String tmpLibPath = keel::path_join(
            resolvedCacheDir,
            keel::format("{}.tmp.{}.{}{}", key, keel::monotonic_ns(), nextTempSequence(), sharedLibExt()));
        const aot::CompileResult cr = aot::compileToSharedLibrary(
            em.cppSource, tmpLibPath, aot::defaultPluginCompileOptions(irMod.requiresSdk));
        keel::discard(keel::fs_remove(keel::format("{}.cpp", tmpLibPath)));
        keel::discard(keel::fs_remove(keel::format("{}.obj", tmpLibPath)));
        keel::discard(keel::fs_remove(keel::format("{}.build.bat", tmpLibPath)));
        if (!cr.ok()) {
            keel::discard(keel::fs_remove(tmpLibPath));
            throw keel::Exception(
                keel::format("numkit jit: C++ compilation failed for '{}': {}", entryName, cr.log).c_str());
        }

        keel::String loadTarget = tmpLibPath.clone();
        if (opts.enableDiskCache
            && (keel::fs_rename(tmpLibPath, finalLibPath).is_ok() || keel::fs_is_file(finalLibPath))) {
            keel::discard(keel::fs_remove(tmpLibPath));
            loadTarget = finalLibPath.clone();
        }

        keel::LockGuard<keel::Mutex> lock(mtx);
        keel::String loadErr;
        if (outFn != nullptr) {
            LoadedModule mod;
            if (!loadModuleFromDiskLocked(key, loadTarget, mod, loadErr)) {
                if (!opts.enableDiskCache) keel::discard(keel::fs_remove(loadTarget));
                throw keel::Exception(
                    keel::format("numkit jit: failed loading '{}': {}", loadTarget, loadErr).c_str());
            }
            *outFn = mod.fn;
        } else if (!validateLibraryOnDisk(loadTarget, loadErr)) {
            if (!opts.enableDiskCache) keel::discard(keel::fs_remove(loadTarget));
            throw keel::Exception(
                keel::format("numkit jit: failed validating '{}': {}", loadTarget, loadErr).c_str());
        }
        ++stats.cacheMisses;
        pruneDiskCache(loadTarget);
        return CompiledSpecialization(key.clone(), loadTarget.clone(), false);
    }
};

InferredType inferArgType(const Value &v)
{
    if (!isSupportedDenseConcreteValue(v)) return InferredType::dynamic();
    const ValueType vt = v.type();
    const Dims &d = v.dims();
    if (d.isScalar()) return InferredType::scalar(vt);
    if (d.ndim() <= 2) {
        const keel::usize r = d.rows(), c = d.cols();
        if (r == 0u && c == 0u) return InferredType::concrete(vt, Shape::dims(0u, 0u));
        if (r == 1u && c > 1u) return InferredType::concrete(vt, Shape::rowVector());
        if (c == 1u && r > 1u) return InferredType::concrete(vt, Shape::colVector());
        return InferredType::concrete(vt, Shape::ndShape({0u, 0u}));
    }
    return InferredType::concrete(vt, Shape::ndShape(keel::Array<keel::usize>(keel::as<keel::usize>(d.ndim()), keel::usize{0u})));
}

keel::String computeCacheKey(keel::StringRef mSource, keel::StringRef entryName,
                             keel::ArrayRef<InferredType> paramTypes,
                             bool enableBridge)
{
    keel::crypto::Sha256 sha;
    sha.update(keel::StringRef("numkit-jit-cache-keel-v11|"));
    const keel::String cxxEnv = sys::envGet("NUMKIT_CXX");
    const keel::StringRef cxxId = cxxEnv.empty() ? keel::StringRef(NUMKIT_CODEGEN_AOT_CXX) : cxxEnv.as_ref();
    const keel::String header = keel::format(
        "abi={}|cxx={}|portable={}|bridge={}|entry={}|params=",
        keel::u32{NUMKIT_PLUGIN_ABI_VERSION}, cxxId, sys::envGet("NUMKIT_AOT_PORTABLE"),
        enableBridge ? 1 : 0, entryName);
    sha.update(header.as_ref());
    for (keel::usize i = 0u; i < paramTypes.size(); ++i) {
        if (i > 0u) sha.update(keel::StringRef(","));
        const keel::String ts = paramTypes[i].str();
        sha.update(ts.as_ref());
    }
    sha.update(keel::StringRef("|src="));
    sha.update(mSource);
    return formatHexSha256(sha.finalize());
}

JitSession::JitSession(JitOptions opts) : impl_(keel::make_arc<JitSessionImpl>(keel::move(opts))) {}
JitSession::~JitSession() = default;
JitSession::JitSession(JitSession &&) noexcept = default;
JitSession &JitSession::operator=(JitSession &&) noexcept = default;

const JitOptions &JitSession::options() const noexcept { return impl_->opts; }
const keel::String &JitSession::cacheDir() const noexcept { return impl_->resolvedCacheDir; }
JitStats JitSession::stats() const noexcept { keel::LockGuard<keel::Mutex> lock(impl_->mtx); return impl_->stats; }
void JitSession::resetStats() noexcept { keel::LockGuard<keel::Mutex> lock(impl_->mtx); impl_->stats = JitStats{}; }

keel::usize JitSession::clearDiskCache()
{
    keel::LockGuard<keel::Mutex> lock(impl_->mtx);
    keel::usize removed = 0u;
    if (impl_->resolvedCacheDir.empty() || !keel::fs_is_dir(impl_->resolvedCacheDir)) return 0u;
    const keel::StringRef ext = sharedLibExt();
    keel::Array<keel::String> toRemove;
    keel::discard(keel::fs_read_dir(impl_->resolvedCacheDir, [&](const keel::DirEntry &de) -> bool {
        if (de.is_file && isCachedArtifactName(de.name, ext))
            toRemove.push_back(keel::String::from(de.full_path));
        return true;
    }));
    for (const auto &p : toRemove) if (keel::fs_remove(p).is_ok()) ++removed;
    return removed;
}

CompiledSpecialization JitSession::compilePluginCached(keel::StringRef mSource,
                                                       keel::StringRef entryName,
                                                       keel::ArrayRef<InferredType> paramTypes)
{
    return impl_->compileOrLoad(mSource, entryName, paramTypes, nullptr);
}

CompiledSpecialization JitSession::registerCompiledFunction(
    Engine &engine, keel::StringRef mSource, keel::StringRef entryName,
    keel::ArrayRef<InferredType> paramTypes, keel::StringRef registerAs)
{
    JitCallFn fn = nullptr;
    CompiledSpecialization cs = impl_->compileOrLoad(mSource, entryName, paramTypes, &fn);
    const keel::StringRef regName = registerAs.empty() ? entryName : registerAs;
    keel::Arc<JitSessionImpl> keepAlive = impl_;
    engine.registerDynamicFunction(
        regName,
        [keepAlive, fn](keel::ArrayRef<Value> args, keel::usize nargout,
                        keel::MutArrayRef<Value> outs, CallContext &ctx) {
            {
                keel::LockGuard<keel::Mutex> lock(keepAlive->mtx);
                ++keepAlive->stats.nativeCalls;
            }
            if (!invokeJitFn(fn, coreEngine(ctx), args, nargout, outs))
                throw keel::Exception("numkit jit: native kernel invocation failed");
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
            keel::usize maxNumel = 0u;
            for (const Value &a : args) {
                if (!state->opts.enableBridge && !isSupportedDenseConcreteValue(a)) {
                    keel::LockGuard<keel::Mutex> lock(state->mtx);
                    ++state->stats.vmFallbackCalls;
                    return false;
                }
                if (a.numel() > maxNumel) maxNumel = a.numel();
            }

            const keel::u64 srcFp = sourceFp != 0u ? sourceFp : keel::fnv1a64_chars(sourceText.data(), sourceText.size());
            char keyBuf[256];
            keel::String heapKey;
            keel::StringRef slotKeyRef;
            if (18u + funcName.size() + args.size() * 24u <= sizeof(keyBuf)) {
                keel::usize pos = writeHexU64Buf(keyBuf, srcFp);
                keyBuf[pos++] = '|';
                for (keel::usize i = 0u; i < funcName.size(); ++i) keyBuf[pos++] = funcName[i];
                keyBuf[pos++] = '|';
                for (keel::usize i = 0u; i < args.size(); ++i) {
                    if (i > 0u) keyBuf[pos++] = ',';
                    pos += writeArgSigBuf(keyBuf + pos, args[i]);
                }
                slotKeyRef = keel::StringRef(keyBuf, pos);
            } else {
                heapKey = buildSlowSlotKey(srcFp, funcName, args);
                slotKeyRef = heapKey.as_ref();
            }

            JitCallFn fastFn = nullptr;
            bool shouldCompile = false;
            keel::StringRef entryName = extractLeafFunctionName(funcName);
            keel::SmallArray<InferredType, 8> paramTypes;
            {
                keel::LockGuard<keel::Mutex> lock(state->mtx);
                DispatchSlot *slot = state->dispatchSlots.get(slotKeyRef);
                if (slot && slot->nativeFn != nullptr) {
                    fastFn = slot->nativeFn;
                    ++state->stats.nativeCalls;
                } else if (slot && slot->uncompilable) {
                    ++state->stats.vmFallbackCalls;
                    return false;
                } else {
                    if (!slot) {
                        slot = &state->dispatchSlots.try_insert(
                            keel::String::from(slotKeyRef), DispatchSlot{}).value[0];
                    }
                    ++slot->callCount;
                    paramTypes.reserve(args.size());
                    for (const Value &a : args) paramTypes.push_back(inferArgType(a));
                    if (slot->cacheKey.empty())
                        slot->cacheKey = computeCacheKey(sourceText, entryName, paramTypes.as_ref(),
                                                         state->opts.enableBridge);
                    if (const LoadedModule *inMem = state->modulesByKey.get(slot->cacheKey)) {
                        slot->nativeFn = inMem->fn;
                        fastFn = inMem->fn;
                        ++state->stats.cacheHits;
                        ++state->stats.nativeCalls;
                    } else if (!slot->diskChecked && state->opts.enableDiskCache && !state->resolvedCacheDir.empty()) {
                        slot->diskChecked = true;
                        const keel::String diskLib = keel::path_join(
                            state->resolvedCacheDir, keel::format("{}{}", slot->cacheKey, sharedLibExt()));
                        if (keel::fs_is_file(diskLib)) {
                            LoadedModule mod;
                            keel::String err;
                            if (state->loadModuleFromDiskLocked(slot->cacheKey, diskLib, mod, err)) {
                                slot->nativeFn = mod.fn;
                                fastFn = mod.fn;
                                ++state->stats.cacheHits;
                                ++state->stats.nativeCalls;
                            } else {
                                keel::discard(keel::fs_remove(diskLib));
                            }
                        }
                    }
                    if (!fastFn) {
                        const bool eager = state->opts.largeArrayElemThreshold > 0u
                                           && maxNumel >= state->opts.largeArrayElemThreshold;
                        if (!eager && slot->callCount < state->opts.hotThreshold) {
                            ++state->stats.vmFallbackCalls;
                            return false;
                        }
                        shouldCompile = true;
                    }
                }
            }

            if (fastFn) return invokeJitFn(fastFn, eng, args, nargout, outs);
            if (!shouldCompile) return false;

            JitCallFn compiledFn = nullptr;
            bool okCompile = false;
            try {
                keel::discard(state->compileOrLoad(sourceText, entryName, paramTypes.as_ref(), &compiledFn));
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
            return invokeJitFn(compiledFn, eng, args, nargout, outs);
        });
}

void JitSession::detachFromEngine(Engine &engine)
{
    engine.setTieredJitFastHook({});
    engine.setTieredJitHook({});
}

} // namespace numkit::codegen::jit
