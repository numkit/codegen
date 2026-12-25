// codegen/src/rt_sdk.cpp — thread-safe per-instance SdkSession (local Engine).

#include <numkit/codegen/jit.hpp>
#include <numkit/codegen/rt_sdk.hpp>

#include <numkit/bundle/standard_library.hpp>
#include <numkit/engine/engine.hpp>
#include <numkit/engine/plugin_loader.hpp>
#include <numkit/sys/env.hpp>
#include <numkit/value/cell_ops.hpp>

#include <keel/exception.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/sync.h>

namespace numkit::codegen::rt {

namespace {

void addPluginSearchPaths(PluginLoader &loader)
{
    auto tryAdd = [&](keel::StringRef dir) {
        if (!dir.empty() && keel::fs_is_dir(dir))
            loader.addSearchPath(dir);
    };

    const keel::String envMod = sys::envGet("NUMKIT_MODULES_PATH");
    if (!envMod.empty()) {
        keel::usize start = 0u;
#ifdef _WIN32
        const char sep = ';';
#else
        const char sep = ':';
#endif
        while (start <= envMod.size()) {
            keel::usize next = keel::kInvalidIndex;
            for (keel::usize i = start; i < envMod.size(); ++i) {
                if (envMod[i] == sep) { next = i; break; }
            }
            const keel::StringRef part = envMod.as_ref().substr(
                start, next == keel::kInvalidIndex ? keel::kInvalidIndex : next - start);
            tryAdd(part);
            if (next == keel::kInvalidIndex) break;
            start = next + 1u;
        }
    }

    const keel::String envPrefix = sys::envGet("NUMKIT_PREFIX");
    if (!envPrefix.empty())
        tryAdd(keel::path_join(envPrefix, "modules"));

    if (auto exeDir = keel::fs_exe_dir(); exeDir.is_ok() && !exeDir->empty()) {
        tryAdd(keel::path_join(*exeDir, "modules"));
        tryAdd(keel::path_normalize(keel::path_join(*exeDir, "..", "modules")));
    }

    if (auto home = keel::fs_home_dir(); home.is_ok() && !home->empty())
        tryAdd(keel::path_join(*home, ".numkit", "modules"));
}

} // namespace

struct SdkSession::Impl {
    keel::UniquePtr<Engine>          engine;
    keel::UniquePtr<jit::JitSession> jitSession;
    keel::Mutex                      mu;

    Impl() : engine(numkit::makeStandardEngine())
    {
        addPluginSearchPaths(engine->pluginLoader());
        if (sys::envGet("NUMKIT_JIT") == "1") {
            jit::JitOptions opts;
            opts.hotThreshold = 2u;
            opts.enableBridge = true;
            jitSession = keel::make_unique<jit::JitSession>(keel::move(opts));
            jitSession->attachToEngine(*engine);
        }
    }
};

SdkSession::SdkSession() : impl_(keel::make_unique<Impl>()) {}
SdkSession::~SdkSession() = default;
SdkSession::SdkSession(SdkSession &&) noexcept = default;
SdkSession &SdkSession::operator=(SdkSession &&) noexcept = default;

Engine &SdkSession::engine() noexcept { return *impl_->engine; }
const Engine &SdkSession::engine() const noexcept { return *impl_->engine; }

void SdkSession::setCommandArgs(keel::ArrayRef<keel::StringRef> args)
{
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    Value cell = cells::create(1u, args.size());
    for (keel::usize i = 0u; i < args.size(); ++i)
        cells::atMut(cell, i) = Value::fromString(args[i]);
    impl_->engine->setVariable("argv", keel::move(cell));
}

void SdkSession::setScriptOrigin(keel::StringRef filePath)
{
    if (filePath.empty() || filePath == "<source>") return;
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    auto absRes = keel::fs_absolute(filePath);
    const keel::String full = absRes.is_ok() ? keel::move(*absRes) : keel::String::from(filePath);
    const keel::StringRef dir = keel::path_dirname(full);
    impl_->engine->pushScriptOrigin("", dir, full);
    if (!dir.empty() && keel::fs_is_dir(dir))
        impl_->engine->addPath(dir);
}

void SdkSession::addSearchPath(keel::StringRef dir)
{
    if (dir.empty() || !keel::fs_is_dir(dir)) return;
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    impl_->engine->addPath(dir);
}

void SdkSession::enableJit(keel::usize hotThreshold, bool enableBridge)
{
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    jit::JitOptions opts;
    opts.hotThreshold = hotThreshold;
    opts.enableBridge = enableBridge;
    impl_->jitSession = keel::make_unique<jit::JitSession>(keel::move(opts));
    impl_->jitSession->attachToEngine(*impl_->engine);
}

void SdkSession::registerEmbeddedM(keel::StringRef src)
{
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    impl_->engine->registerBuiltinMSource(src);
}

void SdkSession::registerEmbeddedClass(keel::StringRef src)
{
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    impl_->engine->registerBuiltinClassSource(src);
}

void SdkSession::setVar(keel::StringRef name, const Value &val)
{
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    impl_->engine->setVariable(name, val);
}

Value SdkSession::getVar(keel::StringRef name) const
{
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    const Value *p = impl_->engine->getVariable(name);
    return p ? *p : Value::Empty;
}

Value SdkSession::call(keel::StringRef name, keel::ArrayRef<Value> args)
{
    keel::Array<Value> outs = callMulti(name, args, 1u);
    return outs.empty() ? Value::Empty : keel::move(outs[0u]);
}

void SdkSession::callVoid(keel::StringRef name, keel::ArrayRef<Value> args)
{
    keel::discard(callMulti(name, args, 0u));
}

keel::Array<Value> SdkSession::callMulti(keel::StringRef name, keel::ArrayRef<Value> args,
                                         keel::usize nargout)
{
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    Engine &eng = *impl_->engine;
    const ExternalFunc *ext = eng.findExternal(name, nullptr);
    if (!ext) {
        eng.pluginLoader().tryAutoLoadForFunction(name);
        ext = eng.findExternal(name, nullptr);
    }
    if (!ext) {
        keel::String argList;
        for (keel::usize i = 0u; i < args.size(); ++i) {
            const keel::String aname = keel::format("__numkit_sdk_a{}", i);
            eng.setVariable(aname, args[i]);
            if (i > 0u) argList.append(", ");
            argList.append(aname.as_ref());
        }
        keel::String stmt;
        if (nargout == 0u) {
            stmt = keel::format("{}({});", name, argList);
        } else if (nargout == 1u) {
            stmt = keel::format("__numkit_sdk_o0 = {}({});", name, argList);
        } else {
            keel::String outList;
            for (keel::usize i = 0u; i < nargout; ++i) {
                if (i > 0u) outList.append(", ");
                keel::format_into(outList, "__numkit_sdk_o{}", i);
            }
            stmt = keel::format("[{}] = {}({});", outList, name, argList);
        }
        const auto ev = eng.evalSafe(stmt);
        for (keel::usize i = 0u; i < args.size(); ++i)
            keel::discard(eng.removeVariable(keel::format("__numkit_sdk_a{}", i)));
        if (!ev.ok) {
            for (keel::usize i = 0u; i < nargout; ++i)
                keel::discard(eng.removeVariable(keel::format("__numkit_sdk_o{}", i)));
            throw keel::Exception(ev.errorMessage.c_str());
        }
        if (nargout == 0u) return {};
        keel::Array<Value> outs;
        outs.reserve(nargout);
        for (keel::usize i = 0u; i < nargout; ++i) {
            const keel::String oname = keel::format("__numkit_sdk_o{}", i);
            const Value *vp = eng.getVariable(oname);
            outs.push_back(vp ? *vp : Value::Empty);
            keel::discard(eng.removeVariable(oname));
        }
        return outs;
    }

    CallContext ctx;
    ctx.engine = &eng;
    ctx.env    = &eng.workspaceEnv();

    keel::Array<Value> outs;
    outs.resize(nargout > 0u ? nargout : 1u);
    (*ext)(args, nargout, outs.as_mut_ref(), ctx);
    if (nargout == 0u) return {};
    outs.resize(nargout);
    return outs;
}

Value SdkSession::getField(const Value &target, keel::StringRef name)
{
    if (!target.isObject())
        return rt::getField(target, name);
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    Engine &eng = *impl_->engine;
    eng.setVariable("__numkit_sdk_obj", target);
    const auto ev = eng.evalSafe(keel::format("__numkit_sdk_o0 = __numkit_sdk_obj.{};", name));
    keel::discard(eng.removeVariable("__numkit_sdk_obj"));
    if (!ev.ok) {
        keel::discard(eng.removeVariable("__numkit_sdk_o0"));
        throw keel::Exception(ev.errorMessage.c_str());
    }
    const Value *vp = eng.getVariable("__numkit_sdk_o0");
    Value out = vp ? *vp : Value::Empty;
    keel::discard(eng.removeVariable("__numkit_sdk_o0"));
    return out;
}

void SdkSession::setField(Value &target, keel::StringRef name, const Value &val)
{
    if (!target.isObject()) {
        rt::setField(target, name, val);
        return;
    }
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    Engine &eng = *impl_->engine;
    eng.setVariable("__numkit_sdk_obj", target);
    eng.setVariable("__numkit_sdk_val", val);
    const auto ev = eng.evalSafe(keel::format("__numkit_sdk_obj.{} = __numkit_sdk_val;", name));
    const Value *up = eng.getVariable("__numkit_sdk_obj");
    if (ev.ok && up) target = *up;
    keel::discard(eng.removeVariable("__numkit_sdk_obj"));
    keel::discard(eng.removeVariable("__numkit_sdk_val"));
    if (!ev.ok)
        throw keel::Exception(ev.errorMessage.c_str());
}

Value SdkSession::fieldCallOrIndex(const Value &target, keel::StringRef name,
                                   keel::ArrayRef<Value> args, bool voidCall)
{
    if (!target.isObject()) {
        const Value fv = rt::getField(target, name);
        return indexOrCall(fv, args);
    }
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    Engine &eng = *impl_->engine;
    eng.setVariable("__numkit_sdk_obj", target);
    keel::String argList;
    for (keel::usize i = 0u; i < args.size(); ++i) {
        const keel::String aname = keel::format("__numkit_sdk_a{}", i);
        eng.setVariable(aname, args[i]);
        if (i > 0u) argList.append(", ");
        argList.append(aname.as_ref());
    }
    const keel::String stmt = voidCall
                                  ? keel::format("__numkit_sdk_obj.{}({});", name, argList)
                                  : keel::format("__numkit_sdk_o0 = __numkit_sdk_obj.{}({});", name, argList);
    const auto ev = eng.evalSafe(stmt);
    keel::discard(eng.removeVariable("__numkit_sdk_obj"));
    for (keel::usize i = 0u; i < args.size(); ++i)
        keel::discard(eng.removeVariable(keel::format("__numkit_sdk_a{}", i)));
    if (!ev.ok) {
        keel::discard(eng.removeVariable("__numkit_sdk_o0"));
        throw keel::Exception(ev.errorMessage.c_str());
    }
    if (voidCall) return Value::Empty;
    const Value *vp = eng.getVariable("__numkit_sdk_o0");
    Value out = vp ? *vp : Value::Empty;
    keel::discard(eng.removeVariable("__numkit_sdk_o0"));
    return out;
}

Value SdkSession::indexOrCall(const Value &target, keel::ArrayRef<Value> subs)
{
    if (target.isFuncHandle()) {
        keel::LockGuard<keel::Mutex> lock(impl_->mu);
        return impl_->engine->callFunctionHandle(target, subs, &impl_->engine->workspaceEnv());
    }
    return rt::indexGet(target, subs);
}

Value SdkSession::eval(keel::StringRef code)
{
    keel::LockGuard<keel::Mutex> lock(impl_->mu);
    return impl_->engine->eval(code, /*suppressTopLevelDisplay=*/true);
}

} // namespace numkit::codegen::rt
