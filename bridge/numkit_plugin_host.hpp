// bridge/numkit_plugin_host.hpp
//
// Internal C++ host interface over numkit_codegen_rt.cpp for Tiered Native JIT
// (`src/jit.cpp`). Intentionally omits `numkit_plugin.h` / `numkit_codegen_rt.h`
// from this header so `src/*.cpp` stays 100% pure Keel types under KeelGuidelines.
#pragma once

#include <keel/core.h>
#include <keel/dynlib.h>
#include <keel/function.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/engine/engine.hpp>
#include <numkit/value/value.hpp>

namespace numkit::codegen::rt_host {

// Opaque handle representing a compiled plugin's `numkit_fn` C entry point.
using PluginFnPtr = void *;

// Current NUMKIT_PLUGIN_ABI_VERSION built into the host runtime.
keel::i32 pluginAbiVersion() noexcept;

// Load a compiled plugin shared library at `path`, verify its ABI version, and
// invoke `numkit_plugin_register` against a process-lifetime `numkit_host_api`
// table while routing every `host->register_fn(name, fn)` call into `onRegister`
// instead of mutating the global standalone `StandardEngine`.
bool loadPluginIsolated(
    keel::StringRef path,
    keel::DynLib &outLib,
    keel::Function<bool(keel::StringRef, PluginFnPtr)> onRegister,
    keel::String &outError);

// Invoke a compiled plugin function (`PluginFnPtr`) against a live `Engine`
// with zero-allocation borrowed input `Value*` pointers, active-engine allocator
// routing, and zero-copy move-out output transfer. Throws `numkit::Error` if
// the plugin reports a non-zero `numkit_error`.
void invokePluginFnOnEngine(
    numkit::Engine &engine,
    PluginFnPtr fn,
    keel::ArrayRef<numkit::Value> args,
    keel::usize nargout,
    keel::MutArrayRef<numkit::Value> outs);

} // namespace numkit::codegen::rt_host
