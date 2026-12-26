#pragma once
// codegen/src/nk/nk_aot.hpp — Entry point for .nk AOT C++20 transpilation.

#include <keel/core.h>
#include <keel/string.h>
#include <numkit/codegen/ir.hpp>
#include <numkit/codegen/keel_emitter.hpp>

namespace numkit::codegen::nk {

struct NkAotOptions {
    LowerMode mode = LowerMode::PureKeel;
    keel::String exportName;
    keel::String pluginNamespace;
    keel::Array<keel::String> searchPaths;
    keel::Array<keel::String> ffiManifestLibs;
    bool emitMain = true;
    bool enforceKeelGuidelines = true;

    NkAotOptions() noexcept = default;
    NkAotOptions(const NkAotOptions &o)
        : mode(o.mode), exportName(o.exportName.clone()),
          pluginNamespace(o.pluginNamespace.clone()),
          searchPaths(o.searchPaths.clone()),
          ffiManifestLibs(o.ffiManifestLibs.clone()),
          emitMain(o.emitMain),
          enforceKeelGuidelines(o.enforceKeelGuidelines) {}
    NkAotOptions &operator=(const NkAotOptions &o) {
        if (this != &o) {
            mode = o.mode;
            exportName = o.exportName.clone();
            pluginNamespace = o.pluginNamespace.clone();
            searchPaths = o.searchPaths.clone();
            ffiManifestLibs = o.ffiManifestLibs.clone();
            emitMain = o.emitMain;
            enforceKeelGuidelines = o.enforceKeelGuidelines;
        }
        return *this;
    }
    NkAotOptions(NkAotOptions &&) noexcept = default;
    NkAotOptions &operator=(NkAotOptions &&) noexcept = default;
    ~NkAotOptions() noexcept = default;
};

struct NkAotResult {
    keel::String cppSource;
    keel::String entryCppName;
    keel::String exportName;
    bool requiresSdk = false;
    bool requiresUi = false;
    bool usesJson = false;
    bool usesBin = false;
    bool usesDsp = false;
    bool usesTask = false;
    bool usesFfi = false;
    keel::Array<keel::String> ffiLinkLibs;
};

[[nodiscard]] bool isNkPath(keel::StringRef path) noexcept;

[[nodiscard]] NkAotResult transpileNkFile(keel::StringRef filePath,
                                          const NkAotOptions &opts = {});

[[nodiscard]] NkAotResult transpileNkSource(keel::StringRef source,
                                            const NkAotOptions &opts = {},
                                            keel::StringRef virtualPath = "<main>.nk");

} // namespace numkit::codegen::nk
