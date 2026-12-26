#pragma once
// numkit/codegen/driver.hpp
//
// Unified pure-keel codegen driver:
//   ProjectGraph -> Typed Lowering IR -> Pure-keel C++20 Emitter -> AOT/Plugin/CLI.

#include <numkit/codegen/aot.hpp>
#include <numkit/codegen/ir.hpp>
#include <numkit/codegen/keel_emitter.hpp>
#include <numkit/codegen/project_graph.hpp>
#include <numkit/codegen/type_lattice.hpp>

#include <keel/array.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/string.h>

namespace numkit::codegen::driver {

struct BuildOptions {
    LowerMode                 mode = LowerMode::SdkExecutable;
    aot::TargetArch           targetArch = aot::TargetArch::Host;
    keel::String              entryName;
    keel::String              exportName;
    keel::String              pluginNamespace;
    keel::Array<keel::String> searchPaths;
    keel::Array<InferredType> paramTypes;
    bool                      recursiveSearch       = true;
    bool                      emitMain              = true;
    bool                      enforceKeelGuidelines = true;

    BuildOptions() noexcept = default;
    BuildOptions(const BuildOptions &o)
        : mode(o.mode), targetArch(o.targetArch), entryName(o.entryName.clone()),
          exportName(o.exportName.clone()),
          pluginNamespace(o.pluginNamespace.clone()),
          searchPaths(o.searchPaths.clone()),
          paramTypes(o.paramTypes.clone()),
          recursiveSearch(o.recursiveSearch),
          emitMain(o.emitMain),
          enforceKeelGuidelines(o.enforceKeelGuidelines)
    {}
    BuildOptions &operator=(const BuildOptions &o)
    {
        if (this != &o) {
            mode                  = o.mode;
            targetArch            = o.targetArch;
            entryName             = o.entryName.clone();
            exportName            = o.exportName.clone();
            pluginNamespace       = o.pluginNamespace.clone();
            searchPaths           = o.searchPaths.clone();
            paramTypes            = o.paramTypes.clone();
            recursiveSearch       = o.recursiveSearch;
            emitMain              = o.emitMain;
            enforceKeelGuidelines = o.enforceKeelGuidelines;
        }
        return *this;
    }
    BuildOptions(BuildOptions &&) noexcept = default;
    BuildOptions &operator=(BuildOptions &&) noexcept = default;
    ~BuildOptions() noexcept = default;
};

[[nodiscard]] keel::Array<InferredType> parseTypeSpec(keel::StringRef spec);

[[nodiscard]] KeelEmitResult transpileFile(keel::StringRef filePath,
                                           const BuildOptions &opts = {});

[[nodiscard]] KeelEmitResult transpileSource(keel::StringRef source,
                                             const BuildOptions &opts = {},
                                             keel::StringRef virtualName = "<source>");

[[nodiscard]] aot::CompileResult compileFileToExecutable(keel::StringRef filePath,
                                                         keel::StringRef outExePath,
                                                         const BuildOptions &opts = {});

[[nodiscard]] aot::CompileResult compileFileToPlugin(keel::StringRef filePath,
                                                     keel::StringRef outLibPath,
                                                     const BuildOptions &opts = {});

keel::i32 runCodegenCli(keel::StringRef progName,
                        keel::ArrayRef<keel::StringRef> args,
                        bool defaultBuild = false);

} // namespace numkit::codegen::driver
