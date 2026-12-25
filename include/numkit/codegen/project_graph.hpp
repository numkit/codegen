#pragma once
// numkit/codegen/project_graph.hpp
//
// Multi-file project discovery and call-graph loader for the codegen pipeline.
// Discovers helper .m files and classdef files along search paths, parses all
// reachable units, and registers user functions and classes for interprocedural
// type inference.

#include <numkit/codegen/classinfo.hpp>
#include <numkit/codegen/monomorphize.hpp>
#include <numkit/codegen/transfer.hpp>

#include <numkit/engine/m_ast.hpp>

#include <keel/array.h>
#include <keel/core.h>
#include <keel/hash_set.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

namespace numkit::codegen {

enum class EntryKind : keel::u8 {
    Function,
    Script,
};

struct ProjectOptions {
    keel::Array<keel::String> searchPaths;
    keel::String              entryName;
    bool                      recursive = true;
    keel::usize               maxFiles  = 512u;

    ProjectOptions() noexcept = default;
    ProjectOptions(const ProjectOptions &o)
        : searchPaths(o.searchPaths.clone()), entryName(o.entryName.clone()),
          recursive(o.recursive), maxFiles(o.maxFiles)
    {}
    ProjectOptions &operator=(const ProjectOptions &o)
    {
        if (this != &o) {
            searchPaths = o.searchPaths.clone();
            entryName   = o.entryName.clone();
            recursive   = o.recursive;
            maxFiles    = o.maxFiles;
        }
        return *this;
    }
    ProjectOptions(ProjectOptions &&) noexcept = default;
    ProjectOptions &operator=(ProjectOptions &&) noexcept = default;
    ~ProjectOptions() noexcept = default;
};

struct ParsedUnit {
    keel::String             path;
    keel::String             source;
    keel::UniquePtr<ASTNode> root;
    bool                     isEntry = false;

    ParsedUnit() noexcept = default;
    ParsedUnit(ParsedUnit &&) noexcept = default;
    ParsedUnit &operator=(ParsedUnit &&) noexcept = default;
    ~ParsedUnit() noexcept = default;
};

class ProjectGraph {
public:
    ProjectGraph() noexcept = default;
    ProjectGraph(ProjectGraph &&) noexcept = default;
    ProjectGraph &operator=(ProjectGraph &&) noexcept = default;
    ~ProjectGraph() noexcept = default;

    keel::Array<ParsedUnit>     units;
    EntryKind                   entryKind = EntryKind::Script;
    keel::String                entryName;
    const ASTNode              *entryNode = nullptr;
    ASTNode                     syntheticScriptFn;

    TransferRegistry            registry;
    FunctionTable               functions;
    ClassRegistry               classes;
    keel::HashSet<keel::String> dynamicClassNames;
    keel::Array<keel::String>   unresolvedCalls;
    keel::Array<keel::String>   diagnostics;

    [[nodiscard]] const ASTNode *findFunction(keel::StringRef name) const
    {
        return functions.find(name);
    }
    [[nodiscard]] bool isDynamicClass(keel::StringRef name) const
    {
        return dynamicClassNames.contains(name);
    }
    [[nodiscard]] const ParsedUnit *entryUnit() const noexcept
    {
        for (const auto &u : units)
            if (u.isEntry) return &u;
        return nullptr;
    }
    [[nodiscard]] keel::String findFunctionUnitPath(const ASTNode *fnDef) const;
};

// Build a ProjectGraph rooted at an entry .m file on disk. Recursively scans
// the entry file's directory and `opts.searchPaths` for referenced helper
// functions and classdef files.
ProjectGraph buildProjectGraphFromFile(keel::StringRef entryFilePath,
                                       const ProjectOptions &opts = {});

// Build a ProjectGraph from an in-memory source string, optionally resolving
// external helper files from `opts.searchPaths`.
ProjectGraph buildProjectGraphFromSource(keel::StringRef source,
                                         keel::StringRef virtualName = "<source>",
                                         const ProjectOptions &opts = {});

} // namespace numkit::codegen
