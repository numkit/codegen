// codegen/src/project_graph.cpp — see numkit/codegen/project_graph.hpp.

#include <numkit/codegen/project_graph.hpp>

#include <numkit/engine/m_lexer.hpp>
#include <numkit/engine/m_parser.hpp>

#include <keel/exception.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>

namespace numkit::codegen {

namespace {

bool isMFile(keel::StringRef name) noexcept
{
    return name.size() > 2u && name[name.size() - 2u] == '.'
           && (name[name.size() - 1u] == 'm' || name[name.size() - 1u] == 'M');
}

keel::String stripExtension(keel::StringRef fileName)
{
    if (isMFile(fileName))
        return keel::String::from(fileName.substr(0u, fileName.size() - 2u));
    return keel::String::from(fileName);
}

void indexSearchDirectory(keel::StringRef dir, bool recursive,
                          keel::usize maxFiles,
                          keel::HashMap<keel::String, keel::String> &fileIndex)
{
    if (dir.empty() || !keel::fs_is_dir(dir)) return;
    auto visit = [&](const keel::DirEntry &entry) -> bool {
        if (fileIndex.size() >= maxFiles) return false;
        if (!entry.is_file || !isMFile(entry.name)) return true;
        const keel::String stem = stripExtension(entry.name);
        if (!fileIndex.contains(stem))
            fileIndex.put(stem.clone(), keel::String::from(entry.full_path));
        return true;
    };
    if (recursive) {
        keel::discard(keel::fs_walk_dir(dir, visit));
    } else {
        keel::discard(keel::fs_read_dir(dir, visit));
    }
}

void collectReferencedSymbols(const ASTNode &node, keel::Array<keel::String> &out,
                              keel::HashSet<keel::String> &seen)
{
    auto record = [&](keel::StringRef name) {
        if (name.empty() || seen.contains(name)) return;
        seen.insert(keel::String::from(name));
        out.push_back(keel::String::from(name));
    };

    if (node.type == NodeType::CALL && !node.children.empty() && node.children[0]) {
        const ASTNode &callee = *node.children[0];
        if (callee.type == NodeType::IDENTIFIER)
            record(callee.strValue);
    } else if (node.type == NodeType::COMMAND_CALL && !node.strValue.empty()) {
        record(node.strValue);
    } else if (node.type == NodeType::ANON_FUNC && !node.strValue.empty()) {
        record(node.strValue);
    }

    for (const auto &c : node.children)
        if (c) collectReferencedSymbols(*c, out, seen);
    for (const auto &br : node.branches) {
        if (br.cond) collectReferencedSymbols(*br.cond, out, seen);
        if (br.body) collectReferencedSymbols(*br.body, out, seen);
    }
    if (node.elseBranch)
        collectReferencedSymbols(*node.elseBranch, out, seen);
}

void collectClassesPermissive(const ASTNode &node, ProjectGraph &pg)
{
    if (node.type == NodeType::CLASSDEF_DEF) {
        const keel::String refusal = classRefusalReason(node);
        if (!refusal.empty()) {
            pg.dynamicClassNames.insert(node.strValue.clone());
            pg.diagnostics.push_back(
                keel::format("class '{}' routed to dynamic mode: {}", node.strValue, refusal));
            return;
        }
        try {
            pg.classes.add(buildClassInfo(node, keel::as<keel::i32>(pg.classes.size()),
                                          pg.registry));
        } catch (const keel::Exception &ex) {
            pg.dynamicClassNames.insert(node.strValue.clone());
            pg.diagnostics.push_back(
                keel::format("class '{}' routed to dynamic mode: {}", node.strValue, ex.what()));
        }
        return;
    }
    for (const auto &c : node.children)
        if (c) collectClassesPermissive(*c, pg);
}

ParsedUnit parseUnit(keel::StringRef path, keel::StringRef source, bool isEntry)
{
    ParsedUnit u;
    u.path    = keel::String::from(path);
    u.source  = keel::String::from(source);
    u.isEntry = isEntry;
    Lexer  lex(u.source.as_ref());
    Parser parser(lex.tokenize());
    u.root = parser.parse();
    if (!u.root)
        throw keel::Exception(keel::format("project graph: failed to parse '{}'", path).c_str());
    return u;
}

void populateEntry(ProjectGraph &pg, const ProjectOptions &opts)
{
    if (pg.units.empty() || !pg.units[0u].root)
        throw keel::Exception("project graph: missing entry unit");
    ParsedUnit &entry = pg.units[0u];

    if (!opts.entryName.empty()) {
        if (const ASTNode *fn = pg.functions.find(opts.entryName)) {
            pg.entryKind = EntryKind::Function;
            pg.entryName = opts.entryName.clone();
            pg.entryNode = fn;
            return;
        }
        throw keel::Exception(
            keel::format("project graph: entry function '{}' not found", opts.entryName).c_str());
    }

    // Collect top-level executable statements (if any) into a synthetic script function.
    bool hasTopLevelStmt = false;
    const ASTNode *firstFunc = nullptr;
    if (entry.root->type == NodeType::BLOCK) {
        for (const auto &c : entry.root->children) {
            if (!c) continue;
            if (c->type == NodeType::FUNCTION_DEF) {
                if (!firstFunc) firstFunc = c.get();
            } else if (c->type != NodeType::CLASSDEF_DEF) {
                hasTopLevelStmt = true;
            }
        }
    }

    if (hasTopLevelStmt) {
        pg.entryKind = EntryKind::Script;
        pg.entryName = stripExtension(keel::path_basename(entry.path));
        if (pg.entryName.empty() || pg.entryName == "<source>")
            pg.entryName = keel::String::from("numkit_script_main");
        auto body = keel::make_unique<ASTNode>();
        body->type = NodeType::BLOCK;
        for (auto &c : entry.root->children) {
            if (c && c->type != NodeType::FUNCTION_DEF && c->type != NodeType::CLASSDEF_DEF)
                body->children.push_back(keel::move(c));
        }
        pg.syntheticScriptFn.type     = NodeType::FUNCTION_DEF;
        pg.syntheticScriptFn.strValue = pg.entryName.clone();
        pg.syntheticScriptFn.children.push_back(keel::move(body));
        pg.entryNode = &pg.syntheticScriptFn;
    } else if (firstFunc) {
        pg.entryKind = EntryKind::Function;
        pg.entryName = firstFunc->strValue.clone();
        pg.entryNode = firstFunc;
    } else {
        pg.entryKind = EntryKind::Script;
        pg.entryName = keel::String::from("numkit_script_main");
        auto body = keel::make_unique<ASTNode>();
        body->type = NodeType::BLOCK;
        pg.syntheticScriptFn.type     = NodeType::FUNCTION_DEF;
        pg.syntheticScriptFn.strValue = pg.entryName.clone();
        pg.syntheticScriptFn.children.push_back(keel::move(body));
        pg.entryNode = &pg.syntheticScriptFn;
    }
}

ProjectGraph buildProjectGraphImpl(keel::StringRef entryPath,
                                   keel::StringRef entrySource,
                                   const ProjectOptions &opts)
{
    ProjectGraph pg;
    registerStandardTransfers(pg.registry);

    // Build file index from search paths (plus entry directory when on disk).
    keel::HashMap<keel::String, keel::String> fileIndex;
    for (const auto &sp : opts.searchPaths)
        indexSearchDirectory(sp, opts.recursive, opts.maxFiles, fileIndex);

    keel::HashSet<keel::String> loadedPaths;
    const keel::String normEntry = keel::path_normalize(entryPath);
    loadedPaths.insert(normEntry.clone());

    pg.units.push_back(parseUnit(entryPath, entrySource, /*isEntry=*/true));

    // Seed symbol queue with calls found in the entry unit.
    keel::Array<keel::String>   worklist;
    keel::HashSet<keel::String> seenSyms;
    collectReferencedSymbols(*pg.units[0u].root, worklist, seenSyms);

    // Collect local definitions from the entry unit so we don't re-load it.
    collectFunctions(*pg.units[0u].root, pg.functions);

    keel::usize cursor = 0u;
    while (cursor < worklist.size() && pg.units.size() < opts.maxFiles) {
        const keel::String sym = worklist[cursor++].clone();
        if (pg.functions.has(sym) || pg.classes.has(sym) || pg.dynamicClassNames.contains(sym))
            continue;
        if (pg.registry.has(sym))
            continue;

        const keel::String *candPath = fileIndex.get(sym);
        if (!candPath) {
            pg.unresolvedCalls.push_back(sym.clone());
            continue;
        }
        const keel::String normCand = keel::path_normalize(*candPath);
        if (loadedPaths.contains(normCand))
            continue;

        auto textRes = keel::fs_read_text(*candPath);
        if (textRes.is_err()) {
            pg.diagnostics.push_back(
                keel::format("project graph: failed to read '{}': {}",
                             *candPath, keel::error_message(textRes.error())));
            continue;
        }
        loadedPaths.insert(normCand.clone());
        try {
            ParsedUnit u = parseUnit(*candPath, textRes->as_ref(), /*isEntry=*/false);
            collectFunctions(*u.root, pg.functions);
            collectReferencedSymbols(*u.root, worklist, seenSyms);
            pg.units.push_back(keel::move(u));
        } catch (const keel::Exception &ex) {
            pg.diagnostics.push_back(keel::String::from(ex.what()));
        }
    }

    // Collect classes permissively across all parsed units.
    for (const auto &u : pg.units) {
        if (u.root) collectClassesPermissive(*u.root, pg);
    }

    registerUserFunctions(pg.registry, pg.functions);
    if (pg.classes.size() > 0u) {
        registerClassMethods(pg.registry, pg.classes);
        registerClassConstructors(pg.registry, pg.classes);
    }

    populateEntry(pg, opts);
    return pg;
}

} // namespace

namespace {

bool astContainsNode(const ASTNode &root, const ASTNode *target) noexcept
{
    if (&root == target) return true;
    for (const auto &c : root.children)
        if (c && astContainsNode(*c, target)) return true;
    for (const auto &br : root.branches) {
        if (br.cond && astContainsNode(*br.cond, target)) return true;
        if (br.body && astContainsNode(*br.body, target)) return true;
    }
    if (root.elseBranch && astContainsNode(*root.elseBranch, target)) return true;
    return false;
}

} // namespace

keel::String ProjectGraph::findFunctionUnitPath(const ASTNode *fnDef) const
{
    if (!fnDef) return {};
    if (fnDef == &syntheticScriptFn) {
        const ParsedUnit *eu = entryUnit();
        return eu ? eu->path.clone() : keel::String{};
    }
    for (const auto &u : units) {
        if (u.root && astContainsNode(*u.root, fnDef))
            return u.path.clone();
    }
    return {};
}

ProjectGraph buildProjectGraphFromFile(keel::StringRef entryFilePath,
                                       const ProjectOptions &opts)
{
    auto textRes = keel::fs_read_text(entryFilePath);
    if (textRes.is_err())
        throw keel::Exception(
            keel::format("project graph: cannot read entry file '{}': {}",
                         entryFilePath, keel::error_message(textRes.error())).c_str());

    ProjectOptions effective = opts;
    const keel::String entryDir = keel::String::from(keel::path_dirname(entryFilePath));
    if (!entryDir.empty() && entryDir != ".") {
        bool hasDir = false;
        for (const auto &d : effective.searchPaths) {
            if (d == entryDir) { hasDir = true; break; }
        }
        if (!hasDir)
            effective.searchPaths.push_back(entryDir.clone());
    }
    return buildProjectGraphImpl(entryFilePath, textRes->as_ref(), effective);
}

ProjectGraph buildProjectGraphFromSource(keel::StringRef source,
                                         keel::StringRef virtualName,
                                         const ProjectOptions &opts)
{
    return buildProjectGraphImpl(virtualName, source, opts);
}

} // namespace numkit::codegen
