// codegen/src/ir/ir_driver.cpp — worklist monomorphization & project lowering.

#include "ir_internal.hpp"

#include <keel/algo.h>
#include <keel/exception.h>
#include <keel/format.h>
#include <keel/fs.h>

namespace numkit::codegen {

namespace ir_detail {

keel::i32 ModuleLoweringState::internStruct(const StructLayout &layout)
{
    const ClassRegistry *classes = project.classes.size() > 0u ? &project.classes : nullptr;
    return lowerInferredType(
        InferredType::structOf(keel::make_arc<const StructLayout>(layout.clone())),
        mod, classes).structId;
}

keel::i32 ModuleLoweringState::internClass(keel::i32 classId)
{
    if (const keel::i32 *existing = classIdToIrIdx.get(classId))
        return *existing;
    for (keel::usize i = 0u; i < mod.classes.size(); ++i) {
        if (mod.classes[i].classId == classId) {
            const keel::i32 idx = keel::as<keel::i32>(i);
            classIdToIrIdx.put(classId, idx);
            return idx;
        }
    }
    const ClassInfo *ci = project.classes.byId(classId);
    if (!ci) return -1;
    const keel::i32 idx = keel::as<keel::i32>(mod.classes.size());
    classIdToIrIdx.put(classId, idx);
    IrClassDef cd;
    cd.classId  = ci->id;
    cd.name     = ci->name.clone();
    cd.cppName  = keel::format("NumkitClass_{}", sanitizeCppIdent(ci->name));
    cd.isHandle = ci->isHandle;
    for (const auto &f : ci->fields) {
        IrType ft = lowerInferredType(f.type, mod, &project.classes);
        cd.fields.push_back(IrVar(f.name, sanitizeCppIdent(f.name), keel::move(ft)));
    }
    mod.classes.push_back(keel::move(cd));
    return idx;
}

keel::String ModuleLoweringState::requestUserFunc(const ASTNode &fnDef,
                                                  keel::ArrayRef<InferredType> argTypes,
                                                  bool isScriptEntry)
{
    keel::String key = keel::format("fn::{}", fnDef.strValue);
    for (const auto &at : argTypes) {
        key.push_back('#');
        key.append(typeSpecKey(at).as_ref());
    }
    if (const keel::String *existing = specKeyToCppName.get(key))
        return existing->clone();

    const keel::usize specIdx = specKeyToCppName.size();
    keel::String cpp = isScriptEntry
                           ? keel::format("numkit_entry_{}", sanitizeCppIdent(fnDef.strValue))
                           : keel::format("numkit_fn_{}_{}", sanitizeCppIdent(fnDef.strValue), specIdx);
    specKeyToCppName.put(key.clone(), cpp.clone());

    SpecRequest req;
    req.fnDef         = &fnDef;
    req.sourceName    = fnDef.strValue.clone();
    req.cppName       = cpp.clone();
    req.isScriptEntry = isScriptEntry;
    req.argTypes.reserve(argTypes.size());
    for (const auto &at : argTypes) req.argTypes.push_back(at.clone());
    queue.push_back(keel::move(req));
    return cpp;
}

keel::String ModuleLoweringState::requestMethod(keel::i32 classId, keel::StringRef methodName,
                                                const ASTNode &fnDef,
                                                keel::ArrayRef<InferredType> argTypesWithSelf)
{
    keel::String key = keel::format("mtd::{}::{}", classId, methodName);
    for (const auto &at : argTypesWithSelf) {
        key.push_back('#');
        key.append(typeSpecKey(at).as_ref());
    }
    if (const keel::String *existing = specKeyToCppName.get(key))
        return existing->clone();

    const ClassInfo *ci = project.classes.byId(classId);
    const keel::StringRef clsName = ci ? ci->name.as_ref() : keel::StringRef("obj");
    const keel::usize specIdx = specKeyToCppName.size();
    keel::String cpp = keel::format("numkit_m_{}_{}_{}", sanitizeCppIdent(clsName),
                                    sanitizeCppIdent(methodName), specIdx);
    specKeyToCppName.put(key.clone(), cpp.clone());

    SpecRequest req;
    req.fnDef        = &fnDef;
    req.sourceName   = keel::String::from(methodName);
    req.cppName      = cpp.clone();
    req.isMethod     = true;
    req.ownerClassId = classId;
    req.argTypes.reserve(argTypesWithSelf.size());
    for (const auto &at : argTypesWithSelf) req.argTypes.push_back(at.clone());
    queue.push_back(keel::move(req));
    return cpp;
}

void ModuleLoweringState::noteSdk(IrFunction &fn, keel::i32 line, keel::StringRef reason)
{
    fn.usesSdk = true;
    mod.requiresSdk = true;
    keel::String msg = (line > 0)
                           ? keel::format("line {}: {}", line, reason)
                           : keel::String::from(reason);
    for (const auto &existing : mod.sdkReasons) {
        if (existing == msg) return;
    }
    mod.sdkReasons.push_back(keel::move(msg));
}

const IrVar &FuncLoweringCtx::ensureLocal(keel::StringRef srcName, const InferredType &fallback)
{
    if (const IrVar *existing = vars.get(srcName))
        return *existing;
    const InferredType *recorded = decls.get(srcName);
    const InferredType &eff = recorded ? *recorded : fallback;
    IrType irType = lowerInferredType(eff, ms.mod, classesPtr());
    IrVar v(srcName, sanitizeCppIdent(srcName), keel::move(irType), false, false);
    fn.locals.push_back(v.clone());
    vars.put(keel::String::from(srcName), keel::move(v));
    return *vars.get(srcName);
}

namespace {

void seedStructFieldsForIr(keel::StringRef prefix, const StructLayout &layout,
                           TypeEnv &env, DeclTypeRecorder &decls)
{
    for (const auto &fp : layout.fields) {
        const keel::String fld = keel::format("{}_{}", prefix, fp.first);
        env.set(fld, {fp.second.clone(), ConstVal::unknown()});
        if (InferredType *cur = decls.get(fld)) *cur = join(*cur, fp.second);
        else decls.put(fld.clone(), fp.second.clone());
        if (fp.second.isStruct() && fp.second.structLayout)
            seedStructFieldsForIr(fld, *fp.second.structLayout, env, decls);
    }
}

void lowerOneSpec(ModuleLoweringState &ms, const SpecRequest &req)
{
    IrFunction fn;
    fn.sourceName     = req.sourceName.clone();
    fn.cppName        = req.cppName.clone();
    fn.sourceFilePath = ms.project.findFunctionUnitPath(req.fnDef);
    fn.isScriptEntry  = req.isScriptEntry;
    fn.isMethod       = req.isMethod;
    fn.ownerClassId   = req.ownerClassId;

    FuncLoweringCtx ctx(ms, fn);
    const ClassRegistry *classes = ctx.classesPtr();

    // Seed only passed parameters into env and decl recorder; omitted trailing
    // parameters stay unset so `if nargin < K, p = default; end` infers cleanly.
    const keel::usize nPassed = req.argTypes.size() < req.fnDef->paramNames.size()
                                    ? req.argTypes.size()
                                    : req.fnDef->paramNames.size();
    for (keel::usize i = 0u; i < nPassed; ++i) {
        const keel::StringRef pn = req.fnDef->paramNames[i];
        const InferredType &pt = req.argTypes[i];
        ctx.env.set(pn, {pt.clone(), ConstVal::unknown()});
        ctx.decls.put(keel::String::from(pn), pt.clone());
        if (pt.isStruct() && pt.structLayout) {
            const keel::String pref = keel::format("_numkit_fld_{}", pn);
            seedStructFieldsForIr(pref, *pt.structLayout, ctx.env, ctx.decls);
        }
    }
    const ClassInfo *ownerCi = (req.isMethod && classes) ? classes->byId(req.ownerClassId) : nullptr;
    const bool isCtor = ownerCi != nullptr && (req.sourceName == ownerCi->name);
    if (isCtor && !req.fnDef->returnNames.empty() && !req.fnDef->returnNames[0u].empty()) {
        const keel::StringRef selfRet = req.fnDef->returnNames[0u];
        const InferredType selfType = InferredType::object(req.ownerClassId);
        ctx.env.set(selfRet, {selfType.clone(), ConstVal::unknown()});
        ctx.decls.put(keel::String::from(selfRet), selfType.clone());
    }
    if (!ctx.env.has("nargin")) {
        ctx.env.set("nargin",
                    {InferredType::scalar(ValueType::DOUBLE),
                     ConstVal::known(keel::as<keel::f64>(req.argTypes.size()))});
    }

    // Whole-body inference pass to hoist function-wide local types.
    const ASTNode *bodyNode = (!req.fnDef->children.empty() && req.fnDef->children[0])
                                  ? req.fnDef->children[0].get()
                                  : nullptr;
    TypeEnv postEnv = ctx.env.clone();
    if (bodyNode)
        inferStmt(*bodyNode, postEnv, ms.project.registry, &ctx.decls, classes);

    // Populate params (only passed arguments; omitted trailing params become locals).
    for (keel::usize i = 0u; i < nPassed; ++i) {
        const keel::StringRef pn = req.fnDef->paramNames[i];
        const InferredType &pt = req.argTypes[i];
        IrVar pv(pn, sanitizeCppIdent(pn), lowerInferredType(pt, ms.mod, classes), true, false);
        fn.params.push_back(pv.clone());
        ctx.vars.put(keel::String::from(pn), keel::move(pv));
    }
    for (keel::usize i = nPassed; i < req.fnDef->paramNames.size(); ++i) {
        const keel::StringRef pn = req.fnDef->paramNames[i];
        if (pn.empty() || ctx.decls.contains(pn)) continue;
        const InferredType defT = (ms.mod.mode == LowerMode::PureKeel)
                                      ? InferredType::scalar(ValueType::DOUBLE)
                                      : InferredType::dynamic();
        ctx.decls.put(keel::String::from(pn), defT);
    }

    // Populate returns.
    for (const auto &rn : req.fnDef->returnNames) {
        if (rn.empty()) continue;
        const InferredType *rt = ctx.decls.get(rn);
        const InferredType eff = rt ? *rt : postEnv.get(rn).type;
        IrVar rv(rn, sanitizeCppIdent(rn), lowerInferredType(eff, ms.mod, classes), false, true);
        fn.returns.push_back(rv.clone());
        if (!ctx.vars.contains(rn)) {
            fn.locals.push_back(rv.clone());
            ctx.vars.put(rn.clone(), keel::move(rv));
        }
    }

    // Populate locals deterministically sorted by source name.
    keel::Array<keel::String> localNames;
    for (auto [name, type] : ctx.decls) {
        keel::unused(type);
        if (name.as_ref().starts_with("_numkit_fld_")) continue;
        if (!ctx.vars.contains(name)) localNames.push_back(name.clone());
    }
    for (keel::usize i = 0u; i < localNames.size(); ++i) {
        for (keel::usize j = i + 1u; j < localNames.size(); ++j) {
            if (localNames[j].as_ref() < localNames[i].as_ref()) {
                keel::String tmp = keel::move(localNames[i]);
                localNames[i] = keel::move(localNames[j]);
                localNames[j] = keel::move(tmp);
            }
        }
    }
    for (const auto &ln : localNames) {
        const InferredType *lt = ctx.decls.get(ln);
        IrVar lv(ln, sanitizeCppIdent(ln),
                 lowerInferredType(lt ? *lt : InferredType::dynamic(), ms.mod, classes),
                 false, false);
        fn.locals.push_back(lv.clone());
        ctx.vars.put(ln.clone(), keel::move(lv));
    }

    if (bodyNode)
        fn.body = lowerStmt(*bodyNode, ctx);
    else
        fn.body = makeStmt(IrStmtKind::Block, req.fnDef->line);

    ms.mod.functions.push_back(keel::move(fn));
}

} // namespace

} // namespace ir_detail

IrModule lowerProjectToIr(const ProjectGraph &project,
                          keel::ArrayRef<InferredType> entryParamTypes,
                          LowerMode mode)
{
    IrModule mod;
    mod.mode       = mode;
    mod.moduleName = project.entryName.empty()
                         ? keel::String::from("numkit_module")
                         : project.entryName.clone();

    if (const ParsedUnit *eu = project.entryUnit())
        mod.entryFilePath = eu->path.clone();

    auto hasClassDef = [](const ASTNode &n, auto &&self) -> bool {
        if (n.type == NodeType::CLASSDEF_DEF) return true;
        for (const auto &c : n.children)
            if (c && self(*c, self)) return true;
        return false;
    };
    for (const auto &u : project.units) {
        if (u.isEntry || !u.root || u.source.empty()) continue;
        if (!u.path.empty() && u.path != "<source>" && u.path != "<jit>") {
            const keel::StringRef dir = keel::path_dirname(u.path);
            if (!dir.empty() && dir != ".") {
                bool found = false;
                for (const auto &existing : mod.embeddedSearchDirs) {
                    if (existing == dir) { found = true; break; }
                }
                if (!found) mod.embeddedSearchDirs.push_back(keel::String::from(dir));
            }
        }
        if (hasClassDef(*u.root, hasClassDef))
            mod.embeddedClassSources.push_back(u.source.clone());
        else
            mod.embeddedMSources.push_back(u.source.clone());
    }

    if (!project.entryNode)
        throw keel::Exception("ir lowering: project graph has no entry node");
    bool entryHasVarargin = false;
    for (const auto &pn : project.entryNode->paramNames)
        if (pn == "varargin") entryHasVarargin = true;
    if (entryParamTypes.size() > project.entryNode->paramNames.size()
        || (entryHasVarargin && entryParamTypes.size() != project.entryNode->paramNames.size())) {
        throw keel::Exception(
            keel::format("ir lowering: entry '{}' expects at most {} argument(s), got {}",
                         project.entryName,
                         project.entryNode->paramNames.size(),
                         entryParamTypes.size()).c_str());
    }

    ir_detail::ModuleLoweringState ms(project, mod);
    const bool isScript = (project.entryKind == EntryKind::Script);
    keel::discard(ms.requestUserFunc(*project.entryNode, entryParamTypes, isScript));
    mod.entryFuncIdx = 0;

    keel::usize cursor = 0u;
    while (cursor < ms.queue.size()) {
        const ir_detail::SpecRequest &req = ms.queue[cursor];
        ir_detail::lowerOneSpec(ms, req);
        ++cursor;
    }

    if (mode == LowerMode::PureKeel && mod.requiresSdk) {
        const keel::StringRef first = mod.sdkReasons.empty()
                                          ? keel::StringRef("dynamic construct")
                                          : mod.sdkReasons[0u].as_ref();
        throw keel::Exception(
            keel::format("pure-keel lowering rejected '{}': {}", mod.moduleName, first).c_str());
    }
    ir_detail::optimizeModuleLoops(mod);
    return mod;
}

} // namespace numkit::codegen
