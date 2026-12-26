// codegen/src/nk/nk_aot_analyze.cpp — Reachability/DCE, cycle tracing, const-ref ABI, and feature scan.

#include "nk_aot_internal.hpp"

#include <keel/format.h>
#include <keel/fs.h>
#include <keel/hash.h>

namespace numkit::codegen::nk {

namespace {

keel::u64 keyModName(NkModuleId m, keel::StringRef n) noexcept {
    return (keel::as<keel::u64>(m) << 32) | (keel::fnv1a64_chars(n.data(), n.size()) & 0xFFFFFFFFULL);
}

keel::usize estStructBytes(const NkTypePool &types, NkTypeId id, keel::HashSet<NkTypeId> &vis) noexcept {
    if (id == kNkTypeInvalid || id >= types.typeCount()) return 8u;
    const NkSemType &t = types.get(id);
    if (types.isScalar(id)) return keel::max<keel::u32>(1u, types.byteWidthOfScalar(id));
    if (t.kind == NkSemTypeKind::Bool) return 1u;
    if (t.kind == NkSemTypeKind::Str) return 32u;
    if (t.kind == NkSemTypeKind::Mat || t.kind == NkSemTypeKind::List || t.kind == NkSemTypeKind::Dict) return 64u;
    if (t.kind == NkSemTypeKind::Opt) return 8u + estStructBytes(types, t.elemType, vis);
    if (t.kind == NkSemTypeKind::Enum) return keel::max<keel::u32>(1u, types.byteWidthOfScalar(types.enumInfo(t.defIdx).underlyingIntType));
    if (t.kind == NkSemTypeKind::Struct) {
        if (vis.contains(id)) return 64u;
        vis.insert(id);
        keel::usize total = 0u;
        for (const auto &f : types.structInfo(t.defIdx).fields)
            total += estStructBytes(types, f.type, vis);
        return keel::max<keel::usize>(total, 8u);
    }
    return 16u;
}

bool fnBodyMutatesParam(const NkBlock &blk, keel::StringRef pname) noexcept;

bool exprMutatesParam(const NkExpr *e, keel::StringRef pname) noexcept {
    if (!e) return false;
    if (e->kind == NkExprKind::Unary && e->unaryOp == NkUnaryOp::Borrow && e->lhs) {
        const NkExpr *root = e->lhs.get();
        while (root && (root->kind == NkExprKind::FieldAccess || root->kind == NkExprKind::Index))
            root = root->lhs.get();
        if (root && root->kind == NkExprKind::Ident && root->strVal == pname) return true;
    }
    if (exprMutatesParam(e->lhs.get(), pname) || exprMutatesParam(e->mid.get(), pname)
        || exprMutatesParam(e->rhs.get(), pname)) return true;
    for (const auto &br : e->ifBranches) if (fnBodyMutatesParam(br.body, pname)) return true;
    if (fnBodyMutatesParam(e->elseBody, pname)) return true;
    for (const auto &a : e->matchArms) if (fnBodyMutatesParam(a.body, pname)) return true;
    return fnBodyMutatesParam(e->body, pname);
}

bool stmtMutatesParam(const NkStmt *s, keel::StringRef pname) noexcept {
    if (!s) return false;
    if (s->kind == NkStmtKind::CompoundAssign && s->expr) {
        const NkExpr *root = s->expr.get();
        while (root && (root->kind == NkExprKind::FieldAccess || root->kind == NkExprKind::Index))
            root = root->lhs.get();
        if (root && root->kind == NkExprKind::Ident && root->strVal == pname) return true;
    }
    if (s->kind == NkStmtKind::Assign) {
        for (const auto &t : s->targets) {
            if (t.kind == NkAssignTargetKind::LValue && t.lvalue) {
                const NkExpr *root = t.lvalue.get();
                while (root && (root->kind == NkExprKind::FieldAccess || root->kind == NkExprKind::Index))
                    root = root->lhs.get();
                if (root && root->kind == NkExprKind::Ident && root->strVal == pname) return true;
            }
        }
    }
    for (const auto &br : s->ifBranches) if (fnBodyMutatesParam(br.body, pname)) return true;
    for (const auto &a : s->matchArms) if (fnBodyMutatesParam(a.body, pname)) return true;
    return fnBodyMutatesParam(s->block, pname) || fnBodyMutatesParam(s->elseBlock, pname);
}

bool fnBodyMutatesParam(const NkBlock &blk, keel::StringRef pname) noexcept {
    for (const auto &st : blk.stmts) if (stmtMutatesParam(st.get(), pname)) return true;
    return exprMutatesParam(blk.trailingExpr.get(), pname);
}

void scanFeaturesBlock(NkAotPlan &plan, const NkBlock &blk);

void scanFeaturesExpr(NkAotPlan &plan, const NkExpr *e) {
    if (!e) return;
    if (e->kind == NkExprKind::Call && e->lhs && e->lhs->kind == NkExprKind::FieldAccess
        && e->lhs->lhs && e->lhs->lhs->kind == NkExprKind::Ident) {
        const keel::StringRef modNm = e->lhs->lhs->strVal.as_ref();
        if (modNm == "ui" && e->lhs->strVal == "run") plan.hasUiRun = true;
    }
    scanFeaturesExpr(plan, e->lhs.get());
    scanFeaturesExpr(plan, e->mid.get());
    scanFeaturesExpr(plan, e->rhs.get());
    for (const auto &row : e->argRows) for (const auto &a : row.args) scanFeaturesExpr(plan, a.value.get());
    for (const auto &sf : e->structFields) scanFeaturesExpr(plan, sf.value.get());
    for (const auto &ix : e->indices) scanFeaturesExpr(plan, ix.get());
    for (const auto &mr : e->matRows) for (const auto &el : mr.elems) scanFeaturesExpr(plan, el.get());
    for (const auto &br : e->ifBranches) { scanFeaturesExpr(plan, br.cond.get()); scanFeaturesBlock(plan, br.body); }
    scanFeaturesBlock(plan, e->elseBody);
    for (const auto &a : e->matchArms) scanFeaturesBlock(plan, a.body);
    scanFeaturesBlock(plan, e->body);
}

void scanFeaturesStmt(NkAotPlan &plan, const NkStmt *s) {
    if (!s) return;
    if (s->kind == NkStmtKind::Use) {
        if (s->usePath == "ui") plan.requiresUi = true;
        else if (s->usePath == "json") plan.usesJson = true;
        else if (s->usePath == "bin") plan.usesBin = true;
        else if (s->usePath == "dsp" || s->usePath == "signal") plan.usesDsp = true;
        else if (s->usePath == "task") plan.usesTask = true;
        else if (s->usePath == "ffi") plan.usesFfi = true;
    }
    scanFeaturesExpr(plan, s->expr.get());
    scanFeaturesExpr(plan, s->iterExpr.get());
    for (const auto &ex : s->exprs) scanFeaturesExpr(plan, ex.get());
    for (const auto &t : s->targets) scanFeaturesExpr(plan, t.lvalue.get());
    for (const auto &br : s->ifBranches) { scanFeaturesExpr(plan, br.cond.get()); scanFeaturesBlock(plan, br.body); }
    for (const auto &a : s->matchArms) scanFeaturesBlock(plan, a.body);
    scanFeaturesBlock(plan, s->block);
    scanFeaturesBlock(plan, s->elseBlock);
}

void scanFeaturesBlock(NkAotPlan &plan, const NkBlock &blk) {
    for (const auto &st : blk.stmts) scanFeaturesStmt(plan, st.get());
    scanFeaturesExpr(plan, blk.trailingExpr.get());
}

void markFnReachable(NkAotPlan &plan, keel::usize idx, keel::Array<keel::usize> &work) {
    if (idx >= plan.fns.size() || plan.fns[idx].isReachable) return;
    plan.fns[idx].isReachable = true;
    work.push_back(idx);
}

void scanReachBlock(NkAotPlan &plan, const NkResolvedModule &rm, const NkMonomorphInst *mono,
                    const NkBlock &blk, keel::Array<keel::usize> &work);

void scanReachExpr(NkAotPlan &plan, const NkResolvedModule &rm, const NkMonomorphInst *mono,
                   const NkExpr *e, keel::Array<keel::usize> &work) {
    if (!e) return;
    if (e->kind == NkExprKind::Ident) {
        if (const keel::usize *fi = plan.fnByModName.get(keyModName(rm.id, e->strVal.as_ref())))
            markFnReachable(plan, *fi, work);
    }
    const NkResolvedExprInfo *info = mono ? mono->findExpr(e) : rm.findExpr(e);
    if (info) {
        if (info->monomorphId != kNkInvalidId) {
            if (const keel::usize *mi = plan.fnByMonoId.get(info->monomorphId))
                markFnReachable(plan, *mi, work);
        }
        if (info->resolvedSym != kNkInvalidId && info->resolvedSym < rm.symbols.size()) {
            const NkSymbol &sym = rm.symbols[info->resolvedSym];
            if (sym.kind == NkSymbolKind::ModuleFn) {
                if (const keel::usize *fi = plan.fnByModName.get(keyModName(rm.id, sym.name.as_ref())))
                    markFnReachable(plan, *fi, work);
            } else if (sym.kind == NkSymbolKind::ModuleConst || sym.kind == NkSymbolKind::ScriptVar) {
                plan.reachableGlobals.insert(keyModName(rm.id, sym.name.as_ref()));
            }
        }
    }
    if (e->kind == NkExprKind::Call && e->lhs && e->lhs->kind == NkExprKind::Ident) {
        if (const NkSymbolId *sid = rm.allTopSymbols.get(e->lhs->strVal.as_ref())) {
            const NkSymbol &sym = rm.symbols[*sid];
            if (sym.kind == NkSymbolKind::ModuleImport) {
                for (auto &mf : plan.mfiles) {
                    if (mf.modId == sym.targetModuleId && mf.argTypes.empty() && !e->argRows.empty()) {
                        for (const auto &a : e->argRows[0].args) {
                            const auto *ai = mono ? mono->findExpr(a.value.get()) : rm.findExpr(a.value.get());
                            if (ai && plan.prog->types.get(ai->type).kind == NkSemTypeKind::Mat) {
                                mf.argTypes.push_back(InferredType::concrete(ValueType::DOUBLE, Shape::rowVector()));
                            } else {
                                mf.argTypes.push_back(InferredType::scalar(ValueType::DOUBLE));
                            }
                        }
                    }
                }
            }
        }
    }
    if (e->kind == NkExprKind::Call && e->lhs && e->lhs->kind == NkExprKind::FieldAccess) {
        const NkExpr *fa = e->lhs.get();
        // Handle `ui.run(&app, ...)` -> mark `app`'s `view` method reachable!
        if (fa->lhs && fa->lhs->kind == NkExprKind::Ident && fa->lhs->strVal == "ui"
            && fa->strVal == "run" && !e->argRows.empty() && !e->argRows[0].args.empty()) {
            const NkExpr *a0 = e->argRows[0].args[0].value.get();
            if (a0 && a0->kind == NkExprKind::Unary && a0->unaryOp == NkUnaryOp::Borrow) a0 = a0->lhs.get();
            if (const NkResolvedExprInfo *ai = mono ? mono->findExpr(a0) : rm.findExpr(a0)) {
                NkTypeId aTy = ai->type;
                if (aTy != kNkTypeInvalid && aTy < plan.prog->types.typeCount()) {
                    const auto &at = plan.prog->types.get(aTy);
                    if (at.kind == NkSemTypeKind::Ref || at.kind == NkSemTypeKind::Box) aTy = at.elemType;
                    if (const keel::usize *fi = plan.methodByStructName.get(keyModName(aTy, "view")))
                        markFnReachable(plan, *fi, work);
                }
            }
        }
        // Handle static struct method calls: `StructName.method(...)`
        if (fa->lhs && fa->lhs->kind == NkExprKind::Ident) {
            if (const NkSymbolId *sid = rm.allTopSymbols.get(fa->lhs->strVal.as_ref())) {
                const NkSymbol &sym = rm.symbols[*sid];
                if (sym.kind == NkSymbolKind::StructType && sym.type != kNkTypeInvalid) {
                    if (const keel::usize *fi = plan.methodByStructName.get(keyModName(sym.type, fa->strVal.as_ref())))
                        markFnReachable(plan, *fi, work);
                }
            }
        }
        if (const NkResolvedExprInfo *bi = mono ? mono->findExpr(fa->lhs.get()) : rm.findExpr(fa->lhs.get())) {
            NkTypeId bTy = bi->type;
            if (bTy != kNkTypeInvalid && bTy < plan.prog->types.typeCount()) {
                const auto &bt = plan.prog->types.get(bTy);
                if (bt.kind == NkSemTypeKind::Ref || bt.kind == NkSemTypeKind::Box || bt.kind == NkSemTypeKind::Opt)
                    bTy = bt.elemType;
                if (bTy != kNkTypeInvalid && bTy < plan.prog->types.typeCount()
                    && plan.prog->types.get(bTy).kind == NkSemTypeKind::Struct) {
                    if (const keel::usize *fi = plan.methodByStructName.get(keyModName(bTy, fa->strVal.as_ref())))
                        markFnReachable(plan, *fi, work);
                }
            }
        }
    }
    scanReachExpr(plan, rm, mono, e->lhs.get(), work);
    scanReachExpr(plan, rm, mono, e->mid.get(), work);
    scanReachExpr(plan, rm, mono, e->rhs.get(), work);
    for (const auto &row : e->argRows) for (const auto &a : row.args) scanReachExpr(plan, rm, mono, a.value.get(), work);
    for (const auto &sf : e->structFields) scanReachExpr(plan, rm, mono, sf.value.get(), work);
    for (const auto &ix : e->indices) scanReachExpr(plan, rm, mono, ix.get(), work);
    for (const auto &mr : e->matRows) for (const auto &el : mr.elems) scanReachExpr(plan, rm, mono, el.get(), work);
    for (const auto &br : e->ifBranches) {
        scanReachExpr(plan, rm, mono, br.cond.get(), work);
        scanReachBlock(plan, rm, mono, br.body, work);
    }
    scanReachBlock(plan, rm, mono, e->elseBody, work);
    for (const auto &a : e->matchArms) scanReachBlock(plan, rm, mono, a.body, work);
    scanReachBlock(plan, rm, mono, e->body, work);
}

void scanReachBlock(NkAotPlan &plan, const NkResolvedModule &rm, const NkMonomorphInst *mono,
                    const NkBlock &blk, keel::Array<keel::usize> &work) {
    for (const auto &st : blk.stmts) {
        if (!st) continue;
        scanReachExpr(plan, rm, mono, st->expr.get(), work);
        scanReachExpr(plan, rm, mono, st->iterExpr.get(), work);
        for (const auto &ex : st->exprs) scanReachExpr(plan, rm, mono, ex.get(), work);
        for (const auto &t : st->targets) scanReachExpr(plan, rm, mono, t.lvalue.get(), work);
        for (const auto &br : st->ifBranches) {
            scanReachExpr(plan, rm, mono, br.cond.get(), work);
            scanReachBlock(plan, rm, mono, br.body, work);
        }
        for (const auto &a : st->matchArms) scanReachBlock(plan, rm, mono, a.body, work);
        scanReachBlock(plan, rm, mono, st->block, work);
        scanReachBlock(plan, rm, mono, st->elseBlock, work);
    }
    scanReachExpr(plan, rm, mono, blk.trailingExpr.get(), work);
}

} // namespace

keel::String nkSanitizeIdent(keel::StringRef s) {
    keel::String out;
    out.reserve(s.size() + 4u);
    for (keel::usize i = 0u; i < s.size(); ++i) {
        const char c = s[i];
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
                        || (c >= '0' && c <= '9') || c == '_';
        out.push_back(ok ? c : '_');
    }
    if (out.empty()) out.push_back('_');
    if (out[0u] >= '0' && out[0u] <= '9') out = keel::format("_{}", out);
    return out;
}

keel::String nkEscapeStr(keel::StringRef s) {
    keel::String out;
    out.reserve(s.size() + 4u);
    out.push_back('"');
    for (keel::usize i = 0u; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '\\') out.append("\\\\");
        else if (c == '"') out.append("\\\"");
        else if (c == '\n') out.append("\\n");
        else if (c == '\r') out.append("\\r");
        else if (c == '\t') out.append("\\t");
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

keel::String nkCppScalar(NkTypeId id) noexcept {
    switch (id) {
    case kNkTypeBool: return keel::String::from("bool");
    case kNkTypeI8:   return keel::String::from("keel::i8");
    case kNkTypeI16:  return keel::String::from("keel::i16");
    case kNkTypeI32:  return keel::String::from("keel::i32");
    case kNkTypeI64:  return keel::String::from("keel::i64");
    case kNkTypeU8:   return keel::String::from("keel::u8");
    case kNkTypeU16:  return keel::String::from("keel::u16");
    case kNkTypeU32:  return keel::String::from("keel::u32");
    case kNkTypeU64:  return keel::String::from("keel::u64");
    case kNkTypeF32:  return keel::String::from("keel::f32");
    case kNkTypeF64:  return keel::String::from("keel::f64");
    case kNkTypeC32:  return keel::String::from("rt::c64");
    case kNkTypeC64:  return keel::String::from("rt::c128");
    default:          return keel::String::from("keel::f64");
    }
}

bool nkCanTypeReachBoxOrFn(const NkTypePool &types, NkTypeId id, keel::HashSet<NkTypeId> &vis) {
    if (id == kNkTypeInvalid || id >= types.typeCount()) return false;
    const NkSemType &t = types.get(id);
    if (t.kind == NkSemTypeKind::Box || t.kind == NkSemTypeKind::Fn || t.kind == NkSemTypeKind::Any)
        return true;
    if (vis.contains(id)) return false;
    vis.insert(id);
    switch (t.kind) {
    case NkSemTypeKind::Opt:
    case NkSemTypeKind::List:
    case NkSemTypeKind::Iter:
    case NkSemTypeKind::Mat:
        return nkCanTypeReachBoxOrFn(types, t.elemType, vis);
    case NkSemTypeKind::Dict:
        return nkCanTypeReachBoxOrFn(types, t.elemType, vis)
               || nkCanTypeReachBoxOrFn(types, t.valType, vis);
    case NkSemTypeKind::Struct:
        for (const auto &f : types.structInfo(t.defIdx).fields) {
            if (nkCanTypeReachBoxOrFn(types, f.type, vis)) return true;
        }
        return false;
    default:
        return false;
    }
}

NkAotPlan analyzeNkProgram(NkResolvedProgram &prog, const NkAotOptions &opts) {
    NkAotPlan plan;
    plan.prog = &prog;
    plan.opts = opts;
    for (const auto &lp : opts.ffiManifestLibs) {
        keel::String st = keel::String::from(keel::path_stem(keel::path_basename(lp.as_ref())));
        if (st.as_ref().ends_with(".dll") || st.as_ref().ends_with(".so") || st.as_ref().ends_with(".dylib"))
            st = keel::String::from(keel::path_stem(st.as_ref()));
        if (st.as_ref().starts_with("lib")) st = keel::String::from(st.as_ref().substr(3u));
        if (!st.empty()) plan.staticFfiStems.insert(keel::move(st));
    }
    const NkTypePool &types = prog.types;

    // Enumerate concrete enums and structs across all types.
    for (keel::u32 ti = 0u; ti < keel::as<keel::u32>(types.typeCount()); ++ti) {
        const NkSemType &t = types.get(ti);
        keel::HashSet<NkTypeId> vis;
        plan.typeTraceable.put(ti, nkCanTypeReachBoxOrFn(types, ti, vis));
        if (t.kind == NkSemTypeKind::Enum) {
            const auto &ei = types.enumInfo(t.defIdx);
            NkAotEnumMeta em;
            em.typeId = ti;
            em.cppName = keel::format("NkEnum_{}_{}_{}", ei.moduleId, ti, nkSanitizeIdent(ei.name.as_ref()));
            em.baseCpp = nkCppScalar(ei.underlyingIntType);
            plan.enumIdx.put(ti, plan.enums.size());
            plan.enums.push_back(keel::move(em));
        } else if (t.kind == NkSemTypeKind::Struct && ti != kNkTypeErrorStruct) {
            const auto &si = types.structInfo(t.defIdx);
            if (si.isGenericTemplate) continue;
            NkAotStructMeta sm;
            sm.typeId = ti;
            sm.cppName = keel::format("NkStruct_{}_{}_{}", si.moduleId, ti, nkSanitizeIdent(si.name.as_ref()));
            sm.isTraceable = *plan.typeTraceable.get(ti);
            sm.isJson = types.isJsonSerializable(ti);
            sm.isBinPod = types.isBinPod(ti);
            sm.hasEq = types.supportsEquality(ti);
            keel::HashSet<NkTypeId> szVis;
            sm.estBytes = estStructBytes(types, ti, szVis);
            plan.structIdx.put(ti, plan.structs.size());
            plan.structs.push_back(keel::move(sm));
        }
    }

    // Collect functions, struct methods, monomorphs, and features.
    for (const auto &rm : prog.modules) {
        if (rm.kind == NkModuleKind::MFileFunction) {
            NkMFileCallInfo mc;
            mc.modId = rm.id;
            mc.nsName = keel::format("nk_m_{}", rm.id);
            mc.cppEntryName = nkSanitizeIdent(rm.mfileSig.primaryName.as_ref());
            plan.mfiles.push_back(keel::move(mc));
            continue;
        }
        if (rm.kind != NkModuleKind::NkSource) continue;
        for (const auto &item : rm.parse.module.items) {
            if (!item) continue;
            scanFeaturesStmt(plan, item.get());
            if (item->kind == NkStmtKind::FnDef && item->typeParams.empty() && item->expr) {
                NkAotFnMeta fm;
                fm.cppName = keel::format("nk_fn_m{}_{}", rm.id, nkSanitizeIdent(item->name.as_ref()));
                fm.isStaticInternal = !item->isPub;
                fm.mod = &rm;
                fm.fnLit = item->expr.get();
                if (const NkSymbolId *sid = rm.allTopSymbols.get(item->name.as_ref()))
                    fm.fnType = rm.symbols[*sid].type;
                plan.fnByModName.put(keyModName(rm.id, item->name.as_ref()), plan.fns.size());
                plan.fns.push_back(keel::move(fm));
            } else if (item->kind == NkStmtKind::StructDef && item->typeParams.empty()) {
                const NkTypeId sTy = types.lookupStruct(rm.id, item->name.as_ref());
                if (sTy == kNkTypeInvalid) continue;
                const auto &si = types.structInfo(types.get(sTy).defIdx);
                for (keel::usize mi = 0u; mi < item->structMethods.size(); ++mi) {
                    const auto &md = item->structMethods[mi];
                    if (!md.typeParams.empty() || !md.fnLit) continue;
                    NkAotFnMeta fm;
                    fm.cppName = keel::format("nk_meth_{}_{}", nkSanitizeIdent(item->name.as_ref()), nkSanitizeIdent(md.name.as_ref()));
                    fm.isStaticInternal = !item->isPub;
                    fm.mod = &rm;
                    fm.fnLit = md.fnLit.get();
                    fm.ownerStruct = sTy;
                    if (mi < si.methods.size()) {
                        fm.fnType = si.methods[mi].fnType;
                        fm.takesSelf = si.methods[mi].takesSelf;
                        fm.takesSelfRef = si.methods[mi].takesSelfRef;
                    }
                    plan.methodByStructName.put(keyModName(sTy, md.name.as_ref()), plan.fns.size());
                    plan.fns.push_back(keel::move(fm));
                }
            }
        }
    }

    for (const auto &mono : prog.monomorphs) {
        if (!mono.bodyResolved || mono.originModuleId >= prog.modules.size()) continue;
        const NkResolvedModule &rm = prog.modules[mono.originModuleId];
        NkAotFnMeta fm;
        fm.cppName = keel::format("nk_mono_{}_{}", mono.instId, nkSanitizeIdent(mono.mangledName.as_ref()));
        fm.isStaticInternal = true;
        fm.mod = &rm;
        fm.mono = &mono;
        fm.fnType = mono.concreteFnType;
        if (mono.originMethodIdx != kNkInvalidId && mono.ownerStructType != kNkTypeInvalid) {
            const auto &si = types.structInfo(types.get(mono.ownerStructType).defIdx);
            if (si.defStmtIdx < rm.parse.module.items.size()) {
                const NkStmt *sd = rm.parse.module.items[si.defStmtIdx].get();
                if (sd && mono.originMethodIdx < sd->structMethods.size()) {
                    fm.fnLit = sd->structMethods[mono.originMethodIdx].fnLit.get();
                    fm.ownerStruct = mono.ownerStructType;
                    if (mono.originMethodIdx < si.methods.size()) {
                        fm.takesSelf = si.methods[mono.originMethodIdx].takesSelf;
                        fm.takesSelfRef = si.methods[mono.originMethodIdx].takesSelfRef;
                    }
                }
            }
        } else if (mono.originSymId < rm.symbols.size()) {
            const auto &sym = rm.symbols[mono.originSymId];
            if (sym.declStmtIdx < rm.parse.module.items.size() && rm.parse.module.items[sym.declStmtIdx])
                fm.fnLit = rm.parse.module.items[sym.declStmtIdx]->expr.get();
        }
        if (fm.fnLit) {
            plan.fnByMonoId.put(mono.instId, plan.fns.size());
            if (fm.ownerStruct != kNkTypeInvalid && mono.originMethodIdx != kNkInvalidId) {
                const auto &si = types.structInfo(types.get(fm.ownerStruct).defIdx);
                if (mono.originMethodIdx < si.methods.size())
                    plan.methodByStructName.put(keyModName(fm.ownerStruct, si.methods[mono.originMethodIdx].name.as_ref()), plan.fns.size());
            }
            plan.fns.push_back(keel::move(fm));
        }
    }

    // Compute `as-if` const Struct& (> 16B) parameter mask per function (§14.1).
    for (auto &fm : plan.fns) {
        if (!fm.fnLit || fm.fnType == kNkTypeInvalid) continue;
        const NkSemType &ft = types.get(fm.fnType);
        if (ft.kind != NkSemTypeKind::Fn) continue;
        bool anyAliasRisk = false;
        for (const auto &p : ft.fnParams) {
            bool hRef = false, hBox = false, hFn = false;
            keel::discard(types.containsRefOrBoxOrFn(p.type, hRef, hBox, hFn));
            if (hRef || hBox || hFn || types.get(p.type).kind == NkSemTypeKind::Any) anyAliasRisk = true;
        }
        if (anyAliasRisk) continue;
        for (keel::usize i = 0u; i < ft.fnParams.size() && i < 64u && i < fm.fnLit->params.size(); ++i) {
            const NkTypeId pt = ft.fnParams[i].type;
            if (types.get(pt).kind != NkSemTypeKind::Struct) continue;
            if (const keel::usize *si = plan.structIdx.get(pt)) {
                if (plan.structs[*si].estBytes > 16u && types.isSendable(pt)
                    && !fnBodyMutatesParam(fm.fnLit->body, fm.fnLit->params[i].name.as_ref()))
                    fm.constRefMask |= (1ULL << i);
            }
        }
    }

    // Reachability worklist (DCE) from entry module main, const init, and pub exports.
    keel::Array<keel::usize> work;
    if (prog.entryModuleId < prog.modules.size()) {
        const NkResolvedModule &entry = prog.modules[prog.entryModuleId];
        for (keel::u32 idx : entry.moduleConstInitOrder) {
            if (idx < entry.parse.module.items.size() && entry.parse.module.items[idx]) {
                const NkStmt *s = entry.parse.module.items[idx].get();
                scanReachExpr(plan, entry, nullptr, s->expr.get(), work);
            }
        }
        for (keel::u32 idx : entry.scriptMainItems) {
            if (idx < entry.parse.module.items.size() && entry.parse.module.items[idx]) {
                const NkStmt *s = entry.parse.module.items[idx].get();
                NkBlock tmp;
                if (s->kind == NkStmtKind::If) {
                    for (const auto &br : s->ifBranches) { scanReachExpr(plan, entry, nullptr, br.cond.get(), work); scanReachBlock(plan, entry, nullptr, br.body, work); }
                    scanReachBlock(plan, entry, nullptr, s->elseBlock, work);
                } else {
                    scanReachExpr(plan, entry, nullptr, s->expr.get(), work);
                    scanReachExpr(plan, entry, nullptr, s->iterExpr.get(), work);
                    for (const auto &ex : s->exprs) scanReachExpr(plan, entry, nullptr, ex.get(), work);
                    scanReachBlock(plan, entry, nullptr, s->block, work);
                    scanReachBlock(plan, entry, nullptr, s->elseBlock, work);
                }
            }
        }
        if (opts.mode == LowerMode::Plugin) {
            for (const auto &[nm, sid] : entry.exports) {
                keel::unused(sid);
                if (const keel::usize *fi = plan.fnByModName.get(keyModName(entry.id, nm.as_ref())))
                    markFnReachable(plan, *fi, work);
            }
        }
    }
    while (!work.empty()) {
        const keel::usize idx = work.back();
        work.pop_back();
        const auto &fm = plan.fns[idx];
        if (fm.mod && fm.fnLit) scanReachBlock(plan, *fm.mod, fm.mono, fm.fnLit->body, work);
    }

    return plan;
}

} // namespace numkit::codegen::nk
