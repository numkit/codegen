// codegen/src/nk/nk_aot_emit_types.cpp — NkEmitCtx helpers, enums, structs, trace/json/bin hooks.

#include "nk_aot_internal.hpp"

#include <keel/format.h>

namespace numkit::codegen::nk {

void NkEmitCtx::line(keel::StringRef s) {
    if (!s.empty()) {
        for (keel::usize i = 0u; i < indent; ++i) out.append("    ");
        out.append(s);
    }
    out.push_back('\n');
}

keel::String NkEmitCtx::fresh(keel::StringRef prefix) {
    return keel::format("{}_{}", prefix, tmpSeq++);
}

const NkResolvedExprInfo *NkEmitCtx::exprInfo(const NkExpr *e) const noexcept {
    if (!e) return nullptr;
    if (mono) return mono->findExpr(e);
    return mod ? mod->findExpr(e) : nullptr;
}

const NkLocalBinding *NkEmitCtx::findLocal(keel::StringRef name) const noexcept {
    for (keel::usize i = locals.size(); i > 0u; --i) {
        if (locals[i - 1u].name == name) return &locals[i - 1u];
    }
    return nullptr;
}

keel::String NkEmitCtx::sanitize(keel::StringRef raw) const {
    return keel::format("_v_{}", nkSanitizeIdent(raw));
}

keel::String NkEmitCtx::globalCpp(NkModuleId modId, keel::StringRef name) const {
    return keel::format("nk_g_m{}_{}", modId, nkSanitizeIdent(name));
}

keel::String NkEmitCtx::multiRetStructName(keel::ArrayRef<NkTypeId> rets) {
    keel::String key = keel::String::from("NkRet");
    for (NkTypeId rt : rets) keel::format_into(key, "_{}", rt);
    return key;
}

NkEmitCtx NkEmitCtx::forkSubCtx() const {
    NkEmitCtx sub{plan};
    sub.mod = mod;
    sub.mono = mono;
    sub.indent = indent;
    sub.loopDeferBase = loopDeferBase;
    sub.tmpSeq = tmpSeq;
    sub.scopeDepth = scopeDepth;
    sub.locals.reserve(locals.size());
    for (const auto &lb : locals) {
        sub.pushLocal(lb.name.as_ref(), lb.cppName.as_ref(), lb.type,
                      lb.isRef, lb.isBorrowedCol, lb.isConstRef, lb.isMutable, lb.depth);
    }
    sub.inDefer = inDefer;
    sub.inTrailingBlock = inTrailingBlock;
    sub.inEntryScript = inEntryScript;
    sub.hasUiHost = hasUiHost;
    sub.uiHostExpr = uiHostExpr.clone();
    sub.selfCpp = selfCpp.clone();
    sub.curStruct = curStruct;
    sub.curRetTypes = curRetTypes.clone();
    sub.curRetStructName = curRetStructName.clone();
    sub.deferScopes = deferScopes.clone();
    for (const auto &ec : endStack) {
        sub.endStack.push_back(NkEndCtx{ec.baseExpr.clone(), ec.axis0, ec.totalAxes});
    }
    return sub;
}

void NkEmitCtx::pushLocal(keel::StringRef nm, keel::StringRef cpp, NkTypeId ty,
                          bool isRef, bool isBorrowedCol, bool isConstRef,
                          bool isMutable, keel::u32 d) {
    NkLocalBinding lb;
    lb.name = keel::String::from(nm);
    lb.cppName = keel::String::from(cpp);
    lb.type = ty;
    lb.isRef = isRef;
    lb.isBorrowedCol = isBorrowedCol;
    lb.isConstRef = isConstRef;
    lb.isMutable = isMutable;
    lb.depth = d;
    locals.push_back(keel::move(lb));
}

static constexpr NkTypeId kEffMatF64  = 0xFFFFFF01u;
static constexpr NkTypeId kEffMatC64  = 0xFFFFFF02u;
static constexpr NkTypeId kEffMatBool = 0xFFFFFF03u;

bool NkEmitCtx::isMatType(NkTypeId id) const noexcept {
    if (id == kEffMatF64 || id == kEffMatC64 || id == kEffMatBool) return true;
    return id != kNkTypeInvalid && plan.prog && id < plan.prog->types.typeCount()
           && plan.prog->types.get(id).kind == NkSemTypeKind::Mat;
}

bool NkEmitCtx::isBoolMatType(NkTypeId id) const noexcept {
    if (id == kEffMatBool) return true;
    return id != kNkTypeInvalid && plan.prog && id < plan.prog->types.typeCount()
           && plan.prog->types.get(id).kind == NkSemTypeKind::Mat
           && plan.prog->types.get(id).elemType == kNkTypeBool;
}

NkTypeId NkEmitCtx::effectiveType(const NkExpr *e) const noexcept {
    if (!e) return kNkTypeInvalid;
    if (e->kind == NkExprKind::Ident) {
        if (const auto *loc = findLocal(e->strVal.as_ref())) {
            if (loc->type != kNkTypeInvalid && loc->type != kNkTypeAny) return loc->type;
        }
    }
    if (e->kind == NkExprKind::Range) return kEffMatF64;
    if (e->kind == NkExprKind::Index && e->indices.size() == 1u && e->indices[0] && e->indices[0]->kind == NkExprKind::Range) {
        if (isMatType(effectiveType(e->lhs.get()))) return kEffMatF64;
    }
    if (e->kind == NkExprKind::Unary) {
        if (e->unaryOp == NkUnaryOp::TransposeConj || e->unaryOp == NkUnaryOp::TransposeNonConj
            || e->unaryOp == NkUnaryOp::Neg || e->unaryOp == NkUnaryOp::Pos) {
            const NkTypeId sub = effectiveType(e->lhs.get());
            if (isMatType(sub)) return sub;
        }
        if (e->unaryOp == NkUnaryOp::Not && isMatType(effectiveType(e->lhs.get()))) return kEffMatBool;
    }
    if (e->kind == NkExprKind::Binary) {
        const NkTypeId lt = effectiveType(e->lhs.get());
        const NkTypeId rt = effectiveType(e->rhs.get());
        if (isMatType(lt) || isMatType(rt)) {
            switch (e->binaryOp) {
            case NkBinaryOp::Eq: case NkBinaryOp::Ne: case NkBinaryOp::Lt: case NkBinaryOp::Le:
            case NkBinaryOp::Gt: case NkBinaryOp::Ge: case NkBinaryOp::ElemAnd: case NkBinaryOp::ElemOr:
                return kEffMatBool;
            default:
                return (lt == kEffMatC64 || rt == kEffMatC64) ? kEffMatC64 : kEffMatF64;
            }
        }
    }
    if (e->kind == NkExprKind::Call && e->lhs) {
        if (e->lhs->kind == NkExprKind::FieldAccess && e->lhs->lhs && e->lhs->lhs->kind == NkExprKind::Ident) {
            const keel::StringRef mn = e->lhs->lhs->strVal.as_ref();
            const keel::StringRef fn = e->lhs->strVal.as_ref();
            if (mn == "dsp" || mn == "signal") {
                if (fn == "fft" || fn == "ifft") return kEffMatC64;
                if (fn == "hann" || fn == "hamming" || fn == "blackman" || fn == "bartlett" || fn == "flattopwin" || fn == "kaiser")
                    return kEffMatF64;
            }
        }
        if (e->lhs->kind == NkExprKind::Ident) {
            const keel::StringRef fn = e->lhs->strVal.as_ref();
            if (fn == "zeros" || fn == "ones" || fn == "rand" || fn == "randn" || fn == "eye") return kEffMatF64;
            if (!e->argRows.empty() && !e->argRows[0].args.empty()) {
                const NkTypeId a0 = effectiveType(e->argRows[0].args[0].value.get());
                if (isMatType(a0) && (fn == "sin" || fn == "cos" || fn == "tan" || fn == "exp" || fn == "log"
                    || fn == "log2" || fn == "log10" || fn == "sqrt" || fn == "abs"
                    || fn == "floor" || fn == "ceil" || fn == "round" || fn == "real" || fn == "imag"))
                    return kEffMatF64;
            }
        }
    }
    const auto *info = exprInfo(e);
    return (info && info->type != kNkTypeInvalid) ? info->type : kNkTypeAny;
}

keel::String NkEmitCtx::cppType(NkTypeId id, bool stripRef) const {
    if (id == kEffMatF64)  return keel::String::from("rt::Tensor<keel::f64>");
    if (id == kEffMatC64)  return keel::String::from("rt::Tensor<rt::c128>");
    if (id == kEffMatBool) return keel::String::from("rt::Tensor<bool>");
    if (id == kNkTypeInvalid || !plan.prog) return keel::String::from("keel::f64");
    const NkTypePool &types = plan.prog->types;
    const NkSemType &t = types.get(id);
    switch (t.kind) {
    case NkSemTypeKind::Void:  return keel::String::from("void");
    case NkSemTypeKind::Never: return keel::String::from("void");
    case NkSemTypeKind::Bool:  return keel::String::from("bool");
    case NkSemTypeKind::Str:   return keel::String::from("keel::String");
    case NkSemTypeKind::I8: case NkSemTypeKind::I16: case NkSemTypeKind::I32: case NkSemTypeKind::I64:
    case NkSemTypeKind::U8: case NkSemTypeKind::U16: case NkSemTypeKind::U32: case NkSemTypeKind::U64:
    case NkSemTypeKind::F32: case NkSemTypeKind::F64: case NkSemTypeKind::C32: case NkSemTypeKind::C64:
        return nkCppScalar(id);
    case NkSemTypeKind::ErrorStruct: return keel::String::from("rt::NkError");
    case NkSemTypeKind::Mat: {
        const keel::String el = (t.elemType == kNkTypeInvalid || t.elemType == kNkTypeAny)
            ? keel::String::from("keel::f64") : cppType(t.elemType);
        return keel::format("rt::Tensor<{}>", el);
    }
    case NkSemTypeKind::List:  return keel::format("rt::NkList<{}>", cppType(t.elemType));
    case NkSemTypeKind::Dict:  return keel::format("rt::NkDict<{}, {}>", cppType(t.elemType), cppType(t.valType));
    case NkSemTypeKind::Range: return keel::format("rt::NkRange<{}>", cppType(t.elemType));
    case NkSemTypeKind::Opt:   return keel::format("rt::NkOpt<{}>", cppType(t.elemType));
    case NkSemTypeKind::Ref: {
        const NkSemType &in = types.get(t.elemType);
        if (in.kind == NkSemTypeKind::Fn) {
            keel::String ret = in.returnTypes.empty() ? keel::String::from("void")
                             : (in.returnTypes.size() == 1u ? cppType(in.returnTypes[0])
                                                            : const_cast<NkEmitCtx *>(this)->multiRetStructName(in.returnTypes.as_ref()));
            keel::String ps;
            for (keel::usize i = 0u; i < in.fnParams.size(); ++i) {
                if (i > 0u) ps.append(", ");
                ps.append(cppType(in.fnParams[i].type).as_ref());
            }
            return keel::format("keel::FunctionRef<{}({})>", ret, ps);
        }
        const keel::String inner = cppType(t.elemType);
        return stripRef ? inner.clone() : keel::format("{} &", inner);
    }
    case NkSemTypeKind::Box: {
        const bool *tr = plan.typeTraceable.get(t.elemType);
        const keel::String inner = cppType(t.elemType);
        return (tr && *tr) ? keel::format("keel::TraceableRc<{}>", inner)
                           : keel::format("keel::Rc<{}>", inner);
    }
    case NkSemTypeKind::Fn: {
        keel::String ret = t.returnTypes.empty() ? keel::String::from("void")
                         : (t.returnTypes.size() == 1u ? cppType(t.returnTypes[0])
                                                        : const_cast<NkEmitCtx *>(this)->multiRetStructName(t.returnTypes.as_ref()));
        keel::String ps;
        for (keel::usize i = 0u; i < t.fnParams.size(); ++i) {
            if (i > 0u) ps.append(", ");
            ps.append(cppType(t.fnParams[i].type).as_ref());
        }
        return keel::format("keel::Function<{}({})>", ret, ps);
    }
    case NkSemTypeKind::Enum:
        if (const keel::usize *ei = plan.enumIdx.get(id)) return plan.enums[*ei].cppName.clone();
        return keel::String::from("keel::i32");
    case NkSemTypeKind::Struct:
        if (const keel::usize *si = plan.structIdx.get(id)) return plan.structs[*si].cppName.clone();
        return keel::String::from("rt::NkError");
    case NkSemTypeKind::ExtHandle:
        return nkEmitExtHandleCppType(*this, t);
    default:
        return keel::String::from("keel::f64");
    }
}

static NkTypeId lookupScalarTypeName(keel::StringRef nm) noexcept {
    if (nm == "bool") return kNkTypeBool;
    if (nm == "str")  return kNkTypeStr;
    if (nm == "i8")   return kNkTypeI8;
    if (nm == "i16")  return kNkTypeI16;
    if (nm == "i32")  return kNkTypeI32;
    if (nm == "i64")  return kNkTypeI64;
    if (nm == "u8")   return kNkTypeU8;
    if (nm == "u16")  return kNkTypeU16;
    if (nm == "u32")  return kNkTypeU32;
    if (nm == "u64")  return kNkTypeU64;
    if (nm == "f32")  return kNkTypeF32;
    if (nm == "f64")  return kNkTypeF64;
    if (nm == "c32")  return kNkTypeC32;
    if (nm == "c64")  return kNkTypeC64;
    return kNkTypeInvalid;
}

static bool lookupMonoTypeOrDim(const NkResolvedProgram &prog, const NkMonomorphInst *mono,
                                keel::StringRef nm, NkTypeId &outTy, NkShapeDim &outDim,
                                bool &isDim) noexcept {
    isDim = false;
    if (!mono || mono->originModuleId >= prog.modules.size()) return false;
    const auto &om = prog.modules[mono->originModuleId];
    const keel::Array<NkTypeParam> *ownerTp = nullptr;
    const keel::Array<NkTypeParam> *fnTp = nullptr;
    if (mono->originMethodIdx != kNkInvalidId && mono->ownerStructType != kNkTypeInvalid) {
        const auto &si = prog.types.structInfo(prog.types.get(mono->ownerStructType).defIdx);
        if (si.defStmtIdx < om.parse.module.items.size() && om.parse.module.items[si.defStmtIdx]) {
            const NkStmt *sd = om.parse.module.items[si.defStmtIdx].get();
            ownerTp = &sd->typeParams;
            if (mono->originMethodIdx < sd->structMethods.size())
                fnTp = &sd->structMethods[mono->originMethodIdx].typeParams;
        }
    } else if (mono->originSymId < om.symbols.size()) {
        const auto &sym = om.symbols[mono->originSymId];
        if (sym.declStmtIdx < om.parse.module.items.size() && om.parse.module.items[sym.declStmtIdx])
            fnTp = &om.parse.module.items[sym.declStmtIdx]->typeParams;
    }
    const keel::usize ownerN = ownerTp ? ownerTp->size() : 0u;
    if (ownerTp) {
        for (keel::usize i = 0u; i < ownerTp->size(); ++i) {
            if ((*ownerTp)[i].name == nm) {
                if (i < mono->typeArgs.size() && mono->typeArgs[i] != kNkTypeInvalid) {
                    outTy = mono->typeArgs[i];
                    return true;
                }
                if (i < mono->dimArgs.size()) {
                    outDim = mono->dimArgs[i];
                    isDim = true;
                    return true;
                }
            }
        }
    }
    if (fnTp) {
        for (keel::usize i = 0u; i < fnTp->size(); ++i) {
            if ((*fnTp)[i].name == nm) {
                const keel::usize idx = ownerN + i;
                if (idx < mono->typeArgs.size() && mono->typeArgs[idx] != kNkTypeInvalid) {
                    outTy = mono->typeArgs[idx];
                    return true;
                }
                if (idx < mono->dimArgs.size()) {
                    outDim = mono->dimArgs[idx];
                    isDim = true;
                    return true;
                }
            }
        }
    }
    return false;
}

NkTypeId NkEmitCtx::resolveTypeAst(const NkType *t) const {
    if (!t || !plan.prog) return kNkTypeInvalid;
    NkTypePool &types = plan.prog->types;
    if (t->kind == NkTypeKind::NoneType) return kNkTypeNone;
    if (t->kind == NkTypeKind::Ref) {
        const NkTypeId inner = resolveTypeAst(t->innerType.get());
        return inner != kNkTypeInvalid ? types.makeRef(inner, false) : kNkTypeInvalid;
    }
    if (t->kind == NkTypeKind::Fn) {
        keel::Array<NkSemFnParam> fps;
        for (const auto &p : t->fnParams) {
            NkSemFnParam fp;
            fp.name = p.name.clone();
            fp.type = resolveTypeAst(p.type.get());
            fps.push_back(keel::move(fp));
        }
        keel::SmallArray<NkTypeId, 2> rts;
        for (const auto &r : t->returnTypes) rts.push_back(resolveTypeAst(r.get()));
        return types.makeFn(fps.as_ref(), rts.as_ref(), !t->hasExplicitParams);
    }
    if (t->path.empty()) return kNkTypeInvalid;
    if (t->path.size() == 2u && mod) {
        if (const NkSymbolId *msid = mod->allTopSymbols.get(t->path[0].as_ref());
            msid && *msid < mod->symbols.size()) {
            const NkSymbol &ms = mod->symbols[*msid];
            if (ms.kind == NkSymbolKind::ModuleImport && ms.targetModuleId < plan.prog->modules.size()) {
                const NkResolvedModule &dep = plan.prog->modules[ms.targetModuleId];
                if (const NkSymbolId *es = dep.exports.get(t->path[1].as_ref());
                    es && *es < dep.symbols.size()) {
                    return dep.symbols[*es].type;
                }
            }
        }
        return kNkTypeInvalid;
    }
    const keel::StringRef nm = t->path[0].as_ref();
    if (mono) {
        NkTypeId mTy = kNkTypeInvalid;
        NkShapeDim mDim{};
        bool isDim = false;
        if (lookupMonoTypeOrDim(*plan.prog, mono, nm, mTy, mDim, isDim) && !isDim)
            return mTy;
    }
    if (nm == "any")   return kNkTypeAny;
    if (nm == "void")  return kNkTypeVoid;
    if (nm == "Error") return kNkTypeErrorStruct;
    const NkTypeId sc = lookupScalarTypeName(nm);
    if (sc != kNkTypeInvalid) return sc;
    if (nm == "opt" && !t->args.empty() && t->args[0].kind == NkTypeOrDimKind::Type) {
        const NkTypeId el = resolveTypeAst(t->args[0].typeArg.get());
        return el != kNkTypeInvalid ? types.makeOpt(el) : kNkTypeInvalid;
    }
    if (nm == "list" && !t->args.empty() && t->args[0].kind == NkTypeOrDimKind::Type) {
        const NkTypeId el = resolveTypeAst(t->args[0].typeArg.get());
        return el != kNkTypeInvalid ? types.makeList(el) : kNkTypeInvalid;
    }
    if (nm == "dict" && t->args.size() >= 2u
        && t->args[0].kind == NkTypeOrDimKind::Type && t->args[1].kind == NkTypeOrDimKind::Type) {
        const NkTypeId k = resolveTypeAst(t->args[0].typeArg.get());
        const NkTypeId v = resolveTypeAst(t->args[1].typeArg.get());
        return (k != kNkTypeInvalid && v != kNkTypeInvalid) ? types.makeDict(k, v) : kNkTypeInvalid;
    }
    if (nm == "box" && !t->args.empty() && t->args[0].kind == NkTypeOrDimKind::Type) {
        const NkTypeId el = resolveTypeAst(t->args[0].typeArg.get());
        return el != kNkTypeInvalid ? types.makeBox(el) : kNkTypeInvalid;
    }
    if (nm == "range" && !t->args.empty() && t->args[0].kind == NkTypeOrDimKind::Type) {
        const NkTypeId el = resolveTypeAst(t->args[0].typeArg.get());
        return el != kNkTypeInvalid ? types.makeRange(el) : kNkTypeInvalid;
    }
    if (nm == "iter" && !t->args.empty() && t->args[0].kind == NkTypeOrDimKind::Type) {
        const NkTypeId el = resolveTypeAst(t->args[0].typeArg.get());
        return el != kNkTypeInvalid ? types.makeIter(el) : kNkTypeInvalid;
    }
    if (nm == "mat") {
        NkTypeId el = kNkTypeAny;
        if (!t->args.empty() && t->args[0].kind == NkTypeOrDimKind::Type) {
            const NkTypeId pel = resolveTypeAst(t->args[0].typeArg.get());
            if (pel != kNkTypeInvalid) el = pel;
        }
        keel::SmallArray<NkShapeDim, 4> dims;
        for (keel::usize i = 1u; i < t->args.size(); ++i) {
            const auto &a = t->args[i];
            if (a.kind == NkTypeOrDimKind::IntDim) {
                dims.push_back({NkShapeDimKind::Fixed, keel::as<keel::i64>(a.intDim), 0u});
            } else if (a.kind == NkTypeOrDimKind::Wildcard) {
                dims.push_back({NkShapeDimKind::Dynamic, -1, 0u});
            } else if (a.kind == NkTypeOrDimKind::Type && a.typeArg && a.typeArg->kind == NkTypeKind::Named
                       && a.typeArg->path.size() == 1u) {
                const keel::StringRef dnm = a.typeArg->path[0].as_ref();
                NkTypeId mTy = kNkTypeInvalid;
                NkShapeDim mDim{};
                bool isDim = false;
                if (mono && lookupMonoTypeOrDim(*plan.prog, mono, dnm, mTy, mDim, isDim) && isDim) {
                    dims.push_back(mDim);
                } else if (mod) {
                    if (const NkSymbolId *csid = mod->allTopSymbols.get(dnm);
                        csid && *csid < mod->symbols.size()) {
                        const NkSymbol &cs = mod->symbols[*csid];
                        if (cs.kind == NkSymbolKind::ModuleConst && cs.constVal.kind == NkConstKind::Int
                            && cs.constVal.i64Val >= 0) {
                            dims.push_back({NkShapeDimKind::Fixed, cs.constVal.i64Val, 0u});
                        } else {
                            dims.push_back({NkShapeDimKind::Dynamic, -1, 0u});
                        }
                    } else {
                        dims.push_back({NkShapeDimKind::Dynamic, -1, 0u});
                    }
                } else {
                    dims.push_back({NkShapeDimKind::Dynamic, -1, 0u});
                }
            } else {
                dims.push_back({NkShapeDimKind::Dynamic, -1, 0u});
            }
        }
        return types.makeMat(el, dims.as_ref());
    }
    if (mod) {
        if (const NkSymbolId *sid = mod->allTopSymbols.get(nm); sid && *sid < mod->symbols.size()) {
            const NkSymbol &sym = mod->symbols[*sid];
            if (sym.kind == NkSymbolKind::StructType || sym.kind == NkSymbolKind::EnumType
                || sym.kind == NkSymbolKind::TypeAlias) {
                return sym.type;
            }
        }
    }
    return kNkTypeInvalid;
}

keel::String NkEmitCtx::wrapShapeCheck(keel::StringRef expr, NkTypeId targetTy) {
    if (!plan.prog || targetTy == kNkTypeInvalid || targetTy >= plan.prog->types.typeCount())
        return keel::String::from(expr);
    const NkSemType &t = plan.prog->types.get(targetTy);
    if (t.kind != NkSemTypeKind::Mat || t.dims.size() < 2u)
        return keel::String::from(expr);
    bool needsCheck = (t.dims.size() >= 3u);
    keel::String dimsCsv;
    for (keel::usize k = 0u; k < t.dims.size(); ++k) {
        if (k > 0u) dimsCsv.append(", ");
        if (t.dims[k].kind == NkShapeDimKind::Fixed && t.dims[k].fixedVal >= 0) {
            needsCheck = true;
            keel::format_into(dimsCsv, "{}LL", t.dims[k].fixedVal);
        } else {
            dimsCsv.append("-1LL");
        }
    }
    if (!needsCheck) return keel::String::from(expr);
    return keel::format(
        "[&]() {{ auto _sc = {}; const keel::i64 _ed[] = {{{}}}; rt::nkCheckShape(_sc, {}u, _ed); return _sc; }}()",
        expr, dimsCsv, t.dims.size());
}

void nkEmitAllTypes(NkEmitCtx &ctx) {
    const NkTypePool &types = ctx.plan.prog->types;

    // 1. Enums + NkEnumMeta specializations in numkit::codegen::rt
    for (const auto &em : ctx.plan.enums) {
        const auto &ei = types.enumInfo(types.get(em.typeId).defIdx);
        const bool isUns = types.isUnsignedInt(ei.underlyingIntType);
        ctx.line(keel::format("enum class {} : {} {{", em.cppName, em.baseCpp));
        ++ctx.indent;
        for (const auto &ev : ei.variants) {
            const keel::String vn = nkSanitizeIdent(ev.name.as_ref());
            if (isUns) ctx.line(keel::format("{} = {}ULL,", vn, ev.unsignedBits));
            else ctx.line(keel::format("{} = {},", vn, ev.signedVal));
        }
        --ctx.indent;
        ctx.line("};");
    }
    if (!ctx.plan.enums.empty()) {
        ctx.line("namespace numkit::codegen::rt {");
        for (const auto &em : ctx.plan.enums) {
            const auto &ei = types.enumInfo(types.get(em.typeId).defIdx);
            const bool isUns = types.isUnsignedInt(ei.underlyingIntType);
            ctx.line(keel::format("template <> struct NkEnumMeta<{}> {{", em.cppName));
            ++ctx.indent;
            ctx.line(keel::format("static keel::StringRef toName({} v) noexcept {{", em.cppName));
            ++ctx.indent;
            ctx.line("switch (v) {");
            for (const auto &ev : ei.variants)
                ctx.line(keel::format("case {}::{}: return {};", em.cppName, nkSanitizeIdent(ev.name.as_ref()), nkEscapeStr(ev.name.as_ref())));
            ctx.line("} return {};");
            --ctx.indent;
            ctx.line("}");
            ctx.line(keel::format("static {} fromName(keel::StringRef s) {{", em.cppName));
            ++ctx.indent;
            for (const auto &ev : ei.variants)
                ctx.line(keel::format("if (s == {}) return {}::{};", nkEscapeStr(ev.name.as_ref()), em.cppName, nkSanitizeIdent(ev.name.as_ref())));
            ctx.line("nkThrow(\"nk:json_invalid_enum\", \"Unknown enum variant\");");
            --ctx.indent;
            ctx.line("}");
            ctx.line(keel::format("static {} fromInt({} raw) {{", em.cppName, em.baseCpp));
            ++ctx.indent;
            for (const auto &ev : ei.variants) {
                if (isUns) ctx.line(keel::format("if (raw == {}ULL) return {}::{};", ev.unsignedBits, em.cppName, nkSanitizeIdent(ev.name.as_ref())));
                else ctx.line(keel::format("if (raw == {}) return {}::{};", ev.signedVal, em.cppName, nkSanitizeIdent(ev.name.as_ref())));
            }
            ctx.line("nkThrow(\"nk:bin_invalid_enum\", \"Invalid enum discriminant\");");
            --ctx.indent;
            ctx.line("}");
            --ctx.indent;
            ctx.line("};");
        }
        ctx.line("}");
    }

    // 2. Struct forward declarations
    for (const auto &sm : ctx.plan.structs) ctx.line(keel::format("struct {};", sm.cppName));

    // 3. Struct definitions with fields, equality, trace, json, and bin hooks
    for (const auto &sm : ctx.plan.structs) {
        const auto &si = types.structInfo(types.get(sm.typeId).defIdx);
        const NkStmt *defStmt = nullptr;
        if (si.moduleId < ctx.plan.prog->modules.size()) {
            const auto &rm = ctx.plan.prog->modules[si.moduleId];
            if (si.defStmtIdx < rm.parse.module.items.size()) defStmt = rm.parse.module.items[si.defStmtIdx].get();
        }
        ctx.line(keel::format("struct {} {{", sm.cppName));
        ++ctx.indent;
        for (keel::usize fi = 0u; fi < si.fields.size(); ++fi) {
            const auto &f = si.fields[fi];
            keel::String defInit;
            if (defStmt && fi < defStmt->structFields.size() && defStmt->structFields[fi].defaultExpr) {
                const NkExpr *de = defStmt->structFields[fi].defaultExpr.get();
                if (de->kind == NkExprKind::IntLit || de->kind == NkExprKind::FloatLit
                    || de->kind == NkExprKind::BoolLit || de->kind == NkExprKind::StringLit
                    || de->kind == NkExprKind::NoneLit
                    || (de->kind == NkExprKind::Unary && de->lhs
                        && (de->lhs->kind == NkExprKind::IntLit || de->lhs->kind == NkExprKind::FloatLit))) {
                    defInit = keel::format(" = {}", nkEmitExpr(ctx, de));
                }
            }
            ctx.line(keel::format("{} {}{};", ctx.cppType(f.type), nkSanitizeIdent(f.name.as_ref()), defInit));
        }
        if (sm.hasEq) {
            ctx.line(keel::format("bool operator==(const {} &_o) const noexcept {{", sm.cppName));
            ++ctx.indent;
            if (si.fields.empty()) {
                ctx.line("keel::unused(_o); return true;");
            } else {
                keel::String cond;
                for (keel::usize i = 0u; i < si.fields.size(); ++i) {
                    if (i > 0u) cond.append(" && ");
                    const keel::String fn = nkSanitizeIdent(si.fields[i].name.as_ref());
                    keel::format_into(cond, "rt::nkValEq({}, _o.{})", fn, fn);
                }
                ctx.line(keel::format("return {};", cond));
            }
            --ctx.indent;
            ctx.line("}");
            ctx.line(keel::format("bool operator!=(const {} &_o) const noexcept {{ return !(*this == _o); }}", sm.cppName));
        }
        if (sm.isTraceable) {
            ctx.line("void nk_trace(keel::RcTraceVisitor &_v) noexcept {");
            ++ctx.indent;
            for (const auto &f : si.fields)
                ctx.line(keel::format("_v.trace_value({});", nkSanitizeIdent(f.name.as_ref())));
            --ctx.indent;
            ctx.line("}");
        }
        if (sm.isJson && ctx.plan.usesJson) {
            ctx.line(keel::format("static void nk_json_write(rt::NkJsonWriteCtx &_jc, const {} &_x) {{", sm.cppName));
            ++ctx.indent;
            ctx.line("_jc.w.begin_object();");
            for (const auto &f : si.fields) {
                const keel::String fn = nkSanitizeIdent(f.name.as_ref());
                ctx.line(keel::format("_jc.w.key({}); rt::nkJsonWrite(_jc, _x.{});", nkEscapeStr(f.name.as_ref()), fn));
            }
            ctx.line("_jc.w.end_object();");
            --ctx.indent;
            ctx.line("}");
            ctx.line(keel::format("static {} nk_json_read(keel::json::ValueView _jv) {{", sm.cppName));
            ++ctx.indent;
            ctx.line("if (!_jv.is_object()) rt::nkThrow(\"nk:json_type_mismatch\", \"Expected JSON object\");");
            ctx.line(keel::format("{} _out{{}};", sm.cppName));
            for (const auto &f : si.fields) {
                const keel::String fn = nkSanitizeIdent(f.name.as_ref());
                const keel::String ft = ctx.cppType(f.type);
                const bool isOpt = (types.get(f.type).kind == NkSemTypeKind::Opt);
                ctx.line(keel::format("if (const auto _m = _jv[{}]; _m.exists()) _out.{} = rt::NkJsonReader<{}>::read(_m);",
                                      nkEscapeStr(f.name.as_ref()), fn, ft));
                if (!isOpt && !f.hasDefault)
                    ctx.line(keel::format("else rt::nkThrow(\"nk:json_missing_field\", {});",
                                          nkEscapeStr(keel::format("Missing JSON field '{}'", f.name))));
            }
            ctx.line("return _out;");
            --ctx.indent;
            ctx.line("}");
        }
        if (sm.isBinPod && ctx.plan.usesBin) {
            ctx.line("static keel::usize nk_bin_align_c() noexcept {");
            ++ctx.indent;
            ctx.line("keel::usize _ma = 1u;");
            for (const auto &f : si.fields)
                ctx.line(keel::format("{ const keel::usize _fa = rt::nkBinAlignOf<{}>(rt::NkBinAlign::C); if (_fa > _ma) _ma = _fa; }", ctx.cppType(f.type)));
            ctx.line("return _ma;");
            --ctx.indent;
            ctx.line("}");
            ctx.line(keel::format("static void nk_bin_pack(keel::Array<keel::u8> &_bo, const {} &_x, rt::NkBinEndian _e, rt::NkBinAlign _a) {{", sm.cppName));
            ++ctx.indent;
            ctx.line("const keel::usize _base = _bo.size(); keel::usize _ma = 1u;");
            for (const auto &f : si.fields) {
                const keel::String fn = nkSanitizeIdent(f.name.as_ref());
                const keel::String ft = ctx.cppType(f.type);
                ctx.line(keel::format("if (_a == rt::NkBinAlign::C) {{ const keel::usize _fa = rt::nkBinAlignOf<{}>(_a); if (_fa > _ma) _ma = _fa; const keel::usize _al = _base + rt::nkBinAlignUp(_bo.size() - _base, _fa); while (_bo.size() < _al) _bo.push_back(0u); }}", ft));
                ctx.line(keel::format("rt::nkBinWrite(_bo, _x.{}, _e, _a);", fn));
            }
            ctx.line("if (_a == rt::NkBinAlign::C) { const keel::usize _tl = _base + rt::nkBinAlignUp(_bo.size() - _base, _ma); while (_bo.size() < _tl) _bo.push_back(0u); }");
            --ctx.indent;
            ctx.line("}");
            ctx.line(keel::format("static {} nk_bin_unpack(const keel::u8 *_bs, keel::usize _bl, keel::usize &_bo, rt::NkBinEndian _e, rt::NkBinAlign _a) {{", sm.cppName));
            ++ctx.indent;
            ctx.line(keel::format("{} _out{{}}; const keel::usize _base = _bo; keel::usize _ma = 1u;", sm.cppName));
            for (const auto &f : si.fields) {
                const keel::String fn = nkSanitizeIdent(f.name.as_ref());
                const keel::String ft = ctx.cppType(f.type);
                ctx.line(keel::format("if (_a == rt::NkBinAlign::C) {{ const keel::usize _fa = rt::nkBinAlignOf<{}>(_a); if (_fa > _ma) _ma = _fa; const keel::usize _al = _base + rt::nkBinAlignUp(_bo - _base, _fa); if (_al > _bl) rt::nkThrow(\"nk:bin_eof\", \"Unexpected EOF in padding\"); _bo = _al; }}", ft));
                ctx.line(keel::format("_out.{} = rt::nkBinReadAny<{}>(_bs, _bl, _bo, _e, _a);", fn, ft));
            }
            ctx.line("if (_a == rt::NkBinAlign::C) { const keel::usize _tl = _base + rt::nkBinAlignUp(_bo - _base, _ma); if (_tl > _bl) rt::nkThrow(\"nk:bin_eof\", \"Unexpected EOF in tail padding\"); _bo = _tl; }");
            ctx.line("return _out;");
            --ctx.indent;
            ctx.line("}");
        }
        nkEmitStructTaskFfiHooks(ctx, si, sm);
        --ctx.indent;
        ctx.line("};");
    }
}

void nkEmitStructMethodsDecl(NkEmitCtx &ctx) {
    for (const auto &fm : ctx.plan.fns) {
        if (!fm.isReachable) continue;
        nkEmitFnBody(ctx, fm, false);
    }
}

} // namespace numkit::codegen::nk
