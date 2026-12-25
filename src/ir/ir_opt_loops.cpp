// codegen/src/ir/ir_opt_loops.cpp — loop-invariant bounds & COW pointer hoisting
// for unit-stride ForRange loops (`for k = 1:n`), plus dead zero-fill elimination.

#include "ir_internal.hpp"

#include <keel/array.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>

namespace numkit::codegen::ir_detail {

namespace {

struct TensorUse {
    ValueType elemType                 = ValueType::DOUBLE;
    bool      hasRead                  = false;
    bool      hasWrite                 = false;
    bool      hasUncondWrite           = false;
    bool      hasUncondReadBeforeWrite = false;
    bool      hasCondReadBeforeWrite   = false;
    bool      disqualified             = false;
};

using TensorUseMap = keel::HashMap<keel::String, TensorUse>;

bool isUnitLit(const IrExpr *ex) noexcept
{
    return ex && ex->kind == IrExprKind::NumberLit && ex->f64Val == 1.0;
}

bool isVarRef(const IrExpr *ex, keel::StringRef name) noexcept
{
    return ex && ex->kind == IrExprKind::VarRef && ex->strVal == name;
}

bool sameSimpleStopExpr(const IrExpr *a, const IrExpr *b) noexcept
{
    if (!a || !b || a->kind != b->kind) return false;
    if (a->kind == IrExprKind::NumberLit) return a->f64Val == b->f64Val;
    if (a->kind == IrExprKind::VarRef) return a->strVal == b->strVal;
    return false;
}

void disqualifyIfKnown(TensorUseMap &uses, keel::StringRef name)
{
    if (TensorUse *u = uses.get(name))
        u->disqualified = true;
}

void scanExprUses(const IrExpr *ex, keel::StringRef loopVar, bool uncond, TensorUseMap &uses)
{
    if (!ex) return;
    if (ex->kind == IrExprKind::IndexRead && ex->indexForm == IndexForm::LinearScalar
        && ex->args.size() == 2u && ex->args[0u] && ex->args[0u]->kind == IrExprKind::VarRef
        && isVarRef(ex->args[1u].get(), loopVar)) {
        if (TensorUse *u = uses.get(ex->args[0u]->strVal)) {
            u->hasRead = true;
            if (!u->hasUncondWrite) {
                if (uncond) u->hasUncondReadBeforeWrite = true;
                else u->hasCondReadBeforeWrite = true;
            }
            return;
        }
    }
    if (ex->kind == IrExprKind::VarRef) {
        disqualifyIfKnown(uses, ex->strVal);
        return;
    }
    if (ex->kind == IrExprKind::BinaryOp
        && (ex->strVal == "&&" || ex->strVal == "||")
        && ex->args.size() == 2u) {
        scanExprUses(ex->args[0u].get(), loopVar, uncond, uses);
        scanExprUses(ex->args[1u].get(), loopVar, /*uncond=*/false, uses);
        return;
    }
    for (const auto &a : ex->args) scanExprUses(a.get(), loopVar, uncond, uses);
    for (const auto &row : ex->grid) {
        for (const auto &el : row) scanExprUses(el.get(), loopVar, uncond, uses);
    }
}

bool scanStmtUses(const IrStmt *st, keel::StringRef loopVar, bool isTopLevel,
                  TensorUseMap &uses)
{
    if (!st) return true;
    switch (st->kind) {
    case IrStmtKind::Break:
    case IrStmtKind::Return:
    case IrStmtKind::TryCatch:
        return false;

    case IrStmtKind::Block:
        for (const auto &c : st->stmts) {
            if (!scanStmtUses(c.get(), loopVar, isTopLevel, uses)) return false;
        }
        return true;

    case IrStmtKind::AssignVar:
        if (st->targetCppName == loopVar) return false;
        disqualifyIfKnown(uses, st->targetCppName);
        scanExprUses(st->rhs.get(), loopVar, isTopLevel, uses);
        return true;

    case IrStmtKind::AssignIndex:
        if (st->subs.size() == 1u && st->indexForm != IndexForm::Runtime
            && isVarRef(st->subs[0u].get(), loopVar)) {
            if (TensorUse *u = uses.get(st->targetCppName)) {
                // Scan RHS BEFORE marking unconditional write so `y(k) = y(k) + 1`
                // records read-before-write accurately.
                scanExprUses(st->rhs.get(), loopVar, isTopLevel, uses);
                u->hasWrite = true;
                if (isTopLevel) u->hasUncondWrite = true;
                return true;
            }
        }
        disqualifyIfKnown(uses, st->targetCppName);
        for (const auto &s : st->subs) scanExprUses(s.get(), loopVar, isTopLevel, uses);
        scanExprUses(st->rhs.get(), loopVar, isTopLevel, uses);
        return true;

    case IrStmtKind::AssignRawPtr:
    case IrStmtKind::AssignCell:
    case IrStmtKind::AssignField:
    case IrStmtKind::AssignDynField:
    case IrStmtKind::DeleteIndex:
        disqualifyIfKnown(uses, st->targetCppName);
        scanExprUses(st->expr.get(), loopVar, isTopLevel, uses);
        for (const auto &s : st->subs) scanExprUses(s.get(), loopVar, isTopLevel, uses);
        scanExprUses(st->rhs.get(), loopVar, isTopLevel, uses);
        return true;

    case IrStmtKind::MultiAssign:
        for (const auto &lv : st->multiLhs) {
            if (lv.varCppName == loopVar) return false;
            disqualifyIfKnown(uses, lv.varCppName);
            for (const auto &s : lv.subs) scanExprUses(s.get(), loopVar, isTopLevel, uses);
        }
        scanExprUses(st->rhs.get(), loopVar, isTopLevel, uses);
        return true;

    case IrStmtKind::ExprStmt:
    case IrStmtKind::SdkStmt:
        scanExprUses(st->expr.get(), loopVar, isTopLevel, uses);
        scanExprUses(st->rhs.get(), loopVar, isTopLevel, uses);
        return true;

    case IrStmtKind::If:
        for (keel::usize i = 0u; i < st->branches.size(); ++i) {
            scanExprUses(st->branches[i].cond.get(), loopVar,
                         i == 0u ? isTopLevel : false, uses);
            if (!scanStmtUses(st->branches[i].body.get(), loopVar, /*isTopLevel=*/false, uses))
                return false;
        }
        return scanStmtUses(st->elseBody.get(), loopVar, /*isTopLevel=*/false, uses);

    case IrStmtKind::Switch:
        scanExprUses(st->expr.get(), loopVar, isTopLevel, uses);
        for (const auto &br : st->branches) {
            scanExprUses(br.cond.get(), loopVar, /*uncond=*/false, uses);
            if (!scanStmtUses(br.body.get(), loopVar, /*isTopLevel=*/false, uses)) return false;
        }
        return scanStmtUses(st->elseBody.get(), loopVar, /*isTopLevel=*/false, uses);

    case IrStmtKind::ForRange:
    case IrStmtKind::ForEachCol:
        if (st->targetCppName == loopVar) return false;
        scanExprUses(st->expr.get(), loopVar, /*uncond=*/false, uses);
        scanExprUses(st->stepExpr.get(), loopVar, /*uncond=*/false, uses);
        scanExprUses(st->stopExpr.get(), loopVar, /*uncond=*/false, uses);
        return scanStmtUses(st->elseBody.get(), loopVar, /*isTopLevel=*/false, uses);

    case IrStmtKind::While:
        scanExprUses(st->expr.get(), loopVar, /*uncond=*/false, uses);
        return scanStmtUses(st->elseBody.get(), loopVar, /*isTopLevel=*/false, uses);

    case IrStmtKind::Continue:
        return true;
    }
    return false;
}

void rewriteExpr(IrExprPtr &ex, keel::StringRef loopVar, keel::StringRef idxVar,
                 const keel::HashMap<keel::String, keel::String> &ptrMap)
{
    if (!ex) return;
    if (ex->kind == IrExprKind::IndexRead && ex->indexForm == IndexForm::LinearScalar
        && ex->args.size() == 2u && ex->args[0u] && ex->args[0u]->kind == IrExprKind::VarRef
        && isVarRef(ex->args[1u].get(), loopVar)) {
        if (const keel::String *ptrName = ptrMap.get(ex->args[0u]->strVal)) {
            auto idxRef = makeExpr(IrExprKind::VarRef, IrType::scalar(ValueType::UINT64), ex->line);
            idxRef->strVal = keel::String::from(idxVar);
            ex->kind   = IrExprKind::RawPtrRead;
            ex->strVal = ptrName->clone();
            ex->args.clear();
            ex->args.push_back(keel::move(idxRef));
            return;
        }
    }
    for (auto &a : ex->args) rewriteExpr(a, loopVar, idxVar, ptrMap);
    for (auto &row : ex->grid) {
        for (auto &el : row) rewriteExpr(el, loopVar, idxVar, ptrMap);
    }
}

void rewriteStmt(IrStmt *st, keel::StringRef loopVar, keel::StringRef idxVar,
                 const keel::HashMap<keel::String, keel::String> &ptrMap)
{
    if (!st) return;
    if (st->kind == IrStmtKind::AssignIndex && st->subs.size() == 1u
        && st->indexForm != IndexForm::Runtime && isVarRef(st->subs[0u].get(), loopVar)) {
        if (const keel::String *ptrName = ptrMap.get(st->targetCppName)) {
            rewriteExpr(st->rhs, loopVar, idxVar, ptrMap);
            st->kind          = IrStmtKind::AssignRawPtr;
            st->targetCppName = ptrName->clone();
            st->auxName       = keel::String::from(idxVar);
            st->subs.clear();
            return;
        }
    }
    rewriteExpr(st->expr, loopVar, idxVar, ptrMap);
    rewriteExpr(st->stepExpr, loopVar, idxVar, ptrMap);
    rewriteExpr(st->stopExpr, loopVar, idxVar, ptrMap);
    rewriteExpr(st->rhs, loopVar, idxVar, ptrMap);
    for (auto &s : st->subs) rewriteExpr(s, loopVar, idxVar, ptrMap);
    for (auto &lv : st->multiLhs) {
        for (auto &s : lv.subs) rewriteExpr(s, loopVar, idxVar, ptrMap);
    }
    for (auto &c : st->stmts) rewriteStmt(c.get(), loopVar, idxVar, ptrMap);
    for (auto &br : st->branches) {
        rewriteExpr(br.cond, loopVar, idxVar, ptrMap);
        rewriteStmt(br.body.get(), loopVar, idxVar, ptrMap);
    }
    rewriteStmt(st->elseBody.get(), loopVar, idxVar, ptrMap);
}

bool exprRefsVar(const IrExpr *ex, keel::StringRef name) noexcept
{
    if (!ex) return false;
    if (ex->kind == IrExprKind::VarRef && ex->strVal == name) return true;
    for (const auto &a : ex->args) if (exprRefsVar(a.get(), name)) return true;
    for (const auto &row : ex->grid) {
        for (const auto &el : row) if (exprRefsVar(el.get(), name)) return true;
    }
    return false;
}

bool stmtRefsVar(const IrStmt *st, keel::StringRef name) noexcept
{
    if (!st) return false;
    if (st->kind == IrStmtKind::AssignVar && st->targetCppName == name) return true;
    if (exprRefsVar(st->expr.get(), name) || exprRefsVar(st->stepExpr.get(), name)
        || exprRefsVar(st->stopExpr.get(), name) || exprRefsVar(st->rhs.get(), name))
        return true;
    for (const auto &s : st->subs) if (exprRefsVar(s.get(), name)) return true;
    for (const auto &lv : st->multiLhs) {
        if (lv.varCppName == name) return true;
        for (const auto &s : lv.subs) if (exprRefsVar(s.get(), name)) return true;
    }
    for (const auto &c : st->stmts) if (stmtRefsVar(c.get(), name)) return true;
    for (const auto &br : st->branches) {
        if (exprRefsVar(br.cond.get(), name) || stmtRefsVar(br.body.get(), name)) return true;
    }
    return stmtRefsVar(st->elseBody.get(), name);
}

bool isDtypeArg(const IrExpr *ex) noexcept
{
    if (!ex || ex->kind != IrExprKind::StringLit) return false;
    const keel::StringRef s = ex->strVal;
    return s == "double" || s == "single" || s == "logical"
        || s == "int8" || s == "int16" || s == "int32" || s == "int64"
        || s == "uint8" || s == "uint16" || s == "uint32" || s == "uint64";
}

void tryEliminateDeadZeroFill(IrStmt *block, keel::usize loopIdx)
{
    const IrStmt *loop = block->stmts[loopIdx].get();
    if (!loop || loop->kind != IrStmtKind::ForRange || loop->loopIdxCppName.empty()) return;

    for (const auto &ha : loop->hoistedArrays) {
        if (!ha.isWrite || ha.checkReadBounds) continue;
        keel::usize k = loopIdx;
        while (k > 0u) {
            --k;
            IrStmt *cand = block->stmts[k].get();
            if (!cand) continue;
            if (cand->kind == IrStmtKind::AssignVar && cand->targetCppName == ha.varCppName) {
                if (cand->rhs && cand->rhs->kind == IrExprKind::BuiltinCall
                    && cand->rhs->strVal == "zeros") {
                    const keel::usize nArgs = cand->rhs->args.size();
                    const bool hasDtype = (nArgs == 3u && isDtypeArg(cand->rhs->args[2u].get()));
                    if (nArgs == 2u || hasDtype) {
                        const IrExpr *d0 = cand->rhs->args[0u].get();
                        const IrExpr *d1 = cand->rhs->args[1u].get();
                        const IrExpr *matchExpr = nullptr;
                        if (isUnitLit(d0) && sameSimpleStopExpr(d1, loop->stopExpr.get()))
                            matchExpr = d1;
                        else if (isUnitLit(d1) && sameSimpleStopExpr(d0, loop->stopExpr.get()))
                            matchExpr = d0;
                        if (matchExpr) {
                            bool clobbered = false;
                            if (matchExpr->kind == IrExprKind::VarRef) {
                                for (keel::usize m = k + 1u; m < loopIdx; ++m) {
                                    const IrStmt *mid = block->stmts[m].get();
                                    if (mid && mid->kind == IrStmtKind::AssignVar
                                        && mid->targetCppName == matchExpr->strVal) {
                                        clobbered = true;
                                        break;
                                    }
                                }
                            }
                            if (!clobbered)
                                cand->rhs->strVal = keel::String::from("uninit");
                        }
                    }
                }
                break;
            }
            if (cand->kind != IrStmtKind::AssignVar || stmtRefsVar(cand, ha.varCppName))
                break;
        }
    }
}

void optimizeStmt(IrStmt *st, const IrFunction &fn, keel::usize &seq)
{
    if (!st) return;
    for (auto &c : st->stmts) optimizeStmt(c.get(), fn, seq);
    for (auto &br : st->branches) optimizeStmt(br.body.get(), fn, seq);
    optimizeStmt(st->elseBody.get(), fn, seq);

    if (st->kind == IrStmtKind::Block) {
        for (keel::usize j = 0u; j < st->stmts.size(); ++j)
            tryEliminateDeadZeroFill(st, j);
        return;
    }

    if (st->kind != IrStmtKind::ForRange || !st->elseBody || !st->stopExpr) return;
    if (!isUnitLit(st->expr.get()) || (st->stepExpr && !isUnitLit(st->stepExpr.get()))) return;

    TensorUseMap uses;
    for (const auto &v : fn.params) {
        if (v.type.isTensor()) {
            TensorUse u;
            u.elemType = v.type.elemType;
            uses.put(v.cppName.clone(), u);
        }
    }
    for (const auto &v : fn.locals) {
        if (v.type.isTensor() && !uses.contains(v.cppName)) {
            TensorUse u;
            u.elemType = v.type.elemType;
            uses.put(v.cppName.clone(), u);
        }
    }
    if (uses.size() == 0u) return;

    if (!scanStmtUses(st->elseBody.get(), st->targetCppName, /*isTopLevel=*/true, uses))
        return;

    keel::Array<keel::String> names;
    for (auto [name, u] : uses) {
        if (u.disqualified) continue;
        if (!u.hasRead && !u.hasWrite) continue;
        if (u.hasCondReadBeforeWrite) continue;
        if (u.hasWrite && !u.hasUncondWrite) continue;
        names.push_back(name.clone());
    }
    if (names.empty()) return;

    for (keel::usize i = 0u; i < names.size(); ++i) {
        for (keel::usize j = i + 1u; j < names.size(); ++j) {
            if (names[j].as_ref() < names[i].as_ref()) {
                keel::String tmp = keel::move(names[i]);
                names[i] = keel::move(names[j]);
                names[j] = keel::move(tmp);
            }
        }
    }

    const keel::String idxVar = keel::format("_hl_i_{}", seq++);
    keel::HashMap<keel::String, keel::String> ptrMap;
    st->loopIdxCppName = idxVar.clone();
    for (const auto &name : names) {
        const TensorUse *u = uses.get(name);
        if (!u) continue;
        IrHoistedArray ha;
        ha.varCppName      = name.clone();
        ha.ptrCppName      = keel::format("_hl_p_{}_{}", name, seq++);
        ha.elemType        = u->elemType;
        ha.isWrite         = u->hasWrite;
        ha.checkReadBounds = u->hasUncondReadBeforeWrite;
        ptrMap.put(name.clone(), ha.ptrCppName.clone());
        st->hoistedArrays.push_back(keel::move(ha));
    }

    rewriteStmt(st->elseBody.get(), st->targetCppName, idxVar, ptrMap);
    st->omitFloatLoopVarInBody = !stmtRefsVar(st->elseBody.get(), st->targetCppName);
}

} // namespace

void optimizeModuleLoops(IrModule &mod)
{
    keel::usize seq = 0u;
    for (auto &fn : mod.functions) {
        if (fn.body) optimizeStmt(fn.body.get(), fn, seq);
    }
}

} // namespace numkit::codegen::ir_detail
