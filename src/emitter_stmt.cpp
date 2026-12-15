// codegen/src/emitter_stmt.cpp — control-flow and statement lowering.

#include <keel/core.h>
#include <keel/exception.h>
#include "emitter_internal.hpp"

namespace numkit::codegen::detail {

void Emitter::emitFor(const ASTNode &s)
{
    if (s.children.size() != 2) unsupported("for arity");
    const ASTNode &range = *s.children[0];
    if (range.type != NodeType::COLON_EXPR)
        unsupported("for range must be a colon expression a:b / a:s:b");

    const keel::String &loopVar  = s.strValue;
    const keel::String  cLoopVar = cppIdent(loopVar);
    const ASTNode      &body     = *s.children[1];

    // Settle body types (fixpoint) so indexing / disambiguation inside the
    // loop sees loop-carried types. The loop var takes the range element
    // type (a colon range is always double scalar). The env only widens
    // between iterations, so this terminates.
    const AbstractValue iterVal{InferredType::scalar(ValueType::DOUBLE),
                                ConstVal::unknown()};
    const bool rangeNonNeg = isExprNonNeg(range, types_, reg_, classes_);
    TypeEnv cur            = types_;
    bool    converged      = false;
    for (keel::i32 i = 0; i < kMaxFixpoint; ++i) {
        TypeEnv bodyEnv = cur;
        bodyEnv.set(loopVar, iterVal);
        if (rangeNonNeg) bodyEnv.setNonNeg(loopVar, true);
        inferStmt(body, bodyEnv, reg_, nullptr, classes_);
        TypeEnv next = joinEnv(cur, bodyEnv);
        if (next == cur) {
            converged = true;
            break;
        }
        cur = next;
    }
    while (!converged) {
        TypeEnv bodyEnv = cur;
        bodyEnv.set(loopVar, iterVal);
        if (rangeNonNeg) bodyEnv.setNonNeg(loopVar, true);
        inferStmt(body, bodyEnv, reg_, nullptr, classes_);
        TypeEnv next = joinEnv(cur, bodyEnv);
        if (next == cur) {
            converged = true;
            break;
        }
        for (auto [k, av] : next.entries())
            if (!cur.has(k) || av != cur.get(k))
                cur.set(k, AbstractValue::dynamic());
    }
    cur.set(loopVar, iterVal);
    if (rangeNonNeg) cur.setNonNeg(loopVar, true);
    types_ = cur;

    // brick 6: clean-index promotion -> 0-based size_t counter (no double
    // loop var, no bounds check). Gated on analyzeOptimizations(); absent
    // the fact this falls through to the always-correct checked form.
    if (opt_.promotedLoops.contains(&s)) {
        const keel::String *saved = promotedCounter_;
        promotedCounter_          = &loopVar;
        const keel::String *bound = opt_.loopBound.get(&s);
        open("for (std::size_t " + cLoopVar + " = 0; " + cLoopVar + " < "
             + (bound ? bound->as_ref() : keel::StringRef()) + "; ++" + cLoopVar + ")");
        emitStmt(body);
        close();
        promotedCounter_ = saved;
        types_           = cur;
        return;
    }

    // Default (always correct): a double loop variable counting the colon
    // range; index sites stay bounds-checked.
    const keel::String startE = emitExpr(*range.children[0]);
    keel::String       stopE, stepE, cond;
    if (range.children.size() == 2) {
        stopE = emitExpr(*range.children[1]);
        stepE.assign("1.0");
        cond.assign("<=");
    } else if (range.children.size() == 3) {
        const ConstVal sc = inferExpr(*range.children[1], types_, reg_, classes_).constant;
        if (!sc.isKnown() || sc.value == 0.0)
            unsupported("for range step must be a known non-zero constant");
        stepE = emitExpr(*range.children[1]);
        stopE = emitExpr(*range.children[2]);
        cond.assign(sc.value > 0.0 ? "<=" : ">=");
    } else {
        unsupported("malformed colon range");
    }

    open("for (" + cLoopVar + " = " + startE + "; " + cLoopVar + " " + cond + " " + stopE
         + "; " + cLoopVar + " += " + stepE + ")");
    emitStmt(body);
    close();
    types_ = cur;
}

void Emitter::emitWhile(const ASTNode &s)
{
    if (s.children.size() != 2) unsupported("while arity");
    const ASTNode &body = *s.children[1];

    TypeEnv cur       = types_;
    bool    converged = false;
    for (keel::i32 i = 0; i < kMaxFixpoint; ++i) {
        TypeEnv bodyEnv = cur;
        inferStmt(body, bodyEnv, reg_, nullptr, classes_);
        TypeEnv next = joinEnv(cur, bodyEnv);
        if (next == cur) {
            converged = true;
            break;
        }
        cur = next;
    }
    while (!converged) {
        TypeEnv bodyEnv = cur;
        inferStmt(body, bodyEnv, reg_, nullptr, classes_);
        TypeEnv next = joinEnv(cur, bodyEnv);
        if (next == cur) {
            converged = true;
            break;
        }
        for (auto [k, av] : next.entries())
            if (!cur.has(k) || av != cur.get(k))
                cur.set(k, AbstractValue::dynamic());
    }
    types_ = cur;

    open("while (" + emitCondition(*s.children[0]) + ")");
    emitStmt(body);
    close();
    types_ = cur;
}

void Emitter::emitIf(const ASTNode &s)
{
    const TypeEnv entry = types_;
    TypeEnv merged;
    bool    have = false;
    auto    mergeIn = [&](const TypeEnv &e) {
        merged = have ? joinEnv(merged, e) : e;
        have   = true;
    };

    for (keel::usize i = 0; i < s.branches.size(); ++i) {
        types_ = entry;  // condition + body typed from the incoming env
        const keel::String cond = emitCondition(*s.branches[i].cond);
        open((i == 0 ? "if (" : "else if (") + cond + ")");
        if (s.branches[i].body) emitStmt(*s.branches[i].body);
        close();
        mergeIn(types_);
    }
    if (s.elseBranch) {
        types_ = entry;
        open("else");
        emitStmt(*s.elseBranch);
        close();
        mergeIn(types_);
    } else {
        mergeIn(entry);  // no branch taken — fall-through
    }
    types_ = have ? merged : entry;
}

void Emitter::emitSwitch(const ASTNode &s)
{
    if (s.children.empty()) unsupported("switch with no selector expression");
    const ASTNode      &sel  = *s.children[0];
    const keel::String  selArrVar = resolveArrayVar(sel);
    const bool          isCharArrSel =
        !selArrVar.empty() && arrayAt(selArrVar).dtype == ValueType::CHAR
        && !arrayAt(selArrVar).is2D && !arrayAt(selArrVar).isND;
    const AbstractValue selv = inferExpr(sel, types_, reg_, classes_);
    if (!isCharArrSel && !isUnboxableScalarType(selv.type))
        unsupported("switch selector must be an unboxed scalar or 1-D char vector");
    const keel::String tmp = "_numkit_switch" + toStr(switchCounter_++);

    const TypeEnv entry = types_;
    TypeEnv       merged;
    bool          have = false;
    auto mergeIn = [&](const TypeEnv &e) { merged = have ? joinEnv(merged, e) : e; have = true; };

    open("");  // scope the selector temp (no leak / nested-switch name collision)
    if (isCharArrSel) {
        const ArrayInfo &sa = arrayAt(selArrVar);
        line("const std::uint16_t* " + tmp + "_p = " + sa.dataExpr + ";");
        line("const std::size_t " + tmp + "_n = " + sa.lenVar + ";");
    } else {
        line("const " + cppScalarType(selv.type) + " " + tmp + " = " + emitExpr(sel) + ";");
    }

    auto eqTerm = [&](const ASTNode &v) -> keel::String {
        if (isCharArrSel) {
            if (v.type == NodeType::STRING_LITERAL || v.type == NodeType::DQSTRING_LITERAL) {
                const keel::String esc = cEscapeUtf8(v.strValue);
                return "numkit_rt::char_eq_lit(" + tmp + "_p, " + tmp + "_n, \"" + esc + "\", "
                       + toStr(v.strValue.size()) + ")";
            }
            const keel::String cArr = resolveArrayVar(v);
            if (!cArr.empty() && arrayAt(cArr).dtype == ValueType::CHAR
                && !arrayAt(cArr).is2D && !arrayAt(cArr).isND) {
                const ArrayInfo &ca = arrayAt(cArr);
                return "numkit_rt::arr_eq_1d(" + tmp + "_p, " + tmp + "_n, " + ca.dataExpr
                       + ", " + ca.lenVar + ")";
            }
            const AbstractValue vv = inferExpr(v, types_, reg_, classes_);
            if (vv.type.isConcrete() && vv.type.dtype == ValueType::CHAR && vv.type.shape.isScalar()) {
                return "(" + tmp + "_n == 1 && " + tmp + "_p[0] == " + emitExpr(v) + ")";
            }
            unsupported("switch char case value must be a string literal or 1-D char vector");
        }
        if (selv.type.dtype == ValueType::CHAR
            && (v.type == NodeType::STRING_LITERAL || v.type == NodeType::DQSTRING_LITERAL)) {
            if (v.strValue.size() != 1) return keel::String::from("false");
            return "(" + tmp + " == std::uint16_t("
                   + toStr(keel::as<keel::u32>(keel::as<keel::u8>(v.strValue[0]))) + "))";
        }
        const AbstractValue vv = inferExpr(v, types_, reg_, classes_);
        if (!isUnboxableScalarType(vv.type))
            unsupported("switch case value must be an unboxed scalar (v1)");
        return "(" + tmp + " == " + emitExpr(v) + ")";
    };

    for (keel::usize i = 0; i < s.branches.size(); ++i) {
        types_ = entry;  // each case body typed from the incoming env
        const ASTNode &caseVal = *s.branches[i].cond;
        keel::String   cond;
        if (caseVal.type == NodeType::CELL_LITERAL) {
            // `case {a,b,...}` matches the selector against ANY element. A cell
            // literal stores each row as a BLOCK child (a 1-row cell -> one row
            // block), so descend a row block to reach the elements; flatten all
            // rows (matching any element is rank-agnostic).
            auto addElem = [&](const ASTNode &el) {
                cond += (cond.empty() ? "" : " || ") + eqTerm(el);
            };
            for (const auto &child : caseVal.children) {
                if (!child) continue;
                if (child->type == NodeType::BLOCK)
                    for (const auto &el : child->children) { if (el) addElem(*el); }
                else
                    addElem(*child);
            }
            if (cond.empty()) cond.assign("false");  // `case {}` matches nothing
        } else {
            cond = eqTerm(caseVal);
        }
        open((i == 0 ? "if (" : "else if (") + cond + ")");
        if (s.branches[i].body) emitStmt(*s.branches[i].body);
        close();
        mergeIn(types_);
    }
    if (s.elseBranch) {
        types_ = entry;
        open(s.branches.empty() ? "" : "else");  // otherwise; a bare block if no cases
        emitStmt(*s.elseBranch);
        close();
        mergeIn(types_);
    } else {
        mergeIn(entry);  // no case matched — fall-through
    }
    close();  // selector-temp scope
    types_ = have ? merged : entry;
}

void Emitter::emitTry(const ASTNode &s)
{
    // try/catch -> C++ `try { <body> } catch (...) { <handler> }`. A runtime
    // error surfaces as a C++ exception, so `catch (...)` catches it. The inference
    // marks try/catch-assigned vars Dynamic (a throw mid-try leaves them uncertain
    // — sound over-approximation), so the bodies ride the Dynamic tier (bridge).
    // v1: the catch's bound exception variable (an MException object)
    // is NOT represented -> refuse a `catch err` form; a bare `catch`, or
    // `try ... end` with no catch (which silently swallows), is supported.
    if (s.children.empty()) unsupported("try with no body");
    if (!s.strValue.empty())
        unsupported("try/catch with a bound exception variable '" + s.strValue
                    + "' (MException object not represented; v1)");

    const TypeEnv entry = types_;
    TypeEnv       merged;
    bool          have = false;
    auto mergeIn = [&](const TypeEnv &e) { merged = have ? joinEnv(merged, e) : e; have = true; };

    open("try");
    emitStmt(*s.children[0]);  // try body
    close();
    mergeIn(types_);  // try ran to completion
    mergeIn(entry);   // try threw before assigning -> the incoming types

    types_ = entry;   // catch body typed from the incoming env
    open("catch (...)");
    if (s.children.size() > 1 && s.children[1]) emitStmt(*s.children[1]);
    close();
    mergeIn(types_);

    types_ = have ? merged : entry;
}

namespace {

void collectReferencedIds(const ASTNode &n, keel::HashSet<keel::String> &out)
{
    if (n.type == NodeType::IDENTIFIER && !n.strValue.empty())
        out.insert(n.strValue.clone());
    if (n.type == NodeType::FOR_STMT && !n.strValue.empty())
        out.insert(n.strValue.clone());
    if (n.type == NodeType::MULTI_ASSIGN) {
        for (const auto &rn : n.returnNames)
            if (!rn.empty()) out.insert(rn.clone());
    }
    for (const auto &c : n.children)
        if (c) collectReferencedIds(*c, out);
    for (const auto &br : n.branches) {
        if (br.cond) collectReferencedIds(*br.cond, out);
        if (br.body) collectReferencedIds(*br.body, out);
    }
    if (n.elseBranch) collectReferencedIds(*n.elseBranch, out);
}

} // namespace

bool Emitter::isTransposeSoundNonTiledStmt(const ASTNode &st) const
{
    const keel::usize permRank = permView_.size();
    auto isMatchingInputTensor = [&](const ArrayInfo &ai) -> bool {
        if (ai.isLocal) return false;
        if (ai.dtype != ValueType::DOUBLE && ai.dtype != ValueType::SINGLE) return false;
        const keel::usize rk = ai.isND ? ai.ndDims.size() : (ai.is2D ? 2u : 0u);
        return rk >= 2u && (permRank == 0u || rk == permRank);
    };

    // 1. [d1, ..., dK] = size(inArr) on an input tensor parameter.
    if (st.type == NodeType::MULTI_ASSIGN && st.lhsTargets.empty()
        && st.returnNames.size() >= 2 && !st.children.empty() && st.children[0]) {
        const ASTNode &rhs = *st.children[0];
        if (rhs.type == NodeType::CALL && rhs.children.size() == 2
            && rhs.children[0] && rhs.children[0]->type == NodeType::IDENTIFIER
            && rhs.children[0]->strValue == "size"
            && rhs.children[1] && rhs.children[1]->type == NodeType::IDENTIFIER
            && isArrayVar(rhs.children[1]->strValue)
            && !(ctx_ && ctx_->funcs && ctx_->funcs->has("size"))) {
            for (const keel::String &rn : st.returnNames)
                if (!rn.empty() && rn != "~" && isArrayVar(rn)) return false;
            const ArrayInfo &ai = arrayAt(rhs.children[1]->strValue);
            if (isMatchingInputTensor(ai))
                return true;
        }
        return false;
    }

    // 2. Identity cast `inArr = double(inArr)` / `inArr = single(inArr)` on an input parameter.
    if (st.type == NodeType::ASSIGN && st.children.size() == 2
        && st.children[0] && st.children[0]->type == NodeType::IDENTIFIER
        && isArrayVar(st.children[0]->strValue)) {
        const keel::String &nm  = st.children[0]->strValue;
        const ArrayInfo    &ai  = arrayAt(nm);
        const ASTNode      &rhs = *st.children[1];
        if (isMatchingInputTensor(ai)
            && rhs.type == NodeType::CALL && rhs.children.size() == 2
            && rhs.children[0] && rhs.children[0]->type == NodeType::IDENTIFIER
            && ((ai.dtype == ValueType::DOUBLE && rhs.children[0]->strValue == "double")
                || (ai.dtype == ValueType::SINGLE && rhs.children[0]->strValue == "single"))
            && rhs.children[1] && rhs.children[1]->type == NodeType::IDENTIFIER
            && rhs.children[1]->strValue == nm) {
            return true;
        }
        return false;
    }

    // 3. Pure scalar statement containing no array references except `size(inArr, 1..P)`
    //    or `numel(inArr)` on an input tensor parameter.
    auto hasDisallowedArrayRef = [&](auto &self, const ASTNode &n) -> bool {
        if (n.type == NodeType::CALL && !n.children.empty() && n.children[0]
            && n.children[0]->type == NodeType::IDENTIFIER) {
            const keel::StringRef fn = n.children[0]->strValue;
            if (fn == "size" && n.children.size() == 3
                && n.children[1] && n.children[1]->type == NodeType::IDENTIFIER
                && isArrayVar(n.children[1]->strValue)
                && n.children[2] && n.children[2]->type == NodeType::NUMBER_LITERAL
                && !(ctx_ && ctx_->funcs && ctx_->funcs->has("size"))) {
                const ArrayInfo &ai = arrayAt(n.children[1]->strValue);
                const keel::f64  d  = n.children[2]->numValue;
                const keel::usize di = keel::as<keel::usize>(d);
                if (isMatchingInputTensor(ai) && d >= 1.0 && keel::as<keel::f64>(di) == d
                    && di <= (permRank > 0u ? permRank : 32u))
                    return false;
            }
            if (fn == "numel" && n.children.size() == 2
                && n.children[1] && n.children[1]->type == NodeType::IDENTIFIER
                && isArrayVar(n.children[1]->strValue)
                && !(ctx_ && ctx_->funcs && ctx_->funcs->has("numel"))) {
                const ArrayInfo &ai = arrayAt(n.children[1]->strValue);
                if (isMatchingInputTensor(ai))
                    return false;
            }
        }
        if (n.type == NodeType::IDENTIFIER && isArrayVar(n.strValue))
            return true;
        for (const auto &c : n.children)
            if (c && self(self, *c)) return true;
        for (const auto &br : n.branches) {
            if (br.cond && self(self, *br.cond)) return true;
            if (br.body && self(self, *br.body)) return true;
        }
        if (n.elseBranch && self(self, *n.elseBranch)) return true;
        return false;
    };
    return !hasDisallowedArrayRef(hasDisallowedArrayRef, st);
}

bool Emitter::tryEmitColumnTiledRegion(const keel::Array<ASTNodePtr> &stmts,
                                       keel::usize startIdx,
                                       keel::usize &nextIdxOut)
{
    if (!pluginParallel_ || startIdx >= stmts.size()) return false;

    auto arrayRankOf = [](const ArrayInfo &ai) -> keel::usize {
        if (ai.isND) return ai.ndDims.size();
        if (ai.is2D) return 2u;
        return 0u;
    };

    auto stripZerosOnesTypeArgs = [](const ASTNode &call) -> keel::usize {
        keel::usize dimEnd = call.children.size();
        auto isStr = [](const ASTNode &n) -> bool {
            return n.type == NodeType::STRING_LITERAL || n.type == NodeType::DQSTRING_LITERAL;
        };
        if (dimEnd >= 3u && call.children[dimEnd - 2u] && isStr(*call.children[dimEnd - 2u])
            && call.children[dimEnd - 2u]->strValue == "like") {
            return dimEnd - 2u;
        }
        if (dimEnd >= 2u && call.children[dimEnd - 1u] && isStr(*call.children[dimEnd - 1u]))
            return dimEnd - 1u;
        return dimEnd;
    };

    auto extractZerosSizeOfVar = [&](const ASTNode &call, keel::usize dimEnd) -> keel::String {
        if (dimEnd == 2u && call.children[1] && call.children[1]->type == NodeType::CALL
            && call.children[1]->children.size() == 2u
            && call.children[1]->children[0]
            && call.children[1]->children[0]->type == NodeType::IDENTIFIER
            && call.children[1]->children[0]->strValue == "size"
            && !types_.has("size")
            && !(ctx_ && ctx_->funcs && ctx_->funcs->has("size"))) {
            return resolveArrayVar(*call.children[1]->children[1]);
        }
        return {};
    };

    keel::usize                 regionRank     = hasPermView() ? permView_.size() : 0u;
    ValueType                   regionDtype    = ValueType::EMPTY;
    keel::i32                   logicalRecAxis = hasPermView() ? 0 : -1;
    keel::HashSet<keel::String> matsUsed;
    keel::HashSet<keel::String> matsZeroInit;
    keel::HashSet<keel::String> matsWrittenBeforeInit;
    keel::HashSet<keel::String> vecsDef;
    keel::HashSet<keel::String> loopScalars;
    bool                        sawForLoop = false;

    auto bindTensor = [&](keel::StringRef v) -> bool {
        if (!isArrayVar(v) || vecsDef.contains(v)) return false;
        const ArrayInfo &ai = arrayAt(v);
        if (ai.dtype != ValueType::DOUBLE && ai.dtype != ValueType::SINGLE)
            return false;
        const keel::usize rk = arrayRankOf(ai);
        if (rk < 2u) return false;
        if (regionRank != 0u && rk != regionRank) return false;
        if (regionDtype != ValueType::EMPTY && ai.dtype != regionDtype) return false;
        regionRank  = rk;
        regionDtype = ai.dtype;
        return true;
    };

    auto extractLhsSliceAxis = [&](const ASTNode &lhsCall, const TypeEnv &simEnv,
                                   keel::usize rk, keel::i32 &axOut,
                                   const ASTNode *&subOut) -> bool {
        const keel::usize nargs = lhsCall.children.size() - 1u;
        if (nargs == rk) {
            keel::i32 found = -1;
            for (keel::usize q = 0u; q < rk; ++q) {
                const ASTNode &sub = *lhsCall.children[q + 1u];
                if (sub.type == NodeType::COLON_EXPR && sub.children.empty())
                    continue;
                if (sub.type != NodeType::COLON_EXPR && found < 0
                    && inferExpr(sub, simEnv, reg_, classes_).type.shape.isScalar()) {
                    found  = keel::as<keel::i32>(q);
                    subOut = &sub;
                } else {
                    return false;
                }
            }
            if (found < 0) return false;
            axOut = found;
            return true;
        }
        if (nargs == 2u && rk >= 3u
            && lhsCall.children[1]->type != NodeType::COLON_EXPR
            && lhsCall.children[2]->type == NodeType::COLON_EXPR
            && lhsCall.children[2]->children.empty()
            && inferExpr(*lhsCall.children[1], simEnv, reg_, classes_).type.shape.isScalar()) {
            axOut  = 0;
            subOut = lhsCall.children[1].get();
            return true;
        }
        return false;
    };

    auto checkStmtValid = [&](auto &self, const ASTNode &st, TypeEnv &simEnv,
                              bool insideLoop) -> bool {
        if (st.type == NodeType::BLOCK) {
            for (const auto &c : st.children)
                if (c && !self(self, *c, simEnv, insideLoop)) return false;
            return true;
        }
        if (st.type == NodeType::ASSIGN && st.children.size() == 2) {
            const ASTNode &lhs = *st.children[0];
            const ASTNode &rhs = *st.children[1];
            if (lhs.type == NodeType::IDENTIFIER) {
                const keel::String &vn = lhs.strValue;
                // 1) M = zeros(...) / ones(...) (top-level of tiled region only)
                if (!insideLoop && isArrayVar(vn) && !vecsDef.contains(vn)
                    && rhs.type == NodeType::CALL && !rhs.children.empty()
                    && rhs.children[0]->type == NodeType::IDENTIFIER
                    && (rhs.children[0]->strValue == "zeros"
                        || rhs.children[0]->strValue == "ones")) {
                    if (!bindTensor(vn)) return false;
                    const ArrayInfo &ma = arrayAt(vn);
                    if (!ma.isLocal && !ma.isOutput) return false;
                    const keel::usize dimEnd = stripZerosOnesTypeArgs(rhs);
                    const keel::String szVar = extractZerosSizeOfVar(rhs, dimEnd);
                    if (!szVar.empty()) {
                        if (!bindTensor(szVar)) return false;
                        if (!matsZeroInit.contains(szVar))
                            matsWrittenBeforeInit.insert(szVar.clone());
                        matsUsed.insert(szVar.clone());
                    } else {
                        if (dimEnd != regionRank + 1u) return false;
                        for (keel::usize q = 1u; q < dimEnd; ++q) {
                            if (!inferExpr(*rhs.children[q], simEnv, reg_, classes_).type.shape.isScalar())
                                return false;
                        }
                    }
                    if (!matsUsed.contains(vn))
                        matsZeroInit.insert(vn.clone());
                    matsUsed.insert(vn.clone());
                    simEnv.set(vn, inferExpr(rhs, simEnv, reg_, classes_));
                    return true;
                }
                // 2) v = <slice expression> (inside or top-level, local temporary)
                if (isArrayVar(vn) && !matsUsed.contains(vn)) {
                    const ArrayInfo &va = arrayAt(vn);
                    if (va.isLocal && !va.isOutput && !va.isRefParam
                        && (va.dtype == ValueType::DOUBLE || va.dtype == ValueType::SINGLE)
                        && (regionDtype == ValueType::EMPTY || va.dtype == regionDtype)) {
                        TypeEnv savedT = keel::move(types_);
                        types_         = simEnv;
                        const AbstractValue rv = inferExpr(rhs, types_, reg_, classes_);
                        keel::usize candRank = regionRank;
                        if (candRank == 0u) {
                            // Scan rhs for first array var outside vecsDef to discover rank.
                            auto findRank = [&](auto &rf, const ASTNode &n) -> void {
                                if (candRank != 0u) return;
                                if (n.type == NodeType::CALL && !n.children.empty()
                                    && n.children[0]->type == NodeType::IDENTIFIER
                                    && isArrayVar(n.children[0]->strValue)
                                    && !vecsDef.contains(n.children[0]->strValue)) {
                                    const keel::usize r = arrayRankOf(arrayAt(n.children[0]->strValue));
                                    if (r >= 2u) candRank = r;
                                }
                                for (const auto &ch : n.children)
                                    if (ch) rf(rf, *ch);
                            };
                            findRank(findRank, rhs);
                        }
                        const ValueType candDt = (regionDtype != ValueType::EMPTY) ? regionDtype : va.dtype;
                        keel::i32 candAx = logicalRecAxis;
                        keel::Array<RowSliceRef>    slices;
                        keel::HashSet<keel::String> tempsUsed;
                        const bool okSlice =
                            candRank >= 2u && rv.type.isConcrete() && !rv.type.shape.isScalar()
                            && rv.type.dtype == candDt
                            && collectAxisSliceExpr(rhs, candRank, candAx, candDt, vecsDef,
                                                    slices, tempsUsed)
                            && (!slices.empty() || !tempsUsed.empty())
                            && (!hasPermView() || candAx == 0);
                        types_ = keel::move(savedT);
                        if (okSlice) {
                            regionRank     = candRank;
                            regionDtype    = candDt;
                            logicalRecAxis = candAx;
                            for (const RowSliceRef &sr : slices) {
                                if (!bindTensor(sr.matVar)) return false;
                                if (!matsZeroInit.contains(sr.matVar))
                                    matsWrittenBeforeInit.insert(sr.matVar.clone());
                                matsUsed.insert(sr.matVar.clone());
                            }
                            vecsDef.insert(vn.clone());
                            simEnv.set(vn, rv);
                            return true;
                        }
                    }
                }
                // 3) Loop-local scalar helper (`idx = r - 1`) inside FOR
                if (insideLoop && !isArrayVar(vn)) {
                    TypeEnv savedT = keel::move(types_);
                    types_         = simEnv;
                    const AbstractValue rv = inferExpr(rhs, types_, reg_, classes_);
                    keel::i32 dummyAx = logicalRecAxis;
                    keel::Array<RowSliceRef>    slices;
                    keel::HashSet<keel::String> tempsUsed;
                    const ValueType dt = (regionDtype != ValueType::EMPTY) ? regionDtype : ValueType::DOUBLE;
                    const bool okSc = isUnboxableScalarType(rv.type)
                                      && (rv.type.dtype == ValueType::DOUBLE
                                          || rv.type.dtype == ValueType::SINGLE)
                                      && collectAxisSliceExpr(rhs, regionRank ? regionRank : 2u,
                                                              dummyAx, dt, vecsDef, slices, tempsUsed)
                                      && slices.empty() && tempsUsed.empty();
                    types_ = keel::move(savedT);
                    if (!okSc) return false;
                    loopScalars.insert(vn.clone());
                    simEnv.set(vn, rv);
                    return true;
                }
                return false;
            }
            // 4) M(subs...) = <slice expression or scalar>
            if (lhs.type == NodeType::CALL && lhs.children.size() >= 3
                && lhs.children[0]->type == NodeType::IDENTIFIER) {
                const keel::String &mn = lhs.children[0]->strValue;
                if (!bindTensor(mn)) return false;
                const ArrayInfo &ma = arrayAt(mn);
                if (!ma.isLocal && !ma.isOutput) return false;
                keel::i32      lhsAx  = -1;
                const ASTNode *lhsSub = nullptr;
                if (!extractLhsSliceAxis(lhs, simEnv, regionRank, lhsAx, lhsSub))
                    return false;
                if (hasPermView() && lhsAx != 0)
                    return false;
                if (logicalRecAxis >= 0 && logicalRecAxis != lhsAx)
                    return false;
                keel::i32 candAx = lhsAx;
                TypeEnv savedT = keel::move(types_);
                types_         = simEnv;
                const AbstractValue rv = inferExpr(rhs, types_, reg_, classes_);
                keel::Array<RowSliceRef>    slices;
                keel::HashSet<keel::String> tempsUsed;
                const bool okSlice =
                    rv.type.isConcrete()
                    && (rv.type.dtype == regionDtype
                        || (rv.type.shape.isScalar()
                            && (rv.type.dtype == ValueType::DOUBLE
                                || rv.type.dtype == ValueType::SINGLE
                                || rv.type.dtype == ValueType::LOGICAL)))
                    && collectAxisSliceExpr(rhs, regionRank, candAx, regionDtype, vecsDef,
                                            slices, tempsUsed);
                types_ = keel::move(savedT);
                if (!okSlice) return false;
                logicalRecAxis = candAx;
                for (const RowSliceRef &sr : slices) {
                    if (!bindTensor(sr.matVar)) return false;
                    if (!matsZeroInit.contains(sr.matVar))
                        matsWrittenBeforeInit.insert(sr.matVar.clone());
                    matsUsed.insert(sr.matVar.clone());
                }
                if (!matsZeroInit.contains(mn))
                    matsWrittenBeforeInit.insert(mn.clone());
                matsUsed.insert(mn.clone());
                return true;
            }
            return false;
        }
        if (st.type == NodeType::FOR_STMT && st.children.size() == 2) {
            const ASTNode &rng = *st.children[0];
            if (rng.type != NodeType::COLON_EXPR) return false;
            if (rng.children.size() != 2 && rng.children.size() != 3) return false;
            for (const auto &rc : rng.children)
                if (!rc || !inferExpr(*rc, simEnv, reg_, classes_).type.shape.isScalar())
                    return false;
            if (rng.children.size() == 3) {
                const ConstVal sc = inferExpr(*rng.children[1], simEnv, reg_, classes_).constant;
                if (!sc.isKnown() || sc.value == 0.0) return false;
            }
            loopScalars.insert(st.strValue.clone());
            const AbstractValue iterVal{InferredType::scalar(ValueType::DOUBLE),
                                        ConstVal::unknown()};
            TypeEnv cur = simEnv;
            for (keel::i32 it = 0; it < 4; ++it) {
                TypeEnv bodyEnv = cur;
                bodyEnv.set(st.strValue, iterVal);
                if (!self(self, *st.children[1], bodyEnv, /*insideLoop=*/true)) return false;
                cur = joinEnv(cur, bodyEnv);
            }
            cur.set(st.strValue, iterVal);
            simEnv     = cur;
            sawForLoop = true;
            return true;
        }
        return false;
    };

    TypeEnv     probeEnv = types_;
    keel::usize endIdx   = startIdx;
    while (endIdx < stmts.size() && stmts[endIdx]) {
        TypeEnv     nextEnv         = probeEnv;
        const auto  savedRank       = regionRank;
        const auto  savedDtype      = regionDtype;
        const auto  savedAxis       = logicalRecAxis;
        auto        savedMatsUsed   = matsUsed.clone();
        auto        savedMatsZero   = matsZeroInit.clone();
        auto        savedMatsBefore = matsWrittenBeforeInit.clone();
        auto        savedVecs       = vecsDef.clone();
        auto        savedScalars    = loopScalars.clone();
        const bool  savedSawFor     = sawForLoop;
        bool        okStmt          = false;
        {
            TypeEnv savedSelfTypes = keel::move(types_);
            types_                 = nextEnv;
            okStmt = checkStmtValid(checkStmtValid, *stmts[endIdx], nextEnv, /*insideLoop=*/false);
            types_ = keel::move(savedSelfTypes);
        }
        if (!okStmt) {
            regionRank            = savedRank;
            regionDtype           = savedDtype;
            logicalRecAxis        = savedAxis;
            matsUsed              = keel::move(savedMatsUsed);
            matsZeroInit          = keel::move(savedMatsZero);
            matsWrittenBeforeInit = keel::move(savedMatsBefore);
            vecsDef               = keel::move(savedVecs);
            loopScalars           = keel::move(savedScalars);
            sawForLoop            = savedSawFor;
            break;
        }
        probeEnv = keel::move(nextEnv);
        ++endIdx;
    }

    if (!sawForLoop || matsUsed.empty() || endIdx == startIdx
        || regionRank < 2u || regionDtype == ValueType::EMPTY || logicalRecAxis < 0)
        return false;

    // Post-region liveness: slice temporaries and loop scalars must not escape after `endIdx`.
    keel::HashSet<keel::String> liveAfter;
    for (keel::usize k = endIdx; k < stmts.size(); ++k)
        if (stmts[k]) collectReferencedIds(*stmts[k], liveAfter);
    if (!returnName_.empty()) liveAfter.insert(returnName_.clone());
    for (const auto &ep : epilogueAssigns_) liveAfter.insert(ep.second.clone());

    for (const keel::String &v : vecsDef)
        if (liveAfter.contains(v)) return false;
    for (const keel::String &sc : loopScalars)
        if (liveAfter.contains(sc)) return false;

    keel::HashSet<keel::String> scratchMats;
    keel::Array<keel::String>   sortedMats = sortedKeys(matsUsed);
    keel::String                refMatName;
    for (const keel::String &mn : sortedMats) {
        const ArrayInfo &ma = arrayAt(mn);
        if (ma.isLocal && !ma.isOutput && !ma.isRefParam && matsZeroInit.contains(mn)
            && !matsWrittenBeforeInit.contains(mn) && !liveAfter.contains(mn)) {
            scratchMats.insert(mn.clone());
        } else if (!ma.isLocal && refMatName.empty()) {
            refMatName = mn.clone();
        }
    }
    if (refMatName.empty()) {
        for (const keel::String &mn : sortedMats) {
            if (!scratchMats.contains(mn)) {
                refMatName = mn.clone();
                break;
            }
        }
    }
    if (refMatName.empty())
        refMatName = sortedMats[0].clone();

    const ArrayInfo &refMat = arrayAt(refMatName);
    if (hasPermView() && refMat.isLocal)
        return false;

    const keel::usize  physAxis  = hasPermView() ? permView_[0] : keel::as<keel::usize>(logicalRecAxis);
    const bool         isSingle  = (regionDtype == ValueType::SINGLE);
    const keel::usize  kLanes    = isSingle ? 8u : 4u;
    const keel::String kLanesStr = toStr(kLanes);
    const keel::String elemCpp   = cppScalarType(regionDtype);
    const keel::String zeroCpp   = isSingle ? keel::String::from("0.0f") : keel::String::from("0.0");
    const keel::String oneCpp    = isSingle ? keel::String::from("1.0f") : keel::String::from("1.0");

    const keel::i32    regId = tileRegionCounter_++;
    const keel::String pfx   = "_numkit_tr" + toStr(regId) + "_";

    line("{");
    ++indent_;

    // Emit physical dimensions `physD0 .. physD{R-1}` from the reference tensor.
    if (!refMat.isLocal || !matsZeroInit.contains(refMatName)) {
        for (keel::usize d = 0u; d < regionRank; ++d)
            line("const std::size_t " + pfx + "D" + toStr(d) + " = " + dimExpr(refMat, d) + ";");
    } else {
        const ASTNode *initCall = nullptr;
        for (keel::usize k = startIdx; k < endIdx; ++k) {
            const ASTNode &st = *stmts[k];
            if (st.type == NodeType::ASSIGN && st.children.size() == 2
                && st.children[0]->type == NodeType::IDENTIFIER
                && st.children[0]->strValue == refMatName) {
                initCall = st.children[1].get();
                break;
            }
        }
        if (!initCall) { --indent_; line("}"); return false; }
        const keel::usize dimEnd = stripZerosOnesTypeArgs(*initCall);
        const keel::String szVar = extractZerosSizeOfVar(*initCall, dimEnd);
        if (!szVar.empty()) {
            const ArrayInfo &szAi = arrayAt(szVar);
            for (keel::usize d = 0u; d < regionRank; ++d)
                line("const std::size_t " + pfx + "D" + toStr(d) + " = " + dimExpr(szAi, d) + ";");
        } else {
            for (keel::usize d = 0u; d < regionRank; ++d) {
                line("const std::size_t " + pfx + "D" + toStr(d) + " = numkit_rt::dim("
                     + emitExpr(*initCall->children[d + 1u]) + ");");
            }
        }
    }

    auto logDimVar = [&](keel::usize q) -> keel::String {
        const keel::usize pd = hasPermView() ? permView_[q] : q;
        return pfx + "D" + toStr(pd);
    };

    // Validate explicit zeros/ones(...) dimensions inside the region match logical dims.
    for (keel::usize k = startIdx; k < endIdx; ++k) {
        const ASTNode &st = *stmts[k];
        if (st.type == NodeType::ASSIGN && st.children.size() == 2
            && st.children[0]->type == NodeType::IDENTIFIER
            && matsUsed.contains(st.children[0]->strValue)
            && st.children[1]->type == NodeType::CALL && !st.children[1]->children.empty()
            && st.children[1]->children[0]->type == NodeType::IDENTIFIER
            && (st.children[1]->children[0]->strValue == "zeros"
                || st.children[1]->children[0]->strValue == "ones")) {
            const keel::usize dimEnd = stripZerosOnesTypeArgs(*st.children[1]);
            const keel::String szVar = extractZerosSizeOfVar(*st.children[1], dimEnd);
            if (szVar.empty()) {
                keel::String cond;
                for (keel::usize q = 0u; q < regionRank; ++q) {
                    const keel::String dE = emitExpr(*st.children[1]->children[q + 1u]);
                    cond += (q ? " || " : "") + ("numkit_rt::dim(" + dE + ") != " + logDimVar(q));
                }
                line("if (" + cond
                     + ") throw std::out_of_range(\"numkit: tiled tensor dimension mismatch\");");
            }
        }
    }

    keel::String totalNumelExpr;
    for (keel::usize d = 0u; d < regionRank; ++d)
        totalNumelExpr += (d ? " * " : "") + (pfx + "D" + toStr(d));
    line("const std::size_t " + pfx + "numel = " + totalNumelExpr + ";");

    // Pre-allocate live-out tensors and verify shapes of pre-existing input/output tensors.
    for (const keel::String &mn : sortedMats) {
        if (scratchMats.contains(mn)) continue;
        const ArrayInfo &ma = arrayAt(mn);
        if (ma.isLocal && matsZeroInit.contains(mn) && !matsWrittenBeforeInit.contains(mn)) {
            if (ma.ndRuntimeLocal) {
                for (keel::usize d = 0u; d < ma.ndDims.size(); ++d)
                    line(ma.ndDims[d] + " = " + pfx + "D" + toStr(d) + ";");
            }
            line(cppIdent(mn) + ".resize(" + pfx + "numel);");
        } else {
            keel::String cond;
            for (keel::usize d = 0u; d < regionRank; ++d)
                cond += (d ? " || " : "") + (dimExpr(ma, d) + " != " + pfx + "D" + toStr(d));
            line("if (" + cond
                 + ") throw std::out_of_range(\"numkit: tiled tensor dimension mismatch\");");
        }
    }

    const keel::String hVar     = pfx + "H";
    const keel::String innerVar = pfx + "inner";
    const keel::String outerVar = pfx + "outer";
    line("const std::size_t " + hVar + " = " + pfx + "D" + toStr(physAxis) + ";");
    if (physAxis == 0u) {
        keel::String oProd;
        for (keel::usize d = 1u; d < regionRank; ++d)
            oProd += (d > 1u ? " * " : "") + (pfx + "D" + toStr(d));
        line("const std::size_t " + outerVar + " = " + oProd + ";");
        line("const std::size_t " + pfx + "nstrips = (" + outerVar + " + "
             + toStr(kLanes - 1u) + ") / " + kLanesStr + ";");
    } else {
        keel::String iProd;
        for (keel::usize d = 0u; d < physAxis; ++d)
            iProd += (d > 0u ? " * " : "") + (pfx + "D" + toStr(d));
        line("const std::size_t " + innerVar + " = " + iProd + ";");
        if (physAxis + 1u < regionRank) {
            keel::String oProd;
            for (keel::usize d = physAxis + 1u; d < regionRank; ++d)
                oProd += (d > physAxis + 1u ? " * " : "") + (pfx + "D" + toStr(d));
            line("const std::size_t " + outerVar + " = " + oProd + ";");
        } else {
            line("const std::size_t " + outerVar + " = 1;");
        }
        line("const std::size_t " + pfx + "inStrips = (" + innerVar + " + "
             + toStr(kLanes - 1u) + ") / " + kLanesStr + ";");
        line("const std::size_t " + pfx + "nstrips = " + outerVar + " * " + pfx + "inStrips;");
    }

    open("if (" + pfx + "numel > 0)");
    open("numkit_rt::par_for(numkit__host, " + pfx + "nstrips, 8, [&](std::size_t "
         + pfx + "sb, std::size_t " + pfx + "se)");

    for (const keel::String &mn : sortedKeys(scratchMats)) {
        line("std::vector<" + elemCpp + "> " + pfx + "mat_" + cppIdent(mn) + "("
             + hVar + " * " + kLanesStr + ", " + zeroCpp + ");");
    }
    for (const keel::String &vn : sortedKeys(vecsDef)) {
        line("alignas(32) " + elemCpp + " " + pfx + "vec_" + cppIdent(vn) + "[" + kLanesStr + "] = {};");
    }
    for (const keel::String &sc : sortedKeys(loopScalars))
        line("double " + pfx + "sc_" + cppIdent(sc) + " = 0.0;");

    open("for (std::size_t " + pfx + "s = " + pfx + "sb; " + pfx + "s < " + pfx + "se; ++" + pfx + "s)");
    if (physAxis == 0u) {
        line("const std::size_t " + pfx + "c0 = " + pfx + "s * " + kLanesStr + ";");
        line("const std::size_t " + pfx + "lanes = (" + pfx + "c0 + " + kLanesStr + " <= " + outerVar
             + ") ? std::size_t{" + kLanesStr + "} : (" + outerVar + " - " + pfx + "c0);");
    } else {
        line("const std::size_t " + pfx + "oIdx = " + pfx + "s / " + pfx + "inStrips;");
        line("const std::size_t " + pfx + "iStrip = " + pfx + "s % " + pfx + "inStrips;");
        line("const std::size_t " + pfx + "c0 = " + pfx + "iStrip * " + kLanesStr + ";");
        line("const std::size_t " + pfx + "lanes = (" + pfx + "c0 + " + kLanesStr + " <= " + innerVar
             + ") ? std::size_t{" + kLanesStr + "} : (" + innerVar + " - " + pfx + "c0);");
        line("const std::size_t " + pfx + "oBase = " + pfx + "oIdx * (" + innerVar + " * " + hVar + ");");
    }

    auto emitRegionBody = [&](keel::StringRef laneBound) {
        keel::i32 sliceCounter = 0;

        auto matElemExpr = [&](keel::StringRef mn, keel::StringRef rowIdxVar) -> keel::String {
            if (scratchMats.contains(mn))
                return pfx + "mat_" + cppIdent(mn) + "[" + rowIdxVar + " * " + kLanesStr + " + _numkit_k]";
            const ArrayInfo &ma = arrayAt(mn);
            if (physAxis == 0u)
                return ma.dataExpr + "[" + rowIdxVar + " + (" + pfx + "c0 + _numkit_k) * " + hVar + "]";
            return ma.dataExpr + "[" + pfx + "oBase + (" + pfx + "c0 + _numkit_k) + "
                   + rowIdxVar + " * " + innerVar + "]";
        };

        auto emitSliceRhsWithFloatCasts = [&](const ASTNode &rhs,
                                              const keel::Array<const ASTNode *> &fcNodes) -> keel::String {
            keel::Array<const ASTNode *> appliedNodes;
            keel::Array<keel::String>    prevOverrides;
            if (isSingle) {
                for (const ASTNode *cn : fcNodes) {
                    if (const keel::String *existing = nodeOverrideExpr_.get(cn)) {
                        appliedNodes.push_back(cn);
                        prevOverrides.push_back(existing->clone());
                        nodeOverrideExpr_.put(cn, "static_cast<float>(" + *existing + ")");
                    } else if (cn->type == NodeType::NUMBER_LITERAL) {
                        appliedNodes.push_back(cn);
                        prevOverrides.push_back({});
                        nodeOverrideExpr_.put(cn, "static_cast<float>(" + formatDoubleLiteral(cn->numValue) + ")");
                    } else if (cn->type == NodeType::IDENTIFIER) {
                        appliedNodes.push_back(cn);
                        prevOverrides.push_back({});
                        nodeOverrideExpr_.put(cn, "static_cast<float>(" + cppIdent(cn->strValue) + ")");
                    }
                }
            }
            keel::String raw = emitExpr(rhs);
            for (keel::usize i = 0u; i < appliedNodes.size(); ++i) {
                if (prevOverrides[i].empty())
                    nodeOverrideExpr_.remove(appliedNodes[i]);
                else
                    nodeOverrideExpr_.put(appliedNodes[i], keel::move(prevOverrides[i]));
            }
            return isSingle ? ("static_cast<float>(" + raw + ")") : keel::move(raw);
        };

        auto emitTiledStmt = [&](auto &self, const ASTNode &st) -> void {
            if (st.type == NodeType::BLOCK) {
                for (const auto &c : st.children)
                    if (c) self(self, *c);
                return;
            }
            if (st.type == NodeType::ASSIGN && st.children.size() == 2) {
                const ASTNode &lhs = *st.children[0];
                const ASTNode &rhs = *st.children[1];
                if (lhs.type == NodeType::IDENTIFIER) {
                    const keel::String &vn = lhs.strValue;
                    // 1) M = zeros/ones(...) -> fill current strip
                    if (matsUsed.contains(vn) && rhs.type == NodeType::CALL
                        && !rhs.children.empty()
                        && rhs.children[0]->type == NodeType::IDENTIFIER
                        && (rhs.children[0]->strValue == "zeros"
                            || rhs.children[0]->strValue == "ones")) {
                        const keel::String &fill =
                            (rhs.children[0]->strValue == "zeros") ? zeroCpp : oneCpp;
                        open("for (std::size_t _numkit_r = 0; _numkit_r < " + hVar + "; ++_numkit_r)");
                        open("for (std::size_t _numkit_k = 0; _numkit_k < " + laneBound + "; ++_numkit_k)");
                        line(matElemExpr(vn, "_numkit_r") + " = " + fill + ";");
                        close();
                        close();
                        return;
                    }
                    // 2) v = <slice expression>
                    if (vecsDef.contains(vn)) {
                        keel::i32                   axTmp = logicalRecAxis;
                        keel::Array<RowSliceRef>    slices;
                        keel::HashSet<keel::String> tempsUsed;
                        keel::Array<const ASTNode *> fcNodes;
                        keel::discard(collectAxisSliceExpr(rhs, regionRank, axTmp, regionDtype, vecsDef,
                                                   slices, tempsUsed, &fcNodes));
                        line("{");
                        ++indent_;
                        for (keel::usize sk = 0u; sk < slices.size(); ++sk) {
                            const RowSliceRef &sr = slices[sk];
                            endStack_.push_back(hVar.clone());
                            const keel::String rsE = emitExpr(*sr.rowSub);
                            endStack_.pop_back();
                            const keel::String rsV = pfx + "rs" + toStr(sliceCounter++);
                            line("const std::size_t " + rsV + " = numkit_rt::check_idx1(" + rsE
                                 + ", " + hVar + ", \"numkit: slice index out of bounds\");");
                            nodeOverrideExpr_.put(sr.callNode, matElemExpr(sr.matVar, rsV));
                        }
                        const keel::String rhsE = emitSliceRhsWithFloatCasts(rhs, fcNodes);
                        for (const RowSliceRef &sr : slices)
                            nodeOverrideExpr_.remove(sr.callNode);
                        open("for (std::size_t _numkit_k = 0; _numkit_k < " + laneBound + "; ++_numkit_k)");
                        line(pfx + "vec_" + cppIdent(vn) + "[_numkit_k] = " + rhsE + ";");
                        close();
                        --indent_;
                        line("}");
                        return;
                    }
                    // 3) Loop-local scalar assignment
                    if (loopScalars.contains(vn)) {
                        const keel::String rhsE = emitExpr(rhs);
                        line(pfx + "sc_" + cppIdent(vn) + " = static_cast<double>(" + rhsE + ");");
                        return;
                    }
                }
                // 4) M(subs...) = <slice expression or scalar>
                if (lhs.type == NodeType::CALL && lhs.children.size() >= 3
                    && lhs.children[0]->type == NodeType::IDENTIFIER) {
                    const keel::String &mn = lhs.children[0]->strValue;
                    keel::i32                   lhsAx  = -1;
                    const ASTNode              *lhsSub = nullptr;
                    keel::discard(extractLhsSliceAxis(lhs, types_, regionRank, lhsAx, lhsSub));
                    keel::i32                   axTmp = logicalRecAxis;
                    keel::Array<RowSliceRef>    slices;
                    keel::HashSet<keel::String> tempsUsed;
                    keel::Array<const ASTNode *> fcNodes;
                    keel::discard(collectAxisSliceExpr(rhs, regionRank, axTmp, regionDtype, vecsDef,
                                               slices, tempsUsed, &fcNodes));
                    line("{");
                    ++indent_;
                    endStack_.push_back(hVar.clone());
                    const keel::String lhsRowE = emitExpr(*lhsSub);
                    endStack_.pop_back();
                    const keel::String lhsRowV = pfx + "lr" + toStr(sliceCounter++);
                    line("const std::size_t " + lhsRowV + " = numkit_rt::check_idx1(" + lhsRowE
                         + ", " + hVar + ", \"numkit: slice index out of bounds\");");
                    for (keel::usize sk = 0u; sk < slices.size(); ++sk) {
                        const RowSliceRef &sr = slices[sk];
                        endStack_.push_back(hVar.clone());
                        const keel::String rsE = emitExpr(*sr.rowSub);
                        endStack_.pop_back();
                        const keel::String rsV = pfx + "rs" + toStr(sliceCounter++);
                        line("const std::size_t " + rsV + " = numkit_rt::check_idx1(" + rsE
                             + ", " + hVar + ", \"numkit: slice index out of bounds\");");
                        nodeOverrideExpr_.put(sr.callNode, matElemExpr(sr.matVar, rsV));
                    }
                    const keel::String rhsE = emitSliceRhsWithFloatCasts(rhs, fcNodes);
                    for (const RowSliceRef &sr : slices)
                        nodeOverrideExpr_.remove(sr.callNode);
                    open("for (std::size_t _numkit_k = 0; _numkit_k < " + laneBound + "; ++_numkit_k)");
                    line(matElemExpr(mn, lhsRowV) + " = " + rhsE + ";");
                    close();
                    --indent_;
                    line("}");
                    return;
                }
            }
            if (st.type == NodeType::FOR_STMT && st.children.size() == 2) {
                const ASTNode     &rng    = *st.children[0];
                const keel::String lv     = pfx + "sc_" + cppIdent(st.strValue);
                const keel::String startE = emitExpr(*rng.children[0]);
                keel::String       stopE, stepE, cond;
                if (rng.children.size() == 2) {
                    stopE = emitExpr(*rng.children[1]);
                    stepE.assign("1.0");
                    cond.assign("<=");
                } else {
                    const ConstVal sc = inferExpr(*rng.children[1], types_, reg_, classes_).constant;
                    stepE = emitExpr(*rng.children[1]);
                    stopE = emitExpr(*rng.children[2]);
                    cond.assign(sc.value > 0.0 ? "<=" : ">=");
                }
                open("for (" + lv + " = " + startE + "; " + lv + " " + cond + " " + stopE
                     + "; " + lv + " += " + stepE + ")");
                self(self, *st.children[1]);
                close();
            }
        };

        for (keel::usize k = startIdx; k < endIdx; ++k)
            emitTiledStmt(emitTiledStmt, *stmts[k]);
    };

    auto savedIdxMap    = keel::move(elementIdxMap_);
    auto savedOverrides = keel::move(nodeOverrideExpr_);
    elementIdxMap_.clear();
    nodeOverrideExpr_.clear();

    auto bindScalarOverrides = [&](const ASTNode &n, auto &self) -> void {
        if (n.type == NodeType::IDENTIFIER && loopScalars.contains(n.strValue))
            nodeOverrideExpr_.put(&n, pfx + "sc_" + cppIdent(n.strValue));
        if (n.type == NodeType::IDENTIFIER && vecsDef.contains(n.strValue))
            nodeOverrideExpr_.put(&n, pfx + "vec_" + cppIdent(n.strValue) + "[_numkit_k]");
        for (const auto &c : n.children)
            if (c) self(*c, self);
        for (const auto &br : n.branches) {
            if (br.cond) self(*br.cond, self);
            if (br.body) self(*br.body, self);
        }
        if (n.elseBranch) self(*n.elseBranch, self);
    };
    types_ = keel::move(probeEnv);
    for (const keel::String &vn : vecsDef)
        types_.set(vn, {InferredType::concrete(regionDtype, Shape::rowVector()),
                        ConstVal::unknown()});
    for (const keel::String &sc : loopScalars)
        types_.set(sc, {InferredType::scalar(ValueType::DOUBLE), ConstVal::unknown()});
    for (keel::usize k = startIdx; k < endIdx; ++k)
        bindScalarOverrides(*stmts[k], bindScalarOverrides);

    open("if (" + pfx + "lanes == " + kLanesStr + ")");
    emitRegionBody(kLanesStr);
    --indent_;
    line("} else {");
    ++indent_;
    emitRegionBody(pfx + "lanes");
    close();

    nodeOverrideExpr_ = keel::move(savedOverrides);
    elementIdxMap_    = keel::move(savedIdxMap);

    close();  // for strip s
    --indent_;
    line("});");  // numkit_rt::par_for
    close();      // if numel > 0
    --indent_;
    line("}");    // region scope

    nextIdxOut      = endIdx;
    sawTiledRegion_ = true;
    return true;
}

void Emitter::emitStmt(const ASTNode &s)
{
    switch (s.type) {
    case NodeType::BLOCK: {
        struct DepthGuard {
            keel::i32 &d;
            explicit DepthGuard(keel::i32 &ref) noexcept : d(ref) { ++d; }
            ~DepthGuard() { --d; }
        } depthGuard(blockDepth_);
        for (keel::usize idx = 0; idx < s.children.size(); ) {
            if (!s.children[idx]) { ++idx; continue; }
            keel::usize nextIdx = idx + 1;
            if (pluginParallel_ && tryEmitColumnTiledRegion(s.children, idx, nextIdx)) {
                idx = nextIdx;
                continue;
            }
            if (hasPermView() && blockDepth_ == 1
                && !isTransposeSoundNonTiledStmt(*s.children[idx])) {
                unsupported("permView: non-tiled array access outside tiled region");
            }
            emitStmt(*s.children[idx]);
            ++idx;
        }
        if (hasPermView() && blockDepth_ == 1 && !sawTiledRegion_)
            unsupported("permView: entry function has no tiled region");
        return;
    }
    case NodeType::ASSIGN:        emitAssign(s);      return;
    case NodeType::MULTI_ASSIGN:  emitMultiAssign(s); return;
    case NodeType::FOR_STMT:   emitFor(s);    return;
    case NodeType::WHILE_STMT: emitWhile(s);  return;
    case NodeType::IF_STMT:     emitIf(s);     return;
    case NodeType::SWITCH_STMT: emitSwitch(s); return;
    case NodeType::TRY_STMT:    emitTry(s);    return;
    // break / continue lower directly to the C++ loop-control keywords. They only
    // ever appear inside a loop body (language semantics + the parser enforce it,
    // and the emitted code mirrors that structure), so the keyword lands inside
    // the corresponding emitted for/while. No effect on the index/bound analyses
    // (those are per-expression, not control-flow sensitive); an early exit just
    // leaves arrays filled up to the exit point.
    case NodeType::BREAK_STMT:    line("break;");    return;
    case NodeType::CONTINUE_STMT: line("continue;"); return;
    case NodeType::RETURN_STMT:
        // Early return -> the SAME form as the end-of-function return (set by
        // emitOneFunction via setReturnInfo). A value function returns its output
        // var (boxed via .take() for a Dynamic result); a void / out-param /
        // multi-ref function emits a bare `return;`.
        emitEpilogueAssigns();
        if (!returnsValue_)      line("return;");
        else if (returnDynamic_) emitReturnDynamic(returnName_);
        else                     emitReturnScalar(returnName_);
        return;
    case NodeType::COMMAND_CALL:
        if (s.strValue == "clear" || s.strValue == "clc" || s.strValue == "close")
            return;
        unsupported("command call '" + s.strValue + "'");
    case NodeType::EXPR_STMT:
        if (!s.children.empty() && s.children[0]) {
            const ASTNode &e = *s.children[0];
            if (e.type == NodeType::IDENTIFIER && !types_.has(e.strValue)
                && (e.strValue == "clear" || e.strValue == "clc" || e.strValue == "close")) {
                return;
            }
            if (e.type == NodeType::CALL && !e.children.empty()
                && e.children[0]->type == NodeType::IDENTIFIER) {
                const keel::String &fn = e.children[0]->strValue;
                const bool shadowed = types_.has(fn)
                                      || (ctx_ && ctx_->funcs && ctx_->funcs->has(fn));
                if (!shadowed && fn == "disp" && e.children.size() == 2) {
                    const ASTNode &arg = *e.children[1];
                    if (arg.type == NodeType::STRING_LITERAL
                        || arg.type == NodeType::DQSTRING_LITERAL) {
                        bool ok = false;
                        const keel::String esc = cEscape(arg.strValue, ok);
                        if (!ok) unsupported("disp string literal contains non-printable bytes");
                        line("numkit_rt::disp(\"" + esc + "\");");
                        return;
                    }
                    if (arg.type == NodeType::IDENTIFIER && isArrayVar(arg.strValue)) {
                        const ArrayInfo &ai = arrayAt(arg.strValue);
                        if (ai.dtype == ValueType::DOUBLE) {
                            if (ai.is2D || (ai.isND && ai.ndDims.size() == 2)) {
                                line("numkit_rt::disp_mat(" + ai.dataExpr + ", " + dimExpr(ai, 0) + ", "
                                     + dimExpr(ai, 1) + ");");
                                return;
                            }
                            if (!ai.is2D && !ai.isND) {
                                line("numkit_rt::disp_vec(" + ai.dataExpr + ", " + ai.lenVar + ");");
                                return;
                            }
                        }
                        if (bridge_) {
                            line("numkit_rt::call_void(\"disp\", {" + emitDynamicExpr(arg) + "});");
                            return;
                        }
                    }
                    const AbstractValue argAv = inferExpr(arg, types_, reg_, classes_);
                    if (bridge_ && !isUnboxableScalarType(argAv.type)) {
                        line("numkit_rt::call_void(\"disp\", {" + emitDynamicExpr(arg) + "});");
                        return;
                    }
                    line("numkit_rt::disp(" + emitExpr(arg) + ");");
                    return;
                }
                if (!shadowed && fn == "fprintf" && e.children.size() >= 2) {
                    keel::usize  fmtIdx = 1;
                    keel::String stream = keel::String::from("stdout");
                    if (e.children.size() >= 3
                        && e.children[1]->type == NodeType::NUMBER_LITERAL
                        && (e.children[1]->numValue == 1.0 || e.children[1]->numValue == 2.0)
                        && (e.children[2]->type == NodeType::STRING_LITERAL
                            || e.children[2]->type == NodeType::DQSTRING_LITERAL)) {
                        fmtIdx = 2;
                        stream.assign((e.children[1]->numValue == 2.0) ? "stderr" : "stdout");
                    }
                    if (e.children[fmtIdx]->type == NodeType::STRING_LITERAL
                        || e.children[fmtIdx]->type == NodeType::DQSTRING_LITERAL) {
                        const keel::String &rawFmt = e.children[fmtIdx]->strValue;
                        keel::String cppFmt;
                        keel::Array<char> specKinds;
                        for (keel::usize i = 0; i < rawFmt.size(); ++i) {
                            const char c = rawFmt[i];
                            if (c == '%') {
                                if (i + 1 < rawFmt.size() && rawFmt[i + 1] == '%') {
                                    cppFmt += "%%";
                                    ++i;
                                    continue;
                                }
                                cppFmt += '%';
                                ++i;
                                while (i < rawFmt.size()
                                       && (rawFmt[i] == '-' || rawFmt[i] == '+' || rawFmt[i] == ' '
                                           || rawFmt[i] == '#' || rawFmt[i] == '0'
                                           || rawFmt[i] == '.'
                                           || (rawFmt[i] >= '0' && rawFmt[i] <= '9'))) {
                                    cppFmt += rawFmt[i++];
                                }
                                if (i >= rawFmt.size())
                                    unsupported("fprintf format ends with incomplete '%'");
                                const char conv = rawFmt[i];
                                if (conv == 'd' || conv == 'i') {
                                    cppFmt += "lld";
                                    specKinds.push_back('i');
                                } else if (conv == 'u' || conv == 'x' || conv == 'X'
                                           || conv == 'o') {
                                    cppFmt += "ll";
                                    cppFmt += conv;
                                    specKinds.push_back('u');
                                } else if (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E'
                                           || conv == 'g' || conv == 'G') {
                                    cppFmt += conv;
                                    specKinds.push_back('f');
                                } else if (conv == 's') {
                                    cppFmt += 's';
                                    specKinds.push_back('s');
                                } else if (conv == 'c') {
                                    cppFmt += 'c';
                                    specKinds.push_back('c');
                                } else {
                                    unsupported(keel::String::from("fprintf format specifier '%") + conv
                                                + "'");
                                }
                            } else if (c == '\\') {
                                if (i + 1 < rawFmt.size()) {
                                    const char nx = rawFmt[i + 1];
                                    if (nx == 'n' || nx == 't' || nx == 'r' || nx == '\\'
                                        || nx == '\'' || nx == '"') {
                                        cppFmt += '\\';
                                        cppFmt += nx;
                                        ++i;
                                        continue;
                                    }
                                }
                                cppFmt += "\\\\";
                            } else if (c == '"') {
                                cppFmt += "\\\"";
                            } else if (c == '\n') {
                                cppFmt += "\\n";
                            } else if (c == '\r') {
                                cppFmt += "\\r";
                            } else if (c == '\t') {
                                cppFmt += "\\t";
                            } else {
                                cppFmt += c;
                            }
                        }
                        const keel::usize nArgs = e.children.size() - (fmtIdx + 1);
                        if (nArgs != specKinds.size())
                            unsupported("fprintf argument count does not match format specifiers");
                        keel::String callStr = "std::fprintf(" + stream + ", \"" + cppFmt + "\"";
                        for (keel::usize k = 0; k < nArgs; ++k) {
                            const ASTNode &a = *e.children[fmtIdx + 1 + k];
                            const char     sk = specKinds[k];
                            callStr += ", ";
                            if (sk == 's') {
                                if (a.type != NodeType::STRING_LITERAL
                                    && a.type != NodeType::DQSTRING_LITERAL)
                                    unsupported("fprintf %s requires a string literal argument");
                                bool ok = false;
                                const keel::String esc = cEscape(a.strValue, ok);
                                if (!ok) unsupported("fprintf %s literal has non-printable bytes");
                                callStr += "\"" + esc + "\"";
                            } else if (sk == 'i') {
                                callStr += "static_cast<long long>(" + emitExpr(a) + ")";
                            } else if (sk == 'u') {
                                callStr += "static_cast<unsigned long long>(" + emitExpr(a) + ")";
                            } else if (sk == 'c') {
                                callStr += "static_cast<int>(" + emitExpr(a) + ")";
                            } else {
                                callStr += "static_cast<double>(" + emitExpr(a) + ")";
                            }
                        }
                        callStr += ");";
                        line(callStr);
                        return;
                    }
                }
                if (!shadowed && fn == "error" && e.children.size() >= 2
                    && (e.children[1]->type == NodeType::STRING_LITERAL
                        || e.children[1]->type == NodeType::DQSTRING_LITERAL)) {
                    if (e.children.size() == 2) {
                        line("throw std::runtime_error(\"" + cEscapeUtf8(e.children[1]->strValue)
                             + "\");");
                        return;
                    }
                    const keel::String &rawFmt = e.children[1]->strValue;
                    keel::String        cppFmt;
                    keel::Array<char>   specKinds;
                    for (keel::usize i = 0; i < rawFmt.size(); ++i) {
                        const char c = rawFmt[i];
                        if (c == '%') {
                            if (i + 1 < rawFmt.size() && rawFmt[i + 1] == '%') {
                                cppFmt += "%%";
                                ++i;
                                continue;
                            }
                            cppFmt += '%';
                            ++i;
                            while (i < rawFmt.size()
                                   && (rawFmt[i] == '-' || rawFmt[i] == '+' || rawFmt[i] == ' '
                                       || rawFmt[i] == '#' || rawFmt[i] == '0' || rawFmt[i] == '.'
                                       || (rawFmt[i] >= '0' && rawFmt[i] <= '9'))) {
                                cppFmt += rawFmt[i++];
                            }
                            if (i >= rawFmt.size())
                                unsupported("error format ends with incomplete '%'");
                            const char conv = rawFmt[i];
                            if (conv == 'd' || conv == 'i') {
                                cppFmt += "lld";
                                specKinds.push_back('i');
                            } else if (conv == 'u' || conv == 'x' || conv == 'X' || conv == 'o') {
                                cppFmt += "ll";
                                cppFmt += conv;
                                specKinds.push_back('u');
                            } else if (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E'
                                       || conv == 'g' || conv == 'G') {
                                cppFmt += conv;
                                specKinds.push_back('f');
                            } else if (conv == 's') {
                                cppFmt += 's';
                                specKinds.push_back('s');
                            } else if (conv == 'c') {
                                cppFmt += 'c';
                                specKinds.push_back('c');
                            } else {
                                unsupported(keel::String::from("error format specifier '%") + conv + "'");
                            }
                        } else {
                            cppFmt += cEscapeUtf8(rawFmt.as_ref().substr(i, 1));
                        }
                    }
                    const keel::usize nArgs = e.children.size() - 2;
                    if (nArgs != specKinds.size())
                        unsupported("error argument count does not match format specifiers");
                    open("");
                    keel::String callStr = "std::snprintf(_numkit_ebuf, sizeof(_numkit_ebuf), \""
                                           + cppFmt + "\"";
                    for (keel::usize k = 0; k < nArgs; ++k) {
                        const ASTNode &a  = *e.children[2 + k];
                        const char     sk = specKinds[k];
                        callStr += ", ";
                        if (sk == 's') {
                            if (a.type == NodeType::STRING_LITERAL
                                || a.type == NodeType::DQSTRING_LITERAL) {
                                callStr += "\"" + cEscapeUtf8(a.strValue) + "\"";
                            } else {
                                const keel::String cArr = resolveArrayVar(a);
                                if (!cArr.empty() && arrayAt(cArr).dtype == ValueType::CHAR
                                    && !arrayAt(cArr).is2D && !arrayAt(cArr).isND) {
                                    const ArrayInfo   &ca  = arrayAt(cArr);
                                    const keel::String tmp = "_numkit_es" + toStr(k);
                                    line("const std::string " + tmp + " = numkit_rt::char_to_utf8("
                                         + ca.dataExpr + ", " + ca.lenVar + ");");
                                    callStr += tmp + ".c_str()";
                                } else {
                                    const AbstractValue av = inferExpr(a, types_, reg_, classes_);
                                    if (av.type.isConcrete() && av.type.dtype == ValueType::CHAR
                                        && av.type.shape.isScalar()) {
                                        const keel::String tmp = "_numkit_es" + toStr(k);
                                        line("const char " + tmp + "[2] = { static_cast<char>("
                                             + emitExpr(a) + " & 0xFFu), '\\0' };");
                                        callStr += tmp;
                                    } else {
                                        unsupported("error %s requires a string literal or char vector");
                                    }
                                }
                            }
                        } else if (sk == 'i') {
                            callStr += "static_cast<long long>(" + emitExpr(a) + ")";
                        } else if (sk == 'u') {
                            callStr += "static_cast<unsigned long long>(" + emitExpr(a) + ")";
                        } else if (sk == 'c') {
                            callStr += "static_cast<int>(" + emitExpr(a) + ")";
                        } else {
                            callStr += "static_cast<double>(" + emitExpr(a) + ")";
                        }
                    }
                    callStr += ");";
                    line("char _numkit_ebuf[512];");
                    line(callStr);
                    line("throw std::runtime_error(_numkit_ebuf);");
                    close();
                    return;
                }
            }
            // A call evaluated for effect — a void method/function (e.g. a
            // handle class's in-place mutator), result discarded.
            if (e.type == NodeType::CALL) {
                try {
                    line(emitExpr(e) + ";");
                    return;
                } catch (const keel::Exception &) {
                    if (bridge_ && !e.children.empty()
                        && e.children[0]->type == NodeType::IDENTIFIER) {
                        const keel::String &fn = e.children[0]->strValue;
                        const bool shadowed = types_.has(fn)
                                              || (ctx_ && ctx_->funcs && ctx_->funcs->has(fn));
                        if (!shadowed) {
                            keel::String args;
                            for (keel::usize k = 1; k < e.children.size(); ++k) {
                                args += (k > 1 ? ", " : "") + emitDynamicExpr(*e.children[k]);
                            }
                            line("numkit_rt::call_void(\"" + fn + "\", {" + args + "});");
                            return;
                        }
                    }
                    throw;
                }
            }
        }
        unsupported("expression statement (only a void call is supported)");
    default:
        unsupported("statement node kind");
    }
}

} // namespace numkit::codegen::detail
