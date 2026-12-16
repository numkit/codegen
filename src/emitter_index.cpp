// codegen/src/emitter_index.cpp — array index read & write lowering.

#include <keel/core.h>
#include <keel/array.h>
#include "emitter_internal.hpp"

namespace numkit::codegen::detail {

keel::String Emitter::emitIndexRead(keel::StringRef base, const ASTNode &call)
{
    const ArrayInfo    &ai  = arrayAt(base);
    const keel::String &ptr = ai.dataExpr;  // `base` (buffer) or `base.data()` (local vec)

    // brick 6: inside a promoted clean-index loop, A(counter) is provably
    // in-bounds -> direct 0-based access, no check, no -1.
    if (promotedCounter_ && call.children.size() == 2
        && call.children[1]->type == NodeType::IDENTIFIER
        && call.children[1]->strValue == *promotedCounter_)
        return ptr + "[" + cppIdent(*promotedCounter_) + "]";

    // 1-arg numeric array gather `A(idxExpr)` inside an elementwise loop (`!elementCtx_.empty()`):
    // indexes `A` linearly (1-D, 2-D, or N-D) at the 1-based position `idxExpr[_numkit_i]`.
    if (!elementCtx_.empty() && call.children.size() == 2
        && call.children[1]->type != NodeType::COLON_EXPR) {
        const AbstractValue idxAv = inferExpr(*call.children[1], types_, reg_, classes_);
        if (idxAv.type.isConcrete() && idxAv.type.dtype != ValueType::LOGICAL
            && !idxAv.type.shape.isScalar()) {
            keel::String aNumel;
            if (ai.isND) {
                aNumel = ai.ndDims[0].clone();
                for (keel::usize i = 1; i < ai.ndDims.size(); ++i) aNumel += " * " + ai.ndDims[i];
            } else if (ai.is2D) {
                aNumel = ai.rowsVar + " * " + ai.colsVar;
            } else {
                aNumel = ai.lenVar.clone();
            }
            return "numkit_rt::index(" + ptr + ", (" + aNumel + "), static_cast<double>("
                   + emitExpr(*call.children[1]) + "))";
        }
    }

    // Rank-N (N>=3) AND runtime-dim 2-D read A(i,j,...) -> column-major access.
    if (ai.isND && ai.ndDims.size() == 2 && call.children.size() == 3
        && call.children[1] && call.children[2]
        && call.children[1]->type != NodeType::COLON_EXPR
        && call.children[2]->type != NodeType::COLON_EXPR) {
        const AbstractValue av1 = inferExpr(*call.children[1], types_, reg_, classes_);
        const AbstractValue av2 = inferExpr(*call.children[2], types_, reg_, classes_);
        if (av1.type.shape.isScalar() && av2.type.shape.isScalar()) {
            const keel::String rVar = dimExpr(ai, 0), cVar = dimExpr(ai, 1);
            auto emitSub0 = [&](const ASTNode &sub, keel::usize axis, const keel::String &dimV,
                                keel::StringRef errMsg) -> keel::String {
                endStack_.push_back(dimV.clone());
                endSymStack_.push_back(dimSymBound(base, axis));
                keel::String outE;
                if (isProvenIntScalarExpr(sub)) {
                    const keel::String iExpr = emitIntScalarExpr(sub);
                    if (isProvenInBounds(sub, dimSymBound(base, axis)))
                        outE = "(static_cast<std::size_t>(" + iExpr + ") - 1)";
                    else
                        outE = "numkit_rt::check_idx1_i(" + iExpr + ", " + dimV + ", \"" + errMsg + "\")";
                } else {
                    outE = "numkit_rt::check_idx1(" + emitExpr(sub) + ", " + dimV + ", \"" + errMsg + "\")";
                }
                endSymStack_.pop_back();
                endStack_.pop_back();
                return outE;
            };
            const keel::String i0 = emitSub0(*call.children[1], 0u, rVar, "numkit: 2-D index out of bounds");
            const keel::String j0 = emitSub0(*call.children[2], 1u, cVar, "numkit: 2-D index out of bounds");
            return ptr + "[" + i0 + " + " + j0 + " * (" + rVar + ")]";
        }
    }
    if (ai.isND) {
        if (call.children.size() - 1 != ai.ndDims.size())
            unsupported("N-D index arity for '" + base + "' (expected "
                        + toStr(ai.ndDims.size()) + " subscripts)");
        keel::String dims, subs;
        for (keel::usize k = 0; k < ai.ndDims.size(); ++k) dims += (k ? ", " : "") + ai.ndDims[k];
        for (keel::usize i = 1; i < call.children.size(); ++i) {
            endStack_.push_back(ai.ndDims[i - 1].clone());
            subs += (i > 1 ? ", " : "") + emitExpr(*call.children[i]);
            endStack_.pop_back();
        }
        return "numkit_rt::indexN(" + ptr + ", {" + dims + "}, {" + subs + "})";
    }

    keel::Array<AbstractValue> idx;
    for (keel::usize i = 1; i < call.children.size(); ++i)
        idx.push_back(inferExpr(*call.children[i], types_, reg_, classes_));

    const IndexPlan plan = planIndexRead(arrayValue(base), idx);
    if (plan.form == IndexForm::Subscript2D) {
        if (!ai.is2D) unsupported("A(i,j) on a non-matrix '" + base + "'");
        auto emitSub0 = [&](const ASTNode &sub, keel::usize axis, const keel::String &dimV) -> keel::String {
            endStack_.push_back(dimV.clone());
            endSymStack_.push_back(dimSymBound(base, axis));
            keel::String outE;
            if (isProvenIntScalarExpr(sub)) {
                const keel::String iExpr = emitIntScalarExpr(sub);
                if (isProvenInBounds(sub, dimSymBound(base, axis)))
                    outE = "(static_cast<std::size_t>(" + iExpr + ") - 1)";
                else
                    outE = "numkit_rt::check_idx1_i(" + iExpr + ", " + dimV + ", \"numkit: 2-D index out of bounds\")";
            } else {
                outE = "numkit_rt::check_idx1(" + emitExpr(sub) + ", " + dimV + ", \"numkit: 2-D index out of bounds\")";
            }
            endSymStack_.pop_back();
            endStack_.pop_back();
            return outE;
        };
        const bool iInt = isProvenIntScalarExpr(*call.children[1]);
        const bool jInt = isProvenIntScalarExpr(*call.children[2]);
        if (iInt || jInt) {
            const keel::String i0 = emitSub0(*call.children[1], 0u, ai.rowsVar);
            const keel::String j0 = emitSub0(*call.children[2], 1u, ai.colsVar);
            return ptr + "[" + i0 + " + " + j0 + " * (" + ai.rowsVar + ")]";
        }
        endStack_.push_back(ai.rowsVar.clone());
        const keel::String sub1 = emitExpr(*call.children[1]);
        endStack_.pop_back();
        endStack_.push_back(ai.colsVar.clone());
        const keel::String sub2 = emitExpr(*call.children[2]);
        endStack_.pop_back();
        return "numkit_rt::index2(" + ptr + ", " + ai.rowsVar + ", " + ai.colsVar + ", "
               + sub1 + ", " + sub2 + ")";
    }
    if (plan.form != IndexForm::LinearScalar || ai.is2D)
        unsupported("index read form for '" + base
                    + "' (a 1-D scalar index, or A(i,j) on a matrix)");

    // `end` inside this 1-D scalar index resolves to the array's length; push it so
    // x(end) / x(end-1) / x(end/2) lower correctly, then pop after the arg is emitted.
    endStack_.push_back(ai.lenVar.clone());
    endSymStack_.push_back(dimSymBound1D(base));
    if (isProvenIntScalarExpr(*call.children[1])) {
        const keel::String iExpr    = emitIntScalarExpr(*call.children[1]);
        const bool         inBounds = !plan.boundsChecked || isProvenInBounds(*call.children[1], dimSymBound1D(base));
        endSymStack_.pop_back();
        endStack_.pop_back();
        if (inBounds)
            return ptr + "[static_cast<std::size_t>(" + iExpr + ") - 1]";
        return "numkit_rt::index_i(" + ptr + ", " + ai.lenVar + ", " + iExpr + ")";
    }
    const keel::String idxExpr = emitExpr(*call.children[1]);
    endSymStack_.pop_back();
    endStack_.pop_back();
    if (plan.boundsChecked)
        return "numkit_rt::index(" + ptr + ", " + ai.lenVar + ", " + idxExpr + ")";
    return ptr + "[static_cast<std::size_t>(" + idxExpr + ") - 1]";  // proven in-bounds
}

void Emitter::emitIndexWrite(const ASTNode &lhsCall, const ASTNode &rhs)
{
    const keel::String base = resolveArrayVar(*lhsCall.children[0]);
    if (base.empty())
        unsupported("indexed write to non-array '"
                    + (lhsCall.children[0]->type == NodeType::IDENTIFIER
                           ? lhsCall.children[0]->strValue.as_ref()
                           : keel::StringRef("<expr>"))
                    + "'");
    const ArrayInfo    &ai  = arrayAt(base);
    const keel::String &ptr = ai.dataExpr;  // `base` (buffer) or `base.data()` (local vec)

    // brick 6: inside a promoted clean-index loop, A(counter) is provably
    // in-bounds -> direct 0-based store, no check.
    if (promotedCounter_ && lhsCall.children.size() == 2
        && lhsCall.children[1]->type == NodeType::IDENTIFIER
        && lhsCall.children[1]->strValue == *promotedCounter_) {
        line(ptr + "[" + cppIdent(*promotedCounter_) + "] = " + emitExpr(rhs) + ";");
        return;
    }

    // Whole-array FILL: `A(:) = rhs` over the flat column-major buffer (the bare colon is an
    // empty COLON_EXPR). A must be writable (local/output). Two rhs forms: a SCALAR s
    // (broadcast to every element) or a MATCHING-NUMEL array b (copied column-major,
    // preserving A's shape -- MATLAB's A(:) = b). numel = 1-D length / 2-D rows*cols / N-D
    // product. Placed before the N-D write branch so a runtime-dim 2-D A(:) = ... is filled
    // rather than rejected on subscript arity. v1: scalar rhs, or a DOUBLE array VAR rhs (an
    // array EXPRESSION rhs is deferred -> falls through to a clean refusal).
    if (lhsCall.children.size() == 2 && lhsCall.children[1]->type == NodeType::COLON_EXPR
        && lhsCall.children[1]->children.empty()) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("whole-array fill of a read-only parameter '" + base + "'");
        const AbstractValue rhsAV = inferExpr(rhs, types_, reg_, classes_);
        // Element count of any ranked/runtime array over its flat column-major buffer.
        const auto arrayNumel = [](const ArrayInfo &x) -> keel::String {
            if (x.isND) {
                keel::String s = x.ndDims[0].clone();
                for (keel::usize i = 1; i < x.ndDims.size(); ++i) s += " * " + x.ndDims[i];
                return s;
            }
            if (x.is2D) return x.rowsVar + " * " + x.colsVar;
            return x.lenVar.clone();
        };
        if (rhsAV.type.isConcrete() && rhsAV.type.shape.isScalar()) {
            const keel::String numel = arrayNumel(ai);
            line("{");
            ++indent_;
            line(cppArrayElemType(ai) + " _numkit_fv = numkit_rt::cvt<" + cppArrayElemType(ai)
                 + ">::apply(" + emitExpr(rhs) + ");");
            open("for (std::size_t _numkit_i = 0; _numkit_i < (" + numel + "); ++_numkit_i)");
            line(ptr + "[_numkit_i] = _numkit_fv;");
            close();
            --indent_;
            line("}");
            return;
        }
        if (rhsAV.type.isConcrete() && !rhsAV.type.shape.isScalar()
            && ai.dtype == ValueType::DOUBLE
            && rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue)
            && arrayAt(rhs.strValue).dtype == ValueType::DOUBLE) {
            const ArrayInfo &b = arrayAt(rhs.strValue);
            line("{");
            ++indent_;
            line("const std::size_t _numkit_nA = (" + arrayNumel(ai) + ");");
            line("const std::size_t _numkit_nB = (" + arrayNumel(b) + ");");
            line("if (_numkit_nA != _numkit_nB)");
            line("    throw std::runtime_error(\"numkit: A(:) assignment element-count mismatch\");");
            open("for (std::size_t _numkit_i = 0; _numkit_i < _numkit_nA; ++_numkit_i)");
            line(ptr + "[_numkit_i] = " + b.dataExpr + "[_numkit_i];");
            close();
            --indent_;
            line("}");
            return;
        }
        // A(:) = <elementwise expr>: a pure-elementwise DOUBLE expression over arrays
        // (A(:)=A*2, A(:)=b+c, A(:)=A+1, ...) -> FUSE into the flat fill, A[i] = <expr at i>.
        // Sound: A(:) fills in place; an elementwise expr is per-element, so even a self-ref
        // (A[i]=f(A[i])) is fine, and a non-elementwise rhs (sort(A)) is rejected by collect-
        // Elementwise -> bridged. Each array operand's numel is runtime-checked == A's (MATLAB
        // errors on a mismatch). v1: A + every operand DOUBLE; reached only for a compound expr
        // (a bare array var took the arm above, a scalar the first arm).
        {
            keel::HashSet<keel::String> srcArrays;
            const bool            pureEw = collectElementwise(rhs, srcArrays);
            bool                  allDouble = ai.dtype == ValueType::DOUBLE && !srcArrays.empty();
            for (const auto &s : srcArrays)
                if (arrayAt(s).dtype != ValueType::DOUBLE) allDouble = false;
            if (pureEw && allDouble && rhsAV.type.isConcrete() && !rhsAV.type.shape.isScalar()) {
                line("{");
                ++indent_;
                line("const std::size_t _numkit_nA = (" + arrayNumel(ai) + ");");
                for (const auto &s : sortedKeys(srcArrays)) {
                    line("if ((" + arrayNumel(arrayAt(s)) + ") != _numkit_nA)");
                    line("    throw std::runtime_error("
                         "\"numkit: A(:) = expr element-count mismatch\");");
                }
                elementCtx_.assign("_numkit_i");  // whole arrays in the expr -> arr[_numkit_i]
                const keel::String e = emitExpr(rhs);
                elementCtx_.clear();
                open("for (std::size_t _numkit_i = 0; _numkit_i < _numkit_nA; ++_numkit_i)");
                line(ptr + "[_numkit_i] = " + e + ";");
                close();
                --indent_;
                line("}");
                return;
            }
        }
    }

    // Helper: extract a 1-D vector of scalar ASTNodes from a MATRIX_LITERAL
    // (`[a, b, c]` or `[a; b; c]`), or a 2-D grid of scalar ASTNodes in
    // column-major order (`[a b; c d]`).
    auto extractScalarVecLiteral = [&](const ASTNode &lit,
                                       keel::Array<const ASTNode *> &out) -> bool {
        out.clear();
        if (lit.type != NodeType::MATRIX_LITERAL || lit.children.empty()) return false;
        if (lit.children.size() == 1 && lit.children[0] && !lit.children[0]->children.empty()) {
            for (const auto &el : lit.children[0]->children) {
                if (!el) return false;
                const AbstractValue ev = inferExpr(*el, types_, reg_, classes_);
                if (!ev.type.isConcrete() || !ev.type.shape.isScalar()) return false;
                out.push_back(el.get());
            }
            return !out.empty();
        }
        if (lit.children.size() > 1) {
            for (const auto &rowN : lit.children) {
                if (!rowN || rowN->children.size() != 1 || !rowN->children[0]) return false;
                const AbstractValue ev = inferExpr(*rowN->children[0], types_, reg_, classes_);
                if (!ev.type.isConcrete() || !ev.type.shape.isScalar()) return false;
                out.push_back(rowN->children[0].get());
            }
            return !out.empty();
        }
        return false;
    };
    auto extractScalarGridLiteral = [&](const ASTNode &lit, keel::usize &rowsOut,
                                        keel::usize &colsOut,
                                        keel::Array<const ASTNode *> &colMajorOut) -> bool {
        colMajorOut.clear();
        rowsOut = 0;
        colsOut = 0;
        if (lit.type != NodeType::MATRIX_LITERAL || lit.children.empty() || !lit.children[0]
            || lit.children[0]->children.empty())
            return false;
        const keel::usize R = lit.children.size();
        const keel::usize C = lit.children[0]->children.size();
        for (const auto &rowN : lit.children) {
            if (!rowN || rowN->children.size() != C) return false;
            for (const auto &el : rowN->children) {
                if (!el) return false;
                const AbstractValue ev = inferExpr(*el, types_, reg_, classes_);
                if (!ev.type.isConcrete() || !ev.type.shape.isScalar()) return false;
            }
        }
        rowsOut = R;
        colsOut = C;
        colMajorOut.reserve(R * C);
        for (keel::usize c = 0; c < C; ++c)
            for (keel::usize r = 0; r < R; ++r)
                colMajorOut.push_back(lit.children[r]->children[c].get());
        return true;
    };
    keel::Array<const ASTNode *> rhsVecLit;
    const bool                   hasRhsVecLit = extractScalarVecLiteral(rhs, rhsVecLit);
    keel::usize                  rhsGridRows = 0, rhsGridCols = 0;
    keel::Array<const ASTNode *> rhsGridLit;
    const bool                   hasRhsGridLit =
        extractScalarGridLiteral(rhs, rhsGridRows, rhsGridCols, rhsGridLit);

    // 2-D COLUMN slice write: A(:, j) = col -> overwrite column j (1-based) of a 2-D
    // matrix with the 1-D vector col (length = rows). Works for a KnownDims 2-D OR a
    // runtime-dim 2-D (dims via the rank-agnostic dimExpr). Column-major: column j is
    // the CONTIGUOUS block A[(j-1)*rows .. +rows), so it is a straight copy. Bounds-
    // checked j, length-checked col; A must be writable (local/output). Placed before
    // the N-D write branch so it intercepts a runtime-dim 2-D target (whose other
    // colon writes that branch refuses). v1: A 2-D DOUBLE, col a distinct 1-D DOUBLE
    // array var or inline scalar vector literal, j scalar.
    if (lhsCall.children.size() == 3
        && (ai.is2D || (ai.isND && ai.ndDims.size() == 2)) && ai.dtype == ValueType::DOUBLE
        && lhsCall.children[1]->type == NodeType::COLON_EXPR
        && lhsCall.children[1]->children.empty()
        && lhsCall.children[2]->type != NodeType::COLON_EXPR
        && ((rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue)
             && rhs.strValue != base && !arrayAt(rhs.strValue).is2D
             && !arrayAt(rhs.strValue).isND
             && arrayAt(rhs.strValue).dtype == ValueType::DOUBLE)
            || hasRhsVecLit)
        && inferExpr(*lhsCall.children[2], types_, reg_, classes_).type.shape.isScalar()) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("column-slice write to a read-only matrix parameter '" + base + "'");
        const keel::String Arows = dimExpr(ai, 0), Acols = dimExpr(ai, 1);
        endStack_.push_back(Acols.clone());  // `end` in the column index = cols
        const keel::String j = emitExpr(*lhsCall.children[2]);
        endStack_.pop_back();
        line("{");
        ++indent_;
        keel::String colData, colLen;
        if (hasRhsVecLit) {
            keel::String elems;
            for (keel::usize k = 0; k < rhsVecLit.size(); ++k)
                elems += (k ? ", " : "") + emitExpr(*rhsVecLit[k]);
            line("const double _numkit_lit[] = { " + elems + " };");
            colData.assign("_numkit_lit");
            colLen  = toStr(rhsVecLit.size());
        } else {
            const ArrayInfo &col = arrayAt(rhs.strValue);
            colData = col.dataExpr.clone();
            colLen  = col.lenVar.clone();
        }
        line("const std::size_t _numkit_j0 = numkit_rt::check_idx1(" + j + ", " + Acols
             + ", \"numkit: column index out of bounds\");");
        line("if (" + colLen + " != " + Arows + ")");
        line("    throw std::out_of_range(\"numkit: column assignment length mismatch\");");
        line("const std::size_t _numkit_off = _numkit_j0 * " + Arows + ";");
        open("for (std::size_t _numkit_i = 0; _numkit_i < " + Arows + "; ++_numkit_i)");
        line(ptr + "[_numkit_off + _numkit_i] = " + colData + "[_numkit_i];");
        close();
        --indent_;
        line("}");
        return;
    }

    // 2-D ROW slice write: A(i, :) = row -> overwrite row i (1-based) of a 2-D matrix
    // with the 1-D vector row (length = cols). The mirror of the column write above; in
    // column-major storage row i is STRIDED: A[(i-1) + j*rows] = row[j] for j in
    // [0, cols). Works for a KnownDims 2-D OR a runtime-dim 2-D (dims via dimExpr).
    // Bounds-checked i, length-checked row; A must be writable. v1: A 2-D DOUBLE, row a
    // distinct 1-D DOUBLE array var or inline scalar vector literal, i scalar.
    if (lhsCall.children.size() == 3
        && (ai.is2D || (ai.isND && ai.ndDims.size() == 2)) && ai.dtype == ValueType::DOUBLE
        && lhsCall.children[1]->type != NodeType::COLON_EXPR
        && lhsCall.children[2]->type == NodeType::COLON_EXPR
        && lhsCall.children[2]->children.empty()
        && ((rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue)
             && rhs.strValue != base && !arrayAt(rhs.strValue).is2D
             && !arrayAt(rhs.strValue).isND
             && arrayAt(rhs.strValue).dtype == ValueType::DOUBLE)
            || hasRhsVecLit)
        && inferExpr(*lhsCall.children[1], types_, reg_, classes_).type.shape.isScalar()) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("row-slice write to a read-only matrix parameter '" + base + "'");
        const keel::String Arows = dimExpr(ai, 0), Acols = dimExpr(ai, 1);
        endStack_.push_back(Arows.clone());  // `end` in the row index = rows
        const keel::String i = emitExpr(*lhsCall.children[1]);
        endStack_.pop_back();
        line("{");
        ++indent_;
        keel::String rowData, rowLen;
        if (hasRhsVecLit) {
            keel::String elems;
            for (keel::usize k = 0; k < rhsVecLit.size(); ++k)
                elems += (k ? ", " : "") + emitExpr(*rhsVecLit[k]);
            line("const double _numkit_lit[] = { " + elems + " };");
            rowData.assign("_numkit_lit");
            rowLen  = toStr(rhsVecLit.size());
        } else {
            const ArrayInfo &row = arrayAt(rhs.strValue);
            rowData = row.dataExpr.clone();
            rowLen  = row.lenVar.clone();
        }
        line("const std::size_t _numkit_i0 = numkit_rt::check_idx1(" + i + ", " + Arows
             + ", \"numkit: row index out of bounds\");");
        line("if (" + rowLen + " != " + Acols + ")");
        line("    throw std::out_of_range(\"numkit: row assignment length mismatch\");");
        open("for (std::size_t _numkit_j = 0; _numkit_j < " + Acols + "; ++_numkit_j)");
        line(ptr + "[_numkit_i0 + _numkit_j * " + Arows + "] = "
             + rowData + "[_numkit_j];");
        close();
        --indent_;
        line("}");
        return;
    }

    // 2-D ROW compound-slice write: A(i, :) = <row_slice_expr> where the RHS mixes
    // scalars, 1-D DOUBLE row vectors, and 2-D DOUBLE matrix row slices M(r, :).
    if (lhsCall.children.size() == 3
        && (ai.is2D || (ai.isND && ai.ndDims.size() == 2)) && ai.dtype == ValueType::DOUBLE
        && lhsCall.children[1]->type != NodeType::COLON_EXPR
        && lhsCall.children[2]->type == NodeType::COLON_EXPR
        && lhsCall.children[2]->children.empty()
        && inferExpr(*lhsCall.children[1], types_, reg_, classes_).type.shape.isScalar()
        && inferExpr(rhs, types_, reg_, classes_).type.isConcrete()
        && !inferExpr(rhs, types_, reg_, classes_).type.shape.isScalar()
        && inferExpr(rhs, types_, reg_, classes_).type.dtype == ValueType::DOUBLE) {
        keel::Array<RowSliceRef>    slices;
        keel::HashSet<keel::String> vec1Ds;
        if (collectRowSliceExpr(rhs, slices, vec1Ds) && (!slices.empty() || !vec1Ds.empty())) {
            if (!ai.isLocal && !ai.isOutput)
                unsupported("row-slice write to a read-only matrix parameter '" + base + "'");
            const keel::String Arows = dimExpr(ai, 0), Acols = dimExpr(ai, 1);
            endStack_.push_back(Arows.clone());
            const keel::String iExpr = emitExpr(*lhsCall.children[1]);
            endStack_.pop_back();

            line("{");
            ++indent_;
            line("const std::size_t _numkit_i0 = numkit_rt::check_idx1(" + iExpr + ", " + Arows
                 + ", \"numkit: row index out of bounds\");");
            for (const keel::String &vn : sortedKeys(vec1Ds)) {
                const ArrayInfo &va = arrayAt(vn);
                line("if (" + va.lenVar + " != " + Acols + ")");
                line("    throw std::out_of_range(\"numkit: row assignment length mismatch\");");
            }
            auto savedOverrides = keel::move(nodeOverrideExpr_);
            nodeOverrideExpr_.clear();
            for (keel::usize sk = 0; sk < slices.size(); ++sk) {
                const RowSliceRef &sr    = slices[sk];
                const ArrayInfo   &ma    = arrayAt(sr.matVar);
                const keel::String mRows = dimExpr(ma, 0), mCols = dimExpr(ma, 1);
                endStack_.push_back(mRows.clone());
                const keel::String rsE = emitExpr(*sr.rowSub);
                endStack_.pop_back();
                const keel::String rsV = "_numkit_rs" + toStr(sk);
                line("const std::size_t " + rsV + " = numkit_rt::check_idx1(" + rsE + ", " + mRows
                     + ", \"numkit: row index out of bounds\");");
                if (mCols != Acols) {
                    line("if (" + mCols + " != " + Acols + ")");
                    line("    throw std::out_of_range(\"numkit: row assignment length mismatch\");");
                }
                nodeOverrideExpr_.put(sr.callNode,
                                      ma.dataExpr + "[" + rsV + " + _numkit_j * " + mRows + "]");
            }
            keel::String savedElemCtx = keel::move(elementCtx_);
            elementCtx_.assign("_numkit_j");
            const keel::String rhsElem = emitExpr(rhs);
            elementCtx_       = keel::move(savedElemCtx);
            nodeOverrideExpr_ = keel::move(savedOverrides);

            open("for (std::size_t _numkit_j = 0; _numkit_j < " + Acols + "; ++_numkit_j)");
            line(ptr + "[_numkit_i0 + _numkit_j * " + Arows + "] = " + rhsElem + ";");
            close();
            --indent_;
            line("}");
            return;
        }
    }

    // 2-D COLUMN scalar-fill: A(:, j) = s -> set every element of column j (1-based) to
    // the scalar s (broadcast). Sibling of the column VECTOR write above; reached only for
    // a scalar rhs (the vector branch already returned for an array-var rhs, so the two are
    // disjoint). Common idiom: A(:,j) = 0. Column-major, so column j is the contiguous
    // block A[(j-1)*rows .. +rows). Works for KnownDims or runtime-dim 2-D (dims via dimExpr).
    if (lhsCall.children.size() == 3
        && (ai.is2D || (ai.isND && ai.ndDims.size() == 2)) && ai.dtype == ValueType::DOUBLE
        && lhsCall.children[1]->type == NodeType::COLON_EXPR
        && lhsCall.children[1]->children.empty()
        && lhsCall.children[2]->type != NodeType::COLON_EXPR
        && inferExpr(rhs, types_, reg_, classes_).type.isConcrete()
        && inferExpr(rhs, types_, reg_, classes_).type.shape.isScalar()
        && inferExpr(*lhsCall.children[2], types_, reg_, classes_).type.shape.isScalar()) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("column-slice fill to a read-only matrix parameter '" + base + "'");
        const keel::String Arows = dimExpr(ai, 0), Acols = dimExpr(ai, 1);
        endStack_.push_back(Acols.clone());  // `end` in the column index = cols
        const keel::String j = emitExpr(*lhsCall.children[2]);
        endStack_.pop_back();
        line("{");
        ++indent_;
        line(cppScalarType(ai.dtype) + " _numkit_fv = " + emitExpr(rhs) + ";");
        line("const std::size_t _numkit_j0 = numkit_rt::check_idx1(" + j + ", " + Acols
             + ", \"numkit: column index out of bounds\");");
        line("const std::size_t _numkit_off = _numkit_j0 * " + Arows + ";");
        open("for (std::size_t _numkit_i = 0; _numkit_i < " + Arows + "; ++_numkit_i)");
        line(ptr + "[_numkit_off + _numkit_i] = _numkit_fv;");
        close();
        --indent_;
        line("}");
        return;
    }

    // 2-D ROW scalar-fill: A(i, :) = s -> set every element of row i (1-based) to the
    // scalar s (broadcast). Mirror of the column scalar-fill; in column-major storage row i
    // is STRIDED: A[(i-1) + j*rows] for j in [0, cols). Reached only for a scalar rhs.
    if (lhsCall.children.size() == 3
        && (ai.is2D || (ai.isND && ai.ndDims.size() == 2)) && ai.dtype == ValueType::DOUBLE
        && lhsCall.children[1]->type != NodeType::COLON_EXPR
        && lhsCall.children[2]->type == NodeType::COLON_EXPR
        && lhsCall.children[2]->children.empty()
        && inferExpr(rhs, types_, reg_, classes_).type.isConcrete()
        && inferExpr(rhs, types_, reg_, classes_).type.shape.isScalar()
        && inferExpr(*lhsCall.children[1], types_, reg_, classes_).type.shape.isScalar()) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("row-slice fill to a read-only matrix parameter '" + base + "'");
        const keel::String Arows = dimExpr(ai, 0), Acols = dimExpr(ai, 1);
        endStack_.push_back(Arows.clone());  // `end` in the row index = rows
        const keel::String i = emitExpr(*lhsCall.children[1]);
        endStack_.pop_back();
        line("{");
        ++indent_;
        line(cppScalarType(ai.dtype) + " _numkit_fv = " + emitExpr(rhs) + ";");
        line("const std::size_t _numkit_i0 = numkit_rt::check_idx1(" + i + ", " + Arows
             + ", \"numkit: row index out of bounds\");");
        open("for (std::size_t _numkit_j = 0; _numkit_j < " + Acols + "; ++_numkit_j)");
        line(ptr + "[_numkit_i0 + _numkit_j * " + Arows + "] = _numkit_fv;");
        close();
        --indent_;
        line("}");
        return;
    }

    // page-slice WRITE A(:,:,k) = M: write a 2-D m x n matrix M into page k of a rank-3 A
    // (phase N4, the WRITE sibling of the N3 page-slice read). Column-major: page k (1-based)
    // is the CONTIGUOUS block A[(k-1)*m*n ..] -> a straight copy from M. A writable; bounds-
    // checked k (end = size(A,3)); m,n size guard. v1: rank-3 DOUBLE A, two leading bare colons
    // + a scalar k, rhs a distinct 2-D DOUBLE matrix var. Placed BEFORE the N-D write branch
    // (which refuses colon subscripts).
    if (ai.isND && ai.ndDims.size() == 3 && ai.dtype == ValueType::DOUBLE
        && lhsCall.children.size() == 4
        && lhsCall.children[1]->type == NodeType::COLON_EXPR && lhsCall.children[1]->children.empty()
        && lhsCall.children[2]->type == NodeType::COLON_EXPR && lhsCall.children[2]->children.empty()
        && lhsCall.children[3]->type != NodeType::COLON_EXPR
        && rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue) && rhs.strValue != base
        && (arrayAt(rhs.strValue).is2D
            || (arrayAt(rhs.strValue).isND && arrayAt(rhs.strValue).ndDims.size() == 2))
        && arrayAt(rhs.strValue).dtype == ValueType::DOUBLE
        && inferExpr(*lhsCall.children[3], types_, reg_, classes_).type.shape.isScalar()) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("page-slice write to a read-only array parameter '" + base + "'");
        const ArrayInfo  &M = arrayAt(rhs.strValue);  // the 2-D page source
        const keel::String m = dimExpr(ai, 0), n = dimExpr(ai, 1), p = dimExpr(ai, 2);
        endStack_.push_back(p.clone());  // `end` in the page index = size(A,3)
        const keel::String k = emitExpr(*lhsCall.children[3]);
        endStack_.pop_back();
        line("{");
        ++indent_;
        line("const std::size_t _numkit_m = " + m + ";");
        line("const std::size_t _numkit_n = " + n + ";");
        line("if (" + dimExpr(M, 0) + " != _numkit_m || " + dimExpr(M, 1) + " != _numkit_n)");
        line("    throw std::out_of_range(\"numkit: page-slice assignment size mismatch\");");
        line("const std::size_t _numkit_k0 = numkit_rt::check_idx1(" + k + ", " + p
             + ", \"numkit: page index out of bounds\");");
        line("const std::size_t _numkit_pg = _numkit_m * _numkit_n;");
        line("const std::size_t _numkit_off = _numkit_k0 * _numkit_pg;");
        open("for (std::size_t _numkit_i = 0; _numkit_i < _numkit_pg; ++_numkit_i)");
        line(ptr + "[_numkit_off + _numkit_i] = " + M.dataExpr + "[_numkit_i];");
        close();
        --indent_;
        line("}");
        return;
    }

    if (tryEmit2DStencilWrite(lhsCall, rhs))
        return;

    // 2-D COLUMN-RANGE WRITE A(:, j1:j2) = B: write a 2-D rows x (j2-j1+1) matrix B into columns
    // j1..j2 of a 2-D A (phase N22, the write sibling of the 2-D column-range read). Column-major:
    // columns j1..j2 are the CONTIGUOUS block A[(j1-1)*rows .. j2*rows] -> a straight copy from B.
    // A writable; bounds-checked range (end = cols); a numel guard on B (rows*(j2-j1+1)). v1: 2-D
    // DOUBLE A (KnownDims or runtime), a leading bare colon + a step-1 range j1:j2, rhs a distinct
    // 2-D DOUBLE array var or inline scalar matrix literal. Placed before the rank-3+ trailing-range write.
    if ((ai.is2D || (ai.isND && ai.ndDims.size() == 2)) && ai.dtype == ValueType::DOUBLE
        && lhsCall.children.size() == 3
        && lhsCall.children[1]->type == NodeType::COLON_EXPR && lhsCall.children[1]->children.empty()
        && lhsCall.children[2]->type == NodeType::COLON_EXPR && lhsCall.children[2]->children.size() == 2
        && ((rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue) && rhs.strValue != base
             && (arrayAt(rhs.strValue).is2D
                 || (arrayAt(rhs.strValue).isND && arrayAt(rhs.strValue).ndDims.size() == 2))
             && arrayAt(rhs.strValue).dtype == ValueType::DOUBLE)
            || hasRhsGridLit)) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("column-range write to a read-only matrix parameter '" + base + "'");
        const keel::String rows = dimExpr(ai, 0), cols = dimExpr(ai, 1);
        const ASTNode    &rng  = *lhsCall.children[2];  // j1:j2
        endStack_.push_back(cols.clone());              // `end` in the column index = cols
        const keel::String j1 = emitExpr(*rng.children[0]);
        const keel::String j2 = emitExpr(*rng.children[1]);
        endStack_.pop_back();
        line("{");
        ++indent_;
        keel::String bData, bNumel;
        if (hasRhsGridLit) {
            keel::String elems;
            for (keel::usize k = 0; k < rhsGridLit.size(); ++k)
                elems += (k ? ", " : "") + emitExpr(*rhsGridLit[k]);
            line("const double _numkit_lit[] = { " + elems + " };");
            bData.assign("_numkit_lit");
            bNumel = toStr(rhsGridLit.size());
        } else {
            const ArrayInfo &B = arrayAt(rhs.strValue);
            bData  = B.dataExpr.clone();
            bNumel = "(" + dimExpr(B, 0) + " * " + dimExpr(B, 1) + ")";
        }
        line("const std::size_t _numkit_rows = " + rows + ";");
        line("const std::size_t _numkit_j1_0 = numkit_rt::check_idx1(" + j1 + ", " + cols
             + ", \"numkit: column range out of bounds\");");
        line("const std::size_t _numkit_j2_0 = numkit_rt::check_idx1(" + j2 + ", " + cols
             + ", \"numkit: column range out of bounds\");");
        line("if (_numkit_j2_0 < _numkit_j1_0)");
        line("    throw std::out_of_range(\"numkit: column range out of bounds\");");
        line("const std::size_t _numkit_nc = _numkit_j2_0 - _numkit_j1_0 + 1;");
        line("if (" + bNumel + " != _numkit_rows * _numkit_nc)");
        line("    throw std::out_of_range(\"numkit: column-range assignment size mismatch\");");
        line("const std::size_t _numkit_off = _numkit_j1_0 * _numkit_rows;");
        open("for (std::size_t _numkit_i = 0; _numkit_i < _numkit_rows * _numkit_nc; ++_numkit_i)");
        line(ptr + "[_numkit_off + _numkit_i] = " + bData + "[_numkit_i];");
        close();
        --indent_;
        line("}");
        return;
    }

    // 2-D ROW-RANGE WRITE A(i1:i2, :) = B: write a 2-D (i2-i1+1) x cols matrix B into rows i1..i2
    // of a 2-D A (phase N23, the write sibling of the 2-D row-range read). STRIDED (a row block is
    // not contiguous in column-major): for each column j write the run A[(i1-1)+j*rows .. i2+j*rows)
    // from B's column j. A writable; bounds-checked range (end = rows); a numel guard on B
    // ((i2-i1+1)*cols). v1: 2-D DOUBLE A, a leading step-1 range i1:i2 + a trailing bare colon, rhs
    // a distinct 2-D DOUBLE array var or inline scalar matrix literal. Placed before the rank-3+ trailing-range write.
    if ((ai.is2D || (ai.isND && ai.ndDims.size() == 2)) && ai.dtype == ValueType::DOUBLE
        && lhsCall.children.size() == 3
        && lhsCall.children[1]->type == NodeType::COLON_EXPR && lhsCall.children[1]->children.size() == 2
        && lhsCall.children[2]->type == NodeType::COLON_EXPR && lhsCall.children[2]->children.empty()
        && ((rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue) && rhs.strValue != base
             && (arrayAt(rhs.strValue).is2D
                 || (arrayAt(rhs.strValue).isND && arrayAt(rhs.strValue).ndDims.size() == 2))
             && arrayAt(rhs.strValue).dtype == ValueType::DOUBLE)
            || hasRhsGridLit)) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("row-range write to a read-only matrix parameter '" + base + "'");
        const keel::String rows = dimExpr(ai, 0), cols = dimExpr(ai, 1);
        const ASTNode    &rng  = *lhsCall.children[1];  // i1:i2
        endStack_.push_back(rows.clone());              // `end` in the row index = rows
        const keel::String i1 = emitExpr(*rng.children[0]);
        const keel::String i2 = emitExpr(*rng.children[1]);
        endStack_.pop_back();
        line("{");
        ++indent_;
        keel::String bData, bNumel;
        if (hasRhsGridLit) {
            keel::String elems;
            for (keel::usize k = 0; k < rhsGridLit.size(); ++k)
                elems += (k ? ", " : "") + emitExpr(*rhsGridLit[k]);
            line("const double _numkit_lit[] = { " + elems + " };");
            bData.assign("_numkit_lit");
            bNumel = toStr(rhsGridLit.size());
        } else {
            const ArrayInfo &B = arrayAt(rhs.strValue);
            bData  = B.dataExpr.clone();
            bNumel = "(" + dimExpr(B, 0) + " * " + dimExpr(B, 1) + ")";
        }
        line("const std::size_t _numkit_rows = " + rows + ";");
        line("const std::size_t _numkit_cols = " + cols + ";");
        line("const std::size_t _numkit_r0 = numkit_rt::check_idx1(" + i1
             + ", _numkit_rows, \"numkit: row range out of bounds\");");
        line("const std::size_t _numkit_r1 = numkit_rt::check_idx1(" + i2
             + ", _numkit_rows, \"numkit: row range out of bounds\");");
        line("if (_numkit_r1 < _numkit_r0)");
        line("    throw std::out_of_range(\"numkit: row range out of bounds\");");
        line("const std::size_t _numkit_nr = _numkit_r1 - _numkit_r0 + 1;");
        line("if (" + bNumel + " != _numkit_nr * _numkit_cols)");
        line("    throw std::out_of_range(\"numkit: row-range assignment size mismatch\");");
        open("for (std::size_t _numkit_j = 0; _numkit_j < _numkit_cols; ++_numkit_j)");
        open("for (std::size_t _numkit_r = 0; _numkit_r < _numkit_nr; ++_numkit_r)");
        line(ptr + "[(_numkit_r0 + _numkit_r) + _numkit_j * _numkit_rows] = " + bData
             + "[_numkit_r + _numkit_j * _numkit_nr];");
        close();
        close();
        --indent_;
        line("}");
        return;
    }

    // 2-D BOTH-RANGE WRITE A(i1:i2, j1:j2) = B: write a 2-D (i2-i1+1) x (j2-j1+1) matrix B into the
    // sub-block rows i1..i2 x columns j1..j2 of a 2-D A (phase N24, the write sibling of the both-
    // range read). STRIDED: for each kept column cc = j1-1+c, write the row run A[(i1-1)+cc*rows ..
    // i2+cc*rows) from B's column c. A writable; both ranges bounds-checked; a numel guard on B
    // ((i2-i1+1)*(j2-j1+1)). v1: 2-D DOUBLE A, two step-1 ranges, rhs a distinct 2-D DOUBLE var or inline scalar matrix literal.
    if ((ai.is2D || (ai.isND && ai.ndDims.size() == 2)) && ai.dtype == ValueType::DOUBLE
        && lhsCall.children.size() == 3
        && lhsCall.children[1]->type == NodeType::COLON_EXPR && lhsCall.children[1]->children.size() == 2
        && lhsCall.children[2]->type == NodeType::COLON_EXPR && lhsCall.children[2]->children.size() == 2
        && ((rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue) && rhs.strValue != base
             && (arrayAt(rhs.strValue).is2D
                 || (arrayAt(rhs.strValue).isND && arrayAt(rhs.strValue).ndDims.size() == 2))
             && arrayAt(rhs.strValue).dtype == ValueType::DOUBLE)
            || hasRhsGridLit)) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("block-range write to a read-only matrix parameter '" + base + "'");
        const keel::String rows = dimExpr(ai, 0), cols = dimExpr(ai, 1);
        const ASTNode    &rr   = *lhsCall.children[1];  // i1:i2
        const ASTNode    &cr   = *lhsCall.children[2];  // j1:j2
        endStack_.push_back(rows.clone());
        const keel::String i1 = emitExpr(*rr.children[0]);
        const keel::String i2 = emitExpr(*rr.children[1]);
        endStack_.pop_back();
        endStack_.push_back(cols.clone());
        const keel::String j1 = emitExpr(*cr.children[0]);
        const keel::String j2 = emitExpr(*cr.children[1]);
        endStack_.pop_back();
        line("{");
        ++indent_;
        keel::String bData, bNumel;
        if (hasRhsGridLit) {
            keel::String elems;
            for (keel::usize k = 0; k < rhsGridLit.size(); ++k)
                elems += (k ? ", " : "") + emitExpr(*rhsGridLit[k]);
            line("const double _numkit_lit[] = { " + elems + " };");
            bData.assign("_numkit_lit");
            bNumel = toStr(rhsGridLit.size());
        } else {
            const ArrayInfo &B = arrayAt(rhs.strValue);
            bData  = B.dataExpr.clone();
            bNumel = "(" + dimExpr(B, 0) + " * " + dimExpr(B, 1) + ")";
        }
        line("const std::size_t _numkit_rows = " + rows + ";");
        line("const std::size_t _numkit_cols = " + cols + ";");
        line("const std::size_t _numkit_r0 = numkit_rt::check_idx1(" + i1
             + ", _numkit_rows, \"numkit: row range out of bounds\");");
        line("const std::size_t _numkit_r1 = numkit_rt::check_idx1(" + i2
             + ", _numkit_rows, \"numkit: row range out of bounds\");");
        line("if (_numkit_r1 < _numkit_r0)");
        line("    throw std::out_of_range(\"numkit: row range out of bounds\");");
        line("const std::size_t _numkit_c0 = numkit_rt::check_idx1(" + j1
             + ", _numkit_cols, \"numkit: column range out of bounds\");");
        line("const std::size_t _numkit_c1 = numkit_rt::check_idx1(" + j2
             + ", _numkit_cols, \"numkit: column range out of bounds\");");
        line("if (_numkit_c1 < _numkit_c0)");
        line("    throw std::out_of_range(\"numkit: column range out of bounds\");");
        line("const std::size_t _numkit_nr = _numkit_r1 - _numkit_r0 + 1;");
        line("const std::size_t _numkit_nc = _numkit_c1 - _numkit_c0 + 1;");
        line("if (" + bNumel + " != _numkit_nr * _numkit_nc)");
        line("    throw std::out_of_range(\"numkit: block-range assignment size mismatch\");");
        open("for (std::size_t _numkit_c = 0; _numkit_c < _numkit_nc; ++_numkit_c)");
        open("for (std::size_t _numkit_r = 0; _numkit_r < _numkit_nr; ++_numkit_r)");
        line(ptr + "[(_numkit_r0 + _numkit_r) + (_numkit_c0 + _numkit_c) * _numkit_rows] = " + bData
             + "[_numkit_r + _numkit_c * _numkit_nr];");
        close();
        close();
        --indent_;
        line("}");
        return;
    }

    // trailing-RANGE WRITE A(:,...,:,k1:k2) = B: write a rank-r array B into the contiguous
    // trailing-dim block k1..k2 of a rank-r A (r >= 3; phase N20 r=3 page-range + N21 r=4 slab-
    // range write, the WRITE sibling of the trailing-range read). Column-major: the leading
    // (r-1) dims form a slab of size d0*..*d(r-2), and the trailing values k1..k2 are the
    // CONTIGUOUS block A[(k1-1)*slab .. k2*slab] -> a straight copy from B. A writable; bounds-
    // checked range (end = size(A,r)); a numel guard on B (slab*(k2-k1+1)). v1: rank-3/4 DOUBLE
    // A, (r-1) leading bare colons + a step-1 range k1:k2, rhs a distinct rank-r DOUBLE array
    // var. Placed before the N-D write branch.
    if (ai.isND && ai.ndDims.size() >= 3 && ai.dtype == ValueType::DOUBLE
        && lhsCall.children.size() == ai.ndDims.size() + 1
        && rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue) && rhs.strValue != base
        && arrayAt(rhs.strValue).isND
        && arrayAt(rhs.strValue).ndDims.size() == ai.ndDims.size()
        && arrayAt(rhs.strValue).dtype == ValueType::DOUBLE) {
        const keel::usize r = ai.ndDims.size();
        bool              ok = lhsCall.children[r]->type == NodeType::COLON_EXPR
                  && lhsCall.children[r]->children.size() == 2;
        for (keel::usize i = 1; i < r && ok; ++i)
            if (!(lhsCall.children[i]->type == NodeType::COLON_EXPR
                  && lhsCall.children[i]->children.empty()))
                ok = false;
        if (ok) {
            if (!ai.isLocal && !ai.isOutput)
                unsupported("range write to a read-only array parameter '" + base + "'");
            const ArrayInfo  &B       = arrayAt(rhs.strValue);  // value source
            const keel::String lastDim = dimExpr(ai, r - 1);
            const ASTNode    &rng     = *lhsCall.children[r];  // k1:k2
            endStack_.push_back(lastDim.clone());              // `end` in the range = size(A,r)
            const keel::String k1 = emitExpr(*rng.children[0]);
            const keel::String k2 = emitExpr(*rng.children[1]);
            endStack_.pop_back();
            line("{");
            ++indent_;
            keel::String slabExpr, bNumel;
            for (keel::usize i = 0; i + 1 < r; ++i) {
                line("const std::size_t _numkit_d" + toStr(i) + " = " + dimExpr(ai, i) + ";");
                slabExpr += (i ? " * " : "") + ("_numkit_d" + toStr(i));
            }
            for (keel::usize i = 0; i < r; ++i) bNumel += (i ? " * " : "") + dimExpr(B, i);
            line("const std::size_t _numkit_slab = " + slabExpr + ";");
            line("const std::size_t _numkit_k1_0 = numkit_rt::check_idx1(" + k1 + ", " + lastDim
                 + ", \"numkit: range out of bounds\");");
            line("const std::size_t _numkit_k2_0 = numkit_rt::check_idx1(" + k2 + ", " + lastDim
                 + ", \"numkit: range out of bounds\");");
            line("if (_numkit_k2_0 < _numkit_k1_0)");
            line("    throw std::out_of_range(\"numkit: range out of bounds\");");
            line("const std::size_t _numkit_nb = _numkit_k2_0 - _numkit_k1_0 + 1;");
            line("if ((" + bNumel + ") != _numkit_slab * _numkit_nb)");
            line("    throw std::out_of_range(\"numkit: range assignment size mismatch\");");
            line("const std::size_t _numkit_off = _numkit_k1_0 * _numkit_slab;");
            open("for (std::size_t _numkit_i = 0; _numkit_i < _numkit_slab * _numkit_nb; ++_numkit_i)");
            line(ptr + "[_numkit_off + _numkit_i] = " + B.dataExpr + "[_numkit_i];");
            close();
            --indent_;
            line("}");
            return;
        }
    }

    // GENERAL scalar/colon slice WRITE A(s_0..s_{r-1}) = rhs for a rank r >= 4 A (the WRITE
    // sibling of the rank-4+ general slice read). Each subscript is a bare colon or a scalar
    // (>=1 of each). The kept slice dims (colon -> size(A,k), scalar -> 1, trailing scalars
    // drop) describe a column-major region; rhs (a distinct array var) supplies the values in
    // column-major order. STRIDED scatter: A flat = base(from the scalar subscripts, kept AND
    // dropped) + sum over kept COLON dims of j_k * As_k; A[flat] = rhs[o]. Per-axis bounds
    // checks on the scalars + a numel guard on rhs. v1: rank-4+ writable DOUBLE A, all bare-
    // colon/scalar subscripts, rhs a distinct DOUBLE array var. Placed before the N-D write
    // branch (which refuses colon subscripts).
    if (ai.isND && ai.ndDims.size() >= 4 && ai.dtype == ValueType::DOUBLE
        && lhsCall.children.size() - 1 == ai.ndDims.size()
        && rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue) && rhs.strValue != base
        && arrayAt(rhs.strValue).dtype == ValueType::DOUBLE) {
        const keel::usize r = ai.ndDims.size();
        keel::Array<bool> colon(r, false);
        keel::i32               lastCol = -1, scalarN = 0;
        bool              allCS = true;
        for (keel::usize k = 0; k < r; ++k) {
            const ASTNode &s     = *lhsCall.children[k + 1];
            const bool     isCol = s.type == NodeType::COLON_EXPR && s.children.empty();
            colon[k]             = isCol;
            if (isCol)
                lastCol = keel::as<keel::i32>(k);
            else if (s.type != NodeType::COLON_EXPR
                     && inferExpr(s, types_, reg_, classes_).type.shape.isScalar())
                ++scalarN;
            else {
                allCS = false;
                break;
            }
        }
        if (allCS && lastCol >= 0 && scalarN > 0) {
            if (!ai.isLocal && !ai.isOutput)
                unsupported("slice write to a read-only array parameter '" + base + "'");
            const keel::usize keptRank = keel::as<keel::usize>(lastCol) + 1 < 2
                                             ? 2u
                                             : keel::as<keel::usize>(lastCol) + 1;
            const ArrayInfo  &R        = arrayAt(rhs.strValue);  // value source
            line("{");
            ++indent_;
            line("const std::size_t _numkit_As0 = 1;");  // A column-major strides
            for (keel::usize k = 1; k < r; ++k)
                line("const std::size_t _numkit_As" + toStr(k) + " = _numkit_As"
                     + toStr(k - 1) + " * (" + dimExpr(ai, k - 1) + ");");
            line("std::size_t _numkit_base = 0;");  // fixed offset from the scalar subscripts
            for (keel::usize k = 0; k < r; ++k) {
                if (colon[k]) continue;
                endStack_.push_back(dimExpr(ai, k));
                const keel::String sk = emitExpr(*lhsCall.children[k + 1]);
                endStack_.pop_back();
                line("{ const std::size_t _numkit_s = numkit_rt::check_idx1(" + sk + ", " + dimExpr(ai, k)
                     + ", \"numkit: slice index out of bounds\");");
                line("  _numkit_base += _numkit_s * _numkit_As" + toStr(k) + "; }");
            }
            for (keel::usize kk = 0; kk < keptRank; ++kk)  // kept (output) dims
                line("const std::size_t _numkit_Bd" + toStr(kk) + " = "
                     + (colon[kk] ? dimExpr(ai, kk) : keel::String("1")) + ";");
            line("const std::size_t _numkit_Bs0 = 1;");  // kept-region strides
            for (keel::usize kk = 1; kk < keptRank; ++kk)
                line("const std::size_t _numkit_Bs" + toStr(kk) + " = _numkit_Bs"
                     + toStr(kk - 1) + " * _numkit_Bd" + toStr(kk - 1) + ";");
            keel::String numel = keel::String::from("_numkit_Bd0");
            for (keel::usize kk = 1; kk < keptRank; ++kk) numel += " * _numkit_Bd" + toStr(kk);
            keel::String rNumel;  // rhs element count
            if (R.isND) {
                rNumel = R.ndDims[0].clone();
                for (keel::usize i = 1; i < R.ndDims.size(); ++i) rNumel += " * " + R.ndDims[i];
            } else if (R.is2D) {
                rNumel = dimExpr(R, 0) + " * " + dimExpr(R, 1);
            } else {
                rNumel = R.lenVar.clone();
            }
            line("if ((" + rNumel + ") != (" + numel + "))");
            line("    throw std::out_of_range(\"numkit: slice assignment size mismatch\");");
            open("for (std::size_t _numkit_o = 0; _numkit_o < (" + numel + "); ++_numkit_o)");
            line("std::size_t _numkit_af = _numkit_base;");
            for (keel::usize kk = 0; kk < keptRank; ++kk)
                if (colon[kk])
                    line("_numkit_af += ((_numkit_o / _numkit_Bs" + toStr(kk) + ") % _numkit_Bd"
                         + toStr(kk) + ") * _numkit_As" + toStr(kk) + ";");
            line(ptr + "[_numkit_af] = " + R.dataExpr + "[_numkit_o];");
            close();
            --indent_;
            line("}");
            return;
        }
    }

    // Rank-N (N>=3) AND runtime-dim 2-D write A(i,j,k,...) = v -> column-major
    // numkit_rt::indexN_set. The companions in ai.ndDims give the per-axis sizes, so a
    // SCALAR-subscript element store works for any rank, including a runtime-dim 2-D
    // matrix (the canonical `A = zeros(m,n); A(i,j) = v` fill). A colon subscript (a
    // slice write A(i,:) = row) is refused here -- scalar subscripts only (v1) -- so it
    // is a clean boundary rather than a mis-emit of emitExpr on a bare colon. EXCEPTION:
    // a single LOGICAL-array subscript A(A>0)=... is a masked scatter (linear over the
    // flat buffer), not an N-D element write -> fall through to the masked-write branch.
    bool singleLogicalMask = false;
    if (lhsCall.children.size() == 2) {
        const InferredType st = inferExpr(*lhsCall.children[1], types_, reg_, classes_).type;
        singleLogicalMask =
            st.isConcrete() && st.dtype == ValueType::LOGICAL && !st.shape.isScalar();
    }
    if (ai.isND && !singleLogicalMask) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("N-D write to a read-only matrix parameter '" + base + "'");
        if (lhsCall.children.size() - 1 != ai.ndDims.size())
            unsupported("N-D index arity for '" + base + "' (expected "
                        + toStr(ai.ndDims.size()) + " subscripts)");
        for (keel::usize i = 1; i < lhsCall.children.size(); ++i)
            if (lhsCall.children[i]->type == NodeType::COLON_EXPR)
                unsupported("N-D slice write (a colon subscript) for '" + base
                            + "' -- scalar subscripts only (v1)");
        if (ai.ndDims.size() == 2 && lhsCall.children.size() == 3) {
            const AbstractValue av1 = inferExpr(*lhsCall.children[1], types_, reg_, classes_);
            const AbstractValue av2 = inferExpr(*lhsCall.children[2], types_, reg_, classes_);
            if (av1.type.shape.isScalar() && av2.type.shape.isScalar()) {
                const keel::String rVar = dimExpr(ai, 0), cVar = dimExpr(ai, 1);
                bool checked1 = false, checked2 = false;
                auto emitSub0 = [&](const ASTNode &sub, keel::usize axis, const keel::String &dimV,
                                    bool &didCheck) -> keel::String {
                    endStack_.push_back(dimV.clone());
                    endSymStack_.push_back(dimSymBound(base, axis));
                    keel::String outE;
                    if (isProvenIntScalarExpr(sub)) {
                        const keel::String iExpr = emitIntScalarExpr(sub);
                        if (isProvenInBounds(sub, dimSymBound(base, axis))) {
                            outE     = "static_cast<std::size_t>(" + iExpr + ") - 1";
                            didCheck = false;
                        } else {
                            outE     = "numkit_rt::check_idx1_i(" + iExpr + ", " + dimV + ", \"numkit: 2-D index out of bounds\")";
                            didCheck = true;
                        }
                    } else {
                        outE     = "numkit_rt::check_idx1(" + emitExpr(sub) + ", " + dimV + ", \"numkit: 2-D index out of bounds\")";
                        didCheck = true;
                    }
                    endSymStack_.pop_back();
                    endStack_.pop_back();
                    return outE;
                };
                const keel::String i0 = emitSub0(*lhsCall.children[1], 0u, rVar, checked1);
                const keel::String j0 = emitSub0(*lhsCall.children[2], 1u, cVar, checked2);
                const keel::String vE = "numkit_rt::cvt<" + cppArrayElemType(ai) + ">::apply(" + emitExpr(rhs) + ")";
                if (!checked1 && !checked2) {
                    line(ptr + "[(" + i0 + ") + (" + j0 + ") * (" + rVar + ")] = " + vE + ";");
                } else {
                    line("{ const auto _numkit_v = " + vE + "; const std::size_t _numkit_i0 = " + i0
                         + "; const std::size_t _numkit_j0 = " + j0 + "; "
                         + ptr + "[_numkit_i0 + _numkit_j0 * (" + rVar + ")] = _numkit_v; }");
                }
                return;
            }
        }
        keel::String dims, subs;
        for (keel::usize k = 0; k < ai.ndDims.size(); ++k) dims += (k ? ", " : "") + ai.ndDims[k];
        for (keel::usize i = 1; i < lhsCall.children.size(); ++i) {
            endStack_.push_back(ai.ndDims[i - 1].clone());
            subs += (i > 1 ? ", " : "") + emitExpr(*lhsCall.children[i]);
            endStack_.pop_back();
        }
        line("numkit_rt::indexN_set(" + ptr + ", {" + dims + "}, {" + subs + "}, " + emitExpr(rhs)
             + ");");
        return;
    }

    // LOGICAL-INDEXING WRITE: `v(m) = rhs` where m is a 1-D/2-D/N-D LOGICAL array var and v is
    // a writable 1-D/2-D/N-D array of any buffer dtype. Supports:
    //   1) Scalar `rhs`: `if (m[i]) v[i] = c;`
    //   2) Same-mask `rhs` (`v(m) = sig(idx(m))`, `v(m) = v(m) .* exp(... * t(m))`): fused single-pass
    //      loop with zero temporary vector allocations (and `par_for` when non-aliasing)!
    //   3) Filtered-vector elementwise `rhs` (`v(m) = (1 - a) .* sig(i0) + a .* sig(i0 + 1)`):
    //      single-pass streaming scatter with running index `_numkit_k` and length check!
    if (lhsCall.children.size() == 2 && lhsCall.children[1]->type == NodeType::IDENTIFIER
        && isArrayVar(lhsCall.children[1]->strValue)
        && arrayAt(lhsCall.children[1]->strValue).dtype == ValueType::LOGICAL) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("logical-indexing write to a read-only array parameter '" + base + "'");
        const keel::String &mName = lhsCall.children[1]->strValue;
        const ArrayInfo    &bm    = arrayAt(mName);
        auto flatNumel = [](const ArrayInfo &a) -> keel::String {
            if (a.isND) {
                keel::String s = a.ndDims[0].clone();
                for (keel::usize i = 1; i < a.ndDims.size(); ++i) s += " * " + a.ndDims[i];
                return s;
            }
            if (a.is2D) return a.rowsVar + " * " + a.colsVar;
            return a.lenVar.clone();
        };
        const keel::String  vNumel  = flatNumel(ai);
        const keel::String  mNumel  = flatNumel(bm);
        const keel::String  dstElem = cppArrayElemType(ai);
        const AbstractValue rhsAV   = inferExpr(rhs, types_, reg_, classes_);
        if (rhsAV.type.isConcrete() && rhsAV.type.shape.isScalar()) {
            line("{");
            ++indent_;
            line("const " + dstElem + " _numkit_c = numkit_rt::cvt<" + dstElem + ">::apply("
                 + emitExpr(rhs) + ");");
            line("const std::size_t _numkit_nv = (" + vNumel + ");");
            line("const std::size_t _numkit_nm = (" + mNumel + ");");
            line("const std::size_t _numkit_n = _numkit_nm < _numkit_nv ? _numkit_nm : _numkit_nv;");
            if (pluginParallel_ && mName != base) {
                open("numkit_rt::par_for(numkit__host, _numkit_n, 65536, "
                     "[&](std::size_t _numkit_b, std::size_t _numkit_e)");
                open("for (std::size_t _numkit_i = _numkit_b; _numkit_i < _numkit_e; ++_numkit_i)");
                line("if (" + bm.dataExpr + "[_numkit_i]) " + ptr + "[_numkit_i] = _numkit_c;");
                close();
                --indent_;
                line("});");
            } else {
                open("for (std::size_t _numkit_i = 0; _numkit_i < _numkit_n; ++_numkit_i)");
                line("if (" + bm.dataExpr + "[_numkit_i]) " + ptr + "[_numkit_i] = _numkit_c;");
                close();
            }
            --indent_;
            line("}");
            return;
        }

        // Case 2: Same-mask `rhs` (`arr(m)` / `sig(idx(m))`).
        struct SameMaskRef {
            keel::String   arrName;
            const ASTNode *callNode = nullptr;
        };
        keel::Array<SameMaskRef> sameMaskRefs;
        bool                     gathersFromBase = false;
        auto collectSameMask = [&](auto &self, const ASTNode &n) -> bool {
            switch (n.type) {
            case NodeType::NUMBER_LITERAL:
            case NodeType::BOOL_LITERAL:
            case NodeType::IMAG_LITERAL:
                return true;
            case NodeType::IDENTIFIER:
                return !isArrayVar(n.strValue) || arrayAt(n.strValue).isEmpty0x0;
            case NodeType::BINARY_OP: {
                if (n.children.size() != 2) return false;
                static constexpr keel::StringRef kEw[] = {
                    "+", "-", ".*", "./", ".\\", ".^", "<", ">", "<=", ">=", "==", "~=", "&", "|"};
                bool okOp = false;
                for (const keel::StringRef s : kEw)
                    if (s == n.strValue) { okOp = true; break; }
                auto isSc = [&](const ASTNode &x) {
                    const Shape s = inferExpr(x, types_, reg_, classes_).type.shape;
                    return s.isScalar()
                           || (s.kind == ShapeKind::KnownDims && s.rows == 0 && s.cols == 0);
                };
                if (n.strValue == "*")
                    okOp = isSc(*n.children[0]) || isSc(*n.children[1]);
                else if (n.strValue == "/")
                    okOp = isSc(*n.children[1]);
                if (!okOp) return false;
                const InferredType bt = inferExpr(n, types_, reg_, classes_).type;
                if (!bt.isConcrete() || isIntegerType(bt.dtype)) return false;
                return self(self, *n.children[0]) && self(self, *n.children[1]);
            }
            case NodeType::UNARY_OP: {
                const InferredType ut = inferExpr(n, types_, reg_, classes_).type;
                if (!ut.isConcrete() || isIntegerType(ut.dtype)) return false;
                return (n.strValue == "-" || n.strValue == "+" || n.strValue == "~")
                       && n.children.size() == 1 && self(self, *n.children[0]);
            }
            case NodeType::CALL: {
                if (n.children.empty() || n.children[0]->type != NodeType::IDENTIFIER) return false;
                const keel::String &callee = n.children[0]->strValue;
                const keel::usize   nargs  = n.children.size() - 1;
                if (isArrayVar(callee)) {
                    if (nargs != 1 || !n.children[1] || n.children[1]->type == NodeType::COLON_EXPR)
                        return false;
                    if (n.children[1]->type == NodeType::IDENTIFIER
                        && n.children[1]->strValue == mName) {
                        sameMaskRefs.push_back(SameMaskRef{callee.clone(), &n});
                        return true;
                    }
                    const InferredType idxT = inferExpr(*n.children[1], types_, reg_, classes_).type;
                    if (!idxT.isConcrete() || idxT.dtype == ValueType::LOGICAL || idxT.shape.isScalar()
                        || idxT.shape.kind == ShapeKind::Unknown)
                        return false;
                    if (callee == base) gathersFromBase = true;
                    return self(self, *n.children[1]);
                }
                ValueType castVt = ValueType::EMPTY;
                const bool isCast = (nargs == 1 && numericCastTarget(callee, castVt));
                const bool isMath = isCast
                                    || (nargs == 1
                                        && (!unaryMathStd(callee).empty() || callee == "sign"
                                            || callee == "real" || callee == "imag"
                                            || callee == "angle" || callee == "conj"
                                            || (callee == "sqrt"
                                                && inferExpr(n, types_, reg_, classes_).type.isConcrete())))
                                    || (nargs == 2 && !binaryMathStd(callee).empty())
                                    || (callee == "complex" && (nargs == 1 || nargs == 2)
                                        && inferExpr(n, types_, reg_, classes_).type.isConcrete());
                if (!isMath) return false;
                for (keel::usize i = 1; i < n.children.size(); ++i)
                    if (!self(self, *n.children[i])) return false;
                return true;
            }
            default:
                return false;
            }
        };
        if (rhsAV.type.isConcrete() && !rhsAV.type.shape.isScalar() && !gathersFromBase
            && collectSameMask(collectSameMask, rhs) && !sameMaskRefs.empty()
            && !gathersFromBase && mName != base) {
            line("{");
            ++indent_;
            line("const std::size_t _numkit_nv = (" + vNumel + ");");
            line("const std::size_t _numkit_nm = (" + mNumel + ");");
            line("const std::size_t _numkit_n = _numkit_nm < _numkit_nv ? _numkit_nm : _numkit_nv;");
            keel::HashSet<keel::String> checkedArrs;
            for (const SameMaskRef &sr : sameMaskRefs) {
                if (sr.arrName != base && checkedArrs.insert(sr.arrName.clone())) {
                    line("if ((" + flatNumel(arrayAt(sr.arrName)) + ") < _numkit_n)");
                    line("    throw std::out_of_range(\"numkit: logical indexing out of bounds\");");
                }
            }
            auto savedOverrides = keel::move(nodeOverrideExpr_);
            nodeOverrideExpr_.clear();
            for (const SameMaskRef &sr : sameMaskRefs)
                nodeOverrideExpr_.put(sr.callNode, arrayAt(sr.arrName).dataExpr + "[_numkit_i]");
            keel::String savedCtx = keel::move(elementCtx_);
            elementCtx_.assign("_numkit_i");
            const keel::String rhsExpr = emitExpr(rhs);
            elementCtx_       = keel::move(savedCtx);
            nodeOverrideExpr_ = keel::move(savedOverrides);
            const keel::String storeExpr =
                "numkit_rt::cvt<" + dstElem + ">::apply(" + rhsExpr + ")";
            if (pluginParallel_) {
                open("numkit_rt::par_for(numkit__host, _numkit_n, 16384, "
                     "[&](std::size_t _numkit_b, std::size_t _numkit_e)");
                open("for (std::size_t _numkit_i = _numkit_b; _numkit_i < _numkit_e; ++_numkit_i)");
                line("if (" + bm.dataExpr + "[_numkit_i]) " + ptr + "[_numkit_i] = " + storeExpr + ";");
                close();
                --indent_;
                line("});");
            } else {
                open("for (std::size_t _numkit_i = 0; _numkit_i < _numkit_n; ++_numkit_i)");
                line("if (" + bm.dataExpr + "[_numkit_i]) " + ptr + "[_numkit_i] = " + storeExpr + ";");
                close();
            }
            --indent_;
            line("}");
            return;
        }

        // Case 3: Filtered-vector elementwise `rhs` (`v(valid) = (1 - a) .* sig(i0) + ...`).
        keel::HashSet<keel::String> srcArrays;
        auto astRefsBase = [&](auto &self, const ASTNode &n) -> bool {
            if (n.type == NodeType::IDENTIFIER && n.strValue == base) return true;
            for (const auto &c : n.children)
                if (c && self(self, *c)) return true;
            return false;
        };
        if (rhsAV.type.isConcrete() && !rhsAV.type.shape.isScalar() && mName != base
            && !astRefsBase(astRefsBase, rhs) && collectElementwise(rhs, srcArrays)
            && !srcArrays.empty()) {
            const keel::Array<keel::String> sortedSrc = sortedKeys(srcArrays);
            line("{");
            ++indent_;
            line("const std::size_t _numkit_nv = (" + vNumel + ");");
            line("const std::size_t _numkit_nm = (" + mNumel + ");");
            line("const std::size_t _numkit_n = _numkit_nm < _numkit_nv ? _numkit_nm : _numkit_nv;");
            line("const std::size_t _numkit_rhsN = (" + flatNumel(arrayAt(sortedSrc[0])) + ");");
            for (keel::usize k = 1; k < sortedSrc.size(); ++k) {
                line("if ((" + flatNumel(arrayAt(sortedSrc[k])) + ") != _numkit_rhsN)");
                line("    throw std::out_of_range(\"numkit: array dimensions must match\");");
            }
            keel::String savedCtx = keel::move(elementCtx_);
            keel::String savedLen = keel::move(elementLen_);
            elementCtx_.assign("_numkit_k");
            elementLen_.assign("_numkit_rhsN");
            const keel::String rhsExpr = emitExpr(rhs);
            elementCtx_ = keel::move(savedCtx);
            elementLen_ = keel::move(savedLen);
            line("std::size_t _numkit_k = 0;");
            open("for (std::size_t _numkit_i = 0; _numkit_i < _numkit_n; ++_numkit_i)");
            open("if (" + bm.dataExpr + "[_numkit_i])");
            line("if (_numkit_k >= _numkit_rhsN)");
            line("    throw std::out_of_range(\"numkit: logical assignment length mismatch\");");
            line(ptr + "[_numkit_i] = numkit_rt::cvt<" + dstElem + ">::apply(" + rhsExpr + ");");
            line("++_numkit_k;");
            close();
            close();
            line("if (_numkit_k != _numkit_rhsN)");
            line("    throw std::out_of_range(\"numkit: logical assignment length mismatch\");");
            --indent_;
            line("}");
            return;
        }
        unsupported("logical-indexing write: unsupported rhs expression");
    }

    // LOGICAL-INDEXING WRITE with an INLINE elementwise mask: `x(<expr>) = c` where <expr>
    // is a pure-elementwise LOGICAL array over x ITSELF (x(x<0)=0, A(A>lo & A<hi)=v, ...) and
    // c is a SCALAR. The mask is FUSED into the scatter loop -- no temp vector: for each flat
    // element i, if the per-element mask holds, x[i] = c. Works for a 1-D vector OR a 2-D / N-D
    // matrix -- the buffer is column-major flat, the mask is flat-elementwise, and the write is
    // flat, so it is rank-agnostic (bound on NUMEL). Restricted to a SELF-mask (the only array
    // operand is x): every reference is to x so indexing is in bounds, AND the fusion is sound
    // -- a per-element mask over x alone matches MATLAB's compute-all-then-scatter (setting x[i]
    // cannot change x[j!=i]'s mask). A non-elementwise mask (A(A>mean(A))=0) is rejected by
    // collectElementwise -> bridged, so fusion is never wrong. x writable; a mask over OTHER
    // arrays / an array rhs -> refused. After the logical-VAR write (a pre-bound mask var takes
    // that simpler branch).
    if (lhsCall.children.size() == 2 && lhsCall.children[1]->type != NodeType::COLON_EXPR
        && lhsCall.children[1]->type != NodeType::IDENTIFIER) {
        const AbstractValue   maskAV = inferExpr(*lhsCall.children[1], types_, reg_, classes_);
        keel::HashSet<keel::String> maskArrays;
        const bool            pureEw = collectElementwise(*lhsCall.children[1], maskArrays);
        if (maskAV.type.isConcrete() && maskAV.type.dtype == ValueType::LOGICAL
            && !maskAV.type.shape.isScalar() && pureEw && maskArrays.size() == 1
            && *maskArrays.begin() == base) {
            if (!ai.isLocal && !ai.isOutput)
                unsupported("logical-indexing write to a read-only array parameter '" + base + "'");
            const AbstractValue rhsScalar = inferExpr(rhs, types_, reg_, classes_);
            if (!rhsScalar.type.isConcrete() || !rhsScalar.type.shape.isScalar())
                unsupported("logical-indexing write (inline mask): a scalar rhs only (v1)");
            keel::String numel;  // flat element count (1-D length / 2-D rows*cols / N-D product)
            if (ai.isND) {
                numel = ai.ndDims[0].clone();
                for (keel::usize i = 1; i < ai.ndDims.size(); ++i) numel += " * " + ai.ndDims[i];
            } else if (ai.is2D) {
                numel = ai.rowsVar + " * " + ai.colsVar;
            } else {
                numel = ai.lenVar.clone();
            }
            line("{");
            ++indent_;
            line("const " + cppArrayElemType(ai) + " _numkit_c = numkit_rt::cvt<" + cppArrayElemType(ai)
                 + ">::apply(" + emitExpr(rhs) + ");");
            elementCtx_.assign("_numkit_i");  // whole x in the mask -> x[_numkit_i] (flat)
            const keel::String maskExpr = emitExpr(*lhsCall.children[1]);
            elementCtx_.clear();
            open("for (std::size_t _numkit_i = 0; _numkit_i < (" + numel + "); ++_numkit_i)");
            line("if (" + maskExpr + ") " + ptr + "[_numkit_i] = _numkit_c;");
            close();
            --indent_;
            line("}");
            return;
        }
    }

    // NUMERIC SCATTER WRITE: `x(idx) = v` where idx is a 1-D NUMERIC (DOUBLE) index vector ->
    // assign into x at the 1-based positions idx. rhs is EITHER a SCALAR (broadcast: x(idx[i])
    // = c for all i) OR a distinct 1-D DOUBLE array of length numel(idx) (x(idx[i]) = rhs[i]).
    // The WRITE sibling of the numeric gather read. Each index is range+integer checked BEFORE
    // the cast (a NaN fails `>= 1.0`, so no UB; the throw is faithful to MATLAB's subscript
    // error). Repeated indices keep the LAST write -- a forward loop matches MATLAB. x writable
    // 1-D DOUBLE; idx a DOUBLE array VAR distinct from x. An inline-literal idx / a 2-D x / a
    // length-mismatched or aliasing array rhs -> refused (sound). Placed after the logical
    // writes (a LOGICAL idx takes those; this is the numeric sibling).
    if (lhsCall.children.size() == 2 && !ai.is2D && !ai.isND
        && (ai.dtype == ValueType::DOUBLE || ai.dtype == ValueType::SINGLE
            || ai.dtype == ValueType::COMPLEX || ai.dtype == ValueType::COMPLEX_SINGLE)
        && lhsCall.children[1]->type == NodeType::IDENTIFIER
        && isArrayVar(lhsCall.children[1]->strValue)
        && arrayAt(lhsCall.children[1]->strValue).dtype == ValueType::DOUBLE
        && !arrayAt(lhsCall.children[1]->strValue).is2D
        && !arrayAt(lhsCall.children[1]->strValue).isND
        && lhsCall.children[1]->strValue != base) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("numeric scatter write to a read-only array parameter '" + base + "'");
        const ArrayInfo    &bi     = arrayAt(lhsCall.children[1]->strValue);  // index vector
        const keel::String  elemT  = cppArrayElemType(ai);
        const AbstractValue rav    = inferExpr(rhs, types_, reg_, classes_);
        const bool          rhsScalar = rav.type.isConcrete() && rav.type.shape.isScalar();
        const bool          rhsArr    = rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue)
                                     && rhs.strValue != base
                                     && rhs.strValue != lhsCall.children[1]->strValue
                                     && !arrayAt(rhs.strValue).is2D && !arrayAt(rhs.strValue).isND;
        auto astRefsBase = [&](auto &self, const ASTNode &n) -> bool {
            if (n.type == NodeType::IDENTIFIER && n.strValue == base) return true;
            for (const auto &c : n.children)
                if (c && self(self, *c)) return true;
            return false;
        };
        keel::HashSet<keel::String> srcArrays;
        const bool rhsEw = !rhsScalar && !rhsArr && rav.type.isConcrete()
                           && !rav.type.shape.isScalar() && !astRefsBase(astRefsBase, rhs)
                           && collectElementwise(rhs, srcArrays) && !srcArrays.empty();
        if (!rhsScalar && !rhsArr && !rhsEw)
            unsupported("numeric scatter write rhs: a scalar, distinct 1-D array, or elementwise expr");
        line("{");
        ++indent_;
        keel::String rhsElem;
        if (rhsScalar) {
            line("const " + elemT + " _numkit_c = numkit_rt::cvt<" + elemT + ">::apply("
                 + emitExpr(rhs) + ");");
            rhsElem = keel::String::from("_numkit_c");
        } else if (rhsArr) {
            line("if (" + arrayAt(rhs.strValue).lenVar + " != " + bi.lenVar + ")");
            line("    throw std::out_of_range(\"numkit: scatter assignment length mismatch\");");
            rhsElem = "numkit_rt::cvt<" + elemT + ">::apply("
                      + arrayAt(rhs.strValue).dataExpr + "[_numkit_i])";
        } else {
            const keel::Array<keel::String> sortedSrc = sortedKeys(srcArrays);
            for (const keel::String &an : sortedSrc) {
                const ArrayInfo &sa = arrayAt(an);
                if (sa.is2D || sa.isND)
                    unsupported("numeric scatter write: 2-D/N-D source array in rhs");
                if (sa.lenVar != bi.lenVar) {
                    line("if (" + sa.lenVar + " != " + bi.lenVar + ")");
                    line("    throw std::out_of_range(\"numkit: scatter assignment length mismatch\");");
                }
            }
            keel::String savedCtx = keel::move(elementCtx_);
            keel::String savedLen = keel::move(elementLen_);
            elementCtx_.assign("_numkit_i");
            elementLen_.assign(bi.lenVar);
            const keel::String ewExpr = emitExpr(rhs);
            elementCtx_ = keel::move(savedCtx);
            elementLen_ = keel::move(savedLen);
            rhsElem = "numkit_rt::cvt<" + elemT + ">::apply(" + ewExpr + ")";
        }
        open("for (std::size_t _numkit_i = 0; _numkit_i < " + bi.lenVar + "; ++_numkit_i)");
        line("const std::size_t _numkit_idx0 = numkit_rt::check_idx1(" + bi.dataExpr + "[_numkit_i], "
             + ai.lenVar + ", \"numkit: array index out of bounds\");");
        line(ptr + "[_numkit_idx0] = " + rhsElem + ";");
        close();
        --indent_;
        line("}");
        return;
    }

    // 1-D SLICE WRITE: x(a:b) = rhs / x(a:s:b) = rhs. The lhs colon ranges over x's
    // 1-based positions (`end` -> x's length, pushed here). count = the colon count;
    // then either broadcast a SCALAR rhs into each position, or copy a matched-length
    // 1-D array rhs element-wise. x must be writable (local/output) + DOUBLE; bounds-
    // checked, and (array rhs) length-checked. Aliasing (rhs is x itself) is refused
    // (overlapping copy) -- sound. v1: x 1-D DOUBLE.
    if (lhsCall.children.size() == 2 && lhsCall.children[1]->type == NodeType::COLON_EXPR
        && !ai.is2D && !ai.isND && ai.dtype == ValueType::DOUBLE
        && (lhsCall.children[1]->children.size() == 2 || lhsCall.children[1]->children.size() == 3)) {
        if (!ai.isLocal && !ai.isOutput)
            unsupported("slice write to a read-only array parameter '" + base + "'");
        const ASTNode      &colon     = *lhsCall.children[1];
        const bool          three     = colon.children.size() == 3;
        const AbstractValue rhsAV     = inferExpr(rhs, types_, reg_, classes_);
        const bool          rhsScalar = rhsAV.type.isConcrete() && rhsAV.type.shape.isScalar();
        const bool          rhsArr    = rhs.type == NodeType::IDENTIFIER && isArrayVar(rhs.strValue)
                                     && rhs.strValue != base && !arrayAt(rhs.strValue).is2D
                                     && !arrayAt(rhs.strValue).isND
                                     && arrayAt(rhs.strValue).dtype == ValueType::DOUBLE;
        if (!rhsScalar && !rhsArr)
            unsupported("slice write rhs: a scalar or a distinct 1-D DOUBLE array var (v1)");
        endStack_.push_back(ai.lenVar.clone());
        const keel::String start = emitExpr(*colon.children[0]);
        const keel::String step  = three ? emitExpr(*colon.children[1]) : keel::String::from("1.0");
        const keel::String stop  = emitExpr(*colon.children[three ? 2 : 1]);
        endStack_.pop_back();
        line("{");
        ++indent_;
        line("std::ptrdiff_t _numkit_s0 = 0, _numkit_st = 0;");
        line("const std::ptrdiff_t _numkit_cnt = numkit_rt::slice_bounds(" + start + ", " + step
             + ", " + stop + ", " + ai.lenVar + ", _numkit_s0, _numkit_st);");
        if (rhsScalar) {
            line("const double _numkit_v = " + emitExpr(rhs) + ";");
            open("for (std::ptrdiff_t _numkit_k = 0; _numkit_k < _numkit_cnt; ++_numkit_k)");
            line(ptr + "[static_cast<std::size_t>(_numkit_s0 + _numkit_k * _numkit_st)] = _numkit_v;");
            close();
        } else {
            const ArrayInfo &ra = arrayAt(rhs.strValue);
            line("if (static_cast<std::ptrdiff_t>(" + ra.lenVar + ") != _numkit_cnt)");
            line("    throw std::out_of_range(\"numkit: slice assignment length mismatch\");");
            open("for (std::ptrdiff_t _numkit_k = 0; _numkit_k < _numkit_cnt; ++_numkit_k)");
            line(ptr + "[static_cast<std::size_t>(_numkit_s0 + _numkit_k * _numkit_st)] = " + ra.dataExpr
                 + "[static_cast<std::size_t>(_numkit_k)];");
            close();
        }
        --indent_;
        line("}");
        return;
    }

    keel::Array<AbstractValue> idx;
    for (keel::usize i = 1; i < lhsCall.children.size(); ++i)
        idx.push_back(inferExpr(*lhsCall.children[i], types_, reg_, classes_));
    const AbstractValue rhsAV = inferExpr(rhs, types_, reg_, classes_);

    const IndexPlan plan = planIndexWrite(arrayValue(base), idx, rhsAV);
    if (plan.form == IndexForm::Subscript2D) {
        // A 2-D PARAM is read-only (const T*); a mutable 2-D (a local or the
        // output) is writable via column-major index2_set.
        if (!ai.is2D) unsupported("A(i,j) on a non-matrix '" + base + "'");
        if (!ai.isLocal && !ai.isOutput)
            unsupported("2-D write to a read-only matrix parameter '" + base + "'");
        bool checked1 = false, checked2 = false;
        auto emitSub0 = [&](const ASTNode &sub, keel::usize axis, const keel::String &dimV,
                            bool &didCheck) -> keel::String {
            endStack_.push_back(dimV.clone());
            endSymStack_.push_back(dimSymBound(base, axis));
            keel::String outE;
            if (isProvenIntScalarExpr(sub)) {
                const keel::String iExpr = emitIntScalarExpr(sub);
                if (isProvenInBounds(sub, dimSymBound(base, axis))) {
                    outE     = "static_cast<std::size_t>(" + iExpr + ") - 1";
                    didCheck = false;
                } else {
                    outE     = "numkit_rt::check_idx1_i(" + iExpr + ", " + dimV + ", \"numkit: 2-D index out of bounds\")";
                    didCheck = true;
                }
            } else {
                outE     = "numkit_rt::check_idx1(" + emitExpr(sub) + ", " + dimV + ", \"numkit: 2-D index out of bounds\")";
                didCheck = true;
            }
            endSymStack_.pop_back();
            endStack_.pop_back();
            return outE;
        };
        if (isProvenIntScalarExpr(*lhsCall.children[1]) || isProvenIntScalarExpr(*lhsCall.children[2])) {
            const keel::String i0 = emitSub0(*lhsCall.children[1], 0u, ai.rowsVar, checked1);
            const keel::String j0 = emitSub0(*lhsCall.children[2], 1u, ai.colsVar, checked2);
            const keel::String vE = "numkit_rt::cvt<" + cppArrayElemType(ai) + ">::apply(" + emitExpr(rhs) + ")";
            if (!checked1 && !checked2) {
                line(ptr + "[(" + i0 + ") + (" + j0 + ") * (" + ai.rowsVar + ")] = " + vE + ";");
            } else {
                line("{ const auto _numkit_v = " + vE + "; const std::size_t _numkit_i0 = " + i0
                     + "; const std::size_t _numkit_j0 = " + j0 + "; "
                     + ptr + "[_numkit_i0 + _numkit_j0 * (" + ai.rowsVar + ")] = _numkit_v; }");
            }
            return;
        }
        endStack_.push_back(ai.rowsVar.clone());
        const keel::String sub1 = emitExpr(*lhsCall.children[1]);
        endStack_.pop_back();
        endStack_.push_back(ai.colsVar.clone());
        const keel::String sub2 = emitExpr(*lhsCall.children[2]);
        endStack_.pop_back();
        line("numkit_rt::index2_set(" + ptr + ", " + ai.rowsVar + ", " + ai.colsVar + ", "
             + sub1 + ", " + sub2 + ", " + emitExpr(rhs) + ");");
        return;
    }
    if (plan.form != IndexForm::LinearScalar || ai.is2D)
        unsupported("index write form for '" + base
                    + "' (a 1-D scalar store, or A(i,j) on a matrix)");

    // `end` in the LHS index resolves to the array's current length, so `x(end+1) = v`
    // appends (index numel+1 -> grow by one). Pushed only around the index expression; the
    // rhs has its own end-context (e.g. x(end+1) = y(end) indexes y).
    endStack_.push_back(ai.lenVar.clone());
    endSymStack_.push_back(dimSymBound1D(base));
    if (isProvenIntScalarExpr(*lhsCall.children[1])) {
        const keel::String iExpr    = emitIntScalarExpr(*lhsCall.children[1]);
        const bool         inBounds = !plan.boundsChecked || isProvenInBounds(*lhsCall.children[1], dimSymBound1D(base));
        endSymStack_.pop_back();
        endStack_.pop_back();
        const keel::String rhsExpr = emitExpr(rhs);
        if (inBounds) {
            line(ptr + "[static_cast<std::size_t>(" + iExpr + ") - 1] = numkit_rt::cvt<" + cppArrayElemType(ai)
                 + ">::apply(" + rhsExpr + ");");
        } else if (ai.isLocal) {
            line("numkit_rt::index_set_grow_i(" + cppIdent(base) + ", " + iExpr + ", " + rhsExpr + ");");
        } else {
            line("numkit_rt::index_set_i(" + ptr + ", " + ai.lenVar + ", " + iExpr + ", " + rhsExpr + ");");
        }
        return;
    }
    const keel::String idxExpr = emitExpr(*lhsCall.children[1]);
    endSymStack_.pop_back();
    endStack_.pop_back();
    const keel::String rhsExpr = emitExpr(rhs);
    if (plan.boundsChecked) {
        if (ai.isLocal)
            // A LOCAL owned vector GROWS on an out-of-range store (x(i)=v past the end
            // resizes, zero-filling the gap -- MATLAB semantics). A param / output is a raw
            // caller buffer that cannot grow -> the throwing index_set.
            line("numkit_rt::index_set_grow(" + cppIdent(base) + ", " + idxExpr + ", " + rhsExpr + ");");
        else
            line("numkit_rt::index_set(" + ptr + ", " + ai.lenVar + ", " + idxExpr + ", " + rhsExpr
                 + ");");
    } else {
        line(ptr + "[static_cast<std::size_t>(" + idxExpr + ") - 1] = " + rhsExpr + ";");
    }
}

bool Emitter::tryEmit2DStencilWrite(const ASTNode &lhsCall, const ASTNode &rhs)
{
    if (lhsCall.children.size() < 2 || lhsCall.children[0]->type != NodeType::IDENTIFIER)
        return false;
    // Leave simple whole-array / literal copies (`A(:, j1:j2) = B` or `= [...]`) and
    // pure scalar fills (`A(1:2, 1:2) = 0`) to their dedicated fast paths.
    if (rhs.type == NodeType::IDENTIFIER || rhs.type == NodeType::MATRIX_LITERAL)
        return false;

    const keel::usize rank = lhsCall.children.size() - 1u;
    const keel::String &base = lhsCall.children[0]->strValue;
    if (!isArrayVar(base))
        return false;
    const ArrayInfo &dstAi = arrayAt(base);
    if ((!dstAi.isLocal && !dstAi.isOutput)
        || (dstAi.dtype != ValueType::DOUBLE && dstAi.dtype != ValueType::SINGLE))
        return false;

    auto matchesRank = [](const ArrayInfo &a, keel::usize r) -> bool {
        if (r == 1u) return !a.is2D && !a.isND;
        if (r == 2u) return a.is2D || (a.isND && a.ndDims.size() == 2u);
        return a.isND && a.ndDims.size() == r;
    };
    if (!matchesRank(dstAi, rank))
        return false;

    auto isStep1ColonSub = [&](const ASTNode &sub) -> bool {
        if (sub.type != NodeType::COLON_EXPR) return false;
        if (sub.children.empty()) return true;
        if (sub.children.size() != 2 || !sub.children[0] || !sub.children[1]) return false;
        return inferExpr(*sub.children[0], types_, reg_, classes_).type.shape.isScalar()
               && inferExpr(*sub.children[1], types_, reg_, classes_).type.shape.isScalar();
    };

    for (keel::usize d = 0u; d < rank; ++d) {
        if (!lhsCall.children[d + 1u] || !isStep1ColonSub(*lhsCall.children[d + 1u]))
            return false;
    }

    struct SliceNDRef {
        keel::String                 arrVar;
        const ASTNode               *callNode = nullptr;
        keel::Array<const ASTNode *> subs;
    };
    keel::Array<SliceNDRef>     slices;
    keel::Array<const ASTNode *> floatCastNodes;

    auto collectStencil = [&](auto &self, const ASTNode &e) -> bool {
        switch (e.type) {
        case NodeType::NUMBER_LITERAL:
            if (dstAi.dtype == ValueType::SINGLE)
                floatCastNodes.push_back(&e);
            return true;
        case NodeType::BOOL_LITERAL:
            return true;
        case NodeType::IDENTIFIER: {
            if (isArrayVar(e.strValue))
                return false;
            const InferredType t = inferExpr(e, types_, reg_, classes_).type;
            if (!isUnboxableScalarType(t) || t.dtype == ValueType::COMPLEX
                || t.dtype == ValueType::COMPLEX_SINGLE)
                return false;
            if (dstAi.dtype == ValueType::SINGLE && t.dtype != ValueType::SINGLE)
                floatCastNodes.push_back(&e);
            return true;
        }
        case NodeType::UNARY_OP:
            if (e.children.size() != 1) return false;
            if (e.strValue != "+" && e.strValue != "-") return false;
            return self(self, *e.children[0]);
        case NodeType::BINARY_OP: {
            if (e.children.size() != 2) return false;
            const keel::StringRef op = e.strValue;
            if (op == "+" || op == "-" || op == ".*" || op == "./" || op == ".\\" || op == ".^")
                return self(self, *e.children[0]) && self(self, *e.children[1]);
            if (op == "*" || op == "/" || op == "^") {
                const bool lSc = inferExpr(*e.children[0], types_, reg_, classes_).type.shape.isScalar();
                const bool rSc = inferExpr(*e.children[1], types_, reg_, classes_).type.shape.isScalar();
                if (op == "/" && !rSc) return false;
                if (op == "^" && !(lSc && rSc)) return false;
                if (!lSc && !rSc) return false;
                return self(self, *e.children[0]) && self(self, *e.children[1]);
            }
            return false;
        }
        case NodeType::CALL: {
            if (e.children.empty() || !e.children[0] || e.children[0]->type != NodeType::IDENTIFIER)
                return false;
            const keel::String &fn = e.children[0]->strValue;
            if (isArrayVar(fn)) {
                if (fn == base || e.children.size() != rank + 1u)
                    return false;
                const ArrayInfo &ma = arrayAt(fn);
                if (ma.dtype != dstAi.dtype || !matchesRank(ma, rank))
                    return false;
                SliceNDRef sr;
                sr.arrVar   = fn.clone();
                sr.callNode = &e;
                for (keel::usize d = 0u; d < rank; ++d) {
                    if (!e.children[d + 1u] || !isStep1ColonSub(*e.children[d + 1u]))
                        return false;
                    sr.subs.push_back(e.children[d + 1u].get());
                }
                slices.push_back(keel::move(sr));
                return true;
            }
            if (ctx_ && ctx_->funcs && ctx_->funcs->has(fn))
                return false;
            const keel::usize nargs = e.children.size() - 1u;
            if (nargs == 1u && (!unaryMathStd(fn).empty() || fn == "sqrt" || fn == "log"))
                return self(self, *e.children[1]);
            if (nargs == 2u && (!binaryMathStd(fn).empty() || fn == "mod"))
                return self(self, *e.children[1]) && self(self, *e.children[2]);
            return false;
        }
        default:
            return false;
        }
    };

    if (!collectStencil(collectStencil, rhs) || slices.empty())
        return false;

    const keel::i32    sid = stencilCounter_++;
    const keel::String pfx = "_numkit_st" + toStr(sid) + "_";

    auto arrAxisExtent = [&](const ArrayInfo &a, keel::usize d) -> keel::String {
        if (rank == 1u) return a.lenVar.clone();
        return dimExpr(a, d);
    };

    auto emitSubBounds = [&](const ASTNode &sub, const keel::String &extExpr,
                             const keel::String &startVar, const keel::String &lenVar,
                             keel::StringRef errMsg) {
        if (sub.children.empty()) {
            line("const std::size_t " + startVar + " = 0;");
            line("const std::size_t " + lenVar + " = " + extExpr + ";");
            return;
        }
        endStack_.push_back(extExpr.clone());
        const keel::String loE = emitExpr(*sub.children[0]);
        const keel::String hiE = emitExpr(*sub.children[1]);
        endStack_.pop_back();
        line("const double " + startVar + "_lo = " + loE + ";");
        line("const double " + startVar + "_hi = " + hiE + ";");
        line("std::size_t " + startVar + " = 0;");
        line("std::size_t " + lenVar + " = 0;");
        open("if (" + startVar + "_hi >= " + startVar + "_lo)");
        line(startVar + " = numkit_rt::check_idx1(" + startVar + "_lo, " + extExpr
             + ", \"" + errMsg + "\");");
        line("const std::size_t " + startVar + "_e = numkit_rt::check_idx1(" + startVar + "_hi, "
             + extExpr + ", \"" + errMsg + "\");");
        line(lenVar + " = " + startVar + "_e - " + startVar + " + 1;");
        close();
    };

    line("{");
    ++indent_;
    for (keel::usize d = 0u; d < rank; ++d) {
        const keel::String ds = toStr(d);
        line("const std::size_t " + pfx + "dstD" + ds + " = " + arrAxisExtent(dstAi, d) + ";");
        emitSubBounds(*lhsCall.children[d + 1u], pfx + "dstD" + ds,
                      pfx + "dr" + ds, pfx + "n" + ds, "numkit: slice range out of bounds");
    }
    if (rank >= 2u) {
        line("const std::size_t " + pfx + "dstSt1 = " + pfx + "dstD0;");
        for (keel::usize d = 2u; d < rank; ++d) {
            line("const std::size_t " + pfx + "dstSt" + toStr(d) + " = "
                 + pfx + "dstSt" + toStr(d - 1u) + " * " + pfx + "dstD" + toStr(d - 1u) + ";");
        }
    }

    for (keel::usize k = 0u; k < slices.size(); ++k) {
        const SliceNDRef  &sr = slices[k];
        const ArrayInfo   &ma = arrayAt(sr.arrVar);
        const keel::String sk = pfx + "s" + toStr(k) + "_";
        for (keel::usize d = 0u; d < rank; ++d) {
            const keel::String ds = toStr(d);
            line("const std::size_t " + sk + "D" + ds + " = " + arrAxisExtent(ma, d) + ";");
            emitSubBounds(*sr.subs[d], sk + "D" + ds,
                          sk + "r" + ds, sk + "n" + ds, "numkit: slice range out of bounds");
            line("if (" + sk + "n" + ds + " != " + pfx + "n" + ds + ")");
            line("    throw std::out_of_range(\"numkit: slice assignment size mismatch\");");
        }
        if (rank >= 2u) {
            line("const std::size_t " + sk + "St1 = " + sk + "D0;");
            for (keel::usize d = 2u; d < rank; ++d) {
                line("const std::size_t " + sk + "St" + toStr(d) + " = "
                     + sk + "St" + toStr(d - 1u) + " * " + sk + "D" + toStr(d - 1u) + ";");
            }
        }
        if (rank == 1u) {
            nodeOverrideExpr_.put(sr.callNode, ma.dataExpr + "[" + sk + "r0 + _numkit_i0]");
        } else {
            nodeOverrideExpr_.put(sr.callNode, ma.dataExpr + "[" + sk + "base + _numkit_i0]");
        }
    }

    for (const ASTNode *cn : floatCastNodes) {
        if (cn->type == NodeType::NUMBER_LITERAL) {
            nodeOverrideExpr_.put(cn, "static_cast<float>(" + formatDoubleLiteral(cn->numValue) + ")");
        } else if (cn->type == NodeType::IDENTIFIER) {
            nodeOverrideExpr_.put(cn, "static_cast<float>(" + cppIdent(cn->strValue) + ")");
        }
    }

    keel::String rhsRaw = emitExpr(rhs);
    const keel::String rhsE = (dstAi.dtype == ValueType::SINGLE)
                                  ? ("static_cast<float>(" + rhsRaw + ")")
                                  : keel::move(rhsRaw);

    for (const SliceNDRef &sr : slices)
        nodeOverrideExpr_.remove(sr.callNode);
    for (const ASTNode *cn : floatCastNodes)
        nodeOverrideExpr_.remove(cn);

    if (rank == 1u) {
        open("if (" + pfx + "n0 > 0)");
        const keel::String assignLine =
            dstAi.dataExpr + "[" + pfx + "dr0 + _numkit_i0] = " + rhsE + ";";
        if (pluginParallel_) {
            open("if (" + pfx + "n0 >= 16384)");
            open("numkit_rt::par_for(numkit__host, " + pfx + "n0, 4096, [&](std::size_t "
                 + pfx + "ib, std::size_t " + pfx + "ie)");
            open("for (std::size_t _numkit_i0 = " + pfx + "ib; _numkit_i0 < " + pfx + "ie; ++_numkit_i0)");
            line(assignLine);
            close();
            --indent_;
            line("});");
            --indent_;
            line("} else {");
            ++indent_;
            open("for (std::size_t _numkit_i0 = 0; _numkit_i0 < " + pfx + "n0; ++_numkit_i0)");
            line(assignLine);
            close();
            close();
        } else {
            open("for (std::size_t _numkit_i0 = 0; _numkit_i0 < " + pfx + "n0; ++_numkit_i0)");
            line(assignLine);
            close();
        }
        close();
        --indent_;
        line("}");
        return true;
    }

    keel::String outerProd;
    for (keel::usize d = 1u; d < rank; ++d)
        outerProd += (d > 1u ? " * " : "") + pfx + "n" + toStr(d);
    line("const std::size_t " + pfx + "outer = " + outerProd + ";");
    open("if (" + pfx + "n0 > 0 && " + pfx + "outer > 0)");

    auto emitColumnBody = [&]() {
        if (rank == 2u) {
            line("const std::size_t _numkit_i1 = " + pfx + "u;");
        } else {
            line("std::size_t " + pfx + "rem = " + pfx + "u;");
            for (keel::usize d = 1u; d + 1u < rank; ++d) {
                const keel::String ds = toStr(d);
                line("const std::size_t _numkit_i" + ds + " = " + pfx + "rem % " + pfx + "n" + ds + ";");
                line(pfx + "rem /= " + pfx + "n" + ds + ";");
            }
            line("const std::size_t _numkit_i" + toStr(rank - 1u) + " = " + pfx + "rem;");
        }

        keel::String dstBaseExpr = pfx + "dr0";
        for (keel::usize d = 1u; d < rank; ++d) {
            const keel::String ds = toStr(d);
            dstBaseExpr += " + (" + pfx + "dr" + ds + " + _numkit_i" + ds + ") * " + pfx + "dstSt" + ds;
        }
        line("const std::size_t " + pfx + "dstBase = " + dstBaseExpr + ";");

        for (keel::usize k = 0u; k < slices.size(); ++k) {
            const keel::String sk = pfx + "s" + toStr(k) + "_";
            keel::String sBaseExpr = sk + "r0";
            for (keel::usize d = 1u; d < rank; ++d) {
                const keel::String ds = toStr(d);
                sBaseExpr += " + (" + sk + "r" + ds + " + _numkit_i" + ds + ") * " + sk + "St" + ds;
            }
            line("const std::size_t " + sk + "base = " + sBaseExpr + ";");
        }

        open("for (std::size_t _numkit_i0 = 0; _numkit_i0 < " + pfx + "n0; ++_numkit_i0)");
        line(dstAi.dataExpr + "[" + pfx + "dstBase + _numkit_i0] = " + rhsE + ";");
        close();
    };

    if (pluginParallel_) {
        open("if (" + pfx + "n0 * " + pfx + "outer >= 16384 && " + pfx + "outer >= 2)");
        open("numkit_rt::par_for(numkit__host, " + pfx + "outer, 16, [&](std::size_t "
             + pfx + "ub, std::size_t " + pfx + "ue)");
        open("for (std::size_t " + pfx + "u = " + pfx + "ub; " + pfx + "u < " + pfx + "ue; ++" + pfx + "u)");
        emitColumnBody();
        close();
        --indent_;
        line("});");
        --indent_;
        line("} else {");
        ++indent_;
        open("for (std::size_t " + pfx + "u = 0; " + pfx + "u < " + pfx + "outer; ++" + pfx + "u)");
        emitColumnBody();
        close();
        close();
    } else {
        open("for (std::size_t " + pfx + "u = 0; " + pfx + "u < " + pfx + "outer; ++" + pfx + "u)");
        emitColumnBody();
        close();
    }

    close();
    --indent_;
    line("}");
    return true;
}

} // namespace numkit::codegen::detail
