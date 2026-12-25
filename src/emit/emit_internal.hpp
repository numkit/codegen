#pragma once
// codegen/src/emit/emit_internal.hpp — shared state & helpers for src/emit/*.cpp.

#include <numkit/codegen/keel_emitter.hpp>

#include <keel/string.h>

namespace numkit::codegen::emit_detail {

struct EmitCtx {
    const IrModule   &mod;
    const IrFunction *curFn = nullptr;
    keel::String      out;
    keel::usize       indent = 0u;
    keel::usize       tmpSeq = 0u;
    keel::String      activeIndexBase;
    keel::usize       activeIndexDim = 0u;
    bool              activeIndexLinear = true;

    explicit EmitCtx(const IrModule &m) noexcept : mod(m) {}

    void writeIndent();
    void emitLine(keel::StringRef line);
    keel::String freshTmp(keel::StringRef prefix);
    keel::String typeName(const IrType &t) const;
    keel::String sdkArgPrefix() const;
    const IrFunction *findFuncByCppName(keel::StringRef cppName) const noexcept;
};

keel::String escapeCppString(keel::StringRef raw);
keel::String formatF64Literal(keel::f64 v);
keel::String formatF32Literal(keel::f32 v);
keel::String scalarTypeName(ValueType vt);
keel::String unboxFuncForScalar(ValueType vt);
keel::String defaultInitForType(const IrType &t, const IrModule &mod);

keel::String emitExpr(const IrExpr &ex, EmitCtx &ctx);
keel::String emitAsF64(const IrExpr &ex, EmitCtx &ctx);
keel::String emitRawUserOrMethodCall(const IrExpr &ex, EmitCtx &ctx);
keel::String emitDynFieldCallOrIndex(const IrExpr &ex, EmitCtx &ctx, bool voidCall);
keel::String emitBuiltinExpr(const IrExpr &ex, EmitCtx &ctx);
void emitStmt(const IrStmt &st, EmitCtx &ctx);

} // namespace numkit::codegen::emit_detail
