#pragma once
// codegen/src/ir/ir_internal.hpp — shared state and helpers for src/ir/*.cpp.

#include <numkit/codegen/ir.hpp>

#include <keel/array.h>
#include <keel/hash_map.h>
#include <keel/string.h>

namespace numkit::codegen::ir_detail {

struct SpecRequest {
    const ASTNode            *fnDef = nullptr;
    keel::String              sourceName;
    keel::String              cppName;
    keel::Array<InferredType> argTypes;
    bool                      isScriptEntry = false;
    bool                      isMethod      = false;
    keel::i32                 ownerClassId  = -1;

    SpecRequest() noexcept = default;
    SpecRequest(SpecRequest &&) noexcept = default;
    SpecRequest &operator=(SpecRequest &&) noexcept = default;
    ~SpecRequest() noexcept = default;
};

struct ModuleLoweringState {
    const ProjectGraph                    &project;
    IrModule                              &mod;
    keel::HashMap<keel::String, keel::String> specKeyToCppName;
    keel::Array<SpecRequest>               queue;
    keel::HashMap<keel::String, keel::i32> structKeyToId;
    keel::HashMap<keel::i32, keel::i32>    classIdToIrIdx;

    ModuleLoweringState(const ProjectGraph &p, IrModule &m) noexcept
        : project(p), mod(m)
    {}

    keel::i32    internStruct(const StructLayout &layout);
    keel::i32    internClass(keel::i32 classId);
    keel::String requestUserFunc(const ASTNode &fnDef,
                                 keel::ArrayRef<InferredType> argTypes,
                                 bool isScriptEntry = false);
    keel::String requestMethod(keel::i32 classId, keel::StringRef methodName,
                               const ASTNode &fnDef,
                               keel::ArrayRef<InferredType> argTypesWithSelf);
    void         noteSdk(IrFunction &fn, keel::i32 line, keel::StringRef reason);
};

struct FuncLoweringCtx {
    ModuleLoweringState              &ms;
    IrFunction                       &fn;
    TypeEnv                           env;
    DeclTypeRecorder                  decls;
    keel::HashMap<keel::String, IrVar> vars;

    FuncLoweringCtx(ModuleLoweringState &m, IrFunction &f) noexcept
        : ms(m), fn(f)
    {}

    const IrVar &ensureLocal(keel::StringRef srcName, const InferredType &fallback);
    const ClassRegistry *classesPtr() const noexcept
    {
        return ms.project.classes.size() > 0u ? &ms.project.classes : nullptr;
    }
};

keel::String elemCppName(ValueType vt);
keel::String typeSpecKey(const InferredType &t);
keel::StringRef opToFuncName(keel::StringRef op, bool unary) noexcept;
bool isPureNativeBuiltin(keel::StringRef name, keel::ArrayRef<IrExprPtr> args) noexcept;
IrType lowerFieldTypeOf(const IrType &baseType, keel::StringRef fieldName,
                        const IrModule &mod);

IrExprPtr makeExpr(IrExprKind kind, IrType type, keel::i32 line = 0);
IrStmtPtr makeStmt(IrStmtKind kind, keel::i32 line = 0);
IrExprPtr coerceExpr(IrExprPtr expr, const IrType &target, keel::i32 line = 0);
IrExprPtr boxExpr(IrExprPtr expr, keel::i32 line = 0);

IrExprPtr lowerExpr(const ASTNode &node, FuncLoweringCtx &ctx,
                    bool insideSubscript = false);
IrStmtPtr lowerStmt(const ASTNode &node, FuncLoweringCtx &ctx);

keel::String formatAstExprToM(const ASTNode &node);
void collectFreeVarsInAst(const ASTNode &node,
                          const keel::HashMap<keel::String, IrVar> &scopeVars,
                          keel::ArrayRef<keel::String> boundParams,
                          keel::Array<keel::String> &outVars);

void optimizeModuleLoops(IrModule &mod);

} // namespace numkit::codegen::ir_detail
