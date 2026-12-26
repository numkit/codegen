#pragma once
// codegen/src/nk/nk_aot_internal.hpp — Shared analysis plan & emit context for .nk AOT.

#include "nk_aot.hpp"

#include <keel/array.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/string.h>
#include <numkit/engine/nk_resolver.hpp>

namespace numkit::codegen::nk {

struct NkAotFnMeta {
    keel::String cppName;
    NkTypeId fnType = kNkTypeInvalid;
    bool isStaticInternal = false;
    bool isReachable = false;
    keel::u64 constRefMask = 0ULL;
    const NkResolvedModule *mod = nullptr;
    const NkExpr *fnLit = nullptr;
    const NkMonomorphInst *mono = nullptr;
    NkTypeId ownerStruct = kNkTypeInvalid;
    bool takesSelf = false;
    bool takesSelfRef = false;
};

struct NkAotStructMeta {
    NkTypeId typeId = kNkTypeInvalid;
    keel::String cppName;
    bool isTraceable = false;
    bool isJson = false;
    bool isBinPod = false;
    bool hasEq = false;
    keel::usize estBytes = 0u;
};

struct NkAotEnumMeta {
    NkTypeId typeId = kNkTypeInvalid;
    keel::String cppName;
    keel::String baseCpp;
};

struct NkMFileCallInfo {
    NkModuleId modId = kNkInvalidId;
    keel::String nsName;
    keel::String cppEntryName;
    keel::Array<InferredType> argTypes;
    bool requiresSdk = false;
};

struct NkAotPlan {
    NkResolvedProgram *prog = nullptr;
    NkAotOptions opts;
    bool requiresSdk = false;
    bool requiresUi = false;
    bool usesJson = false;
    bool usesBin = false;
    bool usesDsp = false;
    bool hasUiRun = false;
    keel::Array<NkAotEnumMeta> enums;
    keel::Array<NkAotStructMeta> structs;
    keel::HashMap<NkTypeId, keel::usize> structIdx;
    keel::HashMap<NkTypeId, keel::usize> enumIdx;
    keel::HashMap<NkTypeId, bool> typeTraceable;
    keel::Array<NkAotFnMeta> fns;
    keel::HashMap<keel::u64, keel::usize> fnByModName;
    keel::HashMap<keel::u64, keel::usize> methodByStructName;
    keel::HashMap<keel::u32, keel::usize> fnByMonoId;
    keel::HashSet<keel::u64> reachableGlobals;
    keel::Array<NkMFileCallInfo> mfiles;
    keel::HashSet<keel::String> multiRetSeen;
};

struct NkLocalBinding {
    keel::String name;
    keel::String cppName;
    NkTypeId type = kNkTypeAny;
    bool isRef = false;
    bool isBorrowedCol = false;
    bool isConstRef = false;
    bool isMutable = true;
    keel::u32 depth = 0u;
};

struct NkEndCtx {
    keel::String baseExpr;
    keel::usize axis0 = 0u;
    keel::usize totalAxes = 1u;
};

struct NkEmitCtx {
    const NkAotPlan &plan;
    const NkResolvedModule *mod = nullptr;
    const NkMonomorphInst *mono = nullptr;
    keel::String out;
    keel::usize indent = 0u;
    keel::u32 tmpSeq = 0u;
    keel::u32 scopeDepth = 0u;
    keel::Array<NkLocalBinding> locals;
    keel::Array<keel::String> deferScopes;
    keel::Array<NkEndCtx> endStack;
    bool inDefer = false;
    bool inTrailingBlock = false;
    bool inEntryScript = false;
    bool hasUiHost = false;
    keel::String uiHostExpr;
    keel::String selfCpp;
    NkTypeId curStruct = kNkTypeInvalid;
    keel::Array<NkTypeId> curRetTypes;
    keel::String curRetStructName;

    void line(keel::StringRef s);
    keel::String fresh(keel::StringRef prefix = "_t");
    keel::String cppType(NkTypeId id, bool stripRef = false) const;
    NkTypeId resolveTypeAst(const NkType *t) const;
    keel::String wrapShapeCheck(keel::StringRef expr, NkTypeId targetTy);
    const NkResolvedExprInfo *exprInfo(const NkExpr *e) const noexcept;
    const NkLocalBinding *findLocal(keel::StringRef name) const noexcept;
    NkTypeId effectiveType(const NkExpr *e) const noexcept;
    bool isMatType(NkTypeId id) const noexcept;
    bool isBoolMatType(NkTypeId id) const noexcept;
    keel::String sanitize(keel::StringRef raw) const;
    keel::String globalCpp(NkModuleId modId, keel::StringRef name) const;
    keel::String multiRetStructName(keel::ArrayRef<NkTypeId> rets);
    NkEmitCtx forkSubCtx() const;
    void pushLocal(keel::StringRef nm, keel::StringRef cpp, NkTypeId ty,
                   bool isRef = false, bool isBorrowedCol = false,
                   bool isConstRef = false, bool isMutable = true, keel::u32 d = 0u);
};

[[nodiscard]] NkAotPlan analyzeNkProgram(NkResolvedProgram &prog, const NkAotOptions &opts);
[[nodiscard]] bool nkBlockHasDirectDefer(const NkBlock &blk) noexcept;
[[nodiscard]] keel::String nkCppScalar(NkTypeId id) noexcept;
[[nodiscard]] keel::String nkSanitizeIdent(keel::StringRef s);
[[nodiscard]] keel::String nkEscapeStr(keel::StringRef s);
[[nodiscard]] bool nkCanTypeReachBoxOrFn(const NkTypePool &types, NkTypeId id, keel::HashSet<NkTypeId> &vis);
[[nodiscard]] keel::String nkModuleEmit(const NkAotPlan &plan, const NkAotOptions &opts, NkAotResult &res);
void nkEmitAllTypes(NkEmitCtx &ctx);
void nkEmitStructMethodsDecl(NkEmitCtx &ctx);
void nkEmitFnBody(NkEmitCtx &ctx, const NkAotFnMeta &fm, bool emitBody);
void nkEmitBlock(NkEmitCtx &ctx, const NkBlock &blk, bool emitTrailingExpr = false,
                 keel::StringRef trailingTarget = {});
void nkEmitStmt(NkEmitCtx &ctx, const NkStmt *st);
bool nkEmitLocalBorrowDecl(NkEmitCtx &ctx, keel::StringRef vName, NkTypeId ty, const NkExpr *rhs);
[[nodiscard]] keel::String nkEmitExpr(NkEmitCtx &ctx, const NkExpr *e, NkTypeId expected = kNkTypeInvalid);
[[nodiscard]] keel::String nkEmitCallOrBroadcast(NkEmitCtx &ctx, const NkExpr *e);
[[nodiscard]] keel::String nkEmitIndexExpr(NkEmitCtx &ctx, const NkExpr *e);
[[nodiscard]] keel::String nkEmitStructInit(NkEmitCtx &ctx, NkTypeId structTy, keel::ArrayRef<NkCallArg> args);
[[nodiscard]] bool nkTryEmitFusedAssign(NkEmitCtx &ctx, keel::StringRef targetVar, NkTypeId targetTy,
                                        const NkExpr *rhs);
[[nodiscard]] bool nkTryEmitFusedReduction(NkEmitCtx &ctx, keel::StringRef fnName, const NkExpr *arg,
                                           keel::String &outExpr);
[[nodiscard]] bool nkTryEmitZeroAllocFor(NkEmitCtx &ctx, const NkStmt *st);
[[nodiscard]] keel::String nkEmitStdCall(NkEmitCtx &ctx, keel::StringRef stdMod,
                                         keel::StringRef member, const NkExpr *callExpr);
[[nodiscard]] keel::String nkEmitBuiltinCall(NkEmitCtx &ctx, keel::StringRef name, const NkExpr *callExpr);
[[nodiscard]] bool nkEmitUiCall(NkEmitCtx &ctx, keel::StringRef member, const NkExpr *callExpr,
                                const NkBlock *trailBlk, keel::String &outExpr);
[[nodiscard]] bool nkEmitCanvasCall(NkEmitCtx &ctx, keel::StringRef cvExpr, keel::StringRef member,
                                    const NkExpr *callExpr, keel::String &outExpr);

} // namespace numkit::codegen::nk
