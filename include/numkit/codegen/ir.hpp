#pragma once
// numkit/codegen/ir.hpp
//
// Explicit typed lowering IR between AST/ProjectGraph type inference and the
// pure-keel C++20 emitter. Every AST construct lowers either to a typed native
// node or to an explicit SDK node with recorded reason — never an unsupported
// hard error during hybrid executable lowering.

#include <numkit/codegen/indexing.hpp>
#include <numkit/codegen/project_graph.hpp>
#include <numkit/codegen/type_lattice.hpp>

#include <keel/array.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

namespace numkit::codegen {

struct IrStructDef;
struct IrClassDef;

enum class LowerMode : keel::u8 {
    PureKeel,
    SdkExecutable,
    Plugin,
    JitKernel,
};

enum class IrRepKind : keel::u8 {
    Void,
    Scalar,
    String,
    Tensor,
    Struct,
    ClassValue,
    ClassHandle,
    Dynamic,
};

struct IrType {
    IrRepKind rep      = IrRepKind::Dynamic;
    ValueType elemType = ValueType::EMPTY;
    Shape     shape{};
    keel::i32 structId = -1;
    keel::i32 classId  = -1;

    IrType() noexcept = default;
    IrType(IrRepKind r, ValueType et = ValueType::EMPTY, Shape sh = {},
           keel::i32 sid = -1, keel::i32 cid = -1) noexcept
        : rep(r), elemType(et), shape(keel::move(sh)), structId(sid), classId(cid)
    {}
    IrType(const IrType &o)
        : rep(o.rep), elemType(o.elemType), shape(o.shape.clone()),
          structId(o.structId), classId(o.classId)
    {}
    IrType &operator=(const IrType &o)
    {
        if (this != &o) {
            rep      = o.rep;
            elemType = o.elemType;
            shape    = o.shape.clone();
            structId = o.structId;
            classId  = o.classId;
        }
        return *this;
    }
    IrType(IrType &&) noexcept = default;
    IrType &operator=(IrType &&) noexcept = default;
    ~IrType() noexcept = default;

    [[nodiscard]] IrType clone() const { return *this; }

    [[nodiscard]] static IrType voidType()    { return IrType(IrRepKind::Void); }
    [[nodiscard]] static IrType dynamicType() { return IrType(IrRepKind::Dynamic); }
    [[nodiscard]] static IrType stringType()  { return IrType(IrRepKind::String, ValueType::STRING, Shape::scalar()); }
    [[nodiscard]] static IrType scalar(ValueType vt) { return IrType(IrRepKind::Scalar, vt, Shape::scalar()); }
    [[nodiscard]] static IrType tensor(ValueType vt, Shape sh = Shape::unknown())
    {
        return IrType(IrRepKind::Tensor, vt, keel::move(sh));
    }

    [[nodiscard]] bool isVoid()    const noexcept { return rep == IrRepKind::Void; }
    [[nodiscard]] bool isDynamic() const noexcept { return rep == IrRepKind::Dynamic; }
    [[nodiscard]] bool isScalar()  const noexcept { return rep == IrRepKind::Scalar; }
    [[nodiscard]] bool isString()  const noexcept { return rep == IrRepKind::String; }
    [[nodiscard]] bool isTensor()  const noexcept { return rep == IrRepKind::Tensor; }
    [[nodiscard]] bool isStruct()  const noexcept { return rep == IrRepKind::Struct; }
    [[nodiscard]] bool isClass()   const noexcept
    {
        return rep == IrRepKind::ClassValue || rep == IrRepKind::ClassHandle;
    }

    [[nodiscard]] bool operator==(const IrType &o) const noexcept
    {
        return rep == o.rep && elemType == o.elemType && shape == o.shape
               && structId == o.structId && classId == o.classId;
    }
    [[nodiscard]] bool operator!=(const IrType &o) const noexcept { return !(*this == o); }

    [[nodiscard]] keel::String cppTypeName(
        keel::ArrayRef<IrStructDef> structs = {},
        keel::ArrayRef<IrClassDef>  classes = {}) const;
};

struct IrVar {
    keel::String name;
    keel::String cppName;
    IrType       type;
    bool         isParam  = false;
    bool         isReturn = false;

    IrVar() noexcept = default;
    IrVar(keel::StringRef n, keel::StringRef cn, IrType t,
          bool param = false, bool ret = false)
        : name(keel::String::from(n)), cppName(keel::String::from(cn)),
          type(keel::move(t)), isParam(param), isReturn(ret)
    {}
    IrVar(const IrVar &o)
        : name(o.name.clone()), cppName(o.cppName.clone()), type(o.type.clone()),
          isParam(o.isParam), isReturn(o.isReturn)
    {}
    IrVar &operator=(const IrVar &o)
    {
        if (this != &o) {
            name     = o.name.clone();
            cppName  = o.cppName.clone();
            type     = o.type.clone();
            isParam  = o.isParam;
            isReturn = o.isReturn;
        }
        return *this;
    }
    IrVar(IrVar &&) noexcept = default;
    IrVar &operator=(IrVar &&) noexcept = default;
    ~IrVar() noexcept = default;

    [[nodiscard]] IrVar clone() const { return *this; }
};

struct IrStructDef {
    keel::i32          id = -1;
    keel::String       cppName;
    keel::Array<IrVar> fields;

    IrStructDef() noexcept = default;
    IrStructDef(IrStructDef &&) noexcept = default;
    IrStructDef &operator=(IrStructDef &&) noexcept = default;
    ~IrStructDef() noexcept = default;
};

struct IrClassDef {
    keel::i32          classId = -1;
    keel::String       name;
    keel::String       cppName;
    bool               isHandle = false;
    keel::Array<IrVar> fields;

    IrClassDef() noexcept = default;
    IrClassDef(IrClassDef &&) noexcept = default;
    IrClassDef &operator=(IrClassDef &&) noexcept = default;
    ~IrClassDef() noexcept = default;
};

enum class IrExprKind : keel::u8 {
    NumberLit, IntLit, BoolLit, ImagLit, StringLit, VarRef, EndVal,
    UnaryOp, BinaryOp, Colon, MatrixLit, CellLit,
    IndexRead, CellRead, FieldRead, DynFieldRead, RawPtrRead,
    BuiltinCall, UserCall, MethodCall, ClassCtor,
    SdkCall, SdkEval, Box, Unbox,
};

struct IrExpr;
using IrExprPtr = keel::UniquePtr<IrExpr>;

struct IrExpr {
    IrExprKind                          kind = IrExprKind::NumberLit;
    IrType                              type;
    keel::i32                           line    = 0;
    keel::f64                           f64Val  = 0.0;
    keel::u64                           bitsVal = 0u;
    bool                                boolVal = false;
    keel::String                        strVal;
    keel::Array<IrExprPtr>              args;
    keel::Array<keel::Array<IrExprPtr>> grid;
    IndexForm                           indexForm     = IndexForm::Runtime;
    bool                                boundsChecked = true;
};

enum class IrStmtKind : keel::u8 {
    Block, ExprStmt, AssignVar, AssignIndex, AssignRawPtr, AssignCell, AssignField, AssignDynField,
    MultiAssign, DeleteIndex, If, Switch, ForRange, ForEachCol, While, TryCatch,
    Return, Break, Continue, SdkStmt,
};

struct IrLValue {
    keel::String           varCppName;
    IrType                 varType;
    keel::String           fieldName;
    keel::Array<IrExprPtr> subs;
    bool                   isCell  = false;
    bool                   ignored = false;

    IrLValue() noexcept = default;
    IrLValue(IrLValue &&) noexcept = default;
    IrLValue &operator=(IrLValue &&) noexcept = default;
    ~IrLValue() noexcept = default;
};

struct IrStmt;
using IrStmtPtr = keel::UniquePtr<IrStmt>;

struct IrBranch {
    IrExprPtr cond;
    IrStmtPtr body;

    IrBranch() noexcept = default;
    IrBranch(IrBranch &&) noexcept = default;
    IrBranch &operator=(IrBranch &&) noexcept = default;
    ~IrBranch() noexcept = default;
};

struct IrHoistedArray {
    keel::String varCppName;
    keel::String ptrCppName;
    ValueType    elemType        = ValueType::DOUBLE;
    bool         isWrite         = false;
    bool         checkReadBounds = false;

    IrHoistedArray() noexcept = default;
    IrHoistedArray(IrHoistedArray &&) noexcept = default;
    IrHoistedArray &operator=(IrHoistedArray &&) noexcept = default;
    ~IrHoistedArray() noexcept = default;
};

struct IrStmt {
    IrStmtKind                  kind = IrStmtKind::Block;
    keel::i32                   line = 0;
    bool                        displayResult = false;
    bool                        omitFloatLoopVarInBody = false;
    keel::String                targetCppName;
    keel::String                auxName;
    keel::String                loopIdxCppName;
    IrExprPtr                   expr;
    IrExprPtr                   stepExpr;
    IrExprPtr                   stopExpr;
    IrExprPtr                   rhs;
    keel::Array<IrExprPtr>      subs;
    keel::Array<IrLValue>       multiLhs;
    keel::Array<IrHoistedArray> hoistedArrays;
    IndexForm                   indexForm = IndexForm::Runtime;
    keel::Array<IrStmtPtr>      stmts;
    keel::Array<IrBranch>       branches;
    IrStmtPtr                   elseBody;
};

struct IrFunction {
    keel::String       sourceName;
    keel::String       cppName;
    keel::String       sourceFilePath;
    bool               isScriptEntry = false;
    bool               isMethod      = false;
    keel::i32          ownerClassId  = -1;
    keel::Array<IrVar> params;
    keel::Array<IrVar> returns;
    keel::Array<IrVar> locals;
    IrStmtPtr          body;
    bool               usesSdk = false;

    IrFunction() noexcept = default;
    IrFunction(IrFunction &&) noexcept = default;
    IrFunction &operator=(IrFunction &&) noexcept = default;
    ~IrFunction() noexcept = default;
};

struct IrModule {
    LowerMode                 mode = LowerMode::SdkExecutable;
    keel::String              moduleName;
    keel::i32                 entryFuncIdx = -1;
    keel::Array<IrStructDef>  structs;
    keel::Array<IrClassDef>   classes;
    keel::Array<IrFunction>   functions;
    keel::String              entryFilePath;
    keel::Array<keel::String> embeddedSearchDirs;
    keel::Array<keel::String> embeddedMSources;
    keel::Array<keel::String> embeddedClassSources;
    bool                      requiresSdk = false;
    keel::Array<keel::String> sdkReasons;

    IrModule() noexcept = default;
    IrModule(IrModule &&) noexcept = default;
    IrModule &operator=(IrModule &&) noexcept = default;
    ~IrModule() noexcept = default;

    [[nodiscard]] keel::String dumpSummary() const;
};

[[nodiscard]] keel::String sanitizeCppIdent(keel::StringRef raw);

[[nodiscard]] IrType lowerInferredType(const InferredType &t, IrModule &mod,
                                       const ClassRegistry *classes = nullptr);

[[nodiscard]] IrModule lowerProjectToIr(const ProjectGraph &project,
                                        keel::ArrayRef<InferredType> entryParamTypes = {},
                                        LowerMode mode = LowerMode::SdkExecutable);

} // namespace numkit::codegen
