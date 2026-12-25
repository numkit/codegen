#pragma once
// codegen/src/inference_internal.hpp — shared helpers across inference_*.cpp.

#include <numkit/codegen/inference.hpp>

#include <keel/array.h>
#include <keel/string.h>

namespace numkit::codegen::inference_detail {

bool isRealNumericOrLogical(ValueType dt) noexcept;
keel::StringRef opFuncName(keel::StringRef op, bool unary);
bool isScalarValue(const AbstractValue &v);
AbstractValue indexResult(const AbstractValue &var, keel::ArrayRef<AbstractValue> args);
AbstractValue indexCallResult(const AbstractValue &base, const ASTNode &expr,
                              keel::ArrayRef<AbstractValue> argVals);
keel::String structFieldLocal(const ASTNode &fa);
bool extractStructFieldChain(const ASTNode &fa, keel::String &rootVar,
                             keel::Array<keel::String> &path);
InferredType setNestedStructField(const InferredType &curStruct,
                                  keel::ArrayRef<keel::String> path,
                                  keel::usize depth,
                                  const InferredType &leafType);
const InferredType *lookupNestedStructField(const InferredType &rootStruct,
                                            keel::ArrayRef<keel::String> path);

} // namespace numkit::codegen::inference_detail
