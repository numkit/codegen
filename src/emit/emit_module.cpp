// codegen/src/emit/emit_module.cpp — module-level emission for all 4 targets.

#include "emit_internal.hpp"

#include <keel/format.h>

namespace numkit::codegen {

namespace emit_detail {

void EmitCtx::writeIndent()
{
    for (keel::usize i = 0u; i < indent; ++i) out.append("    ");
}

void EmitCtx::emitLine(keel::StringRef line)
{
    if (!line.empty()) {
        writeIndent();
        out.append(line);
    }
    out.push_back('\n');
}

keel::String EmitCtx::freshTmp(keel::StringRef prefix)
{
    return keel::format("{}_{}", prefix, tmpSeq++);
}

keel::String EmitCtx::typeName(const IrType &t) const
{
    return t.cppTypeName(mod.structs.as_ref(), mod.classes.as_ref());
}

keel::String EmitCtx::sdkArgPrefix() const
{
    return mod.requiresSdk ? keel::String::from("sdk") : keel::String{};
}

const IrFunction *EmitCtx::findFuncByCppName(keel::StringRef cppName) const noexcept
{
    for (const auto &fn : mod.functions) {
        if (fn.cppName == cppName) return &fn;
    }
    return nullptr;
}

namespace {

keel::String returnTypeForFn(const IrFunction &fn, const EmitCtx &ctx)
{
    if (fn.returns.empty()) return keel::String::from("void");
    if (fn.returns.size() == 1u) return ctx.typeName(fn.returns[0u].type);
    return keel::format("{}_Ret", fn.cppName);
}

keel::String paramListForFn(const IrFunction &fn, const EmitCtx &ctx)
{
    keel::String p;
    if (ctx.mod.requiresSdk) p.append("rt::SdkSession &sdk");
    for (keel::usize i = 0u; i < fn.params.size(); ++i) {
        if (!p.empty()) p.append(", ");
        const IrVar &pv = fn.params[i];
        keel::format_into(p, "{} {}", ctx.typeName(pv.type), pv.cppName);
    }
    return p;
}

void emitUnboxExprForBoundary(EmitCtx &ctx, const IrType &t, keel::StringRef src,
                              keel::StringRef dstName)
{
    if (t.isDynamic())
        ctx.emitLine(keel::format("auto {} = {};", dstName, src));
    else if (t.isTensor())
        ctx.emitLine(keel::format("auto {} = rt::unboxTensorView<{}>({});",
                                  dstName, scalarTypeName(t.elemType), src));
    else if (t.isString())
        ctx.emitLine(keel::format("auto {} = rt::unboxString({});", dstName, src));
    else if (t.isScalar())
        ctx.emitLine(keel::format("auto {} = {}({});", dstName, unboxFuncForScalar(t.elemType), src));
    else
        ctx.emitLine(keel::format("auto {} = {};", dstName, src));
}

keel::String emitBoxExprForBoundary(const IrType &t, keel::StringRef val, keel::StringRef mrVar)
{
    if (t.isDynamic()) return keel::String::from(val);
    if (t.isTensor()) return keel::format("rt::boxTensor({}, {})", val, mrVar);
    return keel::format("rt::box({}, {})", val, mrVar);
}

void emitMainTail(EmitCtx &ctx, const IrFunction &entry)
{
    ctx.emitLine("int main() {");
    ++ctx.indent;
    ctx.emitLine("try {");
    ++ctx.indent;
    if (ctx.mod.requiresSdk) {
        ctx.emitLine("rt::SdkSession sdk;");
        ctx.emitLine("#if defined(NUMKIT_SDK_WITH_GRAPHICS)");
        ctx.emitLine("numkit::GraphicsLibrary::install(sdk.engine());");
        ctx.emitLine("#endif");
        for (const auto &cs : ctx.mod.embeddedClassSources)
            ctx.emitLine(keel::format("sdk.registerEmbeddedClass({});", escapeCppString(cs)));
        for (const auto &ms : ctx.mod.embeddedMSources)
            ctx.emitLine(keel::format("sdk.registerEmbeddedM({});", escapeCppString(ms)));
        for (const auto &sd : ctx.mod.embeddedSearchDirs)
            ctx.emitLine(keel::format("sdk.addSearchPath({});", escapeCppString(sd)));
        if (!ctx.mod.entryFilePath.empty() && ctx.mod.entryFilePath != "<source>")
            ctx.emitLine(keel::format("sdk.setScriptOrigin({});", escapeCppString(ctx.mod.entryFilePath)));
    }
    const keel::String sdkArg = ctx.sdkArgPrefix();
    if (entry.params.empty()) {
        if (entry.returns.empty()) {
            ctx.emitLine(keel::format("{}({});", entry.cppName, sdkArg));
        } else if (entry.returns.size() == 1u) {
            ctx.emitLine(keel::format("auto _res = {}({});", entry.cppName, sdkArg));
            if (entry.returns[0u].type.isDynamic()) ctx.emitLine("rt::dispValue(_res);");
            else ctx.emitLine("rt::disp(_res);");
        } else {
            ctx.emitLine(keel::format("keel::discard({}({}));", entry.cppName, sdkArg));
        }
    }
    ctx.emitLine("return 0;");
    --ctx.indent;
    ctx.emitLine("} catch (const keel::Exception &_ex) {");
    ++ctx.indent;
    ctx.emitLine("keel::eprintln(\"Error: {}\", _ex.what());");
    ctx.emitLine("return 1;");
    --ctx.indent;
    ctx.emitLine("}");
    --ctx.indent;
    ctx.emitLine("}");
}

void emitInvokeEntryIntoOuts(EmitCtx &ctx, const IrFunction &entry,
                             keel::StringRef argsArr, keel::StringRef outsArr,
                             keel::StringRef mrVar)
{
    if (ctx.mod.requiresSdk)
        ctx.emitLine("static thread_local rt::SdkSession sdk;");
    keel::String callArgs = ctx.sdkArgPrefix();
    for (keel::usize i = 0u; i < entry.params.size(); ++i) {
        const keel::String pname = keel::format("_p{}", i);
        emitUnboxExprForBoundary(ctx, entry.params[i].type,
                                 keel::format("{}[{}u]", argsArr, i), pname);
        if (!callArgs.empty()) callArgs.append(", ");
        callArgs.append(pname.as_ref());
    }
    if (entry.returns.empty()) {
        ctx.emitLine(keel::format("{}({});", entry.cppName, callArgs));
    } else if (entry.returns.size() == 1u) {
        ctx.emitLine("const keel::usize _effOut = (nargout == 0u) ? 1u : nargout;");
        ctx.emitLine(keel::format("auto _res = {}({});", entry.cppName, callArgs));
        ctx.emitLine(keel::format("if (_effOut >= 1u) {}[0u] = {};",
                                  outsArr, emitBoxExprForBoundary(entry.returns[0u].type, "_res", mrVar)));
    } else {
        ctx.emitLine("const keel::usize _effOut = (nargout == 0u) ? 1u : nargout;");
        ctx.emitLine(keel::format("auto _res = {}({});", entry.cppName, callArgs));
        for (keel::usize k = 0u; k < entry.returns.size(); ++k) {
            const keel::String slot = keel::format("_res.out{}", k);
            ctx.emitLine(keel::format("if (_effOut > {}u) {}[{}u] = {};",
                                      k, outsArr, k,
                                      emitBoxExprForBoundary(entry.returns[k].type, slot, mrVar)));
        }
    }
}

void emitPluginTail(EmitCtx &ctx, const IrFunction &entry,
                    keel::StringRef exportName, keel::StringRef pluginNs,
                    bool emitJitEntry)
{
    ctx.emitLine("namespace {");
    ctx.emitLine("void numkit_plugin_builtin(keel::ArrayRef<numkit::Value> args,");
    ctx.emitLine("                       keel::usize nargout,");
    ctx.emitLine("                       keel::MutArrayRef<numkit::Value> outs,");
    ctx.emitLine("                       numkit::CallContext &callCtx) {");
    ++ctx.indent;
    ctx.emitLine(keel::format("if (args.size() != {}u)", entry.params.size()));
    ++ctx.indent;
    ctx.emitLine("throw keel::Exception(\"plugin function: argument count mismatch\");");
    --ctx.indent;
    ctx.emitLine("keel::Allocator *mr = callCtx.engine ? callCtx.engine->allocator() : nullptr;");
    emitInvokeEntryIntoOuts(ctx, entry, "args", "outs", "mr");
    --ctx.indent;
    ctx.emitLine("}");
    ctx.emitLine("} // namespace");
    ctx.emitLine("");

    if (emitJitEntry) {
        ctx.emitLine("extern \"C\" NUMKIT_PLUGIN_EXPORT bool numkit_jit_call(");
        ctx.emitLine("    const numkit::Value *argsPtr, keel::usize nargs,");
        ctx.emitLine("    keel::usize nargout, numkit::Value *outsPtr, keel::Allocator *mr) {");
        ++ctx.indent;
        ctx.emitLine(keel::format("if (nargs != {}u) return false;", entry.params.size()));
        ctx.emitLine("try {");
        ++ctx.indent;
        emitInvokeEntryIntoOuts(ctx, entry, "argsPtr", "outsPtr", "mr");
        ctx.emitLine("return true;");
        --ctx.indent;
        ctx.emitLine("} catch (const keel::Exception &) {");
        ++ctx.indent;
        ctx.emitLine("return false;");
        --ctx.indent;
        ctx.emitLine("}");
        --ctx.indent;
        ctx.emitLine("}");
        ctx.emitLine("");
    }

    ctx.emitLine("extern \"C\" NUMKIT_PLUGIN_EXPORT keel::u32 numkit_plugin_abi_version() noexcept {");
    ++ctx.indent;
    ctx.emitLine("return NUMKIT_PLUGIN_ABI_VERSION;");
    --ctx.indent;
    ctx.emitLine("}");
    ctx.emitLine("extern \"C\" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &pctx) {");
    ++ctx.indent;
    ctx.emitLine("if (pctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) return false;");
    if (!pluginNs.empty())
        ctx.emitLine(keel::format("pctx.registerFunction({}, {}, &numkit_plugin_builtin);",
                                  escapeCppString(pluginNs), escapeCppString(exportName)));
    else
        ctx.emitLine(keel::format("pctx.registerFunction({}, &numkit_plugin_builtin);",
                                  escapeCppString(exportName)));
    ctx.emitLine("return true;");
    --ctx.indent;
    ctx.emitLine("}");
}

} // namespace

} // namespace emit_detail

KeelEmitResult emitKeelCpp(const IrModule &mod, const KeelEmitOptions &opts)
{
    emit_detail::EmitCtx ctx(mod);
    const LowerMode mode = opts.mode;
    const bool needSdkHdr = mod.requiresSdk || mode == LowerMode::Plugin || mode == LowerMode::JitKernel;
    const bool needPluginHdr = (mode == LowerMode::Plugin || mode == LowerMode::JitKernel);

    ctx.emitLine("// Generated by numkit codegen (pure-keel C++20 emitter).");
    ctx.emitLine("#include <numkit/codegen/rt_keel_math.hpp>");
    if (needSdkHdr) {
        ctx.emitLine("#include <numkit/codegen/rt_sdk.hpp>");
        if (mode == LowerMode::SdkExecutable && opts.emitMain && mod.requiresSdk) {
            ctx.emitLine("#if defined(NUMKIT_SDK_WITH_GRAPHICS)");
            ctx.emitLine("#include <numkit/graphics/library.hpp>");
            ctx.emitLine("#endif");
        }
    }
    if (needPluginHdr) ctx.emitLine("#include <numkit/sys/plugin.hpp>");
    ctx.emitLine("");
    ctx.emitLine("namespace {");
    ctx.emitLine("namespace rt = numkit::codegen::rt;");
    ctx.emitLine("");

    // Struct definitions
    for (const auto &sd : mod.structs) {
        ctx.emitLine(keel::format("struct {} {{", sd.cppName));
        ++ctx.indent;
        for (const auto &f : sd.fields)
            ctx.emitLine(keel::format("{} {} = {};", ctx.typeName(f.type), f.cppName,
                                      emit_detail::defaultInitForType(f.type, mod)));
        --ctx.indent;
        ctx.emitLine("};");
    }

    // Class definitions
    for (const auto &cd : mod.classes) {
        ctx.emitLine(keel::format("struct {} {{", cd.cppName));
        ++ctx.indent;
        for (const auto &f : cd.fields)
            ctx.emitLine(keel::format("{} {} = {};", ctx.typeName(f.type), f.cppName,
                                      emit_detail::defaultInitForType(f.type, mod)));
        --ctx.indent;
        ctx.emitLine("};");
    }

    // Multi-return structs
    for (const auto &fn : mod.functions) {
        if (fn.returns.size() > 1u) {
            ctx.emitLine(keel::format("struct {}_Ret {{", fn.cppName));
            ++ctx.indent;
            for (keel::usize k = 0u; k < fn.returns.size(); ++k)
                ctx.emitLine(keel::format("{} out{};", ctx.typeName(fn.returns[k].type), k));
            --ctx.indent;
            ctx.emitLine("};");
        }
    }
    ctx.emitLine("");

    // Forward declarations
    for (const auto &fn : mod.functions) {
        ctx.emitLine(keel::format("{} {}({});",
                                  emit_detail::returnTypeForFn(fn, ctx),
                                  fn.cppName,
                                  emit_detail::paramListForFn(fn, ctx)));
    }
    ctx.emitLine("");

    // Function definitions
    for (const auto &fn : mod.functions) {
        ctx.curFn = &fn;
        ctx.emitLine(keel::format("{} {}({}) {{",
                                  emit_detail::returnTypeForFn(fn, ctx),
                                  fn.cppName,
                                  emit_detail::paramListForFn(fn, ctx)));
        ++ctx.indent;
        for (const auto &lv : fn.locals) {
            ctx.emitLine(keel::format("{} {} = {};",
                                      ctx.typeName(lv.type), lv.cppName,
                                      emit_detail::defaultInitForType(lv.type, mod)));
        }
        if (fn.body) emit_detail::emitStmt(*fn.body, ctx);
        if (fn.returns.size() == 1u) {
            ctx.emitLine(keel::format("return {};", fn.returns[0u].cppName));
        } else if (fn.returns.size() > 1u) {
            keel::String vals;
            for (keel::usize i = 0u; i < fn.returns.size(); ++i) {
                if (i > 0u) vals.append(", ");
                vals.append(fn.returns[i].cppName.as_ref());
            }
            ctx.emitLine(keel::format("return {}_Ret{{{}}};", fn.cppName, vals));
        }
        --ctx.indent;
        ctx.emitLine("}");
        ctx.emitLine("");
    }
    ctx.curFn = nullptr;
    ctx.emitLine("} // namespace");
    ctx.emitLine("");

    KeelEmitResult res;
    res.requiresSdk = mod.requiresSdk;
    res.exportName  = opts.exportName.empty() ? mod.moduleName.clone() : opts.exportName.clone();
    if (mod.entryFuncIdx >= 0 && keel::as<keel::usize>(mod.entryFuncIdx) < mod.functions.size()) {
        const IrFunction &entry = mod.functions[keel::as<keel::usize>(mod.entryFuncIdx)];
        res.entryCppName = entry.cppName.clone();
        if (mode == LowerMode::PureKeel || mode == LowerMode::SdkExecutable) {
            if (opts.emitMain) emit_detail::emitMainTail(ctx, entry);
        } else {
            emit_detail::emitPluginTail(ctx, entry, res.exportName, opts.pluginNamespace,
                                        mode == LowerMode::JitKernel);
        }
    }

    res.cppSource = keel::move(ctx.out);
    return res;
}

} // namespace numkit::codegen
