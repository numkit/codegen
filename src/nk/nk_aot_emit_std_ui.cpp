// codegen/src/nk/nk_aot_emit_std_ui.cpp — Std module (json/bin/dsp) & UI/Canvas call emitters.

#include "nk_aot_internal.hpp"

#include <keel/format.h>
#include <keel/hash.h>

namespace numkit::codegen::nk {

namespace {

keel::u64 modNameKey(NkModuleId m, keel::StringRef n) noexcept {
    return (keel::as<keel::u64>(m) << 32) | (keel::fnv1a64_chars(n.data(), n.size()) & 0xFFFFFFFFULL);
}

const NkExpr *argNode(const NkExpr *call, keel::usize pos, keel::StringRef named = {}) {
    if (!call || call->argRows.empty()) return nullptr;
    const auto &args = call->argRows[0].args;
    if (!named.empty()) {
        for (const auto &a : args) if (a.name == named) return a.value.get();
    }
    keel::usize p = 0u;
    for (const auto &a : args) {
        if (a.name.empty()) {
            if (p == pos) return a.value.get();
            ++p;
        }
    }
    return nullptr;
}

keel::String argExpr(NkEmitCtx &ctx, const NkExpr *call, keel::usize pos, keel::StringRef named = {}) {
    const NkExpr *n = argNode(call, pos, named);
    return n ? nkEmitExpr(ctx, n) : keel::String{};
}

} // namespace

keel::String nkEmitStdCall(NkEmitCtx &ctx, keel::StringRef stdMod, keel::StringRef member, const NkExpr *callExpr) {
    if (stdMod == "json") {
        if (member == "encode") {
            const keel::String val = argExpr(ctx, callExpr, 0u);
            const keel::String pretty = argExpr(ctx, callExpr, 1u, "pretty");
            const keel::String nonFin = argExpr(ctx, callExpr, 2u, "allowNonFinite");
            return keel::format("rt::nkJsonEncode({}, {}, {})", val,
                                pretty.empty() ? keel::StringRef("false") : pretty.as_ref(),
                                nonFin.empty() ? keel::StringRef("false") : nonFin.as_ref());
        }
        if (member == "decode") {
            const auto *info = ctx.exprInfo(callExpr);
            const NkTypeId tTy = info ? info->type : kNkTypeAny;
            const keel::String txt = argExpr(ctx, callExpr, 0u);
            return keel::format("rt::nkJsonDecode<{}>({})", ctx.cppType(tTy), txt);
        }
    }
    if (stdMod == "bin") {
        if (member == "pack") {
            const keel::String val = argExpr(ctx, callExpr, 0u);
            const keel::String endStr = argExpr(ctx, callExpr, 1u, "endian");
            const keel::String alStr = argExpr(ctx, callExpr, 2u, "align");
            const keel::String eCpp = (endStr.find("Big") != keel::kInvalidIndex)
                ? keel::String::from("rt::NkBinEndian::Big") : keel::String::from("rt::NkBinEndian::Little");
            const keel::String aCpp = (alStr.find("C") != keel::kInvalidIndex && alStr.find("Packed") == keel::kInvalidIndex)
                ? keel::String::from("rt::NkBinAlign::C") : keel::String::from("rt::NkBinAlign::Packed");
            return keel::format("rt::nkBinPack({}, {}, {})", val, eCpp, aCpp);
        }
        if (member == "unpack") {
            const auto *info = ctx.exprInfo(callExpr);
            const NkTypeId tTy = (info && !info->multiTypes.empty()) ? info->multiTypes[0] : (info ? info->type : kNkTypeAny);
            const keel::String buf = argExpr(ctx, callExpr, 0u);
            const keel::String off = argExpr(ctx, callExpr, 1u, "offset");
            const keel::String endStr = argExpr(ctx, callExpr, 2u, "endian");
            const keel::String alStr = argExpr(ctx, callExpr, 3u, "align");
            const keel::String eCpp = (endStr.find("Big") != keel::kInvalidIndex)
                ? keel::String::from("rt::NkBinEndian::Big") : keel::String::from("rt::NkBinEndian::Little");
            const keel::String aCpp = (alStr.find("C") != keel::kInvalidIndex && alStr.find("Packed") == keel::kInvalidIndex)
                ? keel::String::from("rt::NkBinAlign::C") : keel::String::from("rt::NkBinAlign::Packed");
            return keel::format("rt::nkBinUnpack<{}>({}, {}, {}, {})",
                                ctx.cppType(tTy), buf,
                                off.empty() ? keel::StringRef("1") : off.as_ref(), eCpp, aCpp);
        }
    }
    if (stdMod == "dsp" || stdMod == "signal") {
        if (member == "fft") return keel::format("rt::nkDspFft({})", argExpr(ctx, callExpr, 0u));
        if (member == "ifft") return keel::format("rt::nkDspIfft({})", argExpr(ctx, callExpr, 0u));
        if (member == "hann") return keel::format("rt::nkDspHann(keel::as<keel::i64>({}))", argExpr(ctx, callExpr, 0u));
        if (member == "hamming") return keel::format("rt::nkDspHamming(keel::as<keel::i64>({}))", argExpr(ctx, callExpr, 0u));
        if (member == "blackman") return keel::format("rt::nkDspBlackman(keel::as<keel::i64>({}))", argExpr(ctx, callExpr, 0u));
        if (member == "bartlett") return keel::format("rt::nkDspBartlett(keel::as<keel::i64>({}))", argExpr(ctx, callExpr, 0u));
        if (member == "flattopwin") return keel::format("rt::nkDspFlattopwin(keel::as<keel::i64>({}))", argExpr(ctx, callExpr, 0u));
        if (member == "kaiser") {
            const keel::String beta = argExpr(ctx, callExpr, 1u, "beta");
            return keel::format("rt::nkDspKaiser(keel::as<keel::i64>({}), {})", argExpr(ctx, callExpr, 0u),
                                beta.empty() ? keel::StringRef("0.5") : beta.as_ref());
        }
    }
    return keel::String::from("/* unsupported std call */ 0");
}

bool nkEmitUiCall(NkEmitCtx &ctx, keel::StringRef member, const NkExpr *callExpr,
                  const NkBlock *trailBlk, keel::String &outExpr) {
    const keel::StringRef ui = ctx.uiHostExpr.empty() ? keel::StringRef("_uiHost") : ctx.uiHostExpr.as_ref();
    auto emitTrail = [&]() -> keel::String {
        if (!trailBlk) return keel::String::from("[&]() {}");
        NkEmitCtx sub = ctx.forkSubCtx();
        sub.out.clear();
        sub.indent = 1u;
        nkEmitBlock(sub, *trailBlk);
        ctx.tmpSeq = sub.tmpSeq;
        return keel::format("[&]() {{\n{}}}", sub.out);
    };
    const keel::u64 siteId = keel::fnv1a64_chars(member.data(), member.size()) ^ (keel::as<keel::u64>(ctx.tmpSeq++) * 0x9E3779B97F4A7C15ULL);
    if (member == "Heading") {
        outExpr = keel::format("{}.heading({}ULL, {}, 2)", ui, siteId, argExpr(ctx, callExpr, 0u));
        return true;
    }
    if (member == "Label") {
        outExpr = keel::format("{}.label({}ULL, {})", ui, siteId, argExpr(ctx, callExpr, 0u));
        return true;
    }
    if (member == "Button") {
        const keel::String ic = argExpr(ctx, callExpr, 1u, "icon");
        const keel::String va = argExpr(ctx, callExpr, 2u, "variant");
        outExpr = keel::format("{}.button({}ULL, {}, {}, {})", ui, siteId, argExpr(ctx, callExpr, 0u),
                               ic.empty() ? keel::StringRef("{}") : ic.as_ref(),
                               va.empty() ? keel::StringRef("{}") : va.as_ref());
        return true;
    }
    if (member == "Slider") {
        const keel::String fmt = argExpr(ctx, callExpr, 3u, "format");
        outExpr = keel::format("{}.slider({}ULL, {}, {}, {}, {})", ui, siteId,
                               argExpr(ctx, callExpr, 0u), argExpr(ctx, callExpr, 1u), argExpr(ctx, callExpr, 2u),
                               fmt.empty() ? keel::StringRef("{}") : fmt.as_ref());
        return true;
    }
    if (member == "Card" || member == "Row" || member == "Column") {
        const keel::String gap = argExpr(ctx, callExpr, 0u, "gap");
        const keel::String pad = argExpr(ctx, callExpr, 1u, "padding");
        const keel::StringRef meth = (member == "Card") ? keel::StringRef("card")
                                   : (member == "Row") ? keel::StringRef("row") : keel::StringRef("column");
        outExpr = keel::format("{}.{}({}ULL, numkit::NkUiBoxOpts{{{}, {}}}, {})", ui, meth, siteId,
                               gap.empty() ? keel::StringRef("-1.0") : gap.as_ref(),
                               pad.empty() ? keel::StringRef("-1.0") : pad.as_ref(),
                               emitTrail());
        return true;
    }
    if (member == "CanvasWidget") {
        const keel::String h = argExpr(ctx, callExpr, 1u, "height");
        const keel::String w = argExpr(ctx, callExpr, 0u, "width");
        const NkExpr *drawFn = argNode(callExpr, 2u, "draw");
        keel::String drawLam = keel::String::from("[&](numkit::NkUiCanvas &_cv, const numkit::NkUiRect &_rc) {}");
        if (drawFn && drawFn->kind == NkExprKind::FnLit) {
            NkEmitCtx sub = ctx.forkSubCtx();
            sub.out.clear();
            sub.indent = 1u;
            if (drawFn->params.size() >= 1u)
                sub.pushLocal(drawFn->params[0].name.as_ref(), "_cv", kNkTypeAny, false, false, false, false, 0u);
            if (drawFn->params.size() >= 2u)
                sub.pushLocal(drawFn->params[1].name.as_ref(), "_rc", kNkTypeAny, false, false, false, false, 0u);
            nkEmitBlock(sub, drawFn->body);
            ctx.tmpSeq = sub.tmpSeq;
            drawLam = keel::format("[&](numkit::NkUiCanvas &_cv, const numkit::NkUiRect &_rc) {{\n{}}}", sub.out);
        }
        outExpr = keel::format("{}.canvasWidget({}ULL, {}, {}, {})", ui, siteId,
                               w.empty() ? keel::StringRef("-1.0") : w.as_ref(),
                               h.empty() ? keel::StringRef("180.0") : h.as_ref(),
                               drawLam);
        return true;
    }
    if (member == "run") {
        const NkExpr *appArg = argNode(callExpr, 0u);
        const keel::String title = argExpr(ctx, callExpr, 1u, "title");
        const keel::String width = argExpr(ctx, callExpr, 2u, "width");
        const keel::String height = argExpr(ctx, callExpr, 3u, "height");
        const keel::String maxF = argExpr(ctx, callExpr, 4u, "maxFrames");
        const keel::String appRef = (appArg && appArg->kind == NkExprKind::Unary && appArg->unaryOp == NkUnaryOp::Borrow)
            ? nkEmitExpr(ctx, appArg->lhs.get()) : nkEmitExpr(ctx, appArg);
        keel::String viewFn;
        if (appArg) {
            const NkExpr *inner = (appArg->kind == NkExprKind::Unary && appArg->unaryOp == NkUnaryOp::Borrow) ? appArg->lhs.get() : appArg;
            const auto *ai = ctx.exprInfo(inner);
            if (ai) {
                if (const keel::usize *fi = ctx.plan.methodByStructName.get(modNameKey(ai->type, "view")))
                    viewFn = ctx.plan.fns[*fi].cppName.clone();
            }
        }
        outExpr = keel::format(
            "{}.run(numkit::NkUiRunOpts{{{}, keel::as<keel::i32>({}), keel::as<keel::i32>({}), keel::as<keel::i32>({})}}, [&]() {{ {}({}, {}); }})",
            ui,
            title.empty() ? keel::StringRef("keel::String::from(\"NumKit App\")") : title.as_ref(),
            width.empty() ? keel::StringRef("960") : width.as_ref(),
            height.empty() ? keel::StringRef("640") : height.as_ref(),
            maxF.empty() ? keel::StringRef("0") : maxF.as_ref(),
            viewFn.empty() ? keel::StringRef("/*view*/") : viewFn.as_ref(),
            ui,
            appRef);
        return true;
    }
    return false;
}

bool nkEmitCanvasCall(NkEmitCtx &ctx, keel::StringRef cvExpr, keel::StringRef member,
                      const NkExpr *callExpr, keel::String &outExpr) {
    if (member == "fillRect") {
        outExpr = keel::format("{}.fillRect({}, keel::as<keel::u32>({}))", cvExpr,
                               argExpr(ctx, callExpr, 0u), argExpr(ctx, callExpr, 1u, "color"));
        return true;
    }
    if (member == "fillRoundedRect") {
        const keel::String rad = argExpr(ctx, callExpr, 1u, "radius");
        const keel::String col = argExpr(ctx, callExpr, 2u, "color");
        outExpr = keel::format("{}.fillRoundedRect({}, {}, keel::as<keel::u32>({}))", cvExpr,
                               argExpr(ctx, callExpr, 0u),
                               rad.empty() ? keel::StringRef("0.0") : rad.as_ref(),
                               col.empty() ? keel::StringRef("0u") : col.as_ref());
        return true;
    }
    if (member == "strokePolyline") {
        const keel::String samples = argExpr(ctx, callExpr, 1u);
        const keel::String gd = argExpr(ctx, callExpr, 2u, "gridDivs");
        const keel::String minY = argExpr(ctx, callExpr, 3u, "minY");
        const keel::String maxY = argExpr(ctx, callExpr, 4u, "maxY");
        const keel::String col = argExpr(ctx, callExpr, 5u, "color");
        const keel::String lw = argExpr(ctx, callExpr, 6u, "lineWidth");
        outExpr = keel::format("[&]() {{ const auto &_ps = {}; {}.strokePolyline({}, _ps.span(), keel::as<keel::i64>({}), {}, {}, keel::as<keel::u32>({}), {}); }}()",
                               samples, cvExpr, argExpr(ctx, callExpr, 0u),
                               gd.empty() ? keel::StringRef("0") : gd.as_ref(),
                               minY.empty() ? keel::StringRef("0.0") : minY.as_ref(),
                               maxY.empty() ? keel::StringRef("1.0") : maxY.as_ref(),
                               col.empty() ? keel::StringRef("0x38BDF8FFu") : col.as_ref(),
                               lw.empty() ? keel::StringRef("1.5") : lw.as_ref());
        return true;
    }
    if (member == "drawText") {
        const keel::String col = argExpr(ctx, callExpr, 2u, "color");
        const keel::String fs = argExpr(ctx, callExpr, 3u, "fontSize");
        const keel::String al = argExpr(ctx, callExpr, 4u, "align");
        outExpr = keel::format("{}.drawText({}, {}, keel::as<keel::u32>({}), {}, {})", cvExpr,
                               argExpr(ctx, callExpr, 0u), argExpr(ctx, callExpr, 1u),
                               col.empty() ? keel::StringRef("0xFFFFFFFFu") : col.as_ref(),
                               fs.empty() ? keel::StringRef("13.0") : fs.as_ref(),
                               al.empty() ? keel::StringRef("keel::StringRef(\"left\")") : al.as_ref());
        return true;
    }
    return false;
}

} // namespace numkit::codegen::nk
