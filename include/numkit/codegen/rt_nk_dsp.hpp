#pragma once
// numkit/codegen/rt_nk_dsp.hpp
// Zero-Engine AOT bindings over keel::random, keel::fft, and stem::signal for .nk.

#include <keel/fft.h>
#include <keel/random.h>
#include <stem/signal.h>
#include <numkit/codegen/rt_nk_tensor.hpp>

namespace numkit::codegen::rt {

inline keel::random::Xoshiro256PlusPlus &nkThreadRng() noexcept {
    thread_local keel::random::Xoshiro256PlusPlus rng(0x52414E444E4B3130ULL);
    return rng;
}

inline Tensor<keel::f64> nkRand(keel::ArrayRef<keel::usize> shape) {
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(shape);
    if (!out.isEmpty()) keel::random::fill_uniform(nkThreadRng(), out.spanMut(), 0.0, 1.0);
    return nkStampRank(keel::move(out), shape.size());
}

inline Tensor<keel::f64> nkRandn(keel::ArrayRef<keel::usize> shape) {
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(shape);
    if (!out.isEmpty()) keel::random::fill_normal(nkThreadRng(), out.spanMut(), 0.0, 1.0);
    return nkStampRank(keel::move(out), shape.size());
}

inline Tensor<c128> nkDspFft(const Tensor<keel::f64> &x) {
    const keel::usize n = x.numel();
    Tensor<c128> out = Tensor<c128>::uninitNd(x.dims.as_ref());
    if (n > 0u) {
        const keel::Error err = keel::fft::fft_1d_real(x.span(), keel::fft::FftNormalization::None, out.spanMut());
        if (err.is_err()) nkThrow("dsp:fft_error", "keel::fft::fft_1d_real failed");
    }
    return nkStampRank(keel::move(out), x.logicalRank());
}

inline Tensor<c128> nkDspFft(const Tensor<c128> &x) {
    const keel::usize n = x.numel();
    Tensor<c128> out = Tensor<c128>::uninitNd(x.dims.as_ref());
    if (n > 0u) {
        const keel::Error err = keel::fft::fft_1d(x.span(), keel::fft::FftNormalization::None, out.spanMut());
        if (err.is_err()) nkThrow("dsp:fft_error", "keel::fft::fft_1d failed");
    }
    return nkStampRank(keel::move(out), x.logicalRank());
}

inline Tensor<c128> nkDspIfft(const Tensor<c128> &x) {
    const keel::usize n = x.numel();
    Tensor<c128> out = Tensor<c128>::uninitNd(x.dims.as_ref());
    if (n > 0u) {
        const keel::Error err = keel::fft::ifft_1d(x.span(), keel::fft::FftNormalization::Backward, out.spanMut());
        if (err.is_err()) nkThrow("dsp:ifft_error", "keel::fft::ifft_1d failed");
    }
    return nkStampRank(keel::move(out), x.logicalRank());
}

inline Tensor<keel::f64> nkDspHann(keel::i64 n) {
    if (n < 0) nkThrow("dsp:invalid_len", "Window length must be >= 0");
    const keel::usize sh[2] = {keel::as<keel::usize>(n), 1u};
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (n > 0) stem::signal::hann(out.spanMut());
    return nkStampRank(keel::move(out), 2u);
}

inline Tensor<keel::f64> nkDspHamming(keel::i64 n) {
    if (n < 0) nkThrow("dsp:invalid_len", "Window length must be >= 0");
    const keel::usize sh[2] = {keel::as<keel::usize>(n), 1u};
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (n > 0) stem::signal::hamming(out.spanMut());
    return nkStampRank(keel::move(out), 2u);
}

inline Tensor<keel::f64> nkDspBlackman(keel::i64 n) {
    if (n < 0) nkThrow("dsp:invalid_len", "Window length must be >= 0");
    const keel::usize sh[2] = {keel::as<keel::usize>(n), 1u};
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (n > 0) stem::signal::blackman(out.spanMut());
    return nkStampRank(keel::move(out), 2u);
}

inline Tensor<keel::f64> nkDspBartlett(keel::i64 n) {
    if (n < 0) nkThrow("dsp:invalid_len", "Window length must be >= 0");
    const keel::usize sh[2] = {keel::as<keel::usize>(n), 1u};
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (n > 0) stem::signal::bartlett(out.spanMut());
    return nkStampRank(keel::move(out), 2u);
}

inline Tensor<keel::f64> nkDspKaiser(keel::i64 n, keel::f64 beta = 0.5) {
    if (n < 0) nkThrow("dsp:invalid_len", "Window length must be >= 0");
    const keel::usize sh[2] = {keel::as<keel::usize>(n), 1u};
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (n > 0) {
        const keel::Error err = stem::signal::kaiser(beta, out.spanMut());
        if (err.is_err()) nkThrow("dsp:invalid_arg", "stem::signal::kaiser failed");
    }
    return nkStampRank(keel::move(out), 2u);
}

inline Tensor<keel::f64> nkDspFlattopwin(keel::i64 n) {
    if (n < 0) nkThrow("dsp:invalid_len", "Window length must be >= 0");
    const keel::usize sh[2] = {keel::as<keel::usize>(n), 1u};
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (n > 0) stem::signal::flattopwin(out.spanMut());
    return nkStampRank(keel::move(out), 2u);
}

} // namespace numkit::codegen::rt
