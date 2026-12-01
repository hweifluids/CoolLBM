#include "SpectralAnalyzer.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace coollbm::gui {

namespace {

constexpr double kPi = 3.14159265358979323846;

void fftInPlace(std::vector<std::complex<double>>& a) {
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }

    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (std::size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            const std::size_t half = len >> 1;
            for (std::size_t j = 0; j < half; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
}

} // namespace

SpectralResult SpectralAnalyzer::compute(const QVector<QPointF>& rawPoints,
                                         const double xScaleToSeconds,
                                         const double transientTrimFraction,
                                         const SpectralWindow window,
                                         const double refLength,
                                         const double refVelocity,
                                         const bool removeMean) {
    SpectralResult res;
    if (rawPoints.size() < 8) {
        res.error = QStringLiteral("At least 8 data samples are required for spectral analysis.");
        return res;
    }

    const double scale = (xScaleToSeconds > 0.0 && std::isfinite(xScaleToSeconds)) ? xScaleToSeconds : 1.0;

    // Sort & deduplicate finite samples by time
    std::vector<std::pair<double, double>> pts;
    pts.reserve(static_cast<std::size_t>(rawPoints.size()));
    for (const QPointF& p : rawPoints) {
        if (std::isfinite(p.x()) && std::isfinite(p.y())) {
            pts.emplace_back(p.x() * scale, p.y());
        }
    }
    if (pts.size() < 8u) {
        res.error = QStringLiteral("Insufficient finite samples for FFT.");
        return res;
    }
    std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    // Remove duplicate timestamps using exact arithmetic mean
    std::vector<std::pair<double, double>> uniquePts;
    uniquePts.reserve(pts.size());
    std::size_t dupCount = 0u;
    double dupSum = 0.0;
    for (const auto& kv : pts) {
        if (!uniquePts.empty() && std::fabs(kv.first - uniquePts.back().first) <= 1.0e-12) {
            dupSum += kv.second;
            ++dupCount;
            uniquePts.back().second = dupSum / static_cast<double>(dupCount);
        } else {
            uniquePts.push_back(kv);
            dupSum = kv.second;
            dupCount = 1u;
        }
    }

    // Apply transient trim fraction
    const double trim = std::clamp(transientTrimFraction, 0.0, 0.85);
    const std::size_t startIdx = static_cast<std::size_t>(std::floor(trim * static_cast<double>(uniquePts.size())));
    if (uniquePts.size() <= startIdx + 7u) {
        res.error = QStringLiteral("Too few samples remaining after transient trimming.");
        return res;
    }

    const double t0 = uniquePts[startIdx].first;
    const double t1 = uniquePts.back().first;
    const double span = t1 - t0;
    if (!(span > 1.0e-12)) {
        res.error = QStringLiteral("Time span is zero; cannot determine sampling frequency.");
        return res;
    }

    const int nSamples = std::clamp(static_cast<int>(uniquePts.size() - startIdx), 8, 32768);
    const double dt = span / static_cast<double>(nSamples - 1);

    // Uniform linear resampling
    std::vector<double> uniform(static_cast<std::size_t>(nSamples), 0.0);
    std::size_t cursor = startIdx;
    double mean = 0.0;
    for (int i = 0; i < nSamples; ++i) {
        const double t = t0 + static_cast<double>(i) * dt;
        while (cursor + 1u < uniquePts.size() && uniquePts[cursor + 1u].first < t) {
            ++cursor;
        }
        double val = uniquePts[cursor].second;
        if (cursor + 1u < uniquePts.size()) {
            const double ta = uniquePts[cursor].first;
            const double tb = uniquePts[cursor + 1u].first;
            if (tb > ta + 1.0e-15) {
                const double alpha = std::clamp((t - ta) / (tb - ta), 0.0, 1.0);
                val = uniquePts[cursor].second * (1.0 - alpha) + uniquePts[cursor + 1u].second * alpha;
            }
        }
        uniform[static_cast<std::size_t>(i)] = val;
        mean += val;
    }
    mean /= static_cast<double>(nSamples);

    double sumSq = 0.0;
    for (int i = 0; i < nSamples; ++i) {
        const double d = uniform[static_cast<std::size_t>(i)] - mean;
        sumSq += d * d;
    }
    res.signalMean = mean;
    res.signalRms = std::sqrt(sumSq / static_cast<double>(nSamples));

    // Next power of two >= 2 * nSamples (2x zero padding for sharp peak localization)
    std::size_t nFft = 64u;
    while (nFft < static_cast<std::size_t>(nSamples) * 2u && nFft < 131072u) {
        nFft <<= 1u;
    }

    std::vector<std::complex<double>> buf(nFft, std::complex<double>(0.0, 0.0));
    double winPower = 0.0;
    double winSum = 0.0;
    for (int i = 0; i < nSamples; ++i) {
        double w = 1.0;
        if (nSamples > 1) {
            const double frac = static_cast<double>(i) / static_cast<double>(nSamples - 1);
            if (window == SpectralWindow::Hann) {
                w = 0.5 * (1.0 - std::cos(2.0 * kPi * frac));
            } else if (window == SpectralWindow::Hamming) {
                w = 0.54 - 0.46 * std::cos(2.0 * kPi * frac);
            }
        }
        const double x = uniform[static_cast<std::size_t>(i)] - (removeMean ? mean : 0.0);
        buf[static_cast<std::size_t>(i)] = std::complex<double>(x * w, 0.0);
        winPower += w * w;
        winSum += w;
    }
    if (winPower <= 1.0e-18) winPower = 1.0;
    if (winSum <= 1.0e-18) winSum = 1.0;

    fftInPlace(buf);

    const double fs = 1.0 / dt;
    const double df = fs / static_cast<double>(nFft);
    const std::size_t half = nFft / 2u;
    const double stFactor = (refVelocity > 1.0e-12 && refLength > 0.0) ? (refLength / refVelocity) : 1.0;

    res.psdCurve.reserve(static_cast<int>(half));
    res.amplitudeCurve.reserve(static_cast<int>(half));
    res.strouhalCurve.reserve(static_cast<int>(half));

    double bestPsd = 0.0;
    double bestFreq = 0.0;
    double bestAmp = 0.0;

    for (std::size_t k = 1u; k <= half; ++k) {
        const double freq = static_cast<double>(k) * df;
        const double mag2 = std::norm(buf[k]);
        const double scaleOneSided = (k == half) ? 1.0 : 2.0;
        const double psd = (scaleOneSided * mag2) / (fs * winPower);
        const double amp = (scaleOneSided * std::sqrt(mag2)) / winSum;
        res.psdCurve.append(QPointF(freq, psd));
        res.amplitudeCurve.append(QPointF(freq, amp));
        res.strouhalCurve.append(QPointF(freq * stFactor, psd));
        if (psd > bestPsd) {
            bestPsd = psd;
            bestFreq = freq;
            bestAmp = amp;
        }
    }

    res.valid = true;
    res.samplesUsed = nSamples;
    res.fftSize = static_cast<int>(nFft);
    res.dt = dt;
    res.sampleRateHz = fs;
    res.peakFrequencyHz = bestFreq;
    res.peakPsd = std::max(0.0, bestPsd);
    res.peakAmplitude = bestAmp;
    res.peakStrouhal = bestFreq * stFactor;
    return res;
}

} // namespace coollbm::gui
