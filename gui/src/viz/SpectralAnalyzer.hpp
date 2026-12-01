#pragma once

#include <QPointF>
#include <QString>
#include <QVector>

namespace coollbm::gui {

enum class SpectralWindow {
    Hann,
    Hamming,
    Rectangular
};

struct SpectralResult {
    bool valid = false;
    QString error;
    int samplesUsed = 0;
    int fftSize = 0;
    double dt = 0.0;
    double sampleRateHz = 0.0;
    double peakFrequencyHz = 0.0;
    double peakPsd = 0.0;
    double peakAmplitude = 0.0;
    double peakStrouhal = 0.0;
    double signalMean = 0.0;
    double signalRms = 0.0;
    QVector<QPointF> psdCurve;       // (frequency Hz, PSD)
    QVector<QPointF> amplitudeCurve; // (frequency Hz, amplitude)
    QVector<QPointF> strouhalCurve;  // (St = f*L/U, PSD)
};

class SpectralAnalyzer {
public:
    static SpectralResult compute(const QVector<QPointF>& rawPoints,
                                  double xScaleToSeconds = 1.0,
                                  double transientTrimFraction = 0.0,
                                  SpectralWindow window = SpectralWindow::Hann,
                                  double refLength = 1.0,
                                  double refVelocity = 1.0,
                                  bool removeMean = true);
};

} // namespace coollbm::gui
