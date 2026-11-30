#pragma once

#include "app/ThemeManager.hpp"
#include "runner/SolverController.hpp"

#include <QFutureWatcher>
#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QStatusBar>
#include <QTimer>
#include <QVector>
#include <QWidget>

namespace coollbm::gui {

struct HardwareSnapshot {
    double cpuTotalPercent = 0.0;
    QVector<double> cpuPerCorePercent;
    double ramUsedGiB = 0.0;
    double ramTotalGiB = 0.0;
    double ramPercent = 0.0;
    bool gpuAvailable = false;
    double gpuUtilPercent = 0.0;
    double vramUsedMiB = 0.0;
    double vramTotalMiB = 0.0;
    double vramPercent = 0.0;
    double diskUsedPercent = 0.0;
    double diskFreeGiB = 0.0;
};

class RunStatusBar : public QStatusBar {
    Q_OBJECT

public:
    explicit RunStatusBar(QWidget* parent = nullptr);
    ~RunStatusBar() override;

    void applyTheme(ThemeMode mode);
    void setRefreshIntervalMs(int ms);
    void setWorkspacePath(const QString& path);

    void resetStages();
    void updateStage(const QString& stage, const QString& state);
    void updateProgress(const SolverProgressInfo& info);
    void updateTelemetry(const LiveTelemetry& sample);
    void setStatusSummary(const QString& text);

private slots:
    void pollHardwareAsync();
    void onHardwareSampleReady();
    void showCpuCorePopup();

private:
    static QString stageDotStyle(const QString& state, const ThemeSpec& spec);
    void refreshGaugeStyles();

    QLabel* dotPre_ = nullptr;
    QLabel* dotSolve_ = nullptr;
    QLabel* dotOutput_ = nullptr;
    QLabel* dotCommit_ = nullptr;
    QProgressBar* progressBar_ = nullptr;
    QLabel* telemetryLabel_ = nullptr;

    QPushButton* cpuGauge_ = nullptr;
    QLabel* ramGauge_ = nullptr;
    QLabel* gpuGauge_ = nullptr;
    QLabel* vramGauge_ = nullptr;
    QLabel* diskGauge_ = nullptr;

    QTimer* pollTimer_ = nullptr;
    QFutureWatcher<HardwareSnapshot>* hwWatcher_ = nullptr;
    HardwareSnapshot lastHw_;
    QString workspacePath_;
    ThemeMode themeMode_ = ThemeMode::Siemens;
    QString statePre_ = QStringLiteral("idle");
    QString stateSolve_ = QStringLiteral("idle");
    QString stateOutput_ = QStringLiteral("idle");
    QString stateCommit_ = QStringLiteral("idle");
};

} // namespace coollbm::gui
