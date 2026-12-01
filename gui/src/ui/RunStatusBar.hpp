#pragma once

#include "app/ThemeManager.hpp"
#include "runner/SolverController.hpp"

#include <QFrame>
#include <QFutureWatcher>
#include <QLabel>
#include <QProgressBar>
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

// Compact StreamCenter+-style execution status card docked at bottom of left panel.
class LeftRunStatusWidget : public QFrame {
    Q_OBJECT

public:
    explicit LeftRunStatusWidget(QWidget* parent = nullptr);

    void applyTheme(ThemeMode mode);
    void resetStages();
    void updateStage(const QString& stage, const QString& state);
    void updateProgress(const SolverProgressInfo& info);
    void updateTelemetry(const LiveTelemetry& sample);
    void setSummaryText(const QString& text);

private:
    class StatusDot;
    StatusDot* dot_ = nullptr;
    QLabel* stageLabel_ = nullptr;
    QLabel* metricLabel_ = nullptr;
    QProgressBar* progressBar_ = nullptr;
    ThemeMode themeMode_ = ThemeMode::Siemens;
};

// Slim 20px industrial bottom status bar with StreamCenter+'s 5 exact 40x7px horizontal gauges.
class RunStatusBar : public QStatusBar {
    Q_OBJECT

public:
    explicit RunStatusBar(QWidget* parent = nullptr);
    ~RunStatusBar() override;

    void applyTheme(ThemeMode mode);
    void setRefreshIntervalMs(int ms);
    void setWorkspacePath(const QString& path);
    void setStatusSummary(const QString& text);
    void setBackgroundTask(const QString& label, int percent = -1);
    void clearBackgroundTask();

private slots:
    void pollHardwareAsync();
    void onHardwareSampleReady();
    void showCpuCorePopup();

private:
    class MiniGaugeBar;

    QLabel* messageLabel_ = nullptr;
    QLabel* taskLabel_ = nullptr;
    QProgressBar* taskProgress_ = nullptr;
    MiniGaugeBar* cpuBar_ = nullptr;
    MiniGaugeBar* ramBar_ = nullptr;
    MiniGaugeBar* gpuBar_ = nullptr;
    MiniGaugeBar* vramBar_ = nullptr;
    MiniGaugeBar* diskBar_ = nullptr;

    QTimer* pollTimer_ = nullptr;
    QFutureWatcher<HardwareSnapshot>* hwWatcher_ = nullptr;
    HardwareSnapshot lastHw_;
    QString workspacePath_;
    ThemeMode themeMode_ = ThemeMode::Siemens;
};

} // namespace coollbm::gui
