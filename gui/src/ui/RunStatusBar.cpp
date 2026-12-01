#include "RunStatusBar.hpp"

#include <QDialog>
#include <QDir>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QMouseEvent>
#include <QPainter>
#include <QProcess>
#include <QStorageInfo>
#include <QVBoxLayout>
#include <QtConcurrent>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winternl.h>
#endif

#include <algorithm>
#include <cmath>
#include <mutex>

namespace coollbm::gui {

namespace {

#ifdef Q_OS_WIN
struct CpuCorePrev {
    ULONGLONG idle = 0;
    ULONGLONG kernel = 0;
    ULONGLONG user = 0;
};

struct CpuSamplerState {
    std::mutex mu;
    QVector<CpuCorePrev> prev;
};

CpuSamplerState& cpuState() {
    static CpuSamplerState s;
    return s;
}

using NtQuerySystemInformationFn = NTSTATUS(NTAPI*)(SYSTEM_INFORMATION_CLASS, PVOID, ULONG, PULONG);

void sampleWindowsCpu(double& totalPctOut, QVector<double>& perCoreOut) {
    perCoreOut.clear();
    totalPctOut = 0.0;

    static NtQuerySystemInformationFn fn = reinterpret_cast<NtQuerySystemInformationFn>(
        GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQuerySystemInformation"));
    if (!fn) return;

    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const DWORD nCores = qBound<DWORD>(1, si.dwNumberOfProcessors, 256);

    QVector<SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION> cur(static_cast<int>(nCores));
    ULONG retLen = 0;
    const NTSTATUS status = fn(SystemProcessorPerformanceInformation,
                               cur.data(),
                               static_cast<ULONG>(cur.size() * sizeof(SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION)),
                               &retLen);
    if (status < 0) return;

    const int count = qMin(static_cast<int>(nCores),
                           static_cast<int>(retLen / sizeof(SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION)));
    if (count <= 0) return;

    auto& st = cpuState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.prev.size() != count) {
        st.prev.resize(count);
        for (int i = 0; i < count; ++i) {
            st.prev[i].idle = static_cast<ULONGLONG>(cur[i].IdleTime.QuadPart);
            st.prev[i].kernel = static_cast<ULONGLONG>(cur[i].KernelTime.QuadPart);
            st.prev[i].user = static_cast<ULONGLONG>(cur[i].UserTime.QuadPart);
            perCoreOut.append(0.0);
        }
        return;
    }

    double sumPct = 0.0;
    perCoreOut.reserve(count);
    for (int i = 0; i < count; ++i) {
        const ULONGLONG idle = static_cast<ULONGLONG>(cur[i].IdleTime.QuadPart);
        const ULONGLONG kernel = static_cast<ULONGLONG>(cur[i].KernelTime.QuadPart);
        const ULONGLONG user = static_cast<ULONGLONG>(cur[i].UserTime.QuadPart);
        const ULONGLONG dIdle = (idle >= st.prev[i].idle) ? (idle - st.prev[i].idle) : 0;
        const ULONGLONG dTotal = ((kernel + user) >= (st.prev[i].kernel + st.prev[i].user))
            ? ((kernel + user) - (st.prev[i].kernel + st.prev[i].user))
            : 0;
        st.prev[i] = {idle, kernel, user};
        double pct = (dTotal > 0) ? qBound(0.0, 100.0 * (1.0 - static_cast<double>(dIdle) / static_cast<double>(dTotal)), 100.0) : 0.0;
        perCoreOut.append(pct);
        sumPct += pct;
    }
    totalPctOut = sumPct / static_cast<double>(count);
}
#endif

HardwareSnapshot collectHardwareSnapshot(const QString& workspacePath) {
    HardwareSnapshot snap;
#ifdef Q_OS_WIN
    sampleWindowsCpu(snap.cpuTotalPercent, snap.cpuPerCorePercent);
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        const double totalGiB = static_cast<double>(mem.ullTotalPhys) / (1024.0 * 1024.0 * 1024.0);
        const double availGiB = static_cast<double>(mem.ullAvailPhys) / (1024.0 * 1024.0 * 1024.0);
        snap.ramTotalGiB = totalGiB;
        snap.ramUsedGiB = qMax(0.0, totalGiB - availGiB);
        snap.ramPercent = static_cast<double>(mem.dwMemoryLoad);
    }
#endif
    QProcess nv;
    nv.start(QStringLiteral("nvidia-smi"),
             {QStringLiteral("--query-gpu=utilization.gpu,memory.used,memory.total"),
              QStringLiteral("--format=csv,noheader,nounits")});
    if (nv.waitForStarted(400) && nv.waitForFinished(900) && nv.exitCode() == 0) {
        const QString out = QString::fromUtf8(nv.readAllStandardOutput()).trimmed();
        double peakUtil = 0.0, usedSum = 0.0, totalSum = 0.0;
        for (const QString& line : out.split('\n', Qt::SkipEmptyParts)) {
            const QStringList cols = line.split(',');
            if (cols.size() >= 3) {
                snap.gpuAvailable = true;
                peakUtil = qMax(peakUtil, cols[0].trimmed().toDouble());
                usedSum += cols[1].trimmed().toDouble();
                totalSum += cols[2].trimmed().toDouble();
            }
        }
        if (snap.gpuAvailable) {
            snap.gpuUtilPercent = peakUtil;
            snap.vramUsedMiB = usedSum;
            snap.vramTotalMiB = totalSum;
            snap.vramPercent = (totalSum > 0.0) ? qBound(0.0, 100.0 * usedSum / totalSum, 100.0) : 0.0;
        }
    }
    const QStorageInfo storage(workspacePath.isEmpty() ? QDir::currentPath() : workspacePath);
    if (storage.isValid() && storage.bytesTotal() > 0) {
        snap.diskFreeGiB = static_cast<double>(storage.bytesAvailable()) / (1024.0 * 1024.0 * 1024.0);
        snap.diskUsedPercent = 100.0 * (1.0 - static_cast<double>(storage.bytesAvailable()) /
                                              static_cast<double>(storage.bytesTotal()));
    }
    return snap;
}

QString formatEta(double seconds) {
    if (seconds < 0.0) return QStringLiteral("--");
    const int s = qRound(seconds);
    if (s < 60) return QStringLiteral("%1s").arg(s);
    const int m = s / 60;
    if (m < 60) return QStringLiteral("%1m %2s").arg(m).arg(s % 60);
    return QStringLiteral("%1h %2m").arg(m / 60).arg(m % 60);
}

QColor mixColors(const QColor& a, const QColor& b, double w) {
    w = std::clamp(w, 0.0, 1.0);
    return QColor(qRound(a.red() * (1.0 - w) + b.red() * w),
                  qRound(a.green() * (1.0 - w) + b.green() * w),
                  qRound(a.blue() * (1.0 - w) + b.blue() * w));
}

} // namespace

// ---------------------------------------------------------------------------
// LeftRunStatusWidget (StreamCenter+ exact bottom-of-left-dock run monitor)
// ---------------------------------------------------------------------------
class LeftRunStatusWidget::StatusDot final : public QWidget {
public:
    explicit StatusDot(QWidget* parent = nullptr) : QWidget(parent) {
        setFixedSize(8, 8);
    }
    void setColor(const QColor& c) { color_ = c; update(); }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(Qt::NoPen);
        p.setBrush(color_);
        p.drawEllipse(QRectF(1.0, 1.0, 6.0, 6.0));
    }

private:
    QColor color_ = QColor("#8ea0ac");
};

LeftRunStatusWidget::LeftRunStatusWidget(QWidget* parent)
    : QFrame(parent) {
    setObjectName(QStringLiteral("left_run_status"));
    setFrameShape(QFrame::NoFrame);
    setFixedHeight(40);

    auto* lay = new QVBoxLayout(this);
    lay->setContentsMargins(8, 5, 8, 5);
    lay->setSpacing(4);

    auto* topRow = new QHBoxLayout();
    topRow->setContentsMargins(0, 0, 0, 0);
    topRow->setSpacing(6);
    dot_ = new StatusDot(this);
    stageLabel_ = new QLabel(QStringLiteral("Solver"), this);
    stageLabel_->setStyleSheet(QStringLiteral("font-weight: 600; font-size: 11px;"));
    metricLabel_ = new QLabel(QStringLiteral("Ready"), this);
    metricLabel_->setObjectName(QStringLiteral("mutedLabel"));
    metricLabel_->setStyleSheet(QStringLiteral("font-size: 11px;"));
    metricLabel_->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    topRow->addWidget(dot_, 0, Qt::AlignVCenter);
    topRow->addWidget(stageLabel_, 0, Qt::AlignVCenter);
    topRow->addWidget(metricLabel_, 1, Qt::AlignVCenter);
    lay->addLayout(topRow);

    progressBar_ = new QProgressBar(this);
    progressBar_->setRange(0, 100);
    progressBar_->setValue(0);
    progressBar_->setTextVisible(false);
    progressBar_->setFixedHeight(4);
    lay->addWidget(progressBar_);

    applyTheme(ThemeMode::Siemens);
    setVisible(false);
}

void LeftRunStatusWidget::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    const ThemeSpec s = ThemeManager::spec(mode);
    const QColor border = ThemeManager::panelBorder(s);
    const bool dark = s.base.lightnessF() < 0.45;
    const QColor track = mixColors(s.base, s.text, dark ? 0.24 : 0.12);
    if (stageLabel_->text() == QStringLiteral("Solver")) {
        dot_->setColor(s.muted);
    }
    setStyleSheet(QStringLiteral(
        "QFrame#left_run_status { background: %1; border: 1px solid %2; }"
        "QProgressBar { background: %3; border: none; border-radius: 2px; }"
        "QProgressBar::chunk { background: %4; border-radius: 2px; }")
                      .arg(s.base.name(), border.name(), track.name(), s.progressChunk.name()));
}

void LeftRunStatusWidget::resetStages() {
    stageLabel_->setText(QStringLiteral("Preparing"));
    metricLabel_->setText(QStringLiteral("Starting..."));
    progressBar_->setValue(0);
    dot_->setColor(ThemeManager::spec(themeMode_).highlight);
    setVisible(true);
}

void LeftRunStatusWidget::updateStage(const QString& stage, const QString& state) {
    QString cleanState = state;
    if (!cleanState.isEmpty()) cleanState[0] = cleanState[0].toUpper();
    stageLabel_->setText(cleanState.isEmpty() ? stage : QStringLiteral("%1 - %2").arg(stage, cleanState));
    if (state == QStringLiteral("running")) {
        dot_->setColor(ThemeManager::spec(themeMode_).highlight);
    } else if (state == QStringLiteral("paused")) {
        dot_->setColor(QColor("#c88414"));
    } else if (state == QStringLiteral("failed")) {
        dot_->setColor(QColor("#c43b3b"));
    } else if (state == QStringLiteral("done") || state == QStringLiteral("completed")) {
        dot_->setColor(QColor("#1e8a5c"));
    } else {
        dot_->setColor(ThemeManager::spec(themeMode_).muted);
    }
    setVisible(true);
}

void LeftRunStatusWidget::updateProgress(const SolverProgressInfo& info) {
    progressBar_->setValue(qBound(0, qRound(info.percent), 100));
}

void LeftRunStatusWidget::updateTelemetry(const LiveTelemetry& sample) {
    dot_->setColor(ThemeManager::spec(themeMode_).highlight);
    stageLabel_->setText(QStringLiteral("Step %1 / %2")
                             .arg(static_cast<qulonglong>(sample.step))
                             .arg(static_cast<qulonglong>(sample.totalSteps)));
    QString metric = QStringLiteral("%1 MLUPS | ETA %2")
                         .arg(sample.mlups, 0, 'f', 1)
                         .arg(formatEta(sample.etaS));
    if (sample.hasForces) {
        metric = QStringLiteral("Fx %1 N | %2").arg(sample.forceX, 0, 'g', 4).arg(metric);
    }
    metricLabel_->setText(metric);
    setVisible(true);
}

void LeftRunStatusWidget::setSummaryText(const QString& text) {
    metricLabel_->setText(text);
    if (text.contains(QStringLiteral("Failed"), Qt::CaseInsensitive)) {
        dot_->setColor(QColor("#c43b3b"));
    } else if (text.contains(QStringLiteral("Completed"), Qt::CaseInsensitive)) {
        dot_->setColor(QColor("#1e8a5c"));
    }
}

// ---------------------------------------------------------------------------
// StreamCenter+ exact 40x7 px horizontal hardware gauge bar
// ---------------------------------------------------------------------------
class RunStatusBar::MiniGaugeBar final : public QWidget {
public:
    MiniGaugeBar(QString label, int index, bool clickable, QWidget* parent)
        : QWidget(parent)
        , label_(std::move(label))
        , index_(index)
        , clickable_(clickable) {
        setFixedSize(44, 14);
        if (clickable_) setCursor(Qt::PointingHandCursor);
    }

    void setValue(double percent, bool available, const QString& tooltip) {
        percent_ = std::clamp(percent, 0.0, 100.0);
        available_ = available;
        setToolTip(tooltip);
        update();
    }

    void setTheme(ThemeMode mode) {
        mode_ = mode;
        update();
    }

    std::function<void()> onClicked;

protected:
    void mousePressEvent(QMouseEvent* event) override {
        if (clickable_ && event->button() == Qt::LeftButton && onClicked) {
            onClicked();
            event->accept();
            return;
        }
        QWidget::mousePressEvent(event);
    }

    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing, false);
        const ThemeSpec s = ThemeManager::spec(mode_);
        const bool dark = s.window.lightnessF() < 0.5;
        const QColor track = mixColors(s.base, s.windowText, dark ? 0.28 : 0.12);
        QColor border = mixColors(track, s.windowText, dark ? 0.40 : 0.26);
        border.setAlpha(200);

        float h = 0.53f, sat = 0.65f, val = 0.60f, a = 1.0f;
        s.highlight.getHsvF(&h, &sat, &val, &a);
        if (h < 0.0f) h = 0.53f;
        const qreal steppedH = std::fmod(h + 0.055 * index_, 1.0);
        const qreal steppedS = std::clamp(std::max<qreal>(sat, 0.45) - 0.025 * index_, 0.35, 0.85);
        const qreal steppedV = dark ? std::clamp(0.76 - 0.02 * index_, 0.55, 0.90)
                                    : std::clamp(0.56 - 0.02 * index_, 0.35, 0.68);
        QColor fill = QColor::fromHsvF(steppedH, steppedS, steppedV);
        if (percent_ >= 90.0) fill = QColor("#c43d3d");

        const QRect barRect(2, 4, width() - 4, 6);
        p.fillRect(barRect, track);
        if (available_ && percent_ > 0.5) {
            const int fillW = std::max(1, qRound(barRect.width() * (percent_ / 100.0)));
            p.fillRect(QRect(barRect.left(), barRect.top(), fillW, barRect.height()), fill);
        }
        p.setPen(border);
        p.drawRect(barRect);
    }

private:
    QString label_;
    int index_ = 0;
    bool clickable_ = false;
    double percent_ = 0.0;
    bool available_ = true;
    ThemeMode mode_ = ThemeMode::Siemens;
};

// ---------------------------------------------------------------------------
// RunStatusBar (Slim 22px aligned bottom status bar)
// ---------------------------------------------------------------------------
RunStatusBar::RunStatusBar(QWidget* parent)
    : QStatusBar(parent)
    , pollTimer_(new QTimer(this))
    , hwWatcher_(new QFutureWatcher<HardwareSnapshot>(this)) {
    setSizeGripEnabled(false);

    messageLabel_ = new QLabel(QString(), this);
    messageLabel_->setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    messageLabel_->setContentsMargins(6, 0, 0, 0);
    addWidget(messageLabel_, 1);

    taskLabel_ = new QLabel(QString(), this);
    taskLabel_->setObjectName(QStringLiteral("mutedLabel"));
    taskLabel_->setVisible(false);
    addPermanentWidget(taskLabel_);

    taskProgress_ = new QProgressBar(this);
    taskProgress_->setFixedSize(96, 10);
    taskProgress_->setTextVisible(false);
    taskProgress_->setRange(0, 100);
    taskProgress_->setVisible(false);
    addPermanentWidget(taskProgress_);

    auto* perfHost = new QWidget(this);
    auto* lay = new QHBoxLayout(perfHost);
    lay->setContentsMargins(0, 0, 8, 0);
    lay->setSpacing(4);

    auto addGauge = [&](const QString& lbl, int idx, bool clickable) -> MiniGaugeBar* {
        auto* tag = new QLabel(lbl, perfHost);
        tag->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        tag->setContentsMargins(6, 0, 0, 0);
        auto* bar = new MiniGaugeBar(lbl, idx, clickable, perfHost);
        lay->addWidget(tag, 0, Qt::AlignVCenter);
        lay->addWidget(bar, 0, Qt::AlignVCenter);
        return bar;
    };

    cpuBar_ = addGauge(QStringLiteral("CPU"), 0, true);
    cpuBar_->onClicked = [this]() { showCpuCorePopup(); };
    ramBar_ = addGauge(QStringLiteral("RAM"), 1, false);
    gpuBar_ = addGauge(QStringLiteral("GPU"), 2, false);
    vramBar_ = addGauge(QStringLiteral("VRAM"), 3, false);
    diskBar_ = addGauge(QStringLiteral("Disk"), 4, false);
    addPermanentWidget(perfHost, 0);

    connect(hwWatcher_, &QFutureWatcher<HardwareSnapshot>::finished, this, &RunStatusBar::onHardwareSampleReady);
    connect(pollTimer_, &QTimer::timeout, this, &RunStatusBar::pollHardwareAsync);

    applyTheme(ThemeMode::Siemens);
    pollTimer_->start(2000);
    QTimer::singleShot(300, this, &RunStatusBar::pollHardwareAsync);
}

RunStatusBar::~RunStatusBar() {
    pollTimer_->stop();
    if (hwWatcher_->isRunning()) hwWatcher_->waitForFinished();
}

void RunStatusBar::setRefreshIntervalMs(int ms) {
    pollTimer_->setInterval(qBound(500, ms, 10000));
}

void RunStatusBar::setWorkspacePath(const QString& path) {
    workspacePath_ = path;
}

void RunStatusBar::setStatusSummary(const QString& text) {
    messageLabel_->setText(text);
}

void RunStatusBar::setBackgroundTask(const QString& label, int percent) {
    if (taskLabel_) {
        taskLabel_->setText(label);
        taskLabel_->setVisible(true);
    }
    if (taskProgress_) {
        if (percent < 0) {
            taskProgress_->setRange(0, 0); // indeterminate busy pulse
        } else {
            taskProgress_->setRange(0, 100);
            taskProgress_->setValue(qBound(0, percent, 100));
        }
        taskProgress_->setVisible(true);
    }
}

void RunStatusBar::clearBackgroundTask() {
    if (taskLabel_) taskLabel_->setVisible(false);
    if (taskProgress_) {
        taskProgress_->setRange(0, 100);
        taskProgress_->setValue(0);
        taskProgress_->setVisible(false);
    }
}

void RunStatusBar::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    for (auto* b : {cpuBar_, ramBar_, gpuBar_, vramBar_, diskBar_}) {
        if (b) b->setTheme(mode);
    }
}

void RunStatusBar::pollHardwareAsync() {
    if (hwWatcher_->isRunning()) return;
    const QString ws = workspacePath_;
    hwWatcher_->setFuture(QtConcurrent::run([ws]() { return collectHardwareSnapshot(ws); }));
}

void RunStatusBar::onHardwareSampleReady() {
    lastHw_ = hwWatcher_->result();
    cpuBar_->setValue(lastHw_.cpuTotalPercent, true,
                      QStringLiteral("CPU: %1% (%2 threads) - click for per-thread grid")
                          .arg(qRound(lastHw_.cpuTotalPercent)).arg(lastHw_.cpuPerCorePercent.size()));
    ramBar_->setValue(lastHw_.ramPercent, true,
                      QStringLiteral("RAM: %1% (%2 / %3 GiB)")
                          .arg(qRound(lastHw_.ramPercent))
                          .arg(lastHw_.ramUsedGiB, 0, 'f', 1)
                          .arg(lastHw_.ramTotalGiB, 0, 'f', 0));
    gpuBar_->setValue(lastHw_.gpuUtilPercent, lastHw_.gpuAvailable,
                      lastHw_.gpuAvailable
                          ? QStringLiteral("Peak GPU Utilization: %1%").arg(qRound(lastHw_.gpuUtilPercent))
                          : QStringLiteral("GPU: N/A"));
    vramBar_->setValue(lastHw_.vramPercent, lastHw_.gpuAvailable,
                       lastHw_.gpuAvailable
                           ? QStringLiteral("GPU VRAM: %1% (%2 / %3 GiB)")
                                 .arg(qRound(lastHw_.vramPercent))
                                 .arg(lastHw_.vramUsedMiB / 1024.0, 0, 'f', 1)
                                 .arg(lastHw_.vramTotalMiB / 1024.0, 0, 'f', 1)
                           : QStringLiteral("GPU VRAM: N/A"));
    diskBar_->setValue(lastHw_.diskUsedPercent, true,
                       QStringLiteral("Workspace Volume: %1% used (%2 GiB free)")
                           .arg(qRound(lastHw_.diskUsedPercent))
                           .arg(lastHw_.diskFreeGiB, 0, 'f', 1));
}

void RunStatusBar::showCpuCorePopup() {
    QDialog dlg(this, Qt::Popup | Qt::FramelessWindowHint);
    const ThemeSpec s = ThemeManager::spec(themeMode_);
    dlg.setStyleSheet(QStringLiteral("QDialog { background: %1; border: 1px solid %2; }")
                          .arg(s.window.name(), ThemeManager::panelBorder(s).name()));
    auto* lay = new QVBoxLayout(&dlg);
    lay->setContentsMargins(8, 8, 8, 8);
    lay->setSpacing(6);
    auto* title = new QLabel(QStringLiteral("CPU Logical Processors (%1)").arg(lastHw_.cpuPerCorePercent.size()), &dlg);
    title->setStyleSheet(QStringLiteral("font-weight: 600; font-size: 11px;"));
    lay->addWidget(title);

    auto* grid = new QGridLayout();
    grid->setSpacing(3);
    const int cols = (lastHw_.cpuPerCorePercent.size() > 16) ? 6 : 4;
    for (int i = 0; i < lastHw_.cpuPerCorePercent.size(); ++i) {
        auto* bar = new QProgressBar(&dlg);
        bar->setRange(0, 100);
        bar->setValue(qRound(lastHw_.cpuPerCorePercent[i]));
        bar->setFormat(QStringLiteral("T%1 %p%").arg(i));
        bar->setFixedSize(76, 14);
        grid->addWidget(bar, i / cols, i % cols);
    }
    lay->addLayout(grid);
    const QPoint gp = cpuBar_->mapToGlobal(QPoint(-140, -dlg.sizeHint().height() - 6));
    dlg.move(gp);
    dlg.exec();
}

} // namespace coollbm::gui
