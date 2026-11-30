#include "RunStatusBar.hpp"

#include <QDialog>
#include <QDir>
#include <QGridLayout>
#include <QHBoxLayout>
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

        double pct = 0.0;
        if (dTotal > 0) {
            pct = 100.0 * (1.0 - static_cast<double>(dIdle) / static_cast<double>(dTotal));
            pct = qBound(0.0, pct, 100.0);
        }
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

    // Query NVIDIA GPU metrics non-blockingly on worker thread
    QProcess nv;
    nv.start(QStringLiteral("nvidia-smi"),
             {QStringLiteral("--query-gpu=utilization.gpu,memory.used,memory.total"),
              QStringLiteral("--format=csv,noheader,nounits")});
    if (nv.waitForStarted(400) && nv.waitForFinished(900) && nv.exitCode() == 0) {
        const QString out = QString::fromUtf8(nv.readAllStandardOutput()).trimmed();
        const QStringList lines = out.split('\n', Qt::SkipEmptyParts);
        double peakUtil = 0.0;
        double usedSum = 0.0;
        double totalSum = 0.0;
        for (const QString& line : lines) {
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

QColor gaugeSeverityColor(double pct, const ThemeSpec& spec) {
    if (pct >= 88.0) return QColor("#d83b3b");
    if (pct >= 72.0) return QColor("#d98218");
    return spec.text;
}

} // namespace

RunStatusBar::RunStatusBar(QWidget* parent)
    : QStatusBar(parent)
    , pollTimer_(new QTimer(this))
    , hwWatcher_(new QFutureWatcher<HardwareSnapshot>(this)) {
    setSizeGripEnabled(true);
    setMinimumHeight(28);

    auto* leftHost = new QWidget(this);
    auto* leftLay = new QHBoxLayout(leftHost);
    leftLay->setContentsMargins(6, 0, 6, 0);
    leftLay->setSpacing(6);

    auto makeStage = [&](const QString& label, QLabel*& dotOut) {
        dotOut = new QLabel(leftHost);
        dotOut->setFixedSize(9, 9);
        auto* txt = new QLabel(label, leftHost);
        txt->setStyleSheet(QStringLiteral("font-size: 11px;"));
        leftLay->addWidget(dotOut);
        leftLay->addWidget(txt);
    };

    makeStage(QStringLiteral("Preprocess"), dotPre_);
    makeStage(QStringLiteral("Solve"), dotSolve_);
    makeStage(QStringLiteral("Output"), dotOutput_);
    makeStage(QStringLiteral("Commit"), dotCommit_);

    progressBar_ = new QProgressBar(leftHost);
    progressBar_->setFixedSize(118, 12);
    progressBar_->setRange(0, 100);
    progressBar_->setValue(0);
    progressBar_->setTextVisible(false);
    leftLay->addWidget(progressBar_);

    telemetryLabel_ = new QLabel(QStringLiteral("Ready"), leftHost);
    telemetryLabel_->setStyleSheet(QStringLiteral("font-size: 11px; padding-left: 4px;"));
    leftLay->addWidget(telemetryLabel_);
    addWidget(leftHost, 1);

    auto* rightHost = new QWidget(this);
    auto* rightLay = new QHBoxLayout(rightHost);
    rightLay->setContentsMargins(4, 0, 8, 0);
    rightLay->setSpacing(8);

    cpuGauge_ = new QPushButton(QStringLiteral("CPU --%"), rightHost);
    cpuGauge_->setFlat(true);
    cpuGauge_->setCursor(Qt::PointingHandCursor);
    cpuGauge_->setToolTip(QStringLiteral("Click to inspect per-logical-core CPU utilization"));
    ramGauge_ = new QLabel(QStringLiteral("RAM --%"), rightHost);
    gpuGauge_ = new QLabel(QStringLiteral("GPU --%"), rightHost);
    vramGauge_ = new QLabel(QStringLiteral("VRAM --%"), rightHost);
    diskGauge_ = new QLabel(QStringLiteral("Disk --%"), rightHost);

    rightLay->addWidget(cpuGauge_);
    rightLay->addWidget(ramGauge_);
    rightLay->addWidget(gpuGauge_);
    rightLay->addWidget(vramGauge_);
    rightLay->addWidget(diskGauge_);
    addPermanentWidget(rightHost);

    connect(cpuGauge_, &QPushButton::clicked, this, &RunStatusBar::showCpuCorePopup);
    connect(hwWatcher_, &QFutureWatcher<HardwareSnapshot>::finished, this, &RunStatusBar::onHardwareSampleReady);
    connect(pollTimer_, &QTimer::timeout, this, &RunStatusBar::pollHardwareAsync);

    resetStages();
    applyTheme(ThemeMode::Siemens);
    pollTimer_->start(2000);
    QTimer::singleShot(300, this, &RunStatusBar::pollHardwareAsync);
}

RunStatusBar::~RunStatusBar() {
    pollTimer_->stop();
    if (hwWatcher_->isRunning()) {
        hwWatcher_->waitForFinished();
    }
}

void RunStatusBar::setRefreshIntervalMs(int ms) {
    pollTimer_->setInterval(qBound(500, ms, 10000));
}

void RunStatusBar::setWorkspacePath(const QString& path) {
    workspacePath_ = path;
}

QString RunStatusBar::stageDotStyle(const QString& state, const ThemeSpec& spec) {
    QColor col = spec.muted;
    if (state == QStringLiteral("running")) col = spec.highlight;
    else if (state == QStringLiteral("done")) col = QColor("#1f9d63");
    else if (state == QStringLiteral("failed")) col = QColor("#d83b3b");
    else if (state == QStringLiteral("paused")) col = QColor("#d98218");
    return QStringLiteral("background-color: %1; border-radius: 4px;").arg(col.name());
}

void RunStatusBar::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    const ThemeSpec spec = ThemeManager::spec(mode);
    dotPre_->setStyleSheet(stageDotStyle(statePre_, spec));
    dotSolve_->setStyleSheet(stageDotStyle(stateSolve_, spec));
    dotOutput_->setStyleSheet(stageDotStyle(stateOutput_, spec));
    dotCommit_->setStyleSheet(stageDotStyle(stateCommit_, spec));
    refreshGaugeStyles();
}

void RunStatusBar::resetStages() {
    statePre_ = stateSolve_ = stateOutput_ = stateCommit_ = QStringLiteral("idle");
    progressBar_->setValue(0);
    telemetryLabel_->setText(QStringLiteral("Ready"));
    applyTheme(themeMode_);
}

void RunStatusBar::updateStage(const QString& stage, const QString& state) {
    const QString low = stage.toLower();
    if (low.contains(QStringLiteral("pre"))) statePre_ = state;
    else if (low.contains(QStringLiteral("solve"))) stateSolve_ = state;
    else if (low.contains(QStringLiteral("out")) || low.contains(QStringLiteral("stat"))) stateOutput_ = state;
    else if (low.contains(QStringLiteral("commit"))) stateCommit_ = state;
    applyTheme(themeMode_);
}

void RunStatusBar::updateProgress(const SolverProgressInfo& info) {
    progressBar_->setValue(qBound(0, qRound(info.percent), 100));
}

void RunStatusBar::updateTelemetry(const LiveTelemetry& sample) {
    telemetryLabel_->setText(QStringLiteral("Step %1/%2 | %3 MLUPS | %4 GB/s | Max|u|=%5 | Ma=%6 | ETA %7")
                                 .arg(static_cast<qulonglong>(sample.step))
                                 .arg(static_cast<qulonglong>(sample.totalSteps))
                                 .arg(sample.mlups, 0, 'f', 1)
                                 .arg(sample.bandwidthGbs, 0, 'f', 1)
                                 .arg(sample.maxU, 0, 'g', 4)
                                 .arg(sample.maxMach, 0, 'f', 3)
                                 .arg(formatEta(sample.etaS)));
}

void RunStatusBar::setStatusSummary(const QString& text) {
    telemetryLabel_->setText(text);
}

void RunStatusBar::pollHardwareAsync() {
    if (hwWatcher_->isRunning()) return;
    const QString ws = workspacePath_;
    hwWatcher_->setFuture(QtConcurrent::run([ws]() { return collectHardwareSnapshot(ws); }));
}

void RunStatusBar::onHardwareSampleReady() {
    lastHw_ = hwWatcher_->result();
    cpuGauge_->setText(QStringLiteral("CPU %1%").arg(qRound(lastHw_.cpuTotalPercent)));
    ramGauge_->setText(QStringLiteral("RAM %1% (%2/%3G)")
                           .arg(qRound(lastHw_.ramPercent))
                           .arg(lastHw_.ramUsedGiB, 0, 'f', 1)
                           .arg(lastHw_.ramTotalGiB, 0, 'f', 0));
    if (lastHw_.gpuAvailable) {
        gpuGauge_->setText(QStringLiteral("GPU %1%").arg(qRound(lastHw_.gpuUtilPercent)));
        vramGauge_->setText(QStringLiteral("VRAM %1% (%2/%3G)")
                                .arg(qRound(lastHw_.vramPercent))
                                .arg(lastHw_.vramUsedMiB / 1024.0, 0, 'f', 1)
                                .arg(lastHw_.vramTotalMiB / 1024.0, 0, 'f', 0));
    } else {
        gpuGauge_->setText(QStringLiteral("GPU N/A"));
        vramGauge_->setText(QStringLiteral("VRAM N/A"));
    }
    diskGauge_->setText(QStringLiteral("Disk %1% (%2G free)")
                            .arg(qRound(lastHw_.diskUsedPercent))
                            .arg(lastHw_.diskFreeGiB, 0, 'f', 0));
    refreshGaugeStyles();
}

void RunStatusBar::refreshGaugeStyles() {
    const ThemeSpec spec = ThemeManager::spec(themeMode_);
    auto applyCol = [&](QWidget* w, double pct) {
        w->setStyleSheet(QStringLiteral("font-size: 11px; font-weight: 600; color: %1; padding: 0 3px;")
                             .arg(gaugeSeverityColor(pct, spec).name()));
    };
    applyCol(cpuGauge_, lastHw_.cpuTotalPercent);
    applyCol(ramGauge_, lastHw_.ramPercent);
    applyCol(gpuGauge_, lastHw_.gpuAvailable ? lastHw_.gpuUtilPercent : 0.0);
    applyCol(vramGauge_, lastHw_.gpuAvailable ? lastHw_.vramPercent : 0.0);
    applyCol(diskGauge_, lastHw_.diskUsedPercent);
}

void RunStatusBar::showCpuCorePopup() {
    QDialog dlg(this, Qt::Popup | Qt::FramelessWindowHint);
    const ThemeSpec spec = ThemeManager::spec(themeMode_);
    dlg.setStyleSheet(QStringLiteral("QDialog { background: %1; border: 1px solid %2; border-radius: 6px; }")
                          .arg(spec.window.name(), ThemeManager::panelBorder(spec).name()));
    auto* lay = new QVBoxLayout(&dlg);
    lay->setContentsMargins(10, 10, 10, 10);
    lay->setSpacing(6);
    auto* title = new QLabel(QStringLiteral("Logical CPU Utilization (%1 threads)").arg(lastHw_.cpuPerCorePercent.size()), &dlg);
    title->setStyleSheet(QStringLiteral("font-weight: 700;"));
    lay->addWidget(title);

    auto* grid = new QGridLayout();
    grid->setSpacing(4);
    const int cols = 4;
    for (int i = 0; i < lastHw_.cpuPerCorePercent.size(); ++i) {
        const int r = i / cols;
        const int c = i % cols;
        auto* bar = new QProgressBar(&dlg);
        bar->setRange(0, 100);
        bar->setValue(qRound(lastHw_.cpuPerCorePercent[i]));
        bar->setFormat(QStringLiteral("C%1: %p%").arg(i));
        bar->setFixedWidth(92);
        bar->setFixedHeight(16);
        grid->addWidget(bar, r, c);
    }
    lay->addLayout(grid);

    const QPoint globalPos = cpuGauge_->mapToGlobal(QPoint(0, -dlg.sizeHint().height() - 6));
    dlg.move(globalPos);
    dlg.exec();
}

} // namespace coollbm::gui
