#include "InSituSyncWorker.hpp"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QMetaObject>
#include <QMutexLocker>
#include <QRegularExpression>

#include <vtkCellData.h>
#include <vtkDataArray.h>
#include <vtkPointData.h>

#include <cmath>

namespace coollbm::gui {

namespace {

vtkSmartPointer<vtkDataSet> readFieldOnParallelThread(const QString& filePath, QString& error) {
    const QFileInfo fi(filePath);
    if (!fi.exists() || !fi.isFile()) {
        error = QStringLiteral("Live field file not found: %1").arg(filePath);
        return nullptr;
    }

    // For active .live/live_slot_*.vtk files, snapshot into a temp copy first so Windows
    // file handles held by VTK never block the solver's atomic rename on the live slot.
    const bool isLiveSlot = fi.fileName().startsWith(QStringLiteral("live_slot_"), Qt::CaseInsensitive) ||
                            fi.absolutePath().endsWith(QStringLiteral("/.live"), Qt::CaseInsensitive) ||
                            fi.absolutePath().endsWith(QStringLiteral("\\.live"), Qt::CaseInsensitive);
    if (isLiveSlot) {
        static std::atomic<quint64> s_copySeq{0u};
        const quint64 seq = s_copySeq.fetch_add(1u) + 1u;
        const QString tempCopy = QDir::temp().filePath(
            QStringLiteral("coollbm_insitu_%1_%2.%3")
                .arg(QCoreApplication::applicationPid())
                .arg(seq)
                .arg(fi.suffix()));
        QFile::remove(tempCopy);
        if (QFile::copy(fi.absoluteFilePath(), tempCopy)) {
            auto ds = VtkSceneWidget::readDatasetFromFile(tempCopy, error);
            QFile::remove(tempCopy);
            return ds;
        }
    }
    return VtkSceneWidget::readDatasetFromFile(filePath, error);
}

QVector<LoadedFieldInfo> inspectFieldMetadata(vtkDataSet* ds) {
    QVector<LoadedFieldInfo> out;
    if (!ds) return out;
    auto collect = [&](vtkDataSetAttributes* attr, bool isCell) {
        if (!attr) return;
        for (int i = 0; i < attr->GetNumberOfArrays(); ++i) {
            vtkDataArray* arr = attr->GetArray(i);
            if (!arr || !arr->GetName()) continue;
            LoadedFieldInfo info;
            info.name = QString::fromUtf8(arr->GetName());
            info.isCellData = isCell;
            info.components = arr->GetNumberOfComponents();
            double rng[2] = {0.0, 1.0};
            if (info.components == 1) {
                arr->GetRange(rng, 0);
            } else {
                arr->GetRange(rng, -1); // vector magnitude range
            }
            if (!std::isfinite(rng[0]) || !std::isfinite(rng[1])) {
                rng[0] = 0.0;
                rng[1] = 1.0;
            }
            info.range = {rng[0], rng[1]};
            out.append(info);
        }
    };
    collect(ds->GetPointData(), false);
    collect(ds->GetCellData(), true);
    return out;
}

QString discoverNewestMonitorCsv(const QString& rootDir) {
    QFileInfo best;
    auto scan = [&](const QDir& d) {
        if (!d.exists()) return;
        const auto list = d.entryInfoList({QStringLiteral("*_monitors.csv")}, QDir::Files, QDir::Time);
        for (const QFileInfo& fi : list) {
            if (!best.exists() || fi.lastModified() > best.lastModified()) {
                best = fi;
            }
        }
    };
    scan(QDir(QDir(rootDir).filePath(QStringLiteral("monitors"))));
    scan(QDir(rootDir));
    return best.exists() ? best.absoluteFilePath() : QString();
}

} // namespace

InSituPullWorker::InSituPullWorker(std::shared_ptr<std::atomic<quint64>> sharedGen, QObject* parent)
    : QObject(parent)
    , sharedGen_(std::move(sharedGen)) {
    pollTimer_ = new QTimer(this);
    pollTimer_->setSingleShot(false);
    connect(pollTimer_, &QTimer::timeout, this, &InSituPullWorker::onPollTimer);

    attachTimer_ = new QTimer(this);
    attachTimer_->setSingleShot(false);
    connect(attachTimer_, &QTimer::timeout, this, &InSituPullWorker::onAttachPollTimer);
}

void InSituPullWorker::configure(int syncModeInt, int intervalMs, int stride) {
    syncMode_ = static_cast<LiveSyncMode>(qBound(0, syncModeInt, 2));
    intervalMs_ = qBound(250, intervalMs, 30000);
    stride_ = qBound(0, stride, 8);
    pollTimer_->setInterval(intervalMs_);
    if (solverRunning_ && !solverPaused_ && syncMode_ == LiveSyncMode::FrontendPull) {
        if (!pollTimer_->isActive()) pollTimer_->start();
    } else {
        pollTimer_->stop();
    }
}

void InSituPullWorker::setSolverActive(bool running, bool paused) {
    const bool startedFresh = running && !solverRunning_;
    solverRunning_ = running;
    solverPaused_ = paused;
    if (!running) {
        pullInFlight_ = false;
        pollTimer_->stop();
        return;
    }
    if (startedFresh) {
        pullInFlight_ = false;
    }
    if (syncMode_ == LiveSyncMode::FrontendPull && !paused) {
        pollTimer_->setInterval(intervalMs_);
        if (!pollTimer_->isActive()) pollTimer_->start();
    } else {
        pollTimer_->stop();
    }
}

void InSituPullWorker::onPollTimer() {
    if (!solverRunning_ || solverPaused_ || syncMode_ != LiveSyncMode::FrontendPull) return;
    const qint64 now = QDateTime::currentMSecsSinceEpoch();
    // Natural back-pressure: wait until previous pull completes (with safety timeout).
    const qint64 timeoutMs = qMax<qint64>(8000, static_cast<qint64>(intervalMs_) * 3);
    if (pullInFlight_ && (now - pullIssuedMs_) < timeoutMs) {
        return;
    }
    pullInFlight_ = true;
    pullIssuedMs_ = now;
    emit pullBackendRequested(stride_);
}

void InSituPullWorker::requestImmediatePull(int strideOverride) {
    if (!solverRunning_) return;
    pullInFlight_ = true;
    pullIssuedMs_ = QDateTime::currentMSecsSinceEpoch();
    const int effStride = (strideOverride >= 0) ? strideOverride : stride_;
    emit pullBackendRequested(effStride);
}

void InSituPullWorker::onBackendFieldReady(quint64 gen, quint64 step, const QString& filePath) {
    if (gen != sharedGen_->load()) {
        pullInFlight_ = false;
        return;
    }
    if (filePath.trimmed().isEmpty()) {
        pullInFlight_ = false;
        return;
    }
    parseFileOnWorkerThread(gen, step, filePath);
}

void InSituPullWorker::parseFileOnWorkerThread(quint64 expectedGen, quint64 step, const QString& filePath) {
    if (expectedGen != sharedGen_->load()) {
        pullInFlight_ = false;
        return;
    }
    QString err;
    vtkSmartPointer<vtkDataSet> ds = readFieldOnParallelThread(filePath, err);
    pullInFlight_ = false;
    if (expectedGen != sharedGen_->load()) {
        return; // Run ended, restarted, or directory detached while reading
    }
    if (!ds) {
        emit parseFailedWithGen(expectedGen, step, err);
        return;
    }
    const QVector<LoadedFieldInfo> fields = inspectFieldMetadata(ds);
    if (expectedGen != sharedGen_->load()) {
        return;
    }
    emit datasetParsedWithGen(expectedGen, step, filePath, ds, fields);
}

void InSituPullWorker::attachDirectory(const QString& resultsDir, int pollIntervalMs) {
    attachedDir_ = resultsDir.trimmed();
    attachedCsvPath_.clear();
    attachedCsvHeaders_.clear();
    attachedCsvOffset_ = 0;
    attachedLastFieldSig_.clear();
    attachedPendingFieldSig_.clear();
    if (attachedDir_.isEmpty()) {
        attachTimer_->stop();
        return;
    }
    attachTimer_->setInterval(qBound(300, pollIntervalMs, 30000));
    attachTimer_->start();
    onAttachPollTimer();
}

void InSituPullWorker::detachDirectory() {
    attachTimer_->stop();
    attachedDir_.clear();
    attachedCsvPath_.clear();
    attachedCsvHeaders_.clear();
    attachedCsvOffset_ = 0;
    attachedLastFieldSig_.clear();
    attachedPendingFieldSig_.clear();
}

void InSituPullWorker::onAttachPollTimer() {
    if (attachedDir_.isEmpty()) return;
    const quint64 gen = sharedGen_->load();
    pollAttachedCsv(gen);
    if (gen != sharedGen_->load()) return;
    pollAttachedField(gen);
}

void InSituPullWorker::pollAttachedCsv(quint64 expectedGen) {
    const QString newestCsv = discoverNewestMonitorCsv(attachedDir_);
    if (!newestCsv.isEmpty() && newestCsv != attachedCsvPath_) {
        attachedCsvPath_ = newestCsv;
        attachedCsvHeaders_.clear();
        attachedCsvOffset_ = 0;
    }
    if (attachedCsvPath_.isEmpty()) return;

    // Open in binary mode (no QIODevice::Text) so file.pos() and file.size() match exact byte offsets on Windows CRLF.
    QFile file(attachedCsvPath_);
    if (!file.exists() || !file.open(QIODevice::ReadOnly)) return;
    if (file.size() < attachedCsvOffset_) {
        // File was truncated/restarted
        attachedCsvOffset_ = 0;
        attachedCsvHeaders_.clear();
    }
    if (file.size() == attachedCsvOffset_) return;
    if (!file.seek(attachedCsvOffset_)) return;

    QVector<LiveTelemetry> batch;
    while (!file.atEnd()) {
        if (expectedGen != sharedGen_->load()) return;
        const QByteArray raw = file.readLine();
        if (raw.isEmpty()) break;
        if (!raw.endsWith('\n')) {
            // Incomplete line currently being written by solver; wait for next poll
            break;
        }
        attachedCsvOffset_ = file.pos();
        const QString line = QString::fromUtf8(raw).trimmed();
        if (line.isEmpty()) continue;

        if (attachedCsvHeaders_.isEmpty() || line.startsWith(QStringLiteral("step,"), Qt::CaseInsensitive)) {
            attachedCsvHeaders_ = line.split(',');
            for (QString& h : attachedCsvHeaders_) h = h.trimmed();
            continue;
        }
        const QStringList cols = line.split(',');
        if (cols.size() < 4) continue;
        const int stepIdx = attachedCsvHeaders_.indexOf(QStringLiteral("step"));
        if (stepIdx < 0 || stepIdx >= cols.size()) continue;
        bool okStep = false;
        const quint64 stepVal = cols[stepIdx].trimmed().toULongLong(&okStep);
        if (!okStep) continue;

        auto val = [&](const QString& key, double def = 0.0) -> double {
            const int idx = attachedCsvHeaders_.indexOf(key);
            if (idx < 0 || idx >= cols.size()) return def;
            bool ok = false;
            const double v = cols[idx].trimmed().toDouble(&ok);
            return (ok && std::isfinite(v)) ? v : def;
        };
        LiveTelemetry t;
        t.step = stepVal;
        t.timeS = val(QStringLiteral("time_s"));
        t.mlups = val(QStringLiteral("mlups"));
        t.bandwidthGbs = val(QStringLiteral("bandwidth_gbs"));
        t.maxU = val(QStringLiteral("max_u"));
        t.meanU = val(QStringLiteral("mean_u"));
        t.rmsU = val(QStringLiteral("rms_u"));
        t.maxMach = val(QStringLiteral("max_mach"));
        t.residualU = val(QStringLiteral("residual_u"));
        t.residualRho = val(QStringLiteral("residual_rho"));
        t.residualKe = val(QStringLiteral("residual_ke"));
        t.residualTemp = val(QStringLiteral("residual_temp"));
        t.kineticEnergy = val(QStringLiteral("kinetic_energy"));
        t.meanKineticEnergy = val(QStringLiteral("mean_kinetic_energy"));
        t.fluidMass = val(QStringLiteral("fluid_mass"));
        t.meanRho = val(QStringLiteral("mean_rho"));
        t.rhoDevRms = val(QStringLiteral("rho_dev_rms"));
        t.meanTemp = val(QStringLiteral("mean_temp"));
        t.minTemp = val(QStringLiteral("min_temp"));
        t.maxTemp = val(QStringLiteral("max_temp"));
        t.thermalEnergy = val(QStringLiteral("thermal_energy"));
        t.hasTemperature = (std::fabs(t.meanTemp) > 1.0e-12 || std::fabs(t.thermalEnergy) > 1.0e-12);
        t.forceX = val(QStringLiteral("force_x"));
        t.forceY = val(QStringLiteral("force_y"));
        t.forceZ = val(QStringLiteral("force_z"));
        t.forceMag = val(QStringLiteral("force_mag"));
        t.torqueX = val(QStringLiteral("torque_x"));
        t.torqueY = val(QStringLiteral("torque_y"));
        t.torqueZ = val(QStringLiteral("torque_z"));
        t.cd = val(QStringLiteral("cd"));
        t.cl = val(QStringLiteral("cl"));
        t.cs = val(QStringLiteral("cs"));
        t.cmX = val(QStringLiteral("cm_x"));
        t.cmY = val(QStringLiteral("cm_y"));
        t.cmZ = val(QStringLiteral("cm_z"));
        t.ibmRmsSlip = val(QStringLiteral("ibm_rms_slip"));
        t.ibmMaxSlip = val(QStringLiteral("ibm_max_slip"));
        t.hasForces = (std::fabs(t.forceMag) > 1.0e-12 || std::fabs(t.cd) > 1.0e-12);
        t.meanNuTRatio = val(QStringLiteral("mean_nu_t_ratio"));
        t.maxNuTRatio = val(QStringLiteral("max_nu_t_ratio"));
        t.hasSgs = (t.maxNuTRatio > 1.0e-12);
        batch.append(t);
    }
    if (!batch.isEmpty() && expectedGen == sharedGen_->load()) {
        emit attachedTelemetryBatchWithGen(expectedGen, batch);
    }
}

void InSituPullWorker::pollAttachedField(quint64 expectedGen) {
    QFileInfo newest;
    auto considerDir = [&](const QString& sub, const QStringList& filters) {
        QDir d(sub.isEmpty() ? attachedDir_ : QDir(attachedDir_).filePath(sub));
        if (!d.exists()) return;
        const auto list = d.entryInfoList(filters, QDir::Files, QDir::Time);
        for (const QFileInfo& fi : list) {
            if (fi.size() <= 0) continue;
            if (!newest.exists() || fi.lastModified() > newest.lastModified()) {
                newest = fi;
            }
        }
    };
    considerDir(QStringLiteral(".live"), {QStringLiteral("live_slot_*.vtk")});
    if (!newest.exists()) {
        considerDir(QStringLiteral("vtk"), {QStringLiteral("*.vtk"), QStringLiteral("*.vti"), QStringLiteral("*.vtkhdf")});
        considerDir(QStringLiteral("vtkhdf"), {QStringLiteral("*.vtkhdf")});
    }
    if (!newest.exists()) return;

    const qint64 mtimeMs = newest.lastModified().toMSecsSinceEpoch();
    const QString sig = QStringLiteral("%1|%2|%3")
                            .arg(newest.absoluteFilePath())
                            .arg(mtimeMs)
                            .arg(newest.size());
    if (sig == attachedLastFieldSig_) return;

    // Require file size + mtime stability across polls (or >= 400 ms age) before parsing
    // so partially written files on local or networked filesystems are never read mid-write.
    const qint64 ageMs = QDateTime::currentMSecsSinceEpoch() - mtimeMs;
    if (ageMs < 400 && sig != attachedPendingFieldSig_) {
        attachedPendingFieldSig_ = sig;
        return;
    }
    attachedPendingFieldSig_.clear();
    attachedLastFieldSig_ = sig;

    quint64 step = 0u;
    if (!newest.fileName().startsWith(QStringLiteral("live_slot_"), Qt::CaseInsensitive)) {
        static const QRegularExpression re(QStringLiteral("_(\\d+)\\.[^.]+$"));
        const QRegularExpressionMatch m = re.match(newest.fileName());
        if (m.hasMatch()) step = m.captured(1).toULongLong();
    }
    parseFileOnWorkerThread(expectedGen, step, newest.absoluteFilePath());
}

InSituSyncController::InSituSyncController(QObject* parent)
    : QObject(parent)
    , sharedGen_(std::make_shared<std::atomic<quint64>>(0u)) {
    qRegisterMetaType<vtkSmartPointer<vtkDataSet>>("vtkSmartPointer<vtkDataSet>");
    qRegisterMetaType<QVector<LoadedFieldInfo>>("QVector<coollbm::gui::LoadedFieldInfo>");
    qRegisterMetaType<QVector<LiveTelemetry>>("QVector<coollbm::gui::LiveTelemetry>");

    worker_ = new InSituPullWorker(sharedGen_);
    worker_->moveToThread(&workerThread_);
    connect(&workerThread_, &QThread::finished, worker_, &QObject::deleteLater);
    connect(worker_, &InSituPullWorker::pullBackendRequested, this, &InSituSyncController::pullBackendRequested);
    connect(worker_, &InSituPullWorker::datasetParsedWithGen, this,
            [this](quint64 gen, quint64 step, const QString& filePath,
                   vtkSmartPointer<vtkDataSet> ds, const QVector<LoadedFieldInfo>& fields) {
                if (gen != sharedGen_->load()) return;
                emit datasetParsed(step, filePath, ds, fields);
            });
    connect(worker_, &InSituPullWorker::parseFailedWithGen, this,
            [this](quint64 gen, quint64 step, const QString& err) {
                if (gen != sharedGen_->load()) return;
                emit parseFailed(step, err);
            });
    connect(worker_, &InSituPullWorker::attachedTelemetryBatchWithGen, this,
            [this](quint64 gen, const QVector<LiveTelemetry>& samples) {
                if (gen != sharedGen_->load()) return;
                emit attachedTelemetryBatch(samples);
            });
    workerThread_.setObjectName(QStringLiteral("CoolLBM-InSituPull"));
    workerThread_.start();
}

InSituSyncController::~InSituSyncController() {
    sharedGen_->fetch_add(1u);
    {
        QMutexLocker lk(&pendingMutex_);
        hasPendingField_ = false;
        pendingFieldPath_.clear();
    }
    workerThread_.quit();
    if (!workerThread_.wait(5000)) {
        workerThread_.wait();
    }
}

void InSituSyncController::configure(LiveSyncMode mode, int intervalMs, int stride) {
    QMetaObject::invokeMethod(worker_, "configure", Qt::QueuedConnection,
                              Q_ARG(int, static_cast<int>(mode)),
                              Q_ARG(int, intervalMs),
                              Q_ARG(int, stride));
}

void InSituSyncController::setSolverActive(bool running, bool paused) {
    if (!running || !solverWasRunning_) {
        sharedGen_->fetch_add(1u);
        QMutexLocker lk(&pendingMutex_);
        hasPendingField_ = false;
        pendingFieldPath_.clear();
    }
    solverWasRunning_ = running;
    QMetaObject::invokeMethod(worker_, "setSolverActive", Qt::QueuedConnection,
                              Q_ARG(bool, running),
                              Q_ARG(bool, paused));
}

void InSituSyncController::requestImmediatePull(int strideOverride) {
    QMetaObject::invokeMethod(worker_, "requestImmediatePull", Qt::QueuedConnection,
                              Q_ARG(int, strideOverride));
}

void InSituSyncController::notifyBackendFieldReady(quint64 step, const QString& filePath) {
    bool shouldSchedule = false;
    {
        QMutexLocker lk(&pendingMutex_);
        pendingFieldGen_ = sharedGen_->load();
        pendingFieldStep_ = step;
        pendingFieldPath_ = filePath;
        hasPendingField_ = true;
        if (!dispatchScheduled_) {
            dispatchScheduled_ = true;
            shouldSchedule = true;
        }
    }
    if (shouldSchedule) {
        QMetaObject::invokeMethod(this, "dispatchPendingBackendField", Qt::QueuedConnection);
    }
}

void InSituSyncController::dispatchPendingBackendField() {
    quint64 gen = 0u;
    quint64 step = 0u;
    QString path;
    {
        QMutexLocker lk(&pendingMutex_);
        dispatchScheduled_ = false;
        if (!hasPendingField_) return;
        hasPendingField_ = false;
        gen = pendingFieldGen_;
        step = pendingFieldStep_;
        path = pendingFieldPath_;
        pendingFieldPath_.clear();
    }
    if (gen != sharedGen_->load()) return;
    QMetaObject::invokeMethod(worker_, "onBackendFieldReady", Qt::QueuedConnection,
                              Q_ARG(quint64, gen),
                              Q_ARG(quint64, step),
                              Q_ARG(QString, path));
}

void InSituSyncController::attachDirectory(const QString& resultsDir, int pollIntervalMs) {
    attachedDir_ = resultsDir.trimmed();
    sharedGen_->fetch_add(1u);
    {
        QMutexLocker lk(&pendingMutex_);
        hasPendingField_ = false;
        pendingFieldPath_.clear();
    }
    QMetaObject::invokeMethod(worker_, "attachDirectory", Qt::QueuedConnection,
                              Q_ARG(QString, attachedDir_),
                              Q_ARG(int, pollIntervalMs));
}

void InSituSyncController::detachDirectory() {
    attachedDir_.clear();
    sharedGen_->fetch_add(1u);
    {
        QMutexLocker lk(&pendingMutex_);
        hasPendingField_ = false;
        pendingFieldPath_.clear();
    }
    QMetaObject::invokeMethod(worker_, "detachDirectory", Qt::QueuedConnection);
}

} // namespace coollbm::gui
