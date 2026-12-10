#pragma once

#include "app/Preferences.hpp"
#include "runner/SolverController.hpp"
#include "viz/VtkSceneWidget.hpp"

#include <QMutex>
#include <QObject>
#include <QString>
#include <QThread>
#include <QTimer>
#include <QVector>

#include <vtkDataSet.h>
#include <vtkSmartPointer.h>

#include <atomic>
#include <cstdint>
#include <memory>

namespace coollbm::gui {

// Dedicated parallel frontend thread for pull-based in-situ synchronization.
// Keeps the Qt GUI thread and the CUDA solver decoupled:
//  - In FrontendPull mode, periodically sends a lightweight pull request ONLY
//    when the previous pull/parse cycle has finished (natural back-pressure).
//  - Parses VTK / VTKHDF files and computes scalar/vector field ranges off the
//    UI thread, handing ready-to-render vtkDataSet pointers back to MainWindow.
class InSituPullWorker final : public QObject {
    Q_OBJECT

public:
    explicit InSituPullWorker(std::shared_ptr<std::atomic<quint64>> sharedGen,
                              QObject* parent = nullptr);

public slots:
    void configure(int syncModeInt, int intervalMs, int stride);
    void setSolverActive(bool running, bool paused);
    void requestImmediatePull(int strideOverride = -1);
    void onBackendFieldReady(quint64 gen, quint64 step, const QString& filePath);
    void attachDirectory(const QString& resultsDir, int pollIntervalMs);
    void detachDirectory();

signals:
    void pullBackendRequested(int stride);
    void datasetParsedWithGen(quint64 gen,
                              quint64 step,
                              const QString& filePath,
                              vtkSmartPointer<vtkDataSet> dataset,
                              const QVector<LoadedFieldInfo>& fields);
    void parseFailedWithGen(quint64 gen, quint64 step, const QString& error);
    void attachedTelemetryBatchWithGen(quint64 gen, const QVector<LiveTelemetry>& samples);

private slots:
    void onPollTimer();
    void onAttachPollTimer();

private:
    void parseFileOnWorkerThread(quint64 expectedGen, quint64 step, const QString& filePath);
    void pollAttachedCsv(quint64 expectedGen);
    void pollAttachedField(quint64 expectedGen);

    std::shared_ptr<std::atomic<quint64>> sharedGen_;
    QTimer* pollTimer_ = nullptr;
    QTimer* attachTimer_ = nullptr;
    LiveSyncMode syncMode_ = LiveSyncMode::FrontendPull;
    int intervalMs_ = 2000;
    int stride_ = 0;
    bool solverRunning_ = false;
    bool solverPaused_ = false;
    bool pullInFlight_ = false;
    qint64 pullIssuedMs_ = 0;

    // External/HPC running directory attach state
    QString attachedDir_;
    QString attachedCsvPath_;
    QStringList attachedCsvHeaders_;
    qint64 attachedCsvOffset_ = 0;
    QString attachedLastFieldSig_;
    QString attachedPendingFieldSig_;
};

class InSituSyncController final : public QObject {
    Q_OBJECT

public:
    explicit InSituSyncController(QObject* parent = nullptr);
    ~InSituSyncController() override;

    void configure(LiveSyncMode mode, int intervalMs, int stride);
    void setSolverActive(bool running, bool paused);
    void requestImmediatePull(int strideOverride = -1);
    void notifyBackendFieldReady(quint64 step, const QString& filePath);
    void attachDirectory(const QString& resultsDir, int pollIntervalMs = 1500);
    void detachDirectory();
    bool isAttached() const { return !attachedDir_.isEmpty(); }
    QString attachedDirectory() const { return attachedDir_; }
    quint64 currentGeneration() const { return sharedGen_->load(); }

signals:
    void pullBackendRequested(int stride);
    void datasetParsed(quint64 step,
                       const QString& filePath,
                       vtkSmartPointer<vtkDataSet> dataset,
                       const QVector<LoadedFieldInfo>& fields);
    void parseFailed(quint64 step, const QString& error);
    void attachedTelemetryBatch(const QVector<LiveTelemetry>& samples);

private slots:
    void dispatchPendingBackendField();

private:
    std::shared_ptr<std::atomic<quint64>> sharedGen_;
    QThread workerThread_;
    InSituPullWorker* worker_ = nullptr;
    QString attachedDir_;
    bool solverWasRunning_ = false;

    // Coalesces rapid backend field notifications into a single latest-pending slot
    QMutex pendingMutex_;
    bool hasPendingField_ = false;
    bool dispatchScheduled_ = false;
    quint64 pendingFieldStep_ = 0u;
    quint64 pendingFieldGen_ = 0u;
    QString pendingFieldPath_;
};

} // namespace coollbm::gui

Q_DECLARE_METATYPE(vtkSmartPointer<vtkDataSet>)
Q_DECLARE_METATYPE(QVector<coollbm::gui::LoadedFieldInfo>)
Q_DECLARE_METATYPE(QVector<coollbm::gui::LiveTelemetry>)
