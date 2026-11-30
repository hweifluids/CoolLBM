#pragma once

#include "app/Preferences.hpp"
#include "model/RunTransaction.hpp"
#include "model/SimulationModel.hpp"

#include <QElapsedTimer>
#include <QObject>
#include <QProcess>
#include <QString>
#include <QVector>

#include <cstdint>

namespace coollbm::gui {

struct LiveProbeReading {
    QString name;
    double ux = 0.0;
    double uy = 0.0;
    double uz = 0.0;
    double magnitude = 0.0;
};

struct LiveTelemetry {
    std::uint64_t step = 0u;
    std::uint64_t totalSteps = 0u;
    double timeS = 0.0;
    double elapsedS = 0.0;
    double stepsPerSecond = 0.0;
    double mlups = 0.0;
    double bandwidthGbs = 0.0;
    double etaS = -1.0;
    double maxU = 0.0;
    double meanU = 0.0;
    double maxMach = 0.0;
    double residualU = 0.0;
    std::uint64_t activeParticles = 0u;
    int levels = 1;
    QVector<LiveProbeReading> probes;
};

struct SolverProgressInfo {
    QString stage;
    double percent = 0.0;
    std::uint64_t step = 0u;
    std::uint64_t totalSteps = 0u;
    double etaS = -1.0;
};

class SolverController : public QObject {
    Q_OBJECT

public:
    explicit SolverController(QObject* parent = nullptr);
    ~SolverController() override;

    static QString resolveSolverExecutable(const QString& overridePath = QString());
    static QString resolveMpiExecutable(const QString& overridePath = QString());
    static bool querySolverInfo(const QString& exePath, QString& rawInfoOut, QString& error);

    bool isRunning() const;
    bool isPaused() const { return paused_; }
    bool isBatchActive() const { return batchActive_; }
    QString activeResultsDir() const;
    QString activeStagingResultsDir() const;

    bool validateModel(const SimulationModel& model, QString& reportOut, QString& error) const;

    bool startSingleRun(const SimulationModel& model,
                        const QString& workspaceRoot,
                        const AppPreferences& prefs,
                        QString& error);

    bool startParametricBatch(const SimulationModel& baseModel,
                              const QString& workspaceRoot,
                              const AppPreferences& prefs,
                              QString& error);

    bool pause();
    bool resume();
    bool requestSnapshot();
    bool stopAndSave();
    void forceKill();

    static QString patchTomlParameter(const QString& tomlText,
                                      const QString& dottedKey,
                                      const QString& valueLiteral);

signals:
    void runStarted(const QString& runLabel, const QString& stagingResultsDir);
    void stageChanged(const QString& stage, const QString& state);
    void progressUpdated(const SolverProgressInfo& info);
    void telemetryReceived(const LiveTelemetry& sample);
    void eventReceived(const QString& eventName, quint64 step, const QString& detail);
    void pauseStateChanged(bool paused);
    void snapshotReady(const QString& resultsDir);
    void consoleLine(const QString& line, bool isError);
    void runFinished(bool success, int exitCode, const QString& finalResultsDir, const QString& message);

    void batchItemStatusChanged(const QString& itemId, const QString& status, const QString& resultDir);
    void batchFinished(int completedCount, int failedCount);

private slots:
    void onReadyReadStdout();
    void onReadyReadStderr();
    void onProcessFinished(int exitCode, QProcess::ExitStatus exitStatus);
    void onProcessError(QProcess::ProcessError error);

private:
    bool launchPreparedDeck(const coollbm::generic::CoolLBMDeck& deck,
                            const QString& workspaceRoot,
                            const QString& finalResultsDir,
                            const QString& runId,
                            const QString& runLabel,
                            const AppPreferences& prefs,
                            QString& error);
    void processOutputLine(const QString& line, bool isError);
    bool writeControlCommand(const QString& commandFilename);
    void advanceBatchQueue();
    static coollbm::generic::CoolLBMDeck absolutizeDeckPaths(const coollbm::generic::CoolLBMDeck& deck);

    QProcess* process_ = nullptr;
    RunTransaction transaction_;
    QString controlDir_;
    QString currentRunLabel_;
    QString stagingResultsDir_;
    QString finalResultsDir_;
    QByteArray stdoutBuffer_;
    QByteArray stderrBuffer_;
    bool paused_ = false;
    bool stopRequested_ = false;
    bool forceKilled_ = false;
    QElapsedTimer runClock_;

    // Parametric batch state
    bool batchActive_ = false;
    SimulationModel batchBaseModel_;
    QString batchWorkspaceRoot_;
    AppPreferences batchPrefs_;
    QVector<ParametricRunItem> batchQueue_;
    int batchIndex_ = -1;
    int batchCompleted_ = 0;
    int batchFailed_ = 0;
};

} // namespace coollbm::gui
