#pragma once

#include "model/SimulationModel.hpp"

#include <QFutureWatcher>
#include <QObject>
#include <QProcess>
#include <QString>
#include <QStringList>
#include <QVector>

namespace coollbm::gui {

struct DiscoveredPlugin {
    QString id;
    QString name;
    QString version;
    QString protocol; // "coollbm" or "streamcenterplus"
    QString category; // "CFD Solver", "Modal Analysis", "LCS / Flow Maps", "Vortex ID", "Resampling / IO", "Utility"
    QString executablePath;
    bool cudaCapable = false;
    bool mpiCapable = false;
    bool vtkhdfCapable = false;
    QString description;
    QString rawIdentity;
};

class PluginEcosystem : public QObject {
    Q_OBJECT

public:
    explicit PluginEcosystem(QObject* parent = nullptr);
    ~PluginEcosystem() override;

    static QVector<DiscoveredPlugin> discoverSync(const QStringList& searchPaths, int maxCandidates = 96);
    void discoverAsync(const QStringList& searchPaths);

    const QVector<DiscoveredPlugin>& plugins() const { return plugins_; }
    bool isJobRunning() const;

    bool runPluginJob(const PluginJobSpec& job,
                      const QString& resultsDir,
                      const QString& latestFieldPath,
                      const QString& workingDir,
                      QString& error);
    void cancelRunningJob();

    static QString classifyCategory(const QString& pluginName);
    static QString describePlugin(const QString& pluginName);

signals:
    void discoveryStarted();
    void discoveryFinished(const QVector<DiscoveredPlugin>& plugins);
    void pluginConsoleLine(const QString& jobId, const QString& line, bool isError);
    void pluginJobFinished(const QString& jobId, bool success, int exitCode, const QString& message);

private:
    QFutureWatcher<QVector<DiscoveredPlugin>>* discoveryWatcher_ = nullptr;
    QVector<DiscoveredPlugin> plugins_;
    QProcess* jobProcess_ = nullptr;
    QString activeJobId_;
};

} // namespace coollbm::gui
