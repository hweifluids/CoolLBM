#include "PluginEcosystem.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QDirIterator>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QSet>
#include <QtConcurrent>

namespace coollbm::gui {

namespace {

bool shouldSkipExecutable(const QString& fileName, const QString& canonicalPath, const QString& selfExe) {
    if (!selfExe.isEmpty() && canonicalPath.compare(selfExe, Qt::CaseInsensitive) == 0) {
        return true;
    }
    const QString lower = fileName.toLower();
    if (lower.contains(QStringLiteral("unins")) || lower.contains(QStringLiteral("setup")) ||
        lower.contains(QStringLiteral("vc_redist")) || lower.contains(QStringLiteral("windeployqt")) ||
        lower.contains(QStringLiteral("test")) || lower.contains(QStringLiteral("cmake")) ||
        lower.contains(QStringLiteral("streamcenter")) || lower.contains(QStringLiteral("streamcodex")) ||
        lower.contains(QStringLiteral("ffmpeg")) || lower.contains(QStringLiteral("mpiexec"))) {
        return true;
    }
    return false;
}

bool parseSolverInfoOutput(const QString& exePath, const QString& stdoutText, DiscoveredPlugin& out) {
    const QString trimmed = stdoutText.trimmed();
    if (trimmed.isEmpty()) return false;

    const bool hasCoolLbmMarker = trimmed.contains(QStringLiteral("coollbm_solver_identity=1"), Qt::CaseInsensitive) ||
                                  trimmed.contains(QStringLiteral("\"coollbm_solver_identity\""), Qt::CaseInsensitive);
    const bool hasScpMarker = trimmed.contains(QStringLiteral("streamcenterplus_solver_identity=1"), Qt::CaseInsensitive) ||
                              trimmed.contains(QStringLiteral("\"streamcenterplus_solver_identity\""), Qt::CaseInsensitive);
    if (!hasCoolLbmMarker && !hasScpMarker) {
        return false;
    }

    out = DiscoveredPlugin{};
    out.executablePath = exePath;
    out.rawIdentity = trimmed;
    out.protocol = hasCoolLbmMarker ? QStringLiteral("coollbm") : QStringLiteral("streamcenterplus");
    out.name = QFileInfo(exePath).completeBaseName();

    // Try JSON first
    const int braceStart = trimmed.indexOf('{');
    const int braceEnd = trimmed.lastIndexOf('}');
    if (braceStart >= 0 && braceEnd > braceStart) {
        const QJsonDocument doc = QJsonDocument::fromJson(trimmed.mid(braceStart, braceEnd - braceStart + 1).toUtf8());
        if (doc.isObject()) {
            const QJsonObject obj = doc.object();
            if (obj.contains(QStringLiteral("name"))) out.name = obj.value(QStringLiteral("name")).toString(out.name);
            if (obj.contains(QStringLiteral("solver"))) out.name = obj.value(QStringLiteral("solver")).toString(out.name);
            out.version = obj.value(QStringLiteral("version")).toString();
            out.cudaCapable = obj.value(QStringLiteral("cuda")).toBool(false) || obj.value(QStringLiteral("cuda")).toInt(0) != 0;
            out.mpiCapable = obj.value(QStringLiteral("mpi")).toBool(false) || obj.value(QStringLiteral("mpi")).toInt(0) != 0;
            out.vtkhdfCapable = obj.value(QStringLiteral("vtkhdf")).toBool(false) || obj.value(QStringLiteral("vtkhdf")).toInt(0) != 0;
        }
    }

    // Also parse key=value lines (standard CoolLBM & SCP-SolverSDK format)
    const QStringList lines = trimmed.split('\n');
    for (const QString& line : lines) {
        const int eq = line.indexOf('=');
        if (eq <= 0) continue;
        const QString key = line.left(eq).trimmed().toLower();
        const QString val = line.mid(eq + 1).trimmed();
        if (key == QStringLiteral("name") || key == QStringLiteral("solver") || key == QStringLiteral("module")) {
            if (!val.isEmpty()) out.name = val;
        } else if (key == QStringLiteral("version")) {
            out.version = val;
        } else if (key == QStringLiteral("cuda") || key == QStringLiteral("gpu")) {
            out.cudaCapable = (val == QStringLiteral("1") || val.compare(QStringLiteral("true"), Qt::CaseInsensitive) == 0);
        } else if (key == QStringLiteral("mpi")) {
            out.mpiCapable = (val == QStringLiteral("1") || val.compare(QStringLiteral("true"), Qt::CaseInsensitive) == 0);
        } else if (key == QStringLiteral("vtkhdf")) {
            out.vtkhdfCapable = (val == QStringLiteral("1") || val.compare(QStringLiteral("true"), Qt::CaseInsensitive) == 0);
        }
    }

    out.id = QStringLiteral("%1@%2").arg(out.name, QFileInfo(exePath).fileName());
    out.category = PluginEcosystem::classifyCategory(out.name);
    out.description = PluginEcosystem::describePlugin(out.name);
    return true;
}

} // namespace

PluginEcosystem::PluginEcosystem(QObject* parent)
    : QObject(parent)
    , discoveryWatcher_(new QFutureWatcher<QVector<DiscoveredPlugin>>(this))
    , jobProcess_(new QProcess(this)) {
    connect(discoveryWatcher_, &QFutureWatcher<QVector<DiscoveredPlugin>>::finished, this, [this]() {
        plugins_ = discoveryWatcher_->result();
        emit discoveryFinished(plugins_);
    });
    connect(jobProcess_, &QProcess::readyReadStandardOutput, this, [this]() {
        const QString text = QString::fromUtf8(jobProcess_->readAllStandardOutput());
        for (const QString& line : text.split('\n', Qt::SkipEmptyParts)) {
            emit pluginConsoleLine(activeJobId_, line.trimmed(), false);
        }
    });
    connect(jobProcess_, &QProcess::readyReadStandardError, this, [this]() {
        const QString text = QString::fromUtf8(jobProcess_->readAllStandardError());
        for (const QString& line : text.split('\n', Qt::SkipEmptyParts)) {
            emit pluginConsoleLine(activeJobId_, line.trimmed(), true);
        }
    });
    connect(jobProcess_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
            this, [this](int code, QProcess::ExitStatus status) {
                const bool ok = (status == QProcess::NormalExit && code == 0);
                emit pluginJobFinished(activeJobId_,
                                       ok,
                                       code,
                                       ok ? QStringLiteral("Plugin job completed cleanly.")
                                          : QStringLiteral("Plugin job exited with code %1.").arg(code));
            });
}

PluginEcosystem::~PluginEcosystem() {
    cancelRunningJob();
    if (discoveryWatcher_->isRunning()) {
        discoveryWatcher_->waitForFinished();
    }
}

QString PluginEcosystem::classifyCategory(const QString& pluginName) {
    const QString u = pluginName.toUpper();
    if (u.contains(QStringLiteral("COOLLBM"))) return QStringLiteral("CFD Solver");
    if (u.contains(QStringLiteral("FTLE")) || u.contains(QStringLiteral("FSLE"))) {
        return QStringLiteral("LCS / Flow Maps");
    }
    if (u.contains(QStringLiteral("SPOD")) || u.contains(QStringLiteral("DMD")) ||
        u.contains(QStringLiteral("POD")) || u.contains(QStringLiteral("DFT")) ||
        u.contains(QStringLiteral("TOD")) || u.contains(QStringLiteral("LWHA")) || u == QStringLiteral("MD")) {
        return QStringLiteral("Modal Analysis");
    }
    if (u.contains(QStringLiteral("VORT")) || u.contains(QStringLiteral("LIUTEX"))) {
        return QStringLiteral("Vortex Identification");
    }
    if (u.contains(QStringLiteral("RESAMPLER"))) {
        return QStringLiteral("Resampling & I/O");
    }
    return QStringLiteral("Post-Processing");
}

QString PluginEcosystem::describePlugin(const QString& pluginName) {
    const QString u = pluginName.toUpper();
    if (u.contains(QStringLiteral("COOLLBM"))) return QStringLiteral("GPU-accelerated Lattice Boltzmann CFD engine with IBM, LES, nesting, and particles.");
    if (u.contains(QStringLiteral("RESAMPLER"))) return QStringLiteral("StreamCenter+ multi-format field resampler and VTK/VTKHDF/HDF5 converter.");
    if (u.contains(QStringLiteral("FTLE"))) return QStringLiteral("Finite-Time Lyapunov Exponent Lagrangian Coherent Structure analyzer.");
    if (u.contains(QStringLiteral("FSLE"))) return QStringLiteral("Finite-Size Lyapunov Exponent separation ridge analyzer.");
    if (u.contains(QStringLiteral("TDSPOD"))) return QStringLiteral("Time-domain Spectral Proper Orthogonal Decomposition solver.");
    if (u.contains(QStringLiteral("FDSPOD"))) return QStringLiteral("Frequency-domain Spectral Proper Orthogonal Decomposition solver.");
    if (u.contains(QStringLiteral("DMD"))) return QStringLiteral("Dynamic Mode Decomposition for coherent frequency/growth-rate modes.");
    if (u.contains(QStringLiteral("DFT"))) return QStringLiteral("Discrete Fourier Transform harmonic field analyzer.");
    if (u.contains(QStringLiteral("KPOD"))) return QStringLiteral("Kernel Proper Orthogonal Decomposition nonlinear modal analyzer.");
    if (u.contains(QStringLiteral("MPOD"))) return QStringLiteral("Multiscale Proper Orthogonal Decomposition solver.");
    if (u.contains(QStringLiteral("WAVELETPOD"))) return QStringLiteral("Wavelet-coupled Proper Orthogonal Decomposition solver.");
    if (u.contains(QStringLiteral("VORT"))) return QStringLiteral("Vorticity, Q-criterion, Lambda2, and Delta vortex identification toolkit.");
    if (u.contains(QStringLiteral("LIUTEX"))) return QStringLiteral("Liutex/Rortex rigid-body rotation vector vortex analyzer.");
    if (u.contains(QStringLiteral("LWHA"))) return QStringLiteral("Local Wavelet Harmonic Analysis for intermittent turbulence.");
    if (u.contains(QStringLiteral("TOD"))) return QStringLiteral("Time-Optimal Decomposition analyzer.");
    return QStringLiteral("SCP-SolverSDK / CoolLBM compatible external analysis tool.");
}

QVector<DiscoveredPlugin> PluginEcosystem::discoverSync(const QStringList& searchPaths, int maxCandidates) {
    QVector<DiscoveredPlugin> discovered;
    QSet<QString> visitedFiles;
    const QString selfExe = QFileInfo(QCoreApplication::applicationFilePath()).canonicalFilePath();

    QStringList candidateExes;
    for (const QString& rawRoot : searchPaths) {
        if (rawRoot.trimmed().isEmpty()) continue;
        QDir rootDir(rawRoot);
        if (!rootDir.exists()) continue;

        QDirIterator it(rootDir.absolutePath(),
#ifdef Q_OS_WIN
                        {QStringLiteral("*.exe")},
#endif
                        QDir::Files | QDir::Executable | QDir::Readable,
                        QDirIterator::Subdirectories);
        while (it.hasNext() && candidateExes.size() < maxCandidates) {
            const QString filePath = it.next();
            const QFileInfo fi(filePath);
            // Bound search depth to 3 levels under root
            const QString rel = rootDir.relativeFilePath(filePath);
            if (rel.count('/') > 3) continue;
            const QString canon = fi.canonicalFilePath();
            if (visitedFiles.contains(canon)) continue;
            if (shouldSkipExecutable(fi.fileName(), canon, selfExe)) continue;
            visitedFiles.insert(canon);
            candidateExes.append(canon);
        }
    }

    for (const QString& exe : candidateExes) {
        QProcess probe;
        probe.setProcessChannelMode(QProcess::MergedChannels);
        probe.start(exe, {QStringLiteral("--solver-info")});
        if (!probe.waitForStarted(900)) continue;
        if (!probe.waitForFinished(1800)) {
            probe.kill();
            probe.waitForFinished(300);
            continue;
        }
        const QString output = QString::fromUtf8(probe.readAll());
        DiscoveredPlugin plugin;
        if (parseSolverInfoOutput(exe, output, plugin)) {
            discovered.append(plugin);
        }
    }
    return discovered;
}

void PluginEcosystem::discoverAsync(const QStringList& searchPaths) {
    if (discoveryWatcher_->isRunning()) return;
    emit discoveryStarted();
    discoveryWatcher_->setFuture(QtConcurrent::run([searchPaths]() {
        return PluginEcosystem::discoverSync(searchPaths);
    }));
}

bool PluginEcosystem::isJobRunning() const {
    return jobProcess_ && jobProcess_->state() != QProcess::NotRunning;
}

bool PluginEcosystem::runPluginJob(const PluginJobSpec& job,
                                   const QString& resultsDir,
                                   const QString& latestFieldPath,
                                   const QString& workingDir,
                                   QString& error) {
    if (isJobRunning()) {
        error = QStringLiteral("Another plugin job is already running.");
        return false;
    }
    if (job.executablePath.trimmed().isEmpty() || !QFileInfo::exists(job.executablePath)) {
        error = QStringLiteral("Plugin executable not found: %1").arg(job.executablePath);
        return false;
    }

    QString expanded = job.argumentsTemplate;
    expanded.replace(QStringLiteral("{results_dir}"), resultsDir);
    expanded.replace(QStringLiteral("{latest_field}"), latestFieldPath);
    expanded.replace(QStringLiteral("{work_dir}"), workingDir);

    const QStringList args = QProcess::splitCommand(expanded);
    activeJobId_ = job.id;
    jobProcess_->setWorkingDirectory(workingDir.isEmpty() ? QFileInfo(job.executablePath).absolutePath() : workingDir);
    jobProcess_->setProgram(job.executablePath);
    jobProcess_->setArguments(args);
    emit pluginConsoleLine(activeJobId_,
                           QStringLiteral("[Plugin:%1] \"%2\" %3").arg(job.solverName, job.executablePath, args.join(' ')),
                           false);
    jobProcess_->start();
    if (!jobProcess_->waitForStarted(3000)) {
        error = QStringLiteral("Failed to launch plugin: %1").arg(jobProcess_->errorString());
        return false;
    }
    return true;
}

void PluginEcosystem::cancelRunningJob() {
    if (jobProcess_ && jobProcess_->state() != QProcess::NotRunning) {
        jobProcess_->kill();
        jobProcess_->waitForFinished(2000);
    }
}

} // namespace coollbm::gui
