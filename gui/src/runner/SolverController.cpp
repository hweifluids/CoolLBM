#include "SolverController.hpp"

#include "app/CrashAndLog.hpp"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QSaveFile>
#include <QStandardPaths>
#include <QTextStream>

#include <filesystem>

namespace coollbm::gui {

namespace {

QString sanitizeRunId(const QString& text) {
    QString out = text;
    out.replace(QRegularExpression(QStringLiteral("[^A-Za-z0-9_.-]+")), QStringLiteral("_"));
    if (out.isEmpty()) out = QStringLiteral("run");
    return out.left(48);
}

std::string resolveRelativePathString(const std::string& rawPath, const std::filesystem::path& baseDir) {
    if (rawPath.empty()) return rawPath;
    std::filesystem::path p(rawPath);
    if (p.is_absolute() || baseDir.empty()) return p.generic_string();
    std::filesystem::path joined = baseDir / p;
    std::error_code ec;
    if (std::filesystem::exists(joined, ec)) {
        return std::filesystem::weakly_canonical(joined, ec).generic_string();
    }
    return joined.lexically_normal().generic_string();
}

} // namespace

SolverController::SolverController(QObject* parent)
    : QObject(parent)
    , process_(new QProcess(this)) {
    connect(process_, &QProcess::readyReadStandardOutput, this, &SolverController::onReadyReadStdout);
    connect(process_, &QProcess::readyReadStandardError, this, &SolverController::onReadyReadStderr);
    connect(process_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
            this, &SolverController::onProcessFinished);
    connect(process_, &QProcess::errorOccurred, this, &SolverController::onProcessError);
}

SolverController::~SolverController() {
    forceKill();
}

QString SolverController::resolveSolverExecutable(const QString& overridePath) {
    const QString selfExe = QFileInfo(QCoreApplication::applicationFilePath()).canonicalFilePath();
    auto isValidSolver = [&selfExe](const QString& candidate) -> bool {
        if (candidate.trimmed().isEmpty()) return false;
        QFileInfo fi(candidate);
        if (!fi.exists() || !fi.isFile()) return false;
        if (!selfExe.isEmpty() && fi.canonicalFilePath().compare(selfExe, Qt::CaseInsensitive) == 0) {
            return false;
        }
        return true;
    };

    if (isValidSolver(overridePath)) {
        return QFileInfo(overridePath).absoluteFilePath();
    }

    const QString appDir = QCoreApplication::applicationDirPath();
    const QString exeName =
#ifdef Q_OS_WIN
        QStringLiteral("CoolLBM.exe");
#else
        QStringLiteral("CoolLBM");
#endif

    QStringList candidates = {
        QDir(appDir).filePath(QStringLiteral("../../bin/") + exeName),
        QDir(appDir).filePath(QStringLiteral("../bin/") + exeName),
        QDir(appDir).filePath(QStringLiteral("../../build/bin/") + exeName),
        QDir(appDir).filePath(QStringLiteral("../../../bin/") + exeName)
    };
#ifdef COOLLBM_REPO_ROOT_STR
    const QString repoRoot = QString::fromUtf8(COOLLBM_REPO_ROOT_STR);
    candidates.append(QDir(repoRoot).filePath(QStringLiteral("bin/") + exeName));
    candidates.append(QDir(repoRoot).filePath(QStringLiteral("build/bin/") + exeName));
#endif
    for (const QString& c : candidates) {
        if (isValidSolver(c)) {
            return QFileInfo(c).canonicalFilePath();
        }
    }

    const QString inPath = QStandardPaths::findExecutable(QStringLiteral("CoolLBM"));
    if (isValidSolver(inPath)) {
        return inPath;
    }
    return {};
}

QString SolverController::resolveMpiExecutable(const QString& overridePath) {
    if (!overridePath.trimmed().isEmpty() && QFileInfo::exists(overridePath)) {
        return overridePath;
    }
    for (const QString& name : {QStringLiteral("mpiexec"), QStringLiteral("mpirun")}) {
        const QString found = QStandardPaths::findExecutable(name);
        if (!found.isEmpty()) return found;
    }
#ifdef Q_OS_WIN
    const QString msMpi = QStringLiteral("C:/Program Files/Microsoft MPI/Bin/mpiexec.exe");
    if (QFileInfo::exists(msMpi)) return msMpi;
#endif
    return {};
}

bool SolverController::querySolverInfo(const QString& exePath, QString& rawInfoOut, QString& error) {
    if (exePath.trimmed().isEmpty() || !QFileInfo::exists(exePath)) {
        error = QStringLiteral("CoolLBM solver executable not found.");
        return false;
    }
    QProcess proc;
    proc.start(exePath, {QStringLiteral("--solver-info")});
    if (!proc.waitForStarted(2000)) {
        error = QStringLiteral("Failed to start solver executable for --solver-info.");
        return false;
    }
    if (!proc.waitForFinished(3000)) {
        proc.kill();
        error = QStringLiteral("Timed out waiting for --solver-info response.");
        return false;
    }
    rawInfoOut = QString::fromUtf8(proc.readAllStandardOutput()).trimmed();
    if (proc.exitCode() != 0 || rawInfoOut.isEmpty()) {
        error = QStringLiteral("Solver returned exit code %1.").arg(proc.exitCode());
        return false;
    }
    return true;
}

bool SolverController::isRunning() const {
    return process_ && process_->state() != QProcess::NotRunning;
}

QString SolverController::activeResultsDir() const {
    return finalResultsDir_;
}

QString SolverController::activeStagingResultsDir() const {
    return stagingResultsDir_;
}

bool SolverController::validateModel(const SimulationModel& model, QString& reportOut, QString& error) const {
    const SimulationDiagnostics diag = model.computeDiagnostics();
    if (!diag.valid) {
        error = diag.errorMessage;
        return false;
    }

    QStringList lines;
    lines << QStringLiteral("Case: %1").arg(QString::fromStdString(model.deck.case_name));
    lines << QStringLiteral("Grid: %1 x %2 x %3 (%4 base cells, %5 total nested cells)")
                 .arg(diag.grid[0])
                 .arg(diag.grid[1])
                 .arg(diag.grid[2])
                 .arg(static_cast<qulonglong>(diag.baseCells))
                 .arg(static_cast<qulonglong>(diag.totalNestedCells));
    lines << QStringLiteral("Resolution: dx=%1, dt=%2, steps=%3")
                 .arg(diag.dx, 0, 'g', 6)
                 .arg(diag.dt, 0, 'g', 6)
                 .arg(static_cast<qulonglong>(diag.steps));
    lines << QStringLiteral("Dimensionless: tau=%1, Ma=%2, Re=%3")
                 .arg(diag.tau, 0, 'f', 5)
                 .arg(diag.mach, 0, 'f', 4)
                 .arg(diag.reynolds, 0, 'g', 5);
    lines << QStringLiteral("Hardware estimate: ~%1 MiB VRAM/GPU across %2 GPU rank(s)")
                 .arg(diag.estimatedVramMiBPerGpu, 0, 'f', 1)
                 .arg(diag.totalGpus);
    if (!diag.warnings.isEmpty()) {
        lines << QStringLiteral("Warnings:");
        for (const QString& w : diag.warnings) {
            lines << QStringLiteral("  - %1").arg(w);
        }
    } else {
        lines << QStringLiteral("Validation status: PASSED (no warnings).");
    }
    reportOut = lines.join('\n');
    return true;
}

coollbm::generic::CoolLBMDeck SolverController::absolutizeDeckPaths(const coollbm::generic::CoolLBMDeck& deck) {
    coollbm::generic::CoolLBMDeck copy = deck;
    const std::filesystem::path base = deck.base_dir;
    for (auto& face : copy.faces) {
        if (!face.profile_file.empty()) {
            face.profile_file = resolveRelativePathString(face.profile_file, base);
        }
    }
    if (!copy.initial_profile_file.empty()) {
        copy.initial_profile_file = resolveRelativePathString(copy.initial_profile_file, base);
    }
    for (auto& geom : copy.geometries) {
        if (geom.kind == coollbm::generic::GeometryKind::Stl && !geom.file.empty()) {
            geom.file = resolveRelativePathString(geom.file, base);
        }
    }
    if (!copy.particles.particle_file.empty()) {
        copy.particles.particle_file = resolveRelativePathString(copy.particles.particle_file.generic_string(), base);
    }
    return copy;
}

bool SolverController::launchPreparedDeck(const coollbm::generic::CoolLBMDeck& deck,
                                          const QString& workspaceRoot,
                                          const QString& finalResultsDir,
                                          const QString& runId,
                                          const QString& runLabel,
                                          const AppPreferences& prefs,
                                          QString& error) {
    if (isRunning()) {
        error = QStringLiteral("A simulation run is already active.");
        return false;
    }

    const QString solverExe = resolveSolverExecutable(prefs.solverExecutableOverride);
    if (solverExe.isEmpty()) {
        error = QStringLiteral("CoolLBM solver executable was not found. Configure its path in Preferences.");
        return false;
    }

    coollbm::generic::CoolLBMDeck resolvedDeck = absolutizeDeckPaths(deck);
    std::string deckErr;
    if (!coollbm::generic::resolve_coollbm_deck(resolvedDeck, deckErr)) {
        error = QString::fromStdString(deckErr);
        return false;
    }

    if (!transaction_.begin(workspaceRoot, finalResultsDir, runId, error)) {
        return false;
    }

    stagingResultsDir_ = QDir(transaction_.stagingDir()).filePath(QStringLiteral("results"));
    finalResultsDir_ = finalResultsDir;
    controlDir_ = QDir(transaction_.stagingDir()).filePath(QStringLiteral(".control"));
    QDir().mkpath(stagingResultsDir_);
    QDir().mkpath(controlDir_);

    resolvedDeck.output_dir = stagingResultsDir_.toStdString();
    const QString frozenDeckPath = QDir(transaction_.stagingDir()).filePath(QStringLiteral("frozen_case.coollbm"));
    std::string writeErr;
    if (!coollbm::generic::write_coollbm_deck_toml(resolvedDeck, frozenDeckPath.toStdString(), writeErr)) {
        transaction_.rollback();
        error = QString::fromStdString(writeErr);
        return false;
    }

    QStringList solverArgs = {
        frozenDeckPath,
        QStringLiteral("--progress=json"),
        QStringLiteral("--telemetry"),
        QStringLiteral("--telemetry-interval"),
        QString::number(qBound(100, prefs.telemetryIntervalMs, 10000)),
        QStringLiteral("--control-dir"),
        controlDir_
    };

    const int ranks = static_cast<int>(resolvedDeck.gpu_split[0] * resolvedDeck.gpu_split[1] * resolvedDeck.gpu_split[2]);
    QString program = solverExe;
    QStringList args = solverArgs;
    if (ranks > 1) {
        const QString mpiExe = resolveMpiExecutable(prefs.mpiExecPath);
        if (!mpiExe.isEmpty()) {
            program = mpiExe;
            args.clear();
            args << QStringLiteral("-n") << QString::number(ranks) << solverExe;
            args.append(solverArgs);
        } else {
            emit consoleLine(QStringLiteral("[Warning] Multi-GPU split (%1 ranks) requested, but mpiexec was not found; running single-rank.").arg(ranks), true);
        }
    }

    stdoutBuffer_.clear();
    stderrBuffer_.clear();
    paused_ = false;
    stopRequested_ = false;
    forceKilled_ = false;
    currentRunLabel_ = runLabel;

    process_->setWorkingDirectory(transaction_.stagingDir());
    process_->setProgram(program);
    process_->setArguments(args);

    emit consoleLine(QStringLiteral("[CoolLBM] Launching: \"%1\" %2").arg(program, args.join(' ')), false);
    emit stageChanged(QStringLiteral("Preprocess"), QStringLiteral("running"));
    runClock_.restart();
    process_->start();
    if (!process_->waitForStarted(5000)) {
        const QString errStr = process_->errorString();
        transaction_.rollback();
        error = QStringLiteral("Failed to start CoolLBM process: %1").arg(errStr);
        return false;
    }

    CrashAndLog::recordPerfEvent(QStringLiteral("solver"), QStringLiteral("started"), 0.0, QStringLiteral("run=%1").arg(runId));
    emit runStarted(runLabel, stagingResultsDir_);
    return true;
}

bool SolverController::startSingleRun(const SimulationModel& model,
                                      const QString& workspaceRoot,
                                      const AppPreferences& prefs,
                                      QString& error) {
    batchActive_ = false;
    batchQueue_.clear();
    const QString runId = sanitizeRunId(QString::fromStdString(model.deck.case_name)) +
                          QStringLiteral("_") +
                          QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyyMMdd_HHmmss"));
    const QString finalDir = QDir(workspaceRoot).filePath(QStringLiteral("results"));
    return launchPreparedDeck(model.deck,
                              workspaceRoot,
                              finalDir,
                              runId,
                              QString::fromStdString(model.deck.case_name),
                              prefs,
                              error);
}

QString SolverController::patchTomlParameter(const QString& tomlText,
                                             const QString& dottedKey,
                                             const QString& valueLiteral) {
    const int lastDot = dottedKey.lastIndexOf('.');
    const QString targetSection = (lastDot > 0) ? dottedKey.left(lastDot).trimmed() : QString();
    const QString targetKey = (lastDot >= 0) ? dottedKey.mid(lastDot + 1).trimmed() : dottedKey.trimmed();
    if (targetKey.isEmpty()) return tomlText;

    QStringList lines = tomlText.split('\n');
    QString currentSection;
    bool replaced = false;
    int targetSectionInsertLine = -1;

    for (int i = 0; i < lines.size(); ++i) {
        const QString trimmed = lines[i].trimmed();
        if (trimmed.startsWith('[') && !trimmed.startsWith(QStringLiteral("[[")) && trimmed.endsWith(']')) {
            currentSection = trimmed.mid(1, trimmed.size() - 2).trimmed();
            if (currentSection == targetSection) {
                targetSectionInsertLine = i + 1;
            }
            continue;
        }
        if (currentSection == targetSection) {
            const int eq = trimmed.indexOf('=');
            if (eq > 0) {
                const QString k = trimmed.left(eq).trimmed();
                if (k == targetKey) {
                    lines[i] = QStringLiteral("%1 = %2").arg(targetKey, valueLiteral.trimmed());
                    replaced = true;
                    break;
                }
            }
        }
    }

    if (!replaced) {
        if (targetSectionInsertLine >= 0) {
            lines.insert(targetSectionInsertLine, QStringLiteral("%1 = %2").arg(targetKey, valueLiteral.trimmed()));
        } else if (!targetSection.isEmpty()) {
            lines.append(QStringLiteral("\n[%1]\n%2 = %3").arg(targetSection, targetKey, valueLiteral.trimmed()));
        } else {
            lines.prepend(QStringLiteral("%1 = %2").arg(targetKey, valueLiteral.trimmed()));
        }
    }
    return lines.join('\n');
}

bool SolverController::startParametricBatch(const SimulationModel& baseModel,
                                            const QString& workspaceRoot,
                                            const AppPreferences& prefs,
                                            QString& error) {
    if (isRunning()) {
        error = QStringLiteral("A simulation run is already active.");
        return false;
    }
    batchQueue_.clear();
    for (const auto& item : baseModel.batchCases) {
        if (item.enabled) batchQueue_.append(item);
    }
    if (batchQueue_.isEmpty()) {
        error = QStringLiteral("No enabled parametric cases in the batch queue.");
        return false;
    }
    batchActive_ = true;
    batchBaseModel_ = baseModel;
    batchWorkspaceRoot_ = workspaceRoot;
    batchPrefs_ = prefs;
    batchIndex_ = -1;
    batchCompleted_ = 0;
    batchFailed_ = 0;
    advanceBatchQueue();
    return true;
}

void SolverController::advanceBatchQueue() {
    ++batchIndex_;
    if (batchIndex_ >= batchQueue_.size()) {
        batchActive_ = false;
        emit batchFinished(batchCompleted_, batchFailed_);
        return;
    }

    const ParametricRunItem& item = batchQueue_[batchIndex_];
    emit batchItemStatusChanged(item.id, QStringLiteral("Running"), QString());

    const QString baseToml = QString::fromStdString(coollbm::generic::format_coollbm_deck_toml(batchBaseModel_.deck));
    const QString patchedToml = patchTomlParameter(baseToml, item.parameterKey, item.parameterValue);

    coollbm::generic::CoolLBMDeck patchedDeck;
    std::string parseErr;
    if (!coollbm::generic::parse_coollbm_deck_text(
            patchedToml.toStdString(), batchBaseModel_.deck.base_dir, patchedDeck, parseErr)) {
        ++batchFailed_;
        emit consoleLine(QStringLiteral("[Batch] Case '%1' invalid parameter patch: %2")
                             .arg(item.name, QString::fromStdString(parseErr)),
                         true);
        emit batchItemStatusChanged(item.id, QStringLiteral("Failed"), QString());
        advanceBatchQueue();
        return;
    }

    const QString runId = QStringLiteral("batch_") + sanitizeRunId(item.id);
    const QString finalDir = QDir(batchWorkspaceRoot_).filePath(QStringLiteral("batch/") + sanitizeRunId(item.id));
    QString launchErr;
    if (!launchPreparedDeck(patchedDeck, batchWorkspaceRoot_, finalDir, runId, item.name, batchPrefs_, launchErr)) {
        ++batchFailed_;
        emit consoleLine(QStringLiteral("[Batch] Failed to launch '%1': %2").arg(item.name, launchErr), true);
        emit batchItemStatusChanged(item.id, QStringLiteral("Failed"), QString());
        advanceBatchQueue();
    }
}

bool SolverController::writeControlCommand(const QString& commandFilename) {
    if (!isRunning() || controlDir_.isEmpty()) return false;
    QDir().mkpath(controlDir_);
    QSaveFile file(QDir(controlDir_).filePath(commandFilename));
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) return false;
    file.write("1\n");
    return file.commit();
}

bool SolverController::pause() {
    if (!isRunning() || paused_) return false;
    QFile::remove(QDir(controlDir_).filePath(QStringLiteral("resume")));
    if (!writeControlCommand(QStringLiteral("pause"))) return false;
    emit consoleLine(QStringLiteral("[Control] Pause requested (waiting for current step barrier)..."), false);
    return true;
}

bool SolverController::resume() {
    if (!isRunning()) return false;
    QFile::remove(QDir(controlDir_).filePath(QStringLiteral("pause")));
    if (!writeControlCommand(QStringLiteral("resume"))) return false;
    emit consoleLine(QStringLiteral("[Control] Resume signal sent."), false);
    return true;
}

bool SolverController::requestSnapshot() {
    if (!isRunning()) return false;
    if (!writeControlCommand(QStringLiteral("snapshot"))) return false;
    emit consoleLine(QStringLiteral("[Control] On-demand snapshot requested."), false);
    return true;
}

bool SolverController::stopAndSave() {
    if (!isRunning()) return false;
    stopRequested_ = true;
    QFile::remove(QDir(controlDir_).filePath(QStringLiteral("pause")));
    writeControlCommand(QStringLiteral("resume"));
    if (!writeControlCommand(QStringLiteral("stop_save"))) return false;
    emit consoleLine(QStringLiteral("[Control] Cooperative stop-and-save requested."), false);
    return true;
}

void SolverController::forceKill() {
    if (!process_ || process_->state() == QProcess::NotRunning) return;
    forceKilled_ = true;
    batchActive_ = false;
    process_->kill();
    process_->waitForFinished(3000);
    if (transaction_.active()) {
        transaction_.rollback();
    }
}

void SolverController::onReadyReadStdout() {
    stdoutBuffer_.append(process_->readAllStandardOutput());
    int idx = -1;
    while ((idx = stdoutBuffer_.indexOf('\n')) != -1) {
        QByteArray rawLine = stdoutBuffer_.left(idx);
        stdoutBuffer_.remove(0, idx + 1);
        if (rawLine.endsWith('\r')) rawLine.chop(1);
        processOutputLine(QString::fromUtf8(rawLine), false);
    }
}

void SolverController::onReadyReadStderr() {
    stderrBuffer_.append(process_->readAllStandardError());
    int idx = -1;
    while ((idx = stderrBuffer_.indexOf('\n')) != -1) {
        QByteArray rawLine = stderrBuffer_.left(idx);
        stderrBuffer_.remove(0, idx + 1);
        if (rawLine.endsWith('\r')) rawLine.chop(1);
        processOutputLine(QString::fromUtf8(rawLine), true);
    }
}

void SolverController::processOutputLine(const QString& line, bool isError) {
    static const QString kTelemetryPrefix = QStringLiteral("[[COOLLBM_TELEMETRY]]");
    static const QString kProgressPrefix = QStringLiteral("[[COOLLBM_PROGRESS]]");
    static const QString kEventPrefix = QStringLiteral("[[COOLLBM_EVENT]]");
    static const QString kStagePrefix = QStringLiteral("[Stage]");

    if (line.startsWith(kTelemetryPrefix)) {
        const QByteArray payload = line.mid(kTelemetryPrefix.size()).trimmed().toUtf8();
        const QJsonDocument doc = QJsonDocument::fromJson(payload);
        if (doc.isObject()) {
            const QJsonObject obj = doc.object();
            LiveTelemetry t;
            t.step = static_cast<std::uint64_t>(obj.value(QStringLiteral("step")).toDouble(0.0));
            t.totalSteps = static_cast<std::uint64_t>(obj.value(QStringLiteral("total_steps")).toDouble(0.0));
            t.timeS = obj.value(QStringLiteral("time_s")).toDouble(0.0);
            t.elapsedS = obj.value(QStringLiteral("elapsed_s")).toDouble(0.0);
            t.stepsPerSecond = obj.contains(QStringLiteral("steps_per_second"))
                ? obj.value(QStringLiteral("steps_per_second")).toDouble(0.0)
                : obj.value(QStringLiteral("steps_per_s")).toDouble(0.0);
            t.mlups = obj.value(QStringLiteral("mlups")).toDouble(0.0);
            t.bandwidthGbs = obj.value(QStringLiteral("bandwidth_gbs")).toDouble(0.0);
            t.etaS = obj.value(QStringLiteral("eta_s")).toDouble(-1.0);
            t.maxU = obj.value(QStringLiteral("max_u")).toDouble(0.0);
            t.meanU = obj.value(QStringLiteral("mean_u")).toDouble(0.0);
            t.maxMach = obj.value(QStringLiteral("max_mach")).toDouble(0.0);
            t.residualU = obj.value(QStringLiteral("residual_u")).toDouble(0.0);
            t.activeParticles = static_cast<std::uint64_t>(obj.value(QStringLiteral("active_particles")).toDouble(0.0));
            t.levels = obj.value(QStringLiteral("levels")).toInt(1);
            const QJsonArray probes = obj.value(QStringLiteral("probes")).toArray();
            for (const QJsonValue& pv : probes) {
                const QJsonObject po = pv.toObject();
                LiveProbeReading r;
                r.name = po.value(QStringLiteral("name")).toString();
                r.ux = po.value(QStringLiteral("ux")).toDouble(0.0);
                r.uy = po.value(QStringLiteral("uy")).toDouble(0.0);
                r.uz = po.value(QStringLiteral("uz")).toDouble(0.0);
                r.magnitude = po.value(QStringLiteral("mag")).toDouble(0.0);
                t.probes.append(r);
            }
            emit telemetryReceived(t);

            SolverProgressInfo prog;
            prog.stage = QStringLiteral("Solve");
            prog.step = t.step;
            prog.totalSteps = t.totalSteps;
            prog.percent = (t.totalSteps > 0u)
                ? qBound(0.0, 100.0 * static_cast<double>(t.step) / static_cast<double>(t.totalSteps), 100.0)
                : 0.0;
            prog.etaS = t.etaS;
            emit progressUpdated(prog);
        }
        return;
    }

    if (line.startsWith(kProgressPrefix)) {
        const QByteArray payload = line.mid(kProgressPrefix.size()).trimmed().toUtf8();
        const QJsonDocument doc = QJsonDocument::fromJson(payload);
        if (doc.isObject()) {
            const QJsonObject obj = doc.object();
            SolverProgressInfo prog;
            prog.stage = obj.value(QStringLiteral("stage")).toString(QStringLiteral("Solve"));
            prog.percent = obj.value(QStringLiteral("percent")).toDouble(0.0);
            prog.step = static_cast<std::uint64_t>(obj.value(QStringLiteral("step")).toDouble(0.0));
            prog.totalSteps = static_cast<std::uint64_t>(obj.value(QStringLiteral("total_steps")).toDouble(0.0));
            prog.etaS = obj.value(QStringLiteral("eta_s")).toDouble(-1.0);
            emit progressUpdated(prog);
        }
        return;
    }

    if (line.startsWith(kEventPrefix)) {
        const QByteArray payload = line.mid(kEventPrefix.size()).trimmed().toUtf8();
        const QJsonDocument doc = QJsonDocument::fromJson(payload);
        if (doc.isObject()) {
            const QJsonObject obj = doc.object();
            const QString ev = obj.value(QStringLiteral("event")).toString();
            const quint64 step = static_cast<quint64>(obj.value(QStringLiteral("step")).toDouble(0.0));
            const QString detail = obj.value(QStringLiteral("detail")).toString();
            if (ev == QStringLiteral("paused")) {
                paused_ = true;
                emit pauseStateChanged(true);
            } else if (ev == QStringLiteral("resumed")) {
                paused_ = false;
                emit pauseStateChanged(false);
            } else if (ev == QStringLiteral("snapshot_written")) {
                emit snapshotReady(stagingResultsDir_);
            }
            emit eventReceived(ev, step, detail);
            emit consoleLine(QStringLiteral("[Event] %1 (step %2)%3")
                                 .arg(ev)
                                 .arg(step)
                                 .arg(detail.isEmpty() ? QString() : QStringLiteral(" - ") + detail),
                             false);
        }
        return;
    }

    if (line.startsWith(kStagePrefix)) {
        const QString rest = line.mid(kStagePrefix.size()).trimmed();
        const int colon = rest.indexOf(':');
        if (colon > 0) {
            const QString stage = rest.left(colon).trimmed();
            const QString state = rest.mid(colon + 1).trimmed().toLower();
            emit stageChanged(stage, state);
        }
    }

    if (!line.trimmed().isEmpty()) {
        emit consoleLine(line, isError);
    }
}

void SolverController::onProcessFinished(int exitCode, QProcess::ExitStatus exitStatus) {
    if (!stdoutBuffer_.isEmpty()) {
        processOutputLine(QString::fromUtf8(stdoutBuffer_), false);
        stdoutBuffer_.clear();
    }
    if (!stderrBuffer_.isEmpty()) {
        processOutputLine(QString::fromUtf8(stderrBuffer_), true);
        stderrBuffer_.clear();
    }

    paused_ = false;
    emit pauseStateChanged(false);

    const bool ok = !forceKilled_ && exitStatus == QProcess::NormalExit && exitCode == 0;
    QString finalDirOut;
    QString message;

    if (ok && transaction_.active()) {
        emit stageChanged(QStringLiteral("Commit"), QStringLiteral("running"));
        QString pubErr;
        if (transaction_.publishAndCommit(pubErr)) {
            finalDirOut = QDir(finalResultsDir_).filePath(QStringLiteral("results"));
            if (!QDir(finalDirOut).exists()) {
                finalDirOut = finalResultsDir_;
            }
            emit stageChanged(QStringLiteral("Commit"), QStringLiteral("done"));
            message = stopRequested_
                ? QStringLiteral("Simulation stopped cleanly and results committed.")
                : QStringLiteral("Simulation completed in %1 s and results committed.")
                      .arg(runClock_.elapsed() / 1000.0, 0, 'f', 2);
        } else {
            emit stageChanged(QStringLiteral("Commit"), QStringLiteral("failed"));
            message = QStringLiteral("Solver finished, but result commit failed: %1").arg(pubErr);
        }
    } else {
        if (transaction_.active()) {
            transaction_.rollback();
        }
        message = forceKilled_
            ? QStringLiteral("Simulation terminated by user.")
            : QStringLiteral("Solver exited with code %1.").arg(exitCode);
    }

    CrashAndLog::recordPerfEvent(QStringLiteral("solver"),
                                 QStringLiteral("finished"),
                                 static_cast<double>(runClock_.elapsed()),
                                 QStringLiteral("ok=%1 exit=%2").arg(ok ? 1 : 0).arg(exitCode));

    emit runFinished(ok && !finalDirOut.isEmpty(), exitCode, finalDirOut, message);

    if (batchActive_ && batchIndex_ >= 0 && batchIndex_ < batchQueue_.size()) {
        const QString itemId = batchQueue_[batchIndex_].id;
        if (ok && !finalDirOut.isEmpty()) {
            ++batchCompleted_;
            emit batchItemStatusChanged(itemId, QStringLiteral("Completed"), finalDirOut);
        } else {
            ++batchFailed_;
            emit batchItemStatusChanged(itemId, QStringLiteral("Failed"), QString());
        }
        advanceBatchQueue();
    }
}

void SolverController::onProcessError(QProcess::ProcessError error) {
    if (error == QProcess::FailedToStart) {
        emit consoleLine(QStringLiteral("[Error] Process failed to start: %1").arg(process_->errorString()), true);
    }
}

} // namespace coollbm::gui
