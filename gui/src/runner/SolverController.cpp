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
        proc.waitForFinished(2000);
        error = QStringLiteral("Timed out waiting for --solver-info response.");
        return false;
    }
    rawInfoOut = QString::fromUtf8(proc.readAllStandardOutput()).trimmed();
    if (proc.exitStatus() != QProcess::NormalExit || proc.exitCode() != 0 || rawInfoOut.isEmpty()) {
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
                                          QString& error,
                                          const QString& resumeCheckpointPath,
                                          const QString& existingResultsDir) {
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

    // When continuing from a checkpoint, seed staging results with prior monitor history
    // and existing field frames so the committed result folder forms one continuous run.
    if (!resumeCheckpointPath.isEmpty() && !existingResultsDir.isEmpty() && QDir(existingResultsDir).exists()) {
        auto copySubdir = [&](const QString& sub) {
            const QDir srcDir(QDir(existingResultsDir).filePath(sub));
            if (!srcDir.exists()) return;
            const QString dstSub = QDir(stagingResultsDir_).filePath(sub);
            QDir().mkpath(dstSub);
            const auto entries = srcDir.entryInfoList(QDir::Files | QDir::NoDotAndDotDot);
            for (const QFileInfo& fi : entries) {
                QFile::copy(fi.absoluteFilePath(), QDir(dstSub).filePath(fi.fileName()));
            }
        };
        copySubdir(QStringLiteral("monitors"));
        copySubdir(QStringLiteral("vtk"));
        copySubdir(QStringLiteral("vtkhdf"));
        copySubdir(QStringLiteral("probes"));
    }

    resolvedDeck.output_dir = stagingResultsDir_.toStdString();
    const QString frozenDeckPath = QDir(transaction_.stagingDir()).filePath(QStringLiteral("frozen_case.coollbm"));
    std::string writeErr;
    if (!coollbm::generic::write_coollbm_deck_toml(resolvedDeck, frozenDeckPath.toStdString(), writeErr)) {
        transaction_.rollback();
        error = QString::fromStdString(writeErr);
        return false;
    }

    const QString saveCheckpointPath = QDir(stagingResultsDir_).filePath(QStringLiteral("checkpoints/latest.clbmchk"));
    QStringList solverArgs = {
        frozenDeckPath,
        QStringLiteral("--progress=json"),
        QStringLiteral("--telemetry"),
        QStringLiteral("--telemetry-interval"),
        QString::number(qBound(100, prefs.telemetryIntervalMs, 10000)),
        QStringLiteral("--control-dir"),
        controlDir_,
        QStringLiteral("--save-checkpoint"),
        saveCheckpointPath
    };
    if (!resumeCheckpointPath.isEmpty()) {
        solverArgs << QStringLiteral("--resume") << resumeCheckpointPath;
    }
    if (prefs.liveSceneUpdates && prefs.liveSyncMode == LiveSyncMode::BackendStream && prefs.liveSceneIntervalMs > 0) {
        solverArgs << QStringLiteral("--live-field-interval")
                   << QString::number(qBound(250, prefs.liveSceneIntervalMs, 30000));
    } else {
        solverArgs << QStringLiteral("--live-field-interval") << QStringLiteral("0");
    }
    if (prefs.liveSceneStride > 0) {
        solverArgs << QStringLiteral("--live-field-stride")
                   << QString::number(qBound(1, prefs.liveSceneStride, 8));
    }

    const int ranks = static_cast<int>(resolvedDeck.gpu_split[0] * resolvedDeck.gpu_split[1] * resolvedDeck.gpu_split[2]);
    QString program = solverExe;
    QStringList args = solverArgs;
    if (ranks > 1) {
        QString infoRaw, infoErr;
        const bool solverHasMpi = querySolverInfo(solverExe, infoRaw, infoErr) &&
                                  infoRaw.contains(QStringLiteral("mpi=1"), Qt::CaseInsensitive);
        if (solverHasMpi) {
            const QString mpiExe = resolveMpiExecutable(prefs.mpiExecPath);
            if (!mpiExe.isEmpty()) {
                program = mpiExe;
                args.clear();
                args << QStringLiteral("-n") << QString::number(ranks) << solverExe;
                args.append(solverArgs);
            } else {
                emit consoleLine(QStringLiteral("[CoolLBM] Multi-GPU split (%1 GPUs) requested; mpiexec not found — launching single-process P2P multi-GPU.").arg(ranks), false);
            }
        } else {
            emit consoleLine(QStringLiteral("[CoolLBM] Multi-GPU split (%1 GPUs) launching in single-process P2P multi-GPU mode.").arg(ranks), false);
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
                                      QString& error,
                                      const QString& resumeCheckpointPath,
                                      const QString& existingResultsDir) {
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
                              error,
                              resumeCheckpointPath,
                              existingResultsDir);
}

bool SolverController::runGridPreview(const SimulationModel& model,
                                      const QString& workspaceRoot,
                                      const AppPreferences& prefs,
                                      QString& previewVtkOut,
                                      QString& error) {
    const QString solverExe = resolveSolverExecutable(prefs.solverExecutableOverride);
    if (solverExe.isEmpty()) {
        error = QStringLiteral("CoolLBM solver executable was not found. Configure its path in Preferences.");
        return false;
    }

    coollbm::generic::CoolLBMDeck resolvedDeck = absolutizeDeckPaths(model.deck);
    // Grid preview runs single-rank without mpiexec; normalize gpu_split on the temporary preview copy.
    resolvedDeck.gpu_split = {1u, 1u, 1u};
    std::string deckErr;
    if (!coollbm::generic::resolve_coollbm_deck(resolvedDeck, deckErr)) {
        error = QString::fromStdString(deckErr);
        return false;
    }

    const QString previewDir = QDir(workspaceRoot).filePath(QStringLiteral(".grid_preview"));
    QDir().mkpath(previewDir);
    const QString deckPath = QDir(previewDir).filePath(QStringLiteral("preview_case.coollbm"));
    previewVtkOut = QDir(previewDir).filePath(QStringLiteral("grid_preview.vtk"));
    QFile::remove(previewVtkOut);

    resolvedDeck.output_dir = previewDir.toStdString();
    std::string writeErr;
    if (!coollbm::generic::write_coollbm_deck_toml(resolvedDeck, deckPath.toStdString(), writeErr)) {
        error = QString::fromStdString(writeErr);
        return false;
    }

    QProcess proc;
    proc.setWorkingDirectory(previewDir);
    proc.start(solverExe, {deckPath, QStringLiteral("--preview-grid"), previewVtkOut});
    if (!proc.waitForStarted(5000)) {
        error = QStringLiteral("Failed to launch solver for grid preview: %1").arg(proc.errorString());
        return false;
    }
    if (!proc.waitForFinished(180000)) {
        proc.kill();
        proc.waitForFinished(2000);
        error = QStringLiteral("Timed out while generating grid voxelization preview.");
        return false;
    }
    if (proc.exitStatus() != QProcess::NormalExit || proc.exitCode() != 0 || !QFileInfo::exists(previewVtkOut)) {
        const QString stderrText = QString::fromUtf8(proc.readAllStandardError()).trimmed();
        const QString stdoutText = QString::fromUtf8(proc.readAllStandardOutput()).trimmed();
        error = QStringLiteral("Grid preview failed (exit %1): %2")
                    .arg(proc.exitCode())
                    .arg(!stderrText.isEmpty() ? stderrText : stdoutText.right(320));
        return false;
    }
    return true;
}

QString SolverController::patchTomlParameter(const QString& tomlText,
                                             const QString& dottedKey,
                                             const QString& valueLiteral,
                                             bool* patchedOut) {
    if (patchedOut) *patchedOut = false;
    const int lastDot = dottedKey.lastIndexOf('.');
    const QString targetSection = (lastDot > 0) ? dottedKey.left(lastDot).trimmed() : QString();
    const QString targetKey = (lastDot >= 0) ? dottedKey.mid(lastDot + 1).trimmed() : dottedKey.trimmed();
    if (targetKey.isEmpty()) return tomlText;

    auto stripComment = [](const QString& raw) -> QString {
        bool inDouble = false;
        bool inSingle = false;
        bool escaped = false;
        for (int i = 0; i < raw.size(); ++i) {
            const QChar ch = raw[i];
            if (escaped) {
                escaped = false;
                continue;
            }
            if (inDouble) {
                if (ch == '\\') escaped = true;
                else if (ch == '"') inDouble = false;
            } else if (inSingle) {
                if (ch == '\'') inSingle = false;
            } else {
                if (ch == '"') inDouble = true;
                else if (ch == '\'') inSingle = true;
                else if (ch == '#') return raw.left(i).trimmed();
            }
        }
        return raw.trimmed();
    };

    auto bracketDelta = [&](const QString& s) -> int {
        int delta = 0;
        bool inDouble = false, inSingle = false, escaped = false;
        for (int i = 0; i < s.size(); ++i) {
            const QChar ch = s[i];
            if (escaped) { escaped = false; continue; }
            if (inDouble) {
                if (ch == '\\') escaped = true;
                else if (ch == '"') inDouble = false;
            } else if (inSingle) {
                if (ch == '\'') inSingle = false;
            } else {
                if (ch == '"') inDouble = true;
                else if (ch == '\'') inSingle = true;
                else if (ch == '[') ++delta;
                else if (ch == ']') --delta;
            }
        }
        return delta;
    };

    auto eraseKeySpan = [&](QStringList& lines, int idx) -> int {
        int depth = bracketDelta(stripComment(lines[idx]));
        int last = idx;
        while (depth > 0 && last + 1 < lines.size()) {
            ++last;
            depth += bracketDelta(stripComment(lines[last]));
        }
        const int removed = last - idx + 1;
        for (int r = 0; r < removed; ++r) {
            lines.removeAt(idx);
        }
        return removed;
    };

    // Mutually-exclusive TOML keys that must be removed when patching their counterpart
    QString conflictingKey;
    if (targetSection == QStringLiteral("domain") && targetKey == QStringLiteral("cell_size")) conflictingKey = QStringLiteral("resolution");
    else if (targetSection == QStringLiteral("domain") && targetKey == QStringLiteral("resolution")) conflictingKey = QStringLiteral("cell_size");
    else if (targetSection == QStringLiteral("time") && targetKey == QStringLiteral("steps")) conflictingKey = QStringLiteral("duration");
    else if (targetSection == QStringLiteral("time") && targetKey == QStringLiteral("duration")) conflictingKey = QStringLiteral("steps");
    else if (targetSection == QStringLiteral("physics.sgs") && targetKey == QStringLiteral("cs")) conflictingKey = QStringLiteral("cs_squared");
    else if (targetSection == QStringLiteral("physics.sgs") && targetKey == QStringLiteral("cs_squared")) conflictingKey = QStringLiteral("cs");

    // Support indexed array-of-tables syntax such as geometry[0].rotate_deg, probes[1].interval, or nesting.boxes[0].min
    static const QRegularExpression arrRe(QStringLiteral("^([A-Za-z0-9_.]+)\\[(\\d+)\\]$"));
    const QRegularExpressionMatch arrMatch = arrRe.match(targetSection);
    if (arrMatch.hasMatch()) {
        const QString arrayName = arrMatch.captured(1);
        const int targetIdx = arrMatch.captured(2).toInt();
        QStringList lines = tomlText.split('\n');
        int currentIdx = -1;
        bool inTargetBlock = false;
        int insertLine = -1;
        bool replaced = false;
        for (int i = 0; i < lines.size(); ++i) {
            const QString clean = stripComment(lines[i]);
            if (clean.startsWith(QStringLiteral("[[")) && clean.endsWith(QStringLiteral("]]"))) {
                const QString name = clean.mid(2, clean.size() - 4).trimmed();
                if (name == arrayName) {
                    ++currentIdx;
                    inTargetBlock = (currentIdx == targetIdx);
                    if (inTargetBlock) insertLine = i + 1;
                } else {
                    inTargetBlock = false;
                }
                continue;
            }
            if (clean.startsWith('[') && clean.endsWith(']')) {
                inTargetBlock = false;
                continue;
            }
            if (inTargetBlock) {
                const int eq = clean.indexOf('=');
                if (eq > 0 && clean.left(eq).trimmed() == targetKey) {
                    eraseKeySpan(lines, i);
                    lines.insert(i, QStringLiteral("%1 = %2").arg(targetKey, valueLiteral.trimmed()));
                    replaced = true;
                    break;
                }
            }
        }
        if (!replaced && insertLine >= 0) {
            lines.insert(insertLine, QStringLiteral("%1 = %2").arg(targetKey, valueLiteral.trimmed()));
            replaced = true;
        }
        if (patchedOut) *patchedOut = replaced;
        return lines.join('\n');
    }

    QStringList lines = tomlText.split('\n');
    QString currentSection;
    bool replaced = false;
    int targetSectionInsertLine = -1;

    for (int i = 0; i < lines.size(); ++i) {
        const QString clean = stripComment(lines[i]);
        if (clean.startsWith(QStringLiteral("[[")) && clean.endsWith(QStringLiteral("]]"))) {
            // Entering an array-of-tables block ends any prior standard [section]
            currentSection = QStringLiteral("__array__");
            continue;
        }
        if (clean.startsWith('[') && clean.endsWith(']')) {
            currentSection = clean.mid(1, clean.size() - 2).trimmed();
            if (currentSection == targetSection) {
                targetSectionInsertLine = i + 1;
            }
            continue;
        }
        if (currentSection == targetSection) {
            const int eq = clean.indexOf('=');
            if (eq > 0) {
                const QString k = clean.left(eq).trimmed();
                if (!conflictingKey.isEmpty() && k == conflictingKey) {
                    eraseKeySpan(lines, i);
                    --i;
                    continue;
                }
                if (k == targetKey && !replaced) {
                    eraseKeySpan(lines, i);
                    lines.insert(i, QStringLiteral("%1 = %2").arg(targetKey, valueLiteral.trimmed()));
                    replaced = true;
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
        replaced = true;
    }
    if (patchedOut) *patchedOut = replaced;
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
    bool patchApplied = false;
    const QString patchedToml = patchTomlParameter(baseToml, item.parameterKey, item.parameterValue, &patchApplied);
    if (!patchApplied) {
        ++batchFailed_;
        emit consoleLine(QStringLiteral("[Batch] Case '%1' failed: parameter target '%2' not found in deck.")
                             .arg(item.name, item.parameterKey),
                         true);
        emit batchItemStatusChanged(item.id, QStringLiteral("Failed"), QString());
        advanceBatchQueue();
        return;
    }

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

bool SolverController::writeControlCommand(const QString& commandFilename, const QByteArray& payload) {
    if (!isRunning() || controlDir_.isEmpty()) return false;
    QDir().mkpath(controlDir_);
    QSaveFile file(QDir(controlDir_).filePath(commandFilename));
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) return false;
    file.write(payload);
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

bool SolverController::requestPullField(int stride) {
    if (!isRunning()) return false;
    const int clamped = qBound(0, stride, 8);
    return writeControlCommand(QStringLiteral("pull_field"),
                               clamped > 0 ? (QByteArray::number(clamped) + "\n") : QByteArray("0\n"));
}

bool SolverController::requestCheckpoint() {
    if (!isRunning()) return false;
    if (!writeControlCommand(QStringLiteral("checkpoint"))) return false;
    emit consoleLine(QStringLiteral("[Control] Checkpoint save requested."), false);
    return true;
}

bool SolverController::setLiveFieldIntervalMs(int intervalMs) {
    if (!isRunning()) return false;
    const int clamped = intervalMs <= 0 ? 0 : qBound(250, intervalMs, 30000);
    return writeControlCommand(QStringLiteral("live_field"), QByteArray::number(clamped) + "\n");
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
            t.rmsU = obj.value(QStringLiteral("rms_u")).toDouble(0.0);
            t.maxMach = obj.value(QStringLiteral("max_mach")).toDouble(0.0);
            t.residualU = obj.value(QStringLiteral("residual_u")).toDouble(0.0);
            t.residualRho = obj.value(QStringLiteral("residual_rho")).toDouble(0.0);
            t.residualKe = obj.value(QStringLiteral("residual_ke")).toDouble(0.0);
            t.residualTemp = obj.value(QStringLiteral("residual_temp")).toDouble(0.0);
            t.kineticEnergy = obj.value(QStringLiteral("kinetic_energy")).toDouble(0.0);
            t.meanKineticEnergy = obj.value(QStringLiteral("mean_kinetic_energy")).toDouble(0.0);
            t.fluidMass = obj.value(QStringLiteral("fluid_mass")).toDouble(0.0);
            t.meanRho = obj.value(QStringLiteral("mean_rho")).toDouble(0.0);
            t.rhoDevRms = obj.value(QStringLiteral("rho_dev_rms")).toDouble(0.0);
            t.hasTemperature = obj.value(QStringLiteral("has_temperature")).toBool(false);
            t.meanTemp = obj.value(QStringLiteral("mean_temp")).toDouble(0.0);
            t.minTemp = obj.value(QStringLiteral("min_temp")).toDouble(0.0);
            t.maxTemp = obj.value(QStringLiteral("max_temp")).toDouble(0.0);
            t.thermalEnergy = obj.value(QStringLiteral("thermal_energy")).toDouble(0.0);
            t.hasForces = obj.value(QStringLiteral("has_forces")).toBool(false);
            t.forceX = obj.value(QStringLiteral("force_x")).toDouble(0.0);
            t.forceY = obj.value(QStringLiteral("force_y")).toDouble(0.0);
            t.forceZ = obj.value(QStringLiteral("force_z")).toDouble(0.0);
            t.forceMag = obj.value(QStringLiteral("force_mag")).toDouble(0.0);
            t.torqueX = obj.value(QStringLiteral("torque_x")).toDouble(0.0);
            t.torqueY = obj.value(QStringLiteral("torque_y")).toDouble(0.0);
            t.torqueZ = obj.value(QStringLiteral("torque_z")).toDouble(0.0);
            t.cd = obj.value(QStringLiteral("cd")).toDouble(0.0);
            t.cl = obj.value(QStringLiteral("cl")).toDouble(0.0);
            t.cs = obj.value(QStringLiteral("cs")).toDouble(0.0);
            t.cmX = obj.value(QStringLiteral("cm_x")).toDouble(0.0);
            t.cmY = obj.value(QStringLiteral("cm_y")).toDouble(0.0);
            t.cmZ = obj.value(QStringLiteral("cm_z")).toDouble(0.0);
            t.ibmRmsSlip = obj.value(QStringLiteral("ibm_rms_slip")).toDouble(0.0);
            t.ibmMaxSlip = obj.value(QStringLiteral("ibm_max_slip")).toDouble(0.0);
            t.hasSgs = obj.value(QStringLiteral("has_sgs")).toBool(false);
            t.meanNuTRatio = obj.value(QStringLiteral("mean_nu_t_ratio")).toDouble(0.0);
            t.maxNuTRatio = obj.value(QStringLiteral("max_nu_t_ratio")).toDouble(0.0);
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

    const int evIdx = line.indexOf(kEventPrefix);
    if (evIdx >= 0) {
        const QByteArray payload = line.mid(evIdx + kEventPrefix.size()).trimmed().toUtf8();
        const QJsonDocument doc = QJsonDocument::fromJson(payload);
        if (doc.isObject()) {
            const QJsonObject obj = doc.object();
            const QString ev = obj.value(QStringLiteral("event")).toString();
            const quint64 step = static_cast<quint64>(obj.value(QStringLiteral("step")).toDouble(0.0));
            const QString detail = obj.value(QStringLiteral("detail")).toString();
            const QString path = obj.value(QStringLiteral("path")).toString();
            if (ev == QStringLiteral("paused")) {
                paused_ = true;
                emit pauseStateChanged(true);
            } else if (ev == QStringLiteral("resumed")) {
                paused_ = false;
                emit pauseStateChanged(false);
            } else if (ev == QStringLiteral("live_field")) {
                if (!path.isEmpty()) {
                    emit liveFieldReady(step, path);
                }
                emit eventReceived(ev, step, detail);
                return; // Keep output console clean during routine in-situ frames
            } else if (ev == QStringLiteral("checkpoint_saved")) {
                if (!path.isEmpty()) {
                    latestCheckpointPath_ = path;
                    emit checkpointSaved(step, path);
                }
            } else if (ev == QStringLiteral("snapshot") || ev == QStringLiteral("snapshot_written")) {
                emit snapshotReady(stagingResultsDir_, path);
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
        QString stage, state;
        const int colon = rest.indexOf(':');
        if (colon > 0) {
            stage = rest.left(colon).trimmed();
            state = rest.mid(colon + 1).trimmed().toLower();
        } else {
            const QStringList toks = rest.split(QRegularExpression(QStringLiteral("\\s+")), Qt::SkipEmptyParts);
            if (toks.size() >= 2) {
                stage = toks[0];
                state = toks[1].toLower();
            }
        }
        if (!stage.isEmpty()) {
            stage[0] = stage[0].toUpper();
            if (state == QStringLiteral("started")) state = QStringLiteral("running");
            else if (state == QStringLiteral("finished")) state = QStringLiteral("done");
            emit stageChanged(stage, state);
        }
        return;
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
            // Remap latestCheckpointPath_ from deleted staging dir into committed finalDirOut
            const QString committedLatest = QDir(finalDirOut).filePath(QStringLiteral("checkpoints/latest.clbmchk"));
            if (QFileInfo::exists(committedLatest)) {
                latestCheckpointPath_ = committedLatest;
            } else if (!latestCheckpointPath_.isEmpty() && !stagingResultsDir_.isEmpty()) {
                const QString rel = QDir(stagingResultsDir_).relativeFilePath(latestCheckpointPath_);
                const QString remapped = QDir(finalDirOut).filePath(rel);
                if (QFileInfo::exists(remapped)) {
                    latestCheckpointPath_ = remapped;
                } else {
                    latestCheckpointPath_.clear();
                }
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
