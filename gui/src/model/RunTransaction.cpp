#include "RunTransaction.hpp"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSaveFile>

namespace coollbm::gui {

namespace {

bool moveDirectory(const QString& from, const QString& to, QString& error) {
    QDir().mkpath(QFileInfo(to).absolutePath());
    if (QDir(to).exists() && !QDir(to).removeRecursively()) {
        error = QStringLiteral("Failed removing existing directory: %1").arg(to);
        return false;
    }
    if (!QDir().rename(from, to)) {
        error = QStringLiteral("Failed moving directory '%1' -> '%2'").arg(from, to);
        return false;
    }
    return true;
}

} // namespace

bool RunTransaction::writeJournal(const QString& state, QString& error) const {
    QDir().mkpath(QFileInfo(journalPath_).absolutePath());
    QSaveFile f(journalPath_);
    if (!f.open(QIODevice::WriteOnly)) {
        error = QStringLiteral("Failed opening transaction journal: %1").arg(f.errorString());
        return false;
    }
    QJsonObject obj;
    obj["run_id"] = runId_;
    obj["state"] = state;
    obj["final_dir"] = finalDir_;
    obj["staging_dir"] = stagingDir_;
    obj["backup_dir"] = backupDir_;
    obj["timestamp"] = QDateTime::currentDateTimeUtc().toString(Qt::ISODate);
    f.write(QJsonDocument(obj).toJson(QJsonDocument::Indented));
    if (!f.commit()) {
        error = QStringLiteral("Failed committing transaction journal.");
        return false;
    }
    return true;
}

bool RunTransaction::begin(const QString& workspaceRoot,
                           const QString& finalOutputDir,
                           const QString& runId,
                           QString& error) {
    workspaceRoot_ = QDir::cleanPath(workspaceRoot);
    finalDir_ = QDir::cleanPath(finalOutputDir);
    runId_ = runId;
    stagingDir_ = QDir(workspaceRoot_).filePath(QStringLiteral(".tx_staging/") + runId);
    backupDir_ = QDir(workspaceRoot_).filePath(QStringLiteral(".tx_backup/") + runId);
    journalPath_ = QDir(workspaceRoot_).filePath(QStringLiteral(".tx_journals/") + runId + ".json");

    QDir(stagingDir_).removeRecursively();
    if (!QDir().mkpath(stagingDir_)) {
        error = QStringLiteral("Failed creating staging directory: %1").arg(stagingDir_);
        return false;
    }
    if (!writeJournal(QStringLiteral("staging"), error)) return false;
    active_ = true;
    return true;
}

bool RunTransaction::publishAndCommit(QString& error) {
    if (!active_) {
        error = QStringLiteral("No active transaction to commit.");
        return false;
    }
    if (!writeJournal(QStringLiteral("publishing"), error)) return false;

    const bool hadPrior = QDir(finalDir_).exists();
    if (hadPrior) {
        if (!moveDirectory(finalDir_, backupDir_, error)) {
            rollback();
            return false;
        }
    }

    if (!moveDirectory(stagingDir_, finalDir_, error)) {
        if (hadPrior && QDir(backupDir_).exists()) {
            QString restoreErr;
            moveDirectory(backupDir_, finalDir_, restoreErr);
        }
        rollback();
        return false;
    }

    writeJournal(QStringLiteral("committed"), error);
    QDir(backupDir_).removeRecursively();
    QFile::remove(journalPath_);
    active_ = false;
    return true;
}

void RunTransaction::rollback() {
    if (!active_) return;
    if (!QDir(finalDir_).exists() && QDir(backupDir_).exists()) {
        QString dummy;
        moveDirectory(backupDir_, finalDir_, dummy);
    }
    QDir(stagingDir_).removeRecursively();
    QDir(backupDir_).removeRecursively();
    QFile::remove(journalPath_);
    active_ = false;
}

int RunTransaction::recoverPending(const QString& workspaceRoot) {
    const QDir jdir(QDir(workspaceRoot).filePath(".tx_journals"));
    if (!jdir.exists()) return 0;
    int recovered = 0;
    const QStringList files = jdir.entryList({"*.json"}, QDir::Files);
    for (const QString& fn : files) {
        const QString full = jdir.filePath(fn);
        QFile f(full);
        if (!f.open(QIODevice::ReadOnly)) continue;
        const QJsonObject obj = QJsonDocument::fromJson(f.readAll()).object();
        f.close();
        const QString state = obj["state"].toString();
        const QString finalDir = obj["final_dir"].toString();
        const QString stagingDir = obj["staging_dir"].toString();
        const QString backupDir = obj["backup_dir"].toString();

        if (state == "committed") {
            QDir(backupDir).removeRecursively();
            QDir(stagingDir).removeRecursively();
        } else {
            if (!finalDir.isEmpty() && !QDir(finalDir).exists() && !backupDir.isEmpty() && QDir(backupDir).exists()) {
                QString dummy;
                moveDirectory(backupDir, finalDir, dummy);
            }
            if (!stagingDir.isEmpty()) QDir(stagingDir).removeRecursively();
            if (!backupDir.isEmpty()) QDir(backupDir).removeRecursively();
        }
        QFile::remove(full);
        ++recovered;
    }
    return recovered;
}

} // namespace coollbm::gui
