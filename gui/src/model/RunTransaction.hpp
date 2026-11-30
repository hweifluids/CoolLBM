#pragma once

#include <QString>

namespace coollbm::gui {

// Journaled solver output transaction engine (modeled on StreamCenter+ AnalyzerRunTransaction).
// Solvers always write into an isolated staging directory; publish() atomically swaps
// verified results into finalOutputDir with crash recovery on project open.
class RunTransaction {
public:
    bool begin(const QString& workspaceRoot, const QString& finalOutputDir, const QString& runId, QString& error);
    QString stagingDir() const { return stagingDir_; }
    QString finalDir() const { return finalDir_; }
    bool active() const { return active_; }

    bool publishAndCommit(QString& error);
    void rollback();

    // Scans workspaceRoot/.tx_journals for any crash-interrupted transactions and restores/cleans safely.
    static int recoverPending(const QString& workspaceRoot);

private:
    bool writeJournal(const QString& state, QString& error) const;

    QString workspaceRoot_;
    QString finalDir_;
    QString stagingDir_;
    QString backupDir_;
    QString journalPath_;
    QString runId_;
    bool active_ = false;
};

} // namespace coollbm::gui
