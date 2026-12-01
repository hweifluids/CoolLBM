#pragma once

#include <QString>
#include <QStringList>
#include <QVector>

#include <array>
#include <cstdint>

namespace coollbm::gui {

struct ResultQuantity {
    QString name;
    QString association = QStringLiteral("point");
    int components = 1;
    QString unit;
};

struct ResultEntry {
    QString category;     // instantaneous, snapshot, time_average, particles, probe_csv, diagnostics_csv
    QString format;       // vtk, vtkhdf, vti, vtu, vtp, netcdf, csv
    QString absolutePath;
    QString displayLabel;
    std::uint64_t step = 0u;
    double timeS = 0.0;
    std::array<std::uint32_t, 3> dimensions = {0u, 0u, 0u};
    QVector<ResultQuantity> quantities;
};

struct CheckpointInfo {
    bool valid = false;
    QString filePath;
    std::uint64_t step = 0u;
    double timeS = 0.0;
    std::array<std::uint32_t, 3> baseGrid = {0u, 0u, 0u};
    std::uint32_t numLevels = 1u;
};

class ResultCatalog {
public:
    bool loadFromDirectory(const QString& resultsDir);
    void clear();

    const QVector<ResultEntry>& allEntries() const { return entries_; }
    QVector<ResultEntry> fieldEntries() const;
    QVector<ResultEntry> particleEntries() const;
    QVector<ResultEntry> probeCsvEntries() const;
    QString latestMonitorCsvPath() const;
    QString latestFieldPath() const;
    QString latestAveragePath() const;
    CheckpointInfo latestCheckpoint() const;
    static CheckpointInfo inspectCheckpoint(const QString& filePath);

private:
    QString rootDir_;
    QVector<ResultEntry> entries_;
};

} // namespace coollbm::gui
