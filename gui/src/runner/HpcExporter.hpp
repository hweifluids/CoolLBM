#pragma once

#include "model/SimulationModel.hpp"

#include <QString>

namespace coollbm::gui {

struct HpcExportOptions {
    QString targetDir;
    QString jobName;
    QString partition = QStringLiteral("gpu");
    QString account;
    QString walltime = QStringLiteral("12:00:00");
    int nodes = 1;
    int gpusPerNode = 1;
    int tasksPerNode = 1;
    int cpusPerTask = 4;
    QString remoteBinary = QStringLiteral("CoolLBM");
    QString moduleCommands = QStringLiteral("module load cuda mpi");
    bool cudaAwareMpi = true;
    bool copyExternalAssets = true;
};

class HpcExporter {
public:
    static bool exportBundle(const SimulationModel& model,
                             const HpcExportOptions& options,
                             QString& summaryOut,
                             QString& error);
};

} // namespace coollbm::gui
