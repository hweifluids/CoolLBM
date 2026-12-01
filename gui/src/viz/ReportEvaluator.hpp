#pragma once

#include "model/SimulationModel.hpp"
#include "runner/SolverController.hpp"

#include <QString>
#include <vtkDataSet.h>

namespace coollbm::gui {

struct ReportEvaluationResult {
    bool ok = false;
    double value = 0.0;
    double minVal = 0.0;
    double maxVal = 0.0;
    double stdDev = 0.0;
    double areaOrVolume = 0.0;
    int sampleCount = 0;
    QString unit;
    QString detail;
    QString error;
};

class ReportEvaluator {
public:
    static ReportEvaluationResult evaluate(const ReportSpec& spec,
                                           const SimulationModel& model,
                                           vtkDataSet* dataset,
                                           vtkDataSet* timeAverageDataset = nullptr,
                                           const LiveTelemetry* latestTelemetry = nullptr);
};

} // namespace coollbm::gui
