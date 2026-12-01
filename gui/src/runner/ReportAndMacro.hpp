#pragma once

#include "model/SimulationModel.hpp"
#include "runner/SolverController.hpp"

#include <QImage>
#include <QPair>
#include <QString>
#include <QVector>

namespace coollbm::gui {

struct ReportImageItem {
    QString title;
    QString caption;
    QImage image;
};

class EngineeringReportExporter {
public:
    static bool exportHtml(const QString& htmlPath,
                           const SimulationModel& model,
                           const QVector<ReportImageItem>& images,
                           const LiveTelemetry* latestTelemetry,
                           const QString& projectFilePath,
                           QString& error);
};

class MainWindow;

class WorkflowMacroRunner {
public:
    static bool runMacroFile(MainWindow& window,
                             const QString& macroJsonPath,
                             QStringList& logOut,
                             QString& error);
};

} // namespace coollbm::gui
