#pragma once

#include "app/ThemeManager.hpp"
#include "model/SimulationModel.hpp"

#include <QComboBox>
#include <QLabel>
#include <QPushButton>
#include <QTableWidget>
#include <QWidget>

namespace coollbm::gui {

class PlotWidget;

class DesignManagerWidget : public QWidget {
    Q_OBJECT

public:
    explicit DesignManagerWidget(QWidget* parent = nullptr);

    void setModel(const SimulationModel* model);
    void refreshFromModel(const SimulationModel* model);
    void applyTheme(ThemeMode mode);
    void setRunningState(bool running);

    static bool extractMetricsFromResultDir(const QString& resultDir, ParametricRunItem& item);

signals:
    void batchCasesEdited(const QVector<ParametricRunItem>& updatedCases);
    void runStudyRequested();
    void stopStudyRequested();
    void openCaseResultsRequested(const QString& resultDir);

private:
    void rebuildTable();
    void updateSensitivityPlot();
    void addDesignPoint();
    void generateSweepDialog();
    void removeSelectedRows();
    void refreshAllMetrics();
    void exportSummaryCsv();
    void syncTableToItems();

    const SimulationModel* model_ = nullptr;
    QVector<ParametricRunItem> items_;
    bool updatingTable_ = false;
    bool syncingToModel_ = false;

    QTableWidget* table_ = nullptr;
    PlotWidget* sensitivityPlot_ = nullptr;
    QComboBox* metricCombo_ = nullptr;
    QPushButton* btnRun_ = nullptr;
    QPushButton* btnStop_ = nullptr;
    QLabel* summaryLabel_ = nullptr;
};

} // namespace coollbm::gui
