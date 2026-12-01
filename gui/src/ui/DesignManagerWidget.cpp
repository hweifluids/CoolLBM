#include "DesignManagerWidget.hpp"

#include "viz/PlotWidget.hpp"

#include <QCheckBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QMessageBox>
#include <QSaveFile>
#include <QSpinBox>
#include <QSplitter>
#include <QTextStream>
#include <QUuid>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace coollbm::gui {

namespace {

enum ColIdx {
    ColEnabled = 0,
    ColName,
    ColKey,
    ColValue,
    ColStatus,
    ColStep,
    ColResU,
    ColMaxU,
    ColCd,
    ColCl,
    ColKe,
    ColCount
};

double parseNumericLiteral(const QString& text, bool* okOut = nullptr) {
    const QString t = text.trimmed();
    bool ok = false;
    const double direct = t.toDouble(&ok);
    if (ok) {
        if (okOut) *okOut = true;
        return direct;
    }
    // If vector like [0, 15, 30], extract last non-zero or first finite element for sensitivity axis
    if (t.startsWith('[') && t.endsWith(']')) {
        const QStringList parts = t.mid(1, t.size() - 2).split(',', Qt::SkipEmptyParts);
        for (int i = parts.size() - 1; i >= 0; --i) {
            bool pok = false;
            const double v = parts[i].trimmed().toDouble(&pok);
            if (pok && std::fabs(v) > 1.0e-12) {
                if (okOut) *okOut = true;
                return v;
            }
        }
        if (!parts.isEmpty()) {
            const double v = parts.first().trimmed().toDouble(&ok);
            if (okOut) *okOut = ok;
            return v;
        }
    }
    if (okOut) *okOut = false;
    return 0.0;
}

} // namespace

DesignManagerWidget::DesignManagerWidget(QWidget* parent)
    : QWidget(parent) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(6, 6, 6, 6);
    root->setSpacing(6);

    auto* bar = new QHBoxLayout();
    bar->setSpacing(6);
    auto* btnAdd = new QPushButton(QStringLiteral("Add Design Point"), this);
    auto* btnSweep = new QPushButton(QStringLiteral("Generate Sweep..."), this);
    auto* btnRemove = new QPushButton(QStringLiteral("Remove"), this);
    btnRun_ = new QPushButton(QStringLiteral("Run Study"), this);
    btnStop_ = new QPushButton(QStringLiteral("Stop Study"), this);
    btnStop_->setEnabled(false);
    auto* btnRefresh = new QPushButton(QStringLiteral("Refresh Metrics"), this);
    auto* btnCsv = new QPushButton(QStringLiteral("Export Summary CSV..."), this);

    bar->addWidget(btnAdd);
    bar->addWidget(btnSweep);
    bar->addWidget(btnRemove);
    bar->addSpacing(10);
    bar->addWidget(btnRun_);
    bar->addWidget(btnStop_);
    bar->addSpacing(10);
    bar->addWidget(btnRefresh);
    bar->addWidget(btnCsv);
    bar->addStretch(1);

    summaryLabel_ = new QLabel(QStringLiteral("0 design points"), this);
    summaryLabel_->setObjectName(QStringLiteral("mutedLabel"));
    bar->addWidget(summaryLabel_);
    root->addLayout(bar);

    auto* splitter = new QSplitter(Qt::Vertical, this);

    table_ = new QTableWidget(0, ColCount, splitter);
    table_->setHorizontalHeaderLabels({
        QStringLiteral("Run"),
        QStringLiteral("Design Point"),
        QStringLiteral("Parameter Key"),
        QStringLiteral("Value"),
        QStringLiteral("Status"),
        QStringLiteral("Final Step"),
        QStringLiteral("Residual |du|"),
        QStringLiteral("Max |u|"),
        QStringLiteral("Cd"),
        QStringLiteral("Cl"),
        QStringLiteral("Kinetic Energy")
    });
    table_->setAlternatingRowColors(true);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->verticalHeader()->setVisible(false);
    table_->verticalHeader()->setDefaultSectionSize(24);
    table_->horizontalHeader()->setSectionResizeMode(ColEnabled, QHeaderView::ResizeToContents);
    table_->horizontalHeader()->setSectionResizeMode(ColName, QHeaderView::Interactive);
    table_->horizontalHeader()->setSectionResizeMode(ColKey, QHeaderView::Stretch);
    table_->horizontalHeader()->setSectionResizeMode(ColValue, QHeaderView::Interactive);
    table_->horizontalHeader()->setSectionResizeMode(ColStatus, QHeaderView::ResizeToContents);
    table_->setColumnWidth(ColName, 110);
    table_->setColumnWidth(ColValue, 118);
    table_->setColumnWidth(ColStep, 76);
    table_->setColumnWidth(ColResU, 88);
    table_->setColumnWidth(ColMaxU, 72);
    table_->setColumnWidth(ColCd, 68);
    table_->setColumnWidth(ColCl, 68);
    table_->setColumnWidth(ColKe, 98);
    splitter->addWidget(table_);

    auto* plotPane = new QWidget(splitter);
    auto* plotLayout = new QVBoxLayout(plotPane);
    plotLayout->setContentsMargins(0, 4, 0, 0);
    plotLayout->setSpacing(4);
    auto* plotBar = new QHBoxLayout();
    plotBar->addWidget(new QLabel(QStringLiteral("Sensitivity Response Metric:"), plotPane));
    metricCombo_ = new QComboBox(plotPane);
    metricCombo_->setMinimumHeight(26);
    metricCombo_->addItems({
        QStringLiteral("Drag Coefficient (Cd)"),
        QStringLiteral("Lift Coefficient (Cl)"),
        QStringLiteral("Max Velocity |u|"),
        QStringLiteral("Kinetic Energy"),
        QStringLiteral("Final Residual |du|")
    });
    plotBar->addWidget(metricCombo_);
    plotBar->addStretch(1);
    plotLayout->addLayout(plotBar);

    sensitivityPlot_ = new PlotWidget(
        QStringLiteral("Parametric Sensitivity Curve"),
        QStringLiteral("Parameter Value"),
        QStringLiteral("Response"),
        plotPane);
    plotLayout->addWidget(sensitivityPlot_, 1);
    splitter->addWidget(plotPane);
    splitter->setStretchFactor(0, 3);
    splitter->setStretchFactor(1, 2);
    root->addWidget(splitter, 1);

    connect(btnAdd, &QPushButton::clicked, this, &DesignManagerWidget::addDesignPoint);
    connect(btnSweep, &QPushButton::clicked, this, &DesignManagerWidget::generateSweepDialog);
    connect(btnRemove, &QPushButton::clicked, this, &DesignManagerWidget::removeSelectedRows);
    connect(btnRun_, &QPushButton::clicked, this, &DesignManagerWidget::runStudyRequested);
    connect(btnStop_, &QPushButton::clicked, this, &DesignManagerWidget::stopStudyRequested);
    connect(btnRefresh, &QPushButton::clicked, this, &DesignManagerWidget::refreshAllMetrics);
    connect(btnCsv, &QPushButton::clicked, this, &DesignManagerWidget::exportSummaryCsv);
    connect(metricCombo_, &QComboBox::currentIndexChanged, this, [this](int) { updateSensitivityPlot(); });
    connect(table_, &QTableWidget::cellChanged, this, [this](int, int) {
        if (!updatingTable_) syncTableToItems();
    });
    connect(table_, &QTableWidget::cellDoubleClicked, this, [this](int row, int col) {
        if (col >= ColStatus && row >= 0 && row < items_.size() && !items_[row].resultDir.isEmpty()) {
            emit openCaseResultsRequested(items_[row].resultDir);
        }
    });
}

void DesignManagerWidget::setModel(const SimulationModel* model) {
    refreshFromModel(model);
}

void DesignManagerWidget::refreshFromModel(const SimulationModel* model) {
    model_ = model;
    if (syncingToModel_) return;
    items_ = model_ ? model_->batchCases : QVector<ParametricRunItem>{};
    for (auto& it : items_) {
        if (!it.resultDir.isEmpty() && !it.hasMetrics) {
            extractMetricsFromResultDir(it.resultDir, it);
        }
    }
    rebuildTable();
    updateSensitivityPlot();
}

void DesignManagerWidget::applyTheme(ThemeMode mode) {
    if (sensitivityPlot_) sensitivityPlot_->applyTheme(mode);
}

void DesignManagerWidget::setRunningState(bool running) {
    if (btnRun_) btnRun_->setEnabled(!running);
    if (btnStop_) btnStop_->setEnabled(running);
}

bool DesignManagerWidget::extractMetricsFromResultDir(const QString& resultDir, ParametricRunItem& item) {
    if (resultDir.trimmed().isEmpty()) return false;
    QDir monDir(QDir(resultDir).filePath(QStringLiteral("monitors")));
    if (!monDir.exists()) return false;
    const QStringList files = monDir.entryList({QStringLiteral("*_monitors.csv")}, QDir::Files, QDir::Time);
    if (files.isEmpty()) return false;

    QFile file(monDir.filePath(files.first()));
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) return false;
    QTextStream in(&file);
    const QString headerLine = in.readLine().trimmed();
    const QStringList headers = headerLine.split(',');
    QString lastDataLine;
    while (!in.atEnd()) {
        const QString line = in.readLine().trimmed();
        if (!line.isEmpty()) lastDataLine = line;
    }
    if (lastDataLine.isEmpty()) return false;
    const QStringList cols = lastDataLine.split(',');
    auto colVal = [&](const QString& name, double fallback = 0.0) -> double {
        const int idx = headers.indexOf(name);
        if (idx < 0 || idx >= cols.size()) return fallback;
        bool ok = false;
        const double v = cols[idx].toDouble(&ok);
        return ok ? v : fallback;
    };

    item.hasMetrics = true;
    item.finalStep = static_cast<std::uint64_t>(colVal(QStringLiteral("step"), 0.0));
    item.finalResidualU = colVal(QStringLiteral("residual_u"), 0.0);
    item.finalMaxU = colVal(QStringLiteral("max_u"), 0.0);
    item.finalCd = colVal(QStringLiteral("cd"), 0.0);
    item.finalCl = colVal(QStringLiteral("cl"), 0.0);
    item.finalKineticEnergy = colVal(QStringLiteral("kinetic_energy"), 0.0);
    return true;
}

void DesignManagerWidget::rebuildTable() {
    updatingTable_ = true;
    table_->setRowCount(items_.size());
    int completedCount = 0;
    for (int r = 0; r < items_.size(); ++r) {
        const auto& it = items_[r];
        if (it.status.compare(QStringLiteral("Completed"), Qt::CaseInsensitive) == 0) ++completedCount;

        auto* chkItem = new QTableWidgetItem();
        chkItem->setFlags(Qt::ItemIsUserCheckable | Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        chkItem->setCheckState(it.enabled ? Qt::Checked : Qt::Unchecked);
        table_->setItem(r, ColEnabled, chkItem);

        table_->setItem(r, ColName, new QTableWidgetItem(it.name));
        table_->setItem(r, ColKey, new QTableWidgetItem(it.parameterKey));
        table_->setItem(r, ColValue, new QTableWidgetItem(it.parameterValue));

        auto makeRO = [](const QString& text) {
            auto* item = new QTableWidgetItem(text);
            item->setFlags(item->flags() & ~Qt::ItemIsEditable);
            return item;
        };
        table_->setItem(r, ColStatus, makeRO(it.status));
        table_->setItem(r, ColStep, makeRO(it.hasMetrics ? QString::number(static_cast<qulonglong>(it.finalStep)) : QStringLiteral("-")));
        table_->setItem(r, ColResU, makeRO(it.hasMetrics ? QString::number(it.finalResidualU, 'e', 2) : QStringLiteral("-")));
        table_->setItem(r, ColMaxU, makeRO(it.hasMetrics ? QString::number(it.finalMaxU, 'g', 4) : QStringLiteral("-")));
        table_->setItem(r, ColCd, makeRO(it.hasMetrics ? QString::number(it.finalCd, 'f', 4) : QStringLiteral("-")));
        table_->setItem(r, ColCl, makeRO(it.hasMetrics ? QString::number(it.finalCl, 'f', 4) : QStringLiteral("-")));
        table_->setItem(r, ColKe, makeRO(it.hasMetrics ? QString::number(it.finalKineticEnergy, 'g', 5) : QStringLiteral("-")));
    }
    updatingTable_ = false;
    summaryLabel_->setText(QStringLiteral("%1 design point(s) (%2 completed)")
                               .arg(items_.size())
                               .arg(completedCount));
}

void DesignManagerWidget::syncTableToItems() {
    for (int r = 0; r < table_->rowCount() && r < items_.size(); ++r) {
        if (auto* ci = table_->item(r, ColEnabled)) {
            items_[r].enabled = (ci->checkState() == Qt::Checked);
        }
        if (auto* ni = table_->item(r, ColName)) items_[r].name = ni->text().trimmed();
        if (auto* ki = table_->item(r, ColKey)) items_[r].parameterKey = ki->text().trimmed();
        if (auto* vi = table_->item(r, ColValue)) items_[r].parameterValue = vi->text().trimmed();
    }
    syncingToModel_ = true;
    emit batchCasesEdited(items_);
    syncingToModel_ = false;
    updateSensitivityPlot();
}

void DesignManagerWidget::addDesignPoint() {
    ParametricRunItem item;
    item.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(12);
    item.name = QStringLiteral("Design %1").arg(items_.size() + 1);
    item.enabled = true;
    item.parameterKey = QStringLiteral("units.reference_velocity");
    item.parameterValue = QString::number(model_ ? model_->deck.reference_velocity : 10.0, 'g', 5);
    item.status = QStringLiteral("Pending");
    items_.append(item);
    rebuildTable();
    emit batchCasesEdited(items_);
    updateSensitivityPlot();
}

void DesignManagerWidget::generateSweepDialog() {
    QDialog dlg(this);
    dlg.setWindowTitle(QStringLiteral("Generate Parameter Sweep"));
    dlg.resize(420, 240);
    auto* lay = new QVBoxLayout(&dlg);
    auto* form = new QFormLayout();

    auto* keyCombo = new QComboBox(&dlg);
    keyCombo->setEditable(true);
    keyCombo->setMinimumHeight(26);
    keyCombo->addItems({
        QStringLiteral("units.reference_velocity"),
        QStringLiteral("physics.kinematic_viscosity"),
        QStringLiteral("domain.cell_size"),
        QStringLiteral("units.lbm_reference_velocity"),
        QStringLiteral("geometry[0].rotate_deg")
    });
    auto* startSpin = new QDoubleSpinBox(&dlg);
    startSpin->setRange(-1.0e6, 1.0e6);
    startSpin->setDecimals(6);
    startSpin->setValue(5.0);
    auto* endSpin = new QDoubleSpinBox(&dlg);
    endSpin->setRange(-1.0e6, 1.0e6);
    endSpin->setDecimals(6);
    endSpin->setValue(20.0);
    auto* countSpin = new QSpinBox(&dlg);
    countSpin->setRange(2, 64);
    countSpin->setValue(4);
    auto* logChk = new QCheckBox(QStringLiteral("Logarithmic spacing (positive values only)"), &dlg);

    form->addRow(QStringLiteral("Parameter Key:"), keyCombo);
    form->addRow(QStringLiteral("Start Value:"), startSpin);
    form->addRow(QStringLiteral("End Value:"), endSpin);
    form->addRow(QStringLiteral("Number of Points:"), countSpin);
    form->addRow(QString(), logChk);
    lay->addLayout(form);

    auto* btns = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dlg);
    connect(btns, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
    connect(btns, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
    lay->addWidget(btns);

    if (dlg.exec() != QDialog::Accepted) return;

    const QString key = keyCombo->currentText().trimmed();
    const double v0 = startSpin->value();
    const double v1 = endSpin->value();
    const int n = countSpin->value();
    const bool useLog = logChk->isChecked() && v0 > 0.0 && v1 > 0.0;
    const bool isRotate = key.endsWith(QStringLiteral("rotate_deg"));

    for (int i = 0; i < n; ++i) {
        const double t = (n > 1) ? static_cast<double>(i) / static_cast<double>(n - 1) : 0.0;
        const double val = useLog ? std::pow(10.0, std::log10(v0) + t * (std::log10(v1) - std::log10(v0)))
                                  : (v0 + t * (v1 - v0));
        ParametricRunItem item;
        item.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(12);
        item.name = QStringLiteral("Sweep_%1").arg(items_.size() + 1);
        item.enabled = true;
        item.parameterKey = key;
        item.parameterValue = isRotate
            ? QStringLiteral("[0.0, 0.0, %1]").arg(val, 0, 'f', 2)
            : QString::number(val, 'g', 6);
        item.status = QStringLiteral("Pending");
        items_.append(item);
    }
    rebuildTable();
    emit batchCasesEdited(items_);
    updateSensitivityPlot();
}

void DesignManagerWidget::removeSelectedRows() {
    QList<int> rows;
    for (const auto& idx : table_->selectionModel()->selectedRows()) {
        rows.append(idx.row());
    }
    if (rows.isEmpty()) return;
    std::sort(rows.begin(), rows.end(), std::greater<int>());
    for (int r : rows) {
        if (r >= 0 && r < items_.size()) items_.removeAt(r);
    }
    rebuildTable();
    emit batchCasesEdited(items_);
    updateSensitivityPlot();
}

void DesignManagerWidget::refreshAllMetrics() {
    for (auto& it : items_) {
        if (!it.resultDir.isEmpty()) {
            extractMetricsFromResultDir(it.resultDir, it);
        }
    }
    rebuildTable();
    emit batchCasesEdited(items_);
    updateSensitivityPlot();
}

void DesignManagerWidget::updateSensitivityPlot() {
    if (!sensitivityPlot_) return;
    const int metricIdx = metricCombo_ ? metricCombo_->currentIndex() : 0;
    const QString yLabel = metricCombo_ ? metricCombo_->currentText() : QStringLiteral("Metric");
    QString xLabel = QStringLiteral("Parameter Value");
    if (!items_.isEmpty() && !items_.first().parameterKey.isEmpty()) {
        xLabel = items_.first().parameterKey;
    }

    QVector<QPointF> pts;
    for (int i = 0; i < items_.size(); ++i) {
        const auto& it = items_[i];
        if (!it.hasMetrics) continue;
        bool okX = false;
        double x = parseNumericLiteral(it.parameterValue, &okX);
        if (!okX) x = static_cast<double>(i + 1);
        double y = 0.0;
        switch (metricIdx) {
        case 0: y = it.finalCd; break;
        case 1: y = it.finalCl; break;
        case 2: y = it.finalMaxU; break;
        case 3: y = it.finalKineticEnergy; break;
        case 4: y = it.finalResidualU; break;
        default: y = it.finalCd; break;
        }
        pts.append(QPointF(x, y));
    }
    std::sort(pts.begin(), pts.end(), [](const QPointF& a, const QPointF& b) { return a.x() < b.x(); });

    sensitivityPlot_->setAxisLabels(xLabel, yLabel);
    sensitivityPlot_->setLogScaleY(metricIdx == 4);
    PlotSeries s;
    s.name = yLabel;
    s.color = QColor("#006487");
    s.points = pts;
    sensitivityPlot_->setSeries({s});
}

void DesignManagerWidget::exportSummaryCsv() {
    const QString path = QFileDialog::getSaveFileName(
        this,
        QStringLiteral("Export Design Study Summary"),
        QStringLiteral("design_study_summary.csv"),
        QStringLiteral("CSV Table (*.csv)"));
    if (path.isEmpty()) return;

    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        QMessageBox::warning(this, QStringLiteral("Export Failed"), QStringLiteral("Cannot open file for writing."));
        return;
    }
    QTextStream out(&file);
    out << "name,enabled,parameter_key,parameter_value,status,final_step,residual_u,max_u,cd,cl,kinetic_energy,result_dir\n";
    for (const auto& it : items_) {
        out << '"' << it.name << "\","
            << (it.enabled ? "true" : "false") << ",\""
            << it.parameterKey << "\",\""
            << it.parameterValue << "\",\""
            << it.status << "\","
            << static_cast<qulonglong>(it.finalStep) << ','
            << it.finalResidualU << ','
            << it.finalMaxU << ','
            << it.finalCd << ','
            << it.finalCl << ','
            << it.finalKineticEnergy << ",\""
            << it.resultDir << "\"\n";
    }
    if (!file.commit()) {
        QMessageBox::warning(this, QStringLiteral("Export Failed"), QStringLiteral("Failed to save CSV summary."));
    }
}

} // namespace coollbm::gui
