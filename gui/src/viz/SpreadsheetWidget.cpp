#include "SpreadsheetWidget.hpp"

#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QMessageBox>
#include <QSaveFile>
#include <QTextStream>
#include <QVBoxLayout>

#include <cmath>
#include <limits>

namespace coollbm::gui {

SpreadsheetWidget::SpreadsheetWidget(QWidget* parent)
    : QWidget(parent) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(6, 6, 6, 6);
    root->setSpacing(6);

    auto* bar = new QHBoxLayout();
    bar->setSpacing(6);
    fileLabel_ = new QLabel(QStringLiteral("No CSV table loaded"), this);
    fileLabel_->setObjectName(QStringLiteral("mutedLabel"));

    filterEdit_ = new QLineEdit(this);
    filterEdit_->setPlaceholderText(QStringLiteral("Filter rows..."));
    filterEdit_->setMaximumWidth(220);

    auto* openBtn = new QPushButton(QStringLiteral("Open CSV..."), this);
    auto* saveBtn = new QPushButton(QStringLiteral("Save CSV..."), this);
    auto* addRowBtn = new QPushButton(QStringLiteral("+ Row"), this);
    auto* delRowBtn = new QPushButton(QStringLiteral("- Row"), this);

    bar->addWidget(fileLabel_, 1);
    bar->addWidget(filterEdit_);
    bar->addWidget(openBtn);
    bar->addWidget(saveBtn);
    bar->addWidget(addRowBtn);
    bar->addWidget(delRowBtn);
    root->addLayout(bar);

    table_ = new QTableWidget(this);
    table_->setAlternatingRowColors(true);
    table_->horizontalHeader()->setStretchLastSection(true);
    table_->verticalHeader()->setDefaultSectionSize(22);
    root->addWidget(table_, 1);

    statsLabel_ = new QLabel(QStringLiteral("Rows: 0 | Columns: 0"), this);
    statsLabel_->setObjectName(QStringLiteral("mutedLabel"));
    root->addWidget(statsLabel_);

    connect(filterEdit_, &QLineEdit::textChanged, this, &SpreadsheetWidget::onFilterChanged);
    connect(table_, &QTableWidget::itemSelectionChanged, this, &SpreadsheetWidget::onSelectionChanged);
    connect(openBtn, &QPushButton::clicked, this, &SpreadsheetWidget::onBrowseOpen);
    connect(saveBtn, &QPushButton::clicked, this, &SpreadsheetWidget::onSaveAs);
    connect(addRowBtn, &QPushButton::clicked, this, &SpreadsheetWidget::onAddRow);
    connect(delRowBtn, &QPushButton::clicked, this, &SpreadsheetWidget::onDeleteRow);
}

bool SpreadsheetWidget::loadCsv(const QString& filePath, QString& error) {
    QFile f(filePath);
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) {
        error = QStringLiteral("Unable to open CSV file: %1").arg(filePath);
        return false;
    }

    QVector<QStringList> rows;
    QTextStream in(&f);
    QChar delim = ',';
    bool delimDetected = false;
    while (!in.atEnd()) {
        const QString line = in.readLine().trimmed();
        if (line.isEmpty() || line.startsWith('#')) continue;
        if (!delimDetected) {
            if (!line.contains(',') && (line.contains('\t') || line.contains(';'))) {
                delim = line.contains('\t') ? '\t' : ';';
            }
            delimDetected = true;
        }
        QStringList cells = line.split(delim);
        for (QString& c : cells) {
            c = c.trimmed();
            if (c.size() >= 2 && c.startsWith('"') && c.endsWith('"')) {
                c = c.mid(1, c.size() - 2);
            }
        }
        rows.append(cells);
        if (rows.size() >= 50000) break;
    }

    table_->clear();
    if (rows.isEmpty()) {
        table_->setRowCount(0);
        table_->setColumnCount(0);
        currentPath_ = filePath;
        fileLabel_->setText(QFileInfo(filePath).fileName() + QStringLiteral(" (empty)"));
        updateStatsLabel();
        return true;
    }

    int cols = 0;
    for (const auto& r : rows) cols = qMax(cols, r.size());

    // Detect if first row is header (non-numeric)
    bool hasHeader = false;
    for (const QString& cell : rows.first()) {
        bool ok = false;
        cell.toDouble(&ok);
        if (!ok) {
            hasHeader = true;
            break;
        }
    }

    table_->setColumnCount(cols);
    QStringList headers;
    if (hasHeader) {
        for (int c = 0; c < cols; ++c) {
            headers << (c < rows.first().size() ? rows.first()[c] : QStringLiteral("Col %1").arg(c + 1));
        }
        rows.removeFirst();
    } else {
        for (int c = 0; c < cols; ++c) headers << QStringLiteral("Col %1").arg(c + 1);
    }
    table_->setHorizontalHeaderLabels(headers);

    table_->setUpdatesEnabled(false);
    table_->setRowCount(rows.size());
    for (int r = 0; r < rows.size(); ++r) {
        for (int c = 0; c < rows[r].size(); ++c) {
            table_->setItem(r, c, new QTableWidgetItem(rows[r][c]));
        }
    }
    table_->setUpdatesEnabled(true);
    table_->resizeColumnsToContents();

    currentPath_ = filePath;
    fileLabel_->setText(QStringLiteral("%1 (%2 rows)").arg(QFileInfo(filePath).fileName()).arg(rows.size()));
    updateStatsLabel();
    emit csvLoaded(filePath, rows.size(), cols);
    return true;
}

bool SpreadsheetWidget::saveCsv(const QString& filePath, QString& error) const {
    QSaveFile f(filePath);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) {
        error = QStringLiteral("Unable to save CSV file: %1").arg(filePath);
        return false;
    }
    QTextStream out(&f);
    QStringList headers;
    for (int c = 0; c < table_->columnCount(); ++c) {
        auto* h = table_->horizontalHeaderItem(c);
        headers << (h ? h->text() : QStringLiteral("Col%1").arg(c + 1));
    }
    out << headers.join(',') << '\n';
    for (int r = 0; r < table_->rowCount(); ++r) {
        QStringList cells;
        for (int c = 0; c < table_->columnCount(); ++c) {
            auto* item = table_->item(r, c);
            cells << (item ? item->text() : QString());
        }
        out << cells.join(',') << '\n';
    }
    if (!f.commit()) {
        error = QStringLiteral("Failed to commit CSV file: %1").arg(filePath);
        return false;
    }
    return true;
}

void SpreadsheetWidget::clearTable() {
    table_->clear();
    table_->setRowCount(0);
    table_->setColumnCount(0);
    currentPath_.clear();
    fileLabel_->setText(QStringLiteral("No CSV table loaded"));
    updateStatsLabel();
}

void SpreadsheetWidget::onFilterChanged(const QString& text) {
    const QString needle = text.trimmed();
    for (int r = 0; r < table_->rowCount(); ++r) {
        bool match = needle.isEmpty();
        if (!match) {
            for (int c = 0; c < table_->columnCount(); ++c) {
                auto* item = table_->item(r, c);
                if (item && item->text().contains(needle, Qt::CaseInsensitive)) {
                    match = true;
                    break;
                }
            }
        }
        table_->setRowHidden(r, !match);
    }
}

void SpreadsheetWidget::onSelectionChanged() {
    updateStatsLabel();
}

void SpreadsheetWidget::updateStatsLabel() {
    const int rows = table_->rowCount();
    const int cols = table_->columnCount();
    const int curCol = table_->currentColumn();
    if (rows == 0 || cols == 0) {
        statsLabel_->setText(QStringLiteral("Rows: 0 | Columns: 0"));
        return;
    }
    if (curCol < 0 || curCol >= cols) {
        statsLabel_->setText(QStringLiteral("Rows: %1 | Columns: %2").arg(rows).arg(cols));
        return;
    }

    int numericCount = 0;
    double vMin = std::numeric_limits<double>::infinity();
    double vMax = -std::numeric_limits<double>::infinity();
    double sum = 0.0;
    double sumSq = 0.0;
    for (int r = 0; r < rows; ++r) {
        if (table_->isRowHidden(r)) continue;
        auto* item = table_->item(r, curCol);
        if (!item) continue;
        bool ok = false;
        const double v = item->text().toDouble(&ok);
        if (ok && std::isfinite(v)) {
            ++numericCount;
            vMin = qMin(vMin, v);
            vMax = qMax(vMax, v);
            sum += v;
            sumSq += v * v;
        }
    }
    auto* h = table_->horizontalHeaderItem(curCol);
    const QString colName = h ? h->text() : QStringLiteral("Col %1").arg(curCol + 1);
    if (numericCount > 0) {
        const double mean = sum / numericCount;
        const double rms = std::sqrt(sumSq / numericCount);
        statsLabel_->setText(QStringLiteral("Rows: %1 | Col '%2' (n=%3): Min=%4, Max=%5, Mean=%6, RMS=%7")
                                 .arg(rows)
                                 .arg(colName)
                                 .arg(numericCount)
                                 .arg(vMin, 0, 'g', 5)
                                 .arg(vMax, 0, 'g', 5)
                                 .arg(mean, 0, 'g', 5)
                                 .arg(rms, 0, 'g', 5));
    } else {
        statsLabel_->setText(QStringLiteral("Rows: %1 | Columns: %2 | Column '%3' (non-numeric)").arg(rows).arg(cols).arg(colName));
    }
}

void SpreadsheetWidget::onBrowseOpen() {
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Open CSV Table"), QString(), QStringLiteral("CSV / Data Files (*.csv *.tsv *.txt);;All Files (*.*)"));
    if (path.isEmpty()) return;
    QString err;
    if (!loadCsv(path, err)) {
        QMessageBox::warning(this, QStringLiteral("CSV Load Error"), err);
    }
}

void SpreadsheetWidget::onSaveAs() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Save CSV Table"), currentPath_, QStringLiteral("CSV Files (*.csv)"));
    if (path.isEmpty()) return;
    QString err;
    if (!saveCsv(path, err)) {
        QMessageBox::warning(this, QStringLiteral("CSV Save Error"), err);
    } else {
        currentPath_ = path;
        emit tableSaved(path);
    }
}

void SpreadsheetWidget::onAddRow() {
    if (table_->columnCount() == 0) {
        table_->setColumnCount(3);
        table_->setHorizontalHeaderLabels({QStringLiteral("x"), QStringLiteral("y"), QStringLiteral("z")});
    }
    const int r = table_->rowCount();
    table_->insertRow(r);
    for (int c = 0; c < table_->columnCount(); ++c) {
        table_->setItem(r, c, new QTableWidgetItem(QStringLiteral("0")));
    }
    updateStatsLabel();
}

void SpreadsheetWidget::onDeleteRow() {
    const int r = table_->currentRow();
    if (r >= 0) {
        table_->removeRow(r);
        updateStatsLabel();
    }
}

} // namespace coollbm::gui
