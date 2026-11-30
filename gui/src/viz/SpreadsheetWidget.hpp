#pragma once

#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QString>
#include <QTableWidget>
#include <QWidget>

namespace coollbm::gui {

class SpreadsheetWidget : public QWidget {
    Q_OBJECT

public:
    explicit SpreadsheetWidget(QWidget* parent = nullptr);

    bool loadCsv(const QString& filePath, QString& error);
    bool saveCsv(const QString& filePath, QString& error) const;
    QString currentFilePath() const { return currentPath_; }
    void clearTable();

signals:
    void csvLoaded(const QString& filePath, int rows, int cols);
    void tableSaved(const QString& filePath);

private slots:
    void onFilterChanged(const QString& text);
    void onSelectionChanged();
    void onBrowseOpen();
    void onSaveAs();
    void onAddRow();
    void onDeleteRow();

private:
    void updateStatsLabel();

    QLineEdit* filterEdit_ = nullptr;
    QLabel* fileLabel_ = nullptr;
    QLabel* statsLabel_ = nullptr;
    QTableWidget* table_ = nullptr;
    QString currentPath_;
};

} // namespace coollbm::gui
