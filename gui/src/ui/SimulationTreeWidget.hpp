#pragma once

#include "app/ThemeManager.hpp"
#include "model/SimulationModel.hpp"

#include <QLineEdit>
#include <QStyledItemDelegate>
#include <QTreeWidget>
#include <QWidget>

namespace coollbm::gui {

class OutlineTreeWidget : public QTreeWidget {
    Q_OBJECT

public:
    explicit OutlineTreeWidget(QWidget* parent = nullptr);
    void setGuideColors(const QColor& guideColor, const QColor& arrowColor);

protected:
    void drawBranches(QPainter* painter, const QRect& rect, const QModelIndex& index) const override;

private:
    QColor guideColor_ = QColor("#b3c5cd");
    QColor arrowColor_ = QColor("#6e7b83");
};

class ContentSelectionTreeDelegate : public QStyledItemDelegate {
    Q_OBJECT

public:
    explicit ContentSelectionTreeDelegate(QObject* parent = nullptr);
    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
};

class SimulationTreeWidget : public QWidget {
    Q_OBJECT

public:
    explicit SimulationTreeWidget(QWidget* parent = nullptr);

    void applyTheme(ThemeMode mode);
    void rebuildFromModel(const SimulationModel& model, const QString& preserveNodeKey = QString());
    QString selectedNodeKey() const;
    void selectNodeByKey(const QString& nodeKey);
    QStringList allNodeKeys() const;

signals:
    void nodeSelected(const QString& nodeKey);
    void addGeometryRequested(const QString& kind); // "Box", "Sphere", "Cylinder", "Stl"
    void removeGeometryRequested(int index);
    void addDerivedPartRequested(const QString& kindName);
    void removeDerivedPartRequested(const QString& partId);
    void toggleDerivedPartVisibilityRequested(const QString& partId, bool visible);
    void addProbeRequested(bool isLine);
    void removeProbeRequested(int index);

private slots:
    void onFilterTextChanged(const QString& text);
    void onCurrentItemChanged(QTreeWidgetItem* current, QTreeWidgetItem* previous);
    void onItemChanged(QTreeWidgetItem* item, int column);
    void onContextMenu(const QPoint& pos);

private:
    QTreeWidgetItem* makeNode(QTreeWidgetItem* parent,
                              const QString& label,
                              const QString& nodeKey,
                              const QIcon& icon,
                              const QString& badge = QString());
    bool filterRecursive(QTreeWidgetItem* item, const QString& needle);
    QTreeWidgetItem* findItemByKey(QTreeWidgetItem* root, const QString& key) const;
    void collectKeysRecursive(QTreeWidgetItem* item, QStringList& out) const;

    QLineEdit* filterEdit_ = nullptr;
    OutlineTreeWidget* tree_ = nullptr;
    ThemeMode themeMode_ = ThemeMode::Siemens;
    bool rebuilding_ = false;
};

} // namespace coollbm::gui
