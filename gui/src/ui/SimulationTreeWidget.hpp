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
    void drawRow(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
    void drawBranches(QPainter* painter, const QRect& rect, const QModelIndex& index) const override;

private:
    QColor guideColor_ = QColor("#b3c5cd");
    QColor arrowColor_ = QColor("#6e7b83");
};

class ContentSelectionTreeDelegate : public QStyledItemDelegate {
    Q_OBJECT

public:
    explicit ContentSelectionTreeDelegate(QObject* parent = nullptr);
    void setSelectionStyle(const QColor& bg, const QColor& border, const QColor& text);
    QSize sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const override;
    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;

private:
    QColor selBg_ = QColor("#dff0f5");
    QColor selBorder_ = QColor("#017ca3");
    QColor selText_ = QColor("#203743");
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
    void showSearchFilter();
    void applyFilterText(const QString& text);

signals:
    void nodeSelected(const QString& nodeKey);
    void nodeActivated(const QString& nodeKey); // double-click to open Scene/Plot/Select Models/etc.
    void nodeRenamed(const QString& nodeKey, const QString& newName);

    void validateSimulationRequested();
    void previewGridRequested();
    void clearSolutionRequested();
    void restartFromZeroRequested();
    void selectModelsRequested();
    void addGeometryRequested(const QString& kind); // "Box", "Sphere", "Cylinder", "Stl"
    void removeGeometryRequested(int index);
    void addNestingBoxRequested();
    void fitNestingBoxToGeometryRequested(int geomIndex);
    void moveNestingBoxRequested(int index, int delta);
    void removeNestingBoxRequested(int index);

    void addDerivedPartRequested(const QString& kindName);
    void removeDerivedPartRequested(const QString& partId);
    void addProbeRequested(bool isLine);
    void removeProbeRequested(int index);
    void addAcousticMicrophoneRequested(const QString& kind); // "Point", "Line", "Circle"
    void removeAcousticMicrophoneRequested(int index);
    void addAcousticObserverRequested(const QString& kind);   // "Point", "Line", "Circle"
    void removeAcousticObserverRequested(int index);

    void addReportRequested(const QString& kindName);
    void evaluateAllReportsRequested();
    void evaluateReportRequested(const QString& reportId);
    void removeReportRequested(const QString& reportId);

    void addFieldFunctionRequested();
    void editFieldFunctionRequested(const QString& fnId);
    void removeFieldFunctionRequested(const QString& fnId);

    void newSceneRequested(const QString& kind); // "Geometry", "Scalar", "Vector", "Empty"
    void deleteSceneRequested(const QString& sceneId);
    void openSceneRequested(const QString& sceneId);
    void resetSceneCameraRequested(const QString& sceneId);
    void saveSceneImageRequested(const QString& sceneId);
    void exportFlowFieldRequested();

    void addDisplayerRequested(const QString& sceneId, const QString& kindName);
    void removeDisplayerRequested(const QString& sceneId, const QString& displayerId);
    void duplicateDisplayerRequested(const QString& sceneId, const QString& displayerId);
    void selectDisplayerPartsRequested(const QString& sceneId, const QString& displayerId);
    void editDisplayerLegendRequested(const QString& sceneId, const QString& displayerId);
    void toggleDisplayerVisibilityRequested(const QString& sceneId, const QString& displayerId, bool visible);

    void newPlotRequested(const QString& kindName);
    void deletePlotRequested(const QString& plotId);
    void openPlotRequested(const QString& plotId);

    void editColorMapsRequested();
    void importColorMapRequested();
    void captureCameraPresetRequested();
    void openToolTabRequested(const QString& toolKey);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private slots:
    void onCurrentItemChanged(QTreeWidgetItem* current, QTreeWidgetItem* previous);
    void onItemDoubleClicked(QTreeWidgetItem* item, int column);
    void onItemChanged(QTreeWidgetItem* item, int column);
    void onContextMenu(const QPoint& pos);

private:
    QTreeWidgetItem* makeNode(QTreeWidgetItem* parent,
                              const QString& label,
                              const QString& nodeKey,
                              const QIcon& icon);
    QTreeWidgetItem* findItemByKey(QTreeWidgetItem* root, const QString& key) const;
    void collectKeysRecursive(QTreeWidgetItem* item, QStringList& out) const;
    void saveExpandedKeys(QTreeWidgetItem* item, QSet<QString>& keys) const;
    void restoreExpandedKeys(QTreeWidgetItem* item, const QSet<QString>& keys);
    bool filterRecursive(QTreeWidgetItem* item, const QString& needle);
    void promptRenameSelected();

    QWidget* searchBar_ = nullptr;
    QLineEdit* searchEdit_ = nullptr;
    OutlineTreeWidget* tree_ = nullptr;
    ThemeMode themeMode_ = ThemeMode::Siemens;
    bool rebuilding_ = false;
    bool initializedExpansion_ = false;
};

} // namespace coollbm::gui
