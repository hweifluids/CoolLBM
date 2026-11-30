#pragma once

#include "model/SimulationModel.hpp"
#include "runner/PluginEcosystem.hpp"
#include "viz/VtkSceneWidget.hpp"

#include <QLabel>
#include <QScrollArea>
#include <QString>
#include <QVBoxLayout>
#include <QVector>
#include <QWidget>

namespace coollbm::gui {

class PropertyInspectorWidget : public QWidget {
    Q_OBJECT

public:
    explicit PropertyInspectorWidget(QWidget* parent = nullptr);

    void setContextData(const QVector<LoadedFieldInfo>& fields, const QVector<DiscoveredPlugin>& plugins);
    void inspectNode(const QString& nodeKey, const SimulationModel& model);
    QString currentNodeKey() const { return currentNodeKey_; }

signals:
    void modelEdited(const SimulationModel& updatedModel,
                     const QString& undoDescription,
                     bool rebuildPreview,
                     bool rebuildDerived);
    void addGeometryRequested(const QString& kind);
    void removeGeometryRequested(int index);
    void addDerivedPartRequested(const QString& kindName);
    void removeDerivedPartRequested(const QString& partId);
    void addProbeRequested(bool isLine);
    void removeProbeRequested(int index);
    void captureCameraPresetRequested(const QString& name);
    void applyCameraPresetRequested(int index);
    void deleteCameraPresetRequested(int index);
    void importColorMapRequested();
    void discoverPluginsRequested();
    void runPluginJobRequested(const PluginJobSpec& job);
    void runParametricBatchRequested();
    void switchWorkspaceTabRequested(const QString& tabKey);

private:
    void clearBody();

    QLabel* headerTitle_ = nullptr;
    QLabel* headerSubtitle_ = nullptr;
    QScrollArea* scrollArea_ = nullptr;
    QWidget* bodyWidget_ = nullptr;
    QVBoxLayout* bodyLayout_ = nullptr;

    QString currentNodeKey_;
    SimulationModel model_;
    QVector<LoadedFieldInfo> availableFields_;
    QVector<DiscoveredPlugin> discoveredPlugins_;
};

} // namespace coollbm::gui
