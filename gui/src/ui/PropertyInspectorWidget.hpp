#pragma once

#include "model/ResultCatalog.hpp"
#include "model/SimulationModel.hpp"
#include "runner/PluginEcosystem.hpp"
#include "runner/SolverController.hpp"
#include "viz/VtkSceneWidget.hpp"

#include <QColor>
#include <QLabel>
#include <QString>
#include <QTableWidget>
#include <QVector>
#include <QWidget>

#include <array>
#include <functional>
#include <optional>

namespace coollbm::gui {

// Authentic Simcenter STAR-CCM+ 2-column Property Grid ("Property | Value")
// exposing 100% of CoolLBM's .coollbm deck parameters plus Scenes, Displayers,
// Derived Parts, Plots, Plugins, and Parametric Study controls.
class PropertyInspectorWidget : public QWidget {
    Q_OBJECT

public:
    explicit PropertyInspectorWidget(QWidget* parent = nullptr);

    void setContextData(const QVector<LoadedFieldInfo>& fields, const QVector<DiscoveredPlugin>& plugins);
    void setLiveTelemetry(const LiveTelemetry& sample);
    void clearLiveTelemetry();
    void setCheckpointInfo(const CheckpointInfo& info);
    void setActiveNestingBoxGizmo(int index) { activeNestingBoxGizmoIndex_ = index; }
    void inspectNode(const QString& nodeKey, const SimulationModel& model);
    QString currentNodeKey() const { return currentNodeKey_; }

signals:
    void modelEdited(const SimulationModel& updatedModel,
                     const QString& undoDescription,
                     bool rebuildScenes);
    void selectModelsRequested();
    void addGeometryRequested(const QString& kind);
    void removeGeometryRequested(int index);
    void addNestingBoxRequested();
    void fitNestingBoxToGeometryRequested(int geomIndex);
    void moveNestingBoxRequested(int index, int delta);
    void removeNestingBoxRequested(int index);
    void nestingBoxGizmoToggled(int index, bool enabled);
    void addDerivedPartRequested(const QString& kindName);
    void removeDerivedPartRequested(const QString& partId);
    void addProbeRequested(bool isLine);
    void removeProbeRequested(int index);
    void addAcousticMicrophoneRequested(const QString& kind);
    void removeAcousticMicrophoneRequested(int index);
    void addAcousticObserverRequested(const QString& kind);
    void removeAcousticObserverRequested(int index);
    void newSceneRequested(const QString& kind);
    void openSceneRequested(const QString& sceneId);
    void deleteSceneRequested(const QString& sceneId);
    void addDisplayerRequested(const QString& sceneId, const QString& kindName);
    void removeDisplayerRequested(const QString& sceneId, const QString& displayerId);
    void openPlotRequested(const QString& plotId);
    void captureCameraPresetRequested(const QString& name);
    void applyCameraPresetRequested(int index);
    void deleteCameraPresetRequested(int index);
    void importColorMapRequested();
    void editColorMapsRequested(const QString& preferredName);
    void editDisplayerLegendRequested(const QString& sceneId, const QString& displayerId);
    void applyPercentileRangeRequested(const QString& sceneId, const QString& displayerId, double lowPct, double highPct);
    void discoverPluginsRequested();
    void runPluginJobRequested(const PluginJobSpec& job);
    void runParametricBatchRequested();
    void exportHpcRequested();
    void openToolTabRequested(const QString& toolKey);
    void evaluateReportRequested(const QString& reportId);
    void addFieldFunctionRequested();
    void editFieldFunctionRequested(const QString& fnId);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    void resetGrid(const QString& title);
    int appendRow(const QString& label, QWidget* editor);
    void addSection(const QString& sectionTitle);
    void addReadOnly(const QString& label, const QString& value, const QColor& textColor = QColor());
    void addText(const QString& label, const QString& value, std::function<void(const QString&)> onChanged);
    void addBool(const QString& label, bool value, std::function<void(bool)> onChanged);
    void addCombo(const QString& label, const QStringList& items, int currentIndex, std::function<void(int)> onChanged);
    void addEditableCombo(const QString& label, const QStringList& items, const QString& currentText, std::function<void(const QString&)> onChanged);
    void addDouble(const QString& label, double value, double lo, double hi, int decimals, double step, const QString& suffix, std::function<void(double)> onChanged);
    void addInt(const QString& label, int value, int lo, int hi, const QString& suffix, std::function<void(int)> onChanged);
    void addOptionalDouble(const QString& label, const std::optional<double>& optVal, double defaultVal, double lo, double hi, int decimals, const QString& suffix, std::function<void(std::optional<double>)> onChanged);
    void addVec3(const QString& label, const std::array<double, 3>& value, int decimals, std::function<void(std::array<double, 3>)> onChanged);
    void addUint3(const QString& label, const std::array<std::uint32_t, 3>& value, int lo, int hi, std::function<void(std::array<std::uint32_t, 3>)> onChanged);
    void addFile(const QString& label, const QString& path, const QString& filter, std::function<void(const QString&)> onChanged);
    void addColor(const QString& label, const QColor& color, std::function<void(const QColor&)> onChanged);
    void addColorMap(const QString& label, const QString& currentMap, std::function<void(const QString&)> onChanged);
    void addPicker(const QString& label, const QString& displayText, const QString& tooltip, std::function<void()> onTrigger);

    QStringList allFieldFunctionNames() const;
    QString formatPartRefsSummary(const QStringList& refs) const;

    QLabel* titleLabel_ = nullptr;
    QTableWidget* grid_ = nullptr;
    bool resizingSplit_ = false;
    int resizeStartX_ = 0;
    int resizeStartCol0_ = 138;

    QString currentNodeKey_;
    SimulationModel model_;
    QVector<LoadedFieldInfo> availableFields_;
    QVector<DiscoveredPlugin> discoveredPlugins_;
    bool hasLiveTelemetry_ = false;
    LiveTelemetry lastTelemetry_;
    CheckpointInfo checkpointInfo_;
    int activeNestingBoxGizmoIndex_ = -1;
};

} // namespace coollbm::gui
