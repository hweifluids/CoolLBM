#pragma once

#include "model/SimulationModel.hpp"
#include "runner/PluginEcosystem.hpp"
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
    void inspectNode(const QString& nodeKey, const SimulationModel& model);
    QString currentNodeKey() const { return currentNodeKey_; }

signals:
    void modelEdited(const SimulationModel& updatedModel,
                     const QString& undoDescription,
                     bool rebuildScenes);
    void selectModelsRequested();
    void addGeometryRequested(const QString& kind);
    void removeGeometryRequested(int index);
    void addDerivedPartRequested(const QString& kindName);
    void removeDerivedPartRequested(const QString& partId);
    void addProbeRequested(bool isLine);
    void removeProbeRequested(int index);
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
    void discoverPluginsRequested();
    void runPluginJobRequested(const PluginJobSpec& job);
    void runParametricBatchRequested();
    void exportHpcRequested();
    void openToolTabRequested(const QString& toolKey);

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
    void addAction(const QString& label, const QString& buttonText, std::function<void()> onClick);

    QStringList allFieldFunctionNames() const;
    QString formatPartRefsSummary(const QStringList& refs) const;

    QLabel* titleLabel_ = nullptr;
    QTableWidget* grid_ = nullptr;

    QString currentNodeKey_;
    SimulationModel model_;
    QVector<LoadedFieldInfo> availableFields_;
    QVector<DiscoveredPlugin> discoveredPlugins_;
};

} // namespace coollbm::gui
