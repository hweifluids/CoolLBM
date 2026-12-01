#pragma once

#include "app/Preferences.hpp"
#include "model/SimulationModel.hpp"
#include "runner/HpcExporter.hpp"
#include "runner/UpdateManager.hpp"
#include "viz/FieldExporter.hpp"
#include "viz/PlotWidget.hpp"

#include <QDialog>
#include <QStringList>
#include <functional>

namespace coollbm::gui {

class CaseTemplateDialog : public QDialog {
    Q_OBJECT

public:
    explicit CaseTemplateDialog(QWidget* parent = nullptr);
    CaseTemplateKind selectedTemplate() const { return selected_; }

private:
    CaseTemplateKind selected_ = CaseTemplateKind::EmptySimulation;
};

// Authentic Simcenter STAR-CCM+ "Select Models" dialog for Physics Continua.
class SelectModelsDialog : public QDialog {
    Q_OBJECT

public:
    explicit SelectModelsDialog(const coollbm::generic::CoolLBMDeck& deck, QWidget* parent = nullptr);
    coollbm::generic::CoolLBMDeck updatedDeck() const { return working_; }

private:
    coollbm::generic::CoolLBMDeck working_;
};

// Authentic STAR-CCM+ Part Selection dialog for Scene Displayers.
class PartPickerDialog : public QDialog {
    Q_OBJECT

public:
    explicit PartPickerDialog(const SimulationModel& model,
                              const QStringList& selectedRefs,
                              QWidget* parent = nullptr);
    QStringList selectedPartRefs() const { return selected_; }

private:
    QStringList selected_;
};

class PreferencesDialog : public QDialog {
    Q_OBJECT

public:
    explicit PreferencesDialog(const AppPreferences& current,
                               std::function<void(ThemeMode, FontDensity)> livePreviewCallback,
                               QWidget* parent = nullptr);
    AppPreferences resultPreferences() const { return working_; }

private:
    AppPreferences working_;
};

class UpdateDialog : public QDialog {
    Q_OBJECT

public:
    explicit UpdateDialog(UpdateManager* manager,
                          const QString& feedUrl,
                          const QString& updatesRoot,
                          QWidget* parent = nullptr);

private:
    UpdateManager* manager_ = nullptr;
    QString updatesRoot_;
    UpdateManifestInfo lastInfo_;
};

class HpcExportDialog : public QDialog {
    Q_OBJECT

public:
    explicit HpcExportDialog(const SimulationModel& model, QWidget* parent = nullptr);
    HpcExportOptions options() const { return opts_; }

private:
    HpcExportOptions opts_;
};

class FlowFieldExportDialog : public QDialog {
    Q_OBJECT

public:
    explicit FlowFieldExportDialog(vtkDataSet* dataset,
                                   const QString& defaultBaseName,
                                   int totalLoadedFrames,
                                   const QString& defaultDirectory,
                                   std::function<void(bool, const double[6])> previewBoxCallback,
                                   QWidget* parent = nullptr);
    ~FlowFieldExportDialog() override;

    FieldExportOptions options() const { return opts_; }
    void applyBoundingBoxPreset(const std::array<double, 6>& bounds,
                                bool computeVorticity = false,
                                bool computeQCriterion = false);

private:
    FieldExportOptions opts_;
    std::function<void(bool, const double[6])> previewBoxCallback_;
    std::function<void(const std::array<double, 6>&, bool, bool)> applyPresetFn_;
};

struct ClearSolutionOptions {
    bool clearFields = true;
    bool clearCheckpoints = true;
    bool clearMonitors = true;
    bool clearConsole = false;
};

class ClearSolutionDialog : public QDialog {
    Q_OBJECT

public:
    explicit ClearSolutionDialog(bool hasCheckpoint,
                                 std::uint64_t checkpointStep,
                                 bool externalResultsDir,
                                 QWidget* parent = nullptr);

    ClearSolutionOptions options() const { return opts_; }

private:
    ClearSolutionOptions opts_;
};

class AboutCoolLbmDialog : public QDialog {
    Q_OBJECT

public:
    explicit AboutCoolLbmDialog(ThemeMode mode, const QString& solverInfoText, QWidget* parent = nullptr);
};

class SpectralAnalysisDialog : public QDialog {
    Q_OBJECT

public:
    explicit SpectralAnalysisDialog(const QVector<PlotSeries>& availableSeries,
                                    double defaultDtScale,
                                    double defaultRefLength,
                                    double defaultRefVelocity,
                                    ThemeMode themeMode,
                                    QWidget* parent = nullptr);
};

class CustomFieldFunctionDialog : public QDialog {
    Q_OBJECT

public:
    explicit CustomFieldFunctionDialog(const UserFieldFunctionSpec& initial,
                                       const QStringList& knownDatasetFields = {},
                                       QWidget* parent = nullptr);
    UserFieldFunctionSpec resultSpec() const { return spec_; }

private:
    UserFieldFunctionSpec spec_;
};

class CompareSolutionsDialog : public QDialog {
    Q_OBJECT

public:
    explicit CompareSolutionsDialog(const QString& currentFieldPath,
                                    const QString& timeAveragePath,
                                    QWidget* parent = nullptr);
    QString datasetAPath() const { return pathA_; }
    QString datasetBPath() const { return pathB_; }

private:
    QString pathA_;
    QString pathB_;
};

} // namespace coollbm::gui
