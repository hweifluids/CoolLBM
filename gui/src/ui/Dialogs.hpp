#pragma once

#include "app/Preferences.hpp"
#include "model/SimulationModel.hpp"
#include "runner/HpcExporter.hpp"
#include "runner/UpdateManager.hpp"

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

class AboutCoolLbmDialog : public QDialog {
    Q_OBJECT

public:
    explicit AboutCoolLbmDialog(ThemeMode mode, const QString& solverInfoText, QWidget* parent = nullptr);
};

} // namespace coollbm::gui
