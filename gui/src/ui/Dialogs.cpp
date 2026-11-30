#include "Dialogs.hpp"

#include "app/VectorIcons.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QRadioButton>
#include <QSpinBox>
#include <QTabWidget>
#include <QVBoxLayout>

namespace coollbm::gui {

// ---------------------------------------------------------------------------
// CaseTemplateDialog
// ---------------------------------------------------------------------------
CaseTemplateDialog::CaseTemplateDialog(QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("New Simulation"));
    resize(600, 380);

    auto* root = new QVBoxLayout(this);
    auto* hdr = new QLabel(QStringLiteral("Choose an empty simulation or reference template:"), this);
    hdr->setStyleSheet(QStringLiteral("font-weight: 600;"));
    root->addWidget(hdr);

    auto* list = new QListWidget(this);
    struct Entry { CaseTemplateKind kind; QString title; QString desc; };
    const QVector<Entry> entries = {
        {CaseTemplateKind::EmptySimulation,
         QStringLiteral("Empty Simulation (Clean STAR-CCM+ Start)"),
         QStringLiteral("Blank 1m x 1m x 1m SI domain with wall boundaries, Geometry Scene 1, and zero pre-baked derived parts.")},
        {CaseTemplateKind::LidDrivenCavity3D,
         QStringLiteral("3D Lid-Driven Cavity"),
         QStringLiteral("64x64x64 lattice benchmark, moving top wall, center velocity probe.")},
        {CaseTemplateKind::CylinderWakeNestedIbmParticles,
         QStringLiteral("Cylinder Wake (Vertical Nesting + SurfaceIBM + Particles)"),
         QStringLiteral("SI external flow over a SurfaceIBM cylinder with 2-level vertical nesting and RK4 Lagrangian tracers.")},
        {CaseTemplateKind::TurbulentChannelWallModel,
         QStringLiteral("Turbulent Channel Flow (Smagorinsky LES + Wall Model)"),
         QStringLiteral("Periodic channel with Smagorinsky-Lilly LES, equilibrium log-law wall model, and TKE statistics.")},
        {CaseTemplateKind::RayleighBenardThermal,
         QStringLiteral("Rayleigh-Benard Convection (Thermal D3Q7)"),
         QStringLiteral("Coupled momentum and D3Q7 thermal transport with Boussinesq buoyancy.")},
        {CaseTemplateKind::BluffBodyAerodynamics,
         QStringLiteral("Bluff-Body Aerodynamics (LES + Buffer & Sponge)"),
         QStringLiteral("External bluff-body flow with far-field buffer nudging, top sponge, wake line probe, and mean statistics.")}
    };

    for (const auto& e : entries) {
        auto* item = new QListWidgetItem(QStringLiteral("%1\n%2").arg(e.title, e.desc));
        item->setData(Qt::UserRole, static_cast<int>(e.kind));
        list->addItem(item);
    }
    list->setCurrentRow(0);
    root->addWidget(list, 1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    buttons->button(QDialogButtonBox::Ok)->setText(QStringLiteral("Create"));
    root->addWidget(buttons);

    connect(list, &QListWidget::currentRowChanged, this, [this, list](int row) {
        if (auto* it = list->item(row)) {
            selected_ = static_cast<CaseTemplateKind>(it->data(Qt::UserRole).toInt());
        }
    });
    connect(list, &QListWidget::itemDoubleClicked, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

// ---------------------------------------------------------------------------
// SelectModelsDialog (Authentic STAR-CCM+ Physics Continuum Model Selection)
// ---------------------------------------------------------------------------
SelectModelsDialog::SelectModelsDialog(const coollbm::generic::CoolLBMDeck& deck, QWidget* parent)
    : QDialog(parent)
    , working_(deck) {
    setWindowTitle(QStringLiteral("Physics 1 - Model Selection"));
    resize(640, 440);

    auto* root = new QVBoxLayout(this);
    auto* cols = new QHBoxLayout();
    root->addLayout(cols, 1);

    // Left column: Core Discretization & Units
    auto* leftCol = new QVBoxLayout();
    auto* discBox = new QGroupBox(QStringLiteral("Space, Time & Lattice"), this);
    auto* discForm = new QFormLayout(discBox);

    auto* spaceLbl = new QLabel(QStringLiteral("Three Dimensional (Required)"), discBox);
    auto* timeLbl = new QLabel(QStringLiteral("Explicit Unsteady LBM (Required)"), discBox);
    auto* velCombo = new QComboBox(discBox);
    velCombo->addItems({QStringLiteral("D3Q19 Momentum Lattice"), QStringLiteral("D3Q27 Momentum Lattice")});
    velCombo->setCurrentIndex(working_.velocity_set == Momentum_Lattice::Q27 ? 1 : 0);

    auto* ddfCombo = new QComboBox(discBox);
    ddfCombo->addItems({QStringLiteral("FP16C (Compressed 16-bit)"), QStringLiteral("FP16S (IEEE Half 16-bit)"), QStringLiteral("FP32 (Single Precision)")});
    ddfCombo->setCurrentIndex(working_.ddf_storage == DDF_Storage::FP16C ? 0
                                : (working_.ddf_storage == DDF_Storage::FP16S ? 1 : 2));

    auto* unitCombo = new QComboBox(discBox);
    unitCombo->addItems({QStringLiteral("Physical Units (SI)"), QStringLiteral("Lattice Units")});
    unitCombo->setCurrentIndex(working_.unit_mode == coollbm::generic::UnitMode::SI ? 0 : 1);

    discForm->addRow(QStringLiteral("Space"), spaceLbl);
    discForm->addRow(QStringLiteral("Time"), timeLbl);
    discForm->addRow(QStringLiteral("Momentum Set"), velCombo);
    discForm->addRow(QStringLiteral("DDF Storage"), ddfCombo);
    discForm->addRow(QStringLiteral("Unit System"), unitCombo);
    leftCol->addWidget(discBox);

    auto* turbBox = new QGroupBox(QStringLiteral("Viscous Regime & Wall Treatment"), this);
    auto* turbLay = new QVBoxLayout(turbBox);
    auto* radLam = new QRadioButton(QStringLiteral("Laminar (Direct LBM)"), turbBox);
    auto* radLes = new QRadioButton(QStringLiteral("Large Eddy Simulation (Smagorinsky-Lilly SGS)"), turbBox);
    radLam->setChecked(!working_.sgs.enabled);
    radLes->setChecked(working_.sgs.enabled);
    auto* chkWall = new QCheckBox(QStringLiteral("Equilibrium Log-Law Wall Model"), turbBox);
    chkWall->setChecked(working_.wall_model.enabled);
    turbLay->addWidget(radLam);
    turbLay->addWidget(radLes);
    turbLay->addWidget(chkWall);
    leftCol->addWidget(turbBox);
    leftCol->addStretch(1);
    cols->addLayout(leftCol, 1);

    // Right column: Optional Physical Models
    auto* rightCol = new QVBoxLayout();
    auto* optBox = new QGroupBox(QStringLiteral("Optional Models"), this);
    auto* optLay = new QVBoxLayout(optBox);

    auto* chkIbm = new QCheckBox(QStringLiteral("SurfaceIBM (Sharp-Interface Immersed Boundary)"), optBox);
    chkIbm->setChecked(working_.surface_ibm.enabled);

    auto* chkThermal = new QCheckBox(QStringLiteral("Thermal Energy Transport"), optBox);
    chkThermal->setChecked(working_.thermal_enabled);
    auto* thLatCombo = new QComboBox(optBox);
    thLatCombo->addItems({QStringLiteral("D3Q7 Thermal Lattice"), QStringLiteral("D3Q19 Thermal Lattice")});
    thLatCombo->setCurrentIndex(working_.thermal_lattice == Temperature_Lattice::Q19 ? 1 : 0);
    thLatCombo->setEnabled(working_.thermal_enabled);

    auto* chkBuoy = new QCheckBox(QStringLiteral("Boussinesq Buoyancy (auto-enables Thermal)"), optBox);
    chkBuoy->setChecked(working_.buoyancy);

    auto* chkParticles = new QCheckBox(QStringLiteral("Lagrangian Particle Advection (GPU)"), optBox);
    chkParticles->setChecked(working_.particles.enabled);

    auto* chkNesting = new QCheckBox(QStringLiteral("Conservative Vertical Grid Nesting (2:1)"), optBox);
    chkNesting->setChecked(working_.nesting_enabled);

    auto* chkStats = new QCheckBox(QStringLiteral("Welford Field Mean & Turbulence Statistics"), optBox);
    chkStats->setChecked(working_.statistics_enabled);

    optLay->addWidget(chkIbm);
    optLay->addWidget(chkThermal);
    optLay->addWidget(thLatCombo);
    optLay->addWidget(chkBuoy);
    optLay->addWidget(chkParticles);
    optLay->addWidget(chkNesting);
    optLay->addWidget(chkStats);
    optLay->addStretch(1);
    rightCol->addWidget(optBox);
    cols->addLayout(rightCol, 1);

    connect(chkThermal, &QCheckBox::toggled, this, [thLatCombo, chkBuoy](bool on) {
        thLatCombo->setEnabled(on);
        if (!on) chkBuoy->setChecked(false);
    });
    connect(chkBuoy, &QCheckBox::toggled, this, [chkThermal](bool on) {
        if (on && !chkThermal->isChecked()) chkThermal->setChecked(true);
    });

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    root->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::accepted, this, [this, velCombo, ddfCombo, unitCombo, radLes, chkWall, chkIbm, chkThermal, thLatCombo, chkBuoy, chkParticles, chkNesting, chkStats]() {
        working_.velocity_set = (velCombo->currentIndex() == 1) ? Momentum_Lattice::Q27 : Momentum_Lattice::Q19;
        working_.ddf_storage = (ddfCombo->currentIndex() == 0) ? DDF_Storage::FP16C
                                                               : (ddfCombo->currentIndex() == 1 ? DDF_Storage::FP16S : DDF_Storage::FP32);
        working_.unit_mode = (unitCombo->currentIndex() == 0) ? coollbm::generic::UnitMode::SI : coollbm::generic::UnitMode::Lattice;
        working_.sgs.enabled = radLes->isChecked();
        working_.wall_model.enabled = chkWall->isChecked();
        working_.surface_ibm.enabled = chkIbm->isChecked();
        working_.thermal_enabled = chkThermal->isChecked();
        working_.thermal_lattice = (thLatCombo->currentIndex() == 1) ? Temperature_Lattice::Q19 : Temperature_Lattice::Q7;
        working_.buoyancy = chkBuoy->isChecked();
        working_.particles.enabled = chkParticles->isChecked();
        working_.nesting_enabled = chkNesting->isChecked();
        working_.statistics_enabled = chkStats->isChecked();
        accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

// ---------------------------------------------------------------------------
// PartPickerDialog (STAR-CCM+ Displayer Parts Selection)
// ---------------------------------------------------------------------------
PartPickerDialog::PartPickerDialog(const SimulationModel& model,
                                   const QStringList& selectedRefs,
                                   QWidget* parent)
    : QDialog(parent)
    , selected_(selectedRefs) {
    setWindowTitle(QStringLiteral("Select Parts for Displayer"));
    resize(420, 420);

    auto* root = new QVBoxLayout(this);
    auto* list = new QListWidget(this);

    auto addEntry = [&](const QString& label, const QString& refKey) {
        auto* item = new QListWidgetItem(label, list);
        item->setData(Qt::UserRole, refKey);
        item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
        item->setCheckState(selectedRefs.contains(refKey) ? Qt::Checked : Qt::Unchecked);
    };

    addEntry(QStringLiteral("Regions / Fluid / Domain Surface (All Outer Faces)"), QStringLiteral("domain_surface"));
    addEntry(QStringLiteral("Regions / Fluid / Domain Outline"), QStringLiteral("domain_outline"));
    addEntry(QStringLiteral("Regions / Fluid / All Boundaries (Setup Preview)"), QStringLiteral("boundaries"));
    addEntry(QStringLiteral("Regions / Fluid / Immersed & Solid Geometry Parts"), QStringLiteral("geometries"));
    addEntry(QStringLiteral("Operations / Vertical Nesting Interface Planes"), QStringLiteral("nesting"));
    addEntry(QStringLiteral("Monitors / Point & Line Probes"), QStringLiteral("probes"));
    addEntry(QStringLiteral("Solvers / Lagrangian Particle Cloud"), QStringLiteral("particles"));

    for (const auto& p : model.derivedParts) {
        addEntry(QStringLiteral("Derived Parts / %1 (%2)").arg(p.name, derivedPartKindName(p.kind)),
                 QStringLiteral("derived:%1").arg(p.id));
    }

    root->addWidget(list, 1);
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    root->addWidget(buttons);

    connect(buttons, &QDialogButtonBox::accepted, this, [this, list]() {
        selected_.clear();
        for (int i = 0; i < list->count(); ++i) {
            auto* it = list->item(i);
            if (it->checkState() == Qt::Checked) {
                selected_.append(it->data(Qt::UserRole).toString());
            }
        }
        accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

// ---------------------------------------------------------------------------
// PreferencesDialog (ALL 9 StreamCenter+ palettes)
// ---------------------------------------------------------------------------
PreferencesDialog::PreferencesDialog(const AppPreferences& current,
                                     std::function<void(ThemeMode, FontDensity)> livePreviewCallback,
                                     QWidget* parent)
    : QDialog(parent)
    , working_(current) {
    setWindowTitle(QStringLiteral("Preferences"));
    resize(640, 460);

    auto* root = new QVBoxLayout(this);
    auto* tabs = new QTabWidget(this);
    root->addWidget(tabs, 1);

    auto* appTab = new QWidget(this);
    auto* appForm = new QFormLayout(appTab);
    auto* themeCombo = new QComboBox(appTab);
    const auto allThemes = ThemeManager::allThemes();
    int curThemeIdx = 0;
    for (int i = 0; i < allThemes.size(); ++i) {
        const ThemeSpec s = ThemeManager::spec(allThemes[i]);
        themeCombo->addItem(s.displayName, static_cast<int>(allThemes[i]));
        if (allThemes[i] == working_.themeMode) curThemeIdx = i;
    }
    themeCombo->setCurrentIndex(curThemeIdx);
    appForm->addRow(QStringLiteral("Theme"), themeCombo);

    auto* fontCombo = new QComboBox(appTab);
    fontCombo->addItems({ThemeManager::fontDensityName(FontDensity::Compact),
                         ThemeManager::fontDensityName(FontDensity::Small),
                         ThemeManager::fontDensityName(FontDensity::Normal),
                         ThemeManager::fontDensityName(FontDensity::Large)});
    fontCombo->setCurrentIndex(static_cast<int>(working_.fontDensity));
    appForm->addRow(QStringLiteral("Interface Font Size"), fontCombo);

    auto* nativeChk = new QCheckBox(QStringLiteral("Use Native OS Window Frame (restart required)"), appTab);
    nativeChk->setChecked(working_.useNativeWindowFrame);
    appForm->addRow(nativeChk);

    auto triggerLive = [this, themeCombo, fontCombo, livePreviewCallback]() {
        working_.themeMode = static_cast<ThemeMode>(themeCombo->currentData().toInt());
        working_.fontDensity = static_cast<FontDensity>(fontCombo->currentIndex());
        if (livePreviewCallback) livePreviewCallback(working_.themeMode, working_.fontDensity);
    };
    connect(themeCombo, &QComboBox::currentIndexChanged, this, [triggerLive](int) { triggerLive(); });
    connect(fontCombo, &QComboBox::currentIndexChanged, this, [triggerLive](int) { triggerLive(); });
    connect(nativeChk, &QCheckBox::toggled, this, [this](bool on) { working_.useNativeWindowFrame = on; });
    tabs->addTab(appTab, QStringLiteral("Appearance"));

    auto* perfTab = new QWidget(this);
    auto* perfForm = new QFormLayout(perfTab);
    auto* cacheSpin = new QSpinBox(perfTab);
    cacheSpin->setRange(128, 16384);
    cacheSpin->setSingleStep(128);
    cacheSpin->setSuffix(QStringLiteral(" MiB"));
    cacheSpin->setValue(working_.viewerDataCacheMiB);
    connect(cacheSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.viewerDataCacheMiB = v; });
    perfForm->addRow(QStringLiteral("Dataset LRU Cache"), cacheSpin);

    auto* osprayChk = new QCheckBox(QStringLiteral("Enable Intel OSPRay Pathtracer by default"), perfTab);
    osprayChk->setEnabled(COOLLBM_HAS_OSPRAY != 0);
    osprayChk->setChecked(working_.enableOsprayRayTracing);
    connect(osprayChk, &QCheckBox::toggled, this, [this](bool on) { working_.enableOsprayRayTracing = on; });
    perfForm->addRow(osprayChk);

    auto* sppSpin = new QSpinBox(perfTab);
    sppSpin->setRange(1, 64);
    sppSpin->setValue(working_.ospraySamplesPerPixel);
    connect(sppSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.ospraySamplesPerPixel = v; });
    perfForm->addRow(QStringLiteral("Default OSPRay SPP"), sppSpin);

    auto* telSpin = new QSpinBox(perfTab);
    telSpin->setRange(100, 10000);
    telSpin->setSingleStep(100);
    telSpin->setSuffix(QStringLiteral(" ms"));
    telSpin->setValue(working_.telemetryIntervalMs);
    connect(telSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.telemetryIntervalMs = v; });
    perfForm->addRow(QStringLiteral("Telemetry Interval"), telSpin);

    auto* hwSpin = new QSpinBox(perfTab);
    hwSpin->setRange(500, 10000);
    hwSpin->setSingleStep(250);
    hwSpin->setSuffix(QStringLiteral(" ms"));
    hwSpin->setValue(working_.performanceRefreshMs);
    connect(hwSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.performanceRefreshMs = v; });
    perfForm->addRow(QStringLiteral("Hardware Poll Interval"), hwSpin);
    tabs->addTab(perfTab, QStringLiteral("Rendering & Telemetry"));

    auto* ecoTab = new QWidget(this);
    auto* ecoForm = new QFormLayout(ecoTab);
    auto makePathRow = [&](const QString& initVal, bool dirMode, std::function<void(const QString&)> setter) {
        auto* w = new QWidget(ecoTab);
        auto* h = new QHBoxLayout(w);
        h->setContentsMargins(0, 0, 0, 0);
        auto* edit = new QLineEdit(initVal, w);
        auto* btn = new QPushButton(QStringLiteral("..."), w);
        btn->setFixedWidth(32);
        h->addWidget(edit, 1);
        h->addWidget(btn);
        connect(edit, &QLineEdit::textChanged, this, [setter](const QString& t) { setter(t.trimmed()); });
        connect(btn, &QPushButton::clicked, this, [this, edit, dirMode]() {
            const QString p = dirMode
                ? QFileDialog::getExistingDirectory(this, QStringLiteral("Select Directory"), edit->text())
                : QFileDialog::getOpenFileName(this, QStringLiteral("Select Executable"), edit->text());
            if (!p.isEmpty()) edit->setText(p);
        });
        return w;
    };
    ecoForm->addRow(QStringLiteral("CoolLBM Solver"),
                    makePathRow(working_.solverExecutableOverride, false, [this](const QString& s) { working_.solverExecutableOverride = s; }));
    ecoForm->addRow(QStringLiteral("MPI Launcher"),
                    makePathRow(working_.mpiExecPath, false, [this](const QString& s) { working_.mpiExecPath = s; }));
    ecoForm->addRow(QStringLiteral("FFmpeg"),
                    makePathRow(working_.ffmpegPath, false, [this](const QString& s) { working_.ffmpegPath = s; }));

    auto* pluginEdit = new QPlainTextEdit(working_.pluginSearchPaths.join('\n'), ecoTab);
    pluginEdit->setMaximumHeight(90);
    connect(pluginEdit, &QPlainTextEdit::textChanged, this, [this, pluginEdit]() {
        working_.pluginSearchPaths = pluginEdit->toPlainText().split('\n', Qt::SkipEmptyParts);
    });
    ecoForm->addRow(QStringLiteral("Plugin Search Paths"), pluginEdit);

    auto* feedEdit = new QLineEdit(working_.updateFeedUrl, ecoTab);
    connect(feedEdit, &QLineEdit::textChanged, this, [this](const QString& s) { working_.updateFeedUrl = s.trimmed(); });
    ecoForm->addRow(QStringLiteral("Update Feed URL"), feedEdit);
    tabs->addTab(ecoTab, QStringLiteral("Solver & Ecosystem"));

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    root->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, [this, current, livePreviewCallback]() {
        if (livePreviewCallback) livePreviewCallback(current.themeMode, current.fontDensity);
        reject();
    });
}

// ---------------------------------------------------------------------------
// UpdateDialog
// ---------------------------------------------------------------------------
UpdateDialog::UpdateDialog(UpdateManager* manager,
                           const QString& feedUrl,
                           const QString& updatesRoot,
                           QWidget* parent)
    : QDialog(parent)
    , manager_(manager)
    , updatesRoot_(updatesRoot) {
    setWindowTitle(QStringLiteral("Software Updates"));
    resize(540, 380);

    auto* root = new QVBoxLayout(this);
    const SlotStatusInfo slot = UpdateManager::readSlotStatus(updatesRoot_);
    auto* slotLabel = new QLabel(
        QStringLiteral("Version: %1  |  Active Slot: %2  |  Previous Slot: %3")
            .arg(QStringLiteral(COOLLBM_GUI_VERSION),
                 slot.activeSlot,
                 slot.previousSlot.isEmpty() ? QStringLiteral("None") : slot.previousSlot),
        this);
    slotLabel->setStyleSheet(QStringLiteral("font-weight: 600;"));
    root->addWidget(slotLabel);

    auto* statusLbl = new QLabel(QStringLiteral("Ready to check release feed."), this);
    statusLbl->setWordWrap(true);
    root->addWidget(statusLbl);

    auto* notesBox = new QPlainTextEdit(this);
    notesBox->setReadOnly(true);
    root->addWidget(notesBox, 1);

    auto* prog = new QProgressBar(this);
    prog->setRange(0, 100);
    prog->setValue(0);
    root->addWidget(prog);

    auto* row = new QHBoxLayout();
    auto* checkBtn = new QPushButton(QStringLiteral("Check"), this);
    auto* dlBtn = new QPushButton(QStringLiteral("Download & Stage"), this);
    auto* rbBtn = new QPushButton(QStringLiteral("Rollback"), this);
    auto* closeBtn = new QPushButton(QStringLiteral("Close"), this);
    dlBtn->setEnabled(false);
    rbBtn->setEnabled(!slot.previousSlot.isEmpty());
    row->addWidget(checkBtn);
    row->addWidget(dlBtn);
    row->addWidget(rbBtn);
    row->addStretch(1);
    row->addWidget(closeBtn);
    root->addLayout(row);

    connect(checkBtn, &QPushButton::clicked, this, [this, feedUrl, statusLbl]() {
        statusLbl->setText(QStringLiteral("Checking %1 ...").arg(feedUrl));
        manager_->checkForUpdates(feedUrl);
    });
    connect(dlBtn, &QPushButton::clicked, this, [this, statusLbl]() {
        statusLbl->setText(QStringLiteral("Downloading and verifying SHA-256 / Authenticode..."));
        manager_->downloadAndStage(lastInfo_, updatesRoot_);
    });
    connect(rbBtn, &QPushButton::clicked, this, [this, statusLbl, slotLabel]() {
        SlotStatusInfo rolled;
        QString msg;
        if (UpdateManager::rollbackToPreviousSlot(updatesRoot_, rolled, msg)) {
            statusLbl->setText(msg);
            slotLabel->setText(QStringLiteral("Version: %1  |  Active Slot: %2  |  Previous Slot: %3")
                                   .arg(QStringLiteral(COOLLBM_GUI_VERSION), rolled.activeSlot, rolled.previousSlot));
        } else {
            statusLbl->setText(msg);
        }
    });
    connect(closeBtn, &QPushButton::clicked, this, &QDialog::accept);

    connect(manager_, &UpdateManager::checkFinished, this, [this, statusLbl, notesBox, dlBtn](bool ok, const UpdateManifestInfo& info, const QString& err) {
        if (!ok) {
            statusLbl->setText(QStringLiteral("Check failed: %1").arg(err));
            return;
        }
        lastInfo_ = info;
        if (info.updateAvailable) {
            statusLbl->setText(QStringLiteral("Update available: %1 (installed %2)").arg(info.latestVersion, info.currentVersion));
            dlBtn->setEnabled(!info.downloadUrl.isEmpty());
        } else {
            statusLbl->setText(QStringLiteral("CoolLBM %1 is up to date.").arg(info.currentVersion));
            dlBtn->setEnabled(false);
        }
        notesBox->setPlainText(info.releaseNotes);
    });
    connect(manager_, &UpdateManager::downloadProgress, this, [prog](qint64 rec, qint64 tot) {
        if (tot > 0) prog->setValue(static_cast<int>(100 * rec / tot));
    });
    connect(manager_, &UpdateManager::stageFinished, this, [statusLbl, slotLabel, rbBtn](bool ok, const SlotStatusInfo& s, const QString& msg) {
        statusLbl->setText(msg);
        if (ok) {
            slotLabel->setText(QStringLiteral("Version: %1  |  Active Slot: %2  |  Previous Slot: %3")
                                   .arg(QStringLiteral(COOLLBM_GUI_VERSION), s.activeSlot, s.previousSlot));
            rbBtn->setEnabled(!s.previousSlot.isEmpty());
        }
    });
}

// ---------------------------------------------------------------------------
// HpcExportDialog
// ---------------------------------------------------------------------------
HpcExportDialog::HpcExportDialog(const SimulationModel& model, QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("Export HPC Cluster Bundle"));
    resize(520, 360);

    opts_.jobName = QString::fromStdString(model.deck.case_name);
    const int ranks = static_cast<int>(model.deck.gpu_split[0] * model.deck.gpu_split[1] * model.deck.gpu_split[2]);
    opts_.gpusPerNode = qMax(1, ranks);
    opts_.tasksPerNode = qMax(1, ranks);

    auto* root = new QVBoxLayout(this);
    auto* form = new QFormLayout();
    root->addLayout(form);

    auto* dirRow = new QWidget(this);
    auto* dh = new QHBoxLayout(dirRow);
    dh->setContentsMargins(0, 0, 0, 0);
    auto* dirEdit = new QLineEdit(dirRow);
    auto* browseBtn = new QPushButton(QStringLiteral("..."), dirRow);
    browseBtn->setFixedWidth(32);
    dh->addWidget(dirEdit, 1);
    dh->addWidget(browseBtn);
    connect(browseBtn, &QPushButton::clicked, this, [this, dirEdit]() {
        const QString d = QFileDialog::getExistingDirectory(this, QStringLiteral("Select Output Directory"));
        if (!d.isEmpty()) dirEdit->setText(d);
    });
    form->addRow(QStringLiteral("Target Directory"), dirRow);

    auto* jobEdit = new QLineEdit(opts_.jobName, this);
    auto* partEdit = new QLineEdit(opts_.partition, this);
    auto* acctEdit = new QLineEdit(opts_.account, this);
    auto* wallEdit = new QLineEdit(opts_.walltime, this);
    auto* nodesSpin = new QSpinBox(this); nodesSpin->setRange(1, 256); nodesSpin->setValue(opts_.nodes);
    auto* gpuSpin = new QSpinBox(this); gpuSpin->setRange(1, 16); gpuSpin->setValue(opts_.gpusPerNode);
    auto* binEdit = new QLineEdit(opts_.remoteBinary, this);
    auto* modEdit = new QLineEdit(opts_.moduleCommands, this);
    auto* copyChk = new QCheckBox(QStringLiteral("Copy external STL/profile/seed assets"), this);
    copyChk->setChecked(true);

    form->addRow(QStringLiteral("Job Name"), jobEdit);
    form->addRow(QStringLiteral("Partition / Queue"), partEdit);
    form->addRow(QStringLiteral("Account"), acctEdit);
    form->addRow(QStringLiteral("Walltime"), wallEdit);
    form->addRow(QStringLiteral("Nodes"), nodesSpin);
    form->addRow(QStringLiteral("GPUs / Ranks per Node"), gpuSpin);
    form->addRow(QStringLiteral("Remote Binary"), binEdit);
    form->addRow(QStringLiteral("Module Commands"), modEdit);
    form->addRow(copyChk);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    buttons->button(QDialogButtonBox::Ok)->setText(QStringLiteral("Export"));
    root->addWidget(buttons);

    connect(buttons, &QDialogButtonBox::accepted, this, [this, dirEdit, jobEdit, partEdit, acctEdit, wallEdit, nodesSpin, gpuSpin, binEdit, modEdit, copyChk]() {
        opts_.targetDir = dirEdit->text().trimmed();
        if (opts_.targetDir.isEmpty()) {
            QMessageBox::warning(this, QStringLiteral("Export"), QStringLiteral("Specify a target directory."));
            return;
        }
        opts_.jobName = jobEdit->text().trimmed();
        opts_.partition = partEdit->text().trimmed();
        opts_.account = acctEdit->text().trimmed();
        opts_.walltime = wallEdit->text().trimmed();
        opts_.nodes = nodesSpin->value();
        opts_.gpusPerNode = gpuSpin->value();
        opts_.tasksPerNode = gpuSpin->value();
        opts_.remoteBinary = binEdit->text().trimmed();
        opts_.moduleCommands = modEdit->text().trimmed();
        opts_.copyExternalAssets = copyChk->isChecked();
        accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

// ---------------------------------------------------------------------------
// AboutCoolLbmDialog
// ---------------------------------------------------------------------------
AboutCoolLbmDialog::AboutCoolLbmDialog(ThemeMode mode, const QString& solverInfoText, QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("About CoolLBM"));
    resize(520, 340);

    const ThemeSpec spec = ThemeManager::spec(mode);
    const bool dark = spec.window.lightness() < 128;

    auto* root = new QVBoxLayout(this);
    auto* banner = new QLabel(this);
    banner->setPixmap(VectorIcons::appLogoBanner(480, 96, dark ? QColor("#eef5fa") : QColor("#122634"), spec.highlight));
    root->addWidget(banner);

    auto* info = new QLabel(
        QStringLiteral("<b>CoolLBM %1</b><br>"
                       "C++20 / Qt 6 / VTK 9.3 Lattice Boltzmann CFD Workbench.<br>"
                       "SurfaceIBM | Vertical Nesting | Smagorinsky-Lilly LES | Equilibrium Wall Model | "
                       "Lagrangian Particles | Rendering: %2.")
            .arg(QStringLiteral(COOLLBM_GUI_VERSION),
                 COOLLBM_HAS_OSPRAY ? QStringLiteral("OpenGL2 + Intel OSPRay / OIDN") : QStringLiteral("OpenGL2")),
        this);
    info->setWordWrap(true);
    root->addWidget(info);

    auto* solverBox = new QPlainTextEdit(this);
    solverBox->setReadOnly(true);
    solverBox->setMaximumHeight(110);
    solverBox->setPlainText(solverInfoText.isEmpty() ? QStringLiteral("Solver binary not detected.") : solverInfoText);
    root->addWidget(solverBox);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok, this);
    root->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
}

} // namespace coollbm::gui
