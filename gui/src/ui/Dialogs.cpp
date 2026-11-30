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
#include <QSpinBox>
#include <QTabWidget>
#include <QVBoxLayout>

namespace coollbm::gui {

// ---------------------------------------------------------------------------
// CaseTemplateDialog
// ---------------------------------------------------------------------------
CaseTemplateDialog::CaseTemplateDialog(QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("New CoolLBM Simulation - Template Gallery"));
    resize(620, 400);

    auto* root = new QVBoxLayout(this);
    auto* hdr = new QLabel(QStringLiteral("Select a production-ready CoolLBM template to initialize your simulation:"), this);
    hdr->setStyleSheet(QStringLiteral("font-weight: 600;"));
    root->addWidget(hdr);

    auto* list = new QListWidget(this);
    struct Entry { CaseTemplateKind kind; QString title; QString desc; };
    const QVector<Entry> entries = {
        {CaseTemplateKind::LidDrivenCavity3D,
         QStringLiteral("3D Lid-Driven Cavity (Benchmark)"),
         QStringLiteral("64x64x64 lattice benchmark, moving top lid, center slice + live probe, fast GPU validation.")},
        {CaseTemplateKind::CylinderWakeNestedIbmParticles,
         QStringLiteral("Cylinder Wake - Vertical Nesting + SurfaceIBM + Particles"),
         QStringLiteral("SI external flow over a SurfaceIBM cylinder with 2-level vertical nesting, wake probe, and Lagrangian tracers.")},
        {CaseTemplateKind::TurbulentChannelWallModel,
         QStringLiteral("Turbulent Channel Flow - Smagorinsky LES + Wall Model"),
         QStringLiteral("Periodic channel driven by body force with Smagorinsky-Lilly LES, equilibrium log-law wall model, and TKE statistics.")},
        {CaseTemplateKind::RayleighBenardThermal,
         QStringLiteral("Rayleigh-Benard Natural Convection (Thermal D3Q7)"),
         QStringLiteral("Coupled momentum + D3Q7 thermal energy transport with Boussinesq buoyancy and heated bottom plate.")},
        {CaseTemplateKind::BluffBodyAerodynamics,
         QStringLiteral("Bluff-Body Aerodynamics - Smagorinsky LES + Sponge"),
         QStringLiteral("External bluff-body flow with buffer nudging, top sponge damping, line wake rake, and time-averaged stats.")}
    };

    for (const auto& e : entries) {
        auto* item = new QListWidgetItem(QStringLiteral("%1\n%2").arg(e.title, e.desc));
        item->setData(Qt::UserRole, static_cast<int>(e.kind));
        list->addItem(item);
    }
    list->setCurrentRow(0);
    root->addWidget(list, 1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    buttons->button(QDialogButtonBox::Ok)->setText(QStringLiteral("Create Simulation"));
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
// PreferencesDialog (includes ALL 9 StreamCenter+ color themes!)
// ---------------------------------------------------------------------------
PreferencesDialog::PreferencesDialog(const AppPreferences& current,
                                     std::function<void(ThemeMode, FontDensity)> livePreviewCallback,
                                     QWidget* parent)
    : QDialog(parent)
    , working_(current) {
    setWindowTitle(QStringLiteral("CoolLBM Preferences"));
    resize(660, 500);

    auto* root = new QVBoxLayout(this);
    auto* tabs = new QTabWidget(this);
    root->addWidget(tabs, 1);

    // Tab 1: Appearance (All 9 StreamCenter+ palettes)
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
    appForm->addRow(QStringLiteral("Color Theme (9 Presets)"), themeCombo);

    auto* fontCombo = new QComboBox(appTab);
    fontCombo->addItems({ThemeManager::fontDensityName(FontDensity::Compact),
                         ThemeManager::fontDensityName(FontDensity::Small),
                         ThemeManager::fontDensityName(FontDensity::Normal),
                         ThemeManager::fontDensityName(FontDensity::Large)});
    fontCombo->setCurrentIndex(static_cast<int>(working_.fontDensity));
    appForm->addRow(QStringLiteral("UI Font Density"), fontCombo);

    auto* nativeChk = new QCheckBox(QStringLiteral("Use Native OS Window Frame (requires restart)"), appTab);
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

    // Tab 2: Rendering & Performance
    auto* perfTab = new QWidget(this);
    auto* perfForm = new QFormLayout(perfTab);
    auto* cacheSpin = new QSpinBox(perfTab);
    cacheSpin->setRange(128, 16384);
    cacheSpin->setSingleStep(128);
    cacheSpin->setSuffix(QStringLiteral(" MiB"));
    cacheSpin->setValue(working_.viewerDataCacheMiB);
    connect(cacheSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.viewerDataCacheMiB = v; });
    perfForm->addRow(QStringLiteral("3D Viewer LRU Dataset Cache"), cacheSpin);

    auto* osprayChk = new QCheckBox(QStringLiteral("Enable Intel OSPRay Pathtracer by default"), perfTab);
    osprayChk->setEnabled(COOLLBM_HAS_OSPRAY != 0);
    osprayChk->setChecked(working_.enableOsprayRayTracing);
    connect(osprayChk, &QCheckBox::toggled, this, [this](bool on) { working_.enableOsprayRayTracing = on; });
    perfForm->addRow(osprayChk);

    auto* sppSpin = new QSpinBox(perfTab);
    sppSpin->setRange(1, 64);
    sppSpin->setValue(working_.ospraySamplesPerPixel);
    connect(sppSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.ospraySamplesPerPixel = v; });
    perfForm->addRow(QStringLiteral("Default OSPRay Samples/Pixel"), sppSpin);

    auto* telSpin = new QSpinBox(perfTab);
    telSpin->setRange(100, 10000);
    telSpin->setSingleStep(100);
    telSpin->setSuffix(QStringLiteral(" ms"));
    telSpin->setValue(working_.telemetryIntervalMs);
    connect(telSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.telemetryIntervalMs = v; });
    perfForm->addRow(QStringLiteral("Solver Telemetry Interval"), telSpin);

    auto* hwSpin = new QSpinBox(perfTab);
    hwSpin->setRange(500, 10000);
    hwSpin->setSingleStep(250);
    hwSpin->setSuffix(QStringLiteral(" ms"));
    hwSpin->setValue(working_.performanceRefreshMs);
    connect(hwSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.performanceRefreshMs = v; });
    perfForm->addRow(QStringLiteral("Hardware Monitor Refresh"), hwSpin);
    tabs->addTab(perfTab, QStringLiteral("Rendering & Telemetry"));

    // Tab 3: Solver, Plugins & Updates
    auto* ecoTab = new QWidget(this);
    auto* ecoForm = new QFormLayout(ecoTab);
    auto makePathRow = [&](const QString& initVal, bool dirMode, std::function<void(const QString&)> setter) {
        auto* w = new QWidget(ecoTab);
        auto* h = new QHBoxLayout(w);
        h->setContentsMargins(0, 0, 0, 0);
        auto* edit = new QLineEdit(initVal, w);
        auto* btn = new QPushButton(QStringLiteral("Browse..."), w);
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
    ecoForm->addRow(QStringLiteral("CoolLBM Solver Override"),
                    makePathRow(working_.solverExecutableOverride, false, [this](const QString& s) { working_.solverExecutableOverride = s; }));
    ecoForm->addRow(QStringLiteral("MPI Launcher (mpiexec)"),
                    makePathRow(working_.mpiExecPath, false, [this](const QString& s) { working_.mpiExecPath = s; }));
    ecoForm->addRow(QStringLiteral("FFmpeg Executable"),
                    makePathRow(working_.ffmpegPath, false, [this](const QString& s) { working_.ffmpegPath = s; }));

    auto* pluginEdit = new QPlainTextEdit(working_.pluginSearchPaths.join('\n'), ecoTab);
    pluginEdit->setMaximumHeight(95);
    connect(pluginEdit, &QPlainTextEdit::textChanged, this, [this, pluginEdit]() {
        working_.pluginSearchPaths = pluginEdit->toPlainText().split('\n', Qt::SkipEmptyParts);
    });
    ecoForm->addRow(QStringLiteral("Plugin Search Paths\n(one per line)"), pluginEdit);

    auto* feedEdit = new QLineEdit(working_.updateFeedUrl, ecoTab);
    connect(feedEdit, &QLineEdit::textChanged, this, [this](const QString& s) { working_.updateFeedUrl = s.trimmed(); });
    ecoForm->addRow(QStringLiteral("Update Manifest URL"), feedEdit);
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
    setWindowTitle(QStringLiteral("CoolLBM Software Updates (A/B Verified)"));
    resize(560, 400);

    auto* root = new QVBoxLayout(this);
    const SlotStatusInfo slot = UpdateManager::readSlotStatus(updatesRoot_);
    auto* slotLabel = new QLabel(
        QStringLiteral("Installed Version: %1  |  Active Slot: %2  |  Previous Slot: %3")
            .arg(QStringLiteral(COOLLBM_GUI_VERSION),
                 slot.activeSlot,
                 slot.previousSlot.isEmpty() ? QStringLiteral("None") : slot.previousSlot),
        this);
    slotLabel->setStyleSheet(QStringLiteral("font-weight: 600;"));
    root->addWidget(slotLabel);

    auto* statusLbl = new QLabel(QStringLiteral("Click 'Check for Updates' to query the release feed."), this);
    statusLbl->setWordWrap(true);
    root->addWidget(statusLbl);

    auto* notesBox = new QPlainTextEdit(this);
    notesBox->setReadOnly(true);
    notesBox->setPlaceholderText(QStringLiteral("Release notes and verification telemetry will appear here..."));
    root->addWidget(notesBox, 1);

    auto* prog = new QProgressBar(this);
    prog->setRange(0, 100);
    prog->setValue(0);
    root->addWidget(prog);

    auto* row = new QHBoxLayout();
    auto* checkBtn = new QPushButton(QStringLiteral("Check for Updates"), this);
    auto* dlBtn = new QPushButton(QStringLiteral("Download & Stage to A/B Slot"), this);
    auto* rbBtn = new QPushButton(QStringLiteral("Rollback Slot"), this);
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
        statusLbl->setText(QStringLiteral("Downloading and verifying SHA-256 + Authenticode..."));
        manager_->downloadAndStage(lastInfo_, updatesRoot_);
    });
    connect(rbBtn, &QPushButton::clicked, this, [this, statusLbl, slotLabel]() {
        SlotStatusInfo rolled;
        QString msg;
        if (UpdateManager::rollbackToPreviousSlot(updatesRoot_, rolled, msg)) {
            statusLbl->setText(msg);
            slotLabel->setText(QStringLiteral("Installed Version: %1  |  Active Slot: %2  |  Previous Slot: %3")
                                   .arg(QStringLiteral(COOLLBM_GUI_VERSION), rolled.activeSlot, rolled.previousSlot));
        } else {
            statusLbl->setText(msg);
        }
    });
    connect(closeBtn, &QPushButton::clicked, this, &QDialog::accept);

    connect(manager_, &UpdateManager::checkFinished, this, [this, statusLbl, notesBox, dlBtn](bool ok, const UpdateManifestInfo& info, const QString& err) {
        if (!ok) {
            statusLbl->setText(QStringLiteral("Update check failed: %1").arg(err));
            return;
        }
        lastInfo_ = info;
        if (info.updateAvailable) {
            statusLbl->setText(QStringLiteral("Update available: %1 (current %2)").arg(info.latestVersion, info.currentVersion));
            dlBtn->setEnabled(!info.downloadUrl.isEmpty());
        } else {
            statusLbl->setText(QStringLiteral("CoolLBM %1 is up to date (latest: %2).").arg(info.currentVersion, info.latestVersion));
            dlBtn->setEnabled(false);
        }
        notesBox->setPlainText(info.releaseNotes.isEmpty() ? QStringLiteral("No release notes provided.") : info.releaseNotes);
    });
    connect(manager_, &UpdateManager::downloadProgress, this, [prog](qint64 rec, qint64 tot) {
        if (tot > 0) prog->setValue(static_cast<int>(100 * rec / tot));
    });
    connect(manager_, &UpdateManager::stageFinished, this, [statusLbl, slotLabel, rbBtn](bool ok, const SlotStatusInfo& s, const QString& msg) {
        statusLbl->setText(msg);
        if (ok) {
            slotLabel->setText(QStringLiteral("Installed Version: %1  |  Active Slot: %2  |  Previous Slot: %3")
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
    setWindowTitle(QStringLiteral("Export HPC Cluster Bundle (Slurm / PBS / MPI)"));
    resize(540, 380);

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
    auto* browseBtn = new QPushButton(QStringLiteral("Browse..."), dirRow);
    dh->addWidget(dirEdit, 1);
    dh->addWidget(browseBtn);
    connect(browseBtn, &QPushButton::clicked, this, [this, dirEdit]() {
        const QString d = QFileDialog::getExistingDirectory(this, QStringLiteral("Select HPC Bundle Directory"));
        if (!d.isEmpty()) dirEdit->setText(d);
    });
    form->addRow(QStringLiteral("Output Bundle Directory"), dirRow);

    auto* jobEdit = new QLineEdit(opts_.jobName, this);
    auto* partEdit = new QLineEdit(opts_.partition, this);
    auto* acctEdit = new QLineEdit(opts_.account, this);
    auto* wallEdit = new QLineEdit(opts_.walltime, this);
    auto* nodesSpin = new QSpinBox(this); nodesSpin->setRange(1, 256); nodesSpin->setValue(opts_.nodes);
    auto* gpuSpin = new QSpinBox(this); gpuSpin->setRange(1, 16); gpuSpin->setValue(opts_.gpusPerNode);
    auto* binEdit = new QLineEdit(opts_.remoteBinary, this);
    auto* modEdit = new QLineEdit(opts_.moduleCommands, this);
    auto* copyChk = new QCheckBox(QStringLiteral("Copy external STL/profile/seed assets into bundle"), this);
    copyChk->setChecked(true);

    form->addRow(QStringLiteral("Job Name"), jobEdit);
    form->addRow(QStringLiteral("Partition / Queue"), partEdit);
    form->addRow(QStringLiteral("Account (optional)"), acctEdit);
    form->addRow(QStringLiteral("Walltime (HH:MM:SS)"), wallEdit);
    form->addRow(QStringLiteral("Nodes"), nodesSpin);
    form->addRow(QStringLiteral("GPUs / MPI Ranks per Node"), gpuSpin);
    form->addRow(QStringLiteral("Remote CoolLBM Binary"), binEdit);
    form->addRow(QStringLiteral("Environment Module Cmds"), modEdit);
    form->addRow(copyChk);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    buttons->button(QDialogButtonBox::Ok)->setText(QStringLiteral("Export HPC Bundle"));
    root->addWidget(buttons);

    connect(buttons, &QDialogButtonBox::accepted, this, [this, dirEdit, jobEdit, partEdit, acctEdit, wallEdit, nodesSpin, gpuSpin, binEdit, modEdit, copyChk]() {
        opts_.targetDir = dirEdit->text().trimmed();
        if (opts_.targetDir.isEmpty()) {
            QMessageBox::warning(this, QStringLiteral("Export Directory"), QStringLiteral("Please choose a target directory."));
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
    resize(540, 360);

    const ThemeSpec spec = ThemeManager::spec(mode);
    const bool dark = spec.window.lightness() < 128;

    auto* root = new QVBoxLayout(this);
    auto* banner = new QLabel(this);
    banner->setPixmap(VectorIcons::appLogoBanner(500, 128, dark ? QColor("#eef5fa") : QColor("#122634"), spec.highlight));
    root->addWidget(banner);

    auto* info = new QLabel(
        QStringLiteral("<b>CoolLBM Desktop %1</b><br>"
                       "Commercial C++20 / Qt6 / VTK 9.3 Lattice Boltzmann CFD & Post-Processing Workbench.<br>"
                       "Zero-Python native runtime | SurfaceIBM | Vertical Nesting | Smagorinsky-Lilly LES + Wall Model | "
                       "Lagrangian Particles | Intel OSPRay + OIDN (%2) | StreamCenter+ Plugin Ecosystem.")
            .arg(QStringLiteral(COOLLBM_GUI_VERSION),
                 COOLLBM_HAS_OSPRAY ? QStringLiteral("Enabled") : QStringLiteral("OpenGL2")),
        this);
    info->setWordWrap(true);
    root->addWidget(info);

    auto* solverBox = new QPlainTextEdit(this);
    solverBox->setReadOnly(true);
    solverBox->setMaximumHeight(110);
    solverBox->setPlainText(solverInfoText.isEmpty() ? QStringLiteral("Solver binary info not yet queried.") : solverInfoText);
    root->addWidget(solverBox);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok, this);
    root->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
}

} // namespace coollbm::gui
