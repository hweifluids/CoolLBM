#include "MainWindow.hpp"

#include "app/CrashAndLog.hpp"
#include "model/ProjectArchive.hpp"
#include "model/RunTransaction.hpp"
#include "model/UndoCommands.hpp"
#include "ui/Dialogs.hpp"
#include "viz/ColorMapCatalog.hpp"

#include <QApplication>
#include <QCloseEvent>
#include <QDateTime>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QHBoxLayout>
#include <QKeySequence>
#include <QLabel>
#include <QMenuBar>
#include <QMessageBox>
#include <QPushButton>
#include <QSettings>
#include <QStandardPaths>
#include <QUuid>
#include <QVBoxLayout>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <windowsx.h>
#endif

namespace coollbm::gui {

namespace {

QWidget* wrapPanelFrame(const QString& objectName, QWidget* child, QWidget* parent) {
    auto* frame = new QFrame(parent);
    frame->setObjectName(objectName);
    frame->setFrameShape(QFrame::NoFrame);
    frame->setProperty("panelFrame", true);
    frame->setProperty("panelActive", false);
    auto* lay = new QVBoxLayout(frame);
    lay->setContentsMargins(1, 1, 1, 1);
    lay->setSpacing(0);
    lay->addWidget(child);
    return frame;
}

} // namespace

MainWindow::MainWindow(const AppPreferences& prefs, QWidget* parent)
    : QMainWindow(parent)
    , prefs_(prefs)
    , usingFramelessChrome_(!prefs.useNativeWindowFrame)
    , undoStack_(new QUndoStack(this))
    , solverController_(new SolverController(this))
    , pluginEcosystem_(new PluginEcosystem(this))
    , updateManager_(new UpdateManager(this))
    , toast_(new TransientNotification(this))
    , animTimer_(new QTimer(this)) {
    setObjectName(QStringLiteral("CoolLBMMainWindow"));
    resize(1460, 900);
    setMinimumSize(1024, 680);

    if (usingFramelessChrome_) {
        setWindowFlags(Qt::Window | Qt::FramelessWindowHint | Qt::WindowSystemMenuHint |
                       Qt::WindowMinMaxButtonsHint | Qt::WindowCloseButtonHint);
    }

    ensureWorkspaceDir();
    model_ = SimulationModel::createTemplate(CaseTemplateKind::LidDrivenCavity3D);

    setupMenus();
    setupWorkspaceLayout();
    wireSignals();
    applyThemeAndDensity(prefs_.themeMode, prefs_.fontDensity);
    restoreLayoutSettings();

    qApp->installEventFilter(this);
    printWelcomeBanner();
    refreshAllViews(true, true, QStringLiteral("monitors.diagnostics"));
    updateWindowTitleBadge();

    FramelessTitleBar::applyWindowsDwmFrame(this, usingFramelessChrome_);
    pluginEcosystem_->discoverAsync(prefs_.pluginSearchPaths);
}

MainWindow::~MainWindow() {
    saveLayoutSettings();
    qApp->removeEventFilter(this);
    projectLock_.reset();
    if (!workspaceDir_.isEmpty() && ProjectArchive::hasValidOwnershipMarker(workspaceDir_)) {
        ProjectArchive::removeOwnedCacheDirectory(workspaceDir_);
    }
}

void MainWindow::ensureWorkspaceDir() {
    if (!workspaceDir_.isEmpty() && QDir(workspaceDir_).exists()) return;
    QString err;
    workspaceDir_ = ProjectArchive::createOwnedCacheDirectory(
        QStringLiteral("untitled_session"), prefs_.cacheRootOverride, err);
    if (workspaceDir_.isEmpty()) {
        workspaceDir_ = QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation))
                            .filePath(QStringLiteral("workspaces/fallback"));
        QDir().mkpath(workspaceDir_);
    }
    RunTransaction::recoverPending(workspaceDir_);
}

void MainWindow::setupMenus() {
    fileMenu_ = new QMenu(QStringLiteral("File"), this);
    fileMenu_->addAction(QStringLiteral("New Simulation from Template..."), QKeySequence::New, this, &MainWindow::onNewProject);
    fileMenu_->addAction(QStringLiteral("Open Project / Deck..."), QKeySequence::Open, this, &MainWindow::onOpenProject);
    fileMenu_->addAction(QStringLiteral("Import .coollbm Deck..."), this, &MainWindow::onImportDeck);
    fileMenu_->addAction(QStringLiteral("Open Results Folder (output_manifest.json)..."), this, &MainWindow::onOpenResultsDirectory);
    recentMenu_ = fileMenu_->addMenu(QStringLiteral("Recent Projects"));
    for (const QString& r : prefs_.recentFiles) {
        recentMenu_->addAction(r, this, [this, r]() { openPath(r); });
    }
    fileMenu_->addSeparator();
    fileMenu_->addAction(QStringLiteral("Save Project (.clbm)"), QKeySequence::Save, this, &MainWindow::onSaveProject);
    fileMenu_->addAction(QStringLiteral("Save Project As..."), QKeySequence::SaveAs, this, &MainWindow::onSaveProjectAs);
    fileMenu_->addAction(QStringLiteral("Export Standalone .coollbm Deck..."), this, &MainWindow::onExportDeck);
    fileMenu_->addAction(QStringLiteral("Export HPC Cluster Bundle (Slurm / PBS / MPI)..."), this, &MainWindow::onExportHpcBundle);
    fileMenu_->addSeparator();
    fileMenu_->addAction(QStringLiteral("Preferences..."), QKeySequence::Preferences, this, &MainWindow::onPreferences);
    fileMenu_->addSeparator();
    fileMenu_->addAction(QStringLiteral("Exit CoolLBM"), QKeySequence::Quit, this, &QWidget::close);

    editMenu_ = new QMenu(QStringLiteral("Edit"), this);
    auto* actUndo = undoStack_->createUndoAction(this, QStringLiteral("Undo"));
    actUndo->setShortcut(QKeySequence::Undo);
    auto* actRedo = undoStack_->createRedoAction(this, QStringLiteral("Redo"));
    actRedo->setShortcut(QKeySequence::Redo);
    editMenu_->addAction(actUndo);
    editMenu_->addAction(actRedo);

    simMenu_ = new QMenu(QStringLiteral("Simulation"), this);
    simMenu_->addAction(QStringLiteral("Validate Setup"), QKeySequence(Qt::Key_F7), this, &MainWindow::onValidateSimulation);
    simMenu_->addAction(QStringLiteral("Run Simulation"), QKeySequence(Qt::Key_F5), this, &MainWindow::onRunSimulation);
    simMenu_->addAction(QStringLiteral("Pause / Resume"), QKeySequence(Qt::Key_F6), this, &MainWindow::onPauseResumeSimulation);
    simMenu_->addAction(QStringLiteral("Write Live Snapshot Now"), QKeySequence(Qt::Key_F8), this, &MainWindow::onSnapshotSimulation);
    simMenu_->addAction(QStringLiteral("Stop & Save Results"), QKeySequence(Qt::SHIFT | Qt::Key_F5), this, &MainWindow::onStopSimulation);
    simMenu_->addSeparator();
    simMenu_->addAction(QStringLiteral("Run Parametric Batch Queue"), this, &MainWindow::onRunParametricBatch);

    sceneMenu_ = new QMenu(QStringLiteral("Scene"), this);
    sceneMenu_->addAction(QStringLiteral("Reset Camera"), QKeySequence(Qt::Key_R), this, [this]() { sceneWidget_->resetCamera(); });
    for (const QString& v : {QStringLiteral("Iso"), QStringLiteral("+X"), QStringLiteral("-X"),
                             QStringLiteral("+Y"), QStringLiteral("-Y"), QStringLiteral("+Z"), QStringLiteral("-Z")}) {
        sceneMenu_->addAction(QStringLiteral("View %1").arg(v), this, [this, v]() { sceneWidget_->setStandardView(v); });
    }
    sceneMenu_->addSeparator();
    sceneMenu_->addAction(QStringLiteral("Capture PNG Screenshot..."), this, &MainWindow::onScreenshot);
    sceneMenu_->addAction(QStringLiteral("Export Animation (PNG / MP4 / GIF)..."), this, &MainWindow::onExportAnimation);
    sceneMenu_->addAction(QStringLiteral("Import ParaView ColorMaps.json..."), this, &MainWindow::onImportColorMap);

    ecoMenu_ = new QMenu(QStringLiteral("Ecosystem"), this);
    ecoMenu_->addAction(QStringLiteral("Scan StreamCenter+ & Solver Plugins"), this, [this]() {
        pluginEcosystem_->discoverAsync(prefs_.pluginSearchPaths);
        toast_->showMessage(QStringLiteral("Scanning plugin directories..."));
    });
    ecoMenu_->addAction(QStringLiteral("Open Plugins & StreamCenter+ Panel"), this, [this]() {
        simTree_->selectNodeByKey(QStringLiteral("tools.plugins"));
    });
    ecoMenu_->addAction(QStringLiteral("Export HPC Cluster Bundle..."), this, &MainWindow::onExportHpcBundle);

    viewMenu_ = new QMenu(QStringLiteral("View"), this);
    auto* themeSub = viewMenu_->addMenu(QStringLiteral("Color Theme (9 StreamCenter+ Presets)"));
    for (ThemeMode m : ThemeManager::allThemes()) {
        const ThemeSpec s = ThemeManager::spec(m);
        themeSub->addAction(s.displayName, this, [this, m]() {
            prefs_.themeMode = m;
            prefs_.save();
            applyThemeAndDensity(prefs_.themeMode, prefs_.fontDensity);
        });
    }
    viewMenu_->addSeparator();
    viewMenu_->addAction(QStringLiteral("Toggle Simulation Tree & Properties"), this, [this]() {
        leftVerticalSplitter_->setVisible(!leftVerticalSplitter_->isVisible());
    });
    viewMenu_->addAction(QStringLiteral("Toggle Output Console"), this, [this]() {
        consolePanelFrame_->setVisible(!consolePanelFrame_->isVisible());
    });

    helpMenu_ = new QMenu(QStringLiteral("Help"), this);
    helpMenu_->addAction(QStringLiteral("Check for Updates..."), this, &MainWindow::onCheckUpdates);
    helpMenu_->addAction(QStringLiteral("About CoolLBM"), this, &MainWindow::onAbout);
}

void MainWindow::setupWorkspaceLayout() {
    auto* central = new QWidget(this);
    auto* rootLay = new QVBoxLayout(central);
    rootLay->setContentsMargins(0, 0, 0, 0);
    rootLay->setSpacing(0);

    if (usingFramelessChrome_) {
        titleBar_ = new FramelessTitleBar(this);
        titleBar_->addMenuButton(QStringLiteral("File"), fileMenu_);
        titleBar_->addMenuButton(QStringLiteral("Edit"), editMenu_);
        titleBar_->addMenuButton(QStringLiteral("Simulation"), simMenu_);
        titleBar_->addMenuButton(QStringLiteral("Scene"), sceneMenu_);
        titleBar_->addMenuButton(QStringLiteral("Ecosystem"), ecoMenu_);
        titleBar_->addMenuButton(QStringLiteral("View"), viewMenu_);
        titleBar_->addMenuButton(QStringLiteral("Help"), helpMenu_);
        rootLay->addWidget(titleBar_);
    } else {
        menuBar()->addMenu(fileMenu_);
        menuBar()->addMenu(editMenu_);
        menuBar()->addMenu(simMenu_);
        menuBar()->addMenu(sceneMenu_);
        menuBar()->addMenu(ecoMenu_);
        menuBar()->addMenu(viewMenu_);
        menuBar()->addMenu(helpMenu_);
    }

    toolbar_ = new WorkflowToolbar(this);
    rootLay->addWidget(toolbar_);

    mainHorizontalSplitter_ = new QSplitter(Qt::Horizontal, central);
    mainHorizontalSplitter_->setHandleWidth(4);
    mainHorizontalSplitter_->setChildrenCollapsible(false);

    // Left column: STAR-CCM+ Simulation Tree (top) + Properties Inspector (bottom)
    leftVerticalSplitter_ = new QSplitter(Qt::Vertical, mainHorizontalSplitter_);
    leftVerticalSplitter_->setHandleWidth(4);
    simTree_ = new SimulationTreeWidget(leftVerticalSplitter_);
    inspector_ = new PropertyInspectorWidget(leftVerticalSplitter_);
    treePanelFrame_ = wrapPanelFrame(QStringLiteral("tree_panel"), simTree_, leftVerticalSplitter_);
    inspectorPanelFrame_ = wrapPanelFrame(QStringLiteral("properties_panel"), inspector_, leftVerticalSplitter_);
    leftVerticalSplitter_->addWidget(treePanelFrame_);
    leftVerticalSplitter_->addWidget(inspectorPanelFrame_);
    leftVerticalSplitter_->setSizes({420, 380});

    // Right column: Tabbed 3D Scene / Plots / Tables / TOML (top) + Output Console (bottom)
    rightVerticalSplitter_ = new QSplitter(Qt::Vertical, mainHorizontalSplitter_);
    rightVerticalSplitter_->setHandleWidth(4);

    workspaceTabs_ = new QTabWidget(rightVerticalSplitter_);
    workspaceTabs_->setObjectName(QStringLiteral("scene_tabs"));
    workspaceTabs_->setDocumentMode(true);

    sceneWidget_ = new VtkSceneWidget(workspaceTabs_);
    sceneWidget_->setDataCacheBudgetMiB(prefs_.viewerDataCacheMiB);
    workspaceTabs_->addTab(sceneWidget_, QStringLiteral("3D Scene"));

    residualPlot_ = new PlotWidget(QStringLiteral("Live Velocity Residual & Peak Speed"),
                                   QStringLiteral("Step"), QStringLiteral("Residual |du|"), workspaceTabs_);
    residualPlot_->setLogScaleY(true);
    workspaceTabs_->addTab(residualPlot_, QStringLiteral("Residuals"));

    throughputPlot_ = new PlotWidget(QStringLiteral("GPU Solver Throughput"),
                                     QStringLiteral("Step"), QStringLiteral("MLUPS / GB/s"), workspaceTabs_);
    workspaceTabs_->addTab(throughputPlot_, QStringLiteral("Throughput"));

    probePlot_ = new PlotWidget(QStringLiteral("Live Probe Velocity Magnitude"),
                                QStringLiteral("Time (s)"), QStringLiteral("|u|"), workspaceTabs_);
    workspaceTabs_->addTab(probePlot_, QStringLiteral("Probes"));

    tableWidget_ = new SpreadsheetWidget(workspaceTabs_);
    workspaceTabs_->addTab(tableWidget_, QStringLiteral("Data Table"));

    // Raw .coollbm Deck tab with Apply / Revert buttons
    auto* tomlTab = new QWidget(workspaceTabs_);
    auto* tomlLay = new QVBoxLayout(tomlTab);
    tomlLay->setContentsMargins(6, 6, 6, 6);
    tomlLay->setSpacing(6);
    auto* tomlBar = new QHBoxLayout();
    auto* tomlInfo = new QLabel(QStringLiteral("Canonical .coollbm TOML Deck (bidirectional sync with Simulation Tree)"), tomlTab);
    tomlInfo->setObjectName(QStringLiteral("mutedLabel"));
    auto* applyTomlBtn = new QPushButton(QStringLiteral("Apply TOML Changes to Model"), tomlTab);
    auto* revertTomlBtn = new QPushButton(QStringLiteral("Revert"), tomlTab);
    tomlBar->addWidget(tomlInfo, 1);
    tomlBar->addWidget(applyTomlBtn);
    tomlBar->addWidget(revertTomlBtn);
    tomlLay->addLayout(tomlBar);
    rawTomlEditor_ = new QPlainTextEdit(tomlTab);
    rawTomlEditor_->setFont(QFont(QStringLiteral("Consolas"), 10));
    rawTomlEditor_->setLineWrapMode(QPlainTextEdit::NoWrap);
    tomlLay->addWidget(rawTomlEditor_, 1);
    workspaceTabs_->addTab(tomlTab, QStringLiteral("Raw .coollbm"));
    connect(applyTomlBtn, &QPushButton::clicked, this, &MainWindow::onApplyRawToml);
    connect(revertTomlBtn, &QPushButton::clicked, this, &MainWindow::onRevertRawToml);

    workspacePanelFrame_ = wrapPanelFrame(QStringLiteral("viewport_card"), workspaceTabs_, rightVerticalSplitter_);
    rightVerticalSplitter_->addWidget(workspacePanelFrame_);

    // Output Console
    auto* consoleHost = new QWidget(rightVerticalSplitter_);
    auto* cLay = new QVBoxLayout(consoleHost);
    cLay->setContentsMargins(6, 4, 6, 4);
    cLay->setSpacing(4);
    auto* cHeader = new QHBoxLayout();
    auto* cTitle = new QLabel(QStringLiteral("Output Console"), consoleHost);
    cTitle->setStyleSheet(QStringLiteral("font-weight: 700; font-size: 11px;"));
    auto* cClear = new QPushButton(QStringLiteral("Clear"), consoleHost);
    cClear->setFixedHeight(22);
    cHeader->addWidget(cTitle);
    cHeader->addStretch(1);
    cHeader->addWidget(cClear);
    cLay->addLayout(cHeader);

    consoleOutput_ = new QPlainTextEdit(consoleHost);
    consoleOutput_->setObjectName(QStringLiteral("console_output"));
    consoleOutput_->setReadOnly(true);
    consoleOutput_->setMaximumBlockCount(10000);
    consoleOutput_->setFont(QFont(QStringLiteral("Consolas"), 9));
    cLay->addWidget(consoleOutput_, 1);
    connect(cClear, &QPushButton::clicked, consoleOutput_, &QPlainTextEdit::clear);

    consolePanelFrame_ = wrapPanelFrame(QStringLiteral("console_frame"), consoleHost, rightVerticalSplitter_);
    rightVerticalSplitter_->addWidget(consolePanelFrame_);
    rightVerticalSplitter_->setSizes({640, 170});

    mainHorizontalSplitter_->addWidget(leftVerticalSplitter_);
    mainHorizontalSplitter_->addWidget(rightVerticalSplitter_);
    mainHorizontalSplitter_->setSizes({350, 1100});
    rootLay->addWidget(mainHorizontalSplitter_, 1);

    setCentralWidget(central);

    statusBar_ = new RunStatusBar(this);
    statusBar_->setRefreshIntervalMs(prefs_.performanceRefreshMs);
    statusBar_->setWorkspacePath(workspaceDir_);
    setStatusBar(statusBar_);
}

void MainWindow::wireSignals() {
    if (titleBar_) {
        connect(titleBar_, &FramelessTitleBar::minimizeRequested, this, &QWidget::showMinimized);
        connect(titleBar_, &FramelessTitleBar::maximizeRestoreRequested, this, [this]() {
            if (isMaximized()) showNormal();
            else showMaximized();
        });
        connect(titleBar_, &FramelessTitleBar::closeRequested, this, &QWidget::close);
    }

    // Toolbar
    connect(toolbar_, &WorkflowToolbar::newProjectRequested, this, &MainWindow::onNewProject);
    connect(toolbar_, &WorkflowToolbar::openProjectRequested, this, &MainWindow::onOpenProject);
    connect(toolbar_, &WorkflowToolbar::saveProjectRequested, this, &MainWindow::onSaveProject);
    connect(toolbar_, &WorkflowToolbar::undoRequested, undoStack_, &QUndoStack::undo);
    connect(toolbar_, &WorkflowToolbar::redoRequested, undoStack_, &QUndoStack::redo);
    connect(toolbar_, &WorkflowToolbar::validateRequested, this, &MainWindow::onValidateSimulation);
    connect(toolbar_, &WorkflowToolbar::runRequested, this, &MainWindow::onRunSimulation);
    connect(toolbar_, &WorkflowToolbar::pauseResumeRequested, this, &MainWindow::onPauseResumeSimulation);
    connect(toolbar_, &WorkflowToolbar::snapshotRequested, this, &MainWindow::onSnapshotSimulation);
    connect(toolbar_, &WorkflowToolbar::stopRequested, this, &MainWindow::onStopSimulation);
    connect(toolbar_, &WorkflowToolbar::firstFrameRequested, this, [this]() { onFrameIndexSelected(0); });
    connect(toolbar_, &WorkflowToolbar::prevFrameRequested, this, [this]() { onFrameIndexSelected(qMax(0, currentFrameIndex_ - 1)); });
    connect(toolbar_, &WorkflowToolbar::playToggleRequested, this, &MainWindow::onPlayFramesToggled);
    connect(toolbar_, &WorkflowToolbar::nextFrameRequested, this, [this]() { onFrameIndexSelected(qMin(activeFieldFrames_.size() - 1, currentFrameIndex_ + 1)); });
    connect(toolbar_, &WorkflowToolbar::lastFrameRequested, this, [this]() { onFrameIndexSelected(activeFieldFrames_.size() - 1); });
    connect(toolbar_, &WorkflowToolbar::frameIndexSelected, this, &MainWindow::onFrameIndexSelected);
    connect(toolbar_, &WorkflowToolbar::cameraViewRequested, sceneWidget_, &VtkSceneWidget::setStandardView);
    connect(toolbar_, &WorkflowToolbar::quickAddDerivedPartRequested, this, &MainWindow::onAddDerivedPart);
    connect(toolbar_, &WorkflowToolbar::screenshotRequested, this, &MainWindow::onScreenshot);
    connect(toolbar_, &WorkflowToolbar::toggleLeftPaneRequested, this, [this]() {
        leftVerticalSplitter_->setVisible(!leftVerticalSplitter_->isVisible());
    });
    connect(toolbar_, &WorkflowToolbar::toggleConsoleRequested, this, [this]() {
        consolePanelFrame_->setVisible(!consolePanelFrame_->isVisible());
    });

    // Undo / Redo state tracking
    connect(undoStack_, &QUndoStack::canUndoChanged, this, [this]() {
        toolbar_->setUndoRedoState(undoStack_->canUndo(), undoStack_->canRedo());
    });
    connect(undoStack_, &QUndoStack::canRedoChanged, this, [this]() {
        toolbar_->setUndoRedoState(undoStack_->canUndo(), undoStack_->canRedo());
    });

    // Tree & Inspector
    connect(simTree_, &SimulationTreeWidget::nodeSelected, this, &MainWindow::onNodeSelected);
    connect(simTree_, &SimulationTreeWidget::addGeometryRequested, this, &MainWindow::onAddGeometry);
    connect(simTree_, &SimulationTreeWidget::removeGeometryRequested, this, &MainWindow::onRemoveGeometry);
    connect(simTree_, &SimulationTreeWidget::addDerivedPartRequested, this, &MainWindow::onAddDerivedPart);
    connect(simTree_, &SimulationTreeWidget::removeDerivedPartRequested, this, &MainWindow::onRemoveDerivedPart);
    connect(simTree_, &SimulationTreeWidget::toggleDerivedPartVisibilityRequested, this, &MainWindow::onToggleDerivedPartVisibility);
    connect(simTree_, &SimulationTreeWidget::addProbeRequested, this, &MainWindow::onAddProbe);
    connect(simTree_, &SimulationTreeWidget::removeProbeRequested, this, &MainWindow::onRemoveProbe);

    connect(inspector_, &PropertyInspectorWidget::modelEdited, this, &MainWindow::onModelEdited);
    connect(inspector_, &PropertyInspectorWidget::addGeometryRequested, this, &MainWindow::onAddGeometry);
    connect(inspector_, &PropertyInspectorWidget::removeGeometryRequested, this, &MainWindow::onRemoveGeometry);
    connect(inspector_, &PropertyInspectorWidget::addDerivedPartRequested, this, &MainWindow::onAddDerivedPart);
    connect(inspector_, &PropertyInspectorWidget::removeDerivedPartRequested, this, &MainWindow::onRemoveDerivedPart);
    connect(inspector_, &PropertyInspectorWidget::addProbeRequested, this, &MainWindow::onAddProbe);
    connect(inspector_, &PropertyInspectorWidget::removeProbeRequested, this, &MainWindow::onRemoveProbe);
    connect(inspector_, &PropertyInspectorWidget::captureCameraPresetRequested, this, &MainWindow::onCaptureCameraPreset);
    connect(inspector_, &PropertyInspectorWidget::applyCameraPresetRequested, this, &MainWindow::onApplyCameraPreset);
    connect(inspector_, &PropertyInspectorWidget::deleteCameraPresetRequested, this, &MainWindow::onDeleteCameraPreset);
    connect(inspector_, &PropertyInspectorWidget::importColorMapRequested, this, &MainWindow::onImportColorMap);
    connect(inspector_, &PropertyInspectorWidget::discoverPluginsRequested, this, [this]() {
        pluginEcosystem_->discoverAsync(prefs_.pluginSearchPaths);
    });
    connect(inspector_, &PropertyInspectorWidget::runPluginJobRequested, this, [this](const PluginJobSpec& job) {
        QString err;
        const QString resDir = model_.activeResultPath.isEmpty() ? workspaceDir_ : model_.activeResultPath;
        if (!pluginEcosystem_->runPluginJob(job, resDir, sceneWidget_->activeFieldPath(), workspaceDir_, err)) {
            QMessageBox::warning(this, QStringLiteral("Plugin Execution Error"), err);
        } else {
            toast_->showMessage(QStringLiteral("Launched plugin: %1").arg(job.solverName));
        }
    });
    connect(inspector_, &PropertyInspectorWidget::runParametricBatchRequested, this, &MainWindow::onRunParametricBatch);
    connect(inspector_, &PropertyInspectorWidget::switchWorkspaceTabRequested, this, [this](const QString& key) {
        if (key == QStringLiteral("plots.residuals")) workspaceTabs_->setCurrentWidget(residualPlot_);
        else if (key == QStringLiteral("plots.throughput")) workspaceTabs_->setCurrentWidget(throughputPlot_);
        else if (key == QStringLiteral("plots.probes")) workspaceTabs_->setCurrentWidget(probePlot_);
        else if (key == QStringLiteral("tools.tables")) workspaceTabs_->setCurrentWidget(tableWidget_);
        else if (key == QStringLiteral("tools.toml")) workspaceTabs_->setCurrentIndex(5);
        else workspaceTabs_->setCurrentWidget(sceneWidget_);
    });

    // VTK Scene feedback
    connect(sceneWidget_, &VtkSceneWidget::datasetLoaded, this, [this](const QString& path, const QVector<LoadedFieldInfo>& fields) {
        inspector_->setContextData(fields, pluginEcosystem_->plugins());
        sceneWidget_->rebuildDerivedParts(model_);
        appendConsole(QStringLiteral("[Scene] Loaded field %1 (%2 arrays).").arg(QFileInfo(path).fileName()).arg(fields.size()));
    });
    connect(sceneWidget_, &VtkSceneWidget::datasetLoadFailed, this, [this](const QString& path, const QString& err) {
        appendConsole(QStringLiteral("[Scene Error] Failed loading %1: %2").arg(path, err), true);
    });
    connect(sceneWidget_, &VtkSceneWidget::derivedPartPlaneEdited, this, [this](const QString& partId, const std::array<double, 3>& o, const std::array<double, 3>& n) {
        SimulationModel next = model_;
        for (auto& p : next.derivedParts) {
            if (p.id == partId) {
                p.planeOrigin = o;
                p.planeNormal = n;
                onModelEdited(next, QStringLiteral("Interactive Plane Drag"), false, true);
                break;
            }
        }
    });

    // SolverController live telemetry & lifecycle
    connect(solverController_, &SolverController::runStarted, this, [this](const QString& label, const QString&) {
        toolbar_->setSolverRunning(true, false);
        statusBar_->resetStages();
        statusBar_->updateStage(QStringLiteral("Preprocess"), QStringLiteral("running"));
        residualPlot_->clearSeries();
        throughputPlot_->clearSeries();
        probePlot_->clearSeries();
        toast_->showMessage(QStringLiteral("Simulation started: %1").arg(label));
    });
    connect(solverController_, &SolverController::stageChanged, statusBar_, &RunStatusBar::updateStage);
    connect(solverController_, &SolverController::progressUpdated, statusBar_, &RunStatusBar::updateProgress);
    connect(solverController_, &SolverController::telemetryReceived, this, [this](const LiveTelemetry& t) {
        statusBar_->updateTelemetry(t);
        if (t.residualU > 0.0) residualPlot_->appendPoint(QStringLiteral("Residual |du|"), static_cast<double>(t.step), t.residualU);
        residualPlot_->appendPoint(QStringLiteral("Max |u|"), static_cast<double>(t.step), qMax(1.0e-12, t.maxU));
        throughputPlot_->appendPoint(QStringLiteral("MLUPS"), static_cast<double>(t.step), t.mlups);
        throughputPlot_->appendPoint(QStringLiteral("Bandwidth (GB/s)"), static_cast<double>(t.step), t.bandwidthGbs);
        for (const auto& pr : t.probes) {
            probePlot_->appendPoint(pr.name, t.timeS, pr.magnitude);
        }
    });
    connect(solverController_, &SolverController::pauseStateChanged, this, [this](bool paused) {
        toolbar_->setSolverRunning(solverController_->isRunning(), paused);
        statusBar_->updateStage(QStringLiteral("Solve"), paused ? QStringLiteral("paused") : QStringLiteral("running"));
        toast_->showMessage(paused ? QStringLiteral("Simulation paused cleanly.") : QStringLiteral("Simulation resumed."));
    });
    connect(solverController_, &SolverController::snapshotReady, this, [this](const QString& stagingResultsDir) {
        loadResultsFromDir(stagingResultsDir, true);
        toast_->showMessage(QStringLiteral("Live snapshot loaded into 3D Scene."));
    });
    connect(solverController_, &SolverController::consoleLine, this, &MainWindow::appendConsole);
    connect(solverController_, &SolverController::runFinished, this, [this](bool ok, int, const QString& finalDir, const QString& msg) {
        toolbar_->setSolverRunning(false, false);
        statusBar_->setStatusSummary(msg);
        appendConsole(QStringLiteral("[CoolLBM] %1").arg(msg), !ok);
        toast_->showMessage(msg);
        if (ok && !finalDir.isEmpty()) {
            model_.activeResultPath = finalDir;
            loadResultsFromDir(finalDir, true);
        }
    });
    connect(solverController_, &SolverController::batchItemStatusChanged, this, [this](const QString& id, const QString& status, const QString& resDir) {
        for (auto& b : model_.batchCases) {
            if (b.id == id) {
                b.status = status;
                if (!resDir.isEmpty()) b.resultDir = resDir;
                break;
            }
        }
        if (inspector_->currentNodeKey() == QStringLiteral("tools.batch")) {
            inspector_->inspectNode(QStringLiteral("tools.batch"), model_);
        }
    });
    connect(solverController_, &SolverController::batchFinished, this, [this](int okCnt, int failCnt) {
        toast_->showMessage(QStringLiteral("Parametric batch finished: %1 completed, %2 failed.").arg(okCnt).arg(failCnt));
    });

    // Plugin ecosystem
    connect(pluginEcosystem_, &PluginEcosystem::discoveryFinished, this, [this](const QVector<DiscoveredPlugin>& plugins) {
        inspector_->setContextData(sceneWidget_->availableFields(), plugins);
        appendConsole(QStringLiteral("[Ecosystem] Discovered %1 compatible solver/post-processing plugin(s).").arg(plugins.size()));
        if (inspector_->currentNodeKey() == QStringLiteral("tools.plugins")) {
            inspector_->inspectNode(QStringLiteral("tools.plugins"), model_);
        }
    });
    connect(pluginEcosystem_, &PluginEcosystem::pluginConsoleLine, this, [this](const QString&, const QString& line, bool isErr) {
        appendConsole(line, isErr);
    });
    connect(pluginEcosystem_, &PluginEcosystem::pluginJobFinished, this, [this](const QString&, bool ok, int, const QString& msg) {
        appendConsole(QStringLiteral("[Plugin] %1").arg(msg), !ok);
        toast_->showMessage(msg);
    });

    // Animation timer
    animTimer_->setInterval(300);
    connect(animTimer_, &QTimer::timeout, this, &MainWindow::onAnimationTimerTick);
}

void MainWindow::applyThemeAndDensity(ThemeMode mode, FontDensity density) {
    ThemeManager::apply(*qApp, mode, density);
    if (titleBar_) titleBar_->applyTheme(mode);
    toolbar_->applyTheme(mode);
    statusBar_->applyTheme(mode);
    simTree_->applyTheme(mode);
    sceneWidget_->applyTheme(mode);
    residualPlot_->applyTheme(mode);
    throughputPlot_->applyTheme(mode);
    probePlot_->applyTheme(mode);
    simTree_->rebuildFromModel(model_, simTree_->selectedNodeKey());
}

void MainWindow::refreshAllViews(bool rebuildPreview, bool rebuildDerived, const QString& preserveNodeKey) {
    const QString keepKey = preserveNodeKey.isEmpty() ? simTree_->selectedNodeKey() : preserveNodeKey;
    simTree_->rebuildFromModel(model_, keepKey);
    inspector_->inspectNode(simTree_->selectedNodeKey(), model_);
    syncRawTomlView();
    if (rebuildPreview) {
        sceneWidget_->updateSetupPreview(model_);
    }
    sceneWidget_->applyVisualSettings(model_.visual);
    if (rebuildDerived) {
        sceneWidget_->rebuildDerivedParts(model_);
    }
    updateWindowTitleBadge();
}

void MainWindow::syncRawTomlView() {
    rawTomlEditor_->setPlainText(QString::fromStdString(coollbm::generic::format_coollbm_deck_toml(model_.deck)));
}

void MainWindow::onModelEdited(const SimulationModel& updated,
                               const QString& undoDescription,
                               bool rebuildPreview,
                               bool rebuildDerived) {
    const QJsonObject beforeJson = model_.toJson();
    const QJsonObject afterJson = updated.toJson();
    model_ = updated;
    setDirty(true);
    refreshAllViews(rebuildPreview, rebuildDerived);

    undoStack_->push(new SimulationSnapshotCommand(
        undoDescription,
        beforeJson,
        afterJson,
        [this, rebuildPreview, rebuildDerived](const QJsonObject& snapshot) {
            SimulationModel restored;
            QString err;
            if (SimulationModel::fromJson(snapshot, restored, err)) {
                model_ = restored;
                setDirty(true);
                refreshAllViews(rebuildPreview, rebuildDerived);
            }
        }));
}

void MainWindow::onNodeSelected(const QString& nodeKey) {
    inspector_->inspectNode(nodeKey, model_);
    if (nodeKey == QStringLiteral("plots.residuals")) workspaceTabs_->setCurrentWidget(residualPlot_);
    else if (nodeKey == QStringLiteral("plots.throughput")) workspaceTabs_->setCurrentWidget(throughputPlot_);
    else if (nodeKey == QStringLiteral("plots.probes")) workspaceTabs_->setCurrentWidget(probePlot_);
    else if (nodeKey == QStringLiteral("tools.tables")) workspaceTabs_->setCurrentWidget(tableWidget_);
    else if (nodeKey == QStringLiteral("tools.toml")) workspaceTabs_->setCurrentIndex(5);
    else if (nodeKey.startsWith(QStringLiteral("scenes.")) || nodeKey.startsWith(QStringLiteral("derived.")) ||
             nodeKey.startsWith(QStringLiteral("geom.")) || nodeKey.startsWith(QStringLiteral("bc."))) {
        workspaceTabs_->setCurrentWidget(sceneWidget_);
    }
}

void MainWindow::onApplyRawToml() {
    coollbm::generic::CoolLBMDeck parsed;
    std::string err;
    if (!coollbm::generic::parse_coollbm_deck_text(
            rawTomlEditor_->toPlainText().toStdString(), model_.deck.base_dir, parsed, err)) {
        QMessageBox::warning(this, QStringLiteral("TOML Syntax / Validation Error"), QString::fromStdString(err));
        return;
    }
    SimulationModel next = model_;
    next.deck = parsed;
    onModelEdited(next, QStringLiteral("Apply Raw .coollbm Edits"), true, true);
    toast_->showMessage(QStringLiteral("Applied TOML deck edits to Simulation Model."));
}

void MainWindow::onRevertRawToml() {
    syncRawTomlView();
}

void MainWindow::onNewProject() {
    if (!confirmDiscardChanges()) return;
    CaseTemplateDialog dlg(this);
    if (dlg.exec() != QDialog::Accepted) return;
    model_ = SimulationModel::createTemplate(dlg.selectedTemplate());
    currentProjectPath_.clear();
    undoStack_->clear();
    sceneWidget_->clearLoadedResults();
    activeFieldFrames_.clear();
    toolbar_->setFrameList({}, -1);
    setDirty(false);
    refreshAllViews(true, true, QStringLiteral("monitors.diagnostics"));
    toast_->showMessage(QStringLiteral("Created new simulation: %1").arg(QString::fromStdString(model_.deck.case_name)));
}

bool MainWindow::openPath(const QString& path) {
    const QFileInfo fi(path);
    if (!fi.exists()) {
        QMessageBox::warning(this, QStringLiteral("Open Failed"), QStringLiteral("File not found: %1").arg(path));
        return false;
    }
    QString err;
    if (fi.suffix().compare(QStringLiteral("clbm"), Qt::CaseInsensitive) == 0) {
        projectLock_.reset();
        const QString oldWs = workspaceDir_;
        QString extractedWs;
        SimulationModel loaded;
        std::unique_ptr<QLockFile> newLock;
        if (!ProjectArchive::loadProject(path, prefs_.cacheRootOverride, loaded, extractedWs, newLock, err)) {
            QMessageBox::warning(this, QStringLiteral("Open .clbm Error"), err);
            return false;
        }
        if (!oldWs.isEmpty() && oldWs != extractedWs && ProjectArchive::hasValidOwnershipMarker(oldWs)) {
            ProjectArchive::removeOwnedCacheDirectory(oldWs);
        }
        projectLock_ = std::move(newLock);
        workspaceDir_ = extractedWs;
        statusBar_->setWorkspacePath(workspaceDir_);
        model_ = loaded;
        currentProjectPath_ = path;
        undoStack_->clear();
        setDirty(false);
        prefs_.addRecentFile(path);
        prefs_.save();
        refreshAllViews(true, true, QStringLiteral("monitors.diagnostics"));
        const QString resDir = QDir(workspaceDir_).filePath(QStringLiteral("results"));
        if (QDir(resDir).exists()) loadResultsFromDir(resDir, true);
        toast_->showMessage(QStringLiteral("Opened project: %1").arg(fi.fileName()));
        return true;
    }
    // Otherwise open standalone .coollbm deck
    coollbm::generic::CoolLBMDeck deck;
    std::string deckErr;
    if (!coollbm::generic::parse_coollbm_deck(path.toStdString(), deck, deckErr)) {
        QMessageBox::warning(this, QStringLiteral("Import .coollbm Error"), QString::fromStdString(deckErr));
        return false;
    }
    model_ = SimulationModel{};
    model_.deck = deck;
    model_.syncDefaultDerivedPartsToDomain();
    currentProjectPath_.clear();
    undoStack_->clear();
    setDirty(true);
    refreshAllViews(true, true, QStringLiteral("monitors.diagnostics"));
    toast_->showMessage(QStringLiteral("Imported .coollbm deck: %1").arg(fi.fileName()));
    return true;
}

void MainWindow::onOpenProject() {
    if (!confirmDiscardChanges()) return;
    const QString path = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("Open CoolLBM Project or Deck"),
        QString(),
        QStringLiteral("CoolLBM Files (*.clbm *.coollbm);;CoolLBM Project (*.clbm);;CoolLBM Deck (*.coollbm)"));
    if (!path.isEmpty()) openPath(path);
}

void MainWindow::onImportDeck() {
    if (!confirmDiscardChanges()) return;
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Import Standalone .coollbm Deck"), QString(), QStringLiteral("CoolLBM Deck (*.coollbm *.toml)"));
    if (!path.isEmpty()) openPath(path);
}

void MainWindow::onSaveProject() {
    if (currentProjectPath_.isEmpty()) {
        onSaveProjectAs();
        return;
    }
    QString err;
    if (!ProjectArchive::saveProject(currentProjectPath_, model_, workspaceDir_, err)) {
        QMessageBox::warning(this, QStringLiteral("Save Project Error"), err);
        return;
    }
    setDirty(false);
    prefs_.addRecentFile(currentProjectPath_);
    prefs_.save();
    toast_->showMessage(QStringLiteral("Saved project: %1").arg(QFileInfo(currentProjectPath_).fileName()));
}

void MainWindow::onSaveProjectAs() {
    const QString suggested = currentProjectPath_.isEmpty()
        ? QString::fromStdString(model_.deck.case_name) + QStringLiteral(".clbm")
        : currentProjectPath_;
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Save CoolLBM Project Archive"), suggested, QStringLiteral("CoolLBM Project (*.clbm)"));
    if (path.isEmpty()) return;
    currentProjectPath_ = path.endsWith(QStringLiteral(".clbm"), Qt::CaseInsensitive) ? path : (path + QStringLiteral(".clbm"));
    onSaveProject();
}

void MainWindow::onExportDeck() {
    const QString path = QFileDialog::getSaveFileName(
        this,
        QStringLiteral("Export Standalone .coollbm Deck"),
        QString::fromStdString(model_.deck.case_name) + QStringLiteral(".coollbm"),
        QStringLiteral("CoolLBM Deck (*.coollbm)"));
    if (path.isEmpty()) return;
    std::string err;
    if (!coollbm::generic::write_coollbm_deck_toml(model_.deck, path.toStdString(), err)) {
        QMessageBox::warning(this, QStringLiteral("Export Deck Error"), QString::fromStdString(err));
        return;
    }
    toast_->showMessage(QStringLiteral("Exported .coollbm deck to %1").arg(QFileInfo(path).fileName()));
}

void MainWindow::onExportHpcBundle() {
    HpcExportDialog dlg(model_, this);
    if (dlg.exec() != QDialog::Accepted) return;
    QString summary, err;
    if (!HpcExporter::exportBundle(model_, dlg.options(), summary, err)) {
        QMessageBox::warning(this, QStringLiteral("HPC Export Error"), err);
        return;
    }
    appendConsole(QStringLiteral("[HPC] %1").arg(summary));
    toast_->showMessage(summary);
}

void MainWindow::onOpenResultsDirectory() {
    const QString dir = QFileDialog::getExistingDirectory(this, QStringLiteral("Select CoolLBM Results Directory"));
    if (dir.isEmpty()) return;
    model_.activeResultPath = dir;
    loadResultsFromDir(dir, true);
}

void MainWindow::loadResultsFromDir(const QString& dirPath, bool jumpToLatest) {
    if (!resultCatalog_.loadFromDirectory(dirPath)) {
        appendConsole(QStringLiteral("[Results] No VTK/VTKHDF/CSV outputs found in %1").arg(dirPath));
        return;
    }
    activeFieldFrames_ = resultCatalog_.fieldEntries();
    QStringList labels;
    for (const auto& e : activeFieldFrames_) labels << e.displayLabel;
    const int targetIdx = activeFieldFrames_.isEmpty() ? -1 : (jumpToLatest ? activeFieldFrames_.size() - 1 : 0);
    toolbar_->setFrameList(labels, targetIdx);
    if (targetIdx >= 0) {
        onFrameIndexSelected(targetIdx);
    }
    const auto particles = resultCatalog_.particleEntries();
    if (!particles.isEmpty()) {
        sceneWidget_->loadParticleFileAsync(particles.last().absolutePath);
    }
    const auto probes = resultCatalog_.probeCsvEntries();
    if (!probes.isEmpty()) {
        QString csvErr;
        tableWidget_->loadCsv(probes.first().absolutePath, csvErr);
    }
    appendConsole(QStringLiteral("[Results] Indexed %1 field frame(s), %2 particle frame(s), %3 CSV table(s) from %4.")
                      .arg(activeFieldFrames_.size())
                      .arg(particles.size())
                      .arg(probes.size())
                      .arg(dirPath));
}

void MainWindow::onFrameIndexSelected(int index) {
    if (index < 0 || index >= activeFieldFrames_.size()) return;
    currentFrameIndex_ = index;
    QStringList labels;
    for (const auto& e : activeFieldFrames_) labels << e.displayLabel;
    toolbar_->setFrameList(labels, currentFrameIndex_);
    sceneWidget_->loadFieldFileAsync(activeFieldFrames_[currentFrameIndex_].absolutePath);
}

void MainWindow::onPlayFramesToggled() {
    if (animTimer_->isActive()) {
        animTimer_->stop();
        toolbar_->setAnimationPlaying(false);
    } else if (activeFieldFrames_.size() > 1) {
        animTimer_->start();
        toolbar_->setAnimationPlaying(true);
    }
}

void MainWindow::onAnimationTimerTick() {
    if (activeFieldFrames_.isEmpty()) {
        animTimer_->stop();
        toolbar_->setAnimationPlaying(false);
        return;
    }
    const int next = (currentFrameIndex_ + 1) % activeFieldFrames_.size();
    onFrameIndexSelected(next);
}

void MainWindow::onValidateSimulation() {
    QString report, err;
    if (!solverController_->validateModel(model_, report, err)) {
        appendConsole(QStringLiteral("[Validation FAILED] %1").arg(err), true);
        QMessageBox::warning(this, QStringLiteral("Simulation Validation Failed"), err);
        return;
    }
    appendConsole(QStringLiteral("[Validation PASSED]\n%1").arg(report));
    toast_->showMessage(QStringLiteral("Simulation deck validated cleanly."));
}

void MainWindow::onRunSimulation() {
    QString err;
    if (!solverController_->startSingleRun(model_, workspaceDir_, prefs_, err)) {
        appendConsole(QStringLiteral("[Launch Error] %1").arg(err), true);
        QMessageBox::warning(this, QStringLiteral("Cannot Start Simulation"), err);
    }
}

void MainWindow::onPauseResumeSimulation() {
    if (solverController_->isPaused()) solverController_->resume();
    else solverController_->pause();
}

void MainWindow::onSnapshotSimulation() {
    solverController_->requestSnapshot();
}

void MainWindow::onStopSimulation() {
    if (solverController_->isRunning()) {
        solverController_->stopAndSave();
    }
}

void MainWindow::onRunParametricBatch() {
    QString err;
    if (!solverController_->startParametricBatch(model_, workspaceDir_, prefs_, err)) {
        QMessageBox::warning(this, QStringLiteral("Parametric Batch Error"), err);
    }
}

void MainWindow::onAddGeometry(const QString& kind) {
    SimulationModel next = model_;
    const SimulationDiagnostics d = next.computeDiagnostics();
    const double cx = next.deck.origin[0] + 0.5 * d.grid[0] * d.dx;
    const double cy = next.deck.origin[1] + 0.5 * d.grid[1] * d.dx;
    const double cz = next.deck.origin[2] + 0.5 * d.grid[2] * d.dx;
    const double scale = qMax(0.1, std::min({d.grid[0] * d.dx, d.grid[1] * d.dx, d.grid[2] * d.dx}) * 0.2);

    coollbm::generic::GeometrySpec g;
    if (kind == QStringLiteral("Stl")) {
        const QString stl = QFileDialog::getOpenFileName(this, QStringLiteral("Import STL Mesh"), QString(), QStringLiteral("STL Mesh (*.stl)"));
        if (stl.isEmpty()) return;
        g.kind = coollbm::generic::GeometryKind::Stl;
        g.name = QFileInfo(stl).completeBaseName().toStdString();
        g.file = stl.toStdString();
        g.surface_ibm = true;
        next.deck.surface_ibm.enabled = true;
    } else if (kind == QStringLiteral("Sphere")) {
        g.kind = coollbm::generic::GeometryKind::Sphere;
        g.name = QStringLiteral("Sphere_%1").arg(next.deck.geometries.size() + 1).toStdString();
        g.center = {cx, cy, cz};
        g.radius = scale * 0.5;
    } else if (kind == QStringLiteral("Cylinder")) {
        g.kind = coollbm::generic::GeometryKind::Cylinder;
        g.name = QStringLiteral("Cylinder_%1").arg(next.deck.geometries.size() + 1).toStdString();
        g.center = {cx, cy, cz};
        g.radius = scale * 0.4;
        g.height = scale * 1.5;
        g.axis = 'z';
    } else {
        g.kind = coollbm::generic::GeometryKind::Box;
        g.name = QStringLiteral("Box_%1").arg(next.deck.geometries.size() + 1).toStdString();
        g.center = {cx, cy, cz};
        g.size = {scale, scale, scale};
    }
    next.deck.geometries.push_back(g);
    onModelEdited(next, QStringLiteral("Add %1 Geometry").arg(kind), true, false);
    simTree_->selectNodeByKey(QStringLiteral("geom.item:%1").arg(model_.deck.geometries.size() - 1));
}

void MainWindow::onRemoveGeometry(int index) {
    if (index < 0 || index >= static_cast<int>(model_.deck.geometries.size())) return;
    SimulationModel next = model_;
    next.deck.geometries.erase(next.deck.geometries.begin() + index);
    onModelEdited(next, QStringLiteral("Delete Geometry Part"), true, false);
}

void MainWindow::onAddDerivedPart(const QString& kindName) {
    SimulationModel next = model_;
    const SimulationDiagnostics d = next.computeDiagnostics();
    const double cx = next.deck.origin[0] + 0.5 * d.grid[0] * d.dx;
    const double cy = next.deck.origin[1] + 0.5 * d.grid[1] * d.dx;
    const double cz = next.deck.origin[2] + 0.5 * d.grid[2] * d.dx;

    DerivedPartSpec p;
    p.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
    p.kind = derivedPartKindFromName(kindName);
    p.name = QStringLiteral("%1 %2").arg(kindName).arg(next.derivedParts.size() + 1);
    p.planeOrigin = {cx, cy, cz};
    p.planeNormal = {0.0, 0.0, 1.0};
    p.boxMin = {next.deck.origin[0], next.deck.origin[1], next.deck.origin[2]};
    p.boxMax = {next.deck.origin[0] + d.grid[0] * d.dx, next.deck.origin[1] + d.grid[1] * d.dx, next.deck.origin[2] + d.grid[2] * d.dx};
    p.seedStart = {next.deck.origin[0] + 0.1 * d.grid[0] * d.dx, next.deck.origin[1] + 0.1 * d.grid[1] * d.dx, cz};
    p.seedEnd = {next.deck.origin[0] + 0.1 * d.grid[0] * d.dx, next.deck.origin[1] + 0.9 * d.grid[1] * d.dx, cz};
    next.derivedParts.append(p);
    onModelEdited(next, QStringLiteral("Add %1 Derived Part").arg(kindName), false, true);
    simTree_->selectNodeByKey(QStringLiteral("derived.item:%1").arg(p.id));
}

void MainWindow::onRemoveDerivedPart(const QString& partId) {
    SimulationModel next = model_;
    for (int i = 0; i < next.derivedParts.size(); ++i) {
        if (next.derivedParts[i].id == partId) {
            next.derivedParts.removeAt(i);
            onModelEdited(next, QStringLiteral("Delete Derived Part"), false, true);
            break;
        }
    }
}

void MainWindow::onToggleDerivedPartVisibility(const QString& partId, bool visible) {
    SimulationModel next = model_;
    for (auto& p : next.derivedParts) {
        if (p.id == partId) {
            p.visible = visible;
            onModelEdited(next, QStringLiteral("Toggle Derived Part Visibility"), false, true);
            break;
        }
    }
}

void MainWindow::onAddProbe(bool isLine) {
    SimulationModel next = model_;
    const SimulationDiagnostics d = next.computeDiagnostics();
    const double cx = next.deck.origin[0] + 0.5 * d.grid[0] * d.dx;
    const double cy = next.deck.origin[1] + 0.5 * d.grid[1] * d.dx;
    const double cz = next.deck.origin[2] + 0.5 * d.grid[2] * d.dx;

    coollbm::generic::ProbeSpec pr;
    pr.is_line = isLine;
    pr.name = QStringLiteral("%1_%2").arg(isLine ? QStringLiteral("line_probe") : QStringLiteral("point_probe"))
                  .arg(next.deck.probes.size() + 1).toStdString();
    pr.position = {cx, cy, cz};
    pr.start = {cx, next.deck.origin[1] + 0.1 * d.grid[1] * d.dx, cz};
    pr.end = {cx, next.deck.origin[1] + 0.9 * d.grid[1] * d.dx, cz};
    pr.count = isLine ? 32u : 1u;
    pr.interval = 25u;
    next.deck.probes.push_back(pr);
    onModelEdited(next, QStringLiteral("Add Probe"), true, false);
    simTree_->selectNodeByKey(QStringLiteral("probes.item:%1").arg(model_.deck.probes.size() - 1));
}

void MainWindow::onRemoveProbe(int index) {
    if (index < 0 || index >= static_cast<int>(model_.deck.probes.size())) return;
    SimulationModel next = model_;
    next.deck.probes.erase(next.deck.probes.begin() + index);
    onModelEdited(next, QStringLiteral("Delete Probe"), true, false);
}

void MainWindow::onCaptureCameraPreset(const QString& name) {
    SimulationModel next = model_;
    next.cameraPresets.append(sceneWidget_->captureCameraPreset(name));
    onModelEdited(next, QStringLiteral("Capture Camera View"), false, false);
}

void MainWindow::onApplyCameraPreset(int index) {
    if (index >= 0 && index < model_.cameraPresets.size()) {
        sceneWidget_->applyCameraPreset(model_.cameraPresets[index]);
    }
}

void MainWindow::onDeleteCameraPreset(int index) {
    if (index < 0 || index >= model_.cameraPresets.size()) return;
    SimulationModel next = model_;
    next.cameraPresets.removeAt(index);
    onModelEdited(next, QStringLiteral("Delete Camera View"), false, false);
}

void MainWindow::onImportColorMap() {
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Import ParaView ColorMaps.json"), QString(), QStringLiteral("ColorMaps JSON (*.json)"));
    if (path.isEmpty()) return;
    int count = 0;
    QString err;
    if (!ColorMapCatalog::instance().importJsonFile(path, count, err)) {
        QMessageBox::warning(this, QStringLiteral("ColorMap Import Error"), err);
        return;
    }
    toast_->showMessage(QStringLiteral("Imported %1 color map(s).").arg(count));
    inspector_->inspectNode(simTree_->selectedNodeKey(), model_);
}

void MainWindow::onScreenshot() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Save 3D Scene Screenshot"), QStringLiteral("coollbm_scene.png"), QStringLiteral("PNG Image (*.png)"));
    if (path.isEmpty()) return;
    QString err;
    if (!sceneWidget_->exportScreenshot(path, 1920, 1080, false, err)) {
        QMessageBox::warning(this, QStringLiteral("Screenshot Error"), err);
        return;
    }
    toast_->showMessage(QStringLiteral("Saved screenshot: %1").arg(QFileInfo(path).fileName()));
}

void MainWindow::onExportAnimation() {
    if (activeFieldFrames_.isEmpty()) {
        QMessageBox::information(this, QStringLiteral("Export Animation"), QStringLiteral("Load simulation results with multiple frames first."));
        return;
    }
    const QString out = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export Animation"), QStringLiteral("coollbm_anim.mp4"),
        QStringLiteral("MP4 Video (*.mp4);;WebM Video (*.webm);;Animated GIF (*.gif)"));
    if (out.isEmpty()) return;
    QString summary, err;
    if (!sceneWidget_->exportAnimation(activeFieldFrames_, model_, out, 1280, 720, 15, prefs_.ffmpegPath, summary, err)) {
        QMessageBox::warning(this, QStringLiteral("Animation Export Error"), err);
        return;
    }
    toast_->showMessage(summary);
}

void MainWindow::onPreferences() {
    PreferencesDialog dlg(
        prefs_,
        [this](ThemeMode m, FontDensity d) { applyThemeAndDensity(m, d); },
        this);
    if (dlg.exec() == QDialog::Accepted) {
        prefs_ = dlg.resultPreferences();
        prefs_.save();
        sceneWidget_->setDataCacheBudgetMiB(prefs_.viewerDataCacheMiB);
        statusBar_->setRefreshIntervalMs(prefs_.performanceRefreshMs);
        applyThemeAndDensity(prefs_.themeMode, prefs_.fontDensity);
        toast_->showMessage(QStringLiteral("Preferences saved."));
    }
}

void MainWindow::onCheckUpdates() {
    const QString updatesRoot = QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation))
                                    .filePath(QStringLiteral("updates"));
    UpdateDialog dlg(updateManager_, prefs_.updateFeedUrl, updatesRoot, this);
    dlg.exec();
}

void MainWindow::onAbout() {
    const QString solverExe = SolverController::resolveSolverExecutable(prefs_.solverExecutableOverride);
    QString info, err;
    if (!solverExe.isEmpty()) SolverController::querySolverInfo(solverExe, info, err);
    AboutCoolLbmDialog dlg(prefs_.themeMode, info.isEmpty() ? err : info, this);
    dlg.exec();
}

void MainWindow::appendConsole(const QString& line, bool isError) {
    Q_UNUSED(isError);
    consoleOutput_->appendPlainText(line);
}

void MainWindow::printWelcomeBanner() {
    appendConsole(QStringLiteral(
        "========================================================================\n"
        "  CoolLBM Desktop v%1  |  Commercial GPU Lattice Boltzmann CFD Suite\n"
        "  Engine: CUDA / MPI / D3Q19-D3Q27 / FP16C / SurfaceIBM / Vertical Nesting\n"
        "  Visualization: VTK 9.3%2  |  Zero-Python Native C++20 Architecture\n"
        "========================================================================")
                      .arg(QStringLiteral(COOLLBM_GUI_VERSION),
                           COOLLBM_HAS_OSPRAY ? QStringLiteral(" + Intel OSPRay + OIDN") : QStringLiteral(" (OpenGL2)")));
}

void MainWindow::setDirty(bool dirty) {
    dirty_ = dirty;
    updateWindowTitleBadge();
}

void MainWindow::updateWindowTitleBadge() {
    const QString baseName = currentProjectPath_.isEmpty()
        ? QString::fromStdString(model_.deck.case_name)
        : QFileInfo(currentProjectPath_).fileName();
    setWindowTitle(QStringLiteral("CoolLBM - %1%2").arg(baseName, dirty_ ? QStringLiteral(" *") : QString()));
    if (titleBar_) titleBar_->setProjectTitle(baseName, dirty_);
}

bool MainWindow::confirmDiscardChanges() {
    if (!dirty_) return true;
    const auto ret = QMessageBox::question(
        this,
        QStringLiteral("Unsaved Simulation Changes"),
        QStringLiteral("Save changes to the current simulation before continuing?"),
        QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel);
    if (ret == QMessageBox::Save) {
        onSaveProject();
        return !dirty_;
    }
    return ret == QMessageBox::Discard;
}

void MainWindow::closeEvent(QCloseEvent* event) {
    if (solverController_->isRunning()) {
        const auto ret = QMessageBox::question(
            this,
            QStringLiteral("Simulation Still Running"),
            QStringLiteral("A CoolLBM solver run is active. Terminate the solver and exit?"),
            QMessageBox::Yes | QMessageBox::No);
        if (ret != QMessageBox::Yes) {
            event->ignore();
            return;
        }
        solverController_->forceKill();
    }
    if (!confirmDiscardChanges()) {
        event->ignore();
        return;
    }
    saveLayoutSettings();
    event->accept();
}

void MainWindow::changeEvent(QEvent* event) {
    if (event->type() == QEvent::WindowStateChange && titleBar_) {
        titleBar_->setMaximizedState(isMaximized());
    }
    QMainWindow::changeEvent(event);
}

void MainWindow::updateActivePanelHighlight(QWidget* focusedWidget) {
    const QVector<QWidget*> panels = {treePanelFrame_, inspectorPanelFrame_, workspacePanelFrame_, consolePanelFrame_};
    for (QWidget* p : panels) {
        if (!p) continue;
        const bool active = focusedWidget && (focusedWidget == p || p->isAncestorOf(focusedWidget));
        if (p->property("panelActive").toBool() != active) {
            p->setProperty("panelActive", active);
            p->style()->unpolish(p);
            p->style()->polish(p);
        }
    }
}

bool MainWindow::eventFilter(QObject* watched, QEvent* event) {
    if (event->type() == QEvent::FocusIn) {
        if (auto* w = qobject_cast<QWidget*>(watched)) {
            updateActivePanelHighlight(w);
        }
    }
    return QMainWindow::eventFilter(watched, event);
}

#ifdef Q_OS_WIN
bool MainWindow::nativeEvent(const QByteArray& eventType, void* message, qintptr* result) {
    if (usingFramelessChrome_ && eventType == "windows_generic_MSG" && message) {
        MSG* msg = static_cast<MSG*>(message);
        if (msg->message == WM_NCHITTEST && !isMaximized()) {
            const int x = GET_X_LPARAM(msg->lParam);
            const int y = GET_Y_LPARAM(msg->lParam);
            RECT r{};
            GetWindowRect(msg->hwnd, &r);
            const int bw = 6;
            const bool left = (x >= r.left && x < r.left + bw);
            const bool right = (x <= r.right && x > r.right - bw);
            const bool top = (y >= r.top && y < r.top + bw);
            const bool bottom = (y <= r.bottom && y > r.bottom - bw);
            if (top && left) { *result = HTTOPLEFT; return true; }
            if (top && right) { *result = HTTOPRIGHT; return true; }
            if (bottom && left) { *result = HTBOTTOMLEFT; return true; }
            if (bottom && right) { *result = HTBOTTOMRIGHT; return true; }
            if (left) { *result = HTLEFT; return true; }
            if (right) { *result = HTRIGHT; return true; }
            if (top) { *result = HTTOP; return true; }
            if (bottom) { *result = HTBOTTOM; return true; }
        }
    }
    return QMainWindow::nativeEvent(eventType, message, result);
}
#endif

void MainWindow::saveLayoutSettings() const {
    QSettings s(QStringLiteral("CoolLBM"), QStringLiteral("CoolLBMDesktop"));
    s.setValue(QStringLiteral("layout/geometry"), saveGeometry());
    s.setValue(QStringLiteral("layout/mainSplit"), mainHorizontalSplitter_->saveState());
    s.setValue(QStringLiteral("layout/leftSplit"), leftVerticalSplitter_->saveState());
    s.setValue(QStringLiteral("layout/rightSplit"), rightVerticalSplitter_->saveState());
}

void MainWindow::restoreLayoutSettings() {
    QSettings s(QStringLiteral("CoolLBM"), QStringLiteral("CoolLBMDesktop"));
    if (s.contains(QStringLiteral("layout/geometry"))) restoreGeometry(s.value(QStringLiteral("layout/geometry")).toByteArray());
    if (s.contains(QStringLiteral("layout/mainSplit"))) mainHorizontalSplitter_->restoreState(s.value(QStringLiteral("layout/mainSplit")).toByteArray());
    if (s.contains(QStringLiteral("layout/leftSplit"))) leftVerticalSplitter_->restoreState(s.value(QStringLiteral("layout/leftSplit")).toByteArray());
    if (s.contains(QStringLiteral("layout/rightSplit"))) rightVerticalSplitter_->restoreState(s.value(QStringLiteral("layout/rightSplit")).toByteArray());
}

int MainWindow::runSelfTest() {
    qInfo("SelfTest: starting 9-theme sweep");
    // 1. Exercise all 9 StreamCenter+ themes
    for (ThemeMode m : ThemeManager::allThemes()) {
        applyThemeAndDensity(m, FontDensity::Normal);
    }
    applyThemeAndDensity(ThemeMode::Siemens, FontDensity::Normal);

    qInfo("SelfTest: verifying 5 commercial templates and VTK setup previews");
    // 2. Load all 5 commercial case templates & verify diagnostics + preview scene
    const QVector<CaseTemplateKind> templates = {
        CaseTemplateKind::LidDrivenCavity3D,
        CaseTemplateKind::CylinderWakeNestedIbmParticles,
        CaseTemplateKind::TurbulentChannelWallModel,
        CaseTemplateKind::RayleighBenardThermal,
        CaseTemplateKind::BluffBodyAerodynamics
    };
    for (CaseTemplateKind k : templates) {
        model_ = SimulationModel::createTemplate(k);
        const SimulationDiagnostics d = model_.computeDiagnostics();
        if (!d.valid) return 11;
        refreshAllViews(true, true, QStringLiteral("monitors.diagnostics"));
        if (sceneWidget_->setupActorCount() <= 0) return 12;
    }

    qInfo("SelfTest: walking STAR-CCM+ simulation tree and property inspector");
    // 3. Walk every single node in the STAR-CCM+ Simulation Tree & render its Property Inspector
    const QStringList keys = simTree_->allNodeKeys();
    if (keys.size() < 25) return 13;
    for (const QString& key : keys) {
        simTree_->selectNodeByKey(key);
        inspector_->inspectNode(key, model_);
    }

    qInfo("SelfTest: testing live 2D plots and TOML round-trip");
    // 4. Exercise live 2D plot ingestion & telemetry UI
    for (int s = 1; s <= 10; ++s) {
        residualPlot_->appendPoint(QStringLiteral("Residual |du|"), s * 10.0, std::pow(10.0, -0.3 * s));
        throughputPlot_->appendPoint(QStringLiteral("MLUPS"), s * 10.0, 850.0 + s * 5.0);
        probePlot_->appendPoint(QStringLiteral("center"), s * 0.05, 0.25 * s);
    }

    // 5. Verify raw TOML round-trip via editor
    syncRawTomlView();
    coollbm::generic::CoolLBMDeck roundTrip;
    std::string err;
    if (!coollbm::generic::parse_coollbm_deck_text(
            rawTomlEditor_->toPlainText().toStdString(), model_.deck.base_dir, roundTrip, err)) {
        return 14;
    }

    setDirty(false);
    qInfo("SelfTest: PASSED");
    return 0;
}

} // namespace coollbm::gui
