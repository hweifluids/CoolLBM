#include "MainWindow.hpp"

#include "app/CrashAndLog.hpp"
#include "model/ProjectArchive.hpp"
#include "model/RunTransaction.hpp"
#include "model/UndoCommands.hpp"
#include "runner/ReportAndMacro.hpp"
#include "ui/Dialogs.hpp"
#include "viz/ColorLegendSystem.hpp"
#include "viz/ColorMapCatalog.hpp"
#include "viz/FieldExporter.hpp"
#include "viz/FieldFunctionEngine.hpp"
#include "viz/ReportEvaluator.hpp"

#include <QApplication>
#include <QCloseEvent>
#include <QDateTime>
#include <QDir>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QKeySequence>
#include <QLabel>
#include <QMenuBar>
#include <QMessageBox>
#include <QPainter>
#include <QPainterPath>
#include <QPixmap>
#include <QProgressDialog>
#include <QPushButton>
#include <QSettings>
#include <QStandardPaths>
#include <QToolButton>
#include <QUuid>
#include <QVBoxLayout>
#include <QtConcurrent>

#include <cmath>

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

QString escapeTabAmpersand(QString s) {
    return s.replace(QStringLiteral("&"), QStringLiteral("&&"));
}

QFrame* wrapPanelFrame(const QString& objectName, QWidget* child, QWidget* parent) {
    auto* frame = new QFrame(parent);
    frame->setObjectName(objectName);
    frame->setFrameShape(QFrame::NoFrame);
    frame->setProperty("panelFrame", true);
    frame->setProperty("panelActive", false);
    auto* lay = new QVBoxLayout(frame);
    lay->setContentsMargins(0, 0, 0, 0);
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
    , inSituSync_(new InSituSyncController(this))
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

    // Hidden data loader handles async VTK/VTKHDF/VTP reading once and shares pointers to all Scene tabs.
    dataLoader_ = new VtkSceneWidget(this);
    dataLoader_->hide();
    dataLoader_->setDataCacheBudgetMiB(prefs_.viewerDataCacheMiB);

    setupMenus();
    setupWorkspaceLayout();
    wireSignals();
    inSituSync_->configure(prefs_.liveSceneUpdates ? prefs_.liveSyncMode : LiveSyncMode::ManualPull,
                           prefs_.liveSceneIntervalMs,
                           prefs_.liveSceneStride);
    syncLiveModeActions();
    applyThemeAndDensity(prefs_.themeMode, prefs_.fontDensity);
    restoreLayoutSettings();

    qApp->installEventFilter(this);
    printWelcomeBanner();

    // Open ONLY the default Geometry Scene 1 on startup (authentic STAR-CCM+ clean workspace).
    if (!model_.scenes.isEmpty()) {
        onOpenSceneTab(model_.scenes.first().id);
    }
    refreshAllViews(true, QStringLiteral("continua.models"));
    updateWindowTitleBadge();

    FramelessTitleBar::applyWindowsDwmFrame(this, usingFramelessChrome_);
    pluginEcosystem_->discoverAsync(prefs_.pluginSearchPaths);
}

MainWindow::~MainWindow() {
    if (!headlessMode_) {
        saveLayoutSettings();
    }
    qApp->removeEventFilter(this);
    drainAsyncWatchers();
    if (inSituSync_) {
        inSituSync_->detachDirectory();
        inSituSync_->setSolverActive(false, false);
    }
    projectLock_.reset();
    if (!workspaceDir_.isEmpty() && ProjectArchive::hasValidOwnershipMarker(workspaceDir_)) {
        ProjectArchive::removeOwnedCacheDirectory(workspaceDir_);
    }
}

void MainWindow::drainAsyncWatchers() {
    if (previewGridWatcher_) {
        previewGridWatcher_->disconnect(this);
        if (previewGridWatcher_->isRunning()) {
            previewGridWatcher_->waitForFinished();
        }
        delete previewGridWatcher_;
        previewGridWatcher_.clear();
    }
    if (compareWatcher_) {
        compareWatcher_->disconnect(this);
        if (compareWatcher_->isRunning()) {
            compareWatcher_->waitForFinished();
        }
        delete compareWatcher_;
        compareWatcher_.clear();
    }
}

void MainWindow::showWarningOrLog(const QString& title, const QString& message) {
    appendConsole(QStringLiteral("[%1] %2").arg(title, message), true);
    if (headlessMode_) {
        qWarning("[%s] %s", qPrintable(title), qPrintable(message));
        return;
    }
    QMessageBox::warning(this, title, message);
}

void MainWindow::showInfoOrLog(const QString& title, const QString& message) {
    appendConsole(QStringLiteral("[%1] %2").arg(title, message));
    if (headlessMode_) {
        qInfo("[%s] %s", qPrintable(title), qPrintable(message));
        return;
    }
    QMessageBox::information(this, title, message);
}

QStringList MainWindow::knownDatasetFieldNames() const {
    QStringList names;
    for (const auto& f : availableFields_) {
        if (!f.name.isEmpty() && !names.contains(f.name, Qt::CaseInsensitive)) {
            names.append(f.name);
        }
    }
    for (const auto& fn : model_.fieldFunctions) {
        if (!fn.name.isEmpty() && !names.contains(fn.name, Qt::CaseInsensitive)) {
            names.append(fn.name);
        }
    }
    return names;
}

void MainWindow::propagateFieldFunctionRename(SimulationModel& target,
                                              const QString& oldName,
                                              const QString& newName) {
    if (oldName.isEmpty() || newName.isEmpty() || oldName == newName) return;
    for (auto& sc : target.scenes) {
        for (auto& d : sc.displayers) {
            if (d.fieldFunction == oldName) d.fieldFunction = newName;
        }
    }
    for (auto& dp : target.derivedParts) {
        if (dp.isoField == oldName) dp.isoField = newName;
        if (dp.vectorField == oldName) dp.vectorField = newName;
    }
    for (auto& pl : target.plots) {
        if (pl.xyFieldFunction == oldName) pl.xyFieldFunction = newName;
    }
    for (auto& r : target.reports) {
        if (r.fieldFunction == oldName) {
            r.fieldFunction = newName;
            r.hasEvaluated = false;
        }
    }
}

void MainWindow::resetSessionWorkspace(bool rotateWorkspaceDir) {
    drainAsyncWatchers();
    if (inSituSync_) {
        inSituSync_->detachDirectory();
        inSituSync_->setSolverActive(false, false);
    }
    if (actDetachDirectory_) actDetachDirectory_->setEnabled(false);

    liveFieldLoadInFlight_ = false;
    resumingRun_ = false;
    lastLiveFieldStep_ = 0u;
    if (animTimer_->isActive()) {
        animTimer_->stop();
        toolbar_->setAnimationPlaying(false);
    }

    dataLoader_->clearLoadedResults();
    sharedFieldDataset_ = nullptr;
    sharedTimeAverageDataset_ = nullptr;
    sharedParticleDataset_ = nullptr;
    sharedFieldPath_.clear();
    sharedParticlePath_.clear();
    availableFields_.clear();
    activeFieldFrames_.clear();
    currentFrameIndex_ = -1;
    resultCatalog_.clear();
    toolbar_->setFrameList({}, -1);

    hasLatestTelemetry_ = false;
    latestTelemetry_ = LiveTelemetry{};
    inspector_->clearLiveTelemetry();
    inspector_->setContextData(availableFields_, pluginEcosystem_->plugins());
    latestCheckpoint_ = CheckpointInfo{};
    toolbar_->setCheckpointInfo(false, 0u);
    inspector_->setCheckpointInfo(CheckpointInfo{});
    if (compareSceneWidget_) compareSceneWidget_->clearLoadedResults();
    leftRunStatus_->resetStages();
    leftRunStatus_->setSummaryText(QStringLiteral("Ready"));

    closeAllSceneTabs();
    for (auto* pw : plotWidgets_) {
        if (!pw) continue;
        const int idx = workspaceTabs_->indexOf(pw);
        if (idx >= 0) workspaceTabs_->removeTab(idx);
        pw->deleteLater();
    }
    plotWidgets_.clear();

    if (rotateWorkspaceDir) {
        projectLock_.reset();
        const QString oldWs = workspaceDir_;
        workspaceDir_.clear();
        ensureWorkspaceDir();
        if (!oldWs.isEmpty() && oldWs != workspaceDir_ && ProjectArchive::hasValidOwnershipMarker(oldWs)) {
            ProjectArchive::removeOwnedCacheDirectory(oldWs);
        }
        if (statusBar_) statusBar_->setWorkspacePath(workspaceDir_);
    }
}

void MainWindow::ensureWorkspaceDir() {
    if (!workspaceDir_.isEmpty() && QDir(workspaceDir_).exists()) {
        syncProjectVisualizationAssets();
        return;
    }
    QString err;
    workspaceDir_ = ProjectArchive::createOwnedCacheDirectory(
        QStringLiteral("untitled_session"), prefs_.cacheRootOverride, err);
    if (workspaceDir_.isEmpty()) {
        workspaceDir_ = QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation))
                            .filePath(QStringLiteral("workspaces/fallback"));
        QDir().mkpath(workspaceDir_);
    }
    RunTransaction::recoverPending(workspaceDir_);
    syncProjectVisualizationAssets();
}

void MainWindow::syncProjectVisualizationAssets() {
    if (workspaceDir_.trimmed().isEmpty()) {
        return;
    }
    const QString vizDir = QDir(workspaceDir_).filePath(QStringLiteral("visualization"));
    QString err;
    ColorMapCatalog::instance().activateProjectVisualizationDirectory(vizDir, &err);
    scanLegendProjectFonts(vizDir);
}

void MainWindow::setupMenus() {
    fileMenu_ = new QMenu(QStringLiteral("File"), this);
    fileMenu_->addAction(QStringLiteral("New Simulation..."), QKeySequence::New, this, &MainWindow::onNewProject);
    fileMenu_->addAction(QStringLiteral("Open Simulation..."), QKeySequence::Open, this, &MainWindow::onOpenProject);
    fileMenu_->addAction(QStringLiteral("Import Case File..."), this, &MainWindow::onImportDeck);
    fileMenu_->addAction(QStringLiteral("Load Solution Folder..."), this, &MainWindow::onOpenResultsDirectory);
    recentMenu_ = fileMenu_->addMenu(QStringLiteral("Recent Simulations"));
    for (const QString& r : prefs_.recentFiles) {
        recentMenu_->addAction(r, this, [this, r]() { openPath(r); });
    }
    fileMenu_->addSeparator();
    fileMenu_->addAction(QStringLiteral("Save"), QKeySequence::Save, this, &MainWindow::onSaveProject);
    fileMenu_->addAction(QStringLiteral("Save As..."), QKeySequence::SaveAs, this, &MainWindow::onSaveProjectAs);
    fileMenu_->addAction(QStringLiteral("Export Case File..."), this, &MainWindow::onExportDeck);
    fileMenu_->addAction(QStringLiteral("Export Flow Field..."), this, &MainWindow::onExportFlowField);
    fileMenu_->addAction(QStringLiteral("Export Engineering Report (HTML)..."), this, &MainWindow::onExportHtmlReport);
    fileMenu_->addAction(QStringLiteral("Export Cluster Job..."), this, &MainWindow::onExportHpcBundle);
    fileMenu_->addSeparator();
    fileMenu_->addAction(QStringLiteral("Run Workflow Macro (JSON)..."), this, &MainWindow::onRunWorkflowMacro);
    fileMenu_->addSeparator();
    fileMenu_->addAction(QStringLiteral("Preferences..."), QKeySequence::Preferences, this, &MainWindow::onPreferences);
    fileMenu_->addSeparator();
    fileMenu_->addAction(QStringLiteral("Exit"), QKeySequence::Quit, this, &QWidget::close);

    editMenu_ = new QMenu(QStringLiteral("Edit"), this);
    auto* actUndo = undoStack_->createUndoAction(this, QStringLiteral("Undo"));
    actUndo->setShortcut(QKeySequence::Undo);
    auto* actRedo = undoStack_->createRedoAction(this, QStringLiteral("Redo"));
    actRedo->setShortcut(QKeySequence::Redo);
    editMenu_->addAction(actUndo);
    editMenu_->addAction(actRedo);

    simMenu_ = new QMenu(QStringLiteral("Simulation"), this);
    simMenu_->addAction(QStringLiteral("Select Models..."), QKeySequence(Qt::CTRL | Qt::Key_M), this, &MainWindow::onSelectModels);
    simMenu_->addSeparator();
    simMenu_->addAction(QStringLiteral("Check Setup"), QKeySequence(Qt::Key_F7), this, &MainWindow::onValidateSimulation);
    simMenu_->addAction(QStringLiteral("Initialize && Preview Grid (Voxel Check)"), this, &MainWindow::onPreviewGrid);
    simMenu_->addAction(QStringLiteral("Run / Continue"), QKeySequence(Qt::Key_F5), this, &MainWindow::onRunSimulation);
    simMenu_->addAction(QStringLiteral("Pause / Resume"), QKeySequence(Qt::Key_F6), this, &MainWindow::onPauseResumeSimulation);
    simMenu_->addAction(QStringLiteral("Restart from Step 0..."), QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_F5), this, &MainWindow::onRestartFromZero);
    simMenu_->addAction(QStringLiteral("Stop && Save"), QKeySequence(Qt::SHIFT | Qt::Key_F5), this, &MainWindow::onStopSimulation);
    simMenu_->addSeparator();
    simMenu_->addAction(QStringLiteral("Fetch Latest Field"), QKeySequence(Qt::Key_F8), this, &MainWindow::onPullLiveField);
    simMenu_->addAction(QStringLiteral("Write Live Snapshot"), this, &MainWindow::onSnapshotSimulation);
    simMenu_->addAction(QStringLiteral("Save Checkpoint Now"), this, &MainWindow::onSaveCheckpointNow);
    actLiveSceneUpdates_ = simMenu_->addAction(QStringLiteral("Live Scene Updates"));
    actLiveSceneUpdates_->setCheckable(true);
    actLiveSceneUpdates_->setChecked(prefs_.liveSceneUpdates);
    connect(actLiveSceneUpdates_, &QAction::toggled, this, &MainWindow::onToggleLiveSceneUpdates);
    auto* syncSub = simMenu_->addMenu(QStringLiteral("In-Situ Sync Mode"));
    auto makeModeAct = [&](const QString& label, LiveSyncMode mode) {
        QAction* a = syncSub->addAction(label);
        a->setCheckable(true);
        connect(a, &QAction::triggered, this, [this, mode]() {
            prefs_.liveSyncMode = mode;
            prefs_.liveSceneUpdates = (mode != LiveSyncMode::ManualPull) ? true : prefs_.liveSceneUpdates;
            prefs_.save();
            syncLiveModeActions();
            inSituSync_->configure(prefs_.liveSceneUpdates ? prefs_.liveSyncMode : LiveSyncMode::ManualPull,
                                   prefs_.liveSceneIntervalMs, prefs_.liveSceneStride);
            if (solverController_->isRunning()) {
                const bool backendStream = prefs_.liveSceneUpdates && prefs_.liveSyncMode == LiveSyncMode::BackendStream;
                solverController_->setLiveFieldIntervalMs(backendStream ? prefs_.liveSceneIntervalMs : 0);
            }
            const QString modeName = (mode == LiveSyncMode::FrontendPull)
                ? QStringLiteral("Frontend Pull (Parallel Worker)")
                : (mode == LiveSyncMode::ManualPull ? QStringLiteral("Manual Pull Only") : QStringLiteral("Backend Stream"));
            toast_->showMessage(QStringLiteral("In-situ sync mode: %1").arg(modeName));
        });
        return a;
    };
    actSyncFrontendPull_ = makeModeAct(QStringLiteral("Frontend Pull (Parallel Worker)"), LiveSyncMode::FrontendPull);
    actSyncManualPull_ = makeModeAct(QStringLiteral("Manual Pull Only (Zero Overhead)"), LiveSyncMode::ManualPull);
    actSyncBackendStream_ = makeModeAct(QStringLiteral("Backend Stream (Continuous)"), LiveSyncMode::BackendStream);
    simMenu_->addSeparator();
    simMenu_->addAction(QStringLiteral("Attach to Running Directory..."), this, &MainWindow::onAttachRunningDirectory);
    actDetachDirectory_ = simMenu_->addAction(QStringLiteral("Detach Running Directory"), this, &MainWindow::onDetachRunningDirectory);
    actDetachDirectory_->setEnabled(false);
    simMenu_->addSeparator();
    simMenu_->addAction(QStringLiteral("Clear Solution..."), this, &MainWindow::onClearSolution);
    simMenu_->addAction(QStringLiteral("Run Parametric Study"), this, &MainWindow::onRunParametricBatch);

    sceneMenu_ = new QMenu(QStringLiteral("Scene"), this);
    auto* newSceneSub = sceneMenu_->addMenu(QStringLiteral("New Scene"));
    newSceneSub->addAction(QStringLiteral("Geometry"), this, [this]() { onNewScene(QStringLiteral("Geometry")); });
    newSceneSub->addAction(QStringLiteral("Scalar"), this, [this]() { onNewScene(QStringLiteral("Scalar")); });
    newSceneSub->addAction(QStringLiteral("Vector"), this, [this]() { onNewScene(QStringLiteral("Vector")); });
    newSceneSub->addAction(QStringLiteral("Empty"), this, [this]() { onNewScene(QStringLiteral("Empty")); });
    sceneMenu_->addSeparator();
    sceneMenu_->addAction(QStringLiteral("Reset View"), QKeySequence(Qt::Key_R), this, [this]() {
        if (auto* pw = qobject_cast<PlotWidget*>(workspaceTabs_->currentWidget())) {
            pw->resetZoom();
        } else if (auto* s = activeSceneWidget()) {
            s->resetCamera();
        }
    });
    auto* stdViewSub = sceneMenu_->addMenu(QStringLiteral("Standard Views"));
    for (const QString& v : {QStringLiteral("Iso"), QStringLiteral("+X"), QStringLiteral("-X"),
                             QStringLiteral("+Y"), QStringLiteral("-Y"), QStringLiteral("+Z"), QStringLiteral("-Z")}) {
        stdViewSub->addAction(QStringLiteral("View %1").arg(v), this, [this, v]() {
            if (auto* s = activeSceneWidget()) s->setStandardView(v);
        });
    }
    sceneMenu_->addSeparator();
    actPointProbeMode_ = sceneMenu_->addAction(QStringLiteral("Point Query Probe Mode"));
    actPointProbeMode_->setCheckable(true);
    connect(actPointProbeMode_, &QAction::toggled, this, &MainWindow::onTogglePointProbeMode);
    sceneMenu_->addAction(QStringLiteral("Compare Two Solutions (Difference Field)..."), this, &MainWindow::onCompareSolutions);
    sceneMenu_->addSeparator();
    sceneMenu_->addAction(QStringLiteral("Save Image (PNG)..."), this, &MainWindow::onScreenshot);
    sceneMenu_->addAction(QStringLiteral("Export Flow Field..."), this, &MainWindow::onExportFlowField);
    sceneMenu_->addAction(QStringLiteral("Export Animation (PNG / MP4 / GIF)..."), this, &MainWindow::onExportAnimation);
    sceneMenu_->addAction(QStringLiteral("Color Map Editor..."), this, [this]() { onEditColorMaps(); });
    sceneMenu_->addAction(QStringLiteral("Import Color Maps..."), this, &MainWindow::onImportColorMap);

    toolsMenu_ = new QMenu(QStringLiteral("Tools"), this);
    toolsMenu_->addAction(QStringLiteral("Custom Field Function..."), this, &MainWindow::onAddFieldFunction);
    toolsMenu_->addAction(QStringLiteral("Evaluate All Reports"), this, &MainWindow::onEvaluateAllReports);
    toolsMenu_->addAction(QStringLiteral("Spectral Analysis (FFT / Strouhal)..."), this, [this]() { onOpenSpectralAnalysis(nullptr); });
    toolsMenu_->addSeparator();
    toolsMenu_->addAction(QStringLiteral("Design Manager"), this, [this]() { onOpenToolTab(QStringLiteral("tools.batch")); });
    toolsMenu_->addAction(QStringLiteral("Data Tables"), this, [this]() { onOpenToolTab(QStringLiteral("tools.tables")); });
    toolsMenu_->addAction(QStringLiteral("Case Input"), this, [this]() { onOpenToolTab(QStringLiteral("tools.toml")); });
    toolsMenu_->addSeparator();
    toolsMenu_->addAction(QStringLiteral("External Tools"), this, [this]() {
        inspector_->inspectNode(QStringLiteral("tools.plugins"), model_);
    });
    toolsMenu_->addAction(QStringLiteral("Rescan External Tools"), this, [this]() {
        pluginEcosystem_->discoverAsync(prefs_.pluginSearchPaths);
        toast_->showMessage(QStringLiteral("Scanning external tool directories..."));
    });
    toolsMenu_->addAction(QStringLiteral("Export Cluster Job..."), this, &MainWindow::onExportHpcBundle);

    viewMenu_ = new QMenu(QStringLiteral("View"), this);
    auto* themeSub = viewMenu_->addMenu(QStringLiteral("Color Theme"));
    for (ThemeMode m : ThemeManager::allThemes()) {
        const ThemeSpec s = ThemeManager::spec(m);
        themeSub->addAction(s.displayName, this, [this, m]() {
            prefs_.themeMode = m;
            prefs_.save();
            applyThemeAndDensity(prefs_.themeMode, prefs_.fontDensity);
        });
    }
    viewMenu_->addSeparator();
    actSplitCompare_ = viewMenu_->addAction(QStringLiteral("Split Compare View"));
    actSplitCompare_->setCheckable(true);
    connect(actSplitCompare_, &QAction::toggled, this, &MainWindow::onToggleSplitCompare);
    actLinkCameras_ = viewMenu_->addAction(QStringLiteral("Link Scene Cameras"));
    actLinkCameras_->setCheckable(true);
    actLinkCameras_->setChecked(linkSceneCameras_);
    connect(actLinkCameras_, &QAction::toggled, this, &MainWindow::onToggleLinkCameras);
    viewMenu_->addSeparator();
    viewMenu_->addAction(QStringLiteral("Toggle Simulation Tree && Properties"), this, [this]() {
        const bool show = !leftColumnWidget_->isVisible();
        leftColumnWidget_->setVisible(show);
        toolbar_->setLeftPanelCollapsed(!show);
    });
    viewMenu_->addAction(QStringLiteral("Toggle Output Console"), this, [this]() {
        const bool show = !consolePanelFrame_->isVisible();
        consolePanelFrame_->setVisible(show);
        toolbar_->setConsoleVisible(show);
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
        titleBar_->addMenuButton(QStringLiteral("Tools"), toolsMenu_);
        titleBar_->addMenuButton(QStringLiteral("View"), viewMenu_);
        titleBar_->addMenuButton(QStringLiteral("Help"), helpMenu_);
        rootLay->addWidget(titleBar_);
    } else {
        menuBar()->addMenu(fileMenu_);
        menuBar()->addMenu(editMenu_);
        menuBar()->addMenu(simMenu_);
        menuBar()->addMenu(sceneMenu_);
        menuBar()->addMenu(toolsMenu_);
        menuBar()->addMenu(viewMenu_);
        menuBar()->addMenu(helpMenu_);
    }

    toolbar_ = new WorkflowToolbar(this);
    rootLay->addWidget(toolbar_);

    auto* bodyHost = new QWidget(central);
    auto* bodyLay = new QVBoxLayout(bodyHost);
    bodyLay->setContentsMargins(4, 4, 4, 4);
    bodyLay->setSpacing(0);

    mainHorizontalSplitter_ = new QSplitter(Qt::Horizontal, bodyHost);
    mainHorizontalSplitter_->setHandleWidth(5);
    mainHorizontalSplitter_->setChildrenCollapsible(false);

    // Left column: Simulation Tree (top) + 2-column Property Grid (middle) + StreamCenter+ RunStatus card (bottom)
    leftColumnWidget_ = new QWidget(mainHorizontalSplitter_);
    auto* leftColLay = new QVBoxLayout(leftColumnWidget_);
    leftColLay->setContentsMargins(0, 0, 0, 0);
    leftColLay->setSpacing(4);

    leftVerticalSplitter_ = new QSplitter(Qt::Vertical, leftColumnWidget_);
    leftVerticalSplitter_->setHandleWidth(5);
    leftVerticalSplitter_->setChildrenCollapsible(false);

    simTree_ = new SimulationTreeWidget(leftVerticalSplitter_);
    inspector_ = new PropertyInspectorWidget(leftVerticalSplitter_);
    treePanelFrame_ = wrapPanelFrame(QStringLiteral("tree_panel"), simTree_, leftVerticalSplitter_);
    inspectorPanelFrame_ = wrapPanelFrame(QStringLiteral("configurations_panel"), inspector_, leftVerticalSplitter_);
    leftVerticalSplitter_->addWidget(treePanelFrame_);
    leftVerticalSplitter_->addWidget(inspectorPanelFrame_);
    leftVerticalSplitter_->setSizes({430, 340});
    leftColLay->addWidget(leftVerticalSplitter_, 1);

    leftRunStatus_ = new LeftRunStatusWidget(leftColumnWidget_);
    leftColLay->addWidget(leftRunStatus_, 0);

    // Right column: Dynamic Closable Scene/Plot/Tool Tabs (top) + Output Console (bottom)
    rightVerticalSplitter_ = new QSplitter(Qt::Vertical, mainHorizontalSplitter_);
    rightVerticalSplitter_->setHandleWidth(5);
    rightVerticalSplitter_->setChildrenCollapsible(false);

    workspaceCompareSplitter_ = new QSplitter(Qt::Horizontal, rightVerticalSplitter_);
    workspaceCompareSplitter_->setHandleWidth(4);
    workspaceCompareSplitter_->setChildrenCollapsible(false);

    workspaceTabs_ = new QTabWidget(workspaceCompareSplitter_);
    workspaceTabs_->setObjectName(QStringLiteral("visualization_tabs"));
    workspaceTabs_->setDocumentMode(true);
    workspaceTabs_->setTabsClosable(true);
    workspaceTabs_->setMovable(true);
    workspaceCompareSplitter_->addWidget(workspaceTabs_);

    // Secondary synchronized Split Compare Viewport (hidden by default; View -> Split Compare View)
    comparePane_ = new QWidget(workspaceCompareSplitter_);
    auto* cmpLay = new QVBoxLayout(comparePane_);
    cmpLay->setContentsMargins(0, 0, 0, 0);
    cmpLay->setSpacing(0);
    auto* cmpBar = new QWidget(comparePane_);
    cmpBar->setObjectName(QStringLiteral("panel_header"));
    auto* cmpBarLay = new QHBoxLayout(cmpBar);
    cmpBarLay->setContentsMargins(6, 2, 4, 2);
    cmpBarLay->setSpacing(6);
    auto* cmpTitle = new QLabel(QStringLiteral("Compare:"), cmpBar);
    cmpTitle->setObjectName(QStringLiteral("panel_title"));
    compareSceneCombo_ = new QComboBox(cmpBar);
    compareSceneCombo_->setMinimumHeight(22);
    compareFrameCombo_ = new QComboBox(cmpBar);
    compareFrameCombo_->setMinimumHeight(22);
    auto* cmpClose = new QToolButton(cmpBar);
    cmpClose->setText(QStringLiteral("x"));
    cmpClose->setAutoRaise(true);
    cmpClose->setFixedSize(20, 20);
    cmpClose->setToolTip(QStringLiteral("Close Split Compare View"));
    cmpBarLay->addWidget(cmpTitle);
    cmpBarLay->addWidget(compareSceneCombo_, 1);
    cmpBarLay->addWidget(compareFrameCombo_, 1);
    cmpBarLay->addWidget(cmpClose);
    cmpLay->addWidget(cmpBar);
    compareSceneWidget_ = new VtkSceneWidget(comparePane_);
    compareSceneWidget_->applyTheme(prefs_.themeMode);
    compareSceneWidget_->setDataCacheBudgetMiB(prefs_.viewerDataCacheMiB);
    cmpLay->addWidget(compareSceneWidget_, 1);
    comparePane_->hide();
    workspaceCompareSplitter_->addWidget(comparePane_);
    connect(cmpClose, &QToolButton::clicked, this, [this]() {
        if (actSplitCompare_) actSplitCompare_->setChecked(false);
        else onToggleSplitCompare(false);
    });

    // Persistent background tool widgets (opened on demand into workspaceTabs_)
    tableWidget_ = new SpreadsheetWidget(this);
    tableWidget_->hide();

    designManagerWidget_ = new DesignManagerWidget(this);
    designManagerWidget_->applyTheme(prefs_.themeMode);
    designManagerWidget_->hide();

    rawTomlTab_ = new QWidget(this);
    rawTomlTab_->hide();
    {
        auto* tomlLay = new QVBoxLayout(rawTomlTab_);
        tomlLay->setContentsMargins(6, 6, 6, 6);
        tomlLay->setSpacing(6);
        auto* tomlBar = new QHBoxLayout();
        auto* tomlInfo = new QLabel(QStringLiteral("Case Input Configuration (synchronized with Simulation Tree)"), rawTomlTab_);
        tomlInfo->setObjectName(QStringLiteral("mutedLabel"));
        auto* applyTomlBtn = new QPushButton(QStringLiteral("Apply Changes"), rawTomlTab_);
        auto* revertTomlBtn = new QPushButton(QStringLiteral("Revert"), rawTomlTab_);
        tomlBar->addWidget(tomlInfo, 1);
        tomlBar->addWidget(applyTomlBtn);
        tomlBar->addWidget(revertTomlBtn);
        tomlLay->addLayout(tomlBar);

        rawTomlEditor_ = new QPlainTextEdit(rawTomlTab_);
        rawTomlEditor_->setFont(QFont(QStringLiteral("Consolas"), 10));
        rawTomlEditor_->setLineWrapMode(QPlainTextEdit::NoWrap);
        tomlLay->addWidget(rawTomlEditor_, 1);
        connect(applyTomlBtn, &QPushButton::clicked, this, &MainWindow::onApplyRawToml);
        connect(revertTomlBtn, &QPushButton::clicked, this, &MainWindow::onRevertRawToml);
    }

    // Pre-create persistent monitor plot widgets so live telemetry accumulates even while tabs are closed.
    for (const auto& p : model_.plots) {
        ensurePlotWidget(p);
    }

    workspacePanelFrame_ = wrapPanelFrame(QStringLiteral("vtk_card"), workspaceCompareSplitter_, rightVerticalSplitter_);
    rightVerticalSplitter_->addWidget(workspacePanelFrame_);

    // StreamCenter+-style Output Console frame with crisp header bar
    auto* consoleHost = new QWidget(rightVerticalSplitter_);
    auto* cLay = new QVBoxLayout(consoleHost);
    cLay->setContentsMargins(0, 0, 0, 0);
    cLay->setSpacing(0);

    auto* cHdr = new QWidget(consoleHost);
    cHdr->setObjectName(QStringLiteral("console_header"));
    auto* cHdrLay = new QHBoxLayout(cHdr);
    cHdrLay->setContentsMargins(6, 0, 6, 0);
    cHdrLay->setSpacing(6);
    auto* cTitle = new QLabel(QStringLiteral("Output"), cHdr);
    cTitle->setObjectName(QStringLiteral("console_title"));
    auto* cClear = new QToolButton(cHdr);
    cClear->setObjectName(QStringLiteral("workflow_action"));
    cClear->setAutoRaise(true);
    cClear->setText(QStringLiteral("Clear"));
    cClear->setFixedHeight(20);
    cClear->setToolTip(QStringLiteral("Clear Output Console"));
    cHdrLay->addWidget(cTitle, 1);
    cHdrLay->addWidget(cClear, 0);
    cLay->addWidget(cHdr);

    consoleOutput_ = new QPlainTextEdit(consoleHost);
    consoleOutput_->setObjectName(QStringLiteral("console_output"));
    consoleOutput_->setReadOnly(true);
    consoleOutput_->setMaximumBlockCount(10000);
    cLay->addWidget(consoleOutput_, 1);
    connect(cClear, &QToolButton::clicked, consoleOutput_, &QPlainTextEdit::clear);

    consolePanelFrame_ = wrapPanelFrame(QStringLiteral("console_frame"), consoleHost, rightVerticalSplitter_);
    rightVerticalSplitter_->addWidget(consolePanelFrame_);
    rightVerticalSplitter_->setSizes({640, 165});

    mainHorizontalSplitter_->addWidget(leftColumnWidget_);
    mainHorizontalSplitter_->addWidget(rightVerticalSplitter_);
    mainHorizontalSplitter_->setSizes({345, 1105});
    bodyLay->addWidget(mainHorizontalSplitter_, 1);

    rootLay->addWidget(bodyHost, 1);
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
    connect(toolbar_, &WorkflowToolbar::pullFieldRequested, this, &MainWindow::onPullLiveField);
    connect(toolbar_, &WorkflowToolbar::snapshotRequested, this, &MainWindow::onSnapshotSimulation);
    connect(toolbar_, &WorkflowToolbar::stopRequested, this, &MainWindow::onStopSimulation);
    connect(toolbar_, &WorkflowToolbar::restartFromZeroRequested, this, &MainWindow::onRestartFromZero);
    connect(toolbar_, &WorkflowToolbar::clearSolutionRequested, this, &MainWindow::onClearSolution);
    connect(toolbar_, &WorkflowToolbar::firstFrameRequested, this, [this]() { onFrameIndexSelected(0); });
    connect(toolbar_, &WorkflowToolbar::prevFrameRequested, this, [this]() { onFrameIndexSelected(qMax(0, currentFrameIndex_ - 1)); });
    connect(toolbar_, &WorkflowToolbar::playToggleRequested, this, &MainWindow::onPlayFramesToggled);
    connect(toolbar_, &WorkflowToolbar::nextFrameRequested, this, [this]() { onFrameIndexSelected(qMin(activeFieldFrames_.size() - 1, currentFrameIndex_ + 1)); });
    connect(toolbar_, &WorkflowToolbar::lastFrameRequested, this, [this]() { onFrameIndexSelected(activeFieldFrames_.size() - 1); });
    connect(toolbar_, &WorkflowToolbar::frameIndexSelected, this, &MainWindow::onFrameIndexSelected);
    connect(toolbar_, &WorkflowToolbar::fieldLevelSelected, this, &MainWindow::onFieldLevelSelected);
    connect(toolbar_, &WorkflowToolbar::screenshotRequested, this, &MainWindow::onScreenshot);
    connect(toolbar_, &WorkflowToolbar::exportAnimationRequested, this, &MainWindow::onExportAnimation);
    connect(toolbar_, &WorkflowToolbar::cameraViewRequested, this, [this](const QString& v) {
        if (auto* s = activeSceneWidget()) s->setStandardView(v);
    });
    connect(toolbar_, &WorkflowToolbar::resetCameraRequested, this, [this]() {
        if (auto* pw = qobject_cast<PlotWidget*>(workspaceTabs_->currentWidget())) {
            pw->resetZoom();
        } else if (auto* s = activeSceneWidget()) {
            s->resetCamera();
        }
    });
    connect(toolbar_, &WorkflowToolbar::parallelProjectionToggled, this, [this](bool enabled) {
        if (auto* s = activeSceneWidget()) {
            s->setParallelProjection(enabled);
        }
    });
    connect(toolbar_, &WorkflowToolbar::orientationAxesToggled, this, [this](bool enabled) {
        if (auto* s = activeSceneWidget()) {
            s->setOrientationAxesVisible(enabled);
        }
    });
    connect(toolbar_, &WorkflowToolbar::coordinateGridToggled, this, [this](bool enabled) {
        if (auto* s = activeSceneWidget()) {
            s->setCoordinateGridVisible(enabled);
        }
    });
    connect(toolbar_, &WorkflowToolbar::newSceneRequested, this, &MainWindow::onNewScene);
    connect(toolbar_, &WorkflowToolbar::toggleLeftPaneRequested, this, [this]() {
        const bool show = !leftColumnWidget_->isVisible();
        leftColumnWidget_->setVisible(show);
        toolbar_->setLeftPanelCollapsed(!show);
    });
    connect(toolbar_, &WorkflowToolbar::toggleConsoleRequested, this, [this]() {
        const bool show = !consolePanelFrame_->isVisible();
        consolePanelFrame_->setVisible(show);
        toolbar_->setConsoleVisible(show);
    });

    // Undo / Redo state tracking
    connect(undoStack_, &QUndoStack::canUndoChanged, this, [this]() {
        toolbar_->setUndoRedoState(undoStack_->canUndo(), undoStack_->canRedo());
    });
    connect(undoStack_, &QUndoStack::canRedoChanged, this, [this]() {
        toolbar_->setUndoRedoState(undoStack_->canUndo(), undoStack_->canRedo());
    });

    // Dynamic tab close & toolbar view-toggle synchronization
    connect(workspaceTabs_, &QTabWidget::tabCloseRequested, this, &MainWindow::onWorkspaceTabCloseRequested);
    connect(workspaceTabs_, &QTabWidget::currentChanged, this, [this](int) { syncToolbarViewToggles(); });

    // Simulation Tree signals
    connect(simTree_, &SimulationTreeWidget::nodeSelected, this, &MainWindow::onNodeSelected);
    connect(simTree_, &SimulationTreeWidget::nodeActivated, this, &MainWindow::onNodeActivated);
    connect(simTree_, &SimulationTreeWidget::nodeRenamed, this, &MainWindow::onTreeNodeRenamed);
    connect(simTree_, &SimulationTreeWidget::validateSimulationRequested, this, &MainWindow::onValidateSimulation);
    connect(simTree_, &SimulationTreeWidget::previewGridRequested, this, &MainWindow::onPreviewGrid);
    connect(simTree_, &SimulationTreeWidget::clearSolutionRequested, this, &MainWindow::onClearSolution);
    connect(simTree_, &SimulationTreeWidget::restartFromZeroRequested, this, &MainWindow::onRestartFromZero);
    connect(simTree_, &SimulationTreeWidget::selectModelsRequested, this, &MainWindow::onSelectModels);
    connect(simTree_, &SimulationTreeWidget::addGeometryRequested, this, &MainWindow::onAddGeometry);
    connect(simTree_, &SimulationTreeWidget::removeGeometryRequested, this, &MainWindow::onRemoveGeometry);
    connect(simTree_, &SimulationTreeWidget::addNestingBoxRequested, this, &MainWindow::onAddNestingBox);
    connect(simTree_, &SimulationTreeWidget::fitNestingBoxToGeometryRequested, this, &MainWindow::onFitNestingBoxToGeometry);
    connect(simTree_, &SimulationTreeWidget::moveNestingBoxRequested, this, &MainWindow::onMoveNestingBox);
    connect(simTree_, &SimulationTreeWidget::removeNestingBoxRequested, this, &MainWindow::onRemoveNestingBox);
    connect(simTree_, &SimulationTreeWidget::addDerivedPartRequested, this, &MainWindow::onAddDerivedPart);
    connect(simTree_, &SimulationTreeWidget::removeDerivedPartRequested, this, &MainWindow::onRemoveDerivedPart);
    connect(simTree_, &SimulationTreeWidget::addProbeRequested, this, &MainWindow::onAddProbe);
    connect(simTree_, &SimulationTreeWidget::removeProbeRequested, this, &MainWindow::onRemoveProbe);
    connect(simTree_, &SimulationTreeWidget::addAcousticMicrophoneRequested, this, &MainWindow::onAddAcousticMicrophone);
    connect(simTree_, &SimulationTreeWidget::removeAcousticMicrophoneRequested, this, &MainWindow::onRemoveAcousticMicrophone);
    connect(simTree_, &SimulationTreeWidget::addAcousticObserverRequested, this, &MainWindow::onAddAcousticObserver);
    connect(simTree_, &SimulationTreeWidget::removeAcousticObserverRequested, this, &MainWindow::onRemoveAcousticObserver);
    connect(simTree_, &SimulationTreeWidget::addReportRequested, this, &MainWindow::onAddReport);
    connect(simTree_, &SimulationTreeWidget::evaluateAllReportsRequested, this, &MainWindow::onEvaluateAllReports);
    connect(simTree_, &SimulationTreeWidget::evaluateReportRequested, this, &MainWindow::onEvaluateReport);
    connect(simTree_, &SimulationTreeWidget::removeReportRequested, this, &MainWindow::onRemoveReport);
    connect(simTree_, &SimulationTreeWidget::addFieldFunctionRequested, this, &MainWindow::onAddFieldFunction);
    connect(simTree_, &SimulationTreeWidget::editFieldFunctionRequested, this, &MainWindow::onEditFieldFunction);
    connect(simTree_, &SimulationTreeWidget::removeFieldFunctionRequested, this, &MainWindow::onRemoveFieldFunction);
    connect(simTree_, &SimulationTreeWidget::newSceneRequested, this, &MainWindow::onNewScene);
    connect(simTree_, &SimulationTreeWidget::deleteSceneRequested, this, &MainWindow::onDeleteScene);
    connect(simTree_, &SimulationTreeWidget::openSceneRequested, this, &MainWindow::onOpenSceneTab);
    connect(simTree_, &SimulationTreeWidget::resetSceneCameraRequested, this, [this](const QString& sid) {
        onOpenSceneTab(sid);
        if (auto* sw = openSceneWidgets_.value(sid, nullptr)) sw->resetCamera();
    });
    connect(simTree_, &SimulationTreeWidget::saveSceneImageRequested, this, [this](const QString& sid) {
        onOpenSceneTab(sid);
        onScreenshot();
    });
    connect(simTree_, &SimulationTreeWidget::exportFlowFieldRequested, this, &MainWindow::onExportFlowField);
    connect(simTree_, &SimulationTreeWidget::addDisplayerRequested, this, &MainWindow::onAddDisplayer);
    connect(simTree_, &SimulationTreeWidget::removeDisplayerRequested, this, &MainWindow::onRemoveDisplayer);
    connect(simTree_, &SimulationTreeWidget::duplicateDisplayerRequested, this, &MainWindow::onDuplicateDisplayer);
    connect(simTree_, &SimulationTreeWidget::selectDisplayerPartsRequested, this, &MainWindow::onSelectDisplayerParts);
    connect(simTree_, &SimulationTreeWidget::editDisplayerLegendRequested, this, &MainWindow::onEditDisplayerLegend);
    connect(simTree_, &SimulationTreeWidget::toggleDisplayerVisibilityRequested, this, &MainWindow::onToggleDisplayerVisibility);
    connect(simTree_, &SimulationTreeWidget::newPlotRequested, this, &MainWindow::onNewPlot);
    connect(simTree_, &SimulationTreeWidget::deletePlotRequested, this, &MainWindow::onDeletePlot);
    connect(simTree_, &SimulationTreeWidget::openPlotRequested, this, &MainWindow::onOpenPlotTab);
    connect(simTree_, &SimulationTreeWidget::editColorMapsRequested, this, [this]() { onEditColorMaps(); });
    connect(simTree_, &SimulationTreeWidget::importColorMapRequested, this, &MainWindow::onImportColorMap);
    connect(simTree_, &SimulationTreeWidget::captureCameraPresetRequested, this, [this]() {
        onCaptureCameraPreset(QStringLiteral("View %1").arg(model_.cameraPresets.size() + 1));
    });
    connect(simTree_, &SimulationTreeWidget::openToolTabRequested, this, &MainWindow::onOpenToolTab);

    // Property Inspector signals
    connect(inspector_, &PropertyInspectorWidget::modelEdited, this, &MainWindow::onModelEdited);
    connect(inspector_, &PropertyInspectorWidget::selectModelsRequested, this, &MainWindow::onSelectModels);
    connect(inspector_, &PropertyInspectorWidget::addGeometryRequested, this, &MainWindow::onAddGeometry);
    connect(inspector_, &PropertyInspectorWidget::removeGeometryRequested, this, &MainWindow::onRemoveGeometry);
    connect(inspector_, &PropertyInspectorWidget::addNestingBoxRequested, this, &MainWindow::onAddNestingBox);
    connect(inspector_, &PropertyInspectorWidget::fitNestingBoxToGeometryRequested, this, &MainWindow::onFitNestingBoxToGeometry);
    connect(inspector_, &PropertyInspectorWidget::moveNestingBoxRequested, this, &MainWindow::onMoveNestingBox);
    connect(inspector_, &PropertyInspectorWidget::removeNestingBoxRequested, this, &MainWindow::onRemoveNestingBox);
    connect(inspector_, &PropertyInspectorWidget::nestingBoxGizmoToggled, this, &MainWindow::onNestingBoxGizmoToggled);
    connect(inspector_, &PropertyInspectorWidget::addDerivedPartRequested, this, &MainWindow::onAddDerivedPart);
    connect(inspector_, &PropertyInspectorWidget::removeDerivedPartRequested, this, &MainWindow::onRemoveDerivedPart);
    connect(inspector_, &PropertyInspectorWidget::addProbeRequested, this, &MainWindow::onAddProbe);
    connect(inspector_, &PropertyInspectorWidget::removeProbeRequested, this, &MainWindow::onRemoveProbe);
    connect(inspector_, &PropertyInspectorWidget::addAcousticMicrophoneRequested, this, &MainWindow::onAddAcousticMicrophone);
    connect(inspector_, &PropertyInspectorWidget::removeAcousticMicrophoneRequested, this, &MainWindow::onRemoveAcousticMicrophone);
    connect(inspector_, &PropertyInspectorWidget::addAcousticObserverRequested, this, &MainWindow::onAddAcousticObserver);
    connect(inspector_, &PropertyInspectorWidget::removeAcousticObserverRequested, this, &MainWindow::onRemoveAcousticObserver);
    connect(inspector_, &PropertyInspectorWidget::newSceneRequested, this, &MainWindow::onNewScene);
    connect(inspector_, &PropertyInspectorWidget::openSceneRequested, this, &MainWindow::onOpenSceneTab);
    connect(inspector_, &PropertyInspectorWidget::deleteSceneRequested, this, &MainWindow::onDeleteScene);
    connect(inspector_, &PropertyInspectorWidget::addDisplayerRequested, this, &MainWindow::onAddDisplayer);
    connect(inspector_, &PropertyInspectorWidget::removeDisplayerRequested, this, &MainWindow::onRemoveDisplayer);
    connect(inspector_, &PropertyInspectorWidget::openPlotRequested, this, &MainWindow::onOpenPlotTab);
    connect(inspector_, &PropertyInspectorWidget::captureCameraPresetRequested, this, &MainWindow::onCaptureCameraPreset);
    connect(inspector_, &PropertyInspectorWidget::applyCameraPresetRequested, this, &MainWindow::onApplyCameraPreset);
    connect(inspector_, &PropertyInspectorWidget::deleteCameraPresetRequested, this, &MainWindow::onDeleteCameraPreset);
    connect(inspector_, &PropertyInspectorWidget::importColorMapRequested, this, &MainWindow::onImportColorMap);
    connect(inspector_, &PropertyInspectorWidget::editColorMapsRequested, this, &MainWindow::onEditColorMaps);
    connect(inspector_, &PropertyInspectorWidget::editDisplayerLegendRequested, this, &MainWindow::onEditDisplayerLegend);
    connect(inspector_, &PropertyInspectorWidget::applyPercentileRangeRequested, this, &MainWindow::onApplyPercentileRange);
    connect(inspector_, &PropertyInspectorWidget::discoverPluginsRequested, this, [this]() {
        pluginEcosystem_->discoverAsync(prefs_.pluginSearchPaths);
    });
    connect(inspector_, &PropertyInspectorWidget::runPluginJobRequested, this, [this](const PluginJobSpec& job) {
        QString err;
        const QString resDir = model_.activeResultPath.isEmpty() ? workspaceDir_ : model_.activeResultPath;
        if (!pluginEcosystem_->runPluginJob(job, resDir, sharedFieldPath_, workspaceDir_, err)) {
            QMessageBox::warning(this, QStringLiteral("Plugin Execution Error"), err);
        } else {
            toast_->showMessage(QStringLiteral("Launched plugin: %1").arg(job.solverName));
        }
    });
    connect(inspector_, &PropertyInspectorWidget::runParametricBatchRequested, this, &MainWindow::onRunParametricBatch);
    connect(inspector_, &PropertyInspectorWidget::exportHpcRequested, this, &MainWindow::onExportHpcBundle);
    connect(inspector_, &PropertyInspectorWidget::openToolTabRequested, this, &MainWindow::onOpenToolTab);
    connect(inspector_, &PropertyInspectorWidget::evaluateReportRequested, this, &MainWindow::onEvaluateReport);
    connect(inspector_, &PropertyInspectorWidget::addFieldFunctionRequested, this, &MainWindow::onAddFieldFunction);
    connect(inspector_, &PropertyInspectorWidget::editFieldFunctionRequested, this, &MainWindow::onEditFieldFunction);

    // Design Manager signals
    connect(designManagerWidget_, &DesignManagerWidget::batchCasesEdited, this, [this](const QVector<ParametricRunItem>& updated) {
        SimulationModel next = model_;
        next.batchCases = updated;
        onModelEdited(next, QStringLiteral("Edit Design Study"), false);
    });
    connect(designManagerWidget_, &DesignManagerWidget::runStudyRequested, this, &MainWindow::onRunParametricBatch);
    connect(designManagerWidget_, &DesignManagerWidget::stopStudyRequested, this, &MainWindow::onStopSimulation);
    connect(designManagerWidget_, &DesignManagerWidget::openCaseResultsRequested, this, [this](const QString& dir) {
        if (!dir.isEmpty() && QDir(dir).exists()) {
            model_.activeResultPath = dir;
            loadResultsFromDir(dir, true);
        }
    });

    // Split Compare Viewport signals
    connect(compareSceneCombo_, &QComboBox::currentIndexChanged, this, [this](int) { renderCompareScene(); });
    connect(compareFrameCombo_, &QComboBox::currentIndexChanged, this, [this](int idx) {
        if (!comparePane_->isVisible() || idx < 0) return;
        const QString path = compareFrameCombo_->itemData(idx).toString();
        if (path == QStringLiteral("__active__")) {
            compareSceneWidget_->setSharedDatasets(sharedFieldDataset_, sharedFieldPath_, sharedParticleDataset_, sharedParticlePath_);
            compareSceneWidget_->setTimeAverageDataset(sharedTimeAverageDataset_);
            renderCompareScene();
        } else if (!path.isEmpty() && QFileInfo::exists(path)) {
            const QString avgPath = resultCatalog_.latestAveragePath();
            if (sharedTimeAverageDataset_ && !avgPath.isEmpty() && QFileInfo(path) == QFileInfo(avgPath)) {
                compareSceneWidget_->setSharedDatasets(sharedTimeAverageDataset_, path, sharedParticleDataset_, sharedParticlePath_);
                compareSceneWidget_->setTimeAverageDataset(sharedTimeAverageDataset_);
                renderCompareScene();
            } else {
                QString err;
                if (compareSceneWidget_->loadFieldFileSync(path, err)) {
                    compareSceneWidget_->setTimeAverageDataset(sharedTimeAverageDataset_);
                    renderCompareScene();
                }
            }
        }
    });
    connect(compareSceneWidget_, &VtkSceneWidget::cameraModified, this, [this](const CameraPreset& preset) {
        if (!linkSceneCameras_) return;
        for (auto* sw : openSceneWidgets_) {
            if (sw) sw->applyCameraPresetSilently(preset);
        }
    });
    connect(compareSceneWidget_, &VtkSceneWidget::pointProbeModeChanged, this, [this](bool enabled) {
        if (actPointProbeMode_) {
            const QSignalBlocker b(actPointProbeMode_);
            actPointProbeMode_->setChecked(enabled);
        }
        for (auto* sw : openSceneWidgets_) {
            if (sw && sw->isPointProbeMode() != enabled) sw->setPointProbeMode(enabled);
        }
    });

    // Shared background dataset loader signals
    connect(dataLoader_, &VtkSceneWidget::datasetLoaded, this,
            [this](const QString& path, const QVector<LoadedFieldInfo>& fields) {
        const bool wasLive = liveFieldLoadInFlight_;
        liveFieldLoadInFlight_ = false;
        sharedFieldDataset_ = dataLoader_->activeDataset();
        sharedFieldPath_ = path;
        availableFields_ = fields;
        inspector_->setContextData(availableFields_, pluginEcosystem_->plugins());
        broadcastDatasetsToScenes();
        renderAllOpenScenes();
        refreshXYProfilePlots();
        if (wasLive) {
            statusBar_->setStatusSummary(
                QStringLiteral("Running (live scene at step %1)").arg(static_cast<qulonglong>(lastLiveFieldStep_)));
            return;
        }
        const QString frameLabel = (currentFrameIndex_ >= 0 && currentFrameIndex_ < activeFieldFrames_.size())
            ? activeFieldFrames_[currentFrameIndex_].displayLabel
            : QStringLiteral("Current Frame");
        statusBar_->setStatusSummary(QStringLiteral("Solution ready (%1)").arg(frameLabel));
        appendConsole(QStringLiteral("Loaded solution frame: %1.").arg(frameLabel));
    });
    connect(dataLoader_, &VtkSceneWidget::datasetLoadFailed, this, [this](const QString&, const QString& err) {
        const bool wasLive = liveFieldLoadInFlight_;
        liveFieldLoadInFlight_ = false;
        if (!wasLive) {
            appendConsole(QStringLiteral("Unable to load solution frame: %1").arg(err), true);
        }
    });
    connect(dataLoader_, &VtkSceneWidget::particlesLoaded, this, [this](const QString& path) {
        sharedParticleDataset_ = dataLoader_->activeParticles();
        sharedParticlePath_ = path;
        broadcastDatasetsToScenes();
        renderAllOpenScenes();
        refreshXYProfilePlots();
    });

    // Parallel frontend in-situ pull worker (runs off the Qt UI thread & decouples backend I/O)
    connect(inSituSync_, &InSituSyncController::pullBackendRequested, this, [this](int stride) {
        if (solverController_->isRunning()) {
            solverController_->requestPullField(stride);
        }
    });
    connect(inSituSync_, &InSituSyncController::datasetParsed, this,
            [this](quint64 step,
                   const QString& path,
                   vtkSmartPointer<vtkDataSet> ds,
                   const QVector<LoadedFieldInfo>& fields) {
        liveFieldLoadInFlight_ = false;
        if (!ds) return;
        lastLiveFieldStep_ = step;
        sharedFieldDataset_ = ds;
        sharedFieldPath_ = path;
        availableFields_ = fields;
        inspector_->setContextData(availableFields_, pluginEcosystem_->plugins());
        broadcastDatasetsToScenes();
        renderAllOpenScenes();
        refreshXYProfilePlots();
        const QString stateTag = solverController_->isPaused()
            ? QStringLiteral("Paused (live scene at step %1)")
            : QStringLiteral("Running (live scene at step %1)");
        statusBar_->setStatusSummary(stateTag.arg(static_cast<qulonglong>(step)));
    });
    connect(inSituSync_, &InSituSyncController::parseFailed, this, [this](quint64, const QString&) {
        liveFieldLoadInFlight_ = false;
    });
    connect(inSituSync_, &InSituSyncController::attachedTelemetryBatch, this, [this](const QVector<LiveTelemetry>& batch) {
        for (const auto& sample : batch) {
            feedTelemetrySample(sample);
        }
        if (!batch.isEmpty()) {
            statusBar_->setStatusSummary(
                QStringLiteral("Attached (step %1 | %2 MLUPS)")
                    .arg(static_cast<qulonglong>(batch.last().step))
                    .arg(batch.last().mlups, 0, 'f', 1));
        }
    });

    // SolverController live telemetry & lifecycle
    connect(solverController_, &SolverController::runStarted, this, [this](const QString& label, const QString&) {
        liveFieldLoadInFlight_ = false;
        lastLiveFieldStep_ = 0u;
        monitorInspectorRefreshTimer_.invalidate();
        toolbar_->setSolverRunning(true, false);
        inSituSync_->setSolverActive(true, false);
        leftRunStatus_->resetStages();
        leftRunStatus_->updateStage(QStringLiteral("Preprocess"), QStringLiteral("running"));
        statusBar_->setStatusSummary(resumingRun_
                                         ? QStringLiteral("Continuing: %1").arg(label)
                                         : QStringLiteral("Running: %1").arg(label));
        if (!resumingRun_) {
            inspector_->clearLiveTelemetry();
            for (auto it = plotWidgets_.begin(); it != plotWidgets_.end(); ++it) {
                if (auto* ps = model_.findPlot(it.key())) {
                    if (ps->kind != PlotKind::XYProfile) it.value()->clearSeries();
                }
            }
        }
        toast_->showMessage(resumingRun_
                                ? QStringLiteral("Continuing simulation from checkpoint: %1").arg(label)
                                : QStringLiteral("Simulation started: %1").arg(label));
    });
    connect(solverController_, &SolverController::stageChanged, leftRunStatus_, &LeftRunStatusWidget::updateStage);
    connect(solverController_, &SolverController::progressUpdated, leftRunStatus_, &LeftRunStatusWidget::updateProgress);
    connect(solverController_, &SolverController::telemetryReceived, this, [this](const LiveTelemetry& t) {
        feedTelemetrySample(t);
    });
    connect(solverController_, &SolverController::liveFieldReady, this,
            [this](quint64 step, const QString& filePath) {
        if (filePath.isEmpty() || !QFileInfo::exists(filePath)) return;
        liveFieldLoadInFlight_ = true;
        inSituSync_->notifyBackendFieldReady(step, filePath);
    });
    connect(solverController_, &SolverController::checkpointSaved, this,
            [this](quint64 step, const QString& filePath) {
        const CheckpointInfo ci = ResultCatalog::inspectCheckpoint(filePath);
        if (ci.valid) {
            latestCheckpoint_ = ci;
            toolbar_->setCheckpointInfo(true, ci.step);
            inspector_->setCheckpointInfo(ci);
        }
        toast_->showMessage(QStringLiteral("Checkpoint saved at Step %1.").arg(static_cast<qulonglong>(step)));
    });
    connect(solverController_, &SolverController::pauseStateChanged, this, [this](bool paused) {
        toolbar_->setSolverRunning(solverController_->isRunning(), paused);
        inSituSync_->setSolverActive(solverController_->isRunning(), paused);
        leftRunStatus_->updateStage(QStringLiteral("Solve"), paused ? QStringLiteral("paused") : QStringLiteral("running"));
        statusBar_->setStatusSummary(paused ? QStringLiteral("Paused") : QStringLiteral("Running"));
        toast_->showMessage(paused ? QStringLiteral("Simulation paused. You can inspect or fetch the live field now.")
                                   : QStringLiteral("Simulation resumed."));
    });
    connect(solverController_, &SolverController::snapshotReady, this,
            [this](const QString& stagingResultsDir, const QString& snapshotPath) {
        liveFieldLoadInFlight_ = false;
        if (!snapshotPath.isEmpty() && QFileInfo::exists(snapshotPath)) {
            if (resultCatalog_.loadFromDirectory(stagingResultsDir)) {
                activeFieldFrames_ = resultCatalog_.fieldEntries();
                QStringList labels;
                int matchedIdx = activeFieldFrames_.size() - 1;
                for (int i = 0; i < activeFieldFrames_.size(); ++i) {
                    labels << activeFieldFrames_[i].displayLabel;
                    if (QFileInfo(activeFieldFrames_[i].absolutePath) == QFileInfo(snapshotPath)) {
                        matchedIdx = i;
                    }
                }
                currentFrameIndex_ = matchedIdx;
                toolbar_->setFrameList(labels, currentFrameIndex_);
            }
            dataLoader_->loadFieldFileAsync(snapshotPath, /*bypassCache=*/true);
        } else {
            loadResultsFromDir(stagingResultsDir, true);
        }
        toast_->showMessage(QStringLiteral("Live snapshot loaded."));
    });
    connect(solverController_, &SolverController::consoleLine, this, &MainWindow::appendConsole);
    connect(solverController_, &SolverController::runFinished, this,
            [this](bool ok, int, const QString& finalDir, const QString& msg) {
        liveFieldLoadInFlight_ = false;
        resumingRun_ = false;
        inSituSync_->setSolverActive(false, false);
        toolbar_->setSolverRunning(false, false);
        leftRunStatus_->setSummaryText(ok ? QStringLiteral("Completed") : QStringLiteral("Failed"));
        statusBar_->setStatusSummary(msg);
        appendConsole(QStringLiteral("[CoolLBM] %1").arg(msg), !ok);
        toast_->showMessage(msg);
        if (ok && !finalDir.isEmpty()) {
            model_.activeResultPath = finalDir;
            loadResultsFromDir(finalDir, true);
        } else {
            refreshCheckpointBadge();
        }
    });
    connect(solverController_, &SolverController::batchItemStatusChanged, this,
            [this](const QString& id, const QString& status, const QString& resDir) {
        for (auto& b : model_.batchCases) {
            if (b.id == id) {
                b.status = status;
                if (!resDir.isEmpty()) {
                    b.resultDir = resDir;
                    DesignManagerWidget::extractMetricsFromResultDir(resDir, b);
                }
                break;
            }
        }
        if (designManagerWidget_) designManagerWidget_->refreshFromModel(&model_);
        if (inspector_->currentNodeKey() == QStringLiteral("tools.batch")) {
            inspector_->inspectNode(QStringLiteral("tools.batch"), model_);
        }
    });
    connect(solverController_, &SolverController::batchFinished, this, [this](int okCnt, int failCnt) {
        if (designManagerWidget_) {
            designManagerWidget_->setRunningState(false);
            designManagerWidget_->refreshFromModel(&model_);
        }
        toast_->showMessage(QStringLiteral("Parametric study finished: %1 completed, %2 failed.").arg(okCnt).arg(failCnt));
    });

    // Plugin ecosystem
    connect(pluginEcosystem_, &PluginEcosystem::discoveryFinished, this, [this](const QVector<DiscoveredPlugin>& plugins) {
        inspector_->setContextData(availableFields_, plugins);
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

    // Animation playback timer
    animTimer_->setInterval(300);
    connect(animTimer_, &QTimer::timeout, this, &MainWindow::onAnimationTimerTick);
}

void MainWindow::applyThemeAndDensity(ThemeMode mode, FontDensity density) {
    ThemeManager::apply(*qApp, mode, density);
    if (titleBar_) titleBar_->applyTheme(mode);
    toolbar_->applyTheme(mode);
    leftRunStatus_->applyTheme(mode);
    statusBar_->applyTheme(mode);
    simTree_->applyTheme(mode);
    for (auto* sw : openSceneWidgets_) {
        if (sw) sw->applyTheme(mode);
    }
    if (compareSceneWidget_) compareSceneWidget_->applyTheme(mode);
    if (designManagerWidget_) designManagerWidget_->applyTheme(mode);
    for (auto* pw : plotWidgets_) {
        if (pw) pw->applyTheme(mode);
    }
    simTree_->rebuildFromModel(model_, simTree_->selectedNodeKey());
}

void MainWindow::broadcastDatasetsToScenes() {
    for (auto* sw : openSceneWidgets_) {
        if (sw) {
            sw->setSharedDatasets(sharedFieldDataset_, sharedFieldPath_, sharedParticleDataset_, sharedParticlePath_);
            sw->setTimeAverageDataset(sharedTimeAverageDataset_);
        }
    }
    if (compareSceneWidget_ && comparePane_ && comparePane_->isVisible()) {
        if (compareFrameCombo_ && compareFrameCombo_->currentData().toString() == QStringLiteral("__active__")) {
            compareSceneWidget_->setSharedDatasets(sharedFieldDataset_, sharedFieldPath_, sharedParticleDataset_, sharedParticlePath_);
            compareSceneWidget_->setTimeAverageDataset(sharedTimeAverageDataset_);
            renderCompareScene();
        }
    }
}

void MainWindow::renderAllOpenScenes() {
    // Prune tabs for deleted scenes & sync tab titles
    const QList<QString> openIds = openSceneWidgets_.keys();
    for (const QString& sid : openIds) {
        const auto* scene = model_.findScene(sid);
        auto* sw = openSceneWidgets_.value(sid);
        if (!scene) {
            const int idx = workspaceTabs_->indexOf(sw);
            if (idx >= 0) workspaceTabs_->removeTab(idx);
            openSceneWidgets_.remove(sid);
            if (sw) sw->deleteLater();
            continue;
        }
        const int idx = workspaceTabs_->indexOf(sw);
        if (idx >= 0) {
            QString tabLabel = scene->name;
            tabLabel.replace(QStringLiteral("&"), QStringLiteral("&&"));
            workspaceTabs_->setTabText(idx, tabLabel);
        }
        if (sw) sw->renderScene(*scene, model_);
    }
}

void MainWindow::closeAllSceneTabs() {
    const QList<QString> openIds = openSceneWidgets_.keys();
    for (const QString& sid : openIds) {
        auto* sw = openSceneWidgets_.take(sid);
        if (!sw) continue;
        const int idx = workspaceTabs_->indexOf(sw);
        if (idx >= 0) workspaceTabs_->removeTab(idx);
        sw->deleteLater();
    }
}

VtkSceneWidget* MainWindow::activeSceneWidget() const {
    if (auto* current = qobject_cast<VtkSceneWidget*>(workspaceTabs_->currentWidget())) {
        return current;
    }
    if (!openSceneWidgets_.isEmpty()) {
        return openSceneWidgets_.begin().value();
    }
    return nullptr;
}

QString MainWindow::activeSceneId() const {
    if (auto* sw = activeSceneWidget()) return sw->sceneId();
    return model_.scenes.isEmpty() ? QString() : model_.scenes.first().id;
}

PlotWidget* MainWindow::ensurePlotWidget(const PlotSpec& spec) {
    if (auto* existing = plotWidgets_.value(spec.id, nullptr)) {
        existing->setTitle(spec.name);
        if (spec.kind != PlotKind::XYProfile || !spec.xAxisTitle.isEmpty() || !spec.yAxisTitle.isEmpty()) {
            existing->setAxisLabels(spec.xAxisTitle, spec.yAxisTitle);
        }
        existing->setLogScaleY(spec.logScaleY);
        const int idx = workspaceTabs_->indexOf(existing);
        if (idx >= 0) workspaceTabs_->setTabText(idx, escapeTabAmpersand(spec.name));
        return existing;
    }
    auto* pw = new PlotWidget(spec.name, spec.xAxisTitle, spec.yAxisTitle, this);
    pw->setLogScaleY(spec.logScaleY);
    pw->applyTheme(prefs_.themeMode);
    pw->hide();
    connect(pw, &PlotWidget::spectralAnalysisRequested, this, [this, pw]() {
        onOpenSpectralAnalysis(pw);
    });
    plotWidgets_.insert(spec.id, pw);
    return pw;
}

void MainWindow::refreshAllViews(bool rebuildScenes, const QString& preserveNodeKey) {
    const QString keepKey = preserveNodeKey.isEmpty() ? simTree_->selectedNodeKey() : preserveNodeKey;
    simTree_->rebuildFromModel(model_, keepKey);
    inspector_->inspectNode(simTree_->selectedNodeKey(), model_);
    syncRawTomlView();
    if (designManagerWidget_) designManagerWidget_->refreshFromModel(&model_);
    refreshComparePaneCombos();

    // Prune plot tabs/widgets removed by deletion or undo
    const QList<QString> existingPlotIds = plotWidgets_.keys();
    for (const QString& pid : existingPlotIds) {
        if (!model_.findPlot(pid)) {
            if (auto* pw = plotWidgets_.take(pid)) {
                const int idx = workspaceTabs_->indexOf(pw);
                if (idx >= 0) workspaceTabs_->removeTab(idx);
                pw->deleteLater();
            }
        }
    }

    // Keep open scene tabs and titles synchronized even when rebuildScenes == false
    const QList<QString> openSceneIds = openSceneWidgets_.keys();
    for (const QString& sid : openSceneIds) {
        const auto* sc = model_.findScene(sid);
        auto* sw = openSceneWidgets_.value(sid);
        if (!sc) {
            const int idx = workspaceTabs_->indexOf(sw);
            if (idx >= 0) workspaceTabs_->removeTab(idx);
            openSceneWidgets_.remove(sid);
            if (sw) sw->deleteLater();
            continue;
        }
        const int idx = workspaceTabs_->indexOf(sw);
        if (idx >= 0) {
            workspaceTabs_->setTabText(idx, escapeTabAmpersand(sc->name));
        }
    }

    // Keep plot widget titles/axes synchronized
    for (const auto& ps : model_.plots) {
        ensurePlotWidget(ps);
    }
    refreshXYProfilePlots();

    if (rebuildScenes) {
        renderAllOpenScenes();
        if (comparePane_ && comparePane_->isVisible()) renderCompareScene();
    }
    updateWindowTitleBadge();
}

void MainWindow::syncForcePlotModesAndHistory(const QHash<QString, bool>& prevForceModes) {
    bool anyForceModeChanged = false;
    for (auto& ps : model_.plots) {
        if (ps.kind != PlotKind::Forces) continue;
        if (prevForceModes.contains(ps.id) && prevForceModes.value(ps.id) != ps.forceCoefficientMode) {
            anyForceModeChanged = true;
            const QString curY = ps.yAxisTitle.trimmed();
            if (curY.isEmpty() ||
                curY == QStringLiteral("Force (N)") ||
                curY == QStringLiteral("Force Coefficient (-)")) {
                ps.yAxisTitle = ps.forceCoefficientMode
                    ? QStringLiteral("Force Coefficient (-)")
                    : QStringLiteral("Force (N)");
            }
            if (auto* pw = plotWidgets_.value(ps.id, nullptr)) {
                pw->setAxisLabels(ps.xAxisTitle, ps.yAxisTitle);
                pw->clearSeries(true);
            }
        }
    }
    if (anyForceModeChanged) {
        const QString csv = resultCatalog_.latestMonitorCsvPath();
        if (!csv.isEmpty() && QFileInfo::exists(csv)) {
            loadMonitorCsvHistory(csv);
        }
    }
}

void MainWindow::syncRawTomlView() {
    rawTomlEditor_->setPlainText(QString::fromStdString(coollbm::generic::format_coollbm_deck_toml(model_.deck)));
}

void MainWindow::onModelEdited(const SimulationModel& updated,
                               const QString& undoDescription,
                               bool rebuildScenes) {
    QHash<QString, bool> prevForceModes;
    for (const auto& ps : model_.plots) {
        if (ps.kind == PlotKind::Forces) prevForceModes.insert(ps.id, ps.forceCoefficientMode);
    }
    const auto preservedBaseDir = !updated.deck.base_dir.empty()
        ? updated.deck.base_dir
        : model_.deck.base_dir;

    const QJsonObject beforeJson = model_.toJson();
    const QJsonObject afterJson = updated.toJson();
    model_ = updated;
    if (model_.deck.base_dir.empty() && !preservedBaseDir.empty()) {
        model_.deck.base_dir = preservedBaseDir;
    }
    setDirty(true);
    syncForcePlotModesAndHistory(prevForceModes);
    refreshAllViews(rebuildScenes);

    undoStack_->push(new SimulationSnapshotCommand(
        undoDescription,
        beforeJson,
        afterJson,
        [this, rebuildScenes, preservedBaseDir](const QJsonObject& snapshot) {
            SimulationModel restored;
            QString err;
            if (SimulationModel::fromJson(snapshot, restored, err)) {
                QHash<QString, bool> oldModes;
                for (const auto& ps : model_.plots) {
                    if (ps.kind == PlotKind::Forces) oldModes.insert(ps.id, ps.forceCoefficientMode);
                }
                if (restored.deck.base_dir.empty()) {
                    restored.deck.base_dir = !model_.deck.base_dir.empty() ? model_.deck.base_dir : preservedBaseDir;
                }
                model_ = restored;
                setDirty(true);
                syncForcePlotModesAndHistory(oldModes);
                refreshAllViews(rebuildScenes);
            }
        }));
}

void MainWindow::onNodeSelected(const QString& nodeKey) {
    int selBox = -1;
    if (nodeKey.startsWith(QStringLiteral("nesting.box:"))) {
        selBox = nodeKey.mid(12).toInt();
    } else if (activeNestingBoxGizmoIndex_ >= 0) {
        onNestingBoxGizmoToggled(activeNestingBoxGizmoIndex_, false);
    }
    for (auto* sw : openSceneWidgets_) {
        if (sw) sw->setSelectedNestingBox(selBox);
    }
    if (selBox >= 0 || activeNestingBoxGizmoIndex_ >= 0) {
        renderAllOpenScenes();
    }
    inspector_->inspectNode(nodeKey, model_);
    // If the clicked node belongs to an already-open Scene tab, focus it seamlessly.
    if (nodeKey.startsWith(QStringLiteral("scene.item:"))) {
        const QString sid = nodeKey.mid(11);
        if (auto* sw = openSceneWidgets_.value(sid, nullptr)) {
            workspaceTabs_->setCurrentWidget(sw);
        }
    } else if (nodeKey.startsWith(QStringLiteral("displayer.item:"))) {
        const QStringList parts = nodeKey.mid(15).split(':');
        if (!parts.isEmpty()) {
            if (auto* sw = openSceneWidgets_.value(parts[0], nullptr)) {
                workspaceTabs_->setCurrentWidget(sw);
            }
        }
    } else if (nodeKey.startsWith(QStringLiteral("plot.item:"))) {
        const QString pid = nodeKey.mid(10);
        if (auto* pw = plotWidgets_.value(pid, nullptr)) {
            if (workspaceTabs_->indexOf(pw) >= 0) workspaceTabs_->setCurrentWidget(pw);
        }
    }
}

void MainWindow::onNodeActivated(const QString& nodeKey) {
    if (nodeKey == QStringLiteral("continua.models") || nodeKey == QStringLiteral("continua.physics_root")) {
        onSelectModels();
    } else if (nodeKey.startsWith(QStringLiteral("scene.item:"))) {
        onOpenSceneTab(nodeKey.mid(11));
    } else if (nodeKey.startsWith(QStringLiteral("scene.attrs:"))) {
        onOpenSceneTab(nodeKey.mid(12));
    } else if (nodeKey.startsWith(QStringLiteral("scene.view:"))) {
        onOpenSceneTab(nodeKey.mid(11));
    } else if (nodeKey.startsWith(QStringLiteral("plot.item:"))) {
        onOpenPlotTab(nodeKey.mid(10));
    } else if (nodeKey.startsWith(QStringLiteral("report.item:"))) {
        onEvaluateReport(nodeKey.mid(12));
    } else if (nodeKey.startsWith(QStringLiteral("fieldfn.item:"))) {
        onEditFieldFunction(nodeKey.mid(13));
    } else if (nodeKey == QStringLiteral("tools.tables") ||
               nodeKey == QStringLiteral("tools.toml") ||
               nodeKey == QStringLiteral("tools.batch")) {
        onOpenToolTab(nodeKey);
    }
}

void MainWindow::onSelectModels() {
    SelectModelsDialog dlg(model_.deck, this);
    if (dlg.exec() != QDialog::Accepted) return;
    SimulationModel next = model_;
    next.deck = dlg.updatedDeck();
    onModelEdited(next, QStringLiteral("Select Physics Models"), true);
    toast_->showMessage(QStringLiteral("Updated Physics Continuum models."));
}

void MainWindow::onApplyRawToml() {
    coollbm::generic::CoolLBMDeck parsed;
    std::string err;
    if (!coollbm::generic::parse_coollbm_deck_text(
            rawTomlEditor_->toPlainText().toStdString(), model_.deck.base_dir, parsed, err)) {
        QMessageBox::warning(this, QStringLiteral("Deck Validation Error"), QString::fromStdString(err));
        return;
    }
    SimulationModel next = model_;
    next.deck = parsed;
    onModelEdited(next, QStringLiteral("Apply .coollbm Source Edits"), true);
    toast_->showMessage(QStringLiteral("Applied .coollbm deck changes."));
}

void MainWindow::onRevertRawToml() {
    syncRawTomlView();
}

void MainWindow::onNewProject() {
    if (solverController_->isRunning()) {
        showInfoOrLog(QStringLiteral("Simulation Running"),
                      QStringLiteral("Stop the active simulation before creating a new project."));
        return;
    }
    if (!confirmDiscardChanges()) return;
    CaseTemplateDialog dlg(this);
    if (dlg.exec() != QDialog::Accepted) return;

    resetSessionWorkspace(/*rotateWorkspaceDir=*/true);
    model_ = SimulationModel::createTemplate(dlg.selectedTemplate());
    currentProjectPath_.clear();
    undoStack_->clear();
    for (const auto& ps : model_.plots) ensurePlotWidget(ps);

    setDirty(false);
    syncProjectVisualizationAssets();
    if (!model_.scenes.isEmpty()) {
        onOpenSceneTab(model_.scenes.first().id);
    }
    refreshAllViews(true, QStringLiteral("continua.models"));
    toast_->showMessage(QStringLiteral("Created simulation: %1").arg(QString::fromStdString(model_.deck.case_name)));
}

bool MainWindow::openPath(const QString& path) {
    if (solverController_->isRunning()) {
        showInfoOrLog(QStringLiteral("Simulation Running"),
                      QStringLiteral("Stop the active simulation before opening another project or deck."));
        return false;
    }
    const QFileInfo fi(path);
    if (!fi.exists()) {
        showWarningOrLog(QStringLiteral("Open Failed"), QStringLiteral("File not found: %1").arg(path));
        return false;
    }
    QString err;
    if (fi.suffix().compare(QStringLiteral("clbm"), Qt::CaseInsensitive) == 0) {
        const bool reopeningSame = !currentProjectPath_.isEmpty() &&
            fi.absoluteFilePath().compare(QFileInfo(currentProjectPath_).absoluteFilePath(), Qt::CaseInsensitive) == 0;
        if (reopeningSame) {
            projectLock_.reset();
        }

        const QString oldWs = workspaceDir_;
        QString extractedWs;
        SimulationModel loaded;
        std::unique_ptr<QLockFile> newLock;
        if (!ProjectArchive::loadProject(path, prefs_.cacheRootOverride, loaded, extractedWs, newLock, err)) {
            if (reopeningSame) {
                QString relockErr;
                projectLock_ = ProjectArchive::acquireProjectLock(currentProjectPath_, relockErr);
            }
            showWarningOrLog(QStringLiteral("Open .clbm Error"), err);
            return false;
        }

        resetSessionWorkspace(/*rotateWorkspaceDir=*/false);
        projectLock_ = std::move(newLock);
        workspaceDir_ = extractedWs;
        if (!oldWs.isEmpty() && oldWs != extractedWs && ProjectArchive::hasValidOwnershipMarker(oldWs)) {
            ProjectArchive::removeOwnedCacheDirectory(oldWs);
        }
        syncProjectVisualizationAssets();
        statusBar_->setWorkspacePath(workspaceDir_);
        model_ = loaded;
        model_.ensureDefaultScenesAndPlots();

        // Re-anchor archived parametric batch result directories into the newly extracted workspace
        for (auto& bc : model_.batchCases) {
            if (!bc.resultDir.isEmpty() && QDir(bc.resultDir).exists()) continue;
            if (bc.id.isEmpty()) continue;
            const QString cand1 = QDir(workspaceDir_).filePath(QStringLiteral("batch/%1/results").arg(bc.id));
            const QString cand2 = QDir(workspaceDir_).filePath(QStringLiteral("batch/%1").arg(bc.id));
            if (QDir(cand1).exists()) {
                bc.resultDir = cand1;
            } else if (QDir(cand2).exists()) {
                bc.resultDir = cand2;
            }
        }

        currentProjectPath_ = path;
        undoStack_->clear();
        setDirty(false);
        prefs_.addRecentFile(path);
        prefs_.save();

        if (!model_.scenes.isEmpty()) onOpenSceneTab(model_.scenes.first().id);
        refreshAllViews(true, QStringLiteral("continua.models"));
        const QString resDir = QDir(workspaceDir_).filePath(QStringLiteral("results"));
        if (QDir(resDir).exists()) {
            loadResultsFromDir(resDir, true);
        } else if (!model_.activeResultPath.isEmpty() && QDir(model_.activeResultPath).exists()) {
            loadResultsFromDir(model_.activeResultPath, true);
        }
        toast_->showMessage(QStringLiteral("Opened simulation: %1").arg(fi.fileName()));
        return true;
    }

    coollbm::generic::CoolLBMDeck deck;
    std::string deckErr;
    if (!coollbm::generic::parse_coollbm_deck(path.toStdString(), deck, deckErr)) {
        showWarningOrLog(QStringLiteral("Import .coollbm Error"), QString::fromStdString(deckErr));
        return false;
    }
    resetSessionWorkspace(/*rotateWorkspaceDir=*/true);
    model_ = SimulationModel{};
    model_.deck = deck;
    model_.ensureDefaultScenesAndPlots();
    currentProjectPath_.clear();
    undoStack_->clear();
    setDirty(true);

    if (!model_.scenes.isEmpty()) onOpenSceneTab(model_.scenes.first().id);
    refreshAllViews(true, QStringLiteral("continua.models"));
    const QString autoResDir = QDir(fi.absolutePath()).filePath(QString::fromStdString(deck.output_dir));
    if (QFileInfo::exists(QDir(autoResDir).filePath(QStringLiteral("output_manifest.json")))) {
        model_.activeResultPath = autoResDir;
        loadResultsFromDir(autoResDir, true);
    }
    toast_->showMessage(QStringLiteral("Imported .coollbm deck: %1").arg(fi.fileName()));
    return true;
}

void MainWindow::onOpenProject() {
    if (solverController_->isRunning()) {
        showInfoOrLog(QStringLiteral("Simulation Running"),
                      QStringLiteral("Stop the active simulation before opening another project."));
        return;
    }
    if (!confirmDiscardChanges()) return;
    const QString path = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("Open CoolLBM Simulation or Deck"),
        QString(),
        QStringLiteral("CoolLBM Files (*.clbm *.coollbm);;CoolLBM Simulation (*.clbm);;CoolLBM Deck (*.coollbm)"));
    if (!path.isEmpty()) openPath(path);
}

void MainWindow::onImportDeck() {
    if (solverController_->isRunning()) {
        showInfoOrLog(QStringLiteral("Simulation Running"),
                      QStringLiteral("Stop the active simulation before importing a deck."));
        return;
    }
    if (!confirmDiscardChanges()) return;
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Import .coollbm Deck"), QString(), QStringLiteral("CoolLBM Deck (*.coollbm *.toml)"));
    if (!path.isEmpty()) openPath(path);
}

bool MainWindow::saveProjectToPath(const QString& targetPath, QString& errOut) {
    // Capture live camera state for any open Scene before archiving.
    for (auto it = openSceneWidgets_.constBegin(); it != openSceneWidgets_.constEnd(); ++it) {
        if (auto* sc = model_.findScene(it.key()); sc && it.value()) {
            sc->currentView = it.value()->captureCameraPreset(sc->name);
            sc->hasSavedView = true;
        }
    }
    return ProjectArchive::saveProject(targetPath, model_, workspaceDir_, errOut);
}

void MainWindow::onSaveProject() {
    if (currentProjectPath_.isEmpty()) {
        onSaveProjectAs();
        return;
    }
    QString err;
    if (!saveProjectToPath(currentProjectPath_, err)) {
        showWarningOrLog(QStringLiteral("Save Error"), err);
        return;
    }
    setDirty(false);
    prefs_.addRecentFile(currentProjectPath_);
    prefs_.save();
    toast_->showMessage(QStringLiteral("Saved: %1").arg(QFileInfo(currentProjectPath_).fileName()));
}

void MainWindow::onSaveProjectAs() {
    const QString suggested = currentProjectPath_.isEmpty()
        ? QString::fromStdString(model_.deck.case_name) + QStringLiteral(".clbm")
        : currentProjectPath_;
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Save CoolLBM Simulation"), suggested, QStringLiteral("CoolLBM Simulation (*.clbm)"));
    if (path.isEmpty()) return;
    const QString targetPath = path.endsWith(QStringLiteral(".clbm"), Qt::CaseInsensitive)
        ? path
        : (path + QStringLiteral(".clbm"));
    const bool sameFile = !currentProjectPath_.isEmpty() &&
        QFileInfo(targetPath).absoluteFilePath().compare(
            QFileInfo(currentProjectPath_).absoluteFilePath(), Qt::CaseInsensitive) == 0;

    std::unique_ptr<QLockFile> newLock;
    if (!sameFile) {
        QString lockErr;
        newLock = ProjectArchive::acquireProjectLock(targetPath, lockErr);
        if (!newLock) {
            showWarningOrLog(QStringLiteral("Save Error"), lockErr);
            return;
        }
    }

    QString saveErr;
    if (!saveProjectToPath(targetPath, saveErr)) {
        showWarningOrLog(QStringLiteral("Save Error"), saveErr);
        return;
    }

    currentProjectPath_ = targetPath;
    if (!sameFile) {
        projectLock_ = std::move(newLock);
    }
    setDirty(false);
    prefs_.addRecentFile(currentProjectPath_);
    prefs_.save();
    toast_->showMessage(QStringLiteral("Saved: %1").arg(QFileInfo(currentProjectPath_).fileName()));
}

void MainWindow::onExportDeck() {
    const QString path = QFileDialog::getSaveFileName(
        this,
        QStringLiteral("Export .coollbm Deck"),
        QString::fromStdString(model_.deck.case_name) + QStringLiteral(".coollbm"),
        QStringLiteral("CoolLBM Deck (*.coollbm)"));
    if (path.isEmpty()) return;
    std::string err;
    if (!coollbm::generic::write_coollbm_deck_toml(model_.deck, path.toStdString(), err)) {
        QMessageBox::warning(this, QStringLiteral("Export Error"), QString::fromStdString(err));
        return;
    }
    toast_->showMessage(QStringLiteral("Exported deck: %1").arg(QFileInfo(path).fileName()));
}

void MainWindow::syncLiveModeActions() {
    if (actLiveSceneUpdates_) {
        const QSignalBlocker b(actLiveSceneUpdates_);
        actLiveSceneUpdates_->setChecked(prefs_.liveSceneUpdates);
    }
    if (actSyncFrontendPull_) {
        const QSignalBlocker b(actSyncFrontendPull_);
        actSyncFrontendPull_->setChecked(prefs_.liveSyncMode == LiveSyncMode::FrontendPull);
    }
    if (actSyncManualPull_) {
        const QSignalBlocker b(actSyncManualPull_);
        actSyncManualPull_->setChecked(prefs_.liveSyncMode == LiveSyncMode::ManualPull);
    }
    if (actSyncBackendStream_) {
        const QSignalBlocker b(actSyncBackendStream_);
        actSyncBackendStream_->setChecked(prefs_.liveSyncMode == LiveSyncMode::BackendStream);
    }
}

void MainWindow::refreshCheckpointBadge() {
    CheckpointInfo ci = resultCatalog_.latestCheckpoint();
    if (!ci.valid && !workspaceDir_.isEmpty()) {
        ci = ResultCatalog::inspectCheckpoint(
            QDir(workspaceDir_).filePath(QStringLiteral("results/checkpoints/latest.clbmchk")));
    }
    if (!ci.valid && !model_.activeResultPath.isEmpty()) {
        ci = ResultCatalog::inspectCheckpoint(
            QDir(model_.activeResultPath).filePath(QStringLiteral("checkpoints/latest.clbmchk")));
    }
    latestCheckpoint_ = ci;
    toolbar_->setCheckpointInfo(ci.valid, ci.step);
    inspector_->setCheckpointInfo(ci);
    if (inspector_->currentNodeKey() == QStringLiteral("reports.diagnostics") ||
        inspector_->currentNodeKey() == QStringLiteral("sim.root") ||
        inspector_->currentNodeKey() == QStringLiteral("reports.root")) {
        inspector_->inspectNode(inspector_->currentNodeKey(), model_);
    }
}

void MainWindow::onToggleLiveSceneUpdates(bool enabled) {
    prefs_.liveSceneUpdates = enabled;
    prefs_.save();
    syncLiveModeActions();
    inSituSync_->configure(enabled ? prefs_.liveSyncMode : LiveSyncMode::ManualPull,
                           prefs_.liveSceneIntervalMs,
                           prefs_.liveSceneStride);
    if (solverController_->isRunning()) {
        const bool backendStream = enabled && prefs_.liveSyncMode == LiveSyncMode::BackendStream;
        solverController_->setLiveFieldIntervalMs(backendStream ? prefs_.liveSceneIntervalMs : 0);
    }
    toast_->showMessage(enabled ? QStringLiteral("Live scene updates enabled.")
                                : QStringLiteral("Live scene updates paused (manual fetch remains available)."));
}

void MainWindow::onExportFlowField() {
    if (!sharedFieldDataset_) {
        QMessageBox::information(this, QStringLiteral("Export Flow Field"),
                                 QStringLiteral("Load or compute a 3D flow-field solution before exporting."));
        return;
    }

    const QString baseName = QString::fromStdString(model_.deck.output_prefix.empty()
                                                        ? model_.deck.case_name
                                                        : model_.deck.output_prefix);
    const QString defaultDir = !model_.activeResultPath.isEmpty()
        ? model_.activeResultPath
        : (!currentProjectPath_.isEmpty() ? QFileInfo(currentProjectPath_).absolutePath() : QDir::homePath());

    QPointer<VtkSceneWidget> previewScene = activeSceneWidget();
    auto previewCb = [previewScene](bool visible, const double bounds[6]) {
        if (previewScene) {
            previewScene->setExportPreviewBox(visible, bounds);
        }
    };

    FlowFieldExportDialog dlg(sharedFieldDataset_, baseName, activeFieldFrames_.size(), defaultDir, previewCb, this);
    if (dlg.exec() != QDialog::Accepted) return;

    const FieldExportOptions opts = dlg.options();
    const QVector<ResultEntry> framesSnap = activeFieldFrames_;
    if (!opts.exportAllFrames || framesSnap.size() <= 1) {
        QString summary, err;
        if (!FieldExporter::exportDataSet(sharedFieldDataset_, opts, summary, err)) {
            showWarningOrLog(QStringLiteral("Export Flow Field Error"), err);
            return;
        }
        appendConsole(QStringLiteral("[Export] %1").arg(summary));
        toast_->showMessage(summary);
        return;
    }

    // Batch export across all indexed time frames into target directory
    const QDir outDir(opts.outputPath);
    if (!outDir.exists() && !QDir().mkpath(opts.outputPath)) {
        showWarningOrLog(QStringLiteral("Export Flow Field Error"),
                         QStringLiteral("Unable to create export directory: %1").arg(opts.outputPath));
        return;
    }

    QProgressDialog progress(QStringLiteral("Exporting %1 flow-field frames...").arg(framesSnap.size()),
                             QStringLiteral("Cancel"), 0, framesSnap.size(), this);
    progress.setWindowModality(Qt::WindowModal);
    progress.setMinimumDuration(150);

    const QString ext = FieldExporter::formatExtension(opts.format);
    int exportedCount = 0;
    QString lastErr;
    for (int i = 0; i < framesSnap.size(); ++i) {
        if (progress.wasCanceled()) break;
        progress.setValue(i);
        progress.setLabelText(QStringLiteral("Exporting frame %1 of %2 (%3)...")
                                  .arg(i + 1)
                                  .arg(framesSnap.size())
                                  .arg(framesSnap[i].displayLabel));
        QCoreApplication::processEvents();

        const ResultEntry& frame = framesSnap[i];
        vtkSmartPointer<vtkDataSet> ds;
        if (QFileInfo(frame.absolutePath) == QFileInfo(sharedFieldPath_)) {
            ds = sharedFieldDataset_;
        } else {
            QString readErr;
            ds = VtkSceneWidget::readDatasetFromFile(frame.absolutePath, readErr);
            if (!ds) {
                lastErr = readErr;
                continue;
            }
        }

        FieldExportOptions frameOpts = opts;
        frameOpts.exportAllFrames = false;
        const QString stem = (frame.step > 0)
            ? QStringLiteral("%1_step_%2").arg(baseName).arg(static_cast<qulonglong>(frame.step), 6, 10, QLatin1Char('0'))
            : QStringLiteral("%1_frame_%2").arg(baseName).arg(i, 4, 10, QLatin1Char('0'));
        frameOpts.outputPath = outDir.filePath(stem + QStringLiteral(".") + ext);

        QString frameSummary, frameErr;
        if (FieldExporter::exportDataSet(ds, frameOpts, frameSummary, frameErr)) {
            ++exportedCount;
        } else {
            lastErr = frameErr;
        }
    }
    progress.setValue(framesSnap.size());

    if (exportedCount == 0) {
        showWarningOrLog(QStringLiteral("Export Flow Field Error"),
                         lastErr.isEmpty() ? QStringLiteral("No frames were exported.") : lastErr);
        return;
    }
    const QString batchMsg = QStringLiteral("Exported %1 of %2 flow-field frame(s) to %3%4.")
        .arg(exportedCount)
        .arg(framesSnap.size())
        .arg(opts.outputPath,
             opts.useBoundingBox ? QStringLiteral(" (cropped to 3D bounding box)") : QString());
    appendConsole(QStringLiteral("[Export] %1").arg(batchMsg));
    toast_->showMessage(batchMsg);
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
        appendConsole(QStringLiteral("No solution outputs found in selected folder."));
        return;
    }
    const QVector<int> levels = resultCatalog_.availableFieldLevels();
    if (levels.size() <= 1) {
        activeFieldLevelFilter_ = -2;
    } else if (activeFieldLevelFilter_ >= 0 && !levels.contains(activeFieldLevelFilter_)) {
        activeFieldLevelFilter_ = -2;
    }
    toolbar_->setFieldLevels(levels, activeFieldLevelFilter_);
    activeFieldFrames_ = resultCatalog_.fieldEntries(activeFieldLevelFilter_);
    QStringList labels;
    for (const auto& e : activeFieldFrames_) labels << e.displayLabel;
    const int targetIdx = activeFieldFrames_.isEmpty() ? -1 : (jumpToLatest ? activeFieldFrames_.size() - 1 : 0);
    toolbar_->setFrameList(labels, targetIdx);
    if (targetIdx >= 0) {
        onFrameIndexSelected(targetIdx);
    }
    const auto particles = resultCatalog_.particleEntries();
    if (!particles.isEmpty()) {
        dataLoader_->loadParticleFileAsync(particles.last().absolutePath);
    }
    const auto probes = resultCatalog_.probeCsvEntries();
    if (!probes.isEmpty()) {
        QString csvErr;
        tableWidget_->loadCsv(probes.first().absolutePath, csvErr);

        // Populate ALL Probe Monitor 2D plots from point probe CSVs (time,point_index,x,y,z,ux,uy,uz)
        QVector<QPair<PlotWidget*, QString>> probePlots;
        for (const auto& ps : model_.plots) {
            if (ps.kind == PlotKind::ProbeMonitor) {
                auto* pw = ensurePlotWidget(ps);
                pw->clearSeries(true);
                probePlots.append({pw, ps.sourceProbeName});
            }
        }
        if (!probePlots.isEmpty()) {
            for (const auto& pe : probes) {
                QFile pf(pe.absolutePath);
                if (!pf.open(QIODevice::ReadOnly | QIODevice::Text)) continue;
                const QString hdrLine = QString::fromUtf8(pf.readLine()).trimmed().toLower();
                const QStringList hcols = hdrLine.split(',');
                int iTime = hcols.indexOf(QStringLiteral("time"));
                if (iTime < 0) iTime = hcols.indexOf(QStringLiteral("time_s"));
                const int iPidx = hcols.indexOf(QStringLiteral("point_index"));
                const int iUx = hcols.indexOf(QStringLiteral("ux"));
                const int iUy = hcols.indexOf(QStringLiteral("uy"));
                const int iUz = hcols.indexOf(QStringLiteral("uz"));
                if (iTime < 0 || iUx < 0 || iUy < 0 || iUz < 0) continue;

                // Read rows; only plot single-point probes (max point_index == 0) onto time-history monitor
                QVector<QPair<double, double>> pts;
                bool isMultiPointLine = false;
                while (!pf.atEnd()) {
                    const QString line = QString::fromUtf8(pf.readLine()).trimmed();
                    if (line.isEmpty()) continue;
                    const QStringList c = line.split(',');
                    if (c.size() <= qMax(qMax(iTime, iUx), qMax(iUy, iUz))) continue;
                    if (iPidx >= 0 && iPidx < c.size() && c[iPidx].toInt() > 0) {
                        isMultiPointLine = true;
                        break;
                    }
                    const double t = c[iTime].toDouble();
                    const double ux = c[iUx].toDouble();
                    const double uy = c[iUy].toDouble();
                    const double uz = c[iUz].toDouble();
                    pts.append({t, std::sqrt(ux * ux + uy * uy + uz * uz)});
                }
                if (isMultiPointLine || pts.isEmpty()) continue;
                const QString seriesName = QFileInfo(pe.absolutePath).completeBaseName();
                for (const auto& pp : probePlots) {
                    if (!pp.second.isEmpty() && pp.second != seriesName) continue;
                    for (const auto& pt : pts) {
                        pp.first->appendPoint(seriesName, pt.first, pt.second);
                    }
                }
            }
        }
    }

    // Populate Acoustic Signal, Spectrum, and Directivity plots from acoustics/ CSVs
    {
        const auto acSignals = resultCatalog_.acousticsSignalCsvEntries();
        const auto acSpectra = resultCatalog_.acousticsSpectrumCsvEntries();
        const QString acSummary = resultCatalog_.acousticsSummaryCsvPath();

        for (const auto& ps : model_.plots) {
            if (ps.kind == PlotKind::AcousticSignal && !acSignals.isEmpty()) {
                auto* pw = ensurePlotWidget(ps);
                pw->clearSeries(true);
                for (const auto& se : acSignals) {
                    QFile f(se.absolutePath);
                    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) continue;
                    const QStringList h = QString::fromUtf8(f.readLine()).trimmed().toLower().split(',');
                    const int iT = h.indexOf(QStringLiteral("time"));
                    const int iP = (h.indexOf(QStringLiteral("p_total")) >= 0)
                        ? h.indexOf(QStringLiteral("p_total"))
                        : h.indexOf(QStringLiteral("p_fluct"));
                    const int iIdx = (h.indexOf(QStringLiteral("observer_index")) >= 0)
                        ? h.indexOf(QStringLiteral("observer_index"))
                        : h.indexOf(QStringLiteral("point_index"));
                    if (iT < 0 || iP < 0) continue;
                    const QString base = QFileInfo(se.absolutePath).completeBaseName();
                    while (!f.atEnd()) {
                        const QString line = QString::fromUtf8(f.readLine()).trimmed();
                        if (line.isEmpty()) continue;
                        const QStringList c = line.split(',');
                        if (c.size() <= qMax(iT, iP)) continue;
                        const int rIdx = (iIdx >= 0 && iIdx < c.size()) ? c[iIdx].toInt() : 0;
                        if (rIdx > 3) continue; // keep plot legible for large arrays
                        pw->appendPoint(QStringLiteral("%1[%2]").arg(base).arg(rIdx), c[iT].toDouble(), c[iP].toDouble());
                    }
                }
            } else if (ps.kind == PlotKind::AcousticSpectrum && !acSpectra.isEmpty()) {
                auto* pw = ensurePlotWidget(ps);
                pw->clearSeries(true);
                for (const auto& se : acSpectra) {
                    if (se.category != QStringLiteral("acoustics_spectrum_csv")) continue;
                    QFile f(se.absolutePath);
                    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) continue;
                    const QStringList h = QString::fromUtf8(f.readLine()).trimmed().toLower().split(',');
                    const int iF = h.indexOf(QStringLiteral("freq_hz"));
                    const int iSpl = h.indexOf(QStringLiteral("spl_db"));
                    const int iIdx = h.indexOf(QStringLiteral("receiver_index"));
                    const int iLbl = h.indexOf(QStringLiteral("label"));
                    if (iF < 0 || iSpl < 0) continue;
                    while (!f.atEnd()) {
                        const QString line = QString::fromUtf8(f.readLine()).trimmed();
                        if (line.isEmpty()) continue;
                        const QStringList c = line.split(',');
                        if (c.size() <= qMax(iF, iSpl)) continue;
                        const int rIdx = (iIdx >= 0 && iIdx < c.size()) ? c[iIdx].toInt() : 0;
                        if (rIdx > 3) continue;
                        const double freq = c[iF].toDouble();
                        if (freq <= 0.0) continue;
                        const QString lbl = (iLbl >= 0 && iLbl < c.size()) ? c[iLbl] : QStringLiteral("ch_%1").arg(rIdx);
                        pw->appendPoint(lbl, freq, c[iSpl].toDouble());
                    }
                }
            } else if (ps.kind == PlotKind::AcousticDirectivity && !acSummary.isEmpty()) {
                auto* pw = ensurePlotWidget(ps);
                pw->clearSeries(true);
                QFile f(acSummary);
                if (f.open(QIODevice::ReadOnly | QIODevice::Text)) {
                    const QStringList h = QString::fromUtf8(f.readLine()).trimmed().toLower().split(',');
                    const int iKind = h.indexOf(QStringLiteral("kind"));
                    const int iGrp = h.indexOf(QStringLiteral("group"));
                    const int iAng = h.indexOf(QStringLiteral("angle_deg"));
                    const int iOaspl = h.indexOf(QStringLiteral("oaspl_db"));
                    if (iAng >= 0 && iOaspl >= 0) {
                        while (!f.atEnd()) {
                            const QString line = QString::fromUtf8(f.readLine()).trimmed();
                            if (line.isEmpty()) continue;
                            const QStringList c = line.split(',');
                            if (c.size() <= qMax(iAng, iOaspl)) continue;
                            const QString series = QStringLiteral("%1:%2")
                                .arg(iKind >= 0 && iKind < c.size() ? c[iKind] : QStringLiteral("ac"),
                                     iGrp >= 0 && iGrp < c.size() ? c[iGrp] : QStringLiteral("group"));
                            pw->appendPoint(series, c[iAng].toDouble(), c[iOaspl].toDouble());
                        }
                    }
                }
            }
        }
    }
    const QString monitorCsv = resultCatalog_.latestMonitorCsvPath();
    if (!monitorCsv.isEmpty()) {
        loadMonitorCsvHistory(monitorCsv);
    }
    sharedTimeAverageDataset_ = nullptr;
    const QString avgPath = resultCatalog_.latestAveragePath();
    if (!avgPath.isEmpty() && QFileInfo::exists(avgPath)) {
        QString avgErr;
        sharedTimeAverageDataset_ = VtkSceneWidget::readDatasetFromFile(avgPath, avgErr);
    }
    broadcastDatasetsToScenes();
    refreshComparePaneCombos();
    refreshCheckpointBadge();
    appendConsole(QStringLiteral("Loaded %1 solution frame(s) and %2 monitor table(s).")
                      .arg(activeFieldFrames_.size())
                      .arg(probes.size() + (monitorCsv.isEmpty() ? 0 : 1)));
}

void MainWindow::loadMonitorCsvHistory(const QString& csvPath) {
    QFile f(csvPath);
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) return;
    const QString headerLine = QString::fromUtf8(f.readLine()).trimmed().toLower();
    const QStringList cols = headerLine.split(',');
    auto colIdx = [&](const char* name) { return cols.indexOf(QString::fromLatin1(name)); };

    const int iStep = colIdx("step");
    if (iStep < 0) return;
    const int iTime = colIdx("time_s");
    const int iMlups = colIdx("mlups");
    const int iBw = colIdx("bandwidth_gbs");
    const int iMaxU = colIdx("max_u");
    const int iMeanU = colIdx("mean_u");
    const int iRmsU = colIdx("rms_u");
    const int iResU = colIdx("residual_u");
    const int iResRho = colIdx("residual_rho");
    const int iResKe = colIdx("residual_ke");
    const int iResT = colIdx("residual_temp");
    const int iKe = colIdx("kinetic_energy");
    const int iMeanKe = colIdx("mean_kinetic_energy");
    const int iMass = colIdx("fluid_mass");
    const int iMeanRho = colIdx("mean_rho");
    const int iRhoDev = colIdx("rho_dev_rms");
    const int iMeanT = colIdx("mean_temp");
    const int iMinT = colIdx("min_temp");
    const int iMaxT = colIdx("max_temp");
    const int iThE = colIdx("thermal_energy");
    const int iFx = colIdx("force_x");
    const int iFy = colIdx("force_y");
    const int iFz = colIdx("force_z");
    const int iFmag = colIdx("force_mag");
    const int iTx = colIdx("torque_x");
    const int iTy = colIdx("torque_y");
    const int iTz = colIdx("torque_z");
    const int iCd = colIdx("cd");
    const int iCl = colIdx("cl");
    const int iCs = colIdx("cs");
    const int iCmx = colIdx("cm_x");
    const int iCmy = colIdx("cm_y");
    const int iCmz = colIdx("cm_z");
    const int iIbmRms = colIdx("ibm_rms_slip");
    const int iIbmMax = colIdx("ibm_max_slip");
    const int iNutMean = colIdx("mean_nu_t_ratio");
    const int iNutMax = colIdx("max_nu_t_ratio");

    QVector<PlotWidget*> resPlots;
    QVector<QPair<PlotWidget*, bool>> forcePlots;
    QVector<PlotWidget*> energyPlots;
    QVector<PlotWidget*> perfPlots;
    for (const auto& ps : model_.plots) {
        if (ps.kind == PlotKind::Residuals) resPlots.append(ensurePlotWidget(ps));
        else if (ps.kind == PlotKind::Forces) forcePlots.append({ensurePlotWidget(ps), ps.forceCoefficientMode});
        else if (ps.kind == PlotKind::Energy) energyPlots.append(ensurePlotWidget(ps));
        else if (ps.kind == PlotKind::Performance) perfPlots.append(ensurePlotWidget(ps));
    }
    for (auto* p : resPlots) p->clearSeries(true);
    for (const auto& fp : forcePlots) fp.first->clearSeries(true);
    for (auto* p : energyPlots) p->clearSeries(true);
    for (auto* p : perfPlots) p->clearSeries(true);

    auto val = [](const QStringList& row, int idx) -> double {
        return (idx >= 0 && idx < row.size()) ? row[idx].toDouble() : 0.0;
    };

    LiveTelemetry lastSample;
    bool hasAnyRow = false;
    while (!f.atEnd()) {
        const QString line = QString::fromUtf8(f.readLine()).trimmed();
        if (line.isEmpty()) continue;
        const QStringList r = line.split(',');
        if (r.size() <= iStep) continue;
        bool stepOk = false;
        const double step = r[iStep].toDouble(&stepOk);
        if (!stepOk) continue;
        hasAnyRow = true;

        lastSample.step = static_cast<std::uint64_t>(qMax(0.0, step));
        lastSample.totalSteps = qMax(lastSample.step, model_.deck.resolved_steps);
        lastSample.timeS = val(r, iTime);
        lastSample.mlups = val(r, iMlups);
        lastSample.bandwidthGbs = val(r, iBw);
        lastSample.maxU = val(r, iMaxU);
        lastSample.meanU = val(r, iMeanU);
        lastSample.rmsU = val(r, iRmsU);
        lastSample.residualU = val(r, iResU);
        lastSample.residualRho = val(r, iResRho);
        lastSample.residualKe = val(r, iResKe);
        lastSample.residualTemp = val(r, iResT);
        lastSample.kineticEnergy = val(r, iKe);
        lastSample.meanKineticEnergy = val(r, iMeanKe);
        lastSample.fluidMass = val(r, iMass);
        lastSample.meanRho = val(r, iMeanRho);
        lastSample.rhoDevRms = val(r, iRhoDev);
        lastSample.meanTemp = val(r, iMeanT);
        lastSample.minTemp = val(r, iMinT);
        lastSample.maxTemp = val(r, iMaxT);
        lastSample.thermalEnergy = val(r, iThE);
        lastSample.hasTemperature = (std::fabs(lastSample.meanTemp) > 0.0 || std::fabs(lastSample.maxTemp) > 0.0);
        lastSample.forceX = val(r, iFx);
        lastSample.forceY = val(r, iFy);
        lastSample.forceZ = val(r, iFz);
        lastSample.forceMag = val(r, iFmag);
        lastSample.torqueX = val(r, iTx);
        lastSample.torqueY = val(r, iTy);
        lastSample.torqueZ = val(r, iTz);
        lastSample.cd = val(r, iCd);
        lastSample.cl = val(r, iCl);
        lastSample.cs = val(r, iCs);
        lastSample.cmX = val(r, iCmx);
        lastSample.cmY = val(r, iCmy);
        lastSample.cmZ = val(r, iCmz);
        lastSample.ibmRmsSlip = val(r, iIbmRms);
        lastSample.ibmMaxSlip = val(r, iIbmMax);
        lastSample.hasForces = (lastSample.forceMag > 0.0 || lastSample.ibmRmsSlip > 0.0 || std::fabs(lastSample.cd) > 0.0);
        lastSample.meanNuTRatio = val(r, iNutMean);
        lastSample.maxNuTRatio = val(r, iNutMax);
        lastSample.hasSgs = (lastSample.maxNuTRatio > 0.0);

        for (auto* resPlot : resPlots) {
            if (lastSample.residualU > 0.0) resPlot->appendPoint(QStringLiteral("Velocity |du|"), step, lastSample.residualU);
            if (lastSample.residualRho > 0.0) resPlot->appendPoint(QStringLiteral("Continuity |drho|"), step, lastSample.residualRho);
            if (lastSample.residualKe > 0.0) resPlot->appendPoint(QStringLiteral("Kinetic Energy |dEk|"), step, lastSample.residualKe);
            if (lastSample.hasTemperature && lastSample.residualTemp > 0.0) {
                resPlot->appendPoint(QStringLiteral("Thermal |dT|"), step, lastSample.residualTemp);
            }
            if (lastSample.hasForces && lastSample.ibmRmsSlip > 0.0) {
                resPlot->appendPoint(QStringLiteral("IBM Slip RMS"), step, lastSample.ibmRmsSlip);
            }
        }
        if (lastSample.hasForces) {
            for (const auto& fp : forcePlots) {
                if (fp.second) {
                    fp.first->appendPoint(QStringLiteral("Cd (Drag)"), step, lastSample.cd);
                    fp.first->appendPoint(QStringLiteral("Cl (Lift)"), step, lastSample.cl);
                    fp.first->appendPoint(QStringLiteral("Cs (Side)"), step, lastSample.cs);
                } else {
                    fp.first->appendPoint(QStringLiteral("Fx (Drag)"), step, lastSample.forceX);
                    fp.first->appendPoint(QStringLiteral("Fy (Side)"), step, lastSample.forceY);
                    fp.first->appendPoint(QStringLiteral("Fz (Lift)"), step, lastSample.forceZ);
                    fp.first->appendPoint(QStringLiteral("|F|"), step, lastSample.forceMag);
                }
            }
        }
        for (auto* energyPlot : energyPlots) {
            energyPlot->appendPoint(QStringLiteral("Kinetic Energy"), step, lastSample.kineticEnergy);
            energyPlot->appendPoint(QStringLiteral("Specific KE"), step, lastSample.meanKineticEnergy);
            energyPlot->appendPoint(QStringLiteral("Fluid Mass"), step, lastSample.fluidMass);
            if (lastSample.hasTemperature) {
                energyPlot->appendPoint(QStringLiteral("Thermal Energy"), step, lastSample.thermalEnergy);
            }
        }
        for (auto* perfPlot : perfPlots) {
            perfPlot->appendPoint(QStringLiteral("MLUPS"), step, lastSample.mlups);
            perfPlot->appendPoint(QStringLiteral("Bandwidth (GB/s)"), step, lastSample.bandwidthGbs);
        }
    }
    if (hasAnyRow) {
        hasLatestTelemetry_ = true;
        latestTelemetry_ = lastSample;
        inspector_->setLiveTelemetry(lastSample);
        if (inspector_->currentNodeKey() == QStringLiteral("monitors.root")) {
            inspector_->inspectNode(QStringLiteral("monitors.root"), model_);
        }
    }
}

void MainWindow::onFrameIndexSelected(int index) {
    if (index < 0 || index >= activeFieldFrames_.size()) return;
    currentFrameIndex_ = index;
    QStringList labels;
    for (const auto& e : activeFieldFrames_) labels << e.displayLabel;
    toolbar_->setFrameList(labels, currentFrameIndex_);
    const std::uint64_t frameStep = activeFieldFrames_[currentFrameIndex_].step;
    for (auto* sw : openSceneWidgets_) {
        if (sw) sw->setCurrentSimulationStep(frameStep);
    }
    dataLoader_->loadFieldFileAsync(activeFieldFrames_[currentFrameIndex_].absolutePath);
}

void MainWindow::onFieldLevelSelected(int levelFilter) {
    activeFieldLevelFilter_ = levelFilter;
    activeFieldFrames_ = resultCatalog_.fieldEntries(activeFieldLevelFilter_);
    QStringList labels;
    for (const auto& e : activeFieldFrames_) labels << e.displayLabel;
    const int targetIdx = activeFieldFrames_.isEmpty() ? -1 : (activeFieldFrames_.size() - 1);
    toolbar_->setFrameList(labels, targetIdx);
    if (targetIdx >= 0) {
        onFrameIndexSelected(targetIdx);
    }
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
    toast_->showMessage(QStringLiteral("Simulation setup validated cleanly."));
}

void MainWindow::onRunSimulation() {
    if (solverController_->isRunning()) {
        if (solverController_->isPaused()) {
            solverController_->resume();
        }
        return;
    }

    refreshCheckpointBadge();
    QString resumePath;
    QString carryResultsDir;
    if (latestCheckpoint_.valid && QFileInfo::exists(latestCheckpoint_.filePath)) {
        const SimulationDiagnostics diag = model_.computeDiagnostics();
        if (diag.valid && latestCheckpoint_.step < diag.steps) {
            resumePath = latestCheckpoint_.filePath;
            carryResultsDir = !model_.activeResultPath.isEmpty()
                ? model_.activeResultPath
                : QDir(workspaceDir_).filePath(QStringLiteral("results"));
        } else if (diag.valid && latestCheckpoint_.step >= diag.steps) {
            const auto ret = QMessageBox::question(
                this,
                QStringLiteral("Simulation Already Completed"),
                QStringLiteral("A saved checkpoint already exists at Step %1 (current target: %2 steps).\n\n"
                               "Increase Maximum Steps to continue from Step %1, or click Yes to clear the previous solution and restart cleanly from Step 0.")
                    .arg(static_cast<qulonglong>(latestCheckpoint_.step))
                    .arg(static_cast<qulonglong>(diag.steps)),
                QMessageBox::Yes | QMessageBox::Cancel);
            if (ret != QMessageBox::Yes) return;
            clearWorkspaceSolutionData(true, true, true, false);
        }
    }

    inSituSync_->detachDirectory();
    if (actDetachDirectory_) actDetachDirectory_->setEnabled(false);

    resumingRun_ = !resumePath.isEmpty();
    QString err;
    if (!solverController_->startSingleRun(model_, workspaceDir_, prefs_, err, resumePath, carryResultsDir)) {
        resumingRun_ = false;
        appendConsole(QStringLiteral("[Launch Error] %1").arg(err), true);
        QMessageBox::warning(this, QStringLiteral("Cannot Start Simulation"), err);
    }
}

void MainWindow::onRestartFromZero() {
    if (solverController_->isRunning()) {
        const auto ret = QMessageBox::question(
            this,
            QStringLiteral("Restart Simulation from Step 0"),
            QStringLiteral("Stop the active simulation, clear previous results and checkpoints, and start a fresh run from Step 0?"),
            QMessageBox::Yes | QMessageBox::Cancel);
        if (ret != QMessageBox::Yes) return;
        solverController_->forceKill();
        inSituSync_->setSolverActive(false, false);
        toolbar_->setSolverRunning(false, false);
    } else if (!activeFieldFrames_.isEmpty() || latestCheckpoint_.valid) {
        const auto ret = QMessageBox::question(
            this,
            QStringLiteral("Restart Simulation from Step 0"),
            QStringLiteral("Clear existing solution data and restart the simulation cleanly from Step 0?"),
            QMessageBox::Yes | QMessageBox::Cancel);
        if (ret != QMessageBox::Yes) return;
    }

    inSituSync_->detachDirectory();
    if (actDetachDirectory_) actDetachDirectory_->setEnabled(false);

    clearWorkspaceSolutionData(true, true, true, false);
    resumingRun_ = false;
    QString err;
    if (!solverController_->startSingleRun(model_, workspaceDir_, prefs_, err)) {
        appendConsole(QStringLiteral("[Launch Error] %1").arg(err), true);
        QMessageBox::warning(this, QStringLiteral("Cannot Start Simulation"), err);
    }
}

void MainWindow::onPauseResumeSimulation() {
    if (!solverController_->isRunning()) return;
    if (solverController_->isPaused()) solverController_->resume();
    else solverController_->pause();
}

void MainWindow::onPullLiveField() {
    if (!solverController_->isRunning()) {
        toast_->showMessage(QStringLiteral("Start a simulation first to fetch live fields."));
        return;
    }
    inSituSync_->requestImmediatePull(prefs_.liveSceneStride);
    toast_->showMessage(QStringLiteral("Fetching latest 3D flow field on background worker..."));
}

void MainWindow::onSnapshotSimulation() {
    if (!solverController_->isRunning()) return;
    solverController_->requestSnapshot();
}

void MainWindow::onSaveCheckpointNow() {
    if (!solverController_->isRunning()) {
        toast_->showMessage(QStringLiteral("No active solver run to checkpoint."));
        return;
    }
    solverController_->requestCheckpoint();
}

void MainWindow::onStopSimulation() {
    if (solverController_->isRunning()) {
        solverController_->stopAndSave();
    }
}

void MainWindow::clearWorkspaceSolutionData(bool clearFields,
                                            bool clearCheckpoints,
                                            bool clearMonitors,
                                            bool clearConsole) {
    inSituSync_->detachDirectory();
    if (actDetachDirectory_) actDetachDirectory_->setEnabled(false);

    if (animTimer_->isActive()) {
        animTimer_->stop();
        toolbar_->setAnimationPlaying(false);
    }

    const QString wsResults = QDir::cleanPath(QDir(workspaceDir_).filePath(QStringLiteral("results")));
    const QString activeClean = QDir::cleanPath(model_.activeResultPath);
    const bool activeInsideWorkspace = !activeClean.isEmpty() &&
        activeClean.startsWith(QDir::cleanPath(workspaceDir_), Qt::CaseInsensitive);

    auto removeDirSafe = [](const QString& path) {
        QDir d(path);
        if (d.exists()) d.removeRecursively();
    };

    if (clearFields) {
        removeDirSafe(QDir(wsResults).filePath(QStringLiteral("vtk")));
        removeDirSafe(QDir(wsResults).filePath(QStringLiteral("vtkhdf")));
        removeDirSafe(QDir(wsResults).filePath(QStringLiteral("netcdf")));
        removeDirSafe(QDir(wsResults).filePath(QStringLiteral("particles")));
        removeDirSafe(QDir(wsResults).filePath(QStringLiteral(".live")));
        QFile::remove(QDir(wsResults).filePath(QStringLiteral("output_manifest.json")));

        dataLoader_->clearLoadedResults();
        sharedFieldDataset_ = nullptr;
        sharedTimeAverageDataset_ = nullptr;
        sharedParticleDataset_ = nullptr;
        sharedFieldPath_.clear();
        sharedParticlePath_.clear();
        availableFields_.clear();
        activeFieldFrames_.clear();
        currentFrameIndex_ = -1;
        toolbar_->setFrameList({}, -1);
        inspector_->setContextData(availableFields_, pluginEcosystem_->plugins());
        if (compareSceneWidget_) compareSceneWidget_->clearLoadedResults();
        broadcastDatasetsToScenes();
        renderAllOpenScenes();
        refreshXYProfilePlots();
    }

    if (clearCheckpoints) {
        removeDirSafe(QDir(wsResults).filePath(QStringLiteral("checkpoints")));
        latestCheckpoint_ = CheckpointInfo{};
        toolbar_->setCheckpointInfo(false, 0u);
        inspector_->setCheckpointInfo(CheckpointInfo{});
    }

    if (clearMonitors) {
        removeDirSafe(QDir(wsResults).filePath(QStringLiteral("monitors")));
        removeDirSafe(QDir(wsResults).filePath(QStringLiteral("probes")));
        hasLatestTelemetry_ = false;
        latestTelemetry_ = LiveTelemetry{};
        inspector_->clearLiveTelemetry();
        for (auto it = plotWidgets_.begin(); it != plotWidgets_.end(); ++it) {
            if (auto* ps = model_.findPlot(it.key())) {
                if (ps->kind != PlotKind::XYProfile) it.value()->clearSeries(true);
            }
        }
    }

    if (clearFields && clearCheckpoints && clearMonitors) {
        removeDirSafe(wsResults);
        removeDirSafe(QDir(workspaceDir_).filePath(QStringLiteral(".runs")));
        resultCatalog_.clear();
        model_.activeResultPath.clear();
        leftRunStatus_->resetStages();
        leftRunStatus_->setSummaryText(QStringLiteral("Ready"));
    } else if (activeInsideWorkspace && QDir(wsResults).exists()) {
        resultCatalog_.loadFromDirectory(wsResults);
    } else if (clearFields && !activeInsideWorkspace) {
        resultCatalog_.clear();
        model_.activeResultPath.clear();
    }

    if (clearFields) {
        refreshComparePaneCombos();
        if (comparePane_ && comparePane_->isVisible()) renderCompareScene();
    }

    if (clearConsole && consoleOutput_) {
        consoleOutput_->clear();
        printWelcomeBanner();
    }

    refreshCheckpointBadge();
    if (inspector_->currentNodeKey() == QStringLiteral("monitors.root") ||
        inspector_->currentNodeKey() == QStringLiteral("reports.diagnostics") ||
        inspector_->currentNodeKey() == QStringLiteral("sim.root")) {
        inspector_->inspectNode(inspector_->currentNodeKey(), model_);
    }
    statusBar_->setStatusSummary(QStringLiteral("Solution cleared"));
}

void MainWindow::onClearSolution() {
    if (solverController_->isRunning()) {
        QMessageBox::information(this, QStringLiteral("Clear Solution"),
                                 QStringLiteral("Stop the active simulation before clearing solution data."));
        return;
    }

    refreshCheckpointBadge();
    const QString wsClean = QDir::cleanPath(workspaceDir_);
    const QString activeClean = QDir::cleanPath(model_.activeResultPath);
    const bool externalDir = !activeClean.isEmpty() && !activeClean.startsWith(wsClean, Qt::CaseInsensitive);

    ClearSolutionDialog dlg(latestCheckpoint_.valid, latestCheckpoint_.step, externalDir, this);
    if (dlg.exec() != QDialog::Accepted) return;

    const ClearSolutionOptions opts = dlg.options();
    if (!opts.clearFields && !opts.clearCheckpoints && !opts.clearMonitors && !opts.clearConsole) return;
    clearWorkspaceSolutionData(opts.clearFields, opts.clearCheckpoints, opts.clearMonitors, opts.clearConsole);
    appendConsole(QStringLiteral("[Solution] Cleared selected solution data."));
    toast_->showMessage(QStringLiteral("Cleared selected solution data."));
}

void MainWindow::onRunParametricBatch() {
    inSituSync_->detachDirectory();
    if (actDetachDirectory_) actDetachDirectory_->setEnabled(false);
    QString err;
    if (!solverController_->startParametricBatch(model_, workspaceDir_, prefs_, err)) {
        QMessageBox::warning(this, QStringLiteral("Parametric Study Error"), err);
        return;
    }
    if (designManagerWidget_) designManagerWidget_->setRunningState(true);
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
        const QString stl = QFileDialog::getOpenFileName(this, QStringLiteral("Import Surface Mesh (STL)"), QString(), QStringLiteral("STL Mesh (*.stl)"));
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
    onModelEdited(next, QStringLiteral("Add %1 Part").arg(kind), true);
    simTree_->selectNodeByKey(QStringLiteral("geom.item:%1").arg(model_.deck.geometries.size() - 1));
}

void MainWindow::onRemoveGeometry(int index) {
    if (index < 0 || index >= static_cast<int>(model_.deck.geometries.size())) return;
    SimulationModel next = model_;
    next.deck.geometries.erase(next.deck.geometries.begin() + index);
    onModelEdited(next, QStringLiteral("Delete Geometry Part"), true);
}

void MainWindow::onAddNestingBox() {
    SimulationModel next = model_;
    const SimulationDiagnostics d = next.computeDiagnostics();
    std::array<double, 3> pMin = next.deck.origin;
    std::array<double, 3> pMax = {
        next.deck.origin[0] + std::max(1.0e-3, static_cast<double>(d.grid[0]) * d.dx),
        next.deck.origin[1] + std::max(1.0e-3, static_cast<double>(d.grid[1]) * d.dx),
        next.deck.origin[2] + std::max(1.0e-3, static_cast<double>(d.grid[2]) * d.dx)
    };
    if (!next.deck.nesting_boxes.empty()) {
        pMin = next.deck.nesting_boxes.back().min_corner;
        pMax = next.deck.nesting_boxes.back().max_corner;
    }
    coollbm::generic::BoxRefinementSpec box;
    const int lvl = static_cast<int>(next.deck.nesting_boxes.size()) + 1;
    box.name = QStringLiteral("L%1_%2x").arg(lvl).arg(1 << lvl).toStdString();
    for (int a = 0; a < 3; ++a) {
        const double span = std::max(1.0e-4, pMax[a] - pMin[a]);
        const double inset = 0.18 * span;
        box.min_corner[a] = (a == 2 && std::fabs(pMin[2] - next.deck.origin[2]) < 1.0e-6) ? pMin[2] : (pMin[a] + inset);
        box.max_corner[a] = pMax[a] - inset;
    }
    next.deck.nesting_enabled = true;
    next.deck.nesting_z_interfaces.clear();
    next.deck.nesting_boxes.push_back(box);
    onModelEdited(next, QStringLiteral("Add 3D Refinement Box"), true);
    simTree_->selectNodeByKey(QStringLiteral("nesting.box:%1").arg(model_.deck.nesting_boxes.size() - 1));
    toast_->showMessage(QStringLiteral("Added 3D refinement box '%1'.").arg(QString::fromStdString(box.name)));
}

void MainWindow::onFitNestingBoxToGeometry(int geomIndex) {
    if (geomIndex < 0 || geomIndex >= static_cast<int>(model_.deck.geometries.size())) return;
    SimulationModel next = model_;
    const auto& g = next.deck.geometries[static_cast<std::size_t>(geomIndex)];
    const SimulationDiagnostics d = next.computeDiagnostics();
    const double domMin[3] = {next.deck.origin[0], next.deck.origin[1], next.deck.origin[2]};
    const double domMax[3] = {
        next.deck.origin[0] + std::max(1.0e-3, static_cast<double>(d.grid[0]) * d.dx),
        next.deck.origin[1] + std::max(1.0e-3, static_cast<double>(d.grid[1]) * d.dx),
        next.deck.origin[2] + std::max(1.0e-3, static_cast<double>(d.grid[2]) * d.dx)
    };
    std::array<double, 3> gMin = {0.0, 0.0, 0.0};
    std::array<double, 3> gMax = {0.0, 0.0, 0.0};
    if (g.kind == coollbm::generic::GeometryKind::Box) {
        if (g.has_min_max) { gMin = g.min_corner; gMax = g.max_corner; }
        else {
            for (int a = 0; a < 3; ++a) {
                gMin[a] = g.center[a] - 0.5 * std::fabs(g.size[a]);
                gMax[a] = g.center[a] + 0.5 * std::fabs(g.size[a]);
            }
        }
    } else if (g.kind == coollbm::generic::GeometryKind::Sphere) {
        for (int a = 0; a < 3; ++a) { gMin[a] = g.center[a] - g.radius; gMax[a] = g.center[a] + g.radius; }
    } else if (g.kind == coollbm::generic::GeometryKind::Cylinder) {
        const int ax = (g.axis == 'x' || g.axis == 'X') ? 0 : ((g.axis == 'y' || g.axis == 'Y') ? 1 : 2);
        for (int a = 0; a < 3; ++a) {
            const double half = (a == ax) ? (0.5 * g.height) : g.radius;
            gMin[a] = g.center[a] - half;
            gMax[a] = g.center[a] + half;
        }
    } else if (g.kind == coollbm::generic::GeometryKind::Stl && !g.file.empty()) {
        std::filesystem::path p(g.file);
        if (!p.is_absolute() && !next.deck.base_dir.empty()) p = next.deck.base_dir / p;
        const StlMeshQuality mq = VtkSceneWidget::inspectStlMesh(QString::fromStdString(p.generic_string()));
        if (mq.valid) {
            gMin = {mq.bounds[0] * g.scale + g.translate[0], mq.bounds[2] * g.scale + g.translate[1], mq.bounds[4] * g.scale + g.translate[2]};
            gMax = {mq.bounds[1] * g.scale + g.translate[0], mq.bounds[3] * g.scale + g.translate[1], mq.bounds[5] * g.scale + g.translate[2]};
        } else {
            for (int a = 0; a < 3; ++a) { gMin[a] = domMin[a] + 0.25 * (domMax[a] - domMin[a]); gMax[a] = domMax[a] - 0.25 * (domMax[a] - domMin[a]); }
        }
    }
    coollbm::generic::BoxRefinementSpec box;
    const int lvl = static_cast<int>(next.deck.nesting_boxes.size()) + 1;
    box.name = QStringLiteral("L%1_%2").arg(lvl).arg(QString::fromStdString(g.name)).toStdString();
    for (int a = 0; a < 3; ++a) {
        const double span = std::max(4.0 * d.dx, gMax[a] - gMin[a]);
        const double padLo = (a == 0) ? 0.45 * span : 0.35 * span;
        const double padHi = (a == 0) ? 1.25 * span : 0.35 * span; // generous wake extension in +X
        box.min_corner[a] = std::max(domMin[a] + (a == 2 ? 0.0 : 2.0 * d.dx), gMin[a] - padLo);
        box.max_corner[a] = std::min(domMax[a] - 2.0 * d.dx, gMax[a] + padHi);
    }
    next.deck.nesting_enabled = true;
    next.deck.nesting_z_interfaces.clear();
    next.deck.nesting_boxes.push_back(box);
    onModelEdited(next, QStringLiteral("Fit Refinement Box Around %1").arg(QString::fromStdString(g.name)), true);
    simTree_->selectNodeByKey(QStringLiteral("nesting.box:%1").arg(model_.deck.nesting_boxes.size() - 1));
    toast_->showMessage(QStringLiteral("Created 3D refinement box around '%1'.").arg(QString::fromStdString(g.name)));
}

void MainWindow::onMoveNestingBox(int index, int delta) {
    const int dst = index + delta;
    if (index < 0 || dst < 0 || index >= static_cast<int>(model_.deck.nesting_boxes.size()) ||
        dst >= static_cast<int>(model_.deck.nesting_boxes.size())) return;
    SimulationModel next = model_;
    std::swap(next.deck.nesting_boxes[static_cast<std::size_t>(index)],
              next.deck.nesting_boxes[static_cast<std::size_t>(dst)]);
    onModelEdited(next, QStringLiteral("Reorder 3D Refinement Boxes"), true);
    simTree_->selectNodeByKey(QStringLiteral("nesting.box:%1").arg(dst));
}

void MainWindow::onRemoveNestingBox(int index) {
    if (index < 0 || index >= static_cast<int>(model_.deck.nesting_boxes.size())) return;
    if (activeNestingBoxGizmoIndex_ == index) {
        onNestingBoxGizmoToggled(index, false);
    }
    SimulationModel next = model_;
    next.deck.nesting_boxes.erase(next.deck.nesting_boxes.begin() + index);
    if (next.deck.nesting_boxes.empty() && next.deck.nesting_z_interfaces.empty()) {
        next.deck.nesting_enabled = false;
    }
    onModelEdited(next, QStringLiteral("Delete 3D Refinement Box"), true);
    simTree_->selectNodeByKey(QStringLiteral("continua.nesting"));
}

void MainWindow::onNestingBoxGizmoToggled(int index, bool enabled) {
    activeNestingBoxGizmoIndex_ = (enabled && index >= 0 && index < static_cast<int>(model_.deck.nesting_boxes.size())) ? index : -1;
    inspector_->setActiveNestingBoxGizmo(activeNestingBoxGizmoIndex_);
    double bounds[6] = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0};
    if (activeNestingBoxGizmoIndex_ >= 0) {
        const auto& b = model_.deck.nesting_boxes[static_cast<std::size_t>(activeNestingBoxGizmoIndex_)];
        bounds[0] = std::min(b.min_corner[0], b.max_corner[0]);
        bounds[1] = std::max(b.min_corner[0], b.max_corner[0]);
        bounds[2] = std::min(b.min_corner[1], b.max_corner[1]);
        bounds[3] = std::max(b.min_corner[1], b.max_corner[1]);
        bounds[4] = std::min(b.min_corner[2], b.max_corner[2]);
        bounds[5] = std::max(b.min_corner[2], b.max_corner[2]);
    }
    if (auto* sw = activeSceneWidget()) {
        sw->setInteractiveNestingBox(activeNestingBoxGizmoIndex_, activeNestingBoxGizmoIndex_ >= 0 ? bounds : nullptr);
    }
}

void MainWindow::onAddDerivedPart(const QString& kindName) {
    SimulationModel next = model_;
    const SimulationDiagnostics d = next.computeDiagnostics();
    const double ox = next.deck.origin[0];
    const double oy = next.deck.origin[1];
    const double oz = next.deck.origin[2];
    const double lx = qMax(1.0e-3, d.grid[0] * d.dx);
    const double ly = qMax(1.0e-3, d.grid[1] * d.dx);
    const double lz = qMax(1.0e-3, d.grid[2] * d.dx);

    DerivedPartSpec p;
    p.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
    p.kind = derivedPartKindFromName(kindName);
    p.name = QStringLiteral("%1 %2").arg(derivedPartKindName(p.kind)).arg(next.derivedParts.size() + 1);
    p.planeOrigin = {ox + 0.5 * lx, oy + 0.5 * ly, oz + 0.5 * lz};
    p.planeNormal = {0.0, 0.0, 1.0};
    p.boxMin = {ox + 0.1 * lx, oy + 0.1 * ly, oz + 0.1 * lz};
    p.boxMax = {ox + 0.9 * lx, oy + 0.9 * ly, oz + 0.9 * lz};
    p.seedStart = {ox + 0.12 * lx, oy + 0.15 * ly, oz + 0.5 * lz};
    p.seedEnd = {ox + 0.12 * lx, oy + 0.85 * ly, oz + 0.5 * lz};
    next.derivedParts.append(p);

    onModelEdited(next, QStringLiteral("New Derived Part: %1").arg(p.name), true);
    simTree_->selectNodeByKey(QStringLiteral("derived.item:%1").arg(p.id));
    toast_->showMessage(QStringLiteral("Created %1. Assign it to any Scene Displayer to visualize.").arg(p.name));
}

void MainWindow::onRemoveDerivedPart(const QString& partId) {
    const QString pid = partId;
    SimulationModel next = model_;
    bool removed = false;
    for (int i = 0; i < next.derivedParts.size(); ++i) {
        if (next.derivedParts[i].id == pid) {
            next.derivedParts.removeAt(i);
            removed = true;
            break;
        }
    }
    if (!removed) return;
    const QString refTag = QStringLiteral("derived:%1").arg(pid);
    for (auto& sc : next.scenes) {
        for (auto& disp : sc.displayers) {
            disp.partRefs.removeAll(refTag);
        }
    }
    onModelEdited(next, QStringLiteral("Delete Derived Part"), true);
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
    onModelEdited(next, QStringLiteral("Add Probe"), true);
    simTree_->selectNodeByKey(QStringLiteral("probes.item:%1").arg(model_.deck.probes.size() - 1));
}

void MainWindow::onRemoveProbe(int index) {
    if (index < 0 || index >= static_cast<int>(model_.deck.probes.size())) return;
    SimulationModel next = model_;
    next.deck.probes.erase(next.deck.probes.begin() + index);
    onModelEdited(next, QStringLiteral("Delete Probe"), true);
}

void MainWindow::onAddAcousticMicrophone(const QString& kind) {
    SimulationModel next = model_;
    const SimulationDiagnostics d = next.computeDiagnostics();
    const double cx = next.deck.origin[0] + 0.5 * d.grid[0] * d.dx;
    const double cy = next.deck.origin[1] + 0.5 * d.grid[1] * d.dx;
    const double cz = next.deck.origin[2] + 0.5 * d.grid[2] * d.dx;
    const double span = qMax(d.dx * 4.0, std::min({d.grid[0] * d.dx, d.grid[1] * d.dx, d.grid[2] * d.dx}));

    coollbm::acoustics::ReceiverSpec r;
    coollbm::acoustics::parse_array_kind(kind.toStdString(), r.kind);
    r.name = QStringLiteral("mic_%1_%2")
        .arg(QString::fromLatin1(coollbm::acoustics::array_kind_name(r.kind)))
        .arg(next.deck.acoustics.microphones.size() + 1).toStdString();
    r.position = {cx + 0.2 * span, cy, cz};
    r.start = {cx - 0.3 * span, cy, cz};
    r.end = {cx + 0.3 * span, cy, cz};
    r.center = {cx, cy, cz};
    r.axis = {0.0, 0.0, 1.0};
    r.radius = 0.3 * span;
    r.start_angle_deg = 0.0;
    r.end_angle_deg = 360.0;
    r.count = (r.kind == coollbm::acoustics::ArrayKind::Point) ? 1u : 12u;

    next.deck.acoustics.enabled = true;
    next.deck.acoustics.near_field.enabled = true;
    next.deck.acoustics.microphones.push_back(r);
    onModelEdited(next, QStringLiteral("Add Near-Field Microphone"), true);
    simTree_->selectNodeByKey(QStringLiteral("acoustics.mic:%1").arg(model_.deck.acoustics.microphones.size() - 1));
}

void MainWindow::onRemoveAcousticMicrophone(int index) {
    if (index < 0 || index >= static_cast<int>(model_.deck.acoustics.microphones.size())) return;
    SimulationModel next = model_;
    next.deck.acoustics.microphones.erase(next.deck.acoustics.microphones.begin() + index);
    onModelEdited(next, QStringLiteral("Delete Near-Field Microphone"), true);
}

void MainWindow::onAddAcousticObserver(const QString& kind) {
    SimulationModel next = model_;
    const SimulationDiagnostics d = next.computeDiagnostics();
    const double cx = next.deck.origin[0] + 0.5 * d.grid[0] * d.dx;
    const double cy = next.deck.origin[1] + 0.5 * d.grid[1] * d.dx;
    const double cz = next.deck.origin[2] + 0.5 * d.grid[2] * d.dx;
    const double span = qMax(d.dx * 8.0, std::max({d.grid[0] * d.dx, d.grid[1] * d.dx, d.grid[2] * d.dx}));

    coollbm::acoustics::ReceiverSpec r;
    coollbm::acoustics::parse_array_kind(kind.toStdString(), r.kind);
    r.name = QStringLiteral("fwh_%1_%2")
        .arg(QString::fromLatin1(coollbm::acoustics::array_kind_name(r.kind)))
        .arg(next.deck.acoustics.fwh.observers.size() + 1).toStdString();
    r.position = {cx, cy + 2.0 * span, cz};
    r.start = {cx - span, cy + 2.0 * span, cz};
    r.end = {cx + span, cy + 2.0 * span, cz};
    r.center = {cx, cy, cz};
    r.axis = {0.0, 0.0, 1.0};
    r.radius = 2.0 * span;
    r.start_angle_deg = 0.0;
    r.end_angle_deg = 360.0;
    r.count = (r.kind == coollbm::acoustics::ArrayKind::Point) ? 1u : 24u;

    next.deck.acoustics.enabled = true;
    next.deck.acoustics.fwh.enabled = true;
    if (next.deck.acoustics.fwh.surface_kind == coollbm::acoustics::FwhSurfaceKind::Box) {
        bool validBox = true;
        for (int c = 0; c < 3; ++c) {
            if (!(next.deck.acoustics.fwh.max_corner[c] > next.deck.acoustics.fwh.min_corner[c])) validBox = false;
        }
        if (!validBox) {
            for (int c = 0; c < 3; ++c) {
                const double L = d.grid[c] * d.dx;
                next.deck.acoustics.fwh.min_corner[c] = next.deck.origin[c] + 0.25 * L;
                next.deck.acoustics.fwh.max_corner[c] = next.deck.origin[c] + 0.75 * L;
            }
        }
    }
    next.deck.acoustics.fwh.observers.push_back(r);
    onModelEdited(next, QStringLiteral("Add Far-Field FWH Observer"), true);
    simTree_->selectNodeByKey(QStringLiteral("acoustics.observer:%1").arg(model_.deck.acoustics.fwh.observers.size() - 1));
}

void MainWindow::onRemoveAcousticObserver(int index) {
    if (index < 0 || index >= static_cast<int>(model_.deck.acoustics.fwh.observers.size())) return;
    SimulationModel next = model_;
    next.deck.acoustics.fwh.observers.erase(next.deck.acoustics.fwh.observers.begin() + index);
    onModelEdited(next, QStringLiteral("Delete Far-Field FWH Observer"), true);
}

void MainWindow::onNewScene(const QString& kind) {
    SimulationModel next = model_;
    const int n = next.scenes.size() + 1;
    SceneSpec sc;
    if (kind == QStringLiteral("Scalar")) {
        QStringList refs;
        for (const auto& p : next.derivedParts) {
            if (p.kind == DerivedPartKind::PlaneSection || p.kind == DerivedPartKind::Isosurface ||
                p.kind == DerivedPartKind::Clip || p.kind == DerivedPartKind::BoxThreshold) {
                refs << QStringLiteral("derived:%1").arg(p.id);
            }
        }
        if (refs.isEmpty()) refs << QStringLiteral("domain_surface");
        sc = SceneSpec::createScalarScene(QStringLiteral("Scalar Scene %1").arg(n), QStringLiteral("velocity"), refs);
    } else if (kind == QStringLiteral("Vector")) {
        QStringList refs;
        for (const auto& p : next.derivedParts) {
            if (p.kind == DerivedPartKind::PlaneSection || p.kind == DerivedPartKind::Clip || p.kind == DerivedPartKind::BoxThreshold) {
                refs << QStringLiteral("derived:%1").arg(p.id);
            }
        }
        if (refs.isEmpty()) refs << QStringLiteral("domain_surface");
        sc = SceneSpec::createVectorScene(QStringLiteral("Vector Scene %1").arg(n), refs);
    } else if (kind == QStringLiteral("Empty")) {
        sc = SceneSpec::createEmptyScene(QStringLiteral("Scene %1").arg(n));
    } else {
        sc = SceneSpec::createGeometryScene(QStringLiteral("Geometry Scene %1").arg(n));
    }
    next.scenes.append(sc);
    onModelEdited(next, QStringLiteral("New %1 Scene").arg(kind), true);
    onOpenSceneTab(sc.id);
    simTree_->selectNodeByKey(QStringLiteral("scene.item:%1").arg(sc.id));
}

void MainWindow::onDeleteScene(const QString& sceneId) {
    const QString sid = sceneId;
    SimulationModel next = model_;
    for (int i = 0; i < next.scenes.size(); ++i) {
        if (next.scenes[i].id == sid) {
            next.scenes.removeAt(i);
            onModelEdited(next, QStringLiteral("Delete Scene"), true);
            break;
        }
    }
}

void MainWindow::onOpenSceneTab(const QString& sceneId) {
    const auto* sc = model_.findScene(sceneId);
    if (!sc) return;
    if (auto* existing = openSceneWidgets_.value(sceneId, nullptr)) {
        workspaceTabs_->setCurrentWidget(existing);
        return;
    }
    auto* sw = new VtkSceneWidget(workspaceTabs_);
    sw->setSceneId(sceneId);
    sw->applyTheme(prefs_.themeMode);
    sw->setDataCacheBudgetMiB(prefs_.viewerDataCacheMiB);
    sw->setSharedDatasets(sharedFieldDataset_, sharedFieldPath_, sharedParticleDataset_, sharedParticlePath_);
    sw->setTimeAverageDataset(sharedTimeAverageDataset_);
    if (actPointProbeMode_) sw->setPointProbeMode(actPointProbeMode_->isChecked());

    connect(sw, &VtkSceneWidget::derivedPartPlaneEdited, this,
            [this](const QString& partId, const std::array<double, 3>& o, const std::array<double, 3>& n) {
        SimulationModel next = model_;
        if (auto* p = next.findDerivedPart(partId)) {
            p->planeOrigin = o;
            p->planeNormal = n;
            onModelEdited(next, QStringLiteral("Move Plane Section"), true);
        }
    });
    connect(sw, &VtkSceneWidget::derivedPartBoxEdited, this,
            [this](const QString& partId, const std::array<double, 3>& bMin, const std::array<double, 3>& bMax) {
        SimulationModel next = model_;
        if (auto* p = next.findDerivedPart(partId)) {
            p->boxMin = bMin;
            p->boxMax = bMax;
            onModelEdited(next, QStringLiteral("Resize Box Threshold"), true);
        }
    });
    connect(sw, &VtkSceneWidget::nestingBoxEdited, this,
            [this](int boxIndex, const std::array<double, 3>& bMin, const std::array<double, 3>& bMax) {
        if (boxIndex < 0 || boxIndex >= static_cast<int>(model_.deck.nesting_boxes.size())) return;
        SimulationModel next = model_;
        next.deck.nesting_boxes[static_cast<std::size_t>(boxIndex)].min_corner = bMin;
        next.deck.nesting_boxes[static_cast<std::size_t>(boxIndex)].max_corner = bMax;
        onModelEdited(next, QStringLiteral("Resize 3D Refinement Box"), true);
    });
    connect(sw, &VtkSceneWidget::derivedPartLineEdited, this,
            [this](const QString& partId, const std::array<double, 3>& s, const std::array<double, 3>& e) {
        SimulationModel next = model_;
        if (auto* p = next.findDerivedPart(partId)) {
            p->seedStart = s;
            p->seedEnd = e;
            onModelEdited(next, QStringLiteral("Move Streamline Seed Line"), true);
        }
    });
    connect(sw, &VtkSceneWidget::pointProbed, this,
            [this](double x, double y, double z, const QVector<QPair<QString, QString>>& readouts) {
        QStringList lines;
        lines << QStringLiteral("[Point Probe] Location = (%1, %2, %3)").arg(x, 0, 'g', 5).arg(y, 0, 'g', 5).arg(z, 0, 'g', 5);
        for (const auto& kv : readouts) {
            lines << QStringLiteral("  %1: %2").arg(kv.first, kv.second);
        }
        appendConsole(lines.join('\n'));
    });
    connect(sw, &VtkSceneWidget::createSolverProbeRequested, this, [this](double x, double y, double z) {
        SimulationModel next = model_;
        coollbm::generic::ProbeSpec pr;
        pr.is_line = false;
        pr.name = QStringLiteral("probe_%1").arg(next.deck.probes.size() + 1).toStdString();
        pr.position = {x, y, z};
        pr.count = 1u;
        pr.interval = 25u;
        next.deck.probes.push_back(pr);
        onModelEdited(next, QStringLiteral("Create Point Probe at Cursor"), true);
        toast_->showMessage(QStringLiteral("Created solver point probe '%1' at (%2, %3, %4).")
                                .arg(QString::fromStdString(pr.name))
                                .arg(x, 0, 'g', 4).arg(y, 0, 'g', 4).arg(z, 0, 'g', 4));
    });
    connect(sw, &VtkSceneWidget::cameraModified, this, [this, sw](const CameraPreset& preset) {
        if (!linkSceneCameras_) return;
        for (auto* other : openSceneWidgets_) {
            if (other && other != sw) other->applyCameraPresetSilently(preset);
        }
        if (compareSceneWidget_ && comparePane_ && comparePane_->isVisible()) {
            compareSceneWidget_->applyCameraPresetSilently(preset);
        }
    });
    connect(sw, &VtkSceneWidget::statusBannerText, this, [this](const QString& txt) {
        statusBar_->setStatusSummary(txt);
    });
    connect(sw, &VtkSceneWidget::screenshotRequested, this, &MainWindow::onScreenshot);
    connect(sw, &VtkSceneWidget::exportFlowFieldRequested, this, &MainWindow::onExportFlowField);
    connect(sw, &VtkSceneWidget::editAttributesRequested, this, [this](const QString& sid) {
        simTree_->selectNodeByKey(QStringLiteral("scene.attrs:%1").arg(sid));
    });
    connect(sw, &VtkSceneWidget::displayerLegendChanged, this, &MainWindow::onDisplayerLegendChanged);
    connect(sw, &VtkSceneWidget::sceneDisplayOptionsChanged, this, &MainWindow::onSceneDisplayOptionsChanged);
    connect(sw, &VtkSceneWidget::pointProbeModeChanged, this, [this, sw](bool enabled) {
        if (actPointProbeMode_) {
            const QSignalBlocker b(actPointProbeMode_);
            actPointProbeMode_->setChecked(enabled);
        }
        for (auto* other : openSceneWidgets_) {
            if (other && other != sw && other->isPointProbeMode() != enabled) {
                other->setPointProbeMode(enabled);
            }
        }
        if (compareSceneWidget_ && compareSceneWidget_->isPointProbeMode() != enabled) {
            compareSceneWidget_->setPointProbeMode(enabled);
        }
    });
    connect(sw, &VtkSceneWidget::parallelProjectionChanged, this, [this](bool) {
        syncToolbarViewToggles();
    });

    openSceneWidgets_.insert(sceneId, sw);
    const int idx = workspaceTabs_->addTab(sw, escapeTabAmpersand(sc->name));
    workspaceTabs_->setCurrentIndex(idx);
    sw->renderScene(*sc, model_);
    syncToolbarViewToggles();
}

void MainWindow::onAddDisplayer(const QString& sceneId, const QString& kindName) {
    const QString sid = sceneId;
    const QString kindCopy = kindName;
    SimulationModel next = model_;
    auto* sc = next.findScene(sid);
    if (!sc) return;

    DisplayerSpec d;
    d.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
    d.kind = displayerKindFromName(kindCopy);
    d.name = QStringLiteral("%1 %2").arg(displayerKindName(d.kind)).arg(sc->displayers.size() + 1);

    if (d.kind == DisplayerKind::Outline) {
        d.partRefs = {QStringLiteral("domain_outline")};
    } else if (d.kind == DisplayerKind::Geometry) {
        d.partRefs = {QStringLiteral("boundaries"), QStringLiteral("geometries")};
        d.showProbes = false;
    } else if (d.kind == DisplayerKind::Particle) {
        d.partRefs = {QStringLiteral("particles")};
    } else if (d.kind == DisplayerKind::Streamline) {
        for (const auto& p : next.derivedParts) {
            if (p.kind == DerivedPartKind::StreamlinePart) d.partRefs << QStringLiteral("derived:%1").arg(p.id);
        }
        if (d.partRefs.isEmpty()) d.partRefs = {QStringLiteral("domain_surface")};
    } else {
        for (const auto& p : next.derivedParts) {
            if (p.kind != DerivedPartKind::StreamlinePart) d.partRefs << QStringLiteral("derived:%1").arg(p.id);
        }
        if (d.partRefs.isEmpty()) d.partRefs = {QStringLiteral("domain_surface")};
    }

    sc->displayers.append(d);
    onModelEdited(next, QStringLiteral("Add %1 Displayer").arg(d.name), true);
    onOpenSceneTab(sid);
    simTree_->selectNodeByKey(QStringLiteral("displayer.item:%1:%2").arg(sid, d.id));
}

void MainWindow::onRemoveDisplayer(const QString& sceneId, const QString& displayerId) {
    const QString sid = sceneId;
    const QString did = displayerId;
    SimulationModel next = model_;
    auto* sc = next.findScene(sid);
    if (!sc) return;
    for (int i = 0; i < sc->displayers.size(); ++i) {
        if (sc->displayers[i].id == did) {
            sc->displayers.removeAt(i);
            onModelEdited(next, QStringLiteral("Delete Displayer"), true);
            break;
        }
    }
}

void MainWindow::onDuplicateDisplayer(const QString& sceneId, const QString& displayerId) {
    const QString sid = sceneId;
    const QString did = displayerId;
    SimulationModel next = model_;
    auto* sc = next.findScene(sid);
    if (!sc) return;
    for (int i = 0; i < sc->displayers.size(); ++i) {
        if (sc->displayers[i].id == did) {
            DisplayerSpec copy = sc->displayers[i];
            copy.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
            copy.name = copy.name + QStringLiteral(" Copy");
            sc->displayers.insert(i + 1, copy);
            onModelEdited(next, QStringLiteral("Duplicate Displayer"), true);
            simTree_->selectNodeByKey(QStringLiteral("displayer.item:%1:%2").arg(sid, copy.id));
            break;
        }
    }
}

void MainWindow::onSelectDisplayerParts(const QString& sceneId, const QString& displayerId) {
    const auto* sc = model_.findScene(sceneId);
    if (!sc) return;
    QStringList currentRefs;
    bool found = false;
    for (const auto& d : sc->displayers) {
        if (d.id == displayerId) {
            currentRefs = d.partRefs;
            found = true;
            break;
        }
    }
    if (!found) return;
    PartPickerDialog dlg(model_, currentRefs, this);
    if (dlg.exec() == QDialog::Accepted) {
        SimulationModel next = model_;
        if (auto* s = next.findScene(sceneId)) {
            for (auto& d : s->displayers) {
                if (d.id == displayerId) d.partRefs = dlg.selectedPartRefs();
            }
        }
        onModelEdited(next, QStringLiteral("Select Displayer Parts"), true);
    }
}

void MainWindow::onSceneDisplayOptionsChanged(const QString& sceneId, bool orientationAxes, bool coordinateGrid) {
    if (auto* sc = model_.findScene(sceneId)) {
        sc->attributes.showOrientationAxes = orientationAxes;
        sc->attributes.showCoordinateGrid = coordinateGrid;
        setDirty(true);
        if (inspector_->currentNodeKey() == QStringLiteral("scene.attrs:%1").arg(sceneId) ||
            inspector_->currentNodeKey() == QStringLiteral("scene.item:%1").arg(sceneId)) {
            inspector_->inspectNode(inspector_->currentNodeKey(), model_);
        }
    }
    syncToolbarViewToggles();
}

void MainWindow::syncToolbarViewToggles() {
    if (!toolbar_) return;
    if (auto* sw = activeSceneWidget()) {
        toolbar_->setViewToggleState(sw->isParallelProjection(),
                                     sw->isOrientationAxesVisible(),
                                     sw->isCoordinateGridVisible());
    }
}

void MainWindow::onToggleDisplayerVisibility(const QString& sceneId, const QString& displayerId, bool visible) {
    const QString sid = sceneId;
    const QString did = displayerId;
    SimulationModel next = model_;
    auto* sc = next.findScene(sid);
    if (!sc) return;
    for (auto& d : sc->displayers) {
        if (d.id == did) {
            d.visible = visible;
            onModelEdited(next, QStringLiteral("Toggle Displayer Visibility"), true);
            break;
        }
    }
}

void MainWindow::onNewPlot(const QString& kindName) {
    SimulationModel next = model_;
    PlotSpec p;
    p.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
    p.kind = plotKindFromName(kindName);
    p.name = QStringLiteral("%1 %2").arg(plotKindName(p.kind)).arg(next.plots.size() + 1);
    if (p.kind == PlotKind::Residuals) {
        p.logScaleY = true;
        p.xAxisTitle = QStringLiteral("Step");
        p.yAxisTitle = QStringLiteral("Residual");
    } else if (p.kind == PlotKind::Forces) {
        p.logScaleY = false;
        p.xAxisTitle = QStringLiteral("Step");
        p.yAxisTitle = QStringLiteral("Force (N)");
    } else if (p.kind == PlotKind::Energy) {
        p.logScaleY = false;
        p.xAxisTitle = QStringLiteral("Step");
        p.yAxisTitle = QStringLiteral("Energy / Mass");
    } else if (p.kind == PlotKind::Performance) {
        p.xAxisTitle = QStringLiteral("Step");
        p.yAxisTitle = QStringLiteral("MLUPS / GB/s");
    } else if (p.kind == PlotKind::ProbeMonitor) {
        p.xAxisTitle = QStringLiteral("Time (s)");
        p.yAxisTitle = QStringLiteral("|u|");
    } else if (p.kind == PlotKind::AcousticSignal) {
        p.xAxisTitle = QStringLiteral("Time (s)");
        p.yAxisTitle = QStringLiteral("Acoustic Pressure p' (Pa)");
    } else if (p.kind == PlotKind::AcousticSpectrum) {
        p.xAxisTitle = QStringLiteral("Frequency (Hz)");
        p.yAxisTitle = QStringLiteral("SPL (dB re 20 uPa)");
    } else if (p.kind == PlotKind::AcousticDirectivity) {
        p.xAxisTitle = QStringLiteral("Observer Angle (deg)");
        p.yAxisTitle = QStringLiteral("OASPL (dB re 20 uPa)");
    } else {
        const SimulationDiagnostics d = next.computeDiagnostics();
        const double ox = next.deck.origin[0];
        const double oy = next.deck.origin[1];
        const double oz = next.deck.origin[2];
        const double lx = qMax(1.0e-3, d.grid[0] * d.dx);
        const double ly = qMax(1.0e-3, d.grid[1] * d.dx);
        const double lz = qMax(1.0e-3, d.grid[2] * d.dx);
        p.xyFieldFunction = QStringLiteral("velocity");
        p.xyComponent = -1;
        p.xyAxisMode = 0;
        p.xyStart = {ox + 0.05 * lx, oy + 0.5 * ly, oz + 0.5 * lz};
        p.xyEnd = {ox + 0.95 * lx, oy + 0.5 * ly, oz + 0.5 * lz};
        p.xySamples = 64;
        p.xAxisTitle.clear();
        p.yAxisTitle.clear();
    }
    next.plots.append(p);
    onModelEdited(next, QStringLiteral("New Plot: %1").arg(p.name), false);
    onOpenPlotTab(p.id);
    simTree_->selectNodeByKey(QStringLiteral("plot.item:%1").arg(p.id));
}

void MainWindow::onDeletePlot(const QString& plotId) {
    const QString pid = plotId;
    SimulationModel next = model_;
    for (int i = 0; i < next.plots.size(); ++i) {
        if (next.plots[i].id == pid) {
            next.plots.removeAt(i);
            if (auto* pw = plotWidgets_.take(pid)) {
                const int idx = workspaceTabs_->indexOf(pw);
                if (idx >= 0) workspaceTabs_->removeTab(idx);
                pw->deleteLater();
            }
            onModelEdited(next, QStringLiteral("Delete Plot"), false);
            break;
        }
    }
}

void MainWindow::onOpenPlotTab(const QString& plotId) {
    const auto* ps = model_.findPlot(plotId);
    if (!ps) return;
    auto* pw = ensurePlotWidget(*ps);
    const int idx = workspaceTabs_->indexOf(pw);
    if (idx >= 0) {
        workspaceTabs_->setCurrentIndex(idx);
    } else {
        pw->show();
        const int newIdx = workspaceTabs_->addTab(pw, escapeTabAmpersand(ps->name));
        workspaceTabs_->setCurrentIndex(newIdx);
    }
}

void MainWindow::onOpenToolTab(const QString& toolKey) {
    if (toolKey == QStringLiteral("tools.tables")) {
        const int idx = workspaceTabs_->indexOf(tableWidget_);
        if (idx >= 0) {
            workspaceTabs_->setCurrentIndex(idx);
        } else {
            tableWidget_->show();
            workspaceTabs_->setCurrentIndex(workspaceTabs_->addTab(tableWidget_, QStringLiteral("Data Tables")));
        }
    } else if (toolKey == QStringLiteral("tools.toml")) {
        syncRawTomlView();
        const int idx = workspaceTabs_->indexOf(rawTomlTab_);
        if (idx >= 0) {
            workspaceTabs_->setCurrentIndex(idx);
        } else {
            rawTomlTab_->show();
            workspaceTabs_->setCurrentIndex(workspaceTabs_->addTab(rawTomlTab_, QStringLiteral("Case Input")));
        }
    } else if (toolKey == QStringLiteral("tools.batch")) {
        designManagerWidget_->refreshFromModel(&model_);
        const int idx = workspaceTabs_->indexOf(designManagerWidget_);
        if (idx >= 0) {
            workspaceTabs_->setCurrentIndex(idx);
        } else {
            designManagerWidget_->show();
            workspaceTabs_->setCurrentIndex(workspaceTabs_->addTab(designManagerWidget_, QStringLiteral("Design Manager")));
        }
    }
}

void MainWindow::onWorkspaceTabCloseRequested(int index) {
    QWidget* w = workspaceTabs_->widget(index);
    if (!w) return;
    workspaceTabs_->removeTab(index);

    // If it's a Scene tab, save its camera view back to SceneSpec and release VTK widget.
    if (auto* sw = qobject_cast<VtkSceneWidget*>(w)) {
        const QString sid = sw->sceneId();
        if (auto* sc = model_.findScene(sid)) {
            sc->currentView = sw->captureCameraPreset(sc->name);
            sc->hasSavedView = true;
        }
        openSceneWidgets_.remove(sid);
        sw->deleteLater();
        return;
    }

    // Plots, Data Tables, and Deck Source tabs stay hidden in memory so live data is never lost.
    w->hide();
}

void MainWindow::onCaptureCameraPreset(const QString& name) {
    auto* sw = activeSceneWidget();
    if (!sw) return;
    SimulationModel next = model_;
    next.cameraPresets.append(sw->captureCameraPreset(name));
    onModelEdited(next, QStringLiteral("Capture View"), false);
}

void MainWindow::onApplyCameraPreset(int index) {
    auto* sw = activeSceneWidget();
    if (sw && index >= 0 && index < model_.cameraPresets.size()) {
        sw->applyCameraPreset(model_.cameraPresets[index]);
    }
}

void MainWindow::onDeleteCameraPreset(int index) {
    if (index < 0 || index >= model_.cameraPresets.size()) return;
    SimulationModel next = model_;
    next.cameraPresets.removeAt(index);
    onModelEdited(next, QStringLiteral("Delete View"), false);
}

void MainWindow::onImportColorMap() {
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Import Color Maps"), QString(), QStringLiteral("Color Maps (*.json)"));
    if (path.isEmpty()) return;
    int count = 0;
    QString err;
    QStringList importedNames;
    if (!ColorMapCatalog::instance().importJsonFile(path, count, err, &importedNames)) {
        QMessageBox::warning(this, QStringLiteral("ColorMap Import Error"), err);
        return;
    }
    setDirty(true);
    toast_->showMessage(QStringLiteral("Imported %1 color map(s).").arg(count));
    renderAllOpenScenes();
    inspector_->inspectNode(simTree_->selectedNodeKey(), model_);
}

void MainWindow::onEditColorMaps(const QString& preferredName) {
    const ColorMapManagerResult res = showColorMapManagerDialog(this, preferredName);
    if (!res.modified) {
        return;
    }

    bool anyRenamed = false;
    SimulationModel next = model_;
    for (const auto& pair : res.renamedMaps) {
        for (auto& sc : next.scenes) {
            for (auto& disp : sc.displayers) {
                if (disp.colorMap.compare(pair.first, Qt::CaseInsensitive) == 0) {
                    disp.colorMap = pair.second;
                    anyRenamed = true;
                }
            }
        }
    }

    if (anyRenamed) {
        onModelEdited(next, QStringLiteral("Rename Color Map"), true);
    } else {
        setDirty(true);
        renderAllOpenScenes();
        inspector_->inspectNode(simTree_->selectedNodeKey(), model_);
    }
    toast_->showMessage(QStringLiteral("Updated color map catalog."));
}

void MainWindow::onEditDisplayerLegend(const QString& sceneId, const QString& displayerId) {
    const auto* sc = model_.findScene(sceneId);
    if (!sc) return;
    const DisplayerSpec* targetDisp = nullptr;
    for (const auto& d : sc->displayers) {
        if (d.id == displayerId) {
            targetDisp = &d;
            break;
        }
    }
    if (!targetDisp) return;

    onOpenSceneTab(sceneId);
    if (auto* sw = openSceneWidgets_.value(sceneId, nullptr)) {
        if (sw->editDisplayerLegend(displayerId)) {
            return;
        }
    }

    // Fallback when colorbar is currently hidden or no dataset is loaded yet:
    // allow pre-configuring all LegendOptions directly on the DisplayerSpec.
    LegendOptions accepted;
    const QString defaultTitle = targetDisp->fieldFunction.trimmed().isEmpty()
        ? QStringLiteral("Colors")
        : targetDisp->fieldFunction.trimmed();
    if (showLegendPropertiesDialog(this, targetDisp->legend, defaultTitle, nullptr, {}, &accepted)) {
        onDisplayerLegendChanged(sceneId, displayerId, accepted);
    }
}

void MainWindow::onDisplayerLegendChanged(const QString& sceneId,
                                          const QString& displayerId,
                                          const LegendOptions& updatedLegend) {
    const QJsonObject beforeJson = model_.toJson();
    bool changed = false;
    for (auto& sc : model_.scenes) {
        if (sc.id != sceneId) continue;
        for (auto& d : sc.displayers) {
            if (d.id == displayerId) {
                d.legend = updatedLegend;
                changed = true;
                break;
            }
        }
    }
    if (!changed) return;

    const QJsonObject afterJson = model_.toJson();
    setDirty(true);
    if (auto* sw = openSceneWidgets_.value(sceneId, nullptr)) {
        sw->updateDisplayerLegendSilently(displayerId, updatedLegend);
    }
    const QString expectedKey = QStringLiteral("displayer.item:%1:%2").arg(sceneId, displayerId);
    if (inspector_->currentNodeKey() == expectedKey) {
        inspector_->inspectNode(expectedKey, model_);
    }

    const auto preservedBaseDir = model_.deck.base_dir;
    undoStack_->push(new SimulationSnapshotCommand(
        QStringLiteral("Edit Color Legend Properties"),
        beforeJson,
        afterJson,
        [this, preservedBaseDir](const QJsonObject& snapshot) {
            SimulationModel restored;
            QString err;
            if (SimulationModel::fromJson(snapshot, restored, err)) {
                if (restored.deck.base_dir.empty()) {
                    restored.deck.base_dir = !model_.deck.base_dir.empty() ? model_.deck.base_dir : preservedBaseDir;
                }
                model_ = restored;
                setDirty(true);
                refreshAllViews(true);
            }
        }));
}

void MainWindow::onApplyPercentileRange(const QString& sceneId,
                                        const QString& displayerId,
                                        double lowPct,
                                        double highPct) {
    const auto* sc = model_.findScene(sceneId);
    if (!sc) return;
    const DisplayerSpec* targetDisp = nullptr;
    for (const auto& d : sc->displayers) {
        if (d.id == displayerId) {
            targetDisp = &d;
            break;
        }
    }
    if (!targetDisp) return;

    VtkSceneWidget* sw = openSceneWidgets_.value(sceneId, nullptr);
    if (!sw) sw = dataLoader_;
    if (!sw) return;

    double lo = 0.0;
    double hi = 1.0;
    if (!sw->computeDisplayerPercentileRange(*targetDisp, lowPct, highPct, lo, hi)) {
        toast_->showMessage(QStringLiteral("Load a field dataset first to compute percentile range."));
        return;
    }

    SimulationModel next = model_;
    if (auto* nextSc = next.findScene(sceneId)) {
        for (auto& d : nextSc->displayers) {
            if (d.id == displayerId) {
                d.autoRange = false;
                d.rangeMin = lo;
                d.rangeMax = hi;
                break;
            }
        }
    }
    onModelEdited(next,
                  QStringLiteral("Set Color Range (P%1-P%2)").arg(lowPct, 0, 'g', 3).arg(highPct, 0, 'g', 3),
                  true);
}

void MainWindow::onScreenshot() {
    if (auto* pw = qobject_cast<PlotWidget*>(workspaceTabs_->currentWidget())) {
        pw->promptExportPng();
        return;
    }
    auto* sw = activeSceneWidget();
    if (!sw) {
        QMessageBox::information(this, QStringLiteral("Save Image"), QStringLiteral("Open a 3D Scene or Plot first."));
        return;
    }
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Save Scene Image"), QStringLiteral("coollbm_scene.png"), QStringLiteral("PNG Image (*.png)"));
    if (path.isEmpty()) return;
    QString err;
    if (!sw->exportScreenshot(path, 1920, 1080, false, err)) {
        QMessageBox::warning(this, QStringLiteral("Save Image Error"), err);
        return;
    }
    toast_->showMessage(QStringLiteral("Saved image: %1").arg(QFileInfo(path).fileName()));
}

void MainWindow::onExportAnimation() {
    auto* sw = activeSceneWidget();
    const auto* sc = sw ? model_.findScene(sw->sceneId()) : nullptr;
    if (!sw || !sc || activeFieldFrames_.isEmpty()) {
        QMessageBox::information(this, QStringLiteral("Export Animation"),
                                 QStringLiteral("Open a 3D Scene and load multi-frame simulation results first."));
        return;
    }
    const QString out = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export Animation"), QStringLiteral("coollbm_anim.mp4"),
        QStringLiteral("MP4 Video (*.mp4);;WebM Video (*.webm);;Animated GIF (*.gif)"));
    if (out.isEmpty()) return;
    QString summary, err;
    if (!sw->exportAnimation(activeFieldFrames_, *sc, model_, out, 1280, 720, 15, prefs_.ffmpegPath, summary, err)) {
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
        dataLoader_->setDataCacheBudgetMiB(prefs_.viewerDataCacheMiB);
        for (auto* sw : openSceneWidgets_) {
            if (sw) sw->setDataCacheBudgetMiB(prefs_.viewerDataCacheMiB);
        }
        statusBar_->setRefreshIntervalMs(prefs_.performanceRefreshMs);
        syncLiveModeActions();
        inSituSync_->configure(prefs_.liveSceneUpdates ? prefs_.liveSyncMode : LiveSyncMode::ManualPull,
                               prefs_.liveSceneIntervalMs,
                               prefs_.liveSceneStride);
        if (solverController_->isRunning()) {
            const bool backendStream = prefs_.liveSceneUpdates && prefs_.liveSyncMode == LiveSyncMode::BackendStream;
            solverController_->setLiveFieldIntervalMs(backendStream ? prefs_.liveSceneIntervalMs : 0);
        }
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
    appendConsole(QStringLiteral("CoolLBM %1 - Ready.").arg(QStringLiteral(COOLLBM_GUI_VERSION)));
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
        QStringLiteral("Unsaved Changes"),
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
            QStringLiteral("Simulation Running"),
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
    if (!headlessMode_) {
        saveLayoutSettings();
    }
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

int MainWindow::runSelfTest(const QString& screenshotDumpPath) {
    qInfo("SelfTest: starting 9-theme sweep");
    for (ThemeMode m : ThemeManager::allThemes()) {
        applyThemeAndDensity(m, FontDensity::Normal);
    }
    applyThemeAndDensity(ThemeMode::Siemens, FontDensity::Normal);

    qInfo("SelfTest: verifying EmptySimulation + 5 templates (zero forced derived parts)");
    const QVector<CaseTemplateKind> templates = {
        CaseTemplateKind::EmptySimulation,
        CaseTemplateKind::LidDrivenCavity3D,
        CaseTemplateKind::CylinderWakeNestedIbmParticles,
        CaseTemplateKind::TurbulentChannelWallModel,
        CaseTemplateKind::RayleighBenardThermal,
        CaseTemplateKind::BluffBodyAerodynamics,
        CaseTemplateKind::RotatingRotorHover,
        CaseTemplateKind::BoxNestedExternalAero
    };
    for (CaseTemplateKind k : templates) {
        model_ = SimulationModel::createTemplate(k);
        if (!model_.derivedParts.isEmpty()) return 10; // ZERO forced derived parts!
        if (model_.scenes.size() != 1) return 11;
        const SimulationDiagnostics d = model_.computeDiagnostics();
        if (!d.valid) return 12;
        closeAllSceneTabs();
        onOpenSceneTab(model_.scenes.first().id);
        refreshAllViews(true, QStringLiteral("continua.models"));
        if (!activeSceneWidget() || activeSceneWidget()->propCount() <= 0) return 13;
    }

    qInfo("SelfTest: exercising user-driven Derived Part + Scalar Scene + Displayer creation");
    // Start from CylinderWake template and explicitly create a Plane Section + Scalar Scene
    model_ = SimulationModel::createTemplate(CaseTemplateKind::CylinderWakeNestedIbmParticles);
    closeAllSceneTabs();
    onOpenSceneTab(model_.scenes.first().id);
    refreshAllViews(true, QStringLiteral("continua.models"));

    onAddDerivedPart(QStringLiteral("Plane Section"));
    if (model_.derivedParts.size() != 1) return 14;
    onNewScene(QStringLiteral("Scalar"));
    if (model_.scenes.size() != 2 || openSceneWidgets_.size() != 2) return 15;
    onAddDisplayer(model_.scenes.last().id, QStringLiteral("Vector"));
    if (model_.scenes.last().displayers.size() < 3) return 16;

    qInfo("SelfTest: walking STAR-CCM+ simulation tree and 2-column property grid");
    const QStringList keys = simTree_->allNodeKeys();
    if (keys.size() < 30) return 17;
    for (const QString& key : keys) {
        simTree_->selectNodeByKey(key);
        inspector_->inspectNode(key, model_);
    }

    qInfo("SelfTest: testing dynamic plot tabs and TOML round-trip");
    if (!model_.plots.isEmpty()) {
        onOpenPlotTab(model_.plots.first().id);
        auto* pw = plotWidgets_.value(model_.plots.first().id, nullptr);
        if (!pw) return 18;
        for (int s = 1; s <= 10; ++s) {
            pw->appendPoint(QStringLiteral("Residual |du|"), s * 10.0, std::pow(10.0, -0.3 * s));
        }
    }

    for (ThemeMode m : ThemeManager::allThemes()) {
        const QString qss = ThemeManager::buildStyleSheet(m, FontDensity::Normal);
        if (qss.contains(QStringLiteral("{{")) || qss.contains(QStringLiteral("}}"))) {
            return 18;
        }
    }
    syncRawTomlView();
    coollbm::generic::CoolLBMDeck roundTrip;
    std::string err;
    if (!coollbm::generic::parse_coollbm_deck_text(
            rawTomlEditor_->toPlainText().toStdString(), model_.deck.base_dir, roundTrip, err)) {
        return 19;
    }

    // Optional UI layout visual dump for automated pixel inspection across themes & dialogs
    if (!screenshotDumpPath.isEmpty()) {
        toast_->hide();
        resize(1440, 880);
        show();
        QCoreApplication::processEvents();

        // 1. Siemens theme: Scalar Displayer properties (ColorMapComboBox, Color swatch, CheckBoxes, Precision edits, Plot tab)
        const QString sc2Id = model_.scenes.last().id;
        const QString dispScalarId = model_.scenes.last().displayers.size() > 1 ? model_.scenes.last().displayers[1].id : QString();
        if (!dispScalarId.isEmpty()) {
            const QString key = QStringLiteral("displayer.item:%1:%2").arg(sc2Id, dispScalarId);
            simTree_->selectNodeByKey(key);
            inspector_->inspectNode(key, model_);
        }
        if (!model_.plots.isEmpty()) {
            onOpenPlotTab(model_.plots.first().id);
        }
        QCoreApplication::processEvents();
        grab().save(screenshotDumpPath);

        const QFileInfo fi(screenshotDumpPath);
        const QString base = QDir(fi.absolutePath()).filePath(fi.completeBaseName());

        // 2. DarkDefault theme: Fluid Properties (scientific notation + units + Vec3) & 3D Scene micro-bar
        applyThemeAndDensity(ThemeMode::DarkDefault, FontDensity::Normal);
        simTree_->selectNodeByKey(QStringLiteral("continua.physics"));
        inspector_->inspectNode(QStringLiteral("continua.physics"), model_);
        onOpenSceneTab(model_.scenes.first().id);
        QCoreApplication::processEvents();
        grab().save(base + QStringLiteral("_dark.png"));

        // 3. SelectModelsDialog + PartPickerDialog in Siemens theme
        applyThemeAndDensity(ThemeMode::Siemens, FontDensity::Normal);
        {
            SelectModelsDialog dlg(model_.deck, this);
            dlg.show();
            QCoreApplication::processEvents();
            dlg.grab().save(base + QStringLiteral("_models.png"));
            dlg.hide();
        }
        {
            PartPickerDialog dlg(model_, {QStringLiteral("domain_surface"), QStringLiteral("geometries")}, this);
            dlg.show();
            QCoreApplication::processEvents();
            dlg.grab().save(base + QStringLiteral("_parts.png"));
            dlg.hide();
        }
    }

    setDirty(false);
    qInfo("SelfTest: PASSED");
    return 0;
}

bool MainWindow::exportProjectPreviewImages(const QString& outputDir) {
    QDir().mkpath(outputDir);
    toast_->hide();
    resize(1460, 900);
    show();
    QCoreApplication::processEvents();

    // Wait up to 45s for async VTKHDF/VTK dataset load if active frames were indexed
    if (!activeFieldFrames_.isEmpty() && !sharedFieldDataset_) {
        QEventLoop loop;
        QTimer timeout;
        timeout.setSingleShot(true);
        connect(dataLoader_, &VtkSceneWidget::datasetLoaded, &loop, &QEventLoop::quit);
        connect(dataLoader_, &VtkSceneWidget::datasetLoadFailed, &loop, &QEventLoop::quit);
        connect(&timeout, &QTimer::timeout, &loop, &QEventLoop::quit);
        timeout.start(45000);
        loop.exec();
    }
    QCoreApplication::processEvents();

    // Render and capture every Scene in the project (both VTK hardcopy and full GUI window!)
    for (int i = 0; i < model_.scenes.size(); ++i) {
        const auto& sc = model_.scenes[i];
        onOpenSceneTab(sc.id);
        QCoreApplication::processEvents();
        QEventLoop waitRender;
        QTimer::singleShot(350, &waitRender, &QEventLoop::quit);
        waitRender.exec();
        if (auto* sw = activeSceneWidget()) {
            QString err;
            sw->exportScreenshot(QDir(outputDir).filePath(QStringLiteral("scene_%1_%2.png").arg(i + 1).arg(sc.id)),
                                 1600, 900, false, err);
        }
        if (i == 0) {
            if (!sc.displayers.isEmpty()) {
                const QString dkey = QStringLiteral("displayer.item:%1:%2").arg(sc.id, sc.displayers.last().id);
                simTree_->selectNodeByKey(dkey);
                inspector_->inspectNode(dkey, model_);
                QCoreApplication::processEvents();
            }
            grab().save(QDir(outputDir).filePath(QStringLiteral("desktop_scene1.png")));
        }
    }

    // Export monitor 2D plots (Probes, Residuals, Aerodynamic Forces, Energy & Mass)
    for (const auto& ps : model_.plots) {
        if (ps.kind == PlotKind::ProbeMonitor) {
            onOpenPlotTab(ps.id);
            QCoreApplication::processEvents();
            if (auto* pw = plotWidgets_.value(ps.id, nullptr)) {
                pw->exportPng(QDir(outputDir).filePath(QStringLiteral("plot_probes.png")), 1400, 760);
            }
            grab().save(QDir(outputDir).filePath(QStringLiteral("desktop_probes.png")));
        } else if (ps.kind == PlotKind::Residuals || ps.kind == PlotKind::Forces || ps.kind == PlotKind::Energy) {
            if (auto* pw = plotWidgets_.value(ps.id, nullptr)) {
                if (ps.kind == PlotKind::Forces) {
                    onOpenPlotTab(ps.id);
                    simTree_->selectNodeByKey(QStringLiteral("monitors.root"));
                    inspector_->inspectNode(QStringLiteral("monitors.root"), model_);
                    QCoreApplication::processEvents();
                    grab().save(QDir(outputDir).filePath(QStringLiteral("desktop_forces_monitors.png")));
                }
                pw->exportPng(QDir(outputDir).filePath(QStringLiteral("%1.png").arg(ps.id)), 1400, 760);
            }
        }
    }

    // Visual preview of FlowFieldExportDialog + live 3D ROI preview box when a dataset is loaded
    if (sharedFieldDataset_) {
        if (!model_.scenes.isEmpty()) {
            onOpenSceneTab(model_.scenes.first().id);
            QCoreApplication::processEvents();
        }
        VtkSceneWidget* previewScene = activeSceneWidget();
        FlowFieldExportDialog exportDlg(
            sharedFieldDataset_,
            QString::fromStdString(model_.deck.case_name),
            activeFieldFrames_.size(),
            outputDir,
            [previewScene](bool visible, const double bounds[6]) {
                if (previewScene) previewScene->setExportPreviewBox(visible, bounds);
            },
            this);
        exportDlg.show();
        QCoreApplication::processEvents();
        exportDlg.grab().save(QDir(outputDir).filePath(QStringLiteral("dialog_export_flow_field.png")));
        exportDlg.hide();
    }
    {
        ClearSolutionDialog clearDlg(latestCheckpoint_.valid, latestCheckpoint_.step, false, this);
        clearDlg.show();
        QCoreApplication::processEvents();
        clearDlg.grab().save(QDir(outputDir).filePath(QStringLiteral("dialog_clear_solution.png")));
        clearDlg.hide();
    }

    // Visual preview of Wave 2-5 completeness features:
    // 1) XY Spatial Line Profile Plot, 2) Split Compare View, 3) Design Manager Tab,
    // 4) SpectralAnalysisDialog (FFT / Strouhal), 5) CustomFieldFunctionDialog
    if (sharedFieldDataset_) {
        onNewPlot(QStringLiteral("XY Plot"));
        refreshXYProfilePlots();
        QCoreApplication::processEvents();
        grab().save(QDir(outputDir).filePath(QStringLiteral("desktop_xy_profile.png")));

        if (!model_.scenes.isEmpty()) onOpenSceneTab(model_.scenes.first().id);
        onToggleSplitCompare(true);
        QCoreApplication::processEvents();
        grab().save(QDir(outputDir).filePath(QStringLiteral("desktop_split_compare.png")));
        onToggleSplitCompare(false);
    }
    {
        if (model_.batchCases.isEmpty()) {
            for (int k = 0; k < 4; ++k) {
                ParametricRunItem it;
                it.id = QStringLiteral("dm_%1").arg(k + 1);
                it.name = QStringLiteral("Yaw_%1deg").arg(k * 5);
                it.parameterKey = QStringLiteral("geometry[0].rotate_deg");
                it.parameterValue = QStringLiteral("[0.0, 0.0, %1.0]").arg(k * 5);
                it.status = QStringLiteral("Completed");
                it.hasMetrics = true;
                it.finalStep = 1200u;
                it.finalResidualU = 1.2e-5 * (1.0 + 0.1 * k);
                it.finalMaxU = 14.5 + 0.4 * k;
                it.finalCd = 0.285 + 0.022 * k * k * 0.5;
                it.finalCl = -0.04 + 0.06 * k;
                it.finalKineticEnergy = 92.4 + 3.1 * k;
                model_.batchCases.append(it);
            }
        }
        onOpenToolTab(QStringLiteral("tools.batch"));
        simTree_->selectNodeByKey(QStringLiteral("tools.batch"));
        inspector_->inspectNode(QStringLiteral("tools.batch"), model_);
        QCoreApplication::processEvents();
        grab().save(QDir(outputDir).filePath(QStringLiteral("desktop_design_manager.png")));
    }
    {
        QVector<PlotSeries> fftSeries;
        PlotSeries s;
        s.name = QStringLiteral("Cl (Wake Shedding)");
        s.color = QColor("#006487");
        for (int k = 0; k < 512; ++k) {
            const double t = static_cast<double>(k) * 0.005;
            const double y = 0.05 + 0.35 * std::sin(2.0 * 3.14159265 * 8.4 * t) + 0.08 * std::sin(2.0 * 3.14159265 * 16.8 * t);
            s.points.append(QPointF(t, y));
        }
        fftSeries.append(s);
        SpectralAnalysisDialog specDlg(fftSeries, 1.0, 0.288, 12.0, prefs_.themeMode, this);
        specDlg.show();
        QCoreApplication::processEvents();
        specDlg.grab().save(QDir(outputDir).filePath(QStringLiteral("dialog_spectral_fft.png")));
        specDlg.hide();
    }
    {
        UserFieldFunctionSpec ufn;
        ufn.name = QStringLiteral("NormalizedVorticity");
        ufn.expression = QStringLiteral("vort_mag * 0.288 / U_ref");
        ufn.unit = QStringLiteral("-");
        CustomFieldFunctionDialog fnDlg(ufn, knownDatasetFieldNames(), this);
        fnDlg.show();
        QCoreApplication::processEvents();
        fnDlg.grab().save(QDir(outputDir).filePath(QStringLiteral("dialog_custom_field_fn.png")));
        fnDlg.hide();
    }
    setDirty(false);
    return true;
}

void MainWindow::feedTelemetrySample(const LiveTelemetry& t) {
    hasLatestTelemetry_ = true;
    latestTelemetry_ = t;
    for (auto* sw : openSceneWidgets_) {
        if (sw) sw->setCurrentSimulationStep(t.step);
    }
    leftRunStatus_->updateTelemetry(t);
    inspector_->setLiveTelemetry(t);
    if (inspector_->currentNodeKey() == QStringLiteral("monitors.root") &&
        (!monitorInspectorRefreshTimer_.isValid() || monitorInspectorRefreshTimer_.elapsed() >= 500)) {
        monitorInspectorRefreshTimer_.restart();
        inspector_->inspectNode(QStringLiteral("monitors.root"), model_);
    }
    const double stepX = static_cast<double>(t.step);
    for (const auto& ps : model_.plots) {
        auto* pw = ensurePlotWidget(ps);
        if (ps.kind == PlotKind::Residuals) {
            if (t.residualU > 0.0) pw->appendPoint(QStringLiteral("Velocity |du|"), stepX, t.residualU);
            if (t.residualRho > 0.0) pw->appendPoint(QStringLiteral("Continuity |drho|"), stepX, t.residualRho);
            if (t.residualKe > 0.0) pw->appendPoint(QStringLiteral("Kinetic Energy |dEk|"), stepX, t.residualKe);
            if (t.hasTemperature && t.residualTemp > 0.0) {
                pw->appendPoint(QStringLiteral("Thermal |dT|"), stepX, t.residualTemp);
            }
            if (t.hasForces && t.ibmRmsSlip > 0.0) {
                pw->appendPoint(QStringLiteral("IBM Slip RMS"), stepX, t.ibmRmsSlip);
            }
        } else if (ps.kind == PlotKind::Forces) {
            if (t.hasForces) {
                if (ps.forceCoefficientMode) {
                    pw->appendPoint(QStringLiteral("Cd (Drag)"), stepX, t.cd);
                    pw->appendPoint(QStringLiteral("Cl (Lift)"), stepX, t.cl);
                    pw->appendPoint(QStringLiteral("Cs (Side)"), stepX, t.cs);
                } else {
                    pw->appendPoint(QStringLiteral("Fx (Drag)"), stepX, t.forceX);
                    pw->appendPoint(QStringLiteral("Fy (Side)"), stepX, t.forceY);
                    pw->appendPoint(QStringLiteral("Fz (Lift)"), stepX, t.forceZ);
                    pw->appendPoint(QStringLiteral("|F|"), stepX, t.forceMag);
                }
            }
        } else if (ps.kind == PlotKind::Energy) {
            pw->appendPoint(QStringLiteral("Kinetic Energy"), stepX, t.kineticEnergy);
            pw->appendPoint(QStringLiteral("Specific KE"), stepX, t.meanKineticEnergy);
            pw->appendPoint(QStringLiteral("Fluid Mass"), stepX, t.fluidMass);
            if (t.hasTemperature) {
                pw->appendPoint(QStringLiteral("Thermal Energy"), stepX, t.thermalEnergy);
            }
        } else if (ps.kind == PlotKind::Performance) {
            pw->appendPoint(QStringLiteral("MLUPS"), stepX, t.mlups);
            pw->appendPoint(QStringLiteral("Bandwidth (GB/s)"), stepX, t.bandwidthGbs);
        } else if (ps.kind == PlotKind::ProbeMonitor) {
            for (const auto& pr : t.probes) {
                if (ps.sourceProbeName.isEmpty() || pr.name == ps.sourceProbeName) {
                    pw->appendPoint(pr.name, t.timeS, pr.magnitude);
                }
            }
        }
    }
}

void MainWindow::refreshXYProfilePlots() {
    for (const auto& ps : model_.plots) {
        if (ps.kind != PlotKind::XYProfile) continue;
        auto* pw = ensurePlotWidget(ps);
        if (!sharedFieldDataset_) {
            pw->clearSeries(true);
            continue;
        }
        QVector<QPointF> pts;
        QString xLbl, yLbl, err;
        if (VtkSceneWidget::sampleLineProfile(sharedFieldDataset_,
                                              model_.deck,
                                              model_.fieldFunctions,
                                              sharedTimeAverageDataset_,
                                              ps.xyStart,
                                              ps.xyEnd,
                                              ps.xySamples,
                                              ps.xyFieldFunction,
                                              ps.xyComponent,
                                              ps.xyAxisMode,
                                              pts,
                                              xLbl,
                                              yLbl,
                                              err)) {
            pw->setAxisLabels(ps.xAxisTitle.isEmpty() ? xLbl : ps.xAxisTitle,
                              ps.yAxisTitle.isEmpty() ? yLbl : ps.yAxisTitle);
            PlotSeries s;
            s.name = ps.xyFieldFunction;
            s.color = QColor("#006487");
            s.points = pts;
            pw->setSeries({s});
        } else {
            pw->clearSeries(true);
        }
    }
}

void MainWindow::refreshComparePaneCombos() {
    if (!compareSceneCombo_ || !compareFrameCombo_) return;
    const QString prevSc = compareSceneCombo_->currentData().toString();
    compareSceneCombo_->blockSignals(true);
    compareSceneCombo_->clear();
    for (const auto& sc : model_.scenes) {
        compareSceneCombo_->addItem(sc.name, sc.id);
    }
    const int scIdx = compareSceneCombo_->findData(prevSc);
    if (scIdx >= 0) compareSceneCombo_->setCurrentIndex(scIdx);
    else if (compareSceneCombo_->count() > 1) compareSceneCombo_->setCurrentIndex(1);
    compareSceneCombo_->blockSignals(false);

    const QString prevFr = compareFrameCombo_->currentData().toString();
    compareFrameCombo_->blockSignals(true);
    compareFrameCombo_->clear();
    compareFrameCombo_->addItem(QStringLiteral("Active Loaded Field"), QStringLiteral("__active__"));
    for (const auto& e : activeFieldFrames_) {
        compareFrameCombo_->addItem(e.displayLabel, e.absolutePath);
    }
    const QString avgPath = resultCatalog_.latestAveragePath();
    if (!avgPath.isEmpty() && QFileInfo::exists(avgPath)) {
        compareFrameCombo_->addItem(QStringLiteral("Time-Averaged Field"), avgPath);
    }
    const int frIdx = compareFrameCombo_->findData(prevFr);
    if (frIdx >= 0) compareFrameCombo_->setCurrentIndex(frIdx);
    compareFrameCombo_->blockSignals(false);
}

void MainWindow::renderCompareScene() {
    if (!comparePane_ || !comparePane_->isVisible() || !compareSceneWidget_) return;
    const QString sid = compareSceneCombo_ ? compareSceneCombo_->currentData().toString() : QString();
    const SceneSpec* sc = model_.findScene(sid);
    if (!sc && !model_.scenes.isEmpty()) sc = &model_.scenes.first();
    if (!sc) return;
    if (!compareSceneWidget_->hasLoadedDataset() && sharedFieldDataset_) {
        compareSceneWidget_->setSharedDatasets(sharedFieldDataset_, sharedFieldPath_, sharedParticleDataset_, sharedParticlePath_);
        compareSceneWidget_->setTimeAverageDataset(sharedTimeAverageDataset_);
    }
    compareSceneWidget_->renderScene(*sc, model_);
    if (linkSceneCameras_) {
        if (auto* primary = activeSceneWidget()) {
            compareSceneWidget_->applyCameraPresetSilently(primary->captureCameraPreset(QStringLiteral("Synced")));
        }
    }
}

void MainWindow::onToggleSplitCompare(bool enabled) {
    if (!comparePane_) return;
    comparePane_->setVisible(enabled);
    if (enabled) {
        refreshComparePaneCombos();
        compareSceneWidget_->setSharedDatasets(sharedFieldDataset_, sharedFieldPath_, sharedParticleDataset_, sharedParticlePath_);
        compareSceneWidget_->setTimeAverageDataset(sharedTimeAverageDataset_);
        renderCompareScene();
        workspaceCompareSplitter_->setSizes({550, 550});
        toast_->showMessage(QStringLiteral("Split Compare View enabled (cameras %1).")
                                .arg(linkSceneCameras_ ? QStringLiteral("linked") : QStringLiteral("independent")));
    }
}

void MainWindow::onToggleLinkCameras(bool enabled) {
    linkSceneCameras_ = enabled;
    toast_->showMessage(enabled ? QStringLiteral("Linked scene cameras ON.") : QStringLiteral("Linked scene cameras OFF."));
}

void MainWindow::onTogglePointProbeMode(bool enabled) {
    for (auto* sw : openSceneWidgets_) {
        if (sw) sw->setPointProbeMode(enabled);
    }
    if (compareSceneWidget_) compareSceneWidget_->setPointProbeMode(enabled);
}

void MainWindow::onOpenSpectralAnalysis(PlotWidget* sourcePlot) {
    PlotWidget* target = sourcePlot;
    if (!target) {
        target = qobject_cast<PlotWidget*>(workspaceTabs_->currentWidget());
    }
    if (!target) {
        for (const auto& ps : model_.plots) {
            if (ps.kind == PlotKind::ProbeMonitor || ps.kind == PlotKind::Forces || ps.kind == PlotKind::Energy) {
                if (auto* pw = plotWidgets_.value(ps.id, nullptr); pw && !pw->series().isEmpty()) {
                    target = pw;
                    break;
                }
            }
        }
    }
    if (!target || target->series().isEmpty()) {
        QMessageBox::information(this, QStringLiteral("Spectral Analysis"),
                                 QStringLiteral("Open or populate a monitor / probe plot first to run FFT spectral analysis."));
        return;
    }

    const SimulationDiagnostics diag = model_.computeDiagnostics();
    double dtScale = 1.0;
    for (const auto& ps : model_.plots) {
        if (plotWidgets_.value(ps.id, nullptr) == target) {
            if (ps.kind != PlotKind::ProbeMonitor && ps.kind != PlotKind::XYProfile) {
                dtScale = (diag.dt > 0.0) ? diag.dt : 1.0;
            }
            break;
        }
    }
    const double refLen = (model_.deck.aero_ref_length > 0.0) ? model_.deck.aero_ref_length : 1.0;
    const double refVel = (model_.deck.unit_mode == coollbm::generic::UnitMode::SI && model_.deck.reference_velocity > 0.0)
        ? model_.deck.reference_velocity
        : qMax(1.0e-4, model_.deck.lbm_reference_velocity);

    SpectralAnalysisDialog dlg(target->series(), dtScale, refLen, refVel, prefs_.themeMode, this);
    dlg.exec();
}

void MainWindow::onAddReport(const QString& kindName) {
    SimulationModel next = model_;
    ReportSpec r;
    r.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
    r.kind = reportKindFromName(kindName);
    r.name = QStringLiteral("%1 %2").arg(reportKindName(r.kind)).arg(next.reports.size() + 1);
    if (r.kind == ReportKind::MassFlowRate || r.kind == ReportKind::SurfaceAverage || r.kind == ReportKind::SurfaceIntegral) {
        r.partRef = QStringLiteral("boundary:east");
    } else {
        r.partRef = QStringLiteral("domain_volume");
    }
    r.fieldFunction = QStringLiteral("velocity");
    next.reports.append(r);
    onModelEdited(next, QStringLiteral("New Report: %1").arg(r.name), false);
    simTree_->selectNodeByKey(QStringLiteral("report.item:%1").arg(r.id));
    onEvaluateReport(r.id);
}

void MainWindow::onEvaluateReport(const QString& reportId) {
    auto* rpt = model_.findReport(reportId);
    if (!rpt) return;
    const ReportEvaluationResult res = ReportEvaluator::evaluate(
        *rpt,
        model_,
        sharedFieldDataset_,
        sharedTimeAverageDataset_,
        hasLatestTelemetry_ ? &latestTelemetry_ : nullptr);
    if (!res.ok) {
        appendConsole(QStringLiteral("[Report] %1: %2").arg(rpt->name, res.error), true);
        toast_->showMessage(res.error);
        return;
    }
    rpt->hasEvaluated = true;
    rpt->lastValue = res.value;
    rpt->lastMin = res.minVal;
    rpt->lastMax = res.maxVal;
    rpt->lastUnit = res.unit;
    rpt->lastDetail = res.detail;
    appendConsole(QStringLiteral("[Report] %1: %2").arg(rpt->name, res.detail));
    simTree_->rebuildFromModel(model_, simTree_->selectedNodeKey());
    inspector_->inspectNode(simTree_->selectedNodeKey(), model_);
    toast_->showMessage(QStringLiteral("%1 = %2 %3").arg(rpt->name).arg(res.value, 0, 'g', 5).arg(res.unit).trimmed());
}

void MainWindow::onEvaluateAllReports() {
    if (model_.reports.isEmpty()) {
        toast_->showMessage(QStringLiteral("No engineering reports defined yet. Right-click Reports in the tree to create one."));
        return;
    }
    int okCount = 0;
    for (auto& rpt : model_.reports) {
        const ReportEvaluationResult res = ReportEvaluator::evaluate(
            rpt,
            model_,
            sharedFieldDataset_,
            sharedTimeAverageDataset_,
            hasLatestTelemetry_ ? &latestTelemetry_ : nullptr);
        if (res.ok) {
            rpt.hasEvaluated = true;
            rpt.lastValue = res.value;
            rpt.lastMin = res.minVal;
            rpt.lastMax = res.maxVal;
            rpt.lastUnit = res.unit;
            rpt.lastDetail = res.detail;
            appendConsole(QStringLiteral("[Report] %1: %2").arg(rpt.name, res.detail));
            ++okCount;
        } else {
            appendConsole(QStringLiteral("[Report] %1 FAILED: %2").arg(rpt.name, res.error), true);
        }
    }
    simTree_->rebuildFromModel(model_, simTree_->selectedNodeKey());
    inspector_->inspectNode(simTree_->selectedNodeKey(), model_);
    toast_->showMessage(QStringLiteral("Evaluated %1 of %2 report(s).").arg(okCount).arg(model_.reports.size()));
}

void MainWindow::onRemoveReport(const QString& reportId) {
    SimulationModel next = model_;
    for (int i = 0; i < next.reports.size(); ++i) {
        if (next.reports[i].id == reportId) {
            next.reports.removeAt(i);
            onModelEdited(next, QStringLiteral("Delete Report"), false);
            break;
        }
    }
}

void MainWindow::onAddFieldFunction() {
    UserFieldFunctionSpec init;
    init.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
    init.name = QStringLiteral("NormalizedSpeed_%1").arg(model_.fieldFunctions.size() + 1);
    init.expression = QStringLiteral("u_mag / U_ref");
    init.unit = QStringLiteral("-");
    CustomFieldFunctionDialog dlg(init, knownDatasetFieldNames(), this);
    if (dlg.exec() != QDialog::Accepted) return;

    SimulationModel next = model_;
    next.fieldFunctions.append(dlg.resultSpec());
    onModelEdited(next, QStringLiteral("Create Custom Field Function"), true);
    simTree_->selectNodeByKey(QStringLiteral("fieldfn.item:%1").arg(init.id));
    toast_->showMessage(QStringLiteral("Created custom field function '%1'.").arg(dlg.resultSpec().name));
}

void MainWindow::onEditFieldFunction(const QString& fnId) {
    const auto* existing = model_.findFieldFunction(fnId);
    if (!existing) return;
    const QString oldName = existing->name;
    CustomFieldFunctionDialog dlg(*existing, knownDatasetFieldNames(), this);
    if (dlg.exec() != QDialog::Accepted) return;

    SimulationModel next = model_;
    const UserFieldFunctionSpec updatedSpec = dlg.resultSpec();
    if (auto* f = next.findFieldFunction(fnId)) {
        *f = updatedSpec;
        f->id = fnId;
        if (!oldName.isEmpty() && f->name != oldName) {
            propagateFieldFunctionRename(next, oldName, f->name);
        }
    }
    onModelEdited(next, QStringLiteral("Edit Custom Field Function"), true);
}

void MainWindow::onRemoveFieldFunction(const QString& fnId) {
    SimulationModel next = model_;
    for (int i = 0; i < next.fieldFunctions.size(); ++i) {
        if (next.fieldFunctions[i].id == fnId) {
            next.fieldFunctions.removeAt(i);
            onModelEdited(next, QStringLiteral("Delete Custom Field Function"), true);
            break;
        }
    }
}

void MainWindow::onTreeNodeRenamed(const QString& nodeKey, const QString& newName) {
    const QString trimmed = newName.trimmed();
    if (trimmed.isEmpty()) return;
    SimulationModel next = model_;
    bool changed = false;
    bool rebuildScenes = false;
    if (nodeKey.startsWith(QStringLiteral("scene.item:"))) {
        if (auto* s = next.findScene(nodeKey.mid(11))) { s->name = trimmed; changed = true; rebuildScenes = true; }
    } else if (nodeKey.startsWith(QStringLiteral("displayer.item:"))) {
        const QString sid = nodeKey.section(':', 1, 1);
        const QString did = nodeKey.section(':', 2, 2);
        if (auto* s = next.findScene(sid)) {
            for (auto& d : s->displayers) if (d.id == did) { d.name = trimmed; changed = true; }
        }
    } else if (nodeKey.startsWith(QStringLiteral("derived.item:"))) {
        if (auto* p = next.findDerivedPart(nodeKey.mid(13))) { p->name = trimmed; changed = true; }
    } else if (nodeKey.startsWith(QStringLiteral("plot.item:"))) {
        if (auto* p = next.findPlot(nodeKey.mid(10))) { p->name = trimmed; changed = true; }
    } else if (nodeKey.startsWith(QStringLiteral("geom.item:"))) {
        const int idx = nodeKey.mid(10).toInt();
        if (idx >= 0 && idx < static_cast<int>(next.deck.geometries.size())) {
            next.deck.geometries[static_cast<std::size_t>(idx)].name = trimmed.toStdString();
            changed = true;
        }
    } else if (nodeKey.startsWith(QStringLiteral("nesting.box:"))) {
        const int idx = nodeKey.mid(12).toInt();
        if (idx >= 0 && idx < static_cast<int>(next.deck.nesting_boxes.size())) {
            next.deck.nesting_boxes[static_cast<std::size_t>(idx)].name = trimmed.toStdString();
            changed = true;
            rebuildScenes = true;
        }
    } else if (nodeKey.startsWith(QStringLiteral("probes.item:"))) {
        const int idx = nodeKey.mid(12).toInt();
        if (idx >= 0 && idx < static_cast<int>(next.deck.probes.size())) {
            next.deck.probes[static_cast<std::size_t>(idx)].name = trimmed.toStdString();
            changed = true;
        }
    } else if (nodeKey.startsWith(QStringLiteral("report.item:"))) {
        if (auto* r = next.findReport(nodeKey.mid(12))) { r->name = trimmed; changed = true; }
    } else if (nodeKey.startsWith(QStringLiteral("fieldfn.item:"))) {
        if (auto* f = next.findFieldFunction(nodeKey.mid(13))) {
            const QString oldName = f->name;
            f->name = trimmed;
            propagateFieldFunctionRename(next, oldName, trimmed);
            changed = true;
            rebuildScenes = true;
        }
    }
    if (changed) {
        onModelEdited(next, QStringLiteral("Rename Item"), rebuildScenes);
    }
}

void MainWindow::onPreviewGrid() {
    if (solverController_->isRunning()) {
        toast_->showMessage(QStringLiteral("Stop the active simulation before generating a grid preview."));
        return;
    }
    if (previewGridWatcher_ && previewGridWatcher_->isRunning()) {
        toast_->showMessage(QStringLiteral("A grid preview is already running."));
        return;
    }
    ensureWorkspaceDir();
    statusBar_->setBackgroundTask(QStringLiteral("Voxelizing grid preview..."), -1);
    appendConsole(QStringLiteral("[Preprocess] Generating preprocess-only grid & voxelization preview..."));

    auto* watcher = new QFutureWatcher<PreviewGridJobResult>(this);
    previewGridWatcher_ = watcher;
    const SimulationModel snapModel = model_;
    const QString ws = workspaceDir_;
    const AppPreferences pf = prefs_;
    connect(watcher, &QFutureWatcher<PreviewGridJobResult>::finished, this, [this, watcher]() {
        const PreviewGridJobResult res = watcher->result();
        if (previewGridWatcher_ == watcher) previewGridWatcher_.clear();
        watcher->deleteLater();
        statusBar_->clearBackgroundTask();
        if (!res.ok) {
            showWarningOrLog(QStringLiteral("Grid Preview Failed"), res.err);
            return;
        }
        appendConsole(QStringLiteral("[Grid Preview] Voxelization ready: %1").arg(res.vtkPath));
        dataLoader_->loadFieldFileAsync(res.vtkPath, /*bypassCache=*/true);

        // Open or reuse a Scalar Scene colored by cell flags so fluid/solid voxelization is immediately visible
        QString targetSceneId;
        for (const auto& sc : model_.scenes) {
            if (sc.name == QStringLiteral("Grid Voxel Preview")) {
                targetSceneId = sc.id;
                break;
            }
        }
        if (targetSceneId.isEmpty()) {
            SimulationModel next = model_;
            SceneSpec sc = SceneSpec::createScalarScene(
                QStringLiteral("Grid Voxel Preview"),
                QStringLiteral("flags"),
                {QStringLiteral("domain_surface")});
            next.scenes.append(sc);
            targetSceneId = sc.id;
            onModelEdited(next, QStringLiteral("Create Grid Preview Scene"), true);
        }
        onOpenSceneTab(targetSceneId);
        toast_->showMessage(QStringLiteral("Grid voxelization preview loaded (colored by cell flags)."));
    });
    watcher->setFuture(QtConcurrent::run([snapModel, ws, pf]() {
        PreviewGridJobResult out;
        out.ok = SolverController::runGridPreview(snapModel, ws, pf, out.vtkPath, out.err);
        return out;
    }));
}

void MainWindow::onCompareSolutions() {
    if (compareWatcher_ && compareWatcher_->isRunning()) {
        toast_->showMessage(QStringLiteral("A difference-field computation is already in progress."));
        return;
    }
    const QString defaultPathA = QFileInfo::exists(sharedFieldPath_)
        ? sharedFieldPath_
        : resultCatalog_.latestFieldPath();
    CompareSolutionsDialog dlg(defaultPathA, resultCatalog_.latestAveragePath(), this);
    if (dlg.exec() != QDialog::Accepted) return;

    const QString pathA = dlg.datasetAPath();
    const QString pathB = dlg.datasetBPath();
    statusBar_->setBackgroundTask(QStringLiteral("Computing difference field (A - B)..."), -1);

    auto* watcher = new QFutureWatcher<CompareDiffJobResult>(this);
    compareWatcher_ = watcher;
    const coollbm::generic::CoolLBMDeck deckCopy = model_.deck;
    connect(watcher, &QFutureWatcher<CompareDiffJobResult>::finished, this, [this, watcher, pathA, pathB]() {
        const CompareDiffJobResult res = watcher->result();
        if (compareWatcher_ == watcher) compareWatcher_.clear();
        watcher->deleteLater();
        statusBar_->clearBackgroundTask();
        if (!res.ds) {
            showWarningOrLog(QStringLiteral("Difference Field Failed"), res.err);
            return;
        }
        sharedFieldDataset_ = res.ds;
        sharedFieldPath_ = QStringLiteral("diff:%1-%2").arg(QFileInfo(pathA).fileName(), QFileInfo(pathB).fileName());
        dataLoader_->setSharedDatasets(sharedFieldDataset_, sharedFieldPath_, sharedParticleDataset_, sharedParticlePath_);
        availableFields_ = dataLoader_->availableFields();
        inspector_->setContextData(availableFields_, pluginEcosystem_->plugins());
        broadcastDatasetsToScenes();

        SimulationModel next = model_;
        SceneSpec diffSc = SceneSpec::createScalarScene(
            QStringLiteral("Difference (A - B)"),
            QStringLiteral("delta_velocity"),
            {QStringLiteral("domain_surface")});
        next.scenes.append(diffSc);
        onModelEdited(next, QStringLiteral("Create Difference Field Scene"), true);
        onOpenSceneTab(diffSc.id);
        appendConsole(QStringLiteral("[Compare] Computed difference field (%1 - %2): delta_velocity, delta_speed, delta_rho, delta_pressure.")
                          .arg(QFileInfo(pathA).fileName(), QFileInfo(pathB).fileName()));
        toast_->showMessage(QStringLiteral("Difference field (A - B) computed and displayed."));
    });

    watcher->setFuture(QtConcurrent::run([pathA, pathB, deckCopy]() {
        CompareDiffJobResult out;
        QString errA, errB;
        auto dsA = VtkSceneWidget::readDatasetFromFile(pathA, errA);
        if (!dsA) { out.err = errA; return out; }
        auto dsB = VtkSceneWidget::readDatasetFromFile(pathB, errB);
        if (!dsB) { out.err = errB; return out; }
        out.ds = FieldFunctionEngine::computeDifferenceDataset(dsA, dsB, deckCopy, out.err);
        return out;
    }));
}

void MainWindow::onAttachRunningDirectory() {
    if (solverController_->isRunning()) {
        showInfoOrLog(QStringLiteral("Simulation Running"),
                      QStringLiteral("Stop the local simulation before attaching to an external results directory."));
        return;
    }
    const QString dir = QFileDialog::getExistingDirectory(
        this, QStringLiteral("Attach to Running CoolLBM / HPC Results Directory"));
    if (dir.isEmpty()) return;
    for (auto it = plotWidgets_.begin(); it != plotWidgets_.end(); ++it) {
        if (auto* ps = model_.findPlot(it.key())) {
            if (ps->kind != PlotKind::XYProfile) it.value()->clearSeries(true);
        }
    }
    hasLatestTelemetry_ = false;
    latestTelemetry_ = LiveTelemetry{};
    inspector_->clearLiveTelemetry();
    inSituSync_->attachDirectory(dir, qBound(500, prefs_.liveSceneIntervalMs, 10000));
    if (actDetachDirectory_) actDetachDirectory_->setEnabled(true);
    model_.activeResultPath = dir;
    statusBar_->setStatusSummary(QStringLiteral("Attached to: %1").arg(QFileInfo(dir).fileName()));
    appendConsole(QStringLiteral("[Attach] Watching live monitors and fields in: %1").arg(dir));
    toast_->showMessage(QStringLiteral("Attached to running case directory."));
}

void MainWindow::onDetachRunningDirectory() {
    inSituSync_->detachDirectory();
    if (actDetachDirectory_) actDetachDirectory_->setEnabled(false);
    statusBar_->setStatusSummary(QStringLiteral("Detached from external directory"));
    appendConsole(QStringLiteral("[Attach] Detached from external results directory."));
    toast_->showMessage(QStringLiteral("Detached from external directory."));
}

void MainWindow::onExportHtmlReport() {
    const QString defaultName = QString::fromStdString(model_.deck.case_name) + QStringLiteral("_report.html");
    const QString htmlPath = QFileDialog::getSaveFileName(
        this,
        QStringLiteral("Export Engineering Summary Report (HTML)"),
        QDir(workspaceDir_).filePath(defaultName),
        QStringLiteral("HTML Engineering Report (*.html)"));
    if (htmlPath.isEmpty()) return;

    statusBar_->setBackgroundTask(QStringLiteral("Generating HTML report..."), 35);
    QCoreApplication::processEvents();

    // Refresh all reports before writing the HTML table
    for (auto& rpt : model_.reports) {
        const ReportEvaluationResult r = ReportEvaluator::evaluate(
            rpt, model_, sharedFieldDataset_, sharedTimeAverageDataset_,
            hasLatestTelemetry_ ? &latestTelemetry_ : nullptr);
        if (r.ok) {
            rpt.hasEvaluated = true;
            rpt.lastValue = r.value;
            rpt.lastMin = r.minVal;
            rpt.lastMax = r.maxVal;
            rpt.lastUnit = r.unit;
            rpt.lastDetail = r.detail;
        }
    }

    QVector<ReportImageItem> images;
    const QString tmpDir = QDir(workspaceDir_).filePath(QStringLiteral(".report_tmp"));
    QDir().mkpath(tmpDir);
    for (const auto& sc : model_.scenes) {
        if (auto* sw = openSceneWidgets_.value(sc.id, nullptr)) {
            const QString tmpPng = QDir(tmpDir).filePath(sc.id + QStringLiteral(".png"));
            QString capErr;
            QImage img;
            if (sw->exportScreenshot(tmpPng, 1280, 720, false, capErr)) {
                img.load(tmpPng);
            } else {
                img = sw->grab().toImage();
            }
            if (!img.isNull()) {
                images.append({sc.name, QStringLiteral("3D Scene Snapshot"), img});
            }
        }
    }
    for (const auto& ps : model_.plots) {
        if (auto* pw = plotWidgets_.value(ps.id, nullptr)) {
            bool hasPts = false;
            for (const auto& s : pw->series()) if (!s.points.isEmpty()) { hasPts = true; break; }
            if (!hasPts) continue;
            const QString tmpPng = QDir(tmpDir).filePath(ps.id + QStringLiteral(".png"));
            if (pw->exportPng(tmpPng, 1200, 620)) {
                QImage img(tmpPng);
                if (!img.isNull()) images.append({ps.name, plotKindName(ps.kind), img});
            }
        }
    }
    QDir(tmpDir).removeRecursively();

    QString err;
    const bool ok = EngineeringReportExporter::exportHtml(
        htmlPath,
        model_,
        images,
        hasLatestTelemetry_ ? &latestTelemetry_ : nullptr,
        currentProjectPath_,
        err);
    statusBar_->clearBackgroundTask();
    if (!ok) {
        QMessageBox::warning(this, QStringLiteral("Report Export Failed"), err);
        return;
    }
    appendConsole(QStringLiteral("[Report] Exported self-contained HTML engineering report: %1").arg(htmlPath));
    toast_->showMessage(QStringLiteral("Exported HTML engineering report (%1 figure(s)).").arg(images.size()));
}

void MainWindow::onRunWorkflowMacro() {
    const QString path = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("Run Workflow Macro (JSON)"),
        workspaceDir_,
        QStringLiteral("Workflow Macro (*.json)"));
    if (path.isEmpty()) return;

    QStringList logs;
    QString err;
    const bool ok = WorkflowMacroRunner::runMacroFile(*this, path, logs, err);
    for (const QString& line : logs) appendConsole(line);
    if (!ok) {
        appendConsole(QStringLiteral("[Macro ERROR] %1").arg(err), true);
        QMessageBox::warning(this, QStringLiteral("Macro Failed"), err);
        return;
    }
    toast_->showMessage(QStringLiteral("Workflow macro completed cleanly."));
}

bool MainWindow::executeMacroStep(const QString& action,
                                  const QJsonObject& stepObj,
                                  const std::function<QString(const QString&)>& resolvePath,
                                  QString& error) {
    if (action == QStringLiteral("open")) {
        const QString p = resolvePath(stepObj.value(QStringLiteral("path")).toString());
        if (!openPath(p)) {
            error = QStringLiteral("Failed to open '%1'.").arg(p);
            return false;
        }
        if (!activeFieldFrames_.isEmpty()) {
            QString lerr;
            if (!dataLoader_->loadFieldFileSync(activeFieldFrames_.last().absolutePath, lerr)) {
                error = QStringLiteral("Opened '%1', but failed to load field '%2': %3")
                            .arg(p, activeFieldFrames_.last().absolutePath, lerr);
                return false;
            }
            sharedFieldDataset_ = dataLoader_->activeDataset();
            sharedFieldPath_ = activeFieldFrames_.last().absolutePath;
            availableFields_ = dataLoader_->availableFields();
            inspector_->setContextData(availableFields_, pluginEcosystem_->plugins());
            broadcastDatasetsToScenes();
            renderAllOpenScenes();
            refreshXYProfilePlots();
        }
        return true;
    }
    if (action == QStringLiteral("load_results")) {
        const QString dir = resolvePath(stepObj.value(QStringLiteral("dir")).toString());
        if (!QDir(dir).exists()) {
            error = QStringLiteral("Results directory not found: %1").arg(dir);
            return false;
        }
        model_.activeResultPath = dir;
        loadResultsFromDir(dir, true);
        if (!activeFieldFrames_.isEmpty()) {
            QString lerr;
            if (!dataLoader_->loadFieldFileSync(activeFieldFrames_.last().absolutePath, lerr)) {
                error = QStringLiteral("Failed to load field '%1': %2")
                            .arg(activeFieldFrames_.last().absolutePath, lerr);
                return false;
            }
            sharedFieldDataset_ = dataLoader_->activeDataset();
            sharedFieldPath_ = activeFieldFrames_.last().absolutePath;
            availableFields_ = dataLoader_->availableFields();
            inspector_->setContextData(availableFields_, pluginEcosystem_->plugins());
            broadcastDatasetsToScenes();
            renderAllOpenScenes();
            refreshXYProfilePlots();
        }
        return true;
    }
    if (action == QStringLiteral("evaluate_reports")) {
        onEvaluateAllReports();
        return true;
    }
    if (action == QStringLiteral("export_field_roi")) {
        if (!sharedFieldDataset_) {
            error = QStringLiteral("No flow-field dataset loaded for export_field_roi.");
            return false;
        }
        FieldExportOptions opts;
        opts.outputPath = resolvePath(stepObj.value(QStringLiteral("output")).toString());
        const QString fmt = stepObj.value(QStringLiteral("format")).toString(QStringLiteral("vti")).toLower();
        if (fmt == QStringLiteral("vtk")) opts.format = FieldExportFormat::VtkLegacy;
        else if (fmt == QStringLiteral("vtu")) opts.format = FieldExportFormat::Vtu;
        else if (fmt == QStringLiteral("csv")) opts.format = FieldExportFormat::Csv;
        else opts.format = FieldExportFormat::Vti;
        opts.stride = qMax(1, stepObj.value(QStringLiteral("stride")).toInt(1));
        if (stepObj.contains(QStringLiteral("bounds")) && stepObj.value(QStringLiteral("bounds")).isArray()) {
            const QJsonArray arr = stepObj.value(QStringLiteral("bounds")).toArray();
            if (arr.size() == 6) {
                opts.useBoundingBox = true;
                for (int k = 0; k < 6; ++k) opts.bounds[k] = arr[k].toDouble();
            }
        }
        QString summary;
        return FieldExporter::exportDataSet(sharedFieldDataset_, opts, summary, error);
    }
    if (action == QStringLiteral("set_window")) {
        const int w = qBound(1024, stepObj.value(QStringLiteral("width")).toInt(1600), 3840);
        const int h = qBound(680, stepObj.value(QStringLiteral("height")).toInt(900), 2160);
        if (stepObj.contains(QStringLiteral("theme"))) {
            const ThemeMode tm = ThemeManager::fromStorageKey(stepObj.value(QStringLiteral("theme")).toString());
            prefs_.themeMode = tm;
            applyThemeAndDensity(tm, prefs_.fontDensity);
        }
        if (stepObj.contains(QStringLiteral("left_width")) && mainHorizontalSplitter_) {
            const int lw = qBound(220, stepObj.value(QStringLiteral("left_width")).toInt(310), w / 2);
            mainHorizontalSplitter_->setSizes({lw, qMax(400, w - lw)});
        }
        if (stepObj.contains(QStringLiteral("console_height")) && rightVerticalSplitter_) {
            const int ch = qBound(60, stepObj.value(QStringLiteral("console_height")).toInt(135), h / 2);
            rightVerticalSplitter_->setSizes({qMax(300, h - ch - 96), ch});
        }
        if (stepObj.contains(QStringLiteral("tree_ratio")) && leftVerticalSplitter_) {
            const double r = qBound(0.25, stepObj.value(QStringLiteral("tree_ratio")).toDouble(0.55), 0.75);
            const int lh = qMax(300, h - 130);
            leftVerticalSplitter_->setSizes({static_cast<int>(lh * r), static_cast<int>(lh * (1.0 - r))});
        }
        resize(w, h);
        if (!isVisible()) show();
        toast_->hide();
        QCoreApplication::processEvents();
        QEventLoop waitShow;
        QTimer::singleShot(180, &waitShow, &QEventLoop::quit);
        waitShow.exec();
        return true;
    }
    if (action == QStringLiteral("load_field_file")) {
        const QString p = resolvePath(stepObj.value(QStringLiteral("path")).toString());
        if (!QFileInfo::exists(p)) {
            error = QStringLiteral("Field file not found: %1").arg(p);
            return false;
        }
        QString lerr;
        if (!dataLoader_->loadFieldFileSync(p, lerr)) {
            error = QStringLiteral("Failed to load field '%1': %2").arg(p, lerr);
            return false;
        }
        sharedFieldDataset_ = dataLoader_->activeDataset();
        sharedFieldPath_ = p;
        availableFields_ = dataLoader_->availableFields();
        inspector_->setContextData(availableFields_, pluginEcosystem_->plugins());
        broadcastDatasetsToScenes();
        renderAllOpenScenes();
        refreshXYProfilePlots();
        toast_->hide();
        return true;
    }
    if (action == QStringLiteral("open_scene")) {
        const QString sid = stepObj.value(QStringLiteral("scene_id")).toString();
        if (!model_.findScene(sid)) {
            error = QStringLiteral("Scene '%1' not found.").arg(sid);
            return false;
        }
        onOpenSceneTab(sid);
        if (auto* sw = openSceneWidgets_.value(sid, nullptr)) {
            if (const auto* sc = model_.findScene(sid)) {
                sw->renderScene(*sc, model_);
            }
        }
        toast_->hide();
        QCoreApplication::processEvents();
        QEventLoop waitRender;
        QTimer::singleShot(280, &waitRender, &QEventLoop::quit);
        waitRender.exec();
        return true;
    }
    if (action == QStringLiteral("open_plot")) {
        const QString pid = stepObj.value(QStringLiteral("plot_id")).toString();
        if (!model_.findPlot(pid)) {
            error = QStringLiteral("Plot '%1' not found.").arg(pid);
            return false;
        }
        onOpenPlotTab(pid);
        refreshXYProfilePlots();
        toast_->hide();
        QCoreApplication::processEvents();
        return true;
    }
    if (action == QStringLiteral("open_tool")) {
        const QString tool = stepObj.value(QStringLiteral("tool")).toString();
        onOpenToolTab(tool);
        toast_->hide();
        QCoreApplication::processEvents();
        return true;
    }
    if (action == QStringLiteral("select_node")) {
        const QString key = stepObj.value(QStringLiteral("key")).toString();
        if (!key.isEmpty()) {
            simTree_->selectNodeByKey(key);
            inspector_->inspectNode(key, model_);
            toast_->hide();
            QCoreApplication::processEvents();
        }
        return true;
    }
    if (action == QStringLiteral("set_split_compare")) {
        const bool enabled = stepObj.value(QStringLiteral("enabled")).toBool(true);
        if (actSplitCompare_) {
            const QSignalBlocker b(actSplitCompare_);
            actSplitCompare_->setChecked(enabled);
        }
        onToggleSplitCompare(enabled);
        if (enabled && compareSceneCombo_ && compareFrameCombo_ && compareSceneWidget_) {
            const QString csid = stepObj.value(QStringLiteral("compare_scene_id")).toString();
            if (!csid.isEmpty()) {
                const int sIdx = compareSceneCombo_->findData(csid);
                if (sIdx >= 0) compareSceneCombo_->setCurrentIndex(sIdx);
            }
            const QString cFile = stepObj.value(QStringLiteral("compare_field_file")).toString();
            if (!cFile.isEmpty()) {
                const QString resolved = resolvePath(cFile);
                const QString avgPath = resultCatalog_.latestAveragePath();
                bool loadedOk = false;
                if (sharedTimeAverageDataset_ && !avgPath.isEmpty() && QFileInfo(resolved) == QFileInfo(avgPath)) {
                    compareSceneWidget_->setSharedDatasets(sharedTimeAverageDataset_, resolved, sharedParticleDataset_, sharedParticlePath_);
                    compareSceneWidget_->setTimeAverageDataset(sharedTimeAverageDataset_);
                    loadedOk = true;
                } else {
                    QString cerr;
                    if (compareSceneWidget_->loadFieldFileSync(resolved, cerr)) {
                        compareSceneWidget_->setTimeAverageDataset(sharedTimeAverageDataset_);
                        loadedOk = true;
                    }
                }
                if (loadedOk) {
                    const int fIdx = compareFrameCombo_->findData(resolved);
                    if (fIdx >= 0) {
                        const QSignalBlocker b(compareFrameCombo_);
                        compareFrameCombo_->setCurrentIndex(fIdx);
                    }
                }
            }
            renderCompareScene();
        }
        toast_->hide();
        QCoreApplication::processEvents();
        QEventLoop waitCmp;
        QTimer::singleShot(300, &waitCmp, &QEventLoop::quit);
        waitCmp.exec();
        return true;
    }
    if (action == QStringLiteral("capture_window_png")) {
        const QString outPng = resolvePath(stepObj.value(QStringLiteral("output")).toString());
        if (outPng.isEmpty()) {
            error = QStringLiteral("capture_window_png requires an 'output' path.");
            return false;
        }
        if (!isVisible()) show();
        toast_->hide();

        const QString dlgKind = stepObj.value(QStringLiteral("dialog")).toString().trimmed().toLower();
        const QString align = stepObj.value(QStringLiteral("dialog_align")).toString(QStringLiteral("workspace_center")).toLower();
        std::unique_ptr<QDialog> overlayDlg;
        QPointer<VtkSceneWidget> roiScene = activeSceneWidget();
        bool roiBoxActivated = false;

        if (dlgKind == QStringLiteral("select_models")) {
            overlayDlg = std::make_unique<SelectModelsDialog>(model_.deck, this);
        } else if (dlgKind == QStringLiteral("export_flow_field") && sharedFieldDataset_) {
            auto dlg = std::make_unique<FlowFieldExportDialog>(
                sharedFieldDataset_,
                QString::fromStdString(model_.deck.case_name),
                activeFieldFrames_.size(),
                QFileInfo(outPng).absolutePath(),
                [roiScene](bool visible, const double bounds[6]) {
                    if (roiScene) roiScene->setExportPreviewBox(visible, bounds);
                },
                this);
            if (stepObj.contains(QStringLiteral("roi_bounds")) && stepObj.value(QStringLiteral("roi_bounds")).isArray()) {
                const QJsonArray arr = stepObj.value(QStringLiteral("roi_bounds")).toArray();
                if (arr.size() == 6) {
                    std::array<double, 6> b{};
                    for (int k = 0; k < 6; ++k) b[k] = arr[k].toDouble();
                    dlg->applyBoundingBoxPreset(
                        b,
                        stepObj.value(QStringLiteral("compute_vorticity")).toBool(true),
                        stepObj.value(QStringLiteral("compute_q_criterion")).toBool(true));
                    roiBoxActivated = true;
                }
            }
            overlayDlg = std::move(dlg);
        } else if (dlgKind == QStringLiteral("spectral")) {
            const QString pid = stepObj.value(QStringLiteral("plot_id_for_fft")).toString(QStringLiteral("plot_probes"));
            QVector<PlotSeries> ser;
            if (auto* pw = plotWidgets_.value(pid, nullptr)) {
                ser = pw->series();
            }
            const double refLen = (model_.deck.aero_ref_length > 0.0) ? model_.deck.aero_ref_length : 0.288;
            const double refVel = (model_.deck.unit_mode == coollbm::generic::UnitMode::SI && model_.deck.reference_velocity > 0.0)
                ? model_.deck.reference_velocity : 40.0;
            overlayDlg = std::make_unique<SpectralAnalysisDialog>(ser, 1.0, refLen, refVel, prefs_.themeMode, this);
        } else if (dlgKind == QStringLiteral("custom_field_fn")) {
            UserFieldFunctionSpec ufn;
            if (!model_.fieldFunctions.isEmpty()) {
                ufn = model_.fieldFunctions.first();
            } else {
                ufn.name = QStringLiteral("NormalizedVorticity");
                ufn.expression = QStringLiteral("vort_mag * 0.288 / U_ref");
                ufn.unit = QStringLiteral("-");
            }
            overlayDlg = std::make_unique<CustomFieldFunctionDialog>(ufn, knownDatasetFieldNames(), this);
        } else if (dlgKind == QStringLiteral("hpc_export")) {
            overlayDlg = std::make_unique<HpcExportDialog>(model_, this);
        } else if (dlgKind == QStringLiteral("preferences")) {
            overlayDlg = std::make_unique<PreferencesDialog>(prefs_, nullptr, this);
        } else if (dlgKind == QStringLiteral("colormap_edit")) {
            const QString cmName = stepObj.value(QStringLiteral("colormap")).toString(QStringLiteral("Turbo"));
            ColorMapCatalog::instance().ensureInitialized();
            const QVector<ColorMapDefinition> allDefs = activeColorMaps();
            ColorMapDefinition def;
            if (const ColorMapDefinition* found = activeColorMapByName(cmName)) {
                def = *found;
            } else if (!allDefs.isEmpty()) {
                def = allDefs.first();
            }
            overlayDlg = std::make_unique<ColorMapEditDialog>(def, allDefs, def.name, this);
        }

        if (overlayDlg) {
            overlayDlg->show();
        }
        toast_->hide();
        QCoreApplication::processEvents();
        QEventLoop waitGrab;
        QTimer::singleShot(roiBoxActivated ? 360 : 220, &waitGrab, &QEventLoop::quit);
        waitGrab.exec();
        toast_->hide();
        QCoreApplication::processEvents();

        QPixmap basePm = grab();
        if (overlayDlg) {
            const QPixmap dlgPm = overlayDlg->grab();
            const qreal dpr = basePm.devicePixelRatio();
            const int baseW = static_cast<int>(std::llround(basePm.width() / dpr));
            const int baseH = static_cast<int>(std::llround(basePm.height() / dpr));
            const int dlgW = static_cast<int>(std::llround(dlgPm.width() / dlgPm.devicePixelRatio()));
            const int dlgH = static_cast<int>(std::llround(dlgPm.height() / dlgPm.devicePixelRatio()));
            const int titleH = 30;
            const int frameW = dlgW + 2;
            const int frameH = dlgH + titleH + 2;

            int leftMargin = (mainHorizontalSplitter_ && !mainHorizontalSplitter_->sizes().isEmpty())
                ? mainHorizontalSplitter_->sizes().first() : 320;
            int x = (baseW - frameW) / 2;
            int y = qMax(42, (baseH - frameH) / 2);
            if (align == QStringLiteral("right")) {
                x = qMax(leftMargin + 16, baseW - frameW - 34);
            } else if (align == QStringLiteral("workspace_center")) {
                const int wsW = qMax(frameW, baseW - leftMargin);
                x = leftMargin + qMax(16, (wsW - frameW) / 2);
            }
            x = qBound(16, x, qMax(16, baseW - frameW - 16));
            y = qBound(40, y, qMax(40, baseH - frameH - 28));

            const ThemeSpec tSpec = ThemeManager::spec(prefs_.themeMode);
            const bool darkUi = tSpec.window.lightness() < 128;
            QPainter p(&basePm);
            p.setRenderHint(QPainter::Antialiasing, true);
            // Subtle backdrop scrim over workspace pane only when centered
            if (align != QStringLiteral("right")) {
                p.fillRect(QRect(leftMargin, 34, baseW - leftMargin, baseH - 58), QColor(0, 0, 0, darkUi ? 72 : 34));
            }
            // Layered soft window shadow
            for (int s = 18; s >= 2; s -= 2) {
                const int alpha = qMax(2, 22 - s);
                p.setPen(Qt::NoPen);
                p.setBrush(QColor(0, 0, 0, alpha));
                p.drawRoundedRect(QRect(x - s / 2, y - s / 3 + 4, frameW + s, frameH + s), 8, 8);
            }
            // Window frame + theme-matched titlebar
            const QRect frameRect(x, y, frameW, frameH);
            p.setBrush(tSpec.window);
            p.setPen(QPen(tSpec.highlight, 1.2));
            p.drawRoundedRect(frameRect, 6, 6);

            QPainterPath hdrPath;
            hdrPath.addRoundedRect(QRectF(x + 1, y + 1, dlgW, titleH), 5, 5);
            QPainterPath hdrSquare;
            hdrSquare.addRect(QRectF(x + 1, y + 1 + titleH - 6, dlgW, 6));
            p.fillPath(hdrPath.united(hdrSquare), darkUi ? tSpec.header : tSpec.highlight);

            QFont tf = font();
            tf.setPixelSize(12);
            tf.setWeight(QFont::DemiBold);
            p.setFont(tf);
            p.setPen(darkUi ? tSpec.windowText : tSpec.highlightedText);
            p.drawText(QRect(x + 12, y + 1, dlgW - 44, titleH), Qt::AlignVCenter | Qt::AlignLeft, overlayDlg->windowTitle());

            // Subtle close glyph
            p.setPen(QPen(darkUi ? tSpec.muted : QColor(220, 234, 240), 1.4));
            const int cx = x + dlgW - 16;
            const int cy = y + 1 + titleH / 2;
            p.drawLine(cx - 4, cy - 4, cx + 4, cy + 4);
            p.drawLine(cx + 4, cy - 4, cx - 4, cy + 4);

            p.drawPixmap(QRect(x + 1, y + 1 + titleH, dlgW, dlgH), dlgPm);
            p.end();

            const QString dlgOnlyOut = stepObj.value(QStringLiteral("output_dialog_only")).toString();
            if (!dlgOnlyOut.isEmpty()) {
                const QString resolvedDlg = resolvePath(dlgOnlyOut);
                QDir().mkpath(QFileInfo(resolvedDlg).absolutePath());
                dlgPm.save(resolvedDlg);
            }
            overlayDlg->hide();
            overlayDlg.reset();
        }
        if (roiBoxActivated && roiScene) {
            const double empty[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            roiScene->setExportPreviewBox(false, empty);
        }

        QDir().mkpath(QFileInfo(outPng).absolutePath());
        if (!basePm.save(outPng)) {
            error = QStringLiteral("Failed to write window capture '%1'.").arg(outPng);
            return false;
        }
        return true;
    }
    if (action == QStringLiteral("save_scene_png")) {
        const QString outPng = resolvePath(stepObj.value(QStringLiteral("output")).toString());
        const int w = qBound(320, stepObj.value(QStringLiteral("width")).toInt(1280), 4096);
        const int h = qBound(240, stepObj.value(QStringLiteral("height")).toInt(720), 4096);
        const QString reqSid = stepObj.value(QStringLiteral("scene_id")).toString();
        if (!reqSid.isEmpty() && model_.findScene(reqSid)) {
            onOpenSceneTab(reqSid);
        } else if (!model_.scenes.isEmpty()) {
            onOpenSceneTab(model_.scenes.first().id);
        }
        QCoreApplication::processEvents();
        QEventLoop waitScene;
        QTimer::singleShot(250, &waitScene, &QEventLoop::quit);
        waitScene.exec();
        auto* sw = activeSceneWidget();
        if (!sw) {
            error = QStringLiteral("No active 3D scene available for save_scene_png.");
            return false;
        }
        if (!sw->exportScreenshot(outPng, w, h, false, error)) {
            // Fallback to widget grab in offscreen headless mode
            QDir().mkpath(QFileInfo(outPng).absolutePath());
            if (!sw->grab().save(outPng)) return false;
            error.clear();
        }
        return true;
    }
    if (action == QStringLiteral("export_html_report")) {
        const QString outHtml = resolvePath(stepObj.value(QStringLiteral("output")).toString());
        onEvaluateAllReports();
        QVector<ReportImageItem> imgs;
        for (const auto& ps : model_.plots) {
            if (auto* pw = plotWidgets_.value(ps.id, nullptr)) {
                bool hasPts = false;
                for (const auto& s : pw->series()) if (!s.points.isEmpty()) { hasPts = true; break; }
                if (!hasPts) continue;
                const QString tmp = QDir(workspaceDir_).filePath(ps.id + QStringLiteral("_macro.png"));
                if (pw->exportPng(tmp, 1100, 560)) {
                    QImage im(tmp);
                    if (!im.isNull()) imgs.append({ps.name, plotKindName(ps.kind), im});
                    QFile::remove(tmp);
                }
            }
        }
        return EngineeringReportExporter::exportHtml(
            outHtml, model_, imgs, hasLatestTelemetry_ ? &latestTelemetry_ : nullptr, currentProjectPath_, error);
    }
    error = QStringLiteral("Unknown macro action '%1'.").arg(action);
    return false;
}

} // namespace coollbm::gui
