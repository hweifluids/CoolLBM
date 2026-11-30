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
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QHBoxLayout>
#include <QKeySequence>
#include <QLabel>
#include <QMenuBar>
#include <QMessageBox>
#include <QPixmap>
#include <QPushButton>
#include <QSettings>
#include <QStandardPaths>
#include <QToolButton>
#include <QUuid>
#include <QVBoxLayout>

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
    fileMenu_->addAction(QStringLiteral("New Simulation..."), QKeySequence::New, this, &MainWindow::onNewProject);
    fileMenu_->addAction(QStringLiteral("Open Simulation / Deck..."), QKeySequence::Open, this, &MainWindow::onOpenProject);
    fileMenu_->addAction(QStringLiteral("Import .coollbm Deck..."), this, &MainWindow::onImportDeck);
    fileMenu_->addAction(QStringLiteral("Open Results Folder..."), this, &MainWindow::onOpenResultsDirectory);
    recentMenu_ = fileMenu_->addMenu(QStringLiteral("Recent Simulations"));
    for (const QString& r : prefs_.recentFiles) {
        recentMenu_->addAction(r, this, [this, r]() { openPath(r); });
    }
    fileMenu_->addSeparator();
    fileMenu_->addAction(QStringLiteral("Save (.clbm)"), QKeySequence::Save, this, &MainWindow::onSaveProject);
    fileMenu_->addAction(QStringLiteral("Save As..."), QKeySequence::SaveAs, this, &MainWindow::onSaveProjectAs);
    fileMenu_->addAction(QStringLiteral("Export .coollbm Deck..."), this, &MainWindow::onExportDeck);
    fileMenu_->addAction(QStringLiteral("Export HPC Cluster Bundle..."), this, &MainWindow::onExportHpcBundle);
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
    simMenu_->addAction(QStringLiteral("Validate Setup"), QKeySequence(Qt::Key_F7), this, &MainWindow::onValidateSimulation);
    simMenu_->addAction(QStringLiteral("Run"), QKeySequence(Qt::Key_F5), this, &MainWindow::onRunSimulation);
    simMenu_->addAction(QStringLiteral("Pause / Resume"), QKeySequence(Qt::Key_F6), this, &MainWindow::onPauseResumeSimulation);
    simMenu_->addAction(QStringLiteral("Write Live Snapshot"), QKeySequence(Qt::Key_F8), this, &MainWindow::onSnapshotSimulation);
    simMenu_->addAction(QStringLiteral("Stop & Save"), QKeySequence(Qt::SHIFT | Qt::Key_F5), this, &MainWindow::onStopSimulation);
    simMenu_->addSeparator();
    simMenu_->addAction(QStringLiteral("Run Parametric Study"), this, &MainWindow::onRunParametricBatch);

    sceneMenu_ = new QMenu(QStringLiteral("Scene"), this);
    auto* newSceneSub = sceneMenu_->addMenu(QStringLiteral("New Scene"));
    newSceneSub->addAction(QStringLiteral("Geometry"), this, [this]() { onNewScene(QStringLiteral("Geometry")); });
    newSceneSub->addAction(QStringLiteral("Scalar"), this, [this]() { onNewScene(QStringLiteral("Scalar")); });
    newSceneSub->addAction(QStringLiteral("Vector"), this, [this]() { onNewScene(QStringLiteral("Vector")); });
    newSceneSub->addAction(QStringLiteral("Empty"), this, [this]() { onNewScene(QStringLiteral("Empty")); });
    sceneMenu_->addSeparator();
    sceneMenu_->addAction(QStringLiteral("Reset Camera"), QKeySequence(Qt::Key_R), this, [this]() {
        if (auto* s = activeSceneWidget()) s->resetCamera();
    });
    auto* stdViewSub = sceneMenu_->addMenu(QStringLiteral("Standard Views"));
    for (const QString& v : {QStringLiteral("Iso"), QStringLiteral("+X"), QStringLiteral("-X"),
                             QStringLiteral("+Y"), QStringLiteral("-Y"), QStringLiteral("+Z"), QStringLiteral("-Z")}) {
        stdViewSub->addAction(QStringLiteral("View %1").arg(v), this, [this, v]() {
            if (auto* s = activeSceneWidget()) s->setStandardView(v);
        });
    }
    sceneMenu_->addSeparator();
    sceneMenu_->addAction(QStringLiteral("Save Hardcopy (PNG)..."), this, &MainWindow::onScreenshot);
    sceneMenu_->addAction(QStringLiteral("Export Animation (PNG / MP4 / GIF)..."), this, &MainWindow::onExportAnimation);
    sceneMenu_->addAction(QStringLiteral("Import ParaView ColorMaps.json..."), this, &MainWindow::onImportColorMap);

    toolsMenu_ = new QMenu(QStringLiteral("Tools"), this);
    toolsMenu_->addAction(QStringLiteral("Data Tables (CSV)"), this, [this]() { onOpenToolTab(QStringLiteral("tools.tables")); });
    toolsMenu_->addAction(QStringLiteral("Deck Source (.coollbm)"), this, [this]() { onOpenToolTab(QStringLiteral("tools.toml")); });
    toolsMenu_->addSeparator();
    toolsMenu_->addAction(QStringLiteral("Scan StreamCenter+ & Solver Plugins"), this, [this]() {
        pluginEcosystem_->discoverAsync(prefs_.pluginSearchPaths);
        toast_->showMessage(QStringLiteral("Scanning plugin directories..."));
    });
    toolsMenu_->addAction(QStringLiteral("Plugins & StreamCenter+"), this, [this]() {
        simTree_->selectNodeByKey(QStringLiteral("tools.plugins"));
    });
    toolsMenu_->addAction(QStringLiteral("Export HPC Cluster Bundle..."), this, &MainWindow::onExportHpcBundle);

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
    viewMenu_->addAction(QStringLiteral("Toggle Simulation Tree & Properties"), this, [this]() {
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

    workspaceTabs_ = new QTabWidget(rightVerticalSplitter_);
    workspaceTabs_->setObjectName(QStringLiteral("visualization_tabs"));
    workspaceTabs_->setDocumentMode(true);
    workspaceTabs_->setTabsClosable(true);
    workspaceTabs_->setMovable(true);

    // Persistent background tool widgets (opened on demand into workspaceTabs_)
    tableWidget_ = new SpreadsheetWidget(this);
    tableWidget_->hide();

    rawTomlTab_ = new QWidget(this);
    rawTomlTab_->hide();
    {
        auto* tomlLay = new QVBoxLayout(rawTomlTab_);
        tomlLay->setContentsMargins(6, 6, 6, 6);
        tomlLay->setSpacing(6);
        auto* tomlBar = new QHBoxLayout();
        auto* tomlInfo = new QLabel(QStringLiteral("Canonical .coollbm Deck Source (synchronized with Simulation Tree)"), rawTomlTab_);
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

    workspacePanelFrame_ = wrapPanelFrame(QStringLiteral("vtk_card"), workspaceTabs_, rightVerticalSplitter_);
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
    connect(toolbar_, &WorkflowToolbar::snapshotRequested, this, &MainWindow::onSnapshotSimulation);
    connect(toolbar_, &WorkflowToolbar::stopRequested, this, &MainWindow::onStopSimulation);
    connect(toolbar_, &WorkflowToolbar::firstFrameRequested, this, [this]() { onFrameIndexSelected(0); });
    connect(toolbar_, &WorkflowToolbar::prevFrameRequested, this, [this]() { onFrameIndexSelected(qMax(0, currentFrameIndex_ - 1)); });
    connect(toolbar_, &WorkflowToolbar::playToggleRequested, this, &MainWindow::onPlayFramesToggled);
    connect(toolbar_, &WorkflowToolbar::nextFrameRequested, this, [this]() { onFrameIndexSelected(qMin(activeFieldFrames_.size() - 1, currentFrameIndex_ + 1)); });
    connect(toolbar_, &WorkflowToolbar::lastFrameRequested, this, [this]() { onFrameIndexSelected(activeFieldFrames_.size() - 1); });
    connect(toolbar_, &WorkflowToolbar::frameIndexSelected, this, &MainWindow::onFrameIndexSelected);
    connect(toolbar_, &WorkflowToolbar::screenshotRequested, this, &MainWindow::onScreenshot);
    connect(toolbar_, &WorkflowToolbar::exportAnimationRequested, this, &MainWindow::onExportAnimation);
    connect(toolbar_, &WorkflowToolbar::cameraViewRequested, this, [this](const QString& v) {
        if (auto* s = activeSceneWidget()) s->setStandardView(v);
    });
    connect(toolbar_, &WorkflowToolbar::resetCameraRequested, this, [this]() {
        if (auto* s = activeSceneWidget()) s->resetCamera();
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

    // Dynamic tab close
    connect(workspaceTabs_, &QTabWidget::tabCloseRequested, this, &MainWindow::onWorkspaceTabCloseRequested);

    // Simulation Tree signals
    connect(simTree_, &SimulationTreeWidget::nodeSelected, this, &MainWindow::onNodeSelected);
    connect(simTree_, &SimulationTreeWidget::nodeActivated, this, &MainWindow::onNodeActivated);
    connect(simTree_, &SimulationTreeWidget::selectModelsRequested, this, &MainWindow::onSelectModels);
    connect(simTree_, &SimulationTreeWidget::addGeometryRequested, this, &MainWindow::onAddGeometry);
    connect(simTree_, &SimulationTreeWidget::removeGeometryRequested, this, &MainWindow::onRemoveGeometry);
    connect(simTree_, &SimulationTreeWidget::addDerivedPartRequested, this, &MainWindow::onAddDerivedPart);
    connect(simTree_, &SimulationTreeWidget::removeDerivedPartRequested, this, &MainWindow::onRemoveDerivedPart);
    connect(simTree_, &SimulationTreeWidget::addProbeRequested, this, &MainWindow::onAddProbe);
    connect(simTree_, &SimulationTreeWidget::removeProbeRequested, this, &MainWindow::onRemoveProbe);
    connect(simTree_, &SimulationTreeWidget::newSceneRequested, this, &MainWindow::onNewScene);
    connect(simTree_, &SimulationTreeWidget::deleteSceneRequested, this, &MainWindow::onDeleteScene);
    connect(simTree_, &SimulationTreeWidget::openSceneRequested, this, &MainWindow::onOpenSceneTab);
    connect(simTree_, &SimulationTreeWidget::addDisplayerRequested, this, &MainWindow::onAddDisplayer);
    connect(simTree_, &SimulationTreeWidget::removeDisplayerRequested, this, &MainWindow::onRemoveDisplayer);
    connect(simTree_, &SimulationTreeWidget::toggleDisplayerVisibilityRequested, this, &MainWindow::onToggleDisplayerVisibility);
    connect(simTree_, &SimulationTreeWidget::newPlotRequested, this, &MainWindow::onNewPlot);
    connect(simTree_, &SimulationTreeWidget::deletePlotRequested, this, &MainWindow::onDeletePlot);
    connect(simTree_, &SimulationTreeWidget::openPlotRequested, this, &MainWindow::onOpenPlotTab);

    // Property Inspector signals
    connect(inspector_, &PropertyInspectorWidget::modelEdited, this, &MainWindow::onModelEdited);
    connect(inspector_, &PropertyInspectorWidget::selectModelsRequested, this, &MainWindow::onSelectModels);
    connect(inspector_, &PropertyInspectorWidget::addGeometryRequested, this, &MainWindow::onAddGeometry);
    connect(inspector_, &PropertyInspectorWidget::removeGeometryRequested, this, &MainWindow::onRemoveGeometry);
    connect(inspector_, &PropertyInspectorWidget::addDerivedPartRequested, this, &MainWindow::onAddDerivedPart);
    connect(inspector_, &PropertyInspectorWidget::removeDerivedPartRequested, this, &MainWindow::onRemoveDerivedPart);
    connect(inspector_, &PropertyInspectorWidget::addProbeRequested, this, &MainWindow::onAddProbe);
    connect(inspector_, &PropertyInspectorWidget::removeProbeRequested, this, &MainWindow::onRemoveProbe);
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

    // Shared background dataset loader signals
    connect(dataLoader_, &VtkSceneWidget::datasetLoaded, this,
            [this](const QString& path, const QVector<LoadedFieldInfo>& fields) {
        sharedFieldDataset_ = dataLoader_->activeDataset();
        sharedFieldPath_ = path;
        availableFields_ = fields;
        inspector_->setContextData(availableFields_, pluginEcosystem_->plugins());
        broadcastDatasetsToScenes();
        renderAllOpenScenes();
        statusBar_->setStatusSummary(QStringLiteral("Loaded %1 (%2 fields)").arg(QFileInfo(path).fileName()).arg(fields.size()));
        appendConsole(QStringLiteral("[Scene] Loaded field %1 (%2 arrays).").arg(QFileInfo(path).fileName()).arg(fields.size()));
    });
    connect(dataLoader_, &VtkSceneWidget::datasetLoadFailed, this, [this](const QString& path, const QString& err) {
        appendConsole(QStringLiteral("[Scene Error] Failed loading %1: %2").arg(path, err), true);
    });
    connect(dataLoader_, &VtkSceneWidget::particlesLoaded, this, [this](const QString& path) {
        sharedParticleDataset_ = dataLoader_->activeParticles();
        sharedParticlePath_ = path;
        broadcastDatasetsToScenes();
        renderAllOpenScenes();
    });

    // SolverController live telemetry & lifecycle
    connect(solverController_, &SolverController::runStarted, this, [this](const QString& label, const QString&) {
        toolbar_->setSolverRunning(true, false);
        leftRunStatus_->resetStages();
        leftRunStatus_->updateStage(QStringLiteral("Preprocess"), QStringLiteral("running"));
        statusBar_->setStatusSummary(QStringLiteral("Running: %1").arg(label));
        for (auto it = plotWidgets_.begin(); it != plotWidgets_.end(); ++it) {
            if (auto* ps = model_.findPlot(it.key())) {
                if (ps->kind != PlotKind::XYProfile) it.value()->clearSeries();
            }
        }
        toast_->showMessage(QStringLiteral("Simulation started: %1").arg(label));
    });
    connect(solverController_, &SolverController::stageChanged, leftRunStatus_, &LeftRunStatusWidget::updateStage);
    connect(solverController_, &SolverController::progressUpdated, leftRunStatus_, &LeftRunStatusWidget::updateProgress);
    connect(solverController_, &SolverController::telemetryReceived, this, [this](const LiveTelemetry& t) {
        leftRunStatus_->updateTelemetry(t);
        for (const auto& ps : model_.plots) {
            auto* pw = ensurePlotWidget(ps);
            if (ps.kind == PlotKind::Residuals) {
                if (t.residualU > 0.0) pw->appendPoint(QStringLiteral("Residual |du|"), static_cast<double>(t.step), t.residualU);
                pw->appendPoint(QStringLiteral("Max |u|"), static_cast<double>(t.step), qMax(1.0e-12, t.maxU));
            } else if (ps.kind == PlotKind::Performance) {
                pw->appendPoint(QStringLiteral("MLUPS"), static_cast<double>(t.step), t.mlups);
                pw->appendPoint(QStringLiteral("Bandwidth (GB/s)"), static_cast<double>(t.step), t.bandwidthGbs);
            } else if (ps.kind == PlotKind::ProbeMonitor) {
                for (const auto& pr : t.probes) {
                    if (ps.sourceProbeName.isEmpty() || pr.name == ps.sourceProbeName) {
                        pw->appendPoint(pr.name, t.timeS, pr.magnitude);
                    }
                }
            }
        }
    });
    connect(solverController_, &SolverController::pauseStateChanged, this, [this](bool paused) {
        toolbar_->setSolverRunning(solverController_->isRunning(), paused);
        leftRunStatus_->updateStage(QStringLiteral("Solve"), paused ? QStringLiteral("paused") : QStringLiteral("running"));
        statusBar_->setStatusSummary(paused ? QStringLiteral("Paused") : QStringLiteral("Running"));
        toast_->showMessage(paused ? QStringLiteral("Simulation paused.") : QStringLiteral("Simulation resumed."));
    });
    connect(solverController_, &SolverController::snapshotReady, this, [this](const QString& stagingResultsDir) {
        loadResultsFromDir(stagingResultsDir, true);
        toast_->showMessage(QStringLiteral("Live snapshot loaded."));
    });
    connect(solverController_, &SolverController::consoleLine, this, &MainWindow::appendConsole);
    connect(solverController_, &SolverController::runFinished, this,
            [this](bool ok, int, const QString& finalDir, const QString& msg) {
        toolbar_->setSolverRunning(false, false);
        leftRunStatus_->setSummaryText(ok ? QStringLiteral("Completed") : QStringLiteral("Failed"));
        statusBar_->setStatusSummary(msg);
        appendConsole(QStringLiteral("[CoolLBM] %1").arg(msg), !ok);
        toast_->showMessage(msg);
        if (ok && !finalDir.isEmpty()) {
            model_.activeResultPath = finalDir;
            loadResultsFromDir(finalDir, true);
        }
    });
    connect(solverController_, &SolverController::batchItemStatusChanged, this,
            [this](const QString& id, const QString& status, const QString& resDir) {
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
        toast_->showMessage(QStringLiteral("Parametric study finished: %1 completed, %2 failed.").arg(okCnt).arg(failCnt));
    });

    // Plugin ecosystem
    connect(pluginEcosystem_, &PluginEcosystem::discoveryFinished, this, [this](const QVector<DiscoveredPlugin>& plugins) {
        inspector_->setContextData(availableFields_, plugins);
        appendConsole(QStringLiteral("[Ecosystem] Discovered %1 compatible plugin(s).").arg(plugins.size()));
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
    for (auto* pw : plotWidgets_) {
        if (pw) pw->applyTheme(mode);
    }
    simTree_->rebuildFromModel(model_, simTree_->selectedNodeKey());
}

void MainWindow::broadcastDatasetsToScenes() {
    for (auto* sw : openSceneWidgets_) {
        if (sw) {
            sw->setSharedDatasets(sharedFieldDataset_, sharedFieldPath_, sharedParticleDataset_, sharedParticlePath_);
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
        existing->setAxisLabels(spec.xAxisTitle, spec.yAxisTitle);
        existing->setLogScaleY(spec.logScaleY);
        const int idx = workspaceTabs_->indexOf(existing);
        if (idx >= 0) workspaceTabs_->setTabText(idx, spec.name);
        return existing;
    }
    auto* pw = new PlotWidget(spec.name, spec.xAxisTitle, spec.yAxisTitle, this);
    pw->setLogScaleY(spec.logScaleY);
    pw->applyTheme(prefs_.themeMode);
    pw->hide();
    plotWidgets_.insert(spec.id, pw);
    return pw;
}

void MainWindow::refreshAllViews(bool rebuildScenes, const QString& preserveNodeKey) {
    const QString keepKey = preserveNodeKey.isEmpty() ? simTree_->selectedNodeKey() : preserveNodeKey;
    simTree_->rebuildFromModel(model_, keepKey);
    inspector_->inspectNode(simTree_->selectedNodeKey(), model_);
    syncRawTomlView();

    // Keep plot widget titles/axes synchronized
    for (const auto& ps : model_.plots) {
        ensurePlotWidget(ps);
    }

    if (rebuildScenes) {
        renderAllOpenScenes();
    }
    updateWindowTitleBadge();
}

void MainWindow::syncRawTomlView() {
    rawTomlEditor_->setPlainText(QString::fromStdString(coollbm::generic::format_coollbm_deck_toml(model_.deck)));
}

void MainWindow::onModelEdited(const SimulationModel& updated,
                               const QString& undoDescription,
                               bool rebuildScenes) {
    const QJsonObject beforeJson = model_.toJson();
    const QJsonObject afterJson = updated.toJson();
    model_ = updated;
    setDirty(true);
    refreshAllViews(rebuildScenes);

    undoStack_->push(new SimulationSnapshotCommand(
        undoDescription,
        beforeJson,
        afterJson,
        [this, rebuildScenes](const QJsonObject& snapshot) {
            SimulationModel restored;
            QString err;
            if (SimulationModel::fromJson(snapshot, restored, err)) {
                model_ = restored;
                setDirty(true);
                refreshAllViews(rebuildScenes);
            }
        }));
}

void MainWindow::onNodeSelected(const QString& nodeKey) {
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
    } else if (nodeKey == QStringLiteral("tools.tables") || nodeKey == QStringLiteral("tools.toml")) {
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
    if (!confirmDiscardChanges()) return;
    CaseTemplateDialog dlg(this);
    if (dlg.exec() != QDialog::Accepted) return;
    model_ = SimulationModel::createTemplate(dlg.selectedTemplate());
    currentProjectPath_.clear();
    undoStack_->clear();
    dataLoader_->clearLoadedResults();
    sharedFieldDataset_ = nullptr;
    sharedParticleDataset_ = nullptr;
    sharedFieldPath_.clear();
    sharedParticlePath_.clear();
    availableFields_.clear();
    activeFieldFrames_.clear();
    currentFrameIndex_ = -1;
    toolbar_->setFrameList({}, -1);

    closeAllSceneTabs();
    // Recreate clean plot widgets for new project
    for (auto* pw : plotWidgets_) {
        if (!pw) continue;
        const int idx = workspaceTabs_->indexOf(pw);
        if (idx >= 0) workspaceTabs_->removeTab(idx);
        pw->deleteLater();
    }
    plotWidgets_.clear();
    for (const auto& ps : model_.plots) ensurePlotWidget(ps);

    setDirty(false);
    if (!model_.scenes.isEmpty()) {
        onOpenSceneTab(model_.scenes.first().id);
    }
    refreshAllViews(true, QStringLiteral("continua.models"));
    toast_->showMessage(QStringLiteral("Created simulation: %1").arg(QString::fromStdString(model_.deck.case_name)));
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
        model_.ensureDefaultScenesAndPlots();
        currentProjectPath_ = path;
        undoStack_->clear();
        setDirty(false);
        prefs_.addRecentFile(path);
        prefs_.save();

        closeAllSceneTabs();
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
        QMessageBox::warning(this, QStringLiteral("Import .coollbm Error"), QString::fromStdString(deckErr));
        return false;
    }
    model_ = SimulationModel{};
    model_.deck = deck;
    model_.ensureDefaultScenesAndPlots();
    currentProjectPath_.clear();
    undoStack_->clear();
    setDirty(true);

    closeAllSceneTabs();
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
    if (!confirmDiscardChanges()) return;
    const QString path = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("Open CoolLBM Simulation or Deck"),
        QString(),
        QStringLiteral("CoolLBM Files (*.clbm *.coollbm);;CoolLBM Simulation (*.clbm);;CoolLBM Deck (*.coollbm)"));
    if (!path.isEmpty()) openPath(path);
}

void MainWindow::onImportDeck() {
    if (!confirmDiscardChanges()) return;
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Import .coollbm Deck"), QString(), QStringLiteral("CoolLBM Deck (*.coollbm *.toml)"));
    if (!path.isEmpty()) openPath(path);
}

void MainWindow::onSaveProject() {
    if (currentProjectPath_.isEmpty()) {
        onSaveProjectAs();
        return;
    }
    // Capture live camera state for any open Scene before archiving.
    for (auto it = openSceneWidgets_.constBegin(); it != openSceneWidgets_.constEnd(); ++it) {
        if (auto* sc = model_.findScene(it.key()); sc && it.value()) {
            sc->currentView = it.value()->captureCameraPreset(sc->name);
            sc->hasSavedView = true;
        }
    }
    QString err;
    if (!ProjectArchive::saveProject(currentProjectPath_, model_, workspaceDir_, err)) {
        QMessageBox::warning(this, QStringLiteral("Save Error"), err);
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
    currentProjectPath_ = path.endsWith(QStringLiteral(".clbm"), Qt::CaseInsensitive) ? path : (path + QStringLiteral(".clbm"));
    onSaveProject();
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
        dataLoader_->loadParticleFileAsync(particles.last().absolutePath);
    }
    const auto probes = resultCatalog_.probeCsvEntries();
    if (!probes.isEmpty()) {
        QString csvErr;
        tableWidget_->loadCsv(probes.first().absolutePath, csvErr);

        // Populate Probe Monitor 2D plot from point probe CSVs (time,point_index,x,y,z,ux,uy,uz)
        PlotWidget* probePlot = nullptr;
        for (const auto& ps : model_.plots) {
            if (ps.kind == PlotKind::ProbeMonitor) {
                probePlot = ensurePlotWidget(ps);
                break;
            }
        }
        if (probePlot) {
            probePlot->clearSeries();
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
                for (const auto& pt : pts) {
                    probePlot->appendPoint(seriesName, pt.first, pt.second);
                }
            }
        }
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
    dataLoader_->loadFieldFileAsync(activeFieldFrames_[currentFrameIndex_].absolutePath);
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
        QMessageBox::warning(this, QStringLiteral("Parametric Study Error"), err);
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

    connect(sw, &VtkSceneWidget::derivedPartPlaneEdited, this,
            [this](const QString& partId, const std::array<double, 3>& o, const std::array<double, 3>& n) {
        SimulationModel next = model_;
        if (auto* p = next.findDerivedPart(partId)) {
            p->planeOrigin = o;
            p->planeNormal = n;
            onModelEdited(next, QStringLiteral("Move Plane Section"), true);
        }
    });
    connect(sw, &VtkSceneWidget::screenshotRequested, this, &MainWindow::onScreenshot);
    connect(sw, &VtkSceneWidget::editAttributesRequested, this, [this](const QString& sid) {
        simTree_->selectNodeByKey(QStringLiteral("scene.attrs:%1").arg(sid));
    });

    openSceneWidgets_.insert(sceneId, sw);
    QString tabLabel = sc->name;
    tabLabel.replace(QStringLiteral("&"), QStringLiteral("&&"));
    const int idx = workspaceTabs_->addTab(sw, tabLabel);
    workspaceTabs_->setCurrentIndex(idx);
    sw->renderScene(*sc, model_);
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
        d.partRefs = {QStringLiteral("boundaries"), QStringLiteral("geometries"), QStringLiteral("nesting"), QStringLiteral("probes")};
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
        p.yAxisTitle = QStringLiteral("Residual |du|");
    } else if (p.kind == PlotKind::Performance) {
        p.xAxisTitle = QStringLiteral("Step");
        p.yAxisTitle = QStringLiteral("MLUPS / GB/s");
    } else if (p.kind == PlotKind::ProbeMonitor) {
        p.xAxisTitle = QStringLiteral("Time (s)");
        p.yAxisTitle = QStringLiteral("|u|");
    } else {
        p.xAxisTitle = QStringLiteral("Position");
        p.yAxisTitle = QStringLiteral("Value");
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
        const int newIdx = workspaceTabs_->addTab(pw, ps->name);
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
            workspaceTabs_->setCurrentIndex(workspaceTabs_->addTab(rawTomlTab_, QStringLiteral("Deck Source (.coollbm)")));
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
    auto* sw = activeSceneWidget();
    if (!sw) {
        QMessageBox::information(this, QStringLiteral("Save Hardcopy"), QStringLiteral("Open a 3D Scene first."));
        return;
    }
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Save Scene Hardcopy"), QStringLiteral("coollbm_scene.png"), QStringLiteral("PNG Image (*.png)"));
    if (path.isEmpty()) return;
    QString err;
    if (!sw->exportScreenshot(path, 1920, 1080, false, err)) {
        QMessageBox::warning(this, QStringLiteral("Hardcopy Error"), err);
        return;
    }
    toast_->showMessage(QStringLiteral("Saved screenshot: %1").arg(QFileInfo(path).fileName()));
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
        "CoolLBM Desktop v%1  |  GPU Lattice Boltzmann CFD Workbench\n"
        "Solver: CUDA / MPI / D3Q19-D3Q27 / FP16C / SurfaceIBM / Vertical Nesting\n"
        "Rendering: VTK 9.3%2  |  Zero-Python Native C++20")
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
        CaseTemplateKind::BluffBodyAerodynamics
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

    // Export Probe Monitors 2D plot PNG + desktop tab screenshot
    for (const auto& ps : model_.plots) {
        if (ps.kind == PlotKind::ProbeMonitor) {
            onOpenPlotTab(ps.id);
            QCoreApplication::processEvents();
            if (auto* pw = plotWidgets_.value(ps.id, nullptr)) {
                pw->exportPng(QDir(outputDir).filePath(QStringLiteral("plot_probes.png")), 1400, 760);
            }
            grab().save(QDir(outputDir).filePath(QStringLiteral("desktop_probes.png")));
            break;
        }
    }
    setDirty(false);
    return true;
}

} // namespace coollbm::gui
