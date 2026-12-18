#pragma once

#include "app/Preferences.hpp"
#include "app/TransientNotification.hpp"
#include "model/ResultCatalog.hpp"
#include "model/SimulationModel.hpp"
#include "runner/InSituSyncWorker.hpp"
#include "runner/PluginEcosystem.hpp"
#include "runner/SolverController.hpp"
#include "runner/UpdateManager.hpp"
#include "ui/DesignManagerWidget.hpp"
#include "ui/FramelessWindowChrome.hpp"
#include "ui/PropertyInspectorWidget.hpp"
#include "ui/RunStatusBar.hpp"
#include "ui/SimulationTreeWidget.hpp"
#include "ui/WorkflowToolbar.hpp"
#include "viz/PlotWidget.hpp"
#include "viz/SpreadsheetWidget.hpp"
#include "viz/VtkSceneWidget.hpp"

#include <QComboBox>
#include <QElapsedTimer>
#include <QFile>
#include <QFutureWatcher>
#include <QHash>
#include <QJsonObject>
#include <QLockFile>
#include <QMainWindow>
#include <QPlainTextEdit>
#include <QPointer>
#include <QSplitter>
#include <QTabWidget>
#include <QTimer>
#include <QUndoStack>

#include <functional>
#include <memory>

namespace coollbm::gui {

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(const AppPreferences& prefs, QWidget* parent = nullptr);
    ~MainWindow() override;

    void setHeadlessMode(bool enabled) { headlessMode_ = enabled; }
    bool openPath(const QString& path);
    int runSelfTest(const QString& screenshotDumpPath = QString());
    bool exportProjectPreviewImages(const QString& outputDir);
    bool executeMacroStep(const QString& action,
                          const QJsonObject& stepObj,
                          const std::function<QString(const QString&)>& resolvePath,
                          QString& error);

protected:
    void closeEvent(QCloseEvent* event) override;
    void changeEvent(QEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;
#ifdef Q_OS_WIN
    bool nativeEvent(const QByteArray& eventType, void* message, qintptr* result) override;
#endif

private slots:
    void onNewProject();
    void onOpenProject();
    void onImportDeck();
    void onSaveProject();
    void onSaveProjectAs();
    void onExportDeck();
    void onExportFlowField();
    void onExportHpcBundle();
    void onExportHtmlReport();
    void onRunWorkflowMacro();
    void onToggleLiveSceneUpdates(bool enabled);
    void onOpenResultsDirectory();
    void onAttachRunningDirectory();
    void onDetachRunningDirectory();
    void onPreviewGrid();
    void onCompareSolutions();
    void onToggleSplitCompare(bool enabled);
    void onToggleLinkCameras(bool enabled);
    void onTogglePointProbeMode(bool enabled);
    void onOpenSpectralAnalysis(PlotWidget* sourcePlot = nullptr);
    void onAddReport(const QString& kindName);
    void onEvaluateReport(const QString& reportId);
    void onEvaluateAllReports();
    void onRemoveReport(const QString& reportId);
    void onAddFieldFunction();
    void onEditFieldFunction(const QString& fnId);
    void onRemoveFieldFunction(const QString& fnId);
    void onTreeNodeRenamed(const QString& nodeKey, const QString& newName);
    void onPreferences();
    void onCheckUpdates();
    void onAbout();

    void onModelEdited(const SimulationModel& updated,
                       const QString& undoDescription,
                       bool rebuildScenes);
    void onNodeSelected(const QString& nodeKey);
    void onNodeActivated(const QString& nodeKey);
    void onSelectModels();
    void onApplyRawToml();
    void onRevertRawToml();

    void onValidateSimulation();
    void onRunSimulation();
    void onRestartFromZero();
    void onPauseResumeSimulation();
    void onPullLiveField();
    void onSnapshotSimulation();
    void onSaveCheckpointNow();
    void onStopSimulation();
    void onClearSolution();
    void onRunParametricBatch();

    void onAddGeometry(const QString& kind);
    void onRemoveGeometry(int index);
    void onAddNestingBox();
    void onFitNestingBoxToGeometry(int geomIndex);
    void onMoveNestingBox(int index, int delta);
    void onRemoveNestingBox(int index);
    void onNestingBoxGizmoToggled(int index, bool enabled);
    void onAddDerivedPart(const QString& kindName);
    void onRemoveDerivedPart(const QString& partId);
    void onAddProbe(bool isLine);
    void onRemoveProbe(int index);
    void onAddAcousticMicrophone(const QString& kind);
    void onRemoveAcousticMicrophone(int index);
    void onAddAcousticObserver(const QString& kind);
    void onRemoveAcousticObserver(int index);

    void onNewScene(const QString& kind);
    void onDeleteScene(const QString& sceneId);
    void onOpenSceneTab(const QString& sceneId);
    void onAddDisplayer(const QString& sceneId, const QString& kindName);
    void onRemoveDisplayer(const QString& sceneId, const QString& displayerId);
    void onDuplicateDisplayer(const QString& sceneId, const QString& displayerId);
    void onSelectDisplayerParts(const QString& sceneId, const QString& displayerId);
    void onToggleDisplayerVisibility(const QString& sceneId, const QString& displayerId, bool visible);
    void onSceneDisplayOptionsChanged(const QString& sceneId, bool orientationAxes, bool coordinateGrid);

    void onNewPlot(const QString& kindName);
    void onDeletePlot(const QString& plotId);
    void onOpenPlotTab(const QString& plotId);
    void onOpenToolTab(const QString& toolKey);
    void onWorkspaceTabCloseRequested(int index);

    void onCaptureCameraPreset(const QString& name);
    void onApplyCameraPreset(int index);
    void onDeleteCameraPreset(int index);
    void onImportColorMap();
    void onEditColorMaps(const QString& preferredName = QString());
    void onEditDisplayerLegend(const QString& sceneId, const QString& displayerId);
    void onDisplayerLegendChanged(const QString& sceneId,
                                  const QString& displayerId,
                                  const LegendOptions& updatedLegend);
    void onApplyPercentileRange(const QString& sceneId,
                                const QString& displayerId,
                                double lowPct,
                                double highPct);
    void onScreenshot();
    void onExportAnimation();

    void onFrameIndexSelected(int index);
    void onFieldLevelSelected(int levelFilter);
    void onPlayFramesToggled();
    void onAnimationTimerTick();

private:
    void setupMenus();
    void setupWorkspaceLayout();
    void wireSignals();
    void applyThemeAndDensity(ThemeMode mode, FontDensity density);
    void refreshAllViews(bool rebuildScenes, const QString& preserveNodeKey = QString());
    void renderAllOpenScenes();
    void closeAllSceneTabs();
    VtkSceneWidget* activeSceneWidget() const;
    QString activeSceneId() const;
    PlotWidget* ensurePlotWidget(const PlotSpec& spec);
    void syncRawTomlView();
    void loadResultsFromDir(const QString& dirPath, bool jumpToLatest = true);
    void loadMonitorCsvHistory(const QString& csvPath);
    void clearWorkspaceSolutionData(bool clearFields, bool clearCheckpoints, bool clearMonitors, bool clearConsole);
    void refreshCheckpointBadge();
    void syncLiveModeActions();
    void broadcastDatasetsToScenes();
    void refreshXYProfilePlots();
    void refreshComparePaneCombos();
    void renderCompareScene();
    void feedTelemetrySample(const LiveTelemetry& t);
    void appendConsole(const QString& line, bool isError = false);
    void printWelcomeBanner();
    void setDirty(bool dirty);
    void updateWindowTitleBadge();
    void ensureWorkspaceDir();
    void resetSessionWorkspace(bool rotateWorkspaceDir);
    void syncProjectVisualizationAssets();
    void syncForcePlotModesAndHistory(const QHash<QString, bool>& prevForceModes);
    bool saveProjectToPath(const QString& targetPath, QString& errOut);
    void propagateFieldFunctionRename(SimulationModel& target, const QString& oldName, const QString& newName);
    QStringList knownDatasetFieldNames() const;
    void showWarningOrLog(const QString& title, const QString& message);
    void showInfoOrLog(const QString& title, const QString& message);
    void drainAsyncWatchers();
    bool confirmDiscardChanges();
    void saveLayoutSettings() const;
    void restoreLayoutSettings();
    void updateActivePanelHighlight(QWidget* focusedWidget);
    void syncToolbarViewToggles();

    struct PreviewGridJobResult {
        bool ok = false;
        QString vtkPath;
        QString err;
    };
    struct CompareDiffJobResult {
        vtkSmartPointer<vtkDataSet> ds;
        QString err;
    };

    AppPreferences prefs_;
    SimulationModel model_;
    ResultCatalog resultCatalog_;
    QVector<ResultEntry> activeFieldFrames_;
    int activeFieldLevelFilter_ = -2;
    int currentFrameIndex_ = -1;
    int activeNestingBoxGizmoIndex_ = -1;
    QString currentProjectPath_;
    QString workspaceDir_;
    std::unique_ptr<QLockFile> projectLock_;
    bool dirty_ = false;
    bool usingFramelessChrome_ = true;
    bool headlessMode_ = false;
    QPointer<QFutureWatcher<PreviewGridJobResult>> previewGridWatcher_;
    QPointer<QFutureWatcher<CompareDiffJobResult>> compareWatcher_;

    QUndoStack* undoStack_ = nullptr;
    SolverController* solverController_ = nullptr;
    InSituSyncController* inSituSync_ = nullptr;
    PluginEcosystem* pluginEcosystem_ = nullptr;
    UpdateManager* updateManager_ = nullptr;
    TransientNotification* toast_ = nullptr;

    // Shared dataset holder & hidden background loader (zero duplicate RAM across scenes)
    VtkSceneWidget* dataLoader_ = nullptr;
    vtkSmartPointer<vtkDataSet> sharedFieldDataset_;
    vtkSmartPointer<vtkDataSet> sharedTimeAverageDataset_;
    vtkSmartPointer<vtkDataSet> sharedParticleDataset_;
    QString sharedFieldPath_;
    QString sharedParticlePath_;
    QVector<LoadedFieldInfo> availableFields_;
    bool hasLatestTelemetry_ = false;
    LiveTelemetry latestTelemetry_;

    // Chrome & menus
    FramelessTitleBar* titleBar_ = nullptr;
    WorkflowToolbar* toolbar_ = nullptr;
    LeftRunStatusWidget* leftRunStatus_ = nullptr;
    RunStatusBar* statusBar_ = nullptr;
    QMenu* fileMenu_ = nullptr;
    QMenu* recentMenu_ = nullptr;
    QMenu* editMenu_ = nullptr;
    QMenu* simMenu_ = nullptr;
    QMenu* sceneMenu_ = nullptr;
    QMenu* toolsMenu_ = nullptr;
    QMenu* viewMenu_ = nullptr;
    QMenu* helpMenu_ = nullptr;
    QAction* actLiveSceneUpdates_ = nullptr;
    QAction* actSyncFrontendPull_ = nullptr;
    QAction* actSyncManualPull_ = nullptr;
    QAction* actSyncBackendStream_ = nullptr;
    QAction* actSplitCompare_ = nullptr;
    QAction* actLinkCameras_ = nullptr;
    QAction* actPointProbeMode_ = nullptr;
    QAction* actDetachDirectory_ = nullptr;
    bool linkSceneCameras_ = true;
    bool liveFieldLoadInFlight_ = false;
    bool resumingRun_ = false;
    quint64 lastLiveFieldStep_ = 0u;
    CheckpointInfo latestCheckpoint_;
    QElapsedTimer monitorInspectorRefreshTimer_;

    // Panels
    QSplitter* mainHorizontalSplitter_ = nullptr;
    QWidget* leftColumnWidget_ = nullptr;
    QSplitter* leftVerticalSplitter_ = nullptr;
    QSplitter* rightVerticalSplitter_ = nullptr;
    QWidget* treePanelFrame_ = nullptr;
    QWidget* inspectorPanelFrame_ = nullptr;
    QWidget* workspacePanelFrame_ = nullptr;
    QWidget* consolePanelFrame_ = nullptr;

    SimulationTreeWidget* simTree_ = nullptr;
    PropertyInspectorWidget* inspector_ = nullptr;
    QSplitter* workspaceCompareSplitter_ = nullptr;
    QTabWidget* workspaceTabs_ = nullptr;
    QWidget* comparePane_ = nullptr;
    QComboBox* compareSceneCombo_ = nullptr;
    QComboBox* compareFrameCombo_ = nullptr;
    VtkSceneWidget* compareSceneWidget_ = nullptr;

    // Dynamic open tabs
    QHash<QString, VtkSceneWidget*> openSceneWidgets_;
    QHash<QString, PlotWidget*> plotWidgets_; // persistent monitor plots + custom plots
    SpreadsheetWidget* tableWidget_ = nullptr;
    DesignManagerWidget* designManagerWidget_ = nullptr;
    QWidget* rawTomlTab_ = nullptr;
    QPlainTextEdit* rawTomlEditor_ = nullptr;
    QPlainTextEdit* consoleOutput_ = nullptr;

    QTimer* animTimer_ = nullptr;
};

} // namespace coollbm::gui
