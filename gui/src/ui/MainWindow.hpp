#pragma once

#include "app/Preferences.hpp"
#include "app/TransientNotification.hpp"
#include "model/ResultCatalog.hpp"
#include "model/SimulationModel.hpp"
#include "runner/PluginEcosystem.hpp"
#include "runner/SolverController.hpp"
#include "runner/UpdateManager.hpp"
#include "ui/FramelessWindowChrome.hpp"
#include "ui/PropertyInspectorWidget.hpp"
#include "ui/RunStatusBar.hpp"
#include "ui/SimulationTreeWidget.hpp"
#include "ui/WorkflowToolbar.hpp"
#include "viz/PlotWidget.hpp"
#include "viz/SpreadsheetWidget.hpp"
#include "viz/VtkSceneWidget.hpp"

#include <QFile>
#include <QHash>
#include <QLockFile>
#include <QMainWindow>
#include <QPlainTextEdit>
#include <QSplitter>
#include <QTabWidget>
#include <QTimer>
#include <QUndoStack>

#include <memory>

namespace coollbm::gui {

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(const AppPreferences& prefs, QWidget* parent = nullptr);
    ~MainWindow() override;

    bool openPath(const QString& path);
    int runSelfTest(const QString& screenshotDumpPath = QString());
    bool exportProjectPreviewImages(const QString& outputDir);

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
    void onExportHpcBundle();
    void onOpenResultsDirectory();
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
    void onPauseResumeSimulation();
    void onSnapshotSimulation();
    void onStopSimulation();
    void onRunParametricBatch();

    void onAddGeometry(const QString& kind);
    void onRemoveGeometry(int index);
    void onAddDerivedPart(const QString& kindName);
    void onRemoveDerivedPart(const QString& partId);
    void onAddProbe(bool isLine);
    void onRemoveProbe(int index);

    void onNewScene(const QString& kind);
    void onDeleteScene(const QString& sceneId);
    void onOpenSceneTab(const QString& sceneId);
    void onAddDisplayer(const QString& sceneId, const QString& kindName);
    void onRemoveDisplayer(const QString& sceneId, const QString& displayerId);
    void onToggleDisplayerVisibility(const QString& sceneId, const QString& displayerId, bool visible);

    void onNewPlot(const QString& kindName);
    void onDeletePlot(const QString& plotId);
    void onOpenPlotTab(const QString& plotId);
    void onOpenToolTab(const QString& toolKey);
    void onWorkspaceTabCloseRequested(int index);

    void onCaptureCameraPreset(const QString& name);
    void onApplyCameraPreset(int index);
    void onDeleteCameraPreset(int index);
    void onImportColorMap();
    void onScreenshot();
    void onExportAnimation();

    void onFrameIndexSelected(int index);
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
    void broadcastDatasetsToScenes();
    void appendConsole(const QString& line, bool isError = false);
    void printWelcomeBanner();
    void setDirty(bool dirty);
    void updateWindowTitleBadge();
    void ensureWorkspaceDir();
    bool confirmDiscardChanges();
    void saveLayoutSettings() const;
    void restoreLayoutSettings();
    void updateActivePanelHighlight(QWidget* focusedWidget);

    AppPreferences prefs_;
    SimulationModel model_;
    ResultCatalog resultCatalog_;
    QVector<ResultEntry> activeFieldFrames_;
    int currentFrameIndex_ = -1;
    QString currentProjectPath_;
    QString workspaceDir_;
    std::unique_ptr<QLockFile> projectLock_;
    bool dirty_ = false;
    bool usingFramelessChrome_ = true;

    QUndoStack* undoStack_ = nullptr;
    SolverController* solverController_ = nullptr;
    PluginEcosystem* pluginEcosystem_ = nullptr;
    UpdateManager* updateManager_ = nullptr;
    TransientNotification* toast_ = nullptr;

    // Shared dataset holder & hidden background loader (zero duplicate RAM across scenes)
    VtkSceneWidget* dataLoader_ = nullptr;
    vtkSmartPointer<vtkDataSet> sharedFieldDataset_;
    vtkSmartPointer<vtkDataSet> sharedParticleDataset_;
    QString sharedFieldPath_;
    QString sharedParticlePath_;
    QVector<LoadedFieldInfo> availableFields_;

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
    QTabWidget* workspaceTabs_ = nullptr;

    // Dynamic open tabs
    QHash<QString, VtkSceneWidget*> openSceneWidgets_;
    QHash<QString, PlotWidget*> plotWidgets_; // persistent monitor plots + custom plots
    SpreadsheetWidget* tableWidget_ = nullptr;
    QWidget* rawTomlTab_ = nullptr;
    QPlainTextEdit* rawTomlEditor_ = nullptr;
    QPlainTextEdit* consoleOutput_ = nullptr;

    QTimer* animTimer_ = nullptr;
};

} // namespace coollbm::gui
