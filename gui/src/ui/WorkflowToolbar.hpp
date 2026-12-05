#pragma once

#include "app/ThemeManager.hpp"

#include <QComboBox>
#include <QMenu>
#include <QToolButton>
#include <QWidget>

#include <cstdint>

namespace coollbm::gui {

// Single-row StreamCenter+-style industrial workflow bar with 3-dot separators
// and hairline technical CAD glyphs (zero forced slice/post-processing clutter).
class WorkflowToolbar : public QWidget {
    Q_OBJECT

public:
    explicit WorkflowToolbar(QWidget* parent = nullptr);

    void applyTheme(ThemeMode mode);
    void setSolverRunning(bool running, bool paused);
    void setCheckpointInfo(bool hasCheckpoint, std::uint64_t step);
    void setUndoRedoState(bool canUndo, bool canRedo);
    void setFrameList(const QStringList& labels, int currentIndex);
    void setFieldLevels(const QVector<int>& levels, int activeLevelFilter);
    void setAnimationPlaying(bool playing);
    void setLeftPanelCollapsed(bool collapsed);
    void setConsoleVisible(bool visible);
    void setViewToggleState(bool parallelProjection, bool orientationAxes, bool coordinateGrid);

signals:
    void newProjectRequested();
    void openProjectRequested();
    void saveProjectRequested();
    void undoRequested();
    void redoRequested();

    void validateRequested();
    void runRequested();
    void pauseResumeRequested();
    void pullFieldRequested();
    void snapshotRequested();
    void stopRequested();
    void restartFromZeroRequested();
    void clearSolutionRequested();

    void firstFrameRequested();
    void prevFrameRequested();
    void playToggleRequested();
    void nextFrameRequested();
    void lastFrameRequested();
    void frameIndexSelected(int index);
    void fieldLevelSelected(int levelFilter);

    void screenshotRequested();
    void exportAnimationRequested();
    void cameraViewRequested(const QString& viewKey);
    void resetCameraRequested();
    void parallelProjectionToggled(bool enabled);
    void orientationAxesToggled(bool enabled);
    void coordinateGridToggled(bool enabled);
    void newSceneRequested(const QString& kind); // "Geometry", "Scalar", "Vector", "Empty"
    void toggleLeftPaneRequested();
    void toggleConsoleRequested();

private:
    QToolButton* makeBtn(const QString& tip, bool checkable = false);

    QToolButton* btnNew_ = nullptr;
    QToolButton* btnOpen_ = nullptr;
    QToolButton* btnSave_ = nullptr;
    QToolButton* btnUndo_ = nullptr;
    QToolButton* btnRedo_ = nullptr;

    QToolButton* btnValidate_ = nullptr;
    QToolButton* btnRun_ = nullptr;
    QToolButton* btnPause_ = nullptr;
    QToolButton* btnSnapshot_ = nullptr;
    QToolButton* btnStop_ = nullptr;
    QToolButton* btnRestart_ = nullptr;
    QToolButton* btnClear_ = nullptr;

    QToolButton* btnFirst_ = nullptr;
    QToolButton* btnPrev_ = nullptr;
    QToolButton* btnPlay_ = nullptr;
    QToolButton* btnNext_ = nullptr;
    QToolButton* btnLast_ = nullptr;
    QComboBox* frameCombo_ = nullptr;
    QComboBox* levelCombo_ = nullptr;

    QToolButton* btnScreenshot_ = nullptr;
    QToolButton* btnVideo_ = nullptr;
    QToolButton* btnCamera_ = nullptr;
    QToolButton* btnNewScene_ = nullptr;
    QAction* actParallelProj_ = nullptr;
    QAction* actOrientAxes_ = nullptr;
    QAction* actCoordGrid_ = nullptr;

    QToolButton* btnToggleLeft_ = nullptr;
    QToolButton* btnToggleConsole_ = nullptr;

    bool paused_ = false;
    bool running_ = false;
    bool hasCheckpoint_ = false;
    std::uint64_t checkpointStep_ = 0u;
    bool playing_ = false;
    ThemeMode themeMode_ = ThemeMode::Siemens;
};

} // namespace coollbm::gui
