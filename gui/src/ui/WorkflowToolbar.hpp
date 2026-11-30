#pragma once

#include "app/ThemeManager.hpp"

#include <QComboBox>
#include <QMenu>
#include <QToolButton>
#include <QWidget>

namespace coollbm::gui {

// Single-row StreamCenter+-style industrial workflow bar with 3-dot separators
// and hairline technical CAD glyphs (zero forced slice/post-processing clutter).
class WorkflowToolbar : public QWidget {
    Q_OBJECT

public:
    explicit WorkflowToolbar(QWidget* parent = nullptr);

    void applyTheme(ThemeMode mode);
    void setSolverRunning(bool running, bool paused);
    void setUndoRedoState(bool canUndo, bool canRedo);
    void setFrameList(const QStringList& labels, int currentIndex);
    void setAnimationPlaying(bool playing);
    void setLeftPanelCollapsed(bool collapsed);
    void setConsoleVisible(bool visible);

signals:
    void newProjectRequested();
    void openProjectRequested();
    void saveProjectRequested();
    void undoRequested();
    void redoRequested();

    void validateRequested();
    void runRequested();
    void pauseResumeRequested();
    void snapshotRequested();
    void stopRequested();

    void firstFrameRequested();
    void prevFrameRequested();
    void playToggleRequested();
    void nextFrameRequested();
    void lastFrameRequested();
    void frameIndexSelected(int index);

    void screenshotRequested();
    void exportAnimationRequested();
    void cameraViewRequested(const QString& viewKey);
    void resetCameraRequested();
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

    QToolButton* btnFirst_ = nullptr;
    QToolButton* btnPrev_ = nullptr;
    QToolButton* btnPlay_ = nullptr;
    QToolButton* btnNext_ = nullptr;
    QToolButton* btnLast_ = nullptr;
    QComboBox* frameCombo_ = nullptr;

    QToolButton* btnScreenshot_ = nullptr;
    QToolButton* btnVideo_ = nullptr;
    QToolButton* btnCamera_ = nullptr;
    QToolButton* btnNewScene_ = nullptr;

    QToolButton* btnToggleLeft_ = nullptr;
    QToolButton* btnToggleConsole_ = nullptr;

    bool paused_ = false;
    bool playing_ = false;
    ThemeMode themeMode_ = ThemeMode::Siemens;
};

} // namespace coollbm::gui
