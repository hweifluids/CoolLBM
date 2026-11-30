#pragma once

#include "app/ThemeManager.hpp"

#include <QAction>
#include <QComboBox>
#include <QToolBar>

namespace coollbm::gui {

class WorkflowToolbar : public QToolBar {
    Q_OBJECT

public:
    explicit WorkflowToolbar(QWidget* parent = nullptr);

    void applyTheme(ThemeMode mode);
    void setSolverRunning(bool running, bool paused);
    void setUndoRedoState(bool canUndo, bool canRedo);
    void setFrameList(const QStringList& labels, int currentIndex);
    void setAnimationPlaying(bool playing);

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

    void cameraViewRequested(const QString& viewKey);
    void quickAddDerivedPartRequested(const QString& kindName);
    void screenshotRequested();
    void toggleLeftPaneRequested();
    void toggleConsoleRequested();

private:
    QAction* actNew_ = nullptr;
    QAction* actOpen_ = nullptr;
    QAction* actSave_ = nullptr;
    QAction* actUndo_ = nullptr;
    QAction* actRedo_ = nullptr;

    QAction* actValidate_ = nullptr;
    QAction* actRun_ = nullptr;
    QAction* actPause_ = nullptr;
    QAction* actSnapshot_ = nullptr;
    QAction* actStop_ = nullptr;

    QAction* actFirst_ = nullptr;
    QAction* actPrev_ = nullptr;
    QAction* actPlay_ = nullptr;
    QAction* actNext_ = nullptr;
    QAction* actLast_ = nullptr;
    QComboBox* frameCombo_ = nullptr;

    QComboBox* cameraCombo_ = nullptr;
    QAction* actSlice_ = nullptr;
    QAction* actIso_ = nullptr;
    QAction* actStreamline_ = nullptr;
    QAction* actGlyph_ = nullptr;
    QAction* actScreenshot_ = nullptr;
    QAction* actToggleLeft_ = nullptr;
    QAction* actToggleConsole_ = nullptr;

    bool paused_ = false;
    bool playing_ = false;
    ThemeMode themeMode_ = ThemeMode::Siemens;
};

} // namespace coollbm::gui
