#include "WorkflowToolbar.hpp"

#include "app/VectorIcons.hpp"

#include <QLabel>

namespace coollbm::gui {

WorkflowToolbar::WorkflowToolbar(QWidget* parent)
    : QToolBar(QStringLiteral("Workflow"), parent) {
    setObjectName(QStringLiteral("workflowToolbar"));
    setMovable(false);
    setFloatable(false);
    setIconSize(QSize(18, 18));
    setToolButtonStyle(Qt::ToolButtonIconOnly);

    actNew_ = addAction(QStringLiteral("New Project"));
    actOpen_ = addAction(QStringLiteral("Open Project / Deck"));
    actSave_ = addAction(QStringLiteral("Save Project"));
    addSeparator();
    actUndo_ = addAction(QStringLiteral("Undo"));
    actRedo_ = addAction(QStringLiteral("Redo"));
    addSeparator();

    actValidate_ = addAction(QStringLiteral("Validate Simulation Setup"));
    actRun_ = addAction(QStringLiteral("Run Simulation"));
    actPause_ = addAction(QStringLiteral("Pause / Resume Simulation"));
    actSnapshot_ = addAction(QStringLiteral("Write Live Snapshot Now"));
    actStop_ = addAction(QStringLiteral("Stop & Save Results"));
    addSeparator();

    actFirst_ = addAction(QStringLiteral("First Frame"));
    actPrev_ = addAction(QStringLiteral("Previous Frame"));
    actPlay_ = addAction(QStringLiteral("Play / Pause Time Sequence"));
    actNext_ = addAction(QStringLiteral("Next Frame"));
    actLast_ = addAction(QStringLiteral("Latest Frame"));

    frameCombo_ = new QComboBox(this);
    frameCombo_->setMinimumWidth(145);
    frameCombo_->setMaximumWidth(210);
    frameCombo_->setToolTip(QStringLiteral("Active Result Time Frame"));
    frameCombo_->addItem(QStringLiteral("No Result Frames"));
    addWidget(frameCombo_);
    addSeparator();

    auto* camLbl = new QLabel(QStringLiteral(" View: "), this);
    camLbl->setObjectName(QStringLiteral("mutedLabel"));
    addWidget(camLbl);
    cameraCombo_ = new QComboBox(this);
    cameraCombo_->setMinimumWidth(72);
    cameraCombo_->addItems({QStringLiteral("Iso"), QStringLiteral("+X"), QStringLiteral("-X"),
                            QStringLiteral("+Y"), QStringLiteral("-Y"), QStringLiteral("+Z"), QStringLiteral("-Z")});
    cameraCombo_->setToolTip(QStringLiteral("Standard 3D Camera Orientation"));
    addWidget(cameraCombo_);

    actSlice_ = addAction(QStringLiteral("Add Slice Plane"));
    actIso_ = addAction(QStringLiteral("Add Isosurface"));
    actStreamline_ = addAction(QStringLiteral("Add Streamlines"));
    actGlyph_ = addAction(QStringLiteral("Add Vector Glyphs"));
    actScreenshot_ = addAction(QStringLiteral("Capture Scene Screenshot"));
    addSeparator();

    actToggleLeft_ = addAction(QStringLiteral("Toggle Simulation Tree"));
    actToggleConsole_ = addAction(QStringLiteral("Toggle Output Console"));

    connect(actNew_, &QAction::triggered, this, &WorkflowToolbar::newProjectRequested);
    connect(actOpen_, &QAction::triggered, this, &WorkflowToolbar::openProjectRequested);
    connect(actSave_, &QAction::triggered, this, &WorkflowToolbar::saveProjectRequested);
    connect(actUndo_, &QAction::triggered, this, &WorkflowToolbar::undoRequested);
    connect(actRedo_, &QAction::triggered, this, &WorkflowToolbar::redoRequested);

    connect(actValidate_, &QAction::triggered, this, &WorkflowToolbar::validateRequested);
    connect(actRun_, &QAction::triggered, this, &WorkflowToolbar::runRequested);
    connect(actPause_, &QAction::triggered, this, &WorkflowToolbar::pauseResumeRequested);
    connect(actSnapshot_, &QAction::triggered, this, &WorkflowToolbar::snapshotRequested);
    connect(actStop_, &QAction::triggered, this, &WorkflowToolbar::stopRequested);

    connect(actFirst_, &QAction::triggered, this, &WorkflowToolbar::firstFrameRequested);
    connect(actPrev_, &QAction::triggered, this, &WorkflowToolbar::prevFrameRequested);
    connect(actPlay_, &QAction::triggered, this, &WorkflowToolbar::playToggleRequested);
    connect(actNext_, &QAction::triggered, this, &WorkflowToolbar::nextFrameRequested);
    connect(actLast_, &QAction::triggered, this, &WorkflowToolbar::lastFrameRequested);
    connect(frameCombo_, &QComboBox::currentIndexChanged, this, [this](int idx) {
        if (frameCombo_->signalsBlocked()) return;
        emit frameIndexSelected(idx);
    });
    connect(cameraCombo_, &QComboBox::currentTextChanged, this, &WorkflowToolbar::cameraViewRequested);

    connect(actSlice_, &QAction::triggered, this, [this]() { emit quickAddDerivedPartRequested(QStringLiteral("Slice")); });
    connect(actIso_, &QAction::triggered, this, [this]() { emit quickAddDerivedPartRequested(QStringLiteral("Isosurface")); });
    connect(actStreamline_, &QAction::triggered, this, [this]() { emit quickAddDerivedPartRequested(QStringLiteral("Streamline")); });
    connect(actGlyph_, &QAction::triggered, this, [this]() { emit quickAddDerivedPartRequested(QStringLiteral("VectorGlyph")); });
    connect(actScreenshot_, &QAction::triggered, this, &WorkflowToolbar::screenshotRequested);
    connect(actToggleLeft_, &QAction::triggered, this, &WorkflowToolbar::toggleLeftPaneRequested);
    connect(actToggleConsole_, &QAction::triggered, this, &WorkflowToolbar::toggleConsoleRequested);

    setSolverRunning(false, false);
    setUndoRedoState(false, false);
    applyTheme(ThemeMode::Siemens);
}

void WorkflowToolbar::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    const ThemeSpec spec = ThemeManager::spec(mode);
    const QColor fg = spec.text;
    const QColor acc = spec.highlight;
    const QColor runCol("#1f9d63");
    const QColor stopCol("#d83b3b");
    const QColor warnCol("#d98218");

    actNew_->setIcon(VectorIcons::icon(GlyphId::NewProject, fg, acc));
    actOpen_->setIcon(VectorIcons::icon(GlyphId::OpenProject, fg, acc));
    actSave_->setIcon(VectorIcons::icon(GlyphId::SaveProject, fg, acc));
    actUndo_->setIcon(VectorIcons::icon(GlyphId::Undo, fg, acc));
    actRedo_->setIcon(VectorIcons::icon(GlyphId::Redo, fg, acc));

    actValidate_->setIcon(VectorIcons::icon(GlyphId::Validate, acc, acc));
    actRun_->setIcon(VectorIcons::icon(GlyphId::Run, runCol, runCol));
    actPause_->setIcon(VectorIcons::icon(paused_ ? GlyphId::Run : GlyphId::Pause, warnCol, warnCol));
    actSnapshot_->setIcon(VectorIcons::icon(GlyphId::Snapshot, acc, acc));
    actStop_->setIcon(VectorIcons::icon(GlyphId::Stop, stopCol, stopCol));

    actFirst_->setIcon(VectorIcons::icon(GlyphId::FirstFrame, fg, acc));
    actPrev_->setIcon(VectorIcons::icon(GlyphId::PrevFrame, fg, acc));
    actPlay_->setIcon(VectorIcons::icon(playing_ ? GlyphId::Pause : GlyphId::PlayFrames, acc, acc));
    actNext_->setIcon(VectorIcons::icon(GlyphId::NextFrame, fg, acc));
    actLast_->setIcon(VectorIcons::icon(GlyphId::LastFrame, fg, acc));

    actSlice_->setIcon(VectorIcons::icon(GlyphId::Slice, fg, acc));
    actIso_->setIcon(VectorIcons::icon(GlyphId::Isosurface, fg, acc));
    actStreamline_->setIcon(VectorIcons::icon(GlyphId::Streamline, fg, acc));
    actGlyph_->setIcon(VectorIcons::icon(GlyphId::VectorGlyph, fg, acc));
    actScreenshot_->setIcon(VectorIcons::icon(GlyphId::Screenshot, fg, acc));
    actToggleLeft_->setIcon(VectorIcons::icon(GlyphId::CollapseLeft, fg, acc));
    actToggleConsole_->setIcon(VectorIcons::icon(GlyphId::ToggleConsole, fg, acc));
}

void WorkflowToolbar::setSolverRunning(bool running, bool paused) {
    paused_ = paused;
    actRun_->setEnabled(!running);
    actPause_->setEnabled(running);
    actPause_->setToolTip(paused ? QStringLiteral("Resume Simulation") : QStringLiteral("Pause Simulation"));
    actSnapshot_->setEnabled(running);
    actStop_->setEnabled(running);
    applyTheme(themeMode_);
}

void WorkflowToolbar::setUndoRedoState(bool canUndo, bool canRedo) {
    actUndo_->setEnabled(canUndo);
    actRedo_->setEnabled(canRedo);
}

void WorkflowToolbar::setFrameList(const QStringList& labels, int currentIndex) {
    frameCombo_->blockSignals(true);
    frameCombo_->clear();
    if (labels.isEmpty()) {
        frameCombo_->addItem(QStringLiteral("No Result Frames"));
        frameCombo_->setEnabled(false);
    } else {
        frameCombo_->addItems(labels);
        frameCombo_->setEnabled(true);
        frameCombo_->setCurrentIndex(qBound(0, currentIndex, labels.size() - 1));
    }
    frameCombo_->blockSignals(false);

    const bool hasFrames = !labels.isEmpty();
    actFirst_->setEnabled(hasFrames);
    actPrev_->setEnabled(hasFrames);
    actPlay_->setEnabled(labels.size() > 1);
    actNext_->setEnabled(hasFrames);
    actLast_->setEnabled(hasFrames);
}

void WorkflowToolbar::setAnimationPlaying(bool playing) {
    playing_ = playing;
    applyTheme(themeMode_);
}

} // namespace coollbm::gui
