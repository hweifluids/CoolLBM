#include "WorkflowToolbar.hpp"

#include "app/VectorIcons.hpp"

#include <QHBoxLayout>
#include <QPainter>

namespace coollbm::gui {

namespace {

// StreamCenter+ exact 3-dot subtle vertical separator
class DotSeparatorWidget final : public QWidget {
public:
    explicit DotSeparatorWidget(QWidget* parent = nullptr)
        : QWidget(parent) {
        setFixedSize(10, 22);
        setAttribute(Qt::WA_StyledBackground, true);
        setStyleSheet(QStringLiteral("background: transparent;"));
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(Qt::NoPen);
        QColor c = palette().color(QPalette::ButtonText);
        c.setAlpha(82);
        p.setBrush(c);
        const int cx = width() / 2;
        for (int i = 0; i < 3; ++i) {
            p.drawEllipse(QPointF(cx, 4.5 + 6.5 * i), 1.0, 1.0);
        }
    }
};

} // namespace

WorkflowToolbar::WorkflowToolbar(QWidget* parent)
    : QWidget(parent) {
    setObjectName(QStringLiteral("workflow_bar"));
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);

    auto* lay = new QHBoxLayout(this);
    lay->setContentsMargins(8, 4, 8, 5);
    lay->setSpacing(3);

    btnNew_ = makeBtn(QStringLiteral("New Simulation (Ctrl+N)"));
    btnOpen_ = makeBtn(QStringLiteral("Open Simulation / Deck (Ctrl+O)"));
    btnSave_ = makeBtn(QStringLiteral("Save Simulation (Ctrl+S)"));
    btnUndo_ = makeBtn(QStringLiteral("Undo (Ctrl+Z)"));
    btnRedo_ = makeBtn(QStringLiteral("Redo (Ctrl+Y)"));
    lay->addWidget(btnNew_);
    lay->addWidget(btnOpen_);
    lay->addWidget(btnSave_);
    lay->addWidget(btnUndo_);
    lay->addWidget(btnRedo_);
    lay->addWidget(new DotSeparatorWidget(this));

    btnValidate_ = makeBtn(QStringLiteral("Check Simulation Setup (F7)"));
    btnRun_ = makeBtn(QStringLiteral("Run Simulation (F5)"));
    btnPause_ = makeBtn(QStringLiteral("Pause / Resume Simulation (F6)"));
    btnSnapshot_ = makeBtn(QStringLiteral("Write Live Snapshot Now (F8)"));
    btnStop_ = makeBtn(QStringLiteral("Stop & Save Results (Shift+F5)"));
    lay->addWidget(btnValidate_);
    lay->addWidget(btnRun_);
    lay->addWidget(btnPause_);
    lay->addWidget(btnSnapshot_);
    lay->addWidget(btnStop_);
    lay->addWidget(new DotSeparatorWidget(this));

    btnFirst_ = makeBtn(QStringLiteral("First Solution Frame"));
    btnPrev_ = makeBtn(QStringLiteral("Previous Solution Frame"));
    btnPlay_ = makeBtn(QStringLiteral("Play / Pause Solution Sequence"), true);
    btnNext_ = makeBtn(QStringLiteral("Next Solution Frame"));
    btnLast_ = makeBtn(QStringLiteral("Latest Solution Frame"));
    frameCombo_ = new QComboBox(this);
    frameCombo_->setFixedWidth(150);
    frameCombo_->setFixedHeight(24);
    frameCombo_->setToolTip(QStringLiteral("Active Solution Time / Step"));
    frameCombo_->addItem(QStringLiteral("No Solution"));
    frameCombo_->setEnabled(false);

    lay->addWidget(btnFirst_);
    lay->addWidget(btnPrev_);
    lay->addWidget(btnPlay_);
    lay->addWidget(btnNext_);
    lay->addWidget(btnLast_);
    lay->addWidget(frameCombo_);
    lay->addWidget(new DotSeparatorWidget(this));

    btnScreenshot_ = makeBtn(QStringLiteral("Save Scene Image (PNG)"));
    btnVideo_ = makeBtn(QStringLiteral("Export Animation (PNG / MP4 / GIF)"));
    btnCamera_ = makeBtn(QStringLiteral("Camera Orientation & Views"));
    btnCamera_->setPopupMode(QToolButton::InstantPopup);
    auto* camMenu = new QMenu(btnCamera_);
    for (const auto& entry : QVector<QPair<QString, QString>>{
             {QStringLiteral("+X"), QStringLiteral("(+X) Back")},
             {QStringLiteral("-X"), QStringLiteral("(-X) Front")},
             {QStringLiteral("+Y"), QStringLiteral("(+Y) Right")},
             {QStringLiteral("-Y"), QStringLiteral("(-Y) Left")},
             {QStringLiteral("+Z"), QStringLiteral("(+Z) Top")},
             {QStringLiteral("-Z"), QStringLiteral("(-Z) Bottom")},
             {QStringLiteral("Iso"), QStringLiteral("Isometric")}}) {
        camMenu->addAction(entry.second, this, [this, key = entry.first]() { emit cameraViewRequested(key); });
    }
    camMenu->addSeparator();
    camMenu->addAction(QStringLiteral("Reset Camera (R)"), this, &WorkflowToolbar::resetCameraRequested);
    btnCamera_->setMenu(camMenu);

    btnNewScene_ = makeBtn(QStringLiteral("Create New Scene (Geometry / Scalar / Vector / Empty)"));
    btnNewScene_->setPopupMode(QToolButton::InstantPopup);
    auto* sceneMenu = new QMenu(btnNewScene_);
    sceneMenu->addAction(QStringLiteral("New Geometry Scene"), this, [this]() { emit newSceneRequested(QStringLiteral("Geometry")); });
    sceneMenu->addAction(QStringLiteral("New Scalar Scene"), this, [this]() { emit newSceneRequested(QStringLiteral("Scalar")); });
    sceneMenu->addAction(QStringLiteral("New Vector Scene"), this, [this]() { emit newSceneRequested(QStringLiteral("Vector")); });
    sceneMenu->addAction(QStringLiteral("New Empty Scene"), this, [this]() { emit newSceneRequested(QStringLiteral("Empty")); });
    btnNewScene_->setMenu(sceneMenu);

    lay->addWidget(btnScreenshot_);
    lay->addWidget(btnVideo_);
    lay->addWidget(btnCamera_);
    lay->addWidget(btnNewScene_);

    lay->addStretch(1);

    btnToggleLeft_ = makeBtn(QStringLiteral("Toggle Simulation Tree Panel"), true);
    btnToggleConsole_ = makeBtn(QStringLiteral("Toggle Output Window"), true);
    btnToggleConsole_->setChecked(true);
    lay->addWidget(btnToggleLeft_);
    lay->addWidget(btnToggleConsole_);

    connect(btnNew_, &QToolButton::clicked, this, &WorkflowToolbar::newProjectRequested);
    connect(btnOpen_, &QToolButton::clicked, this, &WorkflowToolbar::openProjectRequested);
    connect(btnSave_, &QToolButton::clicked, this, &WorkflowToolbar::saveProjectRequested);
    connect(btnUndo_, &QToolButton::clicked, this, &WorkflowToolbar::undoRequested);
    connect(btnRedo_, &QToolButton::clicked, this, &WorkflowToolbar::redoRequested);

    connect(btnValidate_, &QToolButton::clicked, this, &WorkflowToolbar::validateRequested);
    connect(btnRun_, &QToolButton::clicked, this, &WorkflowToolbar::runRequested);
    connect(btnPause_, &QToolButton::clicked, this, &WorkflowToolbar::pauseResumeRequested);
    connect(btnSnapshot_, &QToolButton::clicked, this, &WorkflowToolbar::snapshotRequested);
    connect(btnStop_, &QToolButton::clicked, this, &WorkflowToolbar::stopRequested);

    connect(btnFirst_, &QToolButton::clicked, this, &WorkflowToolbar::firstFrameRequested);
    connect(btnPrev_, &QToolButton::clicked, this, &WorkflowToolbar::prevFrameRequested);
    connect(btnPlay_, &QToolButton::clicked, this, &WorkflowToolbar::playToggleRequested);
    connect(btnNext_, &QToolButton::clicked, this, &WorkflowToolbar::nextFrameRequested);
    connect(btnLast_, &QToolButton::clicked, this, &WorkflowToolbar::lastFrameRequested);
    connect(frameCombo_, &QComboBox::currentIndexChanged, this, [this](int idx) {
        if (frameCombo_->signalsBlocked()) return;
        emit frameIndexSelected(idx);
    });

    connect(btnScreenshot_, &QToolButton::clicked, this, &WorkflowToolbar::screenshotRequested);
    connect(btnVideo_, &QToolButton::clicked, this, &WorkflowToolbar::exportAnimationRequested);
    connect(btnToggleLeft_, &QToolButton::clicked, this, &WorkflowToolbar::toggleLeftPaneRequested);
    connect(btnToggleConsole_, &QToolButton::clicked, this, &WorkflowToolbar::toggleConsoleRequested);

    setSolverRunning(false, false);
    setUndoRedoState(false, false);
    setFrameList({}, -1);
    applyTheme(ThemeMode::Siemens);
}

QToolButton* WorkflowToolbar::makeBtn(const QString& tip, bool checkable) {
    auto* b = new QToolButton(this);
    b->setObjectName(QStringLiteral("workflow_action"));
    b->setAutoRaise(true);
    b->setFixedSize(26, 26);
    b->setIconSize(QSize(18, 18));
    b->setToolTip(tip);
    b->setCheckable(checkable);
    b->setFocusPolicy(Qt::NoFocus);
    b->setCursor(Qt::PointingHandCursor);
    return b;
}

void WorkflowToolbar::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    const ThemeSpec s = ThemeManager::spec(mode);
    const QColor fg = s.buttonText;
    const QColor acc = s.highlight;
    auto ic = [&](GlyphId g) { return VectorIcons::icon(g, fg, acc, 20); };

    btnNew_->setIcon(ic(GlyphId::NewProject));
    btnOpen_->setIcon(ic(GlyphId::OpenProject));
    btnSave_->setIcon(ic(GlyphId::SaveProject));
    btnUndo_->setIcon(ic(GlyphId::Undo));
    btnRedo_->setIcon(ic(GlyphId::Redo));

    btnValidate_->setIcon(ic(GlyphId::Validate));
    btnRun_->setIcon(ic(GlyphId::Run));
    btnPause_->setIcon(ic(paused_ ? GlyphId::PlayFrames : GlyphId::Pause));
    btnSnapshot_->setIcon(ic(GlyphId::Snapshot));
    btnStop_->setIcon(ic(GlyphId::Stop));

    btnFirst_->setIcon(ic(GlyphId::FirstFrame));
    btnPrev_->setIcon(ic(GlyphId::PrevFrame));
    btnPlay_->setIcon(ic(playing_ ? GlyphId::Pause : GlyphId::PlayFrames));
    btnNext_->setIcon(ic(GlyphId::NextFrame));
    btnLast_->setIcon(ic(GlyphId::LastFrame));

    btnScreenshot_->setIcon(ic(GlyphId::Screenshot));
    btnVideo_->setIcon(ic(GlyphId::VideoExport));
    btnCamera_->setIcon(ic(GlyphId::CameraAxis));
    btnNewScene_->setIcon(ic(GlyphId::Scene));
    btnToggleLeft_->setIcon(ic(GlyphId::CollapseLeft));
    btnToggleConsole_->setIcon(ic(GlyphId::ToggleConsole));
}

void WorkflowToolbar::setSolverRunning(bool running, bool paused) {
    paused_ = paused;
    btnRun_->setEnabled(!running);
    btnPause_->setEnabled(running);
    btnPause_->setToolTip(paused ? QStringLiteral("Resume Simulation (F6)") : QStringLiteral("Pause Simulation (F6)"));
    btnSnapshot_->setEnabled(running);
    btnStop_->setEnabled(running);
    applyTheme(themeMode_);
}

void WorkflowToolbar::setUndoRedoState(bool canUndo, bool canRedo) {
    btnUndo_->setEnabled(canUndo);
    btnRedo_->setEnabled(canRedo);
}

void WorkflowToolbar::setFrameList(const QStringList& labels, int currentIndex) {
    frameCombo_->blockSignals(true);
    frameCombo_->clear();
    if (labels.isEmpty()) {
        frameCombo_->addItem(QStringLiteral("No Solution"));
        frameCombo_->setEnabled(false);
    } else {
        frameCombo_->addItems(labels);
        frameCombo_->setEnabled(true);
        frameCombo_->setCurrentIndex(qBound(0, currentIndex, labels.size() - 1));
    }
    frameCombo_->blockSignals(false);

    const bool hasFrames = !labels.isEmpty();
    btnFirst_->setEnabled(hasFrames);
    btnPrev_->setEnabled(hasFrames);
    btnPlay_->setEnabled(labels.size() > 1);
    btnNext_->setEnabled(hasFrames);
    btnLast_->setEnabled(hasFrames);
    btnVideo_->setEnabled(labels.size() > 1);
}

void WorkflowToolbar::setAnimationPlaying(bool playing) {
    playing_ = playing;
    btnPlay_->setChecked(playing);
    applyTheme(themeMode_);
}

void WorkflowToolbar::setLeftPanelCollapsed(bool collapsed) {
    btnToggleLeft_->setChecked(collapsed);
}

void WorkflowToolbar::setConsoleVisible(bool visible) {
    btnToggleConsole_->setChecked(visible);
}

} // namespace coollbm::gui
