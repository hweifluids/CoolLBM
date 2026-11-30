#include "FramelessWindowChrome.hpp"

#include "app/VectorIcons.hpp"

#include <QGuiApplication>
#include <QHBoxLayout>
#include <QMouseEvent>
#include <QWindow>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dwmapi.h>
#ifndef DWMWA_WINDOW_CORNER_PREFERENCE
#define DWMWA_WINDOW_CORNER_PREFERENCE 33
#endif
#ifndef DWMWCP_ROUND
#define DWMWCP_ROUND 2
#endif
#endif

namespace coollbm::gui {

FramelessTitleBar::FramelessTitleBar(QWidget* parentWindow)
    : QWidget(parentWindow)
    , parentWindow_(parentWindow) {
    setObjectName(QStringLiteral("app_title_bar"));
    setFixedHeight(42);

    auto* layout = new QHBoxLayout(this);
    layout->setContentsMargins(10, 0, 6, 0);
    layout->setSpacing(6);

    logoIcon_ = new QLabel(this);
    logoIcon_->setFixedSize(22, 22);
    layout->addWidget(logoIcon_);

    appLabel_ = new QLabel(QStringLiteral("CoolLBM"), this);
    appLabel_->setStyleSheet(QStringLiteral("font-weight: 700; font-size: 13px; letter-spacing: 0.4px;"));
    layout->addWidget(appLabel_);

    menuContainer_ = new QWidget(this);
    auto* menuLayout = new QHBoxLayout(menuContainer_);
    menuLayout->setContentsMargins(6, 0, 6, 0);
    menuLayout->setSpacing(2);
    layout->addWidget(menuContainer_);

    layout->addStretch(1);

    projectBadge_ = new QLabel(QStringLiteral("Untitled Simulation"), this);
    projectBadge_->setStyleSheet(QStringLiteral("font-size: 12px; padding: 2px 8px; border-radius: 3px;"));
    layout->addWidget(projectBadge_);

    layout->addStretch(1);

    watermarkLabel_ = new QLabel(QStringLiteral("CoolLBM 4.0"), this);
    watermarkLabel_->setStyleSheet(QStringLiteral("font-size: 11px; font-weight: 600; padding-right: 8px;"));
    layout->addWidget(watermarkLabel_);

    minBtn_ = new QPushButton(this);
    maxBtn_ = new QPushButton(this);
    closeBtn_ = new QPushButton(this);
    closeBtn_->setObjectName(QStringLiteral("windowCloseButton"));
    for (auto* b : {minBtn_, maxBtn_, closeBtn_}) {
        b->setFlat(true);
        b->setFixedSize(34, 28);
        b->setFocusPolicy(Qt::NoFocus);
        b->setIconSize(QSize(14, 14));
        layout->addWidget(b);
    }

    minBtn_->setToolTip(QStringLiteral("Minimize"));
    maxBtn_->setToolTip(QStringLiteral("Maximize / Restore"));
    closeBtn_->setToolTip(QStringLiteral("Close"));

    connect(minBtn_, &QPushButton::clicked, this, &FramelessTitleBar::minimizeRequested);
    connect(maxBtn_, &QPushButton::clicked, this, &FramelessTitleBar::maximizeRestoreRequested);
    connect(closeBtn_, &QPushButton::clicked, this, &FramelessTitleBar::closeRequested);

    applyTheme(ThemeMode::Siemens);
}

QToolButton* FramelessTitleBar::addMenuButton(const QString& title, QMenu* menu) {
    auto* btn = new QToolButton(menuContainer_);
    btn->setText(title);
    btn->setMenu(menu);
    btn->setPopupMode(QToolButton::InstantPopup);
    btn->setAutoRaise(true);
    btn->setFocusPolicy(Qt::NoFocus);
    btn->setStyleSheet(QStringLiteral("QToolButton::menu-indicator { image: none; } QToolButton { padding: 4px 8px; }"));
    menuContainer_->layout()->addWidget(btn);
    menuButtons_.append(btn);
    applyTheme(themeMode_);
    return btn;
}

void FramelessTitleBar::setProjectTitle(const QString& projectName, bool dirty) {
    const QString label = projectName.trimmed().isEmpty() ? QStringLiteral("Untitled Simulation") : projectName;
    projectBadge_->setText(dirty ? (label + QStringLiteral(" *")) : label);
}

void FramelessTitleBar::setMaximizedState(bool maximized) {
    maximized_ = maximized;
    const QColor fg = ThemeManager::contrastTextOn(ThemeManager::titleBarBase(themeMode_));
    maxBtn_->setIcon(VectorIcons::icon(maximized_ ? GlyphId::WinRestore : GlyphId::WinMaximize, fg, fg, 14));
}

void FramelessTitleBar::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    const QColor bg = ThemeManager::titleBarBase(mode);
    const QColor hover = ThemeManager::titleBarHover(mode);
    const QColor pressed = ThemeManager::titleBarPressed(mode);
    const QColor fg = ThemeManager::contrastTextOn(bg);
    const QColor accent = ThemeManager::spec(mode).highlight;
    QColor mutedFg = fg;
    mutedFg.setAlpha(150);

    setStyleSheet(QStringLiteral(
        "#app_title_bar { background-color: %1; border-bottom: 1px solid %2; }"
        "#app_title_bar QLabel { color: %3; background: transparent; }"
        "#app_title_bar QToolButton, #app_title_bar QPushButton {"
        "  color: %3; background: transparent; border: none; border-radius: 3px; }"
        "#app_title_bar QToolButton:hover, #app_title_bar QPushButton:hover { background-color: %4; }"
        "#app_title_bar QToolButton:pressed, #app_title_bar QPushButton:pressed { background-color: %5; }"
        "#app_title_bar QPushButton#windowCloseButton:hover { background-color: #d83b3b; color: #ffffff; }")
                      .arg(bg.name(),
                           ThemeManager::panelBorder(ThemeManager::spec(mode)).name(),
                           fg.name(),
                           hover.name(),
                           pressed.name()));

    watermarkLabel_->setStyleSheet(QStringLiteral("color: %1; font-size: 11px; font-weight: 600; padding-right: 8px;")
                                       .arg(mutedFg.name(QColor::HexArgb)));
    logoIcon_->setPixmap(VectorIcons::pixmap(GlyphId::AppLogo, 22, fg, accent));
    minBtn_->setIcon(VectorIcons::icon(GlyphId::WinMinimize, fg, accent, 14));
    maxBtn_->setIcon(VectorIcons::icon(maximized_ ? GlyphId::WinRestore : GlyphId::WinMaximize, fg, accent, 14));
    closeBtn_->setIcon(VectorIcons::icon(GlyphId::WinClose, fg, accent, 14));
}

bool FramelessTitleBar::isInteractiveChildAt(const QPoint& localPos) const {
    QWidget* child = childAt(localPos);
    while (child && child != this) {
        if (qobject_cast<QAbstractButton*>(child)) return true;
        child = child->parentWidget();
    }
    return false;
}

void FramelessTitleBar::mousePressEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton && !isInteractiveChildAt(event->pos()) && parentWindow_) {
        if (auto* handle = parentWindow_->windowHandle()) {
            handle->startSystemMove();
            event->accept();
            return;
        }
    }
    QWidget::mousePressEvent(event);
}

void FramelessTitleBar::mouseDoubleClickEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton && !isInteractiveChildAt(event->pos())) {
        emit maximizeRestoreRequested();
        event->accept();
        return;
    }
    QWidget::mouseDoubleClickEvent(event);
}

void FramelessTitleBar::applyWindowsDwmFrame(QWidget* window, bool frameless) {
#ifdef Q_OS_WIN
    if (!window) return;
    if (QGuiApplication::platformName().contains(QStringLiteral("offscreen"), Qt::CaseInsensitive)) return;
    if (!window->winId()) return;
    HWND hwnd = reinterpret_cast<HWND>(window->winId());
    if (!IsWindow(hwnd)) return;
    DWORD pref = DWMWCP_ROUND;
    DwmSetWindowAttribute(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, &pref, sizeof(pref));
    if (frameless) {
        MARGINS shadow = {0, 0, 1, 0};
        DwmExtendFrameIntoClientArea(hwnd, &shadow);
    }
#else
    Q_UNUSED(window);
    Q_UNUSED(frameless);
#endif
}

} // namespace coollbm::gui
