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
    : QFrame(parentWindow)
    , parentWindow_(parentWindow) {
    setObjectName(QStringLiteral("app_title_bar"));
    setFrameShape(QFrame::NoFrame);
    setFixedHeight(42);

    auto* layout = new QHBoxLayout(this);
    layout->setContentsMargins(10, 0, 0, 0);
    layout->setSpacing(6);

    logoIcon_ = new QLabel(this);
    logoIcon_->setObjectName(QStringLiteral("title_bar_logo"));
    logoIcon_->setFixedSize(22, 22);
    logoIcon_->setAttribute(Qt::WA_TransparentForMouseEvents, true);
    layout->addWidget(logoIcon_);

    menuContainer_ = new QWidget(this);
    menuContainer_->setFixedHeight(42);
    auto* menuLayout = new QHBoxLayout(menuContainer_);
    menuLayout->setContentsMargins(2, 0, 4, 0);
    menuLayout->setSpacing(0);
    layout->addWidget(menuContainer_, 0, Qt::AlignVCenter);

    layout->addStretch(1);

    // Exact StreamCenter+ restrained semi-transparent right brand title (no center pill!)
    titleLabel_ = new QLabel(QStringLiteral("CoolLBM"), this);
    titleLabel_->setObjectName(QStringLiteral("title_bar_title"));
    titleLabel_->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    titleLabel_->setAttribute(Qt::WA_TransparentForMouseEvents, true);
    layout->addWidget(titleLabel_, 0, Qt::AlignVCenter);

    auto makeWinBtn = [this](const QString& objName, const QString& tip) {
        auto* btn = new QToolButton(this);
        btn->setObjectName(objName);
        btn->setToolTip(tip);
        btn->setAutoRaise(true);
        btn->setFocusPolicy(Qt::NoFocus);
        btn->setFixedSize(42, 42);
        btn->setIconSize(QSize(18, 18));
        btn->setCursor(Qt::PointingHandCursor);
        return btn;
    };
    minBtn_ = makeWinBtn(QStringLiteral("title_minimize"), QStringLiteral("Minimize"));
    maxBtn_ = makeWinBtn(QStringLiteral("title_maximize"), QStringLiteral("Maximize"));
    closeBtn_ = makeWinBtn(QStringLiteral("title_close"), QStringLiteral("Close"));
    layout->addWidget(minBtn_);
    layout->addWidget(maxBtn_);
    layout->addWidget(closeBtn_);

    connect(minBtn_, &QToolButton::clicked, this, &FramelessTitleBar::minimizeRequested);
    connect(maxBtn_, &QToolButton::clicked, this, &FramelessTitleBar::maximizeRestoreRequested);
    connect(closeBtn_, &QToolButton::clicked, this, &FramelessTitleBar::closeRequested);

    applyTheme(ThemeMode::Siemens);
}

QToolButton* FramelessTitleBar::addMenuButton(const QString& title, QMenu* menu) {
    auto* btn = new QToolButton(menuContainer_);
    btn->setObjectName(QStringLiteral("title_menu_button"));
    btn->setText(title);
    btn->setToolButtonStyle(Qt::ToolButtonTextOnly);
    btn->setMenu(menu);
    btn->setPopupMode(QToolButton::InstantPopup);
    btn->setAutoRaise(true);
    btn->setFocusPolicy(Qt::NoFocus);
    btn->setFixedHeight(30);
    btn->setCursor(Qt::PointingHandCursor);
    menuContainer_->layout()->addWidget(btn);
    menuButtons_.append(btn);
    return btn;
}

void FramelessTitleBar::setProjectTitle(const QString& projectName, bool dirty) {
    Q_UNUSED(projectName);
    Q_UNUSED(dirty);
}

void FramelessTitleBar::setMaximizedState(bool maximized) {
    maximized_ = maximized;
    const QColor fg = ThemeManager::contrastTextOn(ThemeManager::titleBarBase(themeMode_));
    maxBtn_->setIcon(VectorIcons::icon(maximized_ ? GlyphId::WinRestore : GlyphId::WinMaximize, fg, fg, 18));
    maxBtn_->setToolTip(maximized_ ? QStringLiteral("Restore") : QStringLiteral("Maximize"));
}

void FramelessTitleBar::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    const QColor bg = ThemeManager::titleBarBase(mode);
    const QColor fg = ThemeManager::contrastTextOn(bg);
    const QColor accent = ThemeManager::spec(mode).highlight;
    logoIcon_->setPixmap(VectorIcons::pixmap(GlyphId::AppLogo, 22, fg, accent));
    minBtn_->setIcon(VectorIcons::icon(GlyphId::WinMinimize, fg, fg, 18));
    maxBtn_->setIcon(VectorIcons::icon(maximized_ ? GlyphId::WinRestore : GlyphId::WinMaximize, fg, fg, 18));
    closeBtn_->setIcon(VectorIcons::icon(GlyphId::WinClose, fg, fg, 18));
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
    QFrame::mousePressEvent(event);
}

void FramelessTitleBar::mouseDoubleClickEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton && !isInteractiveChildAt(event->pos())) {
        emit maximizeRestoreRequested();
        event->accept();
        return;
    }
    QFrame::mouseDoubleClickEvent(event);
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
