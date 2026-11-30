#pragma once

#include "app/ThemeManager.hpp"

#include <QFrame>
#include <QLabel>
#include <QMenu>
#include <QToolButton>
#include <QVector>

namespace coollbm::gui {

class FramelessTitleBar : public QFrame {
    Q_OBJECT

public:
    explicit FramelessTitleBar(QWidget* parentWindow);

    QToolButton* addMenuButton(const QString& title, QMenu* menu);
    void setProjectTitle(const QString& projectName, bool dirty);
    void setMaximizedState(bool maximized);
    void applyTheme(ThemeMode mode);

    bool isInteractiveChildAt(const QPoint& localPos) const;

    static void applyWindowsDwmFrame(QWidget* window, bool frameless);

signals:
    void minimizeRequested();
    void maximizeRestoreRequested();
    void closeRequested();

protected:
    void mousePressEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;

private:
    QWidget* parentWindow_ = nullptr;
    QLabel* logoIcon_ = nullptr;
    QWidget* menuContainer_ = nullptr;
    QLabel* titleLabel_ = nullptr;
    QToolButton* minBtn_ = nullptr;
    QToolButton* maxBtn_ = nullptr;
    QToolButton* closeBtn_ = nullptr;
    QVector<QToolButton*> menuButtons_;
    bool maximized_ = false;
    ThemeMode themeMode_ = ThemeMode::Siemens;
};

} // namespace coollbm::gui
