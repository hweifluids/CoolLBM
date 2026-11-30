#pragma once

#include "app/ThemeManager.hpp"

#include <QLabel>
#include <QMenu>
#include <QPushButton>
#include <QToolButton>
#include <QVector>
#include <QWidget>

namespace coollbm::gui {

class FramelessTitleBar : public QWidget {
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
    QLabel* appLabel_ = nullptr;
    QWidget* menuContainer_ = nullptr;
    QLabel* projectBadge_ = nullptr;
    QLabel* watermarkLabel_ = nullptr;
    QPushButton* minBtn_ = nullptr;
    QPushButton* maxBtn_ = nullptr;
    QPushButton* closeBtn_ = nullptr;
    QVector<QToolButton*> menuButtons_;
    bool maximized_ = false;
    ThemeMode themeMode_ = ThemeMode::Siemens;
};

} // namespace coollbm::gui
