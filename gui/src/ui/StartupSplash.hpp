#pragma once

#include "app/ThemeManager.hpp"

#include <QLabel>
#include <QProgressBar>
#include <QWidget>

namespace coollbm::gui {

class StartupSplash : public QWidget {
    Q_OBJECT

public:
    explicit StartupSplash(ThemeMode mode = ThemeMode::Siemens, QWidget* parent = nullptr);

    void setStatus(const QString& message, int percent);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    ThemeMode themeMode_;
    QLabel* statusLabel_ = nullptr;
    QProgressBar* bar_ = nullptr;
};

} // namespace coollbm::gui
