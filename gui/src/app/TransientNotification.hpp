#pragma once

#include <QFrame>
#include <QLabel>
#include <QTimer>

namespace coollbm::gui {

class TransientNotification : public QFrame {
    Q_OBJECT
public:
    explicit TransientNotification(QWidget* parent = nullptr);

    void showMessage(const QString& message, bool isError = false, int durationMs = 3200);
    void reposition();

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    QLabel* label_ = nullptr;
    QTimer hideTimer_;
};

} // namespace coollbm::gui
