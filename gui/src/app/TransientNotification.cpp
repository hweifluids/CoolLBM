#include "TransientNotification.hpp"

#include <QEvent>
#include <QHBoxLayout>

namespace coollbm::gui {

TransientNotification::TransientNotification(QWidget* parent) : QFrame(parent) {
    setObjectName(QStringLiteral("toast_notification"));
    setAttribute(Qt::WA_TransparentForMouseEvents, true);
    auto* layout = new QHBoxLayout(this);
    layout->setContentsMargins(12, 7, 12, 7);
    label_ = new QLabel(this);
    label_->setWordWrap(false);
    layout->addWidget(label_);

    hideTimer_.setSingleShot(true);
    connect(&hideTimer_, &QTimer::timeout, this, &QWidget::hide);
    if (parent) parent->installEventFilter(this);
    hide();
}

void TransientNotification::showMessage(const QString& message, const bool isError, const int durationMs) {
    label_->setText(message);
    setStyleSheet(isError
        ? QStringLiteral("QFrame#toast_notification{background:rgba(176,42,42,0.92);color:#ffffff;border:1px solid #d96666;border-radius:4px;}"
                         "QFrame#toast_notification QLabel{color:#ffffff;font-weight:600;}")
        : QStringLiteral("QFrame#toast_notification{background:rgba(18,52,72,0.90);color:#ffffff;border:1px solid #3c8aa8;border-radius:4px;}"
                         "QFrame#toast_notification QLabel{color:#ffffff;font-weight:500;}"));
    adjustSize();
    reposition();
    raise();
    show();
    hideTimer_.start(durationMs);
}

void TransientNotification::reposition() {
    if (!parentWidget()) return;
    const QRect r = parentWidget()->rect();
    const int x = std::max(12, r.width() - width() - 18);
    const int y = std::max(54, r.height() - height() - 36);
    move(x, y);
}

bool TransientNotification::eventFilter(QObject* watched, QEvent* event) {
    if (watched == parentWidget() && event->type() == QEvent::Resize && isVisible()) {
        reposition();
    }
    return QFrame::eventFilter(watched, event);
}

} // namespace coollbm::gui
