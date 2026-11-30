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
        ? QStringLiteral("QFrame#toast_notification{background:#2d1a1c;color:#fdecec;border:1px solid #b54545;border-left:3px solid #d65555;border-radius:2px;}"
                         "QFrame#toast_notification QLabel{color:#fdecec;font-weight:500;font-size:12px;}")
        : QStringLiteral("QFrame#toast_notification{background:#182e3b;color:#eef6fa;border:1px solid #2b647d;border-left:3px solid #0092b8;border-radius:2px;}"
                         "QFrame#toast_notification QLabel{color:#eef6fa;font-weight:500;font-size:12px;}"));
    adjustSize();
    reposition();
    raise();
    show();
    hideTimer_.start(durationMs);
}

void TransientNotification::reposition() {
    if (!parentWidget()) return;
    const QRect r = parentWidget()->rect();
    const int x = std::max(12, r.width() - width() - 16);
    const int y = 84; // Cleanly inside top-right below titlebar + workflow bar, never overlapping console header
    move(x, y);
}

bool TransientNotification::eventFilter(QObject* watched, QEvent* event) {
    if (watched == parentWidget() && event->type() == QEvent::Resize && isVisible()) {
        reposition();
    }
    return QFrame::eventFilter(watched, event);
}

} // namespace coollbm::gui
