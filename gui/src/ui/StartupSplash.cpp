#include "StartupSplash.hpp"

#include "app/VectorIcons.hpp"

#include <QGuiApplication>
#include <QPainter>
#include <QScreen>
#include <QVBoxLayout>

namespace coollbm::gui {

StartupSplash::StartupSplash(ThemeMode mode, QWidget* parent)
    : QWidget(parent, Qt::SplashScreen | Qt::FramelessWindowHint | Qt::WindowStaysOnTopHint)
    , themeMode_(mode) {
    setAttribute(Qt::WA_TranslucentBackground);
    setFixedSize(560, 315);

    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(28, 24, 28, 22);
    layout->setSpacing(10);

    auto* banner = new QLabel(this);
    const ThemeSpec spec = ThemeManager::spec(mode);
    const bool dark = spec.window.lightness() < 128;
    banner->setPixmap(VectorIcons::appLogoBanner(500, 148, dark ? QColor("#eef5fa") : QColor("#122634"), spec.highlight));
    layout->addWidget(banner);

    auto* caps = new QLabel(
        QStringLiteral("Commercial GPU Lattice Boltzmann CFD Suite  |  CUDA / MPI / SurfaceIBM / Vertical Nesting / VTK + OSPRay"),
        this);
    caps->setWordWrap(true);
    caps->setStyleSheet(QStringLiteral("font-size: 11px; color: %1;").arg(spec.muted.name()));
    layout->addWidget(caps);

    layout->addStretch(1);

    statusLabel_ = new QLabel(QStringLiteral("Initializing CoolLBM Workstation..."), this);
    statusLabel_->setStyleSheet(QStringLiteral("font-size: 12px; font-weight: 600; color: %1;").arg(spec.text.name()));
    layout->addWidget(statusLabel_);

    bar_ = new QProgressBar(this);
    bar_->setRange(0, 100);
    bar_->setValue(10);
    bar_->setTextVisible(false);
    bar_->setFixedHeight(6);
    bar_->setStyleSheet(QStringLiteral(
        "QProgressBar { background: %1; border: none; border-radius: 3px; }"
        "QProgressBar::chunk { background: %2; border-radius: 3px; }")
                            .arg(spec.inputBorder.name(), spec.highlight.name()));
    layout->addWidget(bar_);

    if (auto* screen = QGuiApplication::primaryScreen()) {
        const QRect avail = screen->availableGeometry();
        move(avail.center() - QPoint(width() / 2, height() / 2));
    }
}

void StartupSplash::setStatus(const QString& message, int percent) {
    statusLabel_->setText(message);
    bar_->setValue(qBound(0, percent, 100));
    QGuiApplication::processEvents();
}

void StartupSplash::paintEvent(QPaintEvent* event) {
    Q_UNUSED(event);
    const ThemeSpec spec = ThemeManager::spec(themeMode_);
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    const QRectF r = rect().adjusted(2, 2, -2, -2);
    p.setBrush(spec.window);
    p.setPen(QPen(spec.highlight, 1.5));
    p.drawRoundedRect(r, 10.0, 10.0);
}

} // namespace coollbm::gui
