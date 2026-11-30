#include "PlotWidget.hpp"

#include "app/VectorIcons.hpp"

#include <QFile>
#include <QFileDialog>
#include <QFont>
#include <QHBoxLayout>
#include <QMenu>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QResizeEvent>
#include <QSaveFile>
#include <QTextStream>
#include <QToolButton>
#include <QWheelEvent>
#include <QtMath>

#include <algorithm>
#include <cmath>
#include <limits>

namespace coollbm::gui {

namespace {

QString toSuperscript(int n) {
    static const QString digits = QStringLiteral("⁰¹²³⁴⁵⁶⁷⁸⁹");
    QString out;
    if (n < 0) {
        out += QChar(0x207B); // superscript minus
        n = -n;
    }
    const QString s = QString::number(n);
    for (QChar ch : s) {
        const int d = ch.digitValue();
        if (d >= 0 && d <= 9) out += digits[d];
    }
    return out;
}

double niceStep(double range, int targetTicks) {
    if (range <= 0.0 || !std::isfinite(range)) return 1.0;
    const double rough = range / qMax(2, targetTicks);
    const double exp10 = std::pow(10.0, std::floor(std::log10(rough)));
    const double frac = rough / exp10;
    double niceFrac = 1.0;
    if (frac <= 1.5) niceFrac = 1.0;
    else if (frac <= 3.0) niceFrac = 2.0;
    else if (frac <= 7.0) niceFrac = 5.0;
    else niceFrac = 10.0;
    return niceFrac * exp10;
}

QString formatTick(double v, bool isLogExponent = false) {
    if (isLogExponent) {
        return QStringLiteral("10") + toSuperscript(qRound(v));
    }
    const double av = std::abs(v);
    if (av < 1.0e-12) return QStringLiteral("0");
    if (av >= 1.0e5 || av < 1.0e-3) return QString::number(v, 'e', 1);
    if (std::abs(v - std::round(v)) < 1.0e-6) return QString::number(static_cast<qlonglong>(std::llround(v)));
    if (av >= 100.0) return QString::number(v, 'f', 0);
    return QString::number(v, 'g', 4);
}

} // namespace

PlotWidget::PlotWidget(const QString& title,
                       const QString& xLabel,
                       const QString& yLabel,
                       QWidget* parent)
    : QWidget(parent)
    , title_(title)
    , xLabel_(xLabel)
    , yLabel_(yLabel) {
    setMouseTracking(true);
    setMinimumSize(280, 180);
    setContextMenuPolicy(Qt::CustomContextMenu);
    connect(this, &QWidget::customContextMenuRequested, this, [this](const QPoint& pt) {
        showPlotContextMenu(mapToGlobal(pt));
    });

    microBar_ = new QWidget(this);
    auto* lay = new QHBoxLayout(microBar_);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(3);
    auto mk = [&](const QString& tip, bool checkable) {
        auto* b = new QToolButton(microBar_);
        b->setObjectName(QStringLiteral("viewport_micro_btn"));
        b->setFixedSize(22, 22);
        b->setIconSize(QSize(13, 13));
        b->setToolTip(tip);
        b->setCheckable(checkable);
        b->setCursor(Qt::PointingHandCursor);
        lay->addWidget(b);
        return b;
    };
    btnReset_ = mk(QStringLiteral("Reset Plot Zoom (Double-Click)"), false);
    btnLog_ = mk(QStringLiteral("Toggle Logarithmic Y-Axis"), true);
    btnPng_ = mk(QStringLiteral("Export Plot Image (PNG)..."), false);
    btnCsv_ = mk(QStringLiteral("Export Plot Data (CSV)..."), false);
    refreshMicroBarIcons();
    positionMicroBar();

    connect(btnReset_, &QToolButton::clicked, this, &PlotWidget::resetZoom);
    connect(btnLog_, &QToolButton::toggled, this, &PlotWidget::setLogScaleY);
    connect(btnPng_, &QToolButton::clicked, this, [this]() {
        const QString p = QFileDialog::getSaveFileName(this, QStringLiteral("Export Plot PNG"), title_ + QStringLiteral(".png"), QStringLiteral("PNG (*.png)"));
        if (!p.isEmpty()) exportPng(p);
    });
    connect(btnCsv_, &QToolButton::clicked, this, [this]() {
        const QString p = QFileDialog::getSaveFileName(this, QStringLiteral("Export Plot CSV"), title_ + QStringLiteral(".csv"), QStringLiteral("CSV (*.csv)"));
        if (!p.isEmpty()) exportCsv(p);
    });
}

void PlotWidget::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    positionMicroBar();
}

void PlotWidget::positionMicroBar() {
    if (!microBar_) return;
    microBar_->adjustSize();
    microBar_->move(qMax(6, width() - microBar_->width() - 12), 7);
    microBar_->raise();
}

void PlotWidget::refreshMicroBarIcons() {
    const ThemeSpec s = ThemeManager::spec(themeMode_);
    if (btnReset_) btnReset_->setIcon(VectorIcons::icon(GlyphId::Scene, s.buttonText, s.highlight, 13));
    if (btnLog_) btnLog_->setIcon(VectorIcons::icon(GlyphId::Plot, s.buttonText, s.highlight, 13));
    if (btnPng_) btnPng_->setIcon(VectorIcons::icon(GlyphId::Screenshot, s.buttonText, s.highlight, 13));
    if (btnCsv_) btnCsv_->setIcon(VectorIcons::icon(GlyphId::Spreadsheet, s.buttonText, s.highlight, 13));
}

void PlotWidget::showPlotContextMenu(const QPoint& globalPos) {
    QMenu m(this);
    m.addAction(QStringLiteral("Reset Zoom"), this, &PlotWidget::resetZoom);
    auto* actLog = m.addAction(QStringLiteral("Logarithmic Y-Axis"));
    actLog->setCheckable(true);
    actLog->setChecked(logY_);
    connect(actLog, &QAction::toggled, this, &PlotWidget::setLogScaleY);
    m.addSeparator();
    m.addAction(QStringLiteral("Export PNG Image..."), btnPng_, &QToolButton::click);
    m.addAction(QStringLiteral("Export CSV Data..."), btnCsv_, &QToolButton::click);
    m.exec(globalPos);
}

void PlotWidget::setTitle(const QString& title) {
    title_ = title;
    update();
}

void PlotWidget::setAxisLabels(const QString& xLabel, const QString& yLabel) {
    xLabel_ = xLabel;
    yLabel_ = yLabel;
    update();
}

void PlotWidget::setLogScaleY(bool enabled) {
    if (logY_ == enabled) return;
    logY_ = enabled;
    if (btnLog_ && btnLog_->isChecked() != enabled) {
        QSignalBlocker b(btnLog_);
        btnLog_->setChecked(enabled);
    }
    manualZoom_ = false;
    update();
}

void PlotWidget::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    refreshMicroBarIcons();
    update();
}

void PlotWidget::clearSeries() {
    series_.clear();
    manualZoom_ = false;
    update();
}

void PlotWidget::setSeries(const QVector<PlotSeries>& series) {
    series_ = series;
    for (int i = 0; i < series_.size(); ++i) {
        if (!series_[i].color.isValid()) {
            series_[i].color = nextPaletteColor(i);
        }
    }
    if (!manualZoom_) update();
    else update();
}

QColor PlotWidget::nextPaletteColor(int idx) const {
    static const QVector<QColor> kAcademicPalette = {
        QColor("#006487"), // Siemens teal
        QColor("#d95f02"), // Vermilion
        QColor("#1b9e77"), // Emerald
        QColor("#7570b3"), // Indigo
        QColor("#e7298a"), // Magenta
        QColor("#66a61e"), // Olive
        QColor("#e6ab02"), // Ochre
        QColor("#a6761d")  // Brown
    };
    return kAcademicPalette[idx % kAcademicPalette.size()];
}

void PlotWidget::appendPoint(const QString& seriesName, double x, double y, const QColor& preferredColor) {
    if (!std::isfinite(x) || !std::isfinite(y)) return;
    for (auto& s : series_) {
        if (s.name == seriesName) {
            s.points.append(QPointF(x, y));
            if (s.points.size() > 25000) {
                s.points.remove(0, 5000);
            }
            update();
            return;
        }
    }
    PlotSeries s;
    s.name = seriesName;
    s.color = preferredColor.isValid() ? preferredColor : nextPaletteColor(series_.size());
    s.points.append(QPointF(x, y));
    series_.append(s);
    update();
}

void PlotWidget::resetZoom() {
    manualZoom_ = false;
    update();
}

QRectF PlotWidget::plotRect() const {
    return QRectF(72.0, 38.0, qMax(40.0, static_cast<double>(width()) - 96.0),
                  qMax(40.0, static_cast<double>(height()) - 86.0));
}

void PlotWidget::computeAutoBounds(double& xMin, double& xMax, double& yMin, double& yMax) const {
    xMin = std::numeric_limits<double>::infinity();
    xMax = -std::numeric_limits<double>::infinity();
    yMin = std::numeric_limits<double>::infinity();
    yMax = -std::numeric_limits<double>::infinity();

    for (const auto& s : series_) {
        if (!s.visible) continue;
        for (const QPointF& pt : s.points) {
            const double yVal = logY_ ? (pt.y() > 1.0e-15 ? std::log10(pt.y()) : -15.0) : pt.y();
            xMin = qMin(xMin, pt.x());
            xMax = qMax(xMax, pt.x());
            yMin = qMin(yMin, yVal);
            yMax = qMax(yMax, yVal);
        }
    }

    if (!std::isfinite(xMin) || !std::isfinite(yMin)) {
        xMin = 0.0;
        xMax = 100.0;
        yMin = logY_ ? -6.0 : 0.0;
        yMax = logY_ ? 0.0 : 1.0;
        return;
    }

    if (xMax <= xMin) {
        xMin -= 0.5;
        xMax += 0.5;
    }
    if (yMax <= yMin) {
        yMin -= 0.5;
        yMax += 0.5;
    } else {
        const double padY = (yMax - yMin) * 0.08;
        yMin -= padY;
        yMax += padY;
    }
}

void PlotWidget::renderToPainter(QPainter& p, const QRect& bounds) const {
    const ThemeSpec spec = ThemeManager::spec(themeMode_);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.fillRect(bounds, spec.base);

    const QRectF area(bounds.left() + 72.0,
                      bounds.top() + 38.0,
                      qMax(40.0, static_cast<double>(bounds.width()) - 96.0),
                      qMax(40.0, static_cast<double>(bounds.height()) - 86.0));

    double xMin = 0.0, xMax = 1.0, yMin = 0.0, yMax = 1.0;
    if (manualZoom_) {
        xMin = viewXMin_;
        xMax = viewXMax_;
        yMin = viewYMin_;
        yMax = viewYMax_;
    } else {
        computeAutoBounds(xMin, xMax, yMin, yMax);
    }

    auto mapX = [&](double x) -> double {
        return area.left() + (x - xMin) / qMax(1.0e-12, xMax - xMin) * area.width();
    };
    auto mapY = [&](double yRaw) -> double {
        const double y = logY_ ? (yRaw > 1.0e-15 ? std::log10(yRaw) : -15.0) : yRaw;
        return area.bottom() - (y - yMin) / qMax(1.0e-12, yMax - yMin) * area.height();
    };

    // Plot interior & subtle grid
    p.fillRect(area, spec.base);
    QColor gridCol = spec.inputBorder;
    gridCol.setAlpha(110);

    QFont tickFont(QStringLiteral("Segoe UI"), 8);
    QFont labelFont(QStringLiteral("Segoe UI"), 9, QFont::DemiBold);
    QFont titleFont(QStringLiteral("Segoe UI"), 10, QFont::DemiBold);

    // Title
    p.setFont(titleFont);
    p.setPen(spec.text);
    const QString fullTitle = logY_ ? (title_ + QStringLiteral("  (Log10 Y)")) : title_;
    p.drawText(QRectF(area.left(), bounds.top() + 8.0, area.width() - 108.0, 24.0), Qt::AlignLeft | Qt::AlignVCenter, fullTitle);

    // X ticks & vertical gridlines
    p.setFont(tickFont);
    const double dxTick = niceStep(xMax - xMin, 7);
    const double xStart = std::ceil(xMin / dxTick) * dxTick;
    for (double x = xStart; x <= xMax + dxTick * 0.001; x += dxTick) {
        const double px = mapX(x);
        if (px < area.left() - 1.0 || px > area.right() + 1.0) continue;
        p.setPen(QPen(gridCol, 0.8, Qt::DashLine));
        p.drawLine(QPointF(px, area.top()), QPointF(px, area.bottom()));
        p.setPen(spec.text);
        p.drawLine(QPointF(px, area.bottom()), QPointF(px, area.bottom() + 4.0));
        p.drawText(QRectF(px - 36.0, area.bottom() + 6.0, 72.0, 16.0), Qt::AlignCenter, formatTick(x, false));
    }

    // Y ticks & horizontal gridlines (with subtle log10 minor ticks when logarithmic)
    const double dyTick = logY_ ? qMax(1.0, std::ceil((yMax - yMin) / 6.0)) : niceStep(yMax - yMin, 6);
    const double yStart = std::ceil(yMin / dyTick) * dyTick;
    for (double y = yStart; y <= yMax + dyTick * 0.001; y += dyTick) {
        const double py = area.bottom() - (y - yMin) / qMax(1.0e-12, yMax - yMin) * area.height();
        if (py < area.top() - 1.0 || py > area.bottom() + 1.0) continue;
        p.setPen(QPen(gridCol, 0.8, Qt::DashLine));
        p.drawLine(QPointF(area.left(), py), QPointF(area.right(), py));
        p.setPen(spec.text);
        p.drawLine(QPointF(area.left() - 4.0, py), QPointF(area.left(), py));
        p.drawText(QRectF(bounds.left() + 4.0, py - 8.0, 62.0, 16.0), Qt::AlignRight | Qt::AlignVCenter, formatTick(y, logY_));
        if (logY_ && dyTick <= 1.01) {
            for (int m = 2; m <= 9; ++m) {
                const double ym = y + std::log10(static_cast<double>(m));
                if (ym > yMax) break;
                const double pym = area.bottom() - (ym - yMin) / qMax(1.0e-12, yMax - yMin) * area.height();
                if (pym >= area.top() && pym <= area.bottom()) {
                    p.drawLine(QPointF(area.left() - 2.0, pym), QPointF(area.left(), pym));
                }
            }
        }
    }

    // Axis box
    p.setPen(QPen(spec.text, 1.1));
    p.drawRect(area);

    // Axis labels
    p.setFont(labelFont);
    p.drawText(QRectF(area.left(), bounds.bottom() - 24.0, area.width(), 20.0), Qt::AlignCenter, xLabel_);
    p.save();
    p.translate(bounds.left() + 18.0, area.center().y());
    p.rotate(-90.0);
    p.drawText(QRectF(-area.height() * 0.5, -10.0, area.height(), 20.0), Qt::AlignCenter, yLabel_);
    p.restore();

    // Curves (clipped to plot area)
    p.save();
    p.setClipRect(area);
    bool hasAnyPoint = false;
    for (const auto& s : series_) {
        if (!s.visible || s.points.isEmpty()) continue;
        hasAnyPoint = true;
        QPainterPath path;
        bool first = true;
        for (const QPointF& pt : s.points) {
            const QPointF mapped(mapX(pt.x()), mapY(pt.y()));
            if (first) {
                path.moveTo(mapped);
                first = false;
            } else {
                path.lineTo(mapped);
            }
        }
        p.setPen(QPen(s.color, s.lineWidth, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.drawPath(path);
        if (s.points.size() <= 80) {
            p.setBrush(s.color);
            for (const QPointF& pt : s.points) {
                p.drawEllipse(QPointF(mapX(pt.x()), mapY(pt.y())), 2.5, 2.5);
            }
        }
    }
    p.restore();

    if (!hasAnyPoint) {
        p.setFont(QFont(QStringLiteral("Segoe UI"), 10));
        p.setPen(spec.emptyState);
        p.drawText(area, Qt::AlignCenter, QStringLiteral("Waiting for telemetry or probe data..."));
    }

    // Interactive Legend (top-right inside plot; click any item to toggle curve visibility)
    legendItemRects_.clear();
    int populatedCount = 0;
    for (const auto& s : series_) {
        if (!s.points.isEmpty()) ++populatedCount;
    }
    if (populatedCount > 0) {
        const QFont legFont(QStringLiteral("Segoe UI"), 8);
        p.setFont(legFont);
        const QFontMetrics fm(legFont);
        int maxW = 60;
        for (const auto& s : series_) {
            if (!s.points.isEmpty()) maxW = qMax(maxW, fm.horizontalAdvance(s.name));
        }
        const int legW = maxW + 34;
        const int legH = populatedCount * 18 + 10;
        const QRectF legRect(area.right() - legW - 10.0, area.top() + 8.0, legW, legH);
        QColor legBg = spec.base;
        legBg.setAlpha(232);
        p.setBrush(legBg);
        p.setPen(QPen(spec.inputBorder, 1.0));
        p.drawRoundedRect(legRect, 3.0, 3.0);

        double cy = legRect.top() + 14.0;
        for (int i = 0; i < series_.size(); ++i) {
            const auto& s = series_[i];
            if (s.points.isEmpty()) {
                legendItemRects_.append(QRectF());
                continue;
            }
            const QRectF hitRect(legRect.left() + 4.0, cy - 9.0, legW - 8.0, 18.0);
            legendItemRects_.append(hitRect);
            QColor lineCol = s.color;
            if (!s.visible) lineCol.setAlpha(70);
            p.setPen(QPen(lineCol, 2.2));
            p.drawLine(QPointF(legRect.left() + 8.0, cy), QPointF(legRect.left() + 22.0, cy));
            QColor txtCol = s.visible ? spec.text : spec.disabledText;
            p.setPen(txtCol);
            p.drawText(QRectF(legRect.left() + 28.0, cy - 8.0, legW - 32.0, 16.0), Qt::AlignVCenter | Qt::AlignLeft, s.name);
            cy += 18.0;
        }
    }

    // Interactive hover crosshair & nearest-point readout (only on live widget paint)
    if (hovering_ && bounds == rect() && area.contains(hoverPos_) && hasAnyPoint) {
        QColor crossCol = spec.muted;
        crossCol.setAlpha(150);
        p.setPen(QPen(crossCol, 1.0, Qt::DotLine));
        p.drawLine(QPointF(hoverPos_.x(), area.top()), QPointF(hoverPos_.x(), area.bottom()));
        p.drawLine(QPointF(area.left(), hoverPos_.y()), QPointF(area.right(), hoverPos_.y()));

        double bestDist2 = 1.0e18;
        QString bestLabel;
        QPointF bestScreen;
        for (const auto& s : series_) {
            if (!s.visible) continue;
            for (const QPointF& pt : s.points) {
                const QPointF sp(mapX(pt.x()), mapY(pt.y()));
                const double dx = sp.x() - hoverPos_.x();
                const double dy = sp.y() - hoverPos_.y();
                const double d2 = dx * dx + dy * dy;
                if (d2 < bestDist2) {
                    bestDist2 = d2;
                    bestScreen = sp;
                    bestLabel = QStringLiteral("%1: x=%2, y=%3")
                                    .arg(s.name, QString::number(pt.x(), 'g', 5), QString::number(pt.y(), 'g', 5));
                }
            }
        }
        if (bestDist2 < 2400.0) {
            p.setBrush(spec.highlight);
            p.setPen(spec.base);
            p.drawEllipse(bestScreen, 4.0, 4.0);

            QFont tipFont(QStringLiteral("Segoe UI"), 8);
            p.setFont(tipFont);
            const QFontMetrics fm(tipFont);
            const int tw = fm.horizontalAdvance(bestLabel) + 14;
            const int th = 22;
            double tx = bestScreen.x() + 10.0;
            if (tx + tw > area.right()) tx = bestScreen.x() - tw - 10.0;
            double ty = qBound(area.top() + 4.0, bestScreen.y() - th - 6.0, area.bottom() - th - 4.0);
            p.setBrush(spec.tooltipBase);
            p.setPen(spec.inputBorder);
            p.drawRoundedRect(QRectF(tx, ty, tw, th), 4.0, 4.0);
            p.setPen(spec.tooltipText);
            p.drawText(QRectF(tx + 7.0, ty, tw - 14.0, th), Qt::AlignVCenter | Qt::AlignLeft, bestLabel);
        }
    }
}

void PlotWidget::paintEvent(QPaintEvent* event) {
    Q_UNUSED(event);
    QPainter p(this);
    renderToPainter(p, rect());
}

void PlotWidget::wheelEvent(QWheelEvent* event) {
    const QRectF area = plotRect();
    if (!area.contains(event->position())) return;

    if (!manualZoom_) {
        computeAutoBounds(viewXMin_, viewXMax_, viewYMin_, viewYMax_);
        manualZoom_ = true;
    }
    const double factor = (event->angleDelta().y() > 0) ? 0.82 : 1.22;
    const double fx = (event->position().x() - area.left()) / qMax(1.0, area.width());
    const double fy = 1.0 - (event->position().y() - area.top()) / qMax(1.0, area.height());
    const double cx = viewXMin_ + fx * (viewXMax_ - viewXMin_);
    const double cy = viewYMin_ + fy * (viewYMax_ - viewYMin_);
    const double newW = (viewXMax_ - viewXMin_) * factor;
    const double newH = (viewYMax_ - viewYMin_) * factor;
    viewXMin_ = cx - fx * newW;
    viewXMax_ = viewXMin_ + newW;
    viewYMin_ = cy - fy * newH;
    viewYMax_ = viewYMin_ + newH;
    update();
}

void PlotWidget::mousePressEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) {
        for (int i = 0; i < legendItemRects_.size() && i < series_.size(); ++i) {
            if (legendItemRects_[i].contains(event->pos())) {
                series_[i].visible = !series_[i].visible;
                update();
                return;
            }
        }
        if (plotRect().contains(event->pos())) {
            if (!manualZoom_) {
                computeAutoBounds(viewXMin_, viewXMax_, viewYMin_, viewYMax_);
                manualZoom_ = true;
            }
            dragging_ = true;
            lastDragPos_ = event->pos();
        }
    }
}

void PlotWidget::mouseMoveEvent(QMouseEvent* event) {
    hovering_ = true;
    hoverPos_ = event->pos();
    if (dragging_) {
        const QRectF area = plotRect();
        const QPoint delta = event->pos() - lastDragPos_;
        lastDragPos_ = event->pos();
        const double dx = -delta.x() / qMax(1.0, area.width()) * (viewXMax_ - viewXMin_);
        const double dy = delta.y() / qMax(1.0, area.height()) * (viewYMax_ - viewYMin_);
        viewXMin_ += dx;
        viewXMax_ += dx;
        viewYMin_ += dy;
        viewYMax_ += dy;
    }
    update();
}

void PlotWidget::mouseReleaseEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) {
        dragging_ = false;
    }
}

void PlotWidget::mouseDoubleClickEvent(QMouseEvent* event) {
    Q_UNUSED(event);
    resetZoom();
}

void PlotWidget::leaveEvent(QEvent* event) {
    Q_UNUSED(event);
    hovering_ = false;
    update();
}

bool PlotWidget::exportPng(const QString& filePath, int width, int height) const {
    QImage img(qMax(320, width), qMax(240, height), QImage::Format_ARGB32);
    img.fill(Qt::white);
    QPainter p(&img);
    renderToPainter(p, img.rect());
    return img.save(filePath, "PNG");
}

bool PlotWidget::exportCsv(const QString& filePath) const {
    QSaveFile f(filePath);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) return false;
    QTextStream out(&f);
    out << "series,x,y\n";
    for (const auto& s : series_) {
        for (const QPointF& pt : s.points) {
            out << '"' << s.name << "\"," << QString::number(pt.x(), 'g', 10) << ','
                << QString::number(pt.y(), 'g', 10) << '\n';
        }
    }
    return f.commit();
}

} // namespace coollbm::gui
