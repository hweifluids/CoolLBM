#include "PlotWidget.hpp"

#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFont>
#include <QMenu>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QRegularExpression>
#include <QSaveFile>
#include <QTextStream>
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
}

void PlotWidget::promptExportPng() {
    const QString p = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export Plot Image"), title_ + QStringLiteral(".png"), QStringLiteral("PNG Image (*.png)"));
    if (!p.isEmpty()) exportPng(p);
}

void PlotWidget::promptExportCsv() {
    const QString p = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export Plot Data"), title_ + QStringLiteral(".csv"), QStringLiteral("CSV Data (*.csv)"));
    if (!p.isEmpty()) exportCsv(p);
}

bool PlotWidget::overlayReferenceCsv(const QString& filePath, QString* errorOut) {
    QFile file(filePath);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        if (errorOut) *errorOut = QStringLiteral("Cannot open CSV file: %1").arg(filePath);
        return false;
    }
    const QString baseName = QFileInfo(filePath).completeBaseName();
    QTextStream in(&file);
    QStringList headers;
    QVector<PlotSeries> added;
    bool parsedFirst = false;
    bool tidyFormat = false; // series,x,y (exported by PlotWidget::exportCsv)
    static const QRegularExpression kWsSplit(QStringLiteral("\\s+"));

    auto splitRow = [&](const QString& line) -> QStringList {
        if (line.contains(',')) return line.split(',', Qt::KeepEmptyParts);
        if (line.contains(';')) return line.split(';', Qt::KeepEmptyParts);
        if (line.contains('\t')) return line.split('\t', Qt::KeepEmptyParts);
        return line.split(kWsSplit, Qt::SkipEmptyParts);
    };

    while (!in.atEnd()) {
        const QString line = in.readLine().trimmed();
        if (line.isEmpty() || line.startsWith('#')) continue;
        const QStringList cols = splitRow(line);
        if (cols.size() < 2) continue;

        bool ok0 = false, ok1 = false, ok2 = false;
        const double xVal0 = cols[0].trimmed().toDouble(&ok0);
        const double yVal1 = cols[1].trimmed().toDouble(&ok1);
        const double yVal2 = (cols.size() >= 3) ? cols[2].trimmed().toDouble(&ok2) : 0.0;
        if (!parsedFirst && (!ok0 || !ok1)) {
            if (!ok0 && cols.size() >= 3 && ok1 && ok2) {
                tidyFormat = true;
            } else {
                headers = cols;
                if (cols.size() >= 3 &&
                    cols[0].trimmed().compare(QStringLiteral("series"), Qt::CaseInsensitive) == 0) {
                    tidyFormat = true;
                }
                parsedFirst = true;
                continue;
            }
        }
        parsedFirst = true;

        if (tidyFormat) {
            if (cols.size() < 3 || !ok1 || !ok2 || !std::isfinite(yVal1) || !std::isfinite(yVal2)) continue;
            QString sName = cols[0].trimmed();
            if (sName.startsWith('"') && sName.endsWith('"') && sName.size() >= 2) {
                sName = sName.mid(1, sName.size() - 2).replace(QStringLiteral("\"\""), QStringLiteral("\""));
            }
            const QString fullName = QStringLiteral("Ref: %1 (%2)").arg(baseName, sName.isEmpty() ? QStringLiteral("Series") : sName);
            int idx = -1;
            for (int i = 0; i < added.size(); ++i) {
                if (added[i].name == fullName) { idx = i; break; }
            }
            if (idx < 0) {
                PlotSeries s;
                s.name = fullName;
                s.color = nextPaletteColor(series_.size() + added.size());
                s.isReference = true;
                s.lineWidth = 1.8;
                idx = added.size();
                added.append(s);
            }
            added[idx].points.append(QPointF(yVal1, yVal2));
            continue;
        }

        if (!ok0 || !std::isfinite(xVal0)) continue;
        const int nSeries = cols.size() - 1;
        if (added.isEmpty()) {
            for (int c = 0; c < nSeries; ++c) {
                PlotSeries s;
                const QString colTitle = (c + 1 < headers.size() && !headers[c + 1].trimmed().isEmpty())
                    ? headers[c + 1].trimmed()
                    : QStringLiteral("Col %1").arg(c + 2);
                s.name = QStringLiteral("Ref: %1 (%2)").arg(baseName, colTitle);
                s.color = nextPaletteColor(series_.size() + c);
                s.isReference = true;
                s.lineWidth = 1.8;
                added.append(s);
            }
        }
        for (int c = 0; c < qMin(nSeries, added.size()); ++c) {
            bool okY = false;
            const double yv = cols[c + 1].trimmed().toDouble(&okY);
            if (okY && std::isfinite(yv)) {
                added[c].points.append(QPointF(xVal0, yv));
            }
        }
    }

    int countAdded = 0;
    for (const auto& s : added) {
        if (!s.points.isEmpty()) {
            series_.append(s);
            ++countAdded;
        }
    }
    if (countAdded == 0) {
        if (errorOut) *errorOut = QStringLiteral("No numeric (x, y) pairs found in CSV file.");
        return false;
    }
    manualZoom_ = false;
    update();
    return true;
}

void PlotWidget::clearReferenceOverlays() {
    QVector<PlotSeries> kept;
    for (const auto& s : series_) {
        if (!s.isReference) kept.append(s);
    }
    series_ = kept;
    manualZoom_ = false;
    update();
}

void PlotWidget::promptOverlayReferenceCsv() {
    const QString p = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("Overlay Reference / Experimental CSV"),
        QString(),
        QStringLiteral("CSV / Tabular Data (*.csv *.tsv *.txt);;All Files (*.*)"));
    if (p.isEmpty()) return;
    QString err;
    if (!overlayReferenceCsv(p, &err)) {
        QMessageBox::warning(this, QStringLiteral("Reference CSV Overlay"), err);
    }
}

void PlotWidget::showPlotContextMenu(const QPoint& globalPos) {
    QMenu m(this);
    QString menuHeader = title_.isEmpty() ? QStringLiteral("Plot") : title_;
    menuHeader.replace(QLatin1Char('&'), QStringLiteral("&&"));
    if (auto* hdr = m.addAction(menuHeader)) {
        QFont bf = m.font();
        bf.setBold(true);
        hdr->setFont(bf);
        hdr->setEnabled(false);
    }
    m.addSeparator();
    m.addAction(QStringLiteral("Reset View"), this, &PlotWidget::resetZoom);
    auto* actLog = m.addAction(QStringLiteral("Logarithmic Y-Axis"));
    actLog->setCheckable(true);
    actLog->setChecked(logY_);
    connect(actLog, &QAction::toggled, this, &PlotWidget::setLogScaleY);
    m.addSeparator();
    m.addAction(QStringLiteral("Overlay Reference CSV..."), this, &PlotWidget::promptOverlayReferenceCsv);
    bool hasRef = false;
    for (const auto& s : series_) {
        if (s.isReference) { hasRef = true; break; }
    }
    if (hasRef) {
        m.addAction(QStringLiteral("Clear Reference Overlays"), this, &PlotWidget::clearReferenceOverlays);
    }
    m.addAction(QStringLiteral("Spectral Analysis (FFT / Strouhal)..."), this, &PlotWidget::spectralAnalysisRequested);
    m.addSeparator();
    m.addAction(QStringLiteral("Export Image (PNG)..."), this, &PlotWidget::promptExportPng);
    m.addAction(QStringLiteral("Export Data (CSV)..."), this, &PlotWidget::promptExportCsv);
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
    manualZoom_ = false;
    update();
}

void PlotWidget::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    update();
}

void PlotWidget::clearSeries(bool keepReferences) {
    if (keepReferences) {
        QVector<PlotSeries> refs;
        for (const auto& s : series_) {
            if (s.isReference) refs.append(s);
        }
        series_ = refs;
    } else {
        series_.clear();
    }
    manualZoom_ = false;
    update();
}

void PlotWidget::setSeries(const QVector<PlotSeries>& series) {
    QVector<PlotSeries> refs;
    for (const auto& s : series_) {
        if (s.isReference) refs.append(s);
    }
    series_ = series;
    for (int i = 0; i < series_.size(); ++i) {
        if (!series_[i].color.isValid()) {
            series_[i].color = nextPaletteColor(i);
        }
    }
    for (const auto& r : refs) {
        series_.append(r);
    }
    update();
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
            if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) continue;
            if (logY_ && pt.y() <= 0.0) continue;
            const double yVal = logY_ ? std::log10(pt.y()) : pt.y();
            if (!std::isfinite(yVal)) continue;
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

    const double logFloor = yMin - 2.0;
    auto mapX = [&](double x) -> double {
        return area.left() + (x - xMin) / qMax(1.0e-12, xMax - xMin) * area.width();
    };
    auto mapY = [&](double yRaw) -> double {
        const double y = logY_ ? (yRaw > 0.0 ? std::log10(yRaw) : logFloor) : yRaw;
        return area.bottom() - (y - yMin) / qMax(1.0e-12, yMax - yMin) * area.height();
    };

    // Plot interior & subtle grid
    p.fillRect(area, spec.base);
    QColor gridCol = spec.inputBorder;
    gridCol.setAlpha(110);

    QFont tickFont(QStringLiteral("Segoe UI"));
    tickFont.setPixelSize(11);
    QFont labelFont(QStringLiteral("Segoe UI"));
    labelFont.setPixelSize(12);
    labelFont.setWeight(QFont::DemiBold);
    QFont titleFont(QStringLiteral("Segoe UI"));
    titleFont.setPixelSize(13);
    titleFont.setWeight(QFont::DemiBold);

    // Centered plot title matching STAR-CCM+ 2602 XY Plot layout
    p.setFont(titleFont);
    p.setPen(spec.text);
    const QString fullTitle = logY_ ? (title_ + QStringLiteral(" (Logarithmic)")) : title_;
    p.drawText(QRectF(area.left(), bounds.top() + 8.0, area.width(), 24.0), Qt::AlignCenter, fullTitle);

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

    // Y ticks & horizontal gridlines (with subtle log10 minor ticks or sub-decade labels when zoomed)
    const bool logSubDecade = logY_ && ((yMax - yMin) < 1.2);
    const double dyTick = logY_
        ? (logSubDecade ? niceStep(yMax - yMin, 5) : qMax(1.0, std::ceil((yMax - yMin) / 6.0)))
        : niceStep(yMax - yMin, 6);
    const double yStart = std::ceil(yMin / dyTick) * dyTick;
    for (double y = yStart; y <= yMax + dyTick * 0.001; y += dyTick) {
        const double py = area.bottom() - (y - yMin) / qMax(1.0e-12, yMax - yMin) * area.height();
        if (py < area.top() - 1.0 || py > area.bottom() + 1.0) continue;
        p.setPen(QPen(gridCol, 0.8, Qt::DashLine));
        p.drawLine(QPointF(area.left(), py), QPointF(area.right(), py));
        p.setPen(spec.text);
        p.drawLine(QPointF(area.left() - 4.0, py), QPointF(area.left(), py));
        const QString tickLabel = logSubDecade
            ? formatTick(std::pow(10.0, y), false)
            : formatTick(y, logY_);
        p.drawText(QRectF(bounds.left() + 4.0, py - 8.0, 62.0, 16.0), Qt::AlignRight | Qt::AlignVCenter, tickLabel);
        if (logY_ && !logSubDecade && dyTick <= 1.01) {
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
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(s.color, s.lineWidth, s.isReference ? Qt::DashLine : Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.drawPath(path);
        if (s.isReference) {
            p.setBrush(spec.base);
            p.setPen(QPen(s.color, 1.5));
            const int step = qMax(1, s.points.size() / 60);
            for (int pi = 0; pi < s.points.size(); pi += step) {
                p.drawEllipse(QPointF(mapX(s.points[pi].x()), mapY(s.points[pi].y())), 3.2, 3.2);
            }
            p.setBrush(Qt::NoBrush);
        } else if (s.points.size() <= 80) {
            p.setBrush(s.color);
            for (const QPointF& pt : s.points) {
                p.drawEllipse(QPointF(mapX(pt.x()), mapY(pt.y())), 2.5, 2.5);
            }
            p.setBrush(Qt::NoBrush);
        }
    }
    p.restore();

    if (!hasAnyPoint) {
        QFont emptyFont(QStringLiteral("Segoe UI"));
        emptyFont.setPixelSize(12);
        p.setFont(emptyFont);
        p.setPen(spec.emptyState);
        p.drawText(area, Qt::AlignCenter, QStringLiteral("No monitor data available yet."));
    }

    // Interactive Legend (top-right inside plot; click any item to toggle curve visibility)
    const bool updateInteractiveHitRects = (bounds == rect());
    if (updateInteractiveHitRects) legendItemRects_.clear();
    int populatedCount = 0;
    for (const auto& s : series_) {
        if (!s.points.isEmpty()) ++populatedCount;
    }
    if (populatedCount > 0) {
        QFont legFont(QStringLiteral("Segoe UI"));
        legFont.setPixelSize(11);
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
                if (updateInteractiveHitRects) legendItemRects_.append(QRectF());
                continue;
            }
            const QRectF hitRect(legRect.left() + 4.0, cy - 9.0, legW - 8.0, 18.0);
            if (updateInteractiveHitRects) legendItemRects_.append(hitRect);
            QColor lineCol = s.color;
            if (!s.visible) lineCol.setAlpha(70);
            p.setPen(QPen(lineCol, 2.2, s.isReference ? Qt::DashLine : Qt::SolidLine));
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
                if (logY_ && pt.y() <= 0.0) continue;
                const QPointF sp(mapX(pt.x()), mapY(pt.y()));
                if (!area.contains(sp)) continue;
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
        if (bestDist2 < 2400.0 && area.contains(bestScreen)) {
            p.setBrush(spec.highlight);
            p.setPen(spec.base);
            p.drawEllipse(bestScreen, 4.0, 4.0);

            QFont tipFont(QStringLiteral("Segoe UI"));
            tipFont.setPixelSize(11);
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
