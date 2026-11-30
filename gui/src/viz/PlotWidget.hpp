#pragma once

#include "app/ThemeManager.hpp"

#include <QColor>
#include <QPointF>
#include <QString>
#include <QVector>
#include <QWidget>

class QToolButton;

namespace coollbm::gui {

struct PlotSeries {
    QString name;
    QColor color;
    QVector<QPointF> points;
    bool visible = true;
    double lineWidth = 2.0;
};

class PlotWidget : public QWidget {
    Q_OBJECT

public:
    explicit PlotWidget(const QString& title = QString(),
                        const QString& xLabel = QStringLiteral("Step"),
                        const QString& yLabel = QStringLiteral("Value"),
                        QWidget* parent = nullptr);

    void setTitle(const QString& title);
    void setAxisLabels(const QString& xLabel, const QString& yLabel);
    void setLogScaleY(bool enabled);
    bool isLogScaleY() const { return logY_; }
    void applyTheme(ThemeMode mode);

    void clearSeries();
    void setSeries(const QVector<PlotSeries>& series);
    void appendPoint(const QString& seriesName, double x, double y, const QColor& preferredColor = QColor());
    void resetZoom();

    bool exportPng(const QString& filePath, int width = 1280, int height = 720) const;
    bool exportCsv(const QString& filePath) const;

protected:
    void paintEvent(QPaintEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void leaveEvent(QEvent* event) override;

private:
    QRectF plotRect() const;
    void computeAutoBounds(double& xMin, double& xMax, double& yMin, double& yMax) const;
    void renderToPainter(QPainter& painter, const QRect& bounds) const;
    QColor nextPaletteColor(int idx) const;
    void positionMicroBar();
    void refreshMicroBarIcons();
    void showPlotContextMenu(const QPoint& globalPos);

    QString title_;
    QString xLabel_;
    QString yLabel_;
    bool logY_ = false;
    ThemeMode themeMode_ = ThemeMode::Siemens;
    QVector<PlotSeries> series_;
    mutable QVector<QRectF> legendItemRects_;

    QWidget* microBar_ = nullptr;
    QToolButton* btnReset_ = nullptr;
    QToolButton* btnLog_ = nullptr;
    QToolButton* btnPng_ = nullptr;
    QToolButton* btnCsv_ = nullptr;

    bool manualZoom_ = false;
    double viewXMin_ = 0.0;
    double viewXMax_ = 1.0;
    double viewYMin_ = 0.0;
    double viewYMax_ = 1.0;

    bool dragging_ = false;
    QPoint lastDragPos_;
    bool hovering_ = false;
    QPoint hoverPos_;
};

} // namespace coollbm::gui
