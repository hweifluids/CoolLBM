#include "VectorIcons.hpp"

#include <QFont>
#include <QPainter>
#include <QPainterPath>

#include <algorithm>
#include <cmath>

namespace coollbm::gui {

QPixmap VectorIcons::pixmap(const GlyphId id, const int size, const QColor& primary, const QColor& accent) {
    // Render cleanly on a 24x24 virtual grid (exact StreamCenter+ hairline CAD language)
    QPixmap pm(size, size);
    pm.fill(Qt::transparent);

    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setBrush(Qt::NoBrush);
    p.scale(static_cast<qreal>(size) / 24.0, static_cast<qreal>(size) / 24.0);

    const qreal strokeW = (size <= 16) ? 1.5 : 1.65;
    QPen pen(primary, strokeW, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
    QPen accentPen(accent, strokeW, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
    QPen thinPen(primary, strokeW * 0.78, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
    p.setPen(pen);

    switch (id) {
    case GlyphId::AppLogo: {
        // Restrained technical wireframe LBM unit cell (D3Q19 lattice) — zero toy fills
        p.setPen(QPen(primary, 1.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        QPolygonF hex;
        hex << QPointF(12.0, 3.2) << QPointF(19.6, 7.6) << QPointF(19.6, 16.4)
            << QPointF(12.0, 20.8) << QPointF(4.4, 16.4) << QPointF(4.4, 7.6);
        p.drawPolygon(hex);
        p.setPen(QPen(primary, 1.15, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.drawLine(QPointF(12.0, 3.2), QPointF(12.0, 12.0));
        p.drawLine(QPointF(19.6, 7.6), QPointF(12.0, 12.0));
        p.drawLine(QPointF(4.4, 7.6), QPointF(12.0, 12.0));
        p.drawLine(QPointF(12.0, 12.0), QPointF(12.0, 20.8));
        p.setPen(Qt::NoPen);
        p.setBrush(primary);
        p.drawEllipse(QPointF(12.0, 12.0), 1.65, 1.65);
        break;
    }
    case GlyphId::NewProject: {
        p.drawRoundedRect(QRectF(5.8, 3.8, 12.0, 16.4), 1.6, 1.6);
        p.drawLine(QPointF(13.2, 3.8), QPointF(17.8, 8.4));
        p.drawLine(QPointF(13.2, 3.8), QPointF(13.2, 8.4));
        p.drawLine(QPointF(13.2, 8.4), QPointF(17.8, 8.4));
        p.setPen(accentPen);
        p.drawLine(QPointF(9.2, 14.8), QPointF(14.4, 14.8));
        p.drawLine(QPointF(11.8, 12.2), QPointF(11.8, 17.4));
        break;
    }
    case GlyphId::OpenProject: {
        QPainterPath f;
        f.moveTo(3.8, 8.0);
        f.lineTo(8.6, 8.0);
        f.lineTo(10.0, 6.2);
        f.lineTo(15.0, 6.2);
        f.lineTo(16.6, 8.0);
        f.lineTo(20.2, 8.0);
        f.lineTo(20.2, 17.8);
        f.lineTo(3.8, 17.8);
        f.closeSubpath();
        p.drawPath(f);
        p.setPen(accentPen);
        p.drawLine(QPointF(8.4, 13.0), QPointF(14.8, 13.0));
        p.drawLine(QPointF(12.4, 10.6), QPointF(14.8, 13.0));
        p.drawLine(QPointF(12.4, 15.4), QPointF(14.8, 13.0));
        break;
    }
    case GlyphId::SaveProject: {
        p.drawRoundedRect(QRectF(4.6, 4.2, 14.8, 15.6), 1.8, 1.8);
        p.drawLine(QPointF(8.0, 4.2), QPointF(8.0, 9.2));
        p.drawLine(QPointF(8.0, 9.2), QPointF(16.0, 9.2));
        p.drawLine(QPointF(16.0, 4.2), QPointF(16.0, 9.2));
        p.setPen(accentPen);
        p.drawRoundedRect(QRectF(7.4, 13.0, 9.2, 4.8), 1.0, 1.0);
        break;
    }
    case GlyphId::Undo: {
        QPainterPath arc;
        arc.moveTo(6.2, 10.0);
        arc.cubicTo(11.0, 6.2, 18.8, 7.6, 18.2, 16.4);
        p.drawPath(arc);
        p.drawLine(QPointF(6.2, 10.0), QPointF(10.2, 6.8));
        p.drawLine(QPointF(6.2, 10.0), QPointF(10.4, 12.2));
        break;
    }
    case GlyphId::Redo: {
        QPainterPath arc;
        arc.moveTo(17.8, 10.0);
        arc.cubicTo(13.0, 6.2, 5.2, 7.6, 5.8, 16.4);
        p.drawPath(arc);
        p.drawLine(QPointF(17.8, 10.0), QPointF(13.8, 6.8));
        p.drawLine(QPointF(17.8, 10.0), QPointF(13.6, 12.2));
        break;
    }
    case GlyphId::Validate: {
        // StreamCenter+ exact Validate glyph (rounded square + hairline check)
        p.drawRoundedRect(QRectF(4.2, 4.2, 15.6, 15.6), 3.6, 3.6);
        p.setPen(accentPen);
        p.drawLine(QPointF(7.6, 12.2), QPointF(10.6, 15.2));
        p.drawLine(QPointF(10.6, 15.2), QPointF(16.6, 8.4));
        break;
    }
    case GlyphId::Run: {
        // StreamCenter+ exact Solve glyph (circular run arc + check arrow)
        p.setPen(accentPen);
        p.drawArc(QRectF(4.4, 4.4, 15.2, 15.2), 30 * 16, 280 * 16);
        p.drawLine(QPointF(15.8, 4.8), QPointF(18.8, 6.0));
        p.drawLine(QPointF(15.8, 4.8), QPointF(17.0, 7.8));
        p.setPen(pen);
        QPainterPath tri;
        tri.moveTo(10.2, 9.0);
        tri.lineTo(15.4, 12.0);
        tri.lineTo(10.2, 15.0);
        tri.closeSubpath();
        p.drawPath(tri);
        break;
    }
    case GlyphId::Pause: {
        p.setPen(accentPen);
        p.drawLine(QPointF(9.2, 6.2), QPointF(9.2, 17.8));
        p.drawLine(QPointF(14.8, 6.2), QPointF(14.8, 17.8));
        break;
    }
    case GlyphId::Stop: {
        // StreamCenter+ exact Stop glyph (rounded square + clean cross)
        p.setPen(accentPen);
        p.drawRoundedRect(QRectF(4.4, 4.4, 15.2, 15.2), 3.4, 3.4);
        p.drawLine(QPointF(8.4, 8.4), QPointF(15.6, 15.6));
        p.drawLine(QPointF(15.6, 8.4), QPointF(8.4, 15.6));
        break;
    }
    case GlyphId::Restart: {
        // Clean counter-clockwise circular restart arrow
        p.setPen(accentPen);
        p.drawArc(QRectF(4.6, 4.6, 14.8, 14.8), 125 * 16, 290 * 16);
        p.drawLine(QPointF(5.6, 8.2), QPointF(5.2, 4.4));
        p.drawLine(QPointF(5.6, 8.2), QPointF(9.4, 7.6));
        break;
    }
    case GlyphId::ClearSolution: {
        // Clean geometric trash / clear solution bin
        p.drawLine(QPointF(4.8, 7.2), QPointF(19.2, 7.2));
        p.drawLine(QPointF(9.4, 7.2), QPointF(9.4, 5.2));
        p.drawLine(QPointF(9.4, 5.2), QPointF(14.6, 5.2));
        p.drawLine(QPointF(14.6, 5.2), QPointF(14.6, 7.2));
        p.drawRoundedRect(QRectF(6.6, 7.2, 10.8, 12.2), 1.4, 1.4);
        p.setPen(accentPen);
        p.drawLine(QPointF(10.0, 10.2), QPointF(10.0, 16.4));
        p.drawLine(QPointF(14.0, 10.2), QPointF(14.0, 16.4));
        break;
    }
    case GlyphId::Snapshot:
    case GlyphId::Screenshot: {
        p.drawRoundedRect(QRectF(3.8, 7.0, 16.4, 11.4), 2.0, 2.0);
        p.drawLine(QPointF(7.8, 7.0), QPointF(9.2, 4.8));
        p.drawLine(QPointF(9.2, 4.8), QPointF(14.8, 4.8));
        p.drawLine(QPointF(14.8, 4.8), QPointF(16.2, 7.0));
        p.setPen(accentPen);
        p.drawEllipse(QPointF(12.0, 12.6), 3.1, 3.1);
        break;
    }
    case GlyphId::FirstFrame: {
        p.drawLine(QPointF(6.2, 6.2), QPointF(6.2, 17.8));
        p.setPen(accentPen);
        p.drawLine(QPointF(16.6, 6.6), QPointF(9.2, 12.0));
        p.drawLine(QPointF(9.2, 12.0), QPointF(16.6, 17.4));
        break;
    }
    case GlyphId::PrevFrame: {
        p.setPen(accentPen);
        p.drawLine(QPointF(16.0, 6.6), QPointF(8.2, 12.0));
        p.drawLine(QPointF(8.2, 12.0), QPointF(16.0, 17.4));
        break;
    }
    case GlyphId::PlayFrames: {
        QPainterPath play;
        play.moveTo(8.6, 6.4);
        play.lineTo(17.2, 12.0);
        play.lineTo(8.6, 17.6);
        play.closeSubpath();
        p.setPen(accentPen);
        p.drawPath(play);
        break;
    }
    case GlyphId::NextFrame: {
        p.setPen(accentPen);
        p.drawLine(QPointF(8.0, 6.6), QPointF(15.8, 12.0));
        p.drawLine(QPointF(15.8, 12.0), QPointF(8.0, 17.4));
        break;
    }
    case GlyphId::LastFrame: {
        p.drawLine(QPointF(17.8, 6.2), QPointF(17.8, 17.8));
        p.setPen(accentPen);
        p.drawLine(QPointF(7.4, 6.6), QPointF(14.8, 12.0));
        p.drawLine(QPointF(14.8, 12.0), QPointF(7.4, 17.4));
        break;
    }
    case GlyphId::TimeSlider: {
        p.drawEllipse(QPointF(12.0, 12.0), 7.6, 7.6);
        p.drawLine(QPointF(12.0, 12.0), QPointF(12.0, 7.4));
        p.setPen(accentPen);
        p.drawLine(QPointF(12.0, 12.0), QPointF(16.0, 13.6));
        break;
    }
    case GlyphId::CameraIso:
    case GlyphId::CameraAxis: {
        // Crisp engineering XYZ triad
        p.drawLine(QPointF(12.0, 13.0), QPointF(12.0, 4.8));
        p.drawLine(QPointF(12.0, 13.0), QPointF(19.2, 17.2));
        p.setPen(accentPen);
        p.drawLine(QPointF(12.0, 13.0), QPointF(4.8, 17.2));
        break;
    }
    case GlyphId::VideoExport: {
        p.drawRoundedRect(QRectF(3.6, 7.0, 11.4, 10.0), 1.8, 1.8);
        QPainterPath lens;
        lens.moveTo(15.4, 10.4);
        lens.lineTo(20.2, 7.6);
        lens.lineTo(20.2, 16.4);
        lens.lineTo(15.4, 13.6);
        lens.closeSubpath();
        p.setPen(accentPen);
        p.drawPath(lens);
        break;
    }
    case GlyphId::Slice: {
        p.drawRect(QRectF(5.2, 6.0, 13.6, 12.0));
        p.setPen(accentPen);
        p.drawLine(QPointF(4.0, 19.2), QPointF(20.0, 4.8));
        break;
    }
    case GlyphId::Clip: {
        p.drawRect(QRectF(4.6, 6.0, 6.4, 12.0));
        p.setPen(QPen(accent, strokeW, Qt::DashLine));
        p.drawLine(QPointF(12.4, 4.0), QPointF(12.4, 20.0));
        break;
    }
    case GlyphId::Isosurface: {
        p.setPen(accentPen);
        p.drawEllipse(QPointF(12.0, 12.0), 7.2, 7.2);
        p.setPen(thinPen);
        p.drawEllipse(QPointF(12.0, 12.0), 3.6, 3.6);
        break;
    }
    case GlyphId::Streamline: {
        QPainterPath s1;
        s1.moveTo(4.0, 16.4);
        s1.cubicTo(9.0, 6.4, 15.0, 17.6, 20.0, 7.6);
        p.setPen(accentPen);
        p.drawPath(s1);
        QPainterPath s2;
        s2.moveTo(4.0, 11.2);
        s2.cubicTo(9.0, 3.2, 15.0, 13.4, 20.0, 4.4);
        p.setPen(thinPen);
        p.drawPath(s2);
        break;
    }
    case GlyphId::VectorGlyph: {
        p.setPen(accentPen);
        for (qreal y : {8.5, 15.5}) {
            p.drawLine(QPointF(4.8, y), QPointF(18.8, y));
            p.drawLine(QPointF(18.8, y), QPointF(15.4, y - 2.4));
            p.drawLine(QPointF(18.8, y), QPointF(15.4, y + 2.4));
        }
        break;
    }
    case GlyphId::SurfaceLic: {
        p.setPen(accentPen);
        for (qreal y : {7.0, 12.0, 17.0}) {
            QPainterPath w;
            w.moveTo(4.2, y);
            w.quadTo(12.0, y - 2.4, 19.8, y + 0.8);
            p.drawPath(w);
        }
        break;
    }
    case GlyphId::Volume:
    case GlyphId::Geometry: {
        QPolygonF top;
        top << QPointF(12.0, 4.0) << QPointF(19.2, 8.0) << QPointF(12.0, 12.0) << QPointF(4.8, 8.0);
        p.drawPolygon(top);
        p.drawLine(QPointF(4.8, 8.0), QPointF(4.8, 16.0));
        p.drawLine(QPointF(19.2, 8.0), QPointF(19.2, 16.0));
        p.drawLine(QPointF(12.0, 12.0), QPointF(12.0, 20.0));
        p.drawLine(QPointF(4.8, 16.0), QPointF(12.0, 20.0));
        p.drawLine(QPointF(19.2, 16.0), QPointF(12.0, 20.0));
        break;
    }
    case GlyphId::Particles: {
        p.setPen(Qt::NoPen);
        p.setBrush(accent);
        p.drawEllipse(QPointF(7.2, 8.2), 1.8, 1.8);
        p.drawEllipse(QPointF(16.4, 7.6), 1.5, 1.5);
        p.drawEllipse(QPointF(12.0, 13.0), 2.0, 2.0);
        p.setBrush(primary);
        p.drawEllipse(QPointF(7.4, 16.8), 1.5, 1.5);
        p.drawEllipse(QPointF(17.0, 15.8), 1.7, 1.7);
        break;
    }
    case GlyphId::Probe: {
        p.drawEllipse(QPointF(12.0, 12.0), 5.6, 5.6);
        p.setPen(accentPen);
        p.drawLine(QPointF(12.0, 3.8), QPointF(12.0, 8.2));
        p.drawLine(QPointF(12.0, 15.8), QPointF(12.0, 20.2));
        p.drawLine(QPointF(3.8, 12.0), QPointF(8.2, 12.0));
        p.drawLine(QPointF(15.8, 12.0), QPointF(20.2, 12.0));
        break;
    }
    case GlyphId::Plot: {
        p.drawLine(QPointF(5.0, 4.6), QPointF(5.0, 19.0));
        p.drawLine(QPointF(5.0, 19.0), QPointF(19.6, 19.0));
        p.setPen(accentPen);
        p.drawLine(QPointF(6.4, 16.2), QPointF(10.6, 11.4));
        p.drawLine(QPointF(10.6, 11.4), QPointF(14.4, 13.6));
        p.drawLine(QPointF(14.4, 13.6), QPointF(19.0, 7.0));
        break;
    }
    case GlyphId::Spreadsheet: {
        p.drawRect(QRectF(4.4, 4.8, 15.2, 14.4));
        p.drawLine(QPointF(4.4, 9.6), QPointF(19.6, 9.6));
        p.drawLine(QPointF(4.4, 14.4), QPointF(19.6, 14.4));
        p.drawLine(QPointF(9.6, 4.8), QPointF(9.6, 19.2));
        break;
    }
    case GlyphId::Continua:
    case GlyphId::Physics: {
        p.drawEllipse(QPointF(12.0, 12.0), 7.0, 3.2);
        p.save();
        p.translate(12.0, 12.0);
        p.rotate(60.0);
        p.setPen(accentPen);
        p.drawEllipse(QPointF(0.0, 0.0), 7.0, 3.2);
        p.rotate(60.0);
        p.setPen(thinPen);
        p.drawEllipse(QPointF(0.0, 0.0), 7.0, 3.2);
        p.restore();
        break;
    }
    case GlyphId::Mesh: {
        p.drawRect(QRectF(4.6, 4.6, 14.8, 14.8));
        p.drawLine(QPointF(9.6, 4.6), QPointF(9.6, 19.4));
        p.drawLine(QPointF(14.4, 4.6), QPointF(14.4, 19.4));
        p.drawLine(QPointF(4.6, 9.6), QPointF(19.4, 9.6));
        p.drawLine(QPointF(4.6, 14.4), QPointF(19.4, 14.4));
        break;
    }
    case GlyphId::Region: {
        p.drawRoundedRect(QRectF(4.4, 5.2, 15.2, 13.6), 1.8, 1.8);
        p.setPen(accentPen);
        p.drawRect(QRectF(8.2, 8.8, 7.6, 6.4));
        break;
    }
    case GlyphId::Boundary: {
        p.drawRect(QRectF(4.6, 4.6, 14.8, 14.8));
        p.setPen(accentPen);
        p.drawLine(QPointF(4.6, 4.6), QPointF(4.6, 19.4));
        p.drawLine(QPointF(7.6, 12.0), QPointF(14.2, 12.0));
        p.drawLine(QPointF(12.0, 9.8), QPointF(14.2, 12.0));
        p.drawLine(QPointF(12.0, 14.2), QPointF(14.2, 12.0));
        break;
    }
    case GlyphId::Solver:
    case GlyphId::Settings: {
        p.drawEllipse(QPointF(12.0, 12.0), 4.0, 4.0);
        for (int i = 0; i < 8; ++i) {
            const qreal a = i * 3.14159265 / 4.0;
            p.drawLine(QPointF(12.0 + std::cos(a) * 5.8, 12.0 + std::sin(a) * 5.8),
                       QPointF(12.0 + std::cos(a) * 8.2, 12.0 + std::sin(a) * 8.2));
        }
        break;
    }
    case GlyphId::Monitor: {
        p.drawRoundedRect(QRectF(4.0, 5.0, 16.0, 11.4), 1.8, 1.8);
        p.drawLine(QPointF(9.0, 19.4), QPointF(15.0, 19.4));
        p.drawLine(QPointF(12.0, 16.4), QPointF(12.0, 19.4));
        p.setPen(accentPen);
        p.drawLine(QPointF(6.2, 12.4), QPointF(9.4, 12.4));
        p.drawLine(QPointF(9.4, 12.4), QPointF(11.4, 8.6));
        p.drawLine(QPointF(11.4, 8.6), QPointF(13.8, 13.8));
        p.drawLine(QPointF(13.8, 13.8), QPointF(17.6, 10.6));
        break;
    }
    case GlyphId::Scene: {
        p.drawRoundedRect(QRectF(4.0, 5.0, 16.0, 14.0), 1.8, 1.8);
        p.setPen(accentPen);
        p.drawLine(QPointF(12.0, 8.0), QPointF(16.6, 10.6));
        p.drawLine(QPointF(12.0, 8.0), QPointF(7.4, 10.6));
        p.drawLine(QPointF(12.0, 13.2), QPointF(16.6, 10.6));
        p.drawLine(QPointF(12.0, 13.2), QPointF(7.4, 10.6));
        p.drawLine(QPointF(12.0, 13.2), QPointF(12.0, 16.6));
        break;
    }
    case GlyphId::Plugin:
    case GlyphId::BatchQueue: {
        p.drawRoundedRect(QRectF(4.6, 4.6, 6.4, 6.4), 1.2, 1.2);
        p.drawRoundedRect(QRectF(13.0, 13.0, 6.4, 6.4), 1.2, 1.2);
        p.setPen(accentPen);
        p.drawRoundedRect(QRectF(13.0, 4.6, 6.4, 6.4), 1.2, 1.2);
        p.drawRoundedRect(QRectF(4.6, 13.0, 6.4, 6.4), 1.2, 1.2);
        break;
    }
    case GlyphId::HpcExport:
    case GlyphId::Update: {
        p.drawRoundedRect(QRectF(4.6, 4.6, 14.8, 5.4), 1.2, 1.2);
        p.drawRoundedRect(QRectF(4.6, 13.6, 14.8, 5.4), 1.2, 1.2);
        p.setPen(accentPen);
        p.drawLine(QPointF(7.6, 7.3), QPointF(10.0, 7.3));
        p.drawLine(QPointF(7.6, 16.3), QPointF(10.0, 16.3));
        break;
    }
    case GlyphId::CollapseLeft: {
        // StreamCenter+ exact LeftPanelCollapse glyph
        p.drawRoundedRect(QRectF(4.2, 4.2, 15.6, 15.6), 2.0, 2.0);
        p.drawLine(QPointF(9.2, 4.6), QPointF(9.2, 19.4));
        p.setPen(accentPen);
        p.drawLine(QPointF(15.8, 8.2), QPointF(12.0, 12.0));
        p.drawLine(QPointF(12.0, 12.0), QPointF(15.8, 15.8));
        break;
    }
    case GlyphId::ToggleConsole: {
        // StreamCenter+ exact Console glyph
        p.drawRoundedRect(QRectF(3.6, 5.0, 16.8, 13.4), 2.0, 2.0);
        p.drawLine(QPointF(6.8, 9.0), QPointF(9.6, 11.8));
        p.drawLine(QPointF(9.6, 11.8), QPointF(6.8, 14.6));
        p.setPen(accentPen);
        p.drawLine(QPointF(12.2, 14.6), QPointF(17.0, 14.6));
        break;
    }
    case GlyphId::WinMinimize: {
        p.setPen(QPen(primary, 1.4, Qt::SolidLine, Qt::FlatCap));
        p.drawLine(QPointF(7.0, 12.5), QPointF(17.0, 12.5));
        break;
    }
    case GlyphId::WinMaximize: {
        p.setPen(QPen(primary, 1.35, Qt::SolidLine, Qt::SquareCap, Qt::MiterJoin));
        p.drawRect(QRectF(7.2, 7.2, 9.6, 9.6));
        break;
    }
    case GlyphId::WinRestore: {
        p.setPen(QPen(primary, 1.3, Qt::SolidLine, Qt::SquareCap, Qt::MiterJoin));
        p.drawRect(QRectF(6.8, 9.0, 8.2, 8.2));
        p.drawLine(QPointF(9.2, 9.0), QPointF(9.2, 6.8));
        p.drawLine(QPointF(9.2, 6.8), QPointF(17.2, 6.8));
        p.drawLine(QPointF(17.2, 6.8), QPointF(17.2, 14.8));
        p.drawLine(QPointF(17.2, 14.8), QPointF(15.0, 14.8));
        break;
    }
    case GlyphId::WinClose: {
        p.setPen(QPen(primary, 1.45, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(QPointF(7.2, 7.2), QPointF(16.8, 16.8));
        p.drawLine(QPointF(16.8, 7.2), QPointF(7.2, 16.8));
        break;
    }
    }
    return pm;
}

QIcon VectorIcons::icon(const GlyphId id, const QColor& primary, const QColor& accent, const int size) {
    QIcon ic;
    ic.addPixmap(pixmap(id, size, primary, accent), QIcon::Normal);
    QColor disabled = primary;
    disabled.setAlpha(95);
    QColor disabledAcc = accent;
    disabledAcc.setAlpha(95);
    ic.addPixmap(pixmap(id, size, disabled, disabledAcc), QIcon::Disabled);
    return ic;
}

QPixmap VectorIcons::appLogoBanner(const int width, const int height, const QColor& foreground, const QColor& accent) {
    QPixmap pm(width, height);
    pm.fill(Qt::transparent);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);

    const int iconSz = std::min(height - 20, 68);
    const QPixmap glyph = pixmap(GlyphId::AppLogo, iconSz, foreground, accent);
    p.drawPixmap(8, (height - iconSz) / 2, glyph);

    QFont titleFont(QStringLiteral("Segoe UI"), 24, QFont::Bold);
    p.setFont(titleFont);
    p.setPen(foreground);
    p.drawText(QRect(iconSz + 22, height / 2 - 28, width - iconSz - 28, 34),
               Qt::AlignLeft | Qt::AlignVCenter, QStringLiteral("CoolLBM"));

    QFont subFont(QStringLiteral("Segoe UI"), 10);
    p.setFont(subFont);
    QColor subCol = foreground;
    subCol.setAlpha(170);
    p.setPen(subCol);
    p.drawText(QRect(iconSz + 24, height / 2 + 8, width - iconSz - 30, 20),
               Qt::AlignLeft | Qt::AlignVCenter, QStringLiteral("Lattice Boltzmann CFD Workbench"));
    return pm;
}

} // namespace coollbm::gui
