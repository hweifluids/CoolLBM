#include "VectorIcons.hpp"

#include <QPainter>
#include <QPainterPath>
#include <cmath>

namespace coollbm::gui {

QPixmap VectorIcons::pixmap(const GlyphId id, const int size, const QColor& primary, const QColor& accent) {
    QPixmap pm(size, size);
    pm.fill(Qt::transparent);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);

    const qreal s = static_cast<qreal>(size);
    const qreal m = s * 0.14;
    const qreal w = s - 2.0 * m;
    const qreal cx = s * 0.5;
    const qreal cy = s * 0.5;
    const qreal stroke = std::max<qreal>(1.3, s * 0.085);

    QPen pen(primary, stroke, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
    QPen accentPen(accent, stroke, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
    p.setPen(pen);
    p.setBrush(Qt::NoBrush);

    switch (id) {
    case GlyphId::AppLogo: {
        // Stylized 3D LBM lattice cube with directional velocity links
        const qreal r = w * 0.44;
        QPolygonF top, left, right;
        top << QPointF(cx, cy - r) << QPointF(cx + r * 0.86, cy - r * 0.5)
            << QPointF(cx, cy) << QPointF(cx - r * 0.86, cy - r * 0.5);
        left << QPointF(cx - r * 0.86, cy - r * 0.5) << QPointF(cx, cy)
             << QPointF(cx, cy + r) << QPointF(cx - r * 0.86, cy + r * 0.5);
        right << QPointF(cx, cy) << QPointF(cx + r * 0.86, cy - r * 0.5)
              << QPointF(cx + r * 0.86, cy + r * 0.5) << QPointF(cx, cy + r);
        p.setPen(QPen(primary, stroke * 0.9, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 190));
        p.drawPolygon(top);
        p.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 110));
        p.drawPolygon(left);
        p.setBrush(QColor(primary.red(), primary.green(), primary.blue(), 70));
        p.drawPolygon(right);
        p.setBrush(primary);
        p.drawEllipse(QPointF(cx, cy), stroke * 1.15, stroke * 1.15);
        break;
    }
    case GlyphId::NewProject: {
        QPainterPath doc;
        doc.moveTo(m + w * 0.15, m);
        doc.lineTo(m + w * 0.65, m);
        doc.lineTo(m + w * 0.85, m + w * 0.22);
        doc.lineTo(m + w * 0.85, m + w);
        doc.lineTo(m + w * 0.15, m + w);
        doc.closeSubpath();
        p.drawPath(doc);
        p.setPen(accentPen);
        p.drawLine(QPointF(cx, cy - w * 0.12), QPointF(cx, cy + w * 0.24));
        p.drawLine(QPointF(cx - w * 0.18, cy + w * 0.06), QPointF(cx + w * 0.18, cy + w * 0.06));
        break;
    }
    case GlyphId::OpenProject: {
        QPainterPath f;
        f.moveTo(m, m + w * 0.22);
        f.lineTo(m + w * 0.35, m + w * 0.22);
        f.lineTo(m + w * 0.45, m + w * 0.35);
        f.lineTo(m + w, m + w * 0.35);
        f.lineTo(m + w * 0.92, m + w * 0.88);
        f.lineTo(m + w * 0.08, m + w * 0.88);
        f.closeSubpath();
        p.drawPath(f);
        break;
    }
    case GlyphId::SaveProject: {
        p.drawRoundedRect(QRectF(m + w * 0.08, m + w * 0.08, w * 0.84, w * 0.84), 2, 2);
        p.drawRect(QRectF(m + w * 0.26, m + w * 0.08, w * 0.42, w * 0.28));
        p.setPen(accentPen);
        p.drawRect(QRectF(m + w * 0.24, m + w * 0.54, w * 0.52, w * 0.34));
        break;
    }
    case GlyphId::Undo: {
        QPainterPath arc;
        arc.moveTo(m + w * 0.20, cy - w * 0.08);
        arc.cubicTo(m + w * 0.45, m + w * 0.05, m + w * 0.92, m + w * 0.15, m + w * 0.84, m + w * 0.78);
        p.drawPath(arc);
        p.drawLine(QPointF(m + w * 0.20, cy - w * 0.08), QPointF(m + w * 0.42, m + w * 0.16));
        p.drawLine(QPointF(m + w * 0.20, cy - w * 0.08), QPointF(m + w * 0.44, cy + w * 0.06));
        break;
    }
    case GlyphId::Redo: {
        QPainterPath arc;
        arc.moveTo(m + w * 0.80, cy - w * 0.08);
        arc.cubicTo(m + w * 0.55, m + w * 0.05, m + w * 0.08, m + w * 0.15, m + w * 0.16, m + w * 0.78);
        p.drawPath(arc);
        p.drawLine(QPointF(m + w * 0.80, cy - w * 0.08), QPointF(m + w * 0.58, m + w * 0.16));
        p.drawLine(QPointF(m + w * 0.80, cy - w * 0.08), QPointF(m + w * 0.56, cy + w * 0.06));
        break;
    }
    case GlyphId::Validate: {
        p.setPen(QPen(QColor("#2c974b"), stroke * 1.15, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.drawEllipse(QRectF(m + w * 0.06, m + w * 0.06, w * 0.88, w * 0.88));
        p.drawLine(QPointF(m + w * 0.28, cy + w * 0.02), QPointF(cx - w * 0.04, m + w * 0.72));
        p.drawLine(QPointF(cx - w * 0.04, m + w * 0.72), QPointF(m + w * 0.74, m + w * 0.30));
        break;
    }
    case GlyphId::Run:
    case GlyphId::PlayFrames: {
        QPolygonF tri;
        tri << QPointF(m + w * 0.24, m + w * 0.14)
            << QPointF(m + w * 0.86, cy)
            << QPointF(m + w * 0.24, m + w * 0.86);
        const QColor fill = (id == GlyphId::Run) ? QColor("#2c974b") : accent;
        p.setPen(QPen(fill, stroke * 0.8));
        p.setBrush(fill);
        p.drawPolygon(tri);
        break;
    }
    case GlyphId::Pause: {
        p.setPen(Qt::NoPen);
        p.setBrush(QColor("#c78516"));
        p.drawRoundedRect(QRectF(m + w * 0.20, m + w * 0.16, w * 0.22, w * 0.68), 1.5, 1.5);
        p.drawRoundedRect(QRectF(m + w * 0.58, m + w * 0.16, w * 0.22, w * 0.68), 1.5, 1.5);
        break;
    }
    case GlyphId::Stop: {
        p.setPen(Qt::NoPen);
        p.setBrush(QColor("#c43d3d"));
        p.drawRoundedRect(QRectF(m + w * 0.20, m + w * 0.20, w * 0.60, w * 0.60), 2.0, 2.0);
        break;
    }
    case GlyphId::Snapshot:
    case GlyphId::Screenshot: {
        p.drawRoundedRect(QRectF(m + w * 0.06, m + w * 0.24, w * 0.88, w * 0.60), 2.5, 2.5);
        p.drawLine(QPointF(m + w * 0.30, m + w * 0.24), QPointF(m + w * 0.38, m + w * 0.12));
        p.drawLine(QPointF(m + w * 0.38, m + w * 0.12), QPointF(m + w * 0.62, m + w * 0.12));
        p.drawLine(QPointF(m + w * 0.62, m + w * 0.12), QPointF(m + w * 0.70, m + w * 0.24));
        p.setPen(accentPen);
        p.drawEllipse(QPointF(cx, m + w * 0.54), w * 0.18, w * 0.18);
        break;
    }
    case GlyphId::FirstFrame: {
        p.drawLine(QPointF(m + w * 0.22, m + w * 0.18), QPointF(m + w * 0.22, m + w * 0.82));
        QPolygonF tri;
        tri << QPointF(m + w * 0.80, m + w * 0.18) << QPointF(m + w * 0.34, cy) << QPointF(m + w * 0.80, m + w * 0.82);
        p.setBrush(primary);
        p.drawPolygon(tri);
        break;
    }
    case GlyphId::PrevFrame: {
        QPolygonF tri;
        tri << QPointF(m + w * 0.72, m + w * 0.18) << QPointF(m + w * 0.26, cy) << QPointF(m + w * 0.72, m + w * 0.82);
        p.setBrush(primary);
        p.drawPolygon(tri);
        break;
    }
    case GlyphId::NextFrame: {
        QPolygonF tri;
        tri << QPointF(m + w * 0.28, m + w * 0.18) << QPointF(m + w * 0.74, cy) << QPointF(m + w * 0.28, m + w * 0.82);
        p.setBrush(primary);
        p.drawPolygon(tri);
        break;
    }
    case GlyphId::LastFrame: {
        p.drawLine(QPointF(m + w * 0.78, m + w * 0.18), QPointF(m + w * 0.78, m + w * 0.82));
        QPolygonF tri;
        tri << QPointF(m + w * 0.20, m + w * 0.18) << QPointF(m + w * 0.66, cy) << QPointF(m + w * 0.20, m + w * 0.82);
        p.setBrush(primary);
        p.drawPolygon(tri);
        break;
    }
    case GlyphId::TimeSlider: {
        p.drawEllipse(QRectF(m + w * 0.08, m + w * 0.08, w * 0.84, w * 0.84));
        p.drawLine(QPointF(cx, cy), QPointF(cx, m + w * 0.28));
        p.setPen(accentPen);
        p.drawLine(QPointF(cx, cy), QPointF(m + w * 0.72, cy + w * 0.12));
        break;
    }
    case GlyphId::CameraIso:
    case GlyphId::CameraAxis: {
        // RGB XYZ tripod axes
        p.setPen(QPen(QColor("#d94848"), stroke * 1.05, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(QPointF(cx, cy), QPointF(m + w * 0.88, cy + w * 0.24));
        p.setPen(QPen(QColor("#389e4b"), stroke * 1.05, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(QPointF(cx, cy), QPointF(m + w * 0.14, cy + w * 0.24));
        p.setPen(QPen(QColor("#2c77cc"), stroke * 1.05, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(QPointF(cx, cy), QPointF(cx, m + w * 0.10));
        break;
    }
    case GlyphId::VideoExport: {
        p.drawRoundedRect(QRectF(m + w * 0.06, m + w * 0.22, w * 0.60, w * 0.56), 2, 2);
        QPolygonF lens;
        lens << QPointF(m + w * 0.68, cy - w * 0.12)
             << QPointF(m + w * 0.94, cy - w * 0.26)
             << QPointF(m + w * 0.94, cy + w * 0.26)
             << QPointF(m + w * 0.68, cy + w * 0.12);
        p.setPen(accentPen);
        p.drawPolygon(lens);
        break;
    }
    case GlyphId::Slice: {
        p.drawRect(QRectF(m + w * 0.14, m + w * 0.18, w * 0.72, w * 0.64));
        p.setPen(accentPen);
        p.drawLine(QPointF(m + w * 0.06, m + w * 0.86), QPointF(m + w * 0.94, m + w * 0.14));
        break;
    }
    case GlyphId::Clip: {
        p.drawRect(QRectF(m + w * 0.12, m + w * 0.18, w * 0.36, w * 0.64));
        p.setPen(QPen(accent, stroke, Qt::DashLine));
        p.drawLine(QPointF(cx, m + w * 0.08), QPointF(cx, m + w * 0.92));
        break;
    }
    case GlyphId::Isosurface: {
        p.setPen(accentPen);
        p.drawEllipse(QRectF(m + w * 0.12, m + w * 0.12, w * 0.76, w * 0.76));
        p.setPen(pen);
        p.drawEllipse(QRectF(m + w * 0.28, m + w * 0.28, w * 0.44, w * 0.44));
        break;
    }
    case GlyphId::Streamline: {
        QPainterPath st;
        st.moveTo(m + w * 0.08, m + w * 0.75);
        st.cubicTo(m + w * 0.35, m + w * 0.15, m + w * 0.65, m + w * 0.85, m + w * 0.92, m + w * 0.25);
        p.setPen(accentPen);
        p.drawPath(st);
        QPainterPath st2;
        st2.moveTo(m + w * 0.08, m + w * 0.45);
        st2.cubicTo(m + w * 0.35, m + w * 0.02, m + w * 0.65, m + w * 0.55, m + w * 0.92, m + w * 0.08);
        p.setPen(pen);
        p.drawPath(st2);
        break;
    }
    case GlyphId::VectorGlyph: {
        p.setPen(accentPen);
        for (int r = 0; r < 2; ++r) {
            const qreal y = m + w * (0.30 + r * 0.40);
            p.drawLine(QPointF(m + w * 0.14, y), QPointF(m + w * 0.84, y));
            p.drawLine(QPointF(m + w * 0.84, y), QPointF(m + w * 0.66, y - w * 0.12));
            p.drawLine(QPointF(m + w * 0.84, y), QPointF(m + w * 0.66, y + w * 0.12));
        }
        break;
    }
    case GlyphId::SurfaceLic: {
        p.setPen(accentPen);
        for (int i = 0; i < 4; ++i) {
            const qreal y = m + w * (0.16 + i * 0.22);
            QPainterPath wave;
            wave.moveTo(m + w * 0.08, y);
            wave.quadTo(cx, y - w * 0.14, m + w * 0.92, y + w * 0.04);
            p.drawPath(wave);
        }
        break;
    }
    case GlyphId::Volume: {
        p.setPen(Qt::NoPen);
        QRadialGradient grad(cx, cy, w * 0.46);
        grad.setColorAt(0.0, accent);
        grad.setColorAt(0.65, QColor(accent.red(), accent.green(), accent.blue(), 100));
        grad.setColorAt(1.0, QColor(accent.red(), accent.green(), accent.blue(), 0));
        p.setBrush(grad);
        p.drawEllipse(QRectF(m + w * 0.08, m + w * 0.08, w * 0.84, w * 0.84));
        p.setBrush(Qt::NoBrush);
        p.setPen(pen);
        p.drawRect(QRectF(m + w * 0.14, m + w * 0.14, w * 0.72, w * 0.72));
        break;
    }
    case GlyphId::Particles: {
        p.setPen(Qt::NoPen);
        p.setBrush(accent);
        const QPointF pts[] = {{0.24, 0.30}, {0.55, 0.22}, {0.78, 0.42}, {0.35, 0.62}, {0.66, 0.76}, {0.22, 0.80}};
        for (const auto& pt : pts) {
            p.drawEllipse(QPointF(m + w * pt.x(), m + w * pt.y()), w * 0.085, w * 0.085);
        }
        break;
    }
    case GlyphId::Probe: {
        p.drawEllipse(QPointF(cx, cy), w * 0.28, w * 0.28);
        p.setPen(accentPen);
        p.drawLine(QPointF(cx, m + w * 0.04), QPointF(cx, m + w * 0.96));
        p.drawLine(QPointF(m + w * 0.04, cy), QPointF(m + w * 0.96, cy));
        break;
    }
    case GlyphId::Plot:
    case GlyphId::Monitor: {
        p.drawLine(QPointF(m + w * 0.12, m + w * 0.10), QPointF(m + w * 0.12, m + w * 0.88));
        p.drawLine(QPointF(m + w * 0.12, m + w * 0.88), QPointF(m + w * 0.92, m + w * 0.88));
        p.setPen(accentPen);
        QPainterPath line;
        line.moveTo(m + w * 0.18, m + w * 0.72);
        line.lineTo(m + w * 0.40, m + w * 0.42);
        line.lineTo(m + w * 0.62, m + w * 0.56);
        line.lineTo(m + w * 0.88, m + w * 0.20);
        p.drawPath(line);
        break;
    }
    case GlyphId::Spreadsheet: {
        p.drawRect(QRectF(m + w * 0.10, m + w * 0.14, w * 0.80, w * 0.72));
        p.drawLine(QPointF(m + w * 0.10, m + w * 0.38), QPointF(m + w * 0.90, m + w * 0.38));
        p.drawLine(QPointF(m + w * 0.10, m + w * 0.62), QPointF(m + w * 0.90, m + w * 0.62));
        p.drawLine(QPointF(m + w * 0.44, m + w * 0.14), QPointF(m + w * 0.44, m + w * 0.86));
        break;
    }
    case GlyphId::Geometry:
    case GlyphId::Region: {
        p.drawRect(QRectF(m + w * 0.14, m + w * 0.28, w * 0.54, w * 0.54));
        p.setPen(accentPen);
        p.drawRect(QRectF(m + w * 0.32, m + w * 0.14, w * 0.54, w * 0.54));
        break;
    }
    case GlyphId::Continua:
    case GlyphId::Physics: {
        p.setPen(accentPen);
        p.drawEllipse(QRectF(m + w * 0.14, m + w * 0.30, w * 0.72, w * 0.40));
        p.setPen(pen);
        p.drawEllipse(QRectF(m + w * 0.30, m + w * 0.14, w * 0.40, w * 0.72));
        p.setBrush(accent);
        p.drawEllipse(QPointF(cx, cy), w * 0.08, w * 0.08);
        break;
    }
    case GlyphId::Mesh: {
        p.drawRect(QRectF(m + w * 0.10, m + w * 0.10, w * 0.80, w * 0.80));
        p.drawLine(QPointF(cx, m + w * 0.10), QPointF(cx, m + w * 0.90));
        p.drawLine(QPointF(m + w * 0.10, cy), QPointF(m + w * 0.90, cy));
        p.setPen(accentPen);
        p.drawLine(QPointF(m + w * 0.10, m + w * 0.70), QPointF(m + w * 0.90, m + w * 0.70));
        break;
    }
    case GlyphId::Boundary: {
        p.drawRect(QRectF(m + w * 0.14, m + w * 0.14, w * 0.72, w * 0.72));
        p.setPen(QPen(accent, stroke * 1.4));
        p.drawLine(QPointF(m + w * 0.14, m + w * 0.14), QPointF(m + w * 0.14, m + w * 0.86));
        break;
    }
    case GlyphId::Solver: {
        p.drawEllipse(QRectF(m + w * 0.24, m + w * 0.24, w * 0.52, w * 0.52));
        for (int k = 0; k < 8; ++k) {
            const qreal a = k * 3.141592653589793 / 4.0;
            p.drawLine(QPointF(cx + std::cos(a) * w * 0.28, cy + std::sin(a) * w * 0.28),
                       QPointF(cx + std::cos(a) * w * 0.44, cy + std::sin(a) * w * 0.44));
        }
        break;
    }
    case GlyphId::Scene: {
        p.drawRect(QRectF(m + w * 0.08, m + w * 0.16, w * 0.84, w * 0.68));
        p.setPen(accentPen);
        p.drawEllipse(QPointF(m + w * 0.34, m + w * 0.40), w * 0.10, w * 0.10);
        p.drawLine(QPointF(m + w * 0.16, m + w * 0.76), QPointF(m + w * 0.46, m + w * 0.52));
        p.drawLine(QPointF(m + w * 0.46, m + w * 0.52), QPointF(m + w * 0.82, m + w * 0.76));
        break;
    }
    case GlyphId::Plugin: {
        p.setPen(accentPen);
        p.drawRoundedRect(QRectF(m + w * 0.16, m + w * 0.26, w * 0.68, w * 0.56), 2.5, 2.5);
        p.drawLine(QPointF(m + w * 0.34, m + w * 0.10), QPointF(m + w * 0.34, m + w * 0.26));
        p.drawLine(QPointF(m + w * 0.66, m + w * 0.10), QPointF(m + w * 0.66, m + w * 0.26));
        break;
    }
    case GlyphId::HpcExport: {
        p.drawRect(QRectF(m + w * 0.16, m + w * 0.12, w * 0.68, w * 0.22));
        p.drawRect(QRectF(m + w * 0.16, m + w * 0.40, w * 0.68, w * 0.22));
        p.setPen(accentPen);
        p.drawRect(QRectF(m + w * 0.16, m + w * 0.68, w * 0.68, w * 0.22));
        break;
    }
    case GlyphId::Update: {
        p.setPen(accentPen);
        p.drawArc(QRectF(m + w * 0.14, m + w * 0.14, w * 0.72, w * 0.72), 30 * 16, 290 * 16);
        p.drawLine(QPointF(m + w * 0.80, m + w * 0.24), QPointF(m + w * 0.86, m + w * 0.42));
        p.drawLine(QPointF(m + w * 0.80, m + w * 0.24), QPointF(m + w * 0.62, m + w * 0.30));
        break;
    }
    case GlyphId::Settings: {
        p.drawEllipse(QRectF(m + w * 0.30, m + w * 0.30, w * 0.40, w * 0.40));
        for (int k = 0; k < 6; ++k) {
            const qreal a = k * 3.141592653589793 / 3.0;
            p.drawLine(QPointF(cx + std::cos(a) * w * 0.24, cy + std::sin(a) * w * 0.24),
                       QPointF(cx + std::cos(a) * w * 0.44, cy + std::sin(a) * w * 0.44));
        }
        break;
    }
    case GlyphId::BatchQueue: {
        p.drawRect(QRectF(m + w * 0.10, m + w * 0.14, w * 0.56, w * 0.48));
        p.setPen(accentPen);
        p.drawRect(QRectF(m + w * 0.34, m + w * 0.38, w * 0.56, w * 0.48));
        break;
    }
    case GlyphId::CollapseLeft: {
        p.drawRect(QRectF(m + w * 0.10, m + w * 0.14, w * 0.80, w * 0.72));
        p.drawLine(QPointF(m + w * 0.38, m + w * 0.14), QPointF(m + w * 0.38, m + w * 0.86));
        break;
    }
    case GlyphId::ToggleConsole: {
        p.drawRect(QRectF(m + w * 0.10, m + w * 0.14, w * 0.80, w * 0.72));
        p.drawLine(QPointF(m + w * 0.10, m + w * 0.60), QPointF(m + w * 0.90, m + w * 0.60));
        break;
    }
    case GlyphId::WinMinimize: {
        p.drawLine(QPointF(m + w * 0.14, cy + w * 0.10), QPointF(m + w * 0.86, cy + w * 0.10));
        break;
    }
    case GlyphId::WinMaximize: {
        p.drawRect(QRectF(m + w * 0.18, m + w * 0.18, w * 0.64, w * 0.64));
        break;
    }
    case GlyphId::WinRestore: {
        p.drawRect(QRectF(m + w * 0.14, m + w * 0.28, w * 0.54, w * 0.54));
        p.drawLine(QPointF(m + w * 0.32, m + w * 0.28), QPointF(m + w * 0.32, m + w * 0.14));
        p.drawLine(QPointF(m + w * 0.32, m + w * 0.14), QPointF(m + w * 0.86, m + w * 0.14));
        p.drawLine(QPointF(m + w * 0.86, m + w * 0.14), QPointF(m + w * 0.86, m + w * 0.68));
        p.drawLine(QPointF(m + w * 0.86, m + w * 0.68), QPointF(m + w * 0.68, m + w * 0.68));
        break;
    }
    case GlyphId::WinClose: {
        p.drawLine(QPointF(m + w * 0.20, m + w * 0.20), QPointF(m + w * 0.80, m + w * 0.80));
        p.drawLine(QPointF(m + w * 0.80, m + w * 0.20), QPointF(m + w * 0.20, m + w * 0.80));
        break;
    }
    }

    return pm;
}

QIcon VectorIcons::icon(const GlyphId id, const QColor& primary, const QColor& accent, const int size) {
    QIcon ic;
    ic.addPixmap(pixmap(id, size, primary, accent));
    return ic;
}

QPixmap VectorIcons::appLogoBanner(const int width, const int height, const QColor& foreground, const QColor& accent) {
    QPixmap pm(width, height);
    pm.fill(Qt::transparent);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);
    const int iconSize = std::min(width, height);
    p.drawPixmap(0, (height - iconSize) / 2, pixmap(GlyphId::AppLogo, iconSize, foreground, accent));
    return pm;
}

} // namespace coollbm::gui
