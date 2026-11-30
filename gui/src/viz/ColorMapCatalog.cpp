#include "ColorMapCatalog.hpp"

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLinearGradient>
#include <QPainter>
#include <QtMath>

static void initCoolLbmResources() {
    Q_INIT_RESOURCE(resources);
}

namespace coollbm::gui {

ColorMapCatalog::ColorMapCatalog() {
    initCoolLbmResources();
    QFile res(QStringLiteral(":/coollbm/ColorMaps.json"));
    if (res.open(QIODevice::ReadOnly)) {
        int count = 0;
        QString err;
        loadJsonBytes(res.readAll(), count, err);
    }
    if (maps_.isEmpty()) {
        ColorMapDefinition fallback;
        fallback.name = QStringLiteral("Cool to Warm");
        fallback.colorSpace = QStringLiteral("Diverging");
        fallback.stops = {
            {0.0, 0.23, 0.30, 0.75},
            {0.5, 0.87, 0.87, 0.87},
            {1.0, 0.71, 0.02, 0.15}
        };
        maps_.append(fallback);
    }
}

ColorMapCatalog& ColorMapCatalog::instance() {
    static ColorMapCatalog catalog;
    return catalog;
}

bool ColorMapCatalog::loadJsonBytes(const QByteArray& data, int& importedCount, QString& error) {
    importedCount = 0;
    QJsonParseError jerr;
    const QJsonDocument doc = QJsonDocument::fromJson(data, &jerr);
    if (jerr.error != QJsonParseError::NoError || !doc.isArray()) {
        error = QStringLiteral("Invalid ParaView ColorMaps.json format: %1").arg(jerr.errorString());
        return false;
    }

    const QJsonArray arr = doc.array();
    for (const QJsonValue& val : arr) {
        if (!val.isObject()) continue;
        const QJsonObject obj = val.toObject();
        const QString name = obj.value(QStringLiteral("Name")).toString().trimmed();
        const QJsonArray pts = obj.value(QStringLiteral("RGBPoints")).toArray();
        if (name.isEmpty() || pts.size() < 8 || (pts.size() % 4) != 0) continue;

        ColorMapDefinition def;
        def.name = name;
        def.colorSpace = obj.value(QStringLiteral("ColorSpace")).toString(QStringLiteral("RGB"));

        double tMin = pts[0].toDouble();
        double tMax = pts[pts.size() - 4].toDouble();
        const double span = (tMax > tMin) ? (tMax - tMin) : 1.0;

        for (int i = 0; i + 3 < pts.size(); i += 4) {
            ColorStop s;
            s.t = qBound(0.0, (pts[i].toDouble() - tMin) / span, 1.0);
            s.r = qBound(0.0, pts[i + 1].toDouble(), 1.0);
            s.g = qBound(0.0, pts[i + 2].toDouble(), 1.0);
            s.b = qBound(0.0, pts[i + 3].toDouble(), 1.0);
            def.stops.append(s);
        }
        if (def.stops.size() < 2) continue;

        // Replace existing map of same name or append
        bool replaced = false;
        for (auto& existing : maps_) {
            if (existing.name.compare(def.name, Qt::CaseInsensitive) == 0) {
                existing = def;
                replaced = true;
                break;
            }
        }
        if (!replaced) maps_.append(def);
        ++importedCount;
    }
    return importedCount > 0;
}

bool ColorMapCatalog::importJsonFile(const QString& jsonPath, int& importedCount, QString& error) {
    QFile f(jsonPath);
    if (!f.open(QIODevice::ReadOnly)) {
        error = QStringLiteral("Cannot open color map file: %1").arg(jsonPath);
        return false;
    }
    return loadJsonBytes(f.readAll(), importedCount, error);
}

QStringList ColorMapCatalog::names() const {
    QStringList out;
    out.reserve(maps_.size());
    for (const auto& m : maps_) out.append(m.name);
    return out;
}

bool ColorMapCatalog::contains(const QString& name) const {
    for (const auto& m : maps_) {
        if (m.name.compare(name, Qt::CaseInsensitive) == 0) return true;
    }
    return false;
}

ColorMapDefinition ColorMapCatalog::definition(const QString& name) const {
    for (const auto& m : maps_) {
        if (m.name.compare(name, Qt::CaseInsensitive) == 0) return m;
    }
    return maps_.first();
}

vtkSmartPointer<vtkDiscretizableColorTransferFunction> ColorMapCatalog::buildLut(
    const QString& name,
    double minVal,
    double maxVal,
    bool inverted) const {
    const ColorMapDefinition def = definition(name);
    auto lut = vtkSmartPointer<vtkDiscretizableColorTransferFunction>::New();
    if (def.colorSpace.compare(QStringLiteral("Diverging"), Qt::CaseInsensitive) == 0) {
        lut->SetColorSpaceToDiverging();
    } else if (def.colorSpace.compare(QStringLiteral("Lab"), Qt::CaseInsensitive) == 0) {
        lut->SetColorSpaceToLab();
    } else if (def.colorSpace.compare(QStringLiteral("HSV"), Qt::CaseInsensitive) == 0) {
        lut->SetColorSpaceToHSV();
    } else {
        lut->SetColorSpaceToRGB();
    }

    if (maxVal <= minVal) {
        maxVal = minVal + 1.0e-6;
    }
    const double span = maxVal - minVal;
    for (const auto& s : def.stops) {
        const double t = inverted ? (1.0 - s.t) : s.t;
        lut->AddRGBPoint(minVal + t * span, s.r, s.g, s.b);
    }
    lut->SetNanColor(0.5, 0.5, 0.5);
    lut->Build();
    return lut;
}

QPixmap ColorMapCatalog::previewPixmap(const QString& name, int width, int height) const {
    QPixmap pm(qMax(16, width), qMax(8, height));
    pm.fill(Qt::transparent);
    const ColorMapDefinition def = definition(name);

    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);
    QLinearGradient grad(0.0, 0.0, static_cast<double>(pm.width()), 0.0);
    for (const auto& s : def.stops) {
        grad.setColorAt(qBound(0.0, s.t, 1.0), QColor::fromRgbF(s.r, s.g, s.b));
    }
    p.fillRect(pm.rect().adjusted(0, 1, 0, -1), grad);
    p.setPen(QColor(0, 0, 0, 70));
    p.drawRect(pm.rect().adjusted(0, 1, -1, -2));
    return pm;
}

ColorMapItemDelegate::ColorMapItemDelegate(QObject* parent)
    : QStyledItemDelegate(parent) {}

void ColorMapItemDelegate::paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const {
    painter->save();
    if (option.state & QStyle::State_Selected) {
        painter->fillRect(option.rect, option.palette.highlight());
    } else {
        painter->fillRect(option.rect, option.palette.base());
    }

    const QString name = index.data(Qt::DisplayRole).toString();
    const QRect r = option.rect.adjusted(6, 3, -6, -3);
    const int swatchW = qBound(48, r.width() / 3, 92);
    const QRect swatchRect(r.left(), r.top() + 2, swatchW, r.height() - 4);
    const QPixmap swatch = ColorMapCatalog::instance().previewPixmap(name, swatchRect.width(), swatchRect.height());
    painter->drawPixmap(swatchRect.topLeft(), swatch);

    const QRect textRect(swatchRect.right() + 8, r.top(), r.width() - swatchW - 8, r.height());
    painter->setPen((option.state & QStyle::State_Selected)
                        ? option.palette.highlightedText().color()
                        : option.palette.text().color());
    painter->drawText(textRect, Qt::AlignVCenter | Qt::AlignLeft, name);
    painter->restore();
}

QSize ColorMapItemDelegate::sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const {
    QSize s = QStyledItemDelegate::sizeHint(option, index);
    s.setHeight(qMax(24, s.height() + 4));
    return s;
}

} // namespace coollbm::gui
