#pragma once

#include <QColor>
#include <QJsonArray>
#include <QJsonObject>
#include <QString>

#include <cmath>

namespace coollbm::gui {

struct LegendFontOptions {
    QString family = QStringLiteral("Arial");
    int size = 18;
    QColor color = QColor(0, 0, 0);
    double opacity = 1.0;
    bool bold = false;
    bool italic = false;
    bool shadow = false;

    bool operator==(const LegendFontOptions& other) const {
        return family == other.family &&
               size == other.size &&
               color == other.color &&
               std::abs(opacity - other.opacity) < 1.0e-9 &&
               bold == other.bold &&
               italic == other.italic &&
               shadow == other.shadow;
    }

    QJsonObject toJson() const {
        QJsonObject o;
        o.insert(QStringLiteral("family"), family);
        o.insert(QStringLiteral("size"), size);
        o.insert(QStringLiteral("color"), color.isValid() ? color.name(QColor::HexArgb) : QStringLiteral("#ff000000"));
        o.insert(QStringLiteral("opacity"), opacity);
        o.insert(QStringLiteral("bold"), bold);
        o.insert(QStringLiteral("italic"), italic);
        o.insert(QStringLiteral("shadow"), shadow);
        return o;
    }

    static LegendFontOptions fromJson(const QJsonObject& o, const LegendFontOptions& fallback = LegendFontOptions{}) {
        LegendFontOptions font = fallback;
        font.family = o.value(QStringLiteral("family")).toString(font.family);
        font.size = o.value(QStringLiteral("size")).toInt(font.size);
        const QColor c(o.value(QStringLiteral("color")).toString(font.color.name(QColor::HexArgb)));
        if (c.isValid()) font.color = c;
        font.opacity = o.value(QStringLiteral("opacity")).toDouble(font.opacity);
        font.bold = o.value(QStringLiteral("bold")).toBool(font.bold);
        font.italic = o.value(QStringLiteral("italic")).toBool(font.italic);
        font.shadow = o.value(QStringLiteral("shadow")).toBool(font.shadow);
        return font;
    }
};

struct LegendOptions {
    bool autoOrient = true;
    QString orientation = QStringLiteral("Vertical");
    QString windowLocation = QStringLiteral("Any Location");
    double position[2] = {0.890555, 0.0859649};
    QString title = QStringLiteral("Colors");
    bool titleEdited = false;
    QString componentTitle = QStringLiteral("Magnitude");
    QString componentFormat = QStringLiteral("Same line as title (space)");
    QString titleJustification = QStringLiteral("Centered");
    QString titleOrientation = QStringLiteral("Vertical");
    QString titlePosition = QStringLiteral("Left");
    int titlePadding = 50;
    LegendFontOptions titleFont = [] {
        LegendFontOptions options;
        options.size = 20;
        return options;
    }();
    LegendFontOptions textFont;
    int labelCount = 5;
    int colorBarThickness = 16;
    double colorBarLength = 0.33;
    bool drawBackground = false;
    QColor backgroundColor = QColor(128, 128, 128);
    int backgroundPadding = 2;
    bool drawScalarBarOutline = false;
    QColor scalarBarOutlineColor = QColor(255, 255, 255);
    double scalarBarOutlineThickness = 1.0;
    bool automaticLabelFormat = true;
    QString labelFormat = QStringLiteral("%-#6.3g");
    bool drawTickMarks = true;
    bool drawTickLabels = true;
    int tickLabelsPadding = 10;
    QString tickDirection = QStringLiteral("Outward");
    QColor tickColor = QColor(0, 0, 0);
    int tickLength = 7;
    bool useCustomLabels = false;
    bool addRangeLabels = true;
    QString rangeLabelFormat = QStringLiteral("%-#6.3g");
    bool drawDataRangeLabels = false;
    QString dataRangeLabelFormat = QStringLiteral("%-#6.1e");
    bool drawAnnotations = true;
    bool addRangeAnnotations = false;
    QColor belowRangeColor = QColor(0, 0, 0);
    QColor aboveRangeColor = QColor(255, 255, 255);
    bool automaticAnnotations = false;
    bool drawNanAnnotation = false;
    QString nanAnnotation = QStringLiteral("NaN");
    QColor nanColor = QColor(128, 128, 128);
    QString tickAnnotationPosition = QStringLiteral("Ticks left/bottom, annotations right/top");
    bool reverseLegend = false;

    QJsonObject toJson() const {
        auto colorStr = [](const QColor& c, const QString& fallback) {
            return c.isValid() ? c.name(QColor::HexArgb) : fallback;
        };
        QJsonObject o;
        o.insert(QStringLiteral("auto_orient"), autoOrient);
        o.insert(QStringLiteral("orientation"), orientation);
        o.insert(QStringLiteral("window_location"), windowLocation);
        o.insert(QStringLiteral("position"), QJsonArray{position[0], position[1]});
        o.insert(QStringLiteral("title"), title);
        o.insert(QStringLiteral("title_edited"), titleEdited);
        o.insert(QStringLiteral("component_title"), componentTitle);
        o.insert(QStringLiteral("component_format"), componentFormat);
        o.insert(QStringLiteral("title_justification"), titleJustification);
        o.insert(QStringLiteral("title_orientation"), titleOrientation);
        o.insert(QStringLiteral("title_position"), titlePosition);
        o.insert(QStringLiteral("title_padding"), titlePadding);
        o.insert(QStringLiteral("title_font"), titleFont.toJson());
        o.insert(QStringLiteral("text_font"), textFont.toJson());
        o.insert(QStringLiteral("label_count"), labelCount);
        o.insert(QStringLiteral("color_bar_thickness"), colorBarThickness);
        o.insert(QStringLiteral("color_bar_length"), colorBarLength);
        o.insert(QStringLiteral("draw_background"), drawBackground);
        o.insert(QStringLiteral("background_color"), colorStr(backgroundColor, QStringLiteral("#ff808080")));
        o.insert(QStringLiteral("background_padding"), backgroundPadding);
        o.insert(QStringLiteral("draw_scalar_bar_outline"), drawScalarBarOutline);
        o.insert(QStringLiteral("scalar_bar_outline_color"), colorStr(scalarBarOutlineColor, QStringLiteral("#ffffffff")));
        o.insert(QStringLiteral("scalar_bar_outline_thickness"), scalarBarOutlineThickness);
        o.insert(QStringLiteral("automatic_label_format"), automaticLabelFormat);
        o.insert(QStringLiteral("label_format"), labelFormat);
        o.insert(QStringLiteral("draw_tick_marks"), drawTickMarks);
        o.insert(QStringLiteral("draw_tick_labels"), drawTickLabels);
        o.insert(QStringLiteral("tick_labels_padding"), tickLabelsPadding);
        o.insert(QStringLiteral("tick_direction"), tickDirection);
        o.insert(QStringLiteral("tick_color"), colorStr(tickColor, QStringLiteral("#ff000000")));
        o.insert(QStringLiteral("tick_length"), tickLength);
        o.insert(QStringLiteral("use_custom_labels"), useCustomLabels);
        o.insert(QStringLiteral("add_range_labels"), addRangeLabels);
        o.insert(QStringLiteral("range_label_format"), rangeLabelFormat);
        o.insert(QStringLiteral("draw_data_range_labels"), drawDataRangeLabels);
        o.insert(QStringLiteral("data_range_label_format"), dataRangeLabelFormat);
        o.insert(QStringLiteral("draw_annotations"), drawAnnotations);
        o.insert(QStringLiteral("add_range_annotations"), addRangeAnnotations);
        o.insert(QStringLiteral("below_range_color"), colorStr(belowRangeColor, QStringLiteral("#ff000000")));
        o.insert(QStringLiteral("above_range_color"), colorStr(aboveRangeColor, QStringLiteral("#ffffffff")));
        o.insert(QStringLiteral("automatic_annotations"), automaticAnnotations);
        o.insert(QStringLiteral("draw_nan_annotation"), drawNanAnnotation);
        o.insert(QStringLiteral("nan_annotation"), nanAnnotation);
        o.insert(QStringLiteral("nan_color"), colorStr(nanColor, QStringLiteral("#ff808080")));
        o.insert(QStringLiteral("tick_position"), tickAnnotationPosition);
        o.insert(QStringLiteral("reverse_legend"), reverseLegend);
        return o;
    }

    static LegendOptions fromJson(const QJsonObject& o, const LegendOptions& fallback = LegendOptions{}) {
        auto colorFrom = [](const QJsonObject& obj, const QString& key, const QColor& def) {
            const QColor c(obj.value(key).toString(def.name(QColor::HexArgb)));
            return c.isValid() ? c : def;
        };
        LegendOptions legend = fallback;
        legend.autoOrient = o.value(QStringLiteral("auto_orient")).toBool(legend.autoOrient);
        legend.orientation = o.value(QStringLiteral("orientation")).toString(legend.orientation);
        legend.windowLocation = o.value(QStringLiteral("window_location")).toString(legend.windowLocation);
        const QJsonArray pos = o.value(QStringLiteral("position")).toArray();
        if (pos.size() >= 2) {
            legend.position[0] = pos.at(0).toDouble(legend.position[0]);
            legend.position[1] = pos.at(1).toDouble(legend.position[1]);
        }
        legend.title = o.value(QStringLiteral("title")).toString(legend.title);
        legend.titleEdited = o.value(QStringLiteral("title_edited")).toBool(legend.titleEdited);
        legend.componentTitle = o.value(QStringLiteral("component_title")).toString(legend.componentTitle);
        legend.componentFormat = o.value(QStringLiteral("component_format")).toString(legend.componentFormat);
        legend.titleJustification = o.value(QStringLiteral("title_justification")).toString(legend.titleJustification);
        legend.titleOrientation = o.value(QStringLiteral("title_orientation")).toString(
            o.value(QStringLiteral("horizontal_title")).toBool(false)
                ? QStringLiteral("Horizontal")
                : legend.titleOrientation);
        legend.titlePosition = o.value(QStringLiteral("title_position")).toString(
            legend.titleOrientation.compare(QStringLiteral("Horizontal"), Qt::CaseInsensitive) == 0
                ? QStringLiteral("Top")
                : legend.titlePosition);
        legend.titlePadding = o.value(QStringLiteral("title_padding")).toInt(legend.titlePadding);
        if (o.value(QStringLiteral("title_font")).isObject()) {
            legend.titleFont = LegendFontOptions::fromJson(o.value(QStringLiteral("title_font")).toObject(), legend.titleFont);
        }
        if (o.value(QStringLiteral("text_font")).isObject()) {
            legend.textFont = LegendFontOptions::fromJson(o.value(QStringLiteral("text_font")).toObject(), legend.textFont);
        }
        legend.labelCount = o.value(QStringLiteral("label_count")).toInt(legend.labelCount);
        legend.colorBarThickness = o.value(QStringLiteral("color_bar_thickness")).toInt(legend.colorBarThickness);
        legend.colorBarLength = o.value(QStringLiteral("color_bar_length")).toDouble(legend.colorBarLength);
        legend.drawBackground = o.value(QStringLiteral("draw_background")).toBool(legend.drawBackground);
        legend.backgroundColor = colorFrom(o, QStringLiteral("background_color"), legend.backgroundColor);
        legend.backgroundPadding = o.value(QStringLiteral("background_padding")).toInt(legend.backgroundPadding);
        legend.drawScalarBarOutline = o.value(QStringLiteral("draw_scalar_bar_outline")).toBool(legend.drawScalarBarOutline);
        legend.scalarBarOutlineColor = colorFrom(o, QStringLiteral("scalar_bar_outline_color"), legend.scalarBarOutlineColor);
        legend.scalarBarOutlineThickness = o.value(QStringLiteral("scalar_bar_outline_thickness")).toDouble(legend.scalarBarOutlineThickness);
        legend.automaticLabelFormat = o.value(QStringLiteral("automatic_label_format")).toBool(legend.automaticLabelFormat);
        legend.labelFormat = o.value(QStringLiteral("label_format")).toString(legend.labelFormat);
        legend.drawTickMarks = o.value(QStringLiteral("draw_tick_marks")).toBool(legend.drawTickMarks);
        legend.drawTickLabels = o.value(QStringLiteral("draw_tick_labels")).toBool(legend.drawTickLabels);
        legend.tickLabelsPadding = o.value(QStringLiteral("tick_labels_padding")).toInt(legend.tickLabelsPadding);
        legend.tickDirection = o.value(QStringLiteral("tick_direction")).toString(legend.tickDirection);
        legend.tickColor = colorFrom(o, QStringLiteral("tick_color"), legend.tickColor);
        legend.tickLength = o.value(QStringLiteral("tick_length")).toInt(legend.tickLength);
        legend.useCustomLabels = o.value(QStringLiteral("use_custom_labels")).toBool(legend.useCustomLabels);
        legend.addRangeLabels = o.value(QStringLiteral("add_range_labels")).toBool(legend.addRangeLabels);
        legend.rangeLabelFormat = o.value(QStringLiteral("range_label_format")).toString(legend.rangeLabelFormat);
        legend.drawDataRangeLabels = o.value(QStringLiteral("draw_data_range_labels")).toBool(legend.drawDataRangeLabels);
        legend.dataRangeLabelFormat = o.value(QStringLiteral("data_range_label_format")).toString(legend.dataRangeLabelFormat);
        legend.drawAnnotations = o.value(QStringLiteral("draw_annotations")).toBool(legend.drawAnnotations);
        legend.addRangeAnnotations = o.value(QStringLiteral("add_range_annotations")).toBool(legend.addRangeAnnotations);
        legend.belowRangeColor = colorFrom(o, QStringLiteral("below_range_color"), legend.belowRangeColor);
        legend.aboveRangeColor = colorFrom(o, QStringLiteral("above_range_color"), legend.aboveRangeColor);
        legend.automaticAnnotations = o.value(QStringLiteral("automatic_annotations")).toBool(legend.automaticAnnotations);
        legend.drawNanAnnotation = o.value(QStringLiteral("draw_nan_annotation")).toBool(legend.drawNanAnnotation);
        legend.nanAnnotation = o.value(QStringLiteral("nan_annotation")).toString(legend.nanAnnotation);
        legend.nanColor = colorFrom(o, QStringLiteral("nan_color"), legend.nanColor);
        legend.tickAnnotationPosition = o.value(QStringLiteral("tick_position")).toString(
            o.value(QStringLiteral("tick_annotation_position")).toString(legend.tickAnnotationPosition));
        legend.reverseLegend = o.value(QStringLiteral("reverse_legend")).toBool(legend.reverseLegend);
        return legend;
    }
};

} // namespace coollbm::gui
