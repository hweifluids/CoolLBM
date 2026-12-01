#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include "ThemeManager.hpp"

#include <QApplication>
#include <QDir>
#include <QFile>
#include <QPainter>
#include <QPalette>
#include <QPixmap>
#include <QStandardPaths>
#include <QStyleFactory>

namespace coollbm::gui {

namespace {

QString colorCss(const QColor& c) {
    if (c.alpha() < 255) {
        return QStringLiteral("rgba(%1, %2, %3, %4)")
            .arg(c.red())
            .arg(c.green())
            .arg(c.blue())
            .arg(QString::number(c.alphaF(), 'f', 3));
    }
    return c.name(QColor::HexRgb);
}

QColor blend(const QColor& a, const QColor& b, const qreal t) {
    const qreal u = std::clamp(t, 0.0, 1.0);
    return QColor::fromRgbF(
        a.redF() + (b.redF() - a.redF()) * u,
        a.greenF() + (b.greenF() - a.greenF()) * u,
        a.blueF() + (b.blueF() - a.blueF()) * u,
        1.0);
}

QString ensureComboChevronPng(const bool lightGlyph) {
    const QString cacheDir = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
    QDir().mkpath(cacheDir);
    const QString path = QDir(cacheDir).filePath(
        lightGlyph ? QStringLiteral("combo_down_light_v2.png")
                   : QStringLiteral("combo_down_dark_v2.png"));
    if (!QFile::exists(path)) {
        QPixmap pm(16, 10);
        pm.fill(Qt::transparent);
        QPainter p(&pm);
        p.setRenderHint(QPainter::Antialiasing, true);
        QPen pen(lightGlyph ? QColor(218, 226, 234) : QColor(62, 78, 92), 1.8,
                 Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
        p.setPen(pen);
        p.drawLine(QPointF(3.0, 2.8), QPointF(8.0, 7.6));
        p.drawLine(QPointF(8.0, 7.6), QPointF(13.0, 2.8));
        pm.save(path, "PNG");
    }
    return QDir::fromNativeSeparators(path);
}

QString ensureSpinArrowPng(const bool up, const bool lightGlyph) {
    const QString cacheDir = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
    QDir().mkpath(cacheDir);
    const QString path = QDir(cacheDir).filePath(
        QStringLiteral("spin_%1_%2_v2.png")
            .arg(up ? QStringLiteral("up") : QStringLiteral("down"),
                 lightGlyph ? QStringLiteral("light") : QStringLiteral("dark")));
    if (!QFile::exists(path)) {
        QPixmap pm(14, 10);
        pm.fill(Qt::transparent);
        QPainter p(&pm);
        p.setRenderHint(QPainter::Antialiasing, true);
        QPen pen(lightGlyph ? QColor(206, 216, 226) : QColor(74, 92, 104), 1.5,
                 Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
        p.setPen(pen);
        if (up) {
            p.drawLine(QPointF(3.5, 6.8), QPointF(7.0, 3.0));
            p.drawLine(QPointF(7.0, 3.0), QPointF(10.5, 6.8));
        } else {
            p.drawLine(QPointF(3.5, 3.2), QPointF(7.0, 7.0));
            p.drawLine(QPointF(7.0, 7.0), QPointF(10.5, 3.2));
        }
        pm.save(path, "PNG");
    }
    return QDir::fromNativeSeparators(path);
}

QString ensureCheckIndicatorPng(const QString& key,
                                const QColor& fill,
                                const QColor& border,
                                const QColor& mark,
                                const bool checked,
                                const bool isRadio) {
    const QString cacheDir = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
    QDir().mkpath(cacheDir);
    const QString path = QDir(cacheDir).filePath(QStringLiteral("ind_%1_v3.png").arg(key));
    if (!QFile::exists(path)) {
        QPixmap pm(26, 26);
        pm.fill(Qt::transparent);
        QPainter p(&pm);
        p.setRenderHint(QPainter::Antialiasing, true);
        const QRectF box(2.0, 2.0, 22.0, 22.0);
        p.setPen(QPen(border, 2.0));
        p.setBrush(fill);
        if (isRadio) {
            p.drawEllipse(box);
            if (checked) {
                p.setPen(Qt::NoPen);
                p.setBrush(mark);
                p.drawEllipse(QRectF(7.5, 7.5, 11.0, 11.0));
            }
        } else {
            p.drawRoundedRect(box, 2.5, 2.5);
            if (checked) {
                QPen ck(mark, 3.0, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
                p.setPen(ck);
                p.drawLine(QPointF(6.6, 13.4), QPointF(10.8, 17.6));
                p.drawLine(QPointF(10.8, 17.6), QPointF(19.4, 8.4));
            }
        }
        pm.save(path, "PNG");
    }
    return QDir::fromNativeSeparators(path);
}

QString ensureTabClosePng(const bool lightGlyph, const bool hover) {
    const QString cacheDir = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
    QDir().mkpath(cacheDir);
    const QString path = QDir(cacheDir).filePath(
        QStringLiteral("tab_close_%1_%2_v2.png")
            .arg(lightGlyph ? QStringLiteral("light") : QStringLiteral("dark"),
                 hover ? QStringLiteral("hover") : QStringLiteral("idle")));
    if (!QFile::exists(path)) {
        QPixmap pm(24, 24);
        pm.fill(Qt::transparent);
        QPainter p(&pm);
        p.setRenderHint(QPainter::Antialiasing, true);
        if (hover) {
            p.setPen(Qt::NoPen);
            p.setBrush(lightGlyph ? QColor(255, 255, 255, 40) : QColor(0, 0, 0, 26));
            p.drawRoundedRect(QRectF(1.0, 1.0, 22.0, 22.0), 4.0, 4.0);
        }
        QColor stroke = lightGlyph ? (hover ? QColor(242, 246, 250) : QColor(172, 184, 196))
                                   : (hover ? QColor(32, 55, 67) : QColor(108, 126, 138));
        p.setPen(QPen(stroke, 2.4, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(QPointF(7.2, 7.2), QPointF(16.8, 16.8));
        p.drawLine(QPointF(16.8, 7.2), QPointF(7.2, 16.8));
        pm.save(path, "PNG");
    }
    return QDir::fromNativeSeparators(path);
}

} // namespace

QVector<ThemeMode> ThemeManager::allThemes() {
    return {
        ThemeMode::Siemens,
        ThemeMode::LightDefault,
        ThemeMode::DarkDefault,
        ThemeMode::White,
        ThemeMode::Black,
        ThemeMode::Pink,
        ThemeMode::Green,
        ThemeMode::Frieren,
        ThemeMode::Himmel,
    };
}

ThemeSpec ThemeManager::spec(const ThemeMode mode) {
    switch (mode) {
    case ThemeMode::LightDefault:
        return {mode, "Light (Default)", "light_default",
                QColor(224, 229, 235), QColor(31, 40, 49), QColor(246, 248, 250), QColor(233, 238, 242),
                QColor(248, 250, 252), QColor(31, 40, 49), QColor(31, 40, 49), QColor(218, 225, 231),
                QColor(31, 40, 49), QColor(255, 255, 255), QColor(77, 116, 156), QColor(250, 251, 252),
                QColor(58, 97, 138), QColor(77, 116, 156), QColor(128, 136, 144), QColor(128, 136, 144),
                QColor(216, 222, 228), QColor(170, 181, 192), QColor(147, 161, 175), QColor(199, 211, 222),
                QColor(183, 196, 208), QColor(207, 216, 225), QColor(214, 221, 229), QColor(198, 210, 220),
                QColor(188, 200, 210), QColor(91, 133, 175), QColor(98, 112, 125), QColor(155, 165, 173),
                QColor(218, 236, 240), QColor(94, 127, 157)};
    case ThemeMode::DarkDefault:
        return {mode, "Dark (Default)", "dark_default",
                QColor(19, 27, 36), QColor(216, 224, 232), QColor(12, 18, 25), QColor(25, 34, 45),
                QColor(31, 45, 58), QColor(220, 228, 235), QColor(213, 221, 229), QColor(26, 36, 48),
                QColor(216, 224, 232), QColor(245, 245, 245), QColor(73, 116, 161), QColor(246, 248, 250),
                QColor(128, 170, 214), QColor(73, 116, 161), QColor(114, 124, 136), QColor(114, 124, 136),
                QColor(23, 33, 43), QColor(48, 64, 80), QColor(64, 81, 98), QColor(47, 67, 87),
                QColor(30, 43, 56), QColor(34, 49, 66), QColor(26, 37, 48), QColor(44, 65, 85),
                QColor(34, 48, 66), QColor(91, 133, 175), QColor(143, 156, 167), QColor(120, 129, 139),
                QColor(55, 82, 107), QColor(91, 133, 175)};
    case ThemeMode::White:
        return {mode, "White", "white",
                QColor(255, 255, 255), QColor(34, 39, 46), QColor(255, 255, 255), QColor(248, 249, 251),
                QColor(255, 255, 255), QColor(34, 39, 46), QColor(34, 39, 46), QColor(248, 249, 251),
                QColor(34, 39, 46), QColor(255, 255, 255), QColor(67, 102, 146), QColor(255, 255, 255),
                QColor(67, 102, 146), QColor(67, 102, 146), QColor(154, 160, 167), QColor(154, 160, 167),
                QColor(246, 247, 249), QColor(204, 210, 217), QColor(194, 201, 210), QColor(239, 243, 247),
                QColor(226, 232, 239), QColor(241, 244, 247), QColor(246, 247, 249), QColor(235, 239, 244),
                QColor(219, 225, 231), QColor(79, 118, 164), QColor(122, 132, 142), QColor(171, 176, 182),
                QColor(226, 236, 245), QColor(79, 118, 164)};
    case ThemeMode::Black:
        return {mode, "Black", "black",
                QColor(10, 10, 12), QColor(229, 232, 236), QColor(18, 19, 22), QColor(28, 30, 35),
                QColor(26, 27, 31), QColor(229, 232, 236), QColor(229, 232, 236), QColor(24, 25, 29),
                QColor(229, 232, 236), QColor(255, 255, 255), QColor(88, 145, 209), QColor(255, 255, 255),
                QColor(129, 181, 237), QColor(88, 145, 209), QColor(110, 119, 131), QColor(110, 119, 131),
                QColor(14, 15, 18), QColor(53, 57, 64), QColor(70, 74, 81), QColor(40, 44, 51),
                QColor(22, 24, 28), QColor(28, 30, 36), QColor(18, 20, 24), QColor(37, 40, 47),
                QColor(35, 38, 45), QColor(88, 145, 209), QColor(132, 141, 150), QColor(106, 111, 118),
                QColor(34, 55, 79), QColor(88, 145, 209)};
    case ThemeMode::Pink:
        return {mode, "Pink", "pink",
                QColor(248, 238, 243), QColor(74, 43, 57), QColor(255, 250, 252), QColor(247, 238, 242),
                QColor(255, 249, 252), QColor(74, 43, 57), QColor(74, 43, 57), QColor(241, 225, 232),
                QColor(74, 43, 57), QColor(255, 255, 255), QColor(194, 103, 138), QColor(255, 252, 254),
                QColor(166, 87, 119), QColor(194, 103, 138), QColor(166, 144, 154), QColor(166, 144, 154),
                QColor(243, 228, 235), QColor(214, 186, 197), QColor(199, 168, 182), QColor(233, 210, 221),
                QColor(223, 193, 206), QColor(234, 214, 223), QColor(239, 221, 229), QColor(226, 198, 211),
                QColor(213, 190, 202), QColor(194, 103, 138), QColor(143, 106, 120), QColor(186, 165, 174),
                QColor(243, 216, 226), QColor(194, 103, 138)};
    case ThemeMode::Green:
        return {mode, "Green", "green",
                QColor(234, 242, 235), QColor(40, 61, 48), QColor(248, 251, 248), QColor(237, 244, 238),
                QColor(248, 251, 248), QColor(40, 61, 48), QColor(40, 61, 48), QColor(223, 234, 224),
                QColor(40, 61, 48), QColor(255, 255, 255), QColor(87, 145, 108), QColor(250, 252, 250),
                QColor(78, 128, 96), QColor(87, 145, 108), QColor(132, 145, 136), QColor(132, 145, 136),
                QColor(228, 237, 229), QColor(181, 199, 185), QColor(157, 180, 163), QColor(209, 225, 212),
                QColor(192, 212, 197), QColor(211, 226, 214), QColor(218, 229, 220), QColor(200, 216, 203),
                QColor(189, 206, 192), QColor(87, 145, 108), QColor(110, 128, 117), QColor(157, 170, 160),
                QColor(214, 232, 218), QColor(87, 145, 108)};
    case ThemeMode::Siemens:
        return {mode, "Siemens", "siemens",
                QColor("#f3f5f7"), QColor("#1f2d36"), QColor("#ffffff"), QColor("#f7fafb"),
                QColor("#ffffff"), QColor("#1f2d36"), QColor("#1f2d36"), QColor("#f4f6f8"),
                QColor("#1f2d36"), QColor("#ffffff"), QColor("#006486"), QColor("#ffffff"),
                QColor("#006486"), QColor("#006486"), QColor("#8c99a2"), QColor("#8c99a2"),
                QColor("#ffffff"), QColor("#bfc6cc"), QColor("#b5bec4"), QColor("#e8f3f7"),
                QColor("#d5eaf1"), QColor("#f7f8f9"), QColor("#ffffff"), QColor("#ffffff"),
                QColor("#d2d7dc"), QColor("#006486"), QColor("#5d6d76"), QColor("#b8c1c7"),
                QColor("#d6ebf2"), QColor("#006486")};
    case ThemeMode::Frieren:
        return {mode, "Frieren", "frieren",
                QColor("#ece5d7"), QColor("#3f3124"), QColor("#f4f1e8"), QColor("#ebe3d4"),
                QColor("#fbf7ef"), QColor("#3f3124"), QColor("#3f3124"), QColor("#e6ddcc"),
                QColor("#3f3124"), QColor("#ffffff"), QColor("#c8a45a"), QColor("#2f2419"),
                QColor("#8e6f32"), QColor("#8e2a2b"), QColor("#9f907b"), QColor("#9f907b"),
                QColor("#e7dece"), QColor("#c7b79c"), QColor("#bca98a"), QColor("#c8a45a"),
                QColor("#b69047"), QColor("#e7dece"), QColor("#e5dac6"), QColor("#f4f1e8"),
                QColor("#d3c8b5"), QColor("#c8a45a"), QColor("#8a7760"), QColor("#9d8a73"),
                QColor("#c8a45a"), QColor("#c8a45a")};
    case ThemeMode::Himmel:
        return {mode, "Himmel", "himmel",
                QColor("#f4f0e6"), QColor("#243b63"), QColor("#fbf8f1"), QColor("#edf1f5"),
                QColor("#f7f4ed"), QColor("#243b63"), QColor("#243b63"), QColor("#e2e7ee"),
                QColor("#243b63"), QColor("#f4f0e6"), QColor("#2e5fa8"), QColor("#f4f0e6"),
                QColor("#2e5fa8"), QColor("#d3b25b"), QColor("#8f98a6"), QColor("#8f98a6"),
                QColor("#e8ecf1"), QColor("#b9bec8"), QColor("#a8b2c0"), QColor("#eef5fd"),
                QColor("#d7e7f8"), QColor("#ece8df"), QColor("#f4f0e6"), QColor("#d9dee7"),
                QColor("#2e5fa8"), QColor("#6e7b93"), QColor("#8d98aa"), QColor("#dbe8f8"),
                QColor("#2e5fa8"), QColor("#2e5fa8")};
    }
    return spec(ThemeMode::Siemens);
}

QColor ThemeManager::titleBarBase(const ThemeMode mode) {
    switch (mode) {
    case ThemeMode::LightDefault: return QColor("#356eab");
    case ThemeMode::DarkDefault:  return QColor("#2d5f96");
    case ThemeMode::White:        return QColor("#3c78b5");
    case ThemeMode::Black:        return QColor("#000000");
    case ThemeMode::Pink:         return QColor("#b75d84");
    case ThemeMode::Green:        return QColor("#4a8f62");
    case ThemeMode::Siemens:      return QColor(0, 100, 134);
    case ThemeMode::Frieren:      return QColor("#c8a45a");
    case ThemeMode::Himmel:       return QColor("#2e5fa8");
    }
    return QColor(0, 100, 135);
}

QColor ThemeManager::titleBarHover(const ThemeMode mode) {
    if (mode == ThemeMode::Black) return QColor("#181b20");
    if (mode == ThemeMode::Frieren) return QColor("#6b4f3a");
    if (mode == ThemeMode::Himmel) return QColor("#3d73bd");
    return titleBarBase(mode).lighter(116);
}

QColor ThemeManager::titleBarPressed(const ThemeMode mode) {
    if (mode == ThemeMode::Black) return QColor("#282c34");
    if (mode == ThemeMode::Frieren) return QColor("#5a412e");
    if (mode == ThemeMode::Himmel) return QColor("#244a83");
    return titleBarBase(mode).darker(114);
}

QColor ThemeManager::panelBorder(const ThemeSpec& s) {
    return blend(s.inputBorder, s.splitter, s.window.lightnessF() < 0.5 ? 0.55 : 0.35);
}

QColor ThemeManager::windowBorder(const ThemeSpec& s) {
    const bool dark = s.window.lightnessF() < 0.5;
    const QColor contrast = blend(s.window, dark ? QColor("#ffffff") : QColor("#000000"), dark ? 0.32 : 0.22);
    return blend(contrast, s.link, 0.18);
}

QColor ThemeManager::contrastTextOn(const QColor& bg) {
    return bg.lightnessF() < 0.52 ? QColor("#ffffff") : QColor("#1f2b35");
}

ThemeMode ThemeManager::fromStorageKey(const QString& key) {
    const QString k = key.trimmed().toLower();
    for (const ThemeMode m : allThemes()) {
        const ThemeSpec s = spec(m);
        if (k == s.storageKey || k == s.displayName.toLower()) return m;
    }
    return ThemeMode::Siemens;
}

int ThemeManager::mainFontPx(const FontDensity preset) {
    switch (preset) {
    case FontDensity::Compact: return 11;
    case FontDensity::Small:   return 12;
    case FontDensity::Normal:  return 13;
    case FontDensity::Large:   return 15;
    }
    return 13;
}

QString ThemeManager::fontDensityName(const FontDensity preset) {
    switch (preset) {
    case FontDensity::Compact: return QStringLiteral("Compact (11px)");
    case FontDensity::Small:   return QStringLiteral("Small (12px)");
    case FontDensity::Normal:  return QStringLiteral("Normal (13px)");
    case FontDensity::Large:   return QStringLiteral("Large (15px)");
    }
    return QStringLiteral("Normal (13px)");
}

QPalette ThemeManager::buildPalette(const ThemeSpec& s) {
    QPalette pal;
    pal.setColor(QPalette::Window, s.window);
    pal.setColor(QPalette::WindowText, s.windowText);
    pal.setColor(QPalette::Base, s.base);
    pal.setColor(QPalette::AlternateBase, s.alternateBase);
    pal.setColor(QPalette::ToolTipBase, s.tooltipBase);
    pal.setColor(QPalette::ToolTipText, s.tooltipText);
    pal.setColor(QPalette::Text, s.text);
    pal.setColor(QPalette::Button, s.button);
    pal.setColor(QPalette::ButtonText, s.buttonText);
    pal.setColor(QPalette::BrightText, s.brightText);
    pal.setColor(QPalette::Highlight, s.highlight);
    pal.setColor(QPalette::HighlightedText, s.highlightedText);
    pal.setColor(QPalette::Link, s.link);
    pal.setColor(QPalette::LinkVisited, s.visitedLink);
    pal.setColor(QPalette::Disabled, QPalette::Text, s.disabledText);
    pal.setColor(QPalette::Disabled, QPalette::WindowText, s.disabledText);
    pal.setColor(QPalette::Disabled, QPalette::ButtonText, s.disabledButtonText);
    return pal;
}

QString ThemeManager::buildStyleSheet(const ThemeMode mode, const FontDensity density) {
    const ThemeSpec s = spec(mode);
    const bool isDark = s.base.lightnessF() < 0.45;
    const int mainPx = mainFontPx(density);
    const int consolePx = std::max(10, mainPx - 1);
    const int statusPx = std::max(10, mainPx - 2);
    const int brandPx = mainPx + 2;
    const int ctrlH = std::max(20, mainPx + 7);
    const int headerH = std::max(26, mainPx + 13);

    const QColor pBorder = (mode == ThemeMode::Siemens)
        ? QColor("#c6ccd1")
        : panelBorder(s);
    const QColor softBorder = blend(s.base, pBorder, isDark ? 0.56 : 0.50);
    const QColor gridLine = (mode == ThemeMode::Siemens)
        ? QColor("#e4e4e4")
        : blend(s.base, pBorder, isDark ? 0.38 : 0.34);
    const QColor tabBorder = blend(s.base, pBorder, isDark ? 0.65 : 0.55);
    const QColor winBorder = windowBorder(s);
    const QColor titleBase = titleBarBase(mode);
    const QColor titleHov = titleBarHover(mode);
    const QColor titlePrs = titleBarPressed(mode);
    const QColor titleTxt = contrastTextOn(titleBase);
    const QColor dockTitleColor = isDark ? s.text : s.link;
    const QColor ellipsisBg = isDark ? blend(s.base, QColor("#ffffff"), 0.08) : QColor("#f4f5f6");
    const QColor ellipsisBorder = isDark ? blend(s.inputBorder, QColor("#ffffff"), 0.22) : QColor("#bec4c9");

    const QString chevronPath = ensureComboChevronPng(isDark);
    const QString spinUpPath = ensureSpinArrowPng(true, isDark);
    const QString spinDownPath = ensureSpinArrowPng(false, isDark);
    const QString closeIdlePath = ensureTabClosePng(isDark, false);
    const QString closeHoverPath = ensureTabClosePng(isDark, true);

    const QString themeTag = s.storageKey;
    const QColor chkCheckMark = contrastTextOn(s.highlight);
    const QColor chkOffFill = isDark ? blend(s.base, QColor("#ffffff"), 0.07) : s.base;
    const QColor chkOffBorder = isDark
        ? blend(s.inputBorder, QColor("#ffffff"), 0.38)
        : QColor("#8a949d");
    const QString chkOff = ensureCheckIndicatorPng(themeTag + QStringLiteral("_chk_off"), chkOffFill, chkOffBorder, chkCheckMark, false, false);
    const QString chkHov = ensureCheckIndicatorPng(themeTag + QStringLiteral("_chk_hov"), chkOffFill, s.focusBorder, chkCheckMark, false, false);
    const QString chkOn  = ensureCheckIndicatorPng(themeTag + QStringLiteral("_chk_on"),  s.highlight, s.highlight, chkCheckMark, true, false);
    const QString chkDis = ensureCheckIndicatorPng(themeTag + QStringLiteral("_chk_dis"), s.button, softBorder, s.disabledText, false, false);

    const QString radOff = ensureCheckIndicatorPng(themeTag + QStringLiteral("_rad_off"), chkOffFill, chkOffBorder, s.highlight, false, true);
    const QString radHov = ensureCheckIndicatorPng(themeTag + QStringLiteral("_rad_hov"), chkOffFill, s.focusBorder, s.highlight, false, true);
    const QString radOn  = ensureCheckIndicatorPng(themeTag + QStringLiteral("_rad_on"),  chkOffFill, s.highlight, s.highlight, true, true);
    const QString radDis = ensureCheckIndicatorPng(themeTag + QStringLiteral("_rad_dis"), s.button, softBorder, s.disabledText, false, true);

    const QColor primaryBg = s.highlight;
    const QColor primaryHover = isDark ? primaryBg.lighter(112) : primaryBg.darker(108);
    const QColor primaryPressed = isDark ? primaryBg.darker(108) : primaryBg.darker(120);
    const QColor primaryText = contrastTextOn(primaryBg);

    QColor sbIdle = blend(s.inputBorder, s.buttonText, isDark ? 0.55 : 0.32);
    sbIdle.setAlpha(std::max(58, sbIdle.alpha() / 2));
    const QColor sbHover = blend(s.inputBorder, s.buttonText, isDark ? 0.68 : 0.45);

    const QString titleBorder = (mode == ThemeMode::Black)
        ? QStringLiteral("transparent")
        : QStringLiteral("rgba(255,255,255,0.16)");

    // Build stylesheet with named tokens so placeholder numbering can never drift or corrupt QSS.
    QString qss = QStringLiteral(
        "QMainWindow{background:{{window}};color:{{windowText}};border:1px solid {{winBorder}};}\n"
        "QWidget{color:{{windowText}};font-family:\"Segoe UI\",\"Noto Sans\",sans-serif;font-size:{{mainPx}}px;}\n"
        "QDialog{background:{{window}};color:{{windowText}};}\n"
        "QLabel{background:transparent;}\n"
        "QLabel#mutedLabel{color:{{muted}};background:transparent;}\n"
        "QFrame#app_title_bar{background:{{titleBase}};border-bottom:1px solid {{titleBorder}};}\n"
        "QLabel#title_bar_logo{background:transparent;}\n"
        "QLabel#title_bar_title{background:transparent;color:rgba(255,255,255,0.82);font-size:{{brandPx}}px;font-weight:600;letter-spacing:0.5px;padding:0 14px 0 12px;}\n"
        "QToolButton#title_menu_button{color:{{titleTxt}};background:transparent;border:none;border-radius:3px;padding:0 9px 1px 9px;margin:0;min-height:28px;}\n"
        "QToolButton#title_menu_button::menu-indicator{image:none;width:0px;}\n"
        "QToolButton#title_menu_button:hover{background:{{titleHov}};}\n"
        "QToolButton#title_menu_button:pressed{background:{{titlePrs}};}\n"
        "QToolButton#title_minimize,QToolButton#title_maximize,QToolButton#title_close{color:{{titleTxt}};background:transparent;border:none;border-radius:0px;padding:0;}\n"
        "QToolButton#title_minimize:hover,QToolButton#title_maximize:hover{background:{{titleHov}};}\n"
        "QToolButton#title_close:hover{background:#c42b1c;color:#ffffff;}\n"
        "QToolButton#title_minimize:pressed,QToolButton#title_maximize:pressed{background:{{titlePrs}};}\n"

        "QWidget#workflow_bar{background:{{chrome}};border-bottom:1px solid {{softBorder}};}\n"
        "QToolButton#workflow_action{background:transparent;border:1px solid transparent;border-radius:3px;padding:0px 5px;min-height:0px;}\n"
        "QToolButton#workflow_action::menu-indicator{image:none;width:0px;}\n"
        "QToolButton#workflow_action:hover{background:{{buttonHover}};border:1px solid {{buttonBorder}};}\n"
        "QToolButton#workflow_action:pressed,QToolButton#workflow_action:checked{background:{{buttonPressed}};border:1px solid {{focusBorder}};}\n"
        "QToolButton#workflow_action:disabled{color:{{disabledText}};border-color:transparent;}\n"
        "QComboBox#toolbar_frame_combo{background:{{base}};color:{{text}};border:1px solid {{buttonBorder}};border-radius:2px;padding:0px 18px 0px 7px;min-height:22px;max-height:24px;}\n"
        "QComboBox#toolbar_frame_combo:hover{border-color:{{focusBorder}};}\n"
        "QComboBox#toolbar_frame_combo:disabled{color:{{disabledText}};background:{{chrome}};border-color:{{softBorder}};}\n"
        "QSplitter::handle{background:transparent;}\n"
        "QSplitter::handle:horizontal{width:5px;}\n"
        "QSplitter::handle:vertical{height:5px;}\n"
        "QSplitter::handle:hover{background:{{splitter}};}\n"

        "QFrame#tree_panel,QFrame#configurations_panel,QFrame#vtk_card,QFrame#console_frame{background:{{base}};border:1px solid {{pBorder}};border-radius:0px;}\n"
        "QFrame#tree_panel[panelActive=\"true\"],QFrame#configurations_panel[panelActive=\"true\"],QFrame#vtk_card[panelActive=\"true\"],QFrame#console_frame[panelActive=\"true\"]{border:1px solid {{focusBorder}};}\n"
        "QWidget#panel_header,QWidget#console_header{background:{{header}};border-bottom:1px solid {{pBorder}};min-height:{{headerH}}px;max-height:{{headerH}}px;}\n"
        "QLabel#panel_title,QLabel#console_title{font-weight:600;color:{{dockTitleColor}};padding:0px;background:transparent;}\n"
        "QPlainTextEdit#console_output{background:{{base}};color:{{text}};border:none;padding:4px 8px;font-family:\"Cascadia Mono\",\"Consolas\",\"Courier New\",monospace;font-size:{{consolePx}}px;}\n"

        "QTreeWidget#simulation_tree{background:{{base}};color:{{text}};border:none;outline:0;}\n"
        "QTreeWidget#simulation_tree::item{padding:0px;border:none;}\n"
        "QTreeWidget#simulation_tree::item:hover{background:transparent;}\n"
        "QTreeWidget#simulation_tree::item:selected{background:transparent;color:{{text}};}\n"

        "QTabWidget#visualization_tabs{background:{{base}};border:none;}\n"
        "QTabWidget#visualization_tabs::pane{border:none;margin:0;padding:0;background:{{base}};}\n"
        "QTabWidget#visualization_tabs QTabBar{background:{{header}};border-bottom:1px solid {{pBorder}};outline:0;min-height:{{headerH}}px;max-height:{{headerH}}px;}\n"
        "QTabWidget#visualization_tabs QTabBar::tab{background:{{tab}};color:{{muted}};border:none;border-right:1px solid {{tabBorder}};border-bottom:2px solid transparent;border-radius:0px;min-height:{{tabInnerH}}px;max-height:{{headerH}}px;padding:0px 10px 0px 10px;margin:0px;}\n"
        "QTabWidget#visualization_tabs QTabBar::tab:selected{background:{{base}};color:{{dockTitleColor}};border-bottom:2px solid {{highlight}};font-weight:600;}\n"
        "QTabWidget#visualization_tabs QTabBar::tab:!selected:hover{background:{{buttonHover}};color:{{text}};}\n"
        "QTabWidget#visualization_tabs QTabBar::close-button{image:url(\"{{closeIdle}}\");subcontrol-position:right;width:12px;height:12px;margin-left:5px;border:none;background:transparent;}\n"
        "QTabWidget#visualization_tabs QTabBar::close-button:hover{image:url(\"{{closeHover}}\");}\n"

        "QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QTextEdit,QPlainTextEdit{background:{{base}};color:{{text}};border:1px solid {{inputBorder}};border-radius:2px;padding:2px 6px;min-height:{{inputH}}px;}\n"
        "QLineEdit:focus,QSpinBox:focus,QDoubleSpinBox:focus,QComboBox:focus,QTextEdit:focus,QPlainTextEdit:focus{border:1px solid {{focusBorder}};}\n"
        "QLineEdit:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled,QComboBox:disabled{color:{{disabledButtonText}};background:{{button}};}\n"
        "QComboBox{padding-right:18px;}\n"
        "QComboBox::drop-down{background:transparent;border:none;width:16px;subcontrol-origin:padding;subcontrol-position:top right;}\n"
        "QComboBox::down-arrow{image:url(\"{{chevron}}\");width:8px;height:5px;border:none;margin-right:4px;}\n"
        "QComboBox QAbstractItemView{background:{{base}};color:{{text}};border:1px solid {{inputBorder}};selection-background-color:{{menuHover}};selection-color:{{text}};outline:0;padding:2px;}\n"
        "QPushButton,QToolButton{background:{{button}};color:{{buttonText}};border:1px solid {{buttonBorder}};border-radius:2px;padding:3px 10px;min-height:{{inputH}}px;}\n"
        "QPushButton:hover,QToolButton:hover{background:{{buttonHover}};}\n"
        "QPushButton:pressed,QToolButton:pressed{background:{{buttonPressed}};}\n"
        "QPushButton:disabled,QToolButton:disabled{color:{{disabledButtonText}};border-color:{{inputBorder}};}\n"
        "QPushButton[primary=\"true\"]{background:{{primaryBg}};color:{{primaryText}};border:1px solid {{primaryBg}};font-weight:600;}\n"
        "QPushButton[primary=\"true\"]:hover{background:{{primaryHover}};border-color:{{primaryHover}};}\n"
        "QPushButton[primary=\"true\"]:pressed{background:{{primaryPressed}};border-color:{{primaryPressed}};}\n"

        "QSpinBox,QDoubleSpinBox{padding-right:16px;}\n"
        "QSpinBox::up-button,QDoubleSpinBox::up-button{subcontrol-origin:border;subcontrol-position:top right;width:15px;border:none;background:transparent;border-top-right-radius:2px;}\n"
        "QSpinBox::down-button,QDoubleSpinBox::down-button{subcontrol-origin:border;subcontrol-position:bottom right;width:15px;border:none;background:transparent;border-bottom-right-radius:2px;}\n"
        "QSpinBox::up-button:hover,QDoubleSpinBox::up-button:hover,QSpinBox::down-button:hover,QDoubleSpinBox::down-button:hover{background:{{buttonHover}};}\n"
        "QSpinBox::up-arrow,QDoubleSpinBox::up-arrow{image:url(\"{{spinUp}}\");width:7px;height:5px;}\n"
        "QSpinBox::down-arrow,QDoubleSpinBox::down-arrow{image:url(\"{{spinDown}}\");width:7px;height:5px;}\n"

        "QCheckBox{spacing:6px;background:transparent;}\n"
        "QCheckBox::indicator,QTreeView::indicator,QListView::indicator{width:13px;height:13px;}\n"
        "QCheckBox::indicator:unchecked,QTreeView::indicator:unchecked,QListView::indicator:unchecked{image:url(\"{{chkOff}}\");}\n"
        "QCheckBox::indicator:unchecked:hover,QTreeView::indicator:unchecked:hover,QListView::indicator:unchecked:hover{image:url(\"{{chkHov}}\");}\n"
        "QCheckBox::indicator:checked,QTreeView::indicator:checked,QListView::indicator:checked{image:url(\"{{chkOn}}\");}\n"
        "QCheckBox::indicator:disabled,QTreeView::indicator:disabled,QListView::indicator:disabled{image:url(\"{{chkDis}}\");}\n"
        "QRadioButton{spacing:6px;background:transparent;}\n"
        "QRadioButton::indicator{width:13px;height:13px;}\n"
        "QRadioButton::indicator:unchecked{image:url(\"{{radOff}}\");}\n"
        "QRadioButton::indicator:unchecked:hover{image:url(\"{{radHov}}\");}\n"
        "QRadioButton::indicator:checked{image:url(\"{{radOn}}\");}\n"
        "QRadioButton::indicator:disabled{image:url(\"{{radDis}}\");}\n"

        "QTableWidget#property_grid{background:{{base}};color:{{text}};border:none;gridline-color:{{gridLine}};outline:0;}\n"
        "QTableWidget#property_grid::item{padding:0px 6px;border:none;}\n"
        "QTableWidget#property_grid QLineEdit,QTableWidget#property_grid QSpinBox,QTableWidget#property_grid QDoubleSpinBox{border:1px solid transparent;border-radius:0px;background:transparent;padding:0px 3px;min-height:0px;}\n"
        "QTableWidget#property_grid QComboBox{border:1px solid transparent;border-radius:0px;background:transparent;padding:0px 18px 0px 5px;min-height:0px;}\n"
        "QTableWidget#property_grid QLineEdit:hover,QTableWidget#property_grid QComboBox:hover,QTableWidget#property_grid QSpinBox:hover,QTableWidget#property_grid QDoubleSpinBox:hover{background:{{alternateBase}};border:1px solid {{softBorder}};}\n"
        "QTableWidget#property_grid QLineEdit:focus,QTableWidget#property_grid QComboBox:focus,QTableWidget#property_grid QSpinBox:focus,QTableWidget#property_grid QDoubleSpinBox:focus{background:{{base}};border:1px solid {{focusBorder}};}\n"
        "QTableWidget#property_grid QLineEdit:disabled,QTableWidget#property_grid QComboBox:disabled{color:{{disabledButtonText}};background:transparent;border-color:transparent;}\n"
        "QLineEdit[invalidInput=\"true\"]{border:1px solid #c43b3b;background:{{alternateBase}};}\n"
        "QToolButton#property_picker_text{background:transparent;color:{{text}};border:1px solid transparent;border-radius:0px;padding:0px 5px;text-align:left;min-height:0px;}\n"
        "QToolButton#property_picker_text:hover{background:{{alternateBase}};}\n"
        "QToolButton#property_ellipsis_btn{background:{{ellipsisBg}};color:{{text}};border:1px solid {{ellipsisBorder}};border-radius:1px;padding:0px;min-height:0px;font-weight:600;}\n"
        "QToolButton#property_ellipsis_btn:hover{background:{{buttonHover}};border:1px solid {{focusBorder}};}\n"
        "QToolButton#property_ellipsis_btn:pressed{background:{{buttonPressed}};}\n"
        "QPushButton#property_color_btn{background:transparent;color:{{text}};border:1px solid transparent;border-radius:0px;padding:0px 5px;text-align:left;min-height:0px;}\n"
        "QPushButton#property_color_btn:hover{background:{{alternateBase}};border:1px solid {{softBorder}};}\n"

        "QGroupBox{background:{{base}};border:1px solid {{softBorder}};border-radius:2px;margin-top:9px;padding:10px 8px 8px 8px;}\n"
        "QGroupBox::title{subcontrol-origin:margin;subcontrol-position:top left;left:8px;padding:0 5px;color:{{text}};font-weight:600;background:{{window}};}\n"
        "QListWidget,QTreeView{background:{{base}};color:{{text}};border:1px solid {{pBorder}};outline:0;}\n"
        "QListWidget::item{padding:4px 8px;}\n"
        "QListWidget::item:selected{background:{{menuHover}};color:{{text}};}\n"
        "QListWidget::item:hover:!selected{background:{{buttonHover}};}\n"
        "QFrame#dialog_footer_sep{background:{{softBorder}};min-height:1px;max-height:1px;border:none;}\n"
        "QFrame#run_status_panel{background:{{base}};border:1px solid {{pBorder}};border-radius:0px;}\n"

        "QMenu{background:{{base}};color:{{text}};border:1px solid {{pBorder}};padding:3px 2px;}\n"
        "QMenu::item{padding:4px 24px 4px 12px;border-radius:2px;}\n"
        "QMenu::item:selected{background:{{menuHover}};color:{{text}};}\n"
        "QMenu::item:disabled{color:{{disabledText}};}\n"
        "QMenu::separator{height:1px;background:{{softBorder}};margin:3px 8px;}\n"

        "QStatusBar{background:{{window}};color:{{text}};border-top:1px solid {{pBorder}};min-height:22px;max-height:22px;font-size:{{statusPx}}px;}\n"
        "QStatusBar QLabel{font-size:{{statusPx}}px;color:{{text}};background:transparent;}\n"
        "QStatusBar::item{border:none;}\n"

        "QTableView,QTableWidget{background:{{base}};alternate-background-color:{{alternateBase}};gridline-color:{{softBorder}};border:1px solid {{pBorder}};}\n"
        "QTableWidget#property_grid{border:none;gridline-color:{{gridLine}};}\n"
        "QHeaderView::section{background:{{header}};color:{{text}};border:none;border-right:1px solid {{softBorder}};border-bottom:1px solid {{softBorder}};padding:3px 6px;font-weight:600;}\n"

        "QScrollBar:vertical{background:transparent;width:8px;margin:8px 0px 8px 0px;}\n"
        "QScrollBar::handle:vertical{background:transparent;border:1px solid {{sbIdle}};border-radius:4px;min-height:26px;}\n"
        "QScrollBar::handle:vertical:hover{border:1px solid {{sbHover}};}\n"
        "QScrollBar::handle:vertical:pressed{background:{{focusBorder}};border:1px solid {{focusBorder}};}\n"
        "QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{background:transparent;border:none;width:8px;height:8px;}\n"
        "QScrollBar::add-line:vertical{subcontrol-origin:margin;subcontrol-position:bottom;}\n"
        "QScrollBar::sub-line:vertical{subcontrol-origin:margin;subcontrol-position:top;}\n"
        "QScrollBar::up-arrow:vertical,QScrollBar::down-arrow:vertical{width:5px;height:5px;background:transparent;border:1px solid {{sbIdle}};border-radius:3px;}\n"
        "QScrollBar::up-arrow:vertical:hover,QScrollBar::down-arrow:vertical:hover{border:1px solid {{sbHover}};}\n"
        "QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical{background:transparent;}\n"
        "QScrollBar:horizontal{background:transparent;height:8px;margin:0px 8px 0px 8px;}\n"
        "QScrollBar::handle:horizontal{background:transparent;border:1px solid {{sbIdle}};border-radius:4px;min-width:26px;}\n"
        "QScrollBar::handle:horizontal:hover{border:1px solid {{sbHover}};}\n"
        "QScrollBar::handle:horizontal:pressed{background:{{focusBorder}};border:1px solid {{focusBorder}};}\n"
        "QScrollBar::add-line:horizontal,QScrollBar::sub-line:horizontal{background:transparent;border:none;width:8px;height:8px;}\n"
        "QScrollBar::add-line:horizontal{subcontrol-origin:margin;subcontrol-position:right;}\n"
        "QScrollBar::sub-line:horizontal{subcontrol-origin:margin;subcontrol-position:left;}\n"
        "QScrollBar::left-arrow:horizontal,QScrollBar::right-arrow:horizontal{width:5px;height:5px;background:transparent;border:1px solid {{sbIdle}};border-radius:3px;}\n"
        "QScrollBar::left-arrow:horizontal:hover,QScrollBar::right-arrow:horizontal:hover{border:1px solid {{sbHover}};}\n"
        "QScrollBar::add-page:horizontal,QScrollBar::sub-page:horizontal{background:transparent;}\n"
        "QToolTip{background:{{tooltipBase}};color:{{tooltipText}};border:1px solid {{pBorder}};padding:3px 7px;border-radius:2px;}\n"
    );

    const std::pair<const char*, QString> tokens[] = {
        {"{{window}}", colorCss(s.window)},
        {"{{windowText}}", colorCss(s.windowText)},
        {"{{winBorder}}", colorCss(winBorder)},
        {"{{mainPx}}", QString::number(mainPx)},
        {"{{brandPx}}", QString::number(brandPx)},
        {"{{consolePx}}", QString::number(consolePx)},
        {"{{statusPx}}", QString::number(statusPx)},
        {"{{headerH}}", QString::number(headerH)},
        {"{{tabInnerH}}", QString::number(headerH - 2)},
        {"{{inputH}}", QString::number(ctrlH - 4)},
        {"{{muted}}", colorCss(s.muted)},
        {"{{titleBase}}", colorCss(titleBase)},
        {"{{titleBorder}}", titleBorder},
        {"{{titleTxt}}", colorCss(titleTxt)},
        {"{{titleHov}}", colorCss(titleHov)},
        {"{{titlePrs}}", colorCss(titlePrs)},
        {"{{chrome}}", colorCss(s.chrome)},
        {"{{softBorder}}", colorCss(softBorder)},
        {"{{buttonHover}}", colorCss(s.buttonHover)},
        {"{{buttonBorder}}", colorCss(s.buttonBorder)},
        {"{{buttonPressed}}", colorCss(s.buttonPressed)},
        {"{{focusBorder}}", colorCss(s.focusBorder)},
        {"{{disabledText}}", colorCss(s.disabledText)},
        {"{{disabledButtonText}}", colorCss(s.disabledButtonText)},
        {"{{splitter}}", colorCss(s.splitter)},
        {"{{base}}", colorCss(s.base)},
        {"{{text}}", colorCss(s.text)},
        {"{{pBorder}}", colorCss(pBorder)},
        {"{{header}}", colorCss(s.header)},
        {"{{dockTitleColor}}", colorCss(dockTitleColor)},
        {"{{tab}}", colorCss(s.tab)},
        {"{{tabBorder}}", colorCss(tabBorder)},
        {"{{highlight}}", colorCss(s.highlight)},
        {"{{closeIdle}}", closeIdlePath},
        {"{{closeHover}}", closeHoverPath},
        {"{{inputBorder}}", colorCss(s.inputBorder)},
        {"{{chevron}}", chevronPath},
        {"{{button}}", colorCss(s.button)},
        {"{{buttonText}}", colorCss(s.buttonText)},
        {"{{menuHover}}", colorCss(s.menuHover)},
        {"{{primaryBg}}", colorCss(primaryBg)},
        {"{{primaryText}}", colorCss(primaryText)},
        {"{{primaryHover}}", colorCss(primaryHover)},
        {"{{primaryPressed}}", colorCss(primaryPressed)},
        {"{{spinUp}}", spinUpPath},
        {"{{spinDown}}", spinDownPath},
        {"{{chkOff}}", chkOff},
        {"{{chkHov}}", chkHov},
        {"{{chkOn}}", chkOn},
        {"{{chkDis}}", chkDis},
        {"{{radOff}}", radOff},
        {"{{radHov}}", radHov},
        {"{{radOn}}", radOn},
        {"{{radDis}}", radDis},
        {"{{gridLine}}", colorCss(gridLine)},
        {"{{alternateBase}}", colorCss(s.alternateBase)},
        {"{{ellipsisBg}}", colorCss(ellipsisBg)},
        {"{{ellipsisBorder}}", colorCss(ellipsisBorder)},
        {"{{sbIdle}}", colorCss(sbIdle)},
        {"{{sbHover}}", colorCss(sbHover)},
        {"{{tooltipBase}}", colorCss(s.tooltipBase)},
        {"{{tooltipText}}", colorCss(s.tooltipText)},
    };
    for (const auto& kv : tokens) {
        qss.replace(QLatin1String(kv.first), kv.second);
    }

    return qss;
}

void ThemeManager::apply(QApplication& app, const ThemeMode mode, const FontDensity density) {
    if (auto* fusion = QStyleFactory::create(QStringLiteral("Fusion"))) {
        app.setStyle(fusion);
    }
    const ThemeSpec s = spec(mode);
    app.setPalette(buildPalette(s));
    app.setStyleSheet(buildStyleSheet(mode, density));
}

} // namespace coollbm::gui
