#include <algorithm>
#include <array>
#include <cmath>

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
    const QString path = QDir(cacheDir).filePath(QStringLiteral("ind_%1_v2.png").arg(key));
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
            p.drawRoundedRect(box, 4.0, 4.0);
            if (checked) {
                QPen ck(mark, 3.0, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
                p.setPen(ck);
                p.drawLine(QPointF(6.8, 13.4), QPointF(11.0, 17.6));
                p.drawLine(QPointF(11.0, 17.6), QPointF(19.2, 8.6));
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
                QColor("#ffffff"), QColor("#203743"), QColor("#ffffff"), QColor("#f6fbfc"),
                QColor("#ffffff"), QColor("#203743"), QColor("#203743"), QColor("#f3fafb"),
                QColor("#203743"), QColor("#ffffff"), QColor("#01698d"), QColor("#ffffff"),
                QColor("#0b6f92"), QColor("#01698d"), QColor("#8ea0ac"), QColor("#8ea0ac"),
                QColor("#ffffff"), QColor("#bfd0d8"), QColor("#a4c0cc"), QColor("#e9f5f8"),
                QColor("#d9edf3"), QColor("#ffffff"), QColor("#f3fafb"), QColor("#ffffff"),
                QColor("#d7e7ec"), QColor("#01698d"), QColor("#5d7480"), QColor("#b6c3ca"),
                QColor("#dff0f5"), QColor("#017ca3")};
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
    case ThemeMode::Siemens:      return QColor(0, 100, 135);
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
    case FontDensity::Compact: return 12;
    case FontDensity::Small:   return 13;
    case FontDensity::Normal:  return 14;
    case FontDensity::Large:   return 16;
    }
    return 14;
}

QString ThemeManager::fontDensityName(const FontDensity preset) {
    switch (preset) {
    case FontDensity::Compact: return QStringLiteral("Perfect-For-GenZ (12px)");
    case FontDensity::Small:   return QStringLiteral("Small (13px)");
    case FontDensity::Normal:  return QStringLiteral("Normal (14px)");
    case FontDensity::Large:   return QStringLiteral("Large (16px)");
    }
    return QStringLiteral("Normal (14px)");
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
    const int consolePx = std::max(10, mainPx - 2);
    const int ctrlH = std::max(20, mainPx + 6);
    const int headerH = std::max(24, mainPx + 10);

    const QColor pBorder = panelBorder(s);
    const QColor softBorder = blend(s.base, pBorder, isDark ? 0.62 : 0.48);
    const QColor tabBorder = blend(s.base, pBorder, isDark ? 0.72 : 0.65);
    const QColor winBorder = windowBorder(s);
    const QColor titleBase = titleBarBase(mode);
    const QColor titleHov = titleBarHover(mode);
    const QColor titlePrs = titleBarPressed(mode);
    const QColor titleTxt = contrastTextOn(titleBase);
    const QString chevronPath = ensureComboChevronPng(isDark);
    const QString spinUpPath = ensureSpinArrowPng(true, isDark);
    const QString spinDownPath = ensureSpinArrowPng(false, isDark);
    const QString closeIdlePath = ensureTabClosePng(isDark, false);
    const QString closeHoverPath = ensureTabClosePng(isDark, true);

    const QString themeTag = s.storageKey;
    const QColor chkCheckMark = contrastTextOn(s.highlight);
    const QString chkOff = ensureCheckIndicatorPng(themeTag + QStringLiteral("_chk_off"), s.base, s.inputBorder, chkCheckMark, false, false);
    const QString chkHov = ensureCheckIndicatorPng(themeTag + QStringLiteral("_chk_hov"), s.base, s.focusBorder, chkCheckMark, false, false);
    const QString chkOn  = ensureCheckIndicatorPng(themeTag + QStringLiteral("_chk_on"),  s.highlight, s.highlight, chkCheckMark, true, false);
    const QString chkDis = ensureCheckIndicatorPng(themeTag + QStringLiteral("_chk_dis"), s.button, softBorder, s.disabledText, false, false);

    const QString radOff = ensureCheckIndicatorPng(themeTag + QStringLiteral("_rad_off"), s.base, s.inputBorder, s.highlight, false, true);
    const QString radHov = ensureCheckIndicatorPng(themeTag + QStringLiteral("_rad_hov"), s.base, s.focusBorder, s.highlight, false, true);
    const QString radOn  = ensureCheckIndicatorPng(themeTag + QStringLiteral("_rad_on"),  s.base, s.highlight, s.highlight, true, true);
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

    QString qss;
    qss.reserve(10240);
    qss += QStringLiteral(
        "QMainWindow{background:%1;color:%2;border:1px solid %3;}\n"
        "QWidget{color:%2;font-family:\"Segoe UI\",\"Noto Sans\",sans-serif;font-size:%4px;}\n"
        "QDialog{background:%1;color:%2;}\n"
        "QLabel{background:transparent;}\n"
        "QLabel#mutedLabel{color:%10;background:transparent;}\n"
        "QFrame#app_title_bar{background:%5;border-bottom:1px solid %6;}\n"
        "QLabel#title_bar_logo{background:transparent;}\n"
        "QLabel#title_bar_title{background:transparent;color:rgba(255,255,255,0.40);font-size:21px;font-weight:700;padding:0 12px 0 16px;}\n"
        "QToolButton#title_menu_button{color:%7;background:transparent;border:none;border-radius:4px;padding:0 10px 1px 10px;margin:0;min-height:30px;}\n"
        "QToolButton#title_menu_button::menu-indicator{image:none;width:0px;}\n"
        "QToolButton#title_menu_button:hover{background:%8;}\n"
        "QToolButton#title_menu_button:pressed{background:%9;}\n"
        "QToolButton#title_minimize,QToolButton#title_maximize,QToolButton#title_close{color:%7;background:transparent;border:none;border-radius:0px;padding:0;}\n"
        "QToolButton#title_minimize:hover,QToolButton#title_maximize:hover{background:%8;}\n"
        "QToolButton#title_close:hover{background:#c42b1c;color:#ffffff;}\n"
        "QToolButton#title_minimize:pressed,QToolButton#title_maximize:pressed{background:%9;}\n")
        .arg(colorCss(s.window), colorCss(s.windowText), colorCss(winBorder))
        .arg(mainPx)
        .arg(colorCss(titleBase), titleBorder, colorCss(titleTxt), colorCss(titleHov), colorCss(titlePrs), colorCss(s.muted));

    qss += QStringLiteral(
        "QWidget#workflow_bar{background:%1;border-bottom:1px solid %2;}\n"
        "QToolButton#workflow_action{background:transparent;border:1px solid transparent;border-radius:3px;padding:0px;}\n"
        "QToolButton#workflow_action::menu-indicator{image:none;width:0px;}\n"
        "QToolButton#workflow_action:hover{background:%3;border:1px solid %4;}\n"
        "QToolButton#workflow_action:pressed,QToolButton#workflow_action:checked{background:%5;border:1px solid %6;}\n"
        "QToolButton#workflow_action:disabled{color:%7;border-color:transparent;}\n"
        "QSplitter::handle{background:transparent;}\n"
        "QSplitter::handle:horizontal{width:5px;}\n"
        "QSplitter::handle:vertical{height:5px;}\n"
        "QSplitter::handle:hover{background:%8;}\n")
        .arg(colorCss(s.chrome), colorCss(softBorder), colorCss(s.buttonHover), colorCss(s.buttonBorder),
             colorCss(s.buttonPressed), colorCss(s.focusBorder), colorCss(s.disabledText), colorCss(s.splitter));

    qss += QStringLiteral(
        "QFrame#tree_panel,QFrame#configurations_panel,QFrame#vtk_card,QFrame#console_frame{"
        "background:%1;border:1px solid %2;border-radius:0px;}\n"
        "QFrame#tree_panel[panelActive=\"true\"],QFrame#configurations_panel[panelActive=\"true\"],"
        "QFrame#vtk_card[panelActive=\"true\"],QFrame#console_frame[panelActive=\"true\"]{"
        "border:1px solid %3;}\n"
        "QWidget#panel_header,QWidget#console_header{background:%4;border-bottom:1px solid %2;min-height:%5px;max-height:%5px;}\n"
        "QLabel#panel_title,QLabel#console_title{font-weight:600;color:%6;padding-left:6px;background:transparent;}\n"
        "QPlainTextEdit#console_output{background:%1;color:%6;border:none;padding:4px 6px;"
        "font-family:\"Cascadia Mono\",\"Consolas\",\"Courier New\",monospace;font-size:%7px;}\n")
        .arg(colorCss(s.base), colorCss(pBorder), colorCss(s.focusBorder), colorCss(s.header))
        .arg(headerH)
        .arg(colorCss(s.text))
        .arg(consolePx);

    qss += QStringLiteral(
        "QTreeWidget#simulation_tree{background:%1;color:%2;border:none;outline:0;}\n"
        "QTreeWidget#simulation_tree::item{padding:1px 4px;border:none;}\n"
        "QTreeWidget#simulation_tree::item:hover{background:transparent;}\n"
        "QTreeWidget#simulation_tree::item:selected{background:transparent;color:%2;}\n"
        "QTabWidget#visualization_tabs{background:%1;border:none;}\n"
        "QTabWidget#visualization_tabs::pane{border:none;margin:0;padding:0;background:%1;}\n"
        "QTabWidget#visualization_tabs QTabBar{background:%3;border-bottom:1px solid %4;outline:0;}\n"
        "QTabWidget#visualization_tabs QTabBar::tab{background:%5;color:%2;border:1px solid %6;border-bottom:none;"
        "border-radius:0px;min-height:18px;padding:3px 10px 3px 8px;margin-right:1px;}\n"
        "QTabWidget#visualization_tabs QTabBar::tab:selected{background:%1;border-top:2px solid %7;font-weight:500;}\n"
        "QTabWidget#visualization_tabs QTabBar::tab:!selected:hover{background:%8;}\n"
        "QTabWidget#visualization_tabs QTabBar::close-button{image:url(%9);subcontrol-position:right;width:12px;height:12px;margin-left:4px;}\n"
        "QTabWidget#visualization_tabs QTabBar::close-button:hover{image:url(%10);}\n")
        .arg(colorCss(s.base), colorCss(s.text), colorCss(s.chrome), colorCss(pBorder),
             colorCss(s.tab), colorCss(tabBorder), colorCss(s.highlight), colorCss(s.buttonHover),
             closeIdlePath, closeHoverPath);

    qss += QStringLiteral(
        "QTableWidget#property_grid{background:%1;alternate-background-color:%9;color:%2;border:none;gridline-color:%10;outline:0;}\n"
        "QTableWidget#property_grid::item{padding:0px 6px;border:none;}\n"
        "QTableWidget#property_grid QLineEdit,QTableWidget#property_grid QComboBox,"
        "QTableWidget#property_grid QSpinBox,QTableWidget#property_grid QDoubleSpinBox{"
        "border:1px solid transparent;border-radius:0px;background:transparent;padding:0px 5px;min-height:19px;}\n"
        "QTableWidget#property_grid QLineEdit:hover,QTableWidget#property_grid QComboBox:hover,"
        "QTableWidget#property_grid QSpinBox:hover,QTableWidget#property_grid QDoubleSpinBox:hover{"
        "background:%9;border:1px solid %10;}\n"
        "QTableWidget#property_grid QLineEdit:focus,QTableWidget#property_grid QComboBox:focus,"
        "QTableWidget#property_grid QSpinBox:focus,QTableWidget#property_grid QDoubleSpinBox:focus{"
        "background:%1;border:1px solid %5;}\n"
        "QLineEdit[invalidInput=\"true\"]{border:1px solid #c43b3b;background:%9;}\n"
        "QPushButton#property_action_btn{background:%7;color:%8;border:1px solid %11;border-radius:2px;padding:0px 8px;min-height:18px;max-height:19px;font-size:%15px;}\n"
        "QPushButton#property_action_btn:hover{background:%12;border-color:%5;}\n"
        "QPushButton#property_action_btn:pressed{background:%13;}\n"
        "QPushButton#property_color_btn{background:transparent;color:%2;border:1px solid transparent;border-radius:2px;padding:0px 5px;text-align:left;min-height:19px;}\n"
        "QPushButton#property_color_btn:hover{background:%9;border:1px solid %10;}\n"
        "QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QTextEdit,QPlainTextEdit{"
        "background:%1;color:%2;border:1px solid %3;border-radius:3px;padding:2px 6px;min-height:%4px;}\n"
        "QLineEdit:focus,QSpinBox:focus,QDoubleSpinBox:focus,QComboBox:focus,QTextEdit:focus,QPlainTextEdit:focus{"
        "border:1px solid %5;}\n"
        "QLineEdit:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled,QComboBox:disabled{color:%14;background:%7;}\n"
        "QComboBox{padding-right:18px;}\n"
        "QComboBox::drop-down{background:transparent;border:none;width:16px;subcontrol-origin:padding;subcontrol-position:top right;}\n"
        "QComboBox::down-arrow{image:url(%6);width:8px;height:5px;border:none;margin-right:4px;}\n"
        "QComboBox QAbstractItemView{background:%1;color:%2;border:1px solid %3;selection-background-color:%12;selection-color:%2;outline:0;padding:2px;}\n"
        "QPushButton,QToolButton{background:%7;color:%8;border:1px solid %11;border-radius:3px;padding:3px 10px;min-height:%4px;}\n"
        "QPushButton:hover,QToolButton:hover{background:%12;}\n"
        "QPushButton:pressed,QToolButton:pressed{background:%13;}\n"
        "QPushButton:disabled,QToolButton:disabled{color:%14;border-color:%3;}\n")
        .arg(colorCss(s.base), colorCss(s.text), colorCss(s.inputBorder))
        .arg(ctrlH - 4)
        .arg(colorCss(s.focusBorder), chevronPath, colorCss(s.button), colorCss(s.buttonText),
             colorCss(s.alternateBase), colorCss(softBorder), colorCss(s.buttonBorder),
             colorCss(s.buttonHover), colorCss(s.buttonPressed), colorCss(s.disabledButtonText))
        .arg(std::max(11, mainPx - 1));

    qss += QStringLiteral(
        "QSpinBox,QDoubleSpinBox{padding-right:16px;}\n"
        "QSpinBox::up-button,QDoubleSpinBox::up-button{subcontrol-origin:border;subcontrol-position:top right;width:15px;border:none;background:transparent;border-top-right-radius:2px;}\n"
        "QSpinBox::down-button,QDoubleSpinBox::down-button{subcontrol-origin:border;subcontrol-position:bottom right;width:15px;border:none;background:transparent;border-bottom-right-radius:2px;}\n"
        "QSpinBox::up-button:hover,QDoubleSpinBox::up-button:hover,QSpinBox::down-button:hover,QDoubleSpinBox::down-button:hover{background:%1;}\n"
        "QSpinBox::up-arrow,QDoubleSpinBox::up-arrow{image:url(%2);width:7px;height:5px;}\n"
        "QSpinBox::down-arrow,QDoubleSpinBox::down-arrow{image:url(%3);width:7px;height:5px;}\n"
        "QCheckBox{spacing:6px;background:transparent;}\n"
        "QCheckBox::indicator,QTreeView::indicator,QListView::indicator{width:13px;height:13px;}\n"
        "QCheckBox::indicator:unchecked,QTreeView::indicator:unchecked,QListView::indicator:unchecked{image:url(%4);}\n"
        "QCheckBox::indicator:unchecked:hover,QTreeView::indicator:unchecked:hover,QListView::indicator:unchecked:hover{image:url(%5);}\n"
        "QCheckBox::indicator:checked,QTreeView::indicator:checked,QListView::indicator:checked{image:url(%6);}\n"
        "QCheckBox::indicator:disabled,QTreeView::indicator:disabled,QListView::indicator:disabled{image:url(%7);}\n"
        "QRadioButton{spacing:6px;background:transparent;}\n"
        "QRadioButton::indicator{width:13px;height:13px;}\n"
        "QRadioButton::indicator:unchecked{image:url(%8);}\n"
        "QRadioButton::indicator:unchecked:hover{image:url(%9);}\n"
        "QRadioButton::indicator:checked{image:url(%10);}\n"
        "QRadioButton::indicator:disabled{image:url(%11);}\n"
        "QPushButton[primary=\"true\"]{background:%12;color:%13;border:1px solid %12;font-weight:600;}\n"
        "QPushButton[primary=\"true\"]:hover{background:%14;border-color:%14;}\n"
        "QPushButton[primary=\"true\"]:pressed{background:%15;border-color:%15;}\n")
        .arg(colorCss(s.buttonHover), spinUpPath, spinDownPath,
             chkOff, chkHov, chkOn, chkDis,
             radOff, radHov, radOn, radDis,
             colorCss(primaryBg), colorCss(primaryText), colorCss(primaryHover), colorCss(primaryPressed));

    qss += QStringLiteral(
        "QGroupBox{background:%1;border:1px solid %2;border-radius:3px;margin-top:9px;padding:10px 8px 8px 8px;}\n"
        "QGroupBox::title{subcontrol-origin:margin;subcontrol-position:top left;left:8px;padding:0 5px;color:%3;font-weight:600;background:%4;}\n"
        "QListWidget,QTreeView{background:%1;color:%3;border:1px solid %5;outline:0;}\n"
        "QListWidget::item{padding:4px 8px;}\n"
        "QListWidget::item:selected{background:%6;color:%3;}\n"
        "QListWidget::item:hover:!selected{background:%7;}\n"
        "QFrame#dialog_footer_sep{background:%2;min-height:1px;max-height:1px;border:none;}\n"
        "QFrame#run_status_panel{background:%1;border:1px solid %5;border-radius:0px;}\n"
        "QToolButton#viewport_micro_btn{background:rgba(%8,%9,%10,195);color:%3;border:1px solid %5;border-radius:3px;padding:0px;}\n"
        "QToolButton#viewport_micro_btn:hover{background:%7;border-color:%11;}\n"
        "QToolButton#viewport_micro_btn:checked{background:%6;border-color:%11;}\n")
        .arg(colorCss(s.base), colorCss(softBorder), colorCss(s.text), colorCss(s.window),
             colorCss(pBorder), colorCss(s.menuHover), colorCss(s.buttonHover))
        .arg(s.base.red()).arg(s.base.green()).arg(s.base.blue())
        .arg(colorCss(s.focusBorder));

    qss += QStringLiteral(
        "QMenu{background:%1;color:%2;border:1px solid %3;padding:3px 2px;}\n"
        "QMenu::item{padding:4px 24px 4px 10px;border-radius:2px;}\n"
        "QMenu::item:selected{background:%4;color:%2;}\n"
        "QMenu::item:disabled{color:%15;}\n"
        "QMenu::separator{height:1px;background:%5;margin:3px 8px;}\n"
        "QStatusBar{background:%6;color:%2;border-top:1px solid %3;min-height:20px;max-height:20px;}\n"
        "QStatusBar::item{border:none;}\n"
        "QTableView,QTableWidget{background:%7;alternate-background-color:%8;gridline-color:%5;border:1px solid %3;}\n"
        "QHeaderView::section{background:%9;color:%2;border:none;border-right:1px solid %5;border-bottom:1px solid %5;padding:3px 6px;font-weight:600;}\n"
        "QScrollBar:vertical{background:transparent;width:8px;margin:8px 0px 8px 0px;}\n"
        "QScrollBar::handle:vertical{background:transparent;border:1px solid %10;border-radius:4px;min-height:26px;}\n"
        "QScrollBar::handle:vertical:hover{border:1px solid %11;}\n"
        "QScrollBar::handle:vertical:pressed{background:%12;border:1px solid %12;}\n"
        "QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{background:transparent;border:none;width:8px;height:8px;}\n"
        "QScrollBar::add-line:vertical{subcontrol-origin:margin;subcontrol-position:bottom;}\n"
        "QScrollBar::sub-line:vertical{subcontrol-origin:margin;subcontrol-position:top;}\n"
        "QScrollBar::up-arrow:vertical,QScrollBar::down-arrow:vertical{width:5px;height:5px;background:transparent;border:1px solid %10;border-radius:3px;}\n"
        "QScrollBar::up-arrow:vertical:hover,QScrollBar::down-arrow:vertical:hover{border:1px solid %11;}\n"
        "QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical{background:transparent;}\n"
        "QScrollBar:horizontal{background:transparent;height:8px;margin:0px 8px 0px 8px;}\n"
        "QScrollBar::handle:horizontal{background:transparent;border:1px solid %10;border-radius:4px;min-width:26px;}\n"
        "QScrollBar::handle:horizontal:hover{border:1px solid %11;}\n"
        "QScrollBar::handle:horizontal:pressed{background:%12;border:1px solid %12;}\n"
        "QScrollBar::add-line:horizontal,QScrollBar::sub-line:horizontal{background:transparent;border:none;width:8px;height:8px;}\n"
        "QScrollBar::add-line:horizontal{subcontrol-origin:margin;subcontrol-position:right;}\n"
        "QScrollBar::sub-line:horizontal{subcontrol-origin:margin;subcontrol-position:left;}\n"
        "QScrollBar::left-arrow:horizontal,QScrollBar::right-arrow:horizontal{width:5px;height:5px;background:transparent;border:1px solid %10;border-radius:3px;}\n"
        "QScrollBar::left-arrow:horizontal:hover,QScrollBar::right-arrow:horizontal:hover{border:1px solid %11;}\n"
        "QScrollBar::add-page:horizontal,QScrollBar::sub-page:horizontal{background:transparent;}\n"
        "QToolTip{background:%13;color:%14;border:1px solid %3;padding:3px 7px;border-radius:3px;}\n")
        .arg(colorCss(s.base), colorCss(s.text), colorCss(pBorder), colorCss(s.menuHover),
             colorCss(softBorder), colorCss(s.window), colorCss(s.base), colorCss(s.alternateBase),
             colorCss(s.header), colorCss(sbIdle), colorCss(sbHover), colorCss(s.focusBorder),
             colorCss(s.tooltipBase), colorCss(s.tooltipText), colorCss(s.disabledText));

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
