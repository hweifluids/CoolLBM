#pragma once

#include <QColor>
#include <QPalette>
#include <QString>
#include <QVector>

class QApplication;

namespace coollbm::gui {

enum class ThemeMode {
    LightDefault,
    DarkDefault,
    White,
    Black,
    Pink,
    Green,
    Siemens,
    Frieren,
    Himmel
};

enum class FontDensity {
    Compact, // Perfect-For-GenZ (12 px)
    Small,   // 13 px
    Normal,  // 14 px
    Large    // 16 px
};

struct ThemeSpec {
    ThemeMode mode;
    QString displayName;
    QString storageKey;
    QColor window;
    QColor windowText;
    QColor base;
    QColor alternateBase;
    QColor tooltipBase;
    QColor tooltipText;
    QColor text;
    QColor button;
    QColor buttonText;
    QColor brightText;
    QColor highlight;
    QColor highlightedText;
    QColor link;
    QColor visitedLink;
    QColor disabledText;
    QColor disabledButtonText;
    QColor chrome;
    QColor inputBorder;
    QColor buttonBorder;
    QColor buttonHover;
    QColor buttonPressed;
    QColor header;
    QColor tab;
    QColor tabSelected;
    QColor splitter;
    QColor progressChunk;
    QColor muted;
    QColor emptyState;
    QColor menuHover;
    QColor focusBorder;
};

class ThemeManager {
public:
    static QVector<ThemeMode> allThemes();
    static ThemeSpec spec(ThemeMode mode);
    static QColor titleBarBase(ThemeMode mode);
    static QColor titleBarHover(ThemeMode mode);
    static QColor titleBarPressed(ThemeMode mode);
    static QColor panelBorder(const ThemeSpec& spec);
    static QColor windowBorder(const ThemeSpec& spec);
    static QColor contrastTextOn(const QColor& bg);
    static ThemeMode fromStorageKey(const QString& key);

    static int mainFontPx(FontDensity preset);
    static QString fontDensityName(FontDensity preset);

    static QPalette buildPalette(const ThemeSpec& spec);
    static QString buildStyleSheet(ThemeMode mode, FontDensity density);
    static void apply(QApplication& app, ThemeMode mode, FontDensity density);
};

} // namespace coollbm::gui
