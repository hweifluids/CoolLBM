#include "ColorLegendSystem.hpp"

#include <QAbstractButton>
#include <QAbstractSpinBox>
#include <QApplication>
#include <QCheckBox>
#include <QColorDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDirIterator>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFont>
#include <QFontDatabase>
#include <QFontMetrics>
#include <QFormLayout>
#include <QFrame>
#include <QHBoxLayout>
#include <QHash>
#include <QHeaderView>
#include <QIcon>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QLocale>
#include <QMessageBox>
#include <QPaintEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QPolygon>
#include <QPushButton>
#include <QResizeEvent>
#include <QScopeGuard>
#include <QScrollArea>
#include <QSet>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStandardPaths>
#include <QStyle>
#include <QStyleOptionButton>
#include <QStyleOptionComboBox>
#include <QStylePainter>
#include <QTableWidget>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include <vtkBorderRepresentation.h>
#include <vtkCellArray.h>
#include <vtkCommand.h>
#include <vtkCoordinate.h>
#include <vtkNew.h>
#include <vtkObjectFactory.h>
#include <vtkPoints.h>
#include <vtkProperty2D.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkRenderer.h>
#include <vtkScalarBarActorInternal.h>
#include <vtkScalarBarRepresentation.h>
#include <vtkScalarsToColors.h>
#include <vtkTextProperty.h>
#include <vtkViewport.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

namespace coollbm::gui {
namespace {

constexpr int kLegendFormLeftMargin = 8;
constexpr int kLegendFormRightMargin = 6;
constexpr int kLegendFormTopMargin = 4;
constexpr int kLegendFormRowVerticalPadding = 1;
constexpr int kLegendFormRowSpacing = 0;
constexpr int kLegendFormControlSpacing = 6;
constexpr int kLegendFormCompactControlSpacing = 3;
constexpr int kLegendColorIndicatorDiameter = 14;
constexpr int kLegendCheckRowLeftPadding = 6;
constexpr int kLegendFontRowRightPadding = 4;
constexpr int kLegendFooterTopPadding = 7;
constexpr auto kLegendImportFontLabel = "Import font file...";
constexpr auto kColorMapImportLabel = "Import...";

QString gLegendProjectVisualizationDirectory;
QString gLegendProjectFontDirectory;
QVector<int> gLegendProjectFontIds;
QHash<QString, QString> gLegendProjectFontFilesByFamily;
QStringList gLegendProjectFontFamilies;

QString normalizedLegendPath(const QString& path) {
    return QDir::fromNativeSeparators(QDir::cleanPath(path));
}

QStringList legendBuiltInFontFamilies() {
    return {QStringLiteral("Arial"), QStringLiteral("Courier"), QStringLiteral("Times")};
}

QString legendFontKey(const QString& family) {
    return family.trimmed().toLower();
}

QString legendProjectFontDirectoryForVisualizationDirectory(const QString& directory) {
    if (directory.trimmed().isEmpty()) {
        return {};
    }
    return normalizedLegendPath(QDir(directory).absoluteFilePath(QStringLiteral("fonts")));
}

QString fallbackLegendVisualizationDirectory() {
    return normalizedLegendPath(
        QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation))
            .filePath(QStringLiteral("visualization")));
}

void clearLegendProjectFonts() {
    for (int fontId : std::as_const(gLegendProjectFontIds)) {
        QFontDatabase::removeApplicationFont(fontId);
    }
    gLegendProjectFontIds.clear();
    gLegendProjectFontFilesByFamily.clear();
    gLegendProjectFontFamilies.clear();
}

QString uniqueLegendFontDestinationPath(const QString& sourcePath, const QString& fontDirectory) {
    const QFileInfo sourceInfo(sourcePath);
    QDir directory(fontDirectory);
    QString baseName = sourceInfo.completeBaseName().trimmed();
    if (baseName.isEmpty()) {
        baseName = QStringLiteral("font");
    }
    const QString suffix = sourceInfo.suffix().trimmed().isEmpty()
        ? QStringLiteral("ttf")
        : sourceInfo.suffix().trimmed();
    QString candidate = normalizedLegendPath(directory.absoluteFilePath(sourceInfo.fileName()));
    int index = 1;
    while (QFileInfo::exists(candidate)
           && QFileInfo(candidate).absoluteFilePath().compare(sourceInfo.absoluteFilePath(), Qt::CaseInsensitive) != 0) {
        candidate = normalizedLegendPath(
            directory.absoluteFilePath(QStringLiteral("%1_%2.%3").arg(baseName).arg(index).arg(suffix)));
        ++index;
    }
    return candidate;
}

QColor blendLegendColors(const QColor& first, const QColor& second, double ratio) {
    const double t = std::clamp(ratio, 0.0, 1.0);
    return QColor::fromRgbF(first.redF() * (1.0 - t) + second.redF() * t,
                            first.greenF() * (1.0 - t) + second.greenF() * t,
                            first.blueF() * (1.0 - t) + second.blueF() * t,
                            first.alphaF() * (1.0 - t) + second.alphaF() * t);
}

QColor legendAccentTextColor(const QColor& color) {
    return color.lightnessF() < 0.5 ? QColor("#ffffff") : QColor("#000000");
}

QPixmap legendColorIndicatorPixmap(const QColor& color) {
    QPixmap pixmap(kLegendColorIndicatorDiameter, kLegendColorIndicatorDiameter);
    pixmap.fill(Qt::transparent);

    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setPen(QPen(QColor(0, 0, 0, 92), 1.0));
    painter.setBrush(color.isValid() ? color : QColor(Qt::white));
    painter.drawEllipse(QRectF(0.5, 0.5, kLegendColorIndicatorDiameter - 1.0, kLegendColorIndicatorDiameter - 1.0));
    return pixmap;
}

QString legendColorCodeText(const QColor& color) {
    return color.isValid()
        ? color.name(QColor::HexArgb)
        : QStringLiteral("#ffffff");
}

void setLegendColorButton(QPushButton* button, const QColor& color) {
    if (button == nullptr) {
        return;
    }
    const QColor validColor = color.isValid() ? color : QColor(Qt::white);
    button->setProperty("storedColor", validColor);
    if (button->property("visualizationMiniColorPicker").toBool()) {
        button->setText(QString());
        button->setIcon(QIcon(legendColorIndicatorPixmap(validColor)));
        button->setIconSize(QSize(kLegendColorIndicatorDiameter, kLegendColorIndicatorDiameter));
        return;
    }
    const QString labelText = button->property("visualizationColorLabel").toString().trimmed();
    const QString colorCode = legendColorCodeText(validColor);
    button->setText(labelText.isEmpty()
        ? colorCode
        : QStringLiteral("%1 (%2)").arg(labelText, colorCode));
    button->setIcon(QIcon(legendColorIndicatorPixmap(validColor)));
    button->setIconSize(QSize(kLegendColorIndicatorDiameter, kLegendColorIndicatorDiameter));
}

QColor legendButtonColor(QPushButton* button) {
    if (button == nullptr) {
        return QColor(Qt::white);
    }
    const QColor color = button->property("storedColor").value<QColor>();
    return color.isValid() ? color : QColor(Qt::white);
}

void makeLegendWidthShrinkable(QWidget* widget) {
    if (widget == nullptr) {
        return;
    }
    widget->setMinimumWidth(0);
    QSizePolicy policy = widget->sizePolicy();
    policy.setHorizontalPolicy(QSizePolicy::Ignored);
    widget->setSizePolicy(policy);
}

int legendFontPixelSize(const QFont& font) {
    const int explicitPixelSize = font.pixelSize();
    if (explicitPixelSize > 0) {
        return std::max(explicitPixelSize - 1, 10);
    }
    return std::max(QFontMetrics(font).height() - 3, 10);
}

int legendCompactControlHeight(const QFont& font) {
    return std::max(22, legendFontPixelSize(font) + 8);
}

int legendCompressedControlHeight(const QFont& font) {
    return std::max(20, legendCompactControlHeight(font) - 2);
}

int legendInputControlHeight(const QFont& font) {
    return legendCompressedControlHeight(font);
}

int legendComboControlHeight(const QFont& font) {
    return legendCompressedControlHeight(font);
}

int legendColorPickerControlHeight(const QFont& font) {
    return legendCompressedControlHeight(font);
}

int legendMiniColorPickerWidth(int height) {
    return std::max(1, static_cast<int>(std::round(height * 1.5)));
}

int legendFieldLabelWidth(const QFont& font) {
    const int currentWidth = std::clamp(legendFontPixelSize(font) * 8, 90, 120);
    return static_cast<int>(std::ceil(currentWidth * 1.05 * 1.10));
}

int legendRowHeight(const QFont& font) {
    return legendCompactControlHeight(font) + (kLegendFormRowVerticalPadding * 2);
}

void updateLegendFieldLabelWidthForRow(QWidget* rowWidget) {
    if (rowWidget == nullptr) {
        return;
    }
    QLabel* label = nullptr;
    for (QLabel* candidate : rowWidget->findChildren<QLabel*>(QString(), Qt::FindDirectChildrenOnly)) {
        if (candidate->property("visualizationFieldLabel").toBool()) {
            label = candidate;
            break;
        }
    }
    if (label == nullptr) {
        return;
    }
    const int baseWidth = label->property("visualizationFieldLabelBaseWidth").toInt();
    const int naturalWidth = label->fontMetrics().horizontalAdvance(label->text()) + 12;
    const int targetWidth = std::max(baseWidth, naturalWidth);
    if (label->width() != targetWidth) {
        label->setFixedWidth(targetWidth);
    }
}

QIcon makeLegendAdvancedOptionsIcon(const QColor& color) {
    QPixmap pixmap(18, 18);
    pixmap.fill(Qt::transparent);

    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.translate(9.0, 9.0);
    painter.setPen(QPen(color, 1.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    painter.setBrush(Qt::NoBrush);
    for (int index = 0; index < 8; ++index) {
        painter.save();
        painter.rotate(index * 45.0);
        painter.drawLine(QPointF(0.0, -6.8), QPointF(0.0, -4.8));
        painter.restore();
    }
    painter.drawEllipse(QPointF(0.0, 0.0), 5.0, 5.0);
    painter.drawEllipse(QPointF(0.0, 0.0), 1.6, 1.6);
    return QIcon(pixmap);
}

class LegendConfigurationRowWidget final : public QWidget {
public:
    explicit LegendConfigurationRowWidget(QWidget* parent = nullptr)
        : QWidget(parent) {}

protected:
    void resizeEvent(QResizeEvent* event) override {
        QWidget::resizeEvent(event);
        updateLegendFieldLabelWidthForRow(this);
    }
};

class LegendCheckBox final : public QCheckBox {
public:
    explicit LegendCheckBox(const QString& text, QWidget* parent = nullptr)
        : QCheckBox(text, parent) {}

    QSize sizeHint() const override {
        const int indicatorSize = std::clamp(fontMetrics().height() - 2, 12, 14);
        const int width = indicatorSize + 6 + fontMetrics().horizontalAdvance(text()) + 4;
        return QSize(width, std::max(QCheckBox::sizeHint().height(), indicatorSize + 4));
    }

    QSize minimumSizeHint() const override {
        return sizeHint();
    }

protected:
    void paintEvent(QPaintEvent* event) override {
        Q_UNUSED(event);

        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing, true);

        const int indicatorSize = std::clamp(fontMetrics().height() - 2, 12, 14);
        const int spacing = 6;
        const int top = std::max(0, (height() - indicatorSize) / 2);
        const QRect indicatorRect = QStyle::visualRect(
            layoutDirection(),
            rect(),
            QRect(0, top, indicatorSize, indicatorSize));
        const QRect textRect = QStyle::visualRect(
            layoutDirection(),
            rect(),
            rect().adjusted(indicatorSize + spacing, 0, 0, 0));

        const QPalette::ColorGroup colorGroup = isEnabled() ? QPalette::Active : QPalette::Disabled;
        const QColor baseColor = palette().color(colorGroup, QPalette::Base);
        const QColor contrastColor = baseColor.lightnessF() < 0.5 ? QColor("#ffffff") : QColor("#000000");
        QColor borderColor = blendLegendColors(baseColor, contrastColor, baseColor.lightnessF() < 0.5 ? 0.55 : 0.42);
        QColor fillColor = blendLegendColors(baseColor, contrastColor, baseColor.lightnessF() < 0.5 ? 0.10 : 0.03);

        if (isChecked()) {
            fillColor = palette().color(colorGroup, QPalette::Highlight);
            const QColor checkedContrast = legendAccentTextColor(fillColor);
            borderColor = blendLegendColors(fillColor, checkedContrast, fillColor.lightnessF() < 0.5 ? 0.32 : 0.28);
        } else if (underMouse() && isEnabled()) {
            fillColor = blendLegendColors(fillColor, palette().color(QPalette::Highlight), 0.10);
        }
        if (!isEnabled()) {
            borderColor = palette().color(QPalette::Disabled, QPalette::Mid);
        }

        painter.setPen(QPen(borderColor, 1.2));
        painter.setBrush(fillColor);
        painter.drawRoundedRect(QRectF(indicatorRect).adjusted(0.6, 0.6, -0.6, -0.6), 2.0, 2.0);

        if (checkState() == Qt::PartiallyChecked) {
            const QColor markColor = legendAccentTextColor(fillColor);
            painter.setPen(QPen(markColor, 1.8, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            painter.drawLine(QPointF(indicatorRect.left() + 3.0, indicatorRect.center().y() + 0.5),
                             QPointF(indicatorRect.right() - 3.0, indicatorRect.center().y() + 0.5));
        } else if (isChecked()) {
            const QColor markColor = legendAccentTextColor(fillColor);
            QPainterPath mark;
            mark.moveTo(indicatorRect.left() + indicatorSize * 0.25, indicatorRect.top() + indicatorSize * 0.53);
            mark.lineTo(indicatorRect.left() + indicatorSize * 0.43, indicatorRect.top() + indicatorSize * 0.70);
            mark.lineTo(indicatorRect.left() + indicatorSize * 0.76, indicatorRect.top() + indicatorSize * 0.30);
            painter.setPen(QPen(markColor, 1.8, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            painter.drawPath(mark);
        }

        painter.setPen(palette().color(colorGroup, QPalette::Text));
        painter.drawText(textRect, QStyle::visualAlignment(layoutDirection(), Qt::AlignLeft) | Qt::AlignVCenter, text());
    }
};

class LegendMiniColorButton final : public QPushButton {
public:
    explicit LegendMiniColorButton(QWidget* parent = nullptr)
        : QPushButton(parent) {}

protected:
    void paintEvent(QPaintEvent* event) override {
        Q_UNUSED(event);

        QPainter painter(this);
        QStyleOptionButton option;
        initStyleOption(&option);
        option.text.clear();
        option.icon = QIcon();
        style()->drawControl(QStyle::CE_PushButton, &option, &painter, this);

        const QColor color = legendButtonColor(this);
        const int diameter = std::clamp(std::min(width(), height()) - 8,
                                        std::min(10, kLegendColorIndicatorDiameter),
                                        kLegendColorIndicatorDiameter);
        const QRectF circleRect((width() - diameter) * 0.5,
                                (height() - diameter) * 0.5,
                                diameter,
                                diameter);
        painter.setRenderHint(QPainter::Antialiasing, true);
        painter.setPen(QPen(QColor(0, 0, 0, 92), 1.0));
        painter.setBrush(color);
        painter.drawEllipse(circleRect.adjusted(0.5, 0.5, -0.5, -0.5));
    }
};

class LegendPropertiesDialog final : public QDialog {
public:
    explicit LegendPropertiesDialog(QWidget* parent = nullptr)
        : QDialog(parent) {}

    void setSearchEdit(QLineEdit* edit) { searchEdit_ = edit; }

protected:
    void keyPressEvent(QKeyEvent* event) override {
        if (event != nullptr && event->key() == Qt::Key_Escape) {
            if (searchEdit_ != nullptr && !searchEdit_->text().isEmpty() && searchEdit_->hasFocus()) {
                searchEdit_->clear();
                event->accept();
                return;
            }
        }
        if (event != nullptr
            && (event->key() == Qt::Key_Return || event->key() == Qt::Key_Enter)) {
            commitFocusedEditor();
            event->accept();
            return;
        }
        QDialog::keyPressEvent(event);
    }

private:
    void commitFocusedEditor() {
        QWidget* focused = focusWidget();
        for (QWidget* current = focused; current != nullptr; current = current->parentWidget()) {
            if (auto* spin = qobject_cast<QAbstractSpinBox*>(current)) {
                spin->interpretText();
                spin->clearFocus();
                return;
            }
            if (auto* combo = qobject_cast<QComboBox*>(current)) {
                combo->hidePopup();
                combo->clearFocus();
                return;
            }
            if (auto* edit = qobject_cast<QLineEdit*>(current)) {
                edit->clearFocus();
                return;
            }
        }
        if (focused != nullptr) {
            focused->clearFocus();
        }
    }

    QPointer<QLineEdit> searchEdit_;
};

void setLegendTitleJustification(vtkTextProperty* property, const QString& value) {
    if (property == nullptr) {
        return;
    }
    const QString justification = canonicalLegendJustification(value);
    if (justification == QStringLiteral("Left")) {
        property->SetJustificationToLeft();
    } else if (justification == QStringLiteral("Right")) {
        property->SetJustificationToRight();
    } else {
        property->SetJustificationToCentered();
    }
}

QString legendQtFontFamilyName(const QString& family) {
    const QString canonical = canonicalLegendFontFamily(family);
    const QStringList installedFamilies = QFontDatabase::families();
    auto findInstalledFamily = [&](const QString& requested) {
        for (const QString& candidate : installedFamilies) {
            if (candidate.compare(requested, Qt::CaseInsensitive) == 0) {
                return candidate;
            }
        }
        return requested;
    };
    if (canonical == QStringLiteral("Courier")) {
        return findInstalledFamily(QStringLiteral("Courier New"));
    }
    if (canonical == QStringLiteral("Times")) {
        return findInstalledFamily(QStringLiteral("Times New Roman"));
    }
    if (!legendProjectFontFile(canonical).isEmpty()) {
        return findInstalledFamily(canonical);
    }
    return findInstalledFamily(QStringLiteral("Arial"));
}

QFont legendQtFont(const LegendFontOptions& font) {
    QFont qtFont(legendQtFontFamilyName(font.family));
    qtFont.setPointSize(std::clamp(font.size, 1, 200));
    qtFont.setBold(font.bold);
    qtFont.setItalic(font.italic);
    return qtFont;
}

bool legendFormatAcceptsSingleDouble(const QString& format) {
    int conversions = 0;
    const QString trimmed = vtkLegendLabelFormat(format, QStringLiteral("%-#6.3g"));
    for (int i = 0; i < trimmed.size(); ++i) {
        if (trimmed.at(i) != QLatin1Char('%')) {
            continue;
        }
        ++i;
        if (i < trimmed.size() && trimmed.at(i) == QLatin1Char('%')) {
            continue;
        }
        while (i < trimmed.size() && QStringLiteral("-+#0 ").contains(trimmed.at(i))) {
            ++i;
        }
        while (i < trimmed.size() && trimmed.at(i).isDigit()) {
            ++i;
        }
        if (i < trimmed.size() && trimmed.at(i) == QLatin1Char('.')) {
            ++i;
            while (i < trimmed.size() && trimmed.at(i).isDigit()) {
                ++i;
            }
        }
        while (i < trimmed.size() && QStringLiteral("hlLjzt").contains(trimmed.at(i))) {
            ++i;
        }
        if (i >= trimmed.size()) {
            return false;
        }
        if (QStringLiteral("aAeEfFgG").contains(trimmed.at(i))) {
            ++conversions;
        } else {
            return false;
        }
    }
    return conversions == 1;
}

void drawColorMapPreviewBar(QPainter* painter,
                            const QRect& rect,
                            const QVariant& previewData,
                            bool importEntry,
                            const QPalette& palette) {
    if (painter == nullptr || rect.isEmpty()) {
        return;
    }

    painter->save();
    const QRect bounded = rect.adjusted(0, 2, 0, -2);
    if (const QPixmap pixmap = previewData.value<QPixmap>(); !pixmap.isNull()) {
        painter->drawPixmap(bounded, pixmap);
    } else {
        painter->fillRect(bounded, palette.color(QPalette::Base));
        QPen pen(palette.color(QPalette::Mid));
        if (importEntry) {
            pen.setStyle(Qt::DashLine);
        }
        painter->setPen(pen);
        painter->drawLine(bounded.left() + 3, bounded.center().y(), bounded.right() - 3, bounded.center().y());
        if (importEntry) {
            const QPoint center = bounded.center();
            painter->drawLine(center.x(), bounded.top() + 3, center.x(), bounded.bottom() - 3);
        }
    }
    painter->setPen(palette.color(QPalette::Mid));
    painter->drawRect(bounded.adjusted(0, 0, -1, -1));
    painter->restore();
}

} // namespace

// ===========================================================================
// Project Font Registry
// ===========================================================================
void scanLegendProjectFonts(const QString& visualizationDirectory) {
    const QString effectiveVizDir = visualizationDirectory.trimmed().isEmpty()
        ? fallbackLegendVisualizationDirectory()
        : normalizedLegendPath(visualizationDirectory);
    gLegendProjectVisualizationDirectory = effectiveVizDir;
    gLegendProjectFontDirectory = legendProjectFontDirectoryForVisualizationDirectory(effectiveVizDir);
    clearLegendProjectFonts();
    if (gLegendProjectFontDirectory.trimmed().isEmpty() || !QDir(gLegendProjectFontDirectory).exists()) {
        return;
    }

    const QStringList nameFilters = {
        QStringLiteral("*.ttf"),
        QStringLiteral("*.otf"),
        QStringLiteral("*.ttc"),
        QStringLiteral("*.otc")
    };
    QDirIterator iterator(gLegendProjectFontDirectory, nameFilters, QDir::Files, QDirIterator::NoIteratorFlags);
    QSet<QString> seenFamilies;
    while (iterator.hasNext()) {
        const QString fontPath = normalizedLegendPath(iterator.next());
        const int fontId = QFontDatabase::addApplicationFont(fontPath);
        if (fontId < 0) {
            continue;
        }
        gLegendProjectFontIds.push_back(fontId);
        for (const QString& family : QFontDatabase::applicationFontFamilies(fontId)) {
            const QString trimmed = family.trimmed();
            if (trimmed.isEmpty()) {
                continue;
            }
            const QString key = legendFontKey(trimmed);
            if (!seenFamilies.contains(key)) {
                gLegendProjectFontFamilies.push_back(trimmed);
                seenFamilies.insert(key);
            }
            if (!gLegendProjectFontFilesByFamily.contains(key)) {
                gLegendProjectFontFilesByFamily.insert(key, fontPath);
            }
        }
    }
    gLegendProjectFontFamilies.sort(Qt::CaseInsensitive);
}

QString legendProjectFontDirectory() {
    if (gLegendProjectFontDirectory.trimmed().isEmpty()) {
        scanLegendProjectFonts(QString());
    }
    return gLegendProjectFontDirectory;
}

QStringList legendAvailableFontFamilies() {
    QStringList result = legendBuiltInFontFamilies();
    for (const QString& family : std::as_const(gLegendProjectFontFamilies)) {
        bool duplicate = false;
        for (const QString& existing : std::as_const(result)) {
            if (existing.compare(family, Qt::CaseInsensitive) == 0) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            result.push_back(family);
        }
    }
    return result;
}

QString legendProjectFontFile(const QString& family) {
    return gLegendProjectFontFilesByFamily.value(legendFontKey(family));
}

bool importLegendFontFile(const QString& sourcePath, QWidget* parent, QString* importedFamily) {
    if (importedFamily != nullptr) {
        importedFamily->clear();
    }
    const QFileInfo sourceInfo(sourcePath);
    if (!sourceInfo.exists() || !sourceInfo.isFile()) {
        QMessageBox::warning(parent,
                             QObject::tr("Import Font"),
                             QObject::tr("The selected font file does not exist."));
        return false;
    }
    const QString targetFontDir = legendProjectFontDirectory();
    if (targetFontDir.trimmed().isEmpty()) {
        QMessageBox::warning(parent,
                             QObject::tr("Import Font"),
                             QObject::tr("No font directory is available for importing."));
        return false;
    }
    if (!QDir().mkpath(targetFontDir)) {
        QMessageBox::warning(parent,
                             QObject::tr("Import Font"),
                             QObject::tr("Cannot create project font directory:\n%1").arg(targetFontDir));
        return false;
    }

    const QString destinationPath = uniqueLegendFontDestinationPath(sourceInfo.absoluteFilePath(), targetFontDir);
    const bool sameFile = QFileInfo(destinationPath).absoluteFilePath().compare(
                              sourceInfo.absoluteFilePath(), Qt::CaseInsensitive) == 0;
    if (!sameFile) {
        if (!QFile::copy(sourceInfo.absoluteFilePath(), destinationPath)) {
            QMessageBox::warning(parent,
                                 QObject::tr("Import Font"),
                                 QObject::tr("Cannot copy font into project:\n%1").arg(destinationPath));
            return false;
        }
    }

    const int probeFontId = QFontDatabase::addApplicationFont(destinationPath);
    if (probeFontId < 0) {
        if (!sameFile) {
            QFile::remove(destinationPath);
        }
        QMessageBox::warning(parent,
                             QObject::tr("Import Font"),
                             QObject::tr("The selected file could not be loaded as a font."));
        return false;
    }
    const QStringList families = QFontDatabase::applicationFontFamilies(probeFontId);
    QFontDatabase::removeApplicationFont(probeFontId);
    if (families.isEmpty()) {
        if (!sameFile) {
            QFile::remove(destinationPath);
        }
        QMessageBox::warning(parent,
                             QObject::tr("Import Font"),
                             QObject::tr("The selected font did not expose any font family."));
        return false;
    }

    scanLegendProjectFonts(gLegendProjectVisualizationDirectory);
    if (importedFamily != nullptr) {
        *importedFamily = families.front().trimmed();
    }
    return true;
}

QString nativeLegendFontFile(const QString& family, bool bold, bool italic) {
    const QString canonical = canonicalLegendFontFamily(family);
    const QString projectFontFile = legendProjectFontFile(canonical);
    if (!projectFontFile.isEmpty() && QFileInfo::exists(projectFontFile)) {
        return projectFontFile;
    }
#ifdef Q_OS_WIN
    const QString windowsFonts = QStringLiteral("C:/Windows/Fonts/");
    QStringList fileNames;
    if (canonical == QStringLiteral("Courier")) {
        if (bold && italic) {
            fileNames << QStringLiteral("courbi.ttf");
        } else if (bold) {
            fileNames << QStringLiteral("courbd.ttf");
        } else if (italic) {
            fileNames << QStringLiteral("couri.ttf");
        }
        fileNames << QStringLiteral("cour.ttf");
    } else if (canonical == QStringLiteral("Times")) {
        if (bold && italic) {
            fileNames << QStringLiteral("timesbi.ttf");
        } else if (bold) {
            fileNames << QStringLiteral("timesbd.ttf");
        } else if (italic) {
            fileNames << QStringLiteral("timesi.ttf");
        }
        fileNames << QStringLiteral("times.ttf");
    } else {
        if (bold && italic) {
            fileNames << QStringLiteral("arialbi.ttf");
        } else if (bold) {
            fileNames << QStringLiteral("arialbd.ttf");
        } else if (italic) {
            fileNames << QStringLiteral("ariali.ttf");
        }
        fileNames << QStringLiteral("arial.ttf")
                  << QStringLiteral("Arial.ttf")
                  << QStringLiteral("ARIAL.TTF");
    }
    QStringList fontDirs{windowsFonts};
    fontDirs.append(QStandardPaths::standardLocations(QStandardPaths::FontsLocation));
    for (const QString& dir : fontDirs) {
        const QDir fontDir(dir);
        for (const QString& fileName : fileNames) {
            const QString path = fontDir.absoluteFilePath(fileName);
            if (QFileInfo::exists(path)) {
                return path;
            }
        }
    }
#else
    Q_UNUSED(canonical);
    Q_UNUSED(bold);
    Q_UNUSED(italic);
#endif
    return {};
}

void setLegendTextPropertyFont(vtkTextProperty* property, const LegendFontOptions& font) {
    if (property == nullptr) {
        return;
    }
    const QString family = canonicalLegendFontFamily(font.family);
    const QString fontFile = nativeLegendFontFile(family, font.bold, font.italic);
    if (!fontFile.isEmpty()) {
        const QByteArray fontFileUtf8 = fontFile.toUtf8();
        property->SetFontFamily(VTK_FONT_FILE);
        property->SetFontFile(fontFileUtf8.constData());
    } else if (family == QStringLiteral("Courier")) {
        property->SetFontFamilyToCourier();
    } else if (family == QStringLiteral("Times")) {
        property->SetFontFamilyToTimes();
    } else {
        property->SetFontFamilyToArial();
    }
    const QColor color = font.color.isValid() ? font.color : QColor(0, 0, 0);
    property->SetFontSize(std::clamp(font.size, 1, 200));
    property->SetColor(color.redF(), color.greenF(), color.blueF());
    property->SetOpacity(std::clamp(font.opacity, 0.0, 1.0) * color.alphaF());
    property->SetBold(font.bold ? 1 : 0);
    property->SetItalic(font.italic ? 1 : 0);
    property->SetShadow(font.shadow ? 1 : 0);
    property->SetShadowOffset(2, -2);
}

// ===========================================================================
// Canonical Option Normalizers & Formatting
// ===========================================================================
QString canonicalLegendOrientation(const QString& value) {
    return value.trimmed().compare(QStringLiteral("Horizontal"), Qt::CaseInsensitive) == 0
        ? QStringLiteral("Horizontal")
        : QStringLiteral("Vertical");
}

int vtkLegendOrientation(const QString& value) {
    return canonicalLegendOrientation(value) == QStringLiteral("Horizontal")
        ? VTK_ORIENT_HORIZONTAL
        : VTK_ORIENT_VERTICAL;
}

QString canonicalLegendWindowLocation(const QString& value) {
    const QString normalized = value.trimmed().toLower();
    if (normalized == QStringLiteral("lower left")) return QStringLiteral("Lower Left");
    if (normalized == QStringLiteral("lower right")) return QStringLiteral("Lower Right");
    if (normalized == QStringLiteral("lower center")) return QStringLiteral("Lower Center");
    if (normalized == QStringLiteral("upper left")) return QStringLiteral("Upper Left");
    if (normalized == QStringLiteral("upper right")) return QStringLiteral("Upper Right");
    if (normalized == QStringLiteral("upper center")) return QStringLiteral("Upper Center");
    return QStringLiteral("Any Location");
}

QString legendWindowLocationDisplay(const QString& value) {
    const QString canonical = canonicalLegendWindowLocation(value);
    if (canonical == QStringLiteral("Lower Left")) return QStringLiteral("Lower left");
    if (canonical == QStringLiteral("Lower Right")) return QStringLiteral("Lower right");
    if (canonical == QStringLiteral("Lower Center")) return QStringLiteral("Lower center");
    if (canonical == QStringLiteral("Upper Left")) return QStringLiteral("Upper left");
    if (canonical == QStringLiteral("Upper Right")) return QStringLiteral("Upper right");
    if (canonical == QStringLiteral("Upper Center")) return QStringLiteral("Upper center");
    return QStringLiteral("Any location");
}

int vtkLegendWindowLocation(const QString& value) {
    const QString canonical = canonicalLegendWindowLocation(value);
    if (canonical == QStringLiteral("Lower Left")) return vtkBorderRepresentation::LowerLeftCorner;
    if (canonical == QStringLiteral("Lower Right")) return vtkBorderRepresentation::LowerRightCorner;
    if (canonical == QStringLiteral("Lower Center")) return vtkBorderRepresentation::LowerCenter;
    if (canonical == QStringLiteral("Upper Left")) return vtkBorderRepresentation::UpperLeftCorner;
    if (canonical == QStringLiteral("Upper Right")) return vtkBorderRepresentation::UpperRightCorner;
    if (canonical == QStringLiteral("Upper Center")) return vtkBorderRepresentation::UpperCenter;
    return vtkBorderRepresentation::AnyLocation;
}

QString canonicalLegendJustification(const QString& value) {
    const QString normalized = value.trimmed().toLower();
    if (normalized == QStringLiteral("left")) return QStringLiteral("Left");
    if (normalized == QStringLiteral("right")) return QStringLiteral("Right");
    return QStringLiteral("Centered");
}

QString canonicalLegendTitleOrientation(const QString& value) {
    return value.trimmed().compare(QStringLiteral("Horizontal"), Qt::CaseInsensitive) == 0
        ? QStringLiteral("Horizontal")
        : QStringLiteral("Vertical");
}

QStringList legendTitlePositionItems() {
    return {QStringLiteral("Left"),
            QStringLiteral("Right"),
            QStringLiteral("Top"),
            QStringLiteral("Bottom")};
}

QString canonicalLegendTitlePosition(const QString& value) {
    const QString normalized = value.trimmed().toLower();
    if (normalized == QStringLiteral("right")) return QStringLiteral("Right");
    if (normalized == QStringLiteral("top") || normalized == QStringLiteral("upper")) return QStringLiteral("Top");
    if (normalized == QStringLiteral("bottom") || normalized == QStringLiteral("lower")) return QStringLiteral("Bottom");
    return QStringLiteral("Left");
}

QString canonicalLegendFontFamily(const QString& value) {
    const QString trimmed = value.trimmed();
    if (trimmed.isEmpty()) {
        return QStringLiteral("Arial");
    }
    for (const QString& family : legendAvailableFontFamilies()) {
        if (family.compare(trimmed, Qt::CaseInsensitive) == 0) {
            return family;
        }
    }
    const QString normalized = trimmed.toLower();
    if (normalized.contains(QStringLiteral("courier"))) return QStringLiteral("Courier");
    if (normalized.contains(QStringLiteral("times"))) return QStringLiteral("Times");
    if (normalized.contains(QStringLiteral("arial"))) return QStringLiteral("Arial");
    return trimmed;
}

QString canonicalLegendTickAnnotationPosition(const QString& value) {
    const QString normalized = value.trimmed().toLower();
    if (normalized == QStringLiteral("left")
        || normalized == QStringLiteral("bottom")
        || normalized == QStringLiteral("left/bottom")
        || normalized.startsWith(QStringLiteral("ticks left"))
        || normalized.startsWith(QStringLiteral("ticks bottom"))) {
        return QStringLiteral("Ticks left/bottom, annotations right/top");
    }
    return QStringLiteral("Ticks right/top, annotations left/bottom");
}

QStringList legendTickPositionItems(const QString& orientation) {
    return vtkLegendOrientation(orientation) == VTK_ORIENT_HORIZONTAL
        ? QStringList{QStringLiteral("Top"), QStringLiteral("Bottom")}
        : QStringList{QStringLiteral("Right"), QStringLiteral("Left")};
}

QString legendTickPositionDisplay(const QString& storedPosition, const QString& orientation) {
    const bool leftOrBottom = canonicalLegendTickAnnotationPosition(storedPosition).startsWith(QStringLiteral("Ticks left"));
    if (vtkLegendOrientation(orientation) == VTK_ORIENT_HORIZONTAL) {
        return leftOrBottom ? QStringLiteral("Bottom") : QStringLiteral("Top");
    }
    return leftOrBottom ? QStringLiteral("Left") : QStringLiteral("Right");
}

QString legendTickPositionFromDisplay(const QString& displayPosition) {
    const QString normalized = displayPosition.trimmed().toLower();
    if (normalized == QStringLiteral("left") || normalized == QStringLiteral("bottom")) {
        return QStringLiteral("Ticks left/bottom, annotations right/top");
    }
    return QStringLiteral("Ticks right/top, annotations left/bottom");
}

QString canonicalLegendTickDirection(const QString& value) {
    const QString normalized = value.trimmed().toLower();
    if (normalized.contains(QStringLiteral("through"))) return QStringLiteral("Through");
    if (normalized.contains(QStringLiteral("center"))) return QStringLiteral("Centered");
    if (normalized.contains(QStringLiteral("in"))) return QStringLiteral("Inward");
    return QStringLiteral("Outward");
}

int legendInteriorTickLabelCount(const LegendOptions& options) {
    return std::clamp(options.labelCount, 0, 64);
}

int legendTotalTickLabelCount(const LegendOptions& options) {
    const int interiorCount = legendInteriorTickLabelCount(options);
    return options.addRangeLabels ? interiorCount + 2 : interiorCount;
}

double legendTickFractionForIndex(int index, const LegendOptions& options) {
    const int interiorCount = legendInteriorTickLabelCount(options);
    if (options.addRangeLabels) {
        const int totalCount = interiorCount + 2;
        return totalCount <= 1 ? 0.0 : static_cast<double>(index) / static_cast<double>(totalCount - 1);
    }
    return static_cast<double>(index + 1) / static_cast<double>(interiorCount + 1);
}

QStringList legendComponentFormatItems() {
    return {QStringLiteral("Same line as title (space)"),
            QStringLiteral("Same line as title (dash)"),
            QStringLiteral("Same line as title (comma)"),
            QStringLiteral("Same line as title (bracket)"),
            QStringLiteral("New line"),
            QStringLiteral("New line (bracket)")};
}

QString canonicalLegendComponentFormat(const QString& value) {
    const QString normalized = value.trimmed().toLower();
    if (normalized == QStringLiteral("same line as title (space)")
        || normalized == QStringLiteral("same line (space)")
        || normalized == QStringLiteral("space")) {
        return QStringLiteral("Same line as title (space)");
    }
    if (normalized == QStringLiteral("same line as title (dash)")
        || normalized == QStringLiteral("same line (dash)")
        || normalized == QStringLiteral("dash")) {
        return QStringLiteral("Same line as title (dash)");
    }
    if (normalized == QStringLiteral("same line as title (comma)")
        || normalized == QStringLiteral("same line (comma)")
        || normalized == QStringLiteral("comma")) {
        return QStringLiteral("Same line as title (comma)");
    }
    if (normalized == QStringLiteral("same line as title (bracket)")
        || normalized == QStringLiteral("same line (bracket)")
        || normalized == QStringLiteral("bracket")) {
        return QStringLiteral("Same line as title (bracket)");
    }
    if (normalized == QStringLiteral("new line (dash)")
        || normalized == QStringLiteral("new line (comma)")
        || normalized == QStringLiteral("new line")) {
        return QStringLiteral("New line");
    }
    if (normalized == QStringLiteral("new line (bracket)")) {
        return QStringLiteral("New line (bracket)");
    }
    return QStringLiteral("Same line as title (space)");
}

bool legendComponentFormatUsesNewLine(const QString& value) {
    return canonicalLegendComponentFormat(value).startsWith(QStringLiteral("New line"));
}

QString formattedLegendTitleText(const LegendOptions& options) {
    const QString title = options.title.trimmed();
    const QString component = options.componentTitle.trimmed();
    if (component.isEmpty()) {
        return title;
    }
    if (title.isEmpty()) {
        return component;
    }

    const QString format = canonicalLegendComponentFormat(options.componentFormat);
    if (format == QStringLiteral("Same line as title (space)")) return QStringLiteral("%1 %2").arg(title, component);
    if (format == QStringLiteral("Same line as title (comma)")) return QStringLiteral("%1, %2").arg(title, component);
    if (format == QStringLiteral("Same line as title (bracket)")) return QStringLiteral("%1 (%2)").arg(title, component);
    if (format == QStringLiteral("New line")) return QStringLiteral("%1\n%2").arg(title, component);
    if (format == QStringLiteral("New line (bracket)")) return QStringLiteral("%1\n(%2)").arg(title, component);
    return QStringLiteral("%1 - %2").arg(title, component);
}

QString vtkLegendLabelFormat(const QString& value, const QString& fallback) {
    QString format = value.trimmed();
    if (format.startsWith(QStringLiteral("{:")) && format.endsWith(QLatin1Char('}'))) {
        format = format.mid(2, format.size() - 3).trimmed();
    } else if (format.startsWith(QLatin1Char('{')) && format.endsWith(QLatin1Char('}'))) {
        format = format.mid(1, format.size() - 2).trimmed();
    }
    if (!format.contains(QLatin1Char('%'))) {
        return fallback;
    }
    return format;
}

QString formattedLegendNumber(double value, const QString& format) {
    const QString effectiveFormat = vtkLegendLabelFormat(format, QStringLiteral("%-#6.3g"));
    if (legendFormatAcceptsSingleDouble(effectiveFormat)) {
        char buffer[128] = {};
        const QByteArray formatUtf8 = effectiveFormat.toUtf8();
        const int count = std::snprintf(buffer, sizeof(buffer), formatUtf8.constData(), value);
        if (count > 0) {
            return QString::fromUtf8(buffer).trimmed();
        }
    }
    return QLocale::c().toString(value, 'g', 3);
}

int estimateLegendAnnotationWidthPixels(const LegendOptions& options, vtkScalarsToColors* lookupTable) {
    QStringList labels;
    if (options.drawTickLabels) {
        double range[2] = {0.0, 1.0};
        if (lookupTable != nullptr) {
            double* lookupRange = lookupTable->GetRange();
            if (lookupRange != nullptr) {
                range[0] = lookupRange[0];
                range[1] = lookupRange[1];
            }
        }
        const int count = legendTotalTickLabelCount(options);
        const QString labelFormat = options.automaticLabelFormat
            ? QStringLiteral("%-#6.3g")
            : vtkLegendLabelFormat(options.labelFormat, QStringLiteral("%-#6.3g"));
        const QString rangeFormat = options.automaticLabelFormat
            ? QStringLiteral("%-#6.3g")
            : vtkLegendLabelFormat(options.rangeLabelFormat, labelFormat);
        for (int i = 0; i < count; ++i) {
            const double t = legendTickFractionForIndex(i, options);
            const bool isEndpoint = options.addRangeLabels && (i == 0 || i == count - 1);
            labels.push_back(formattedLegendNumber(range[0] + (range[1] - range[0]) * t,
                                                   isEndpoint ? rangeFormat : labelFormat));
        }
    }
    if (options.drawAnnotations && options.drawNanAnnotation && !options.nanAnnotation.trimmed().isEmpty()) {
        labels.push_back(options.nanAnnotation.trimmed());
    }

    QFontMetrics metrics(legendQtFont(options.textFont));
    int width = 0;
    for (const QString& label : labels) {
        width = std::max(width, metrics.horizontalAdvance(label));
    }
    return std::max(0, width);
}

int defaultLegendTitlePaddingPixels(const LegendOptions& options, vtkScalarsToColors* lookupTable) {
    Q_UNUSED(options);
    Q_UNUSED(lookupTable);
    return 50;
}

int effectiveLegendTitlePaddingPixels(const LegendOptions& options, vtkScalarsToColors* lookupTable) {
    if (options.titlePadding >= 0) {
        return std::clamp(options.titlePadding, 0, 512);
    }
    return defaultLegendTitlePaddingPixels(options, lookupTable);
}

vtkSmartPointer<vtkLookupTable> reversedLookupTable(vtkLookupTable* source) {
    if (source == nullptr) {
        return nullptr;
    }
    vtkSmartPointer<vtkLookupTable> reversed = vtkSmartPointer<vtkLookupTable>::New();
    reversed->DeepCopy(source);
    const int count = source->GetNumberOfTableValues();
    for (int i = 0; i < count; ++i) {
        double rgba[4] = {0.0, 0.0, 0.0, 1.0};
        source->GetTableValue(count - 1 - i, rgba);
        reversed->SetTableValue(i, rgba);
    }
    reversed->Build();
    return reversed;
}

QColor chooseLegendColor(const QColor& initialColor, QWidget* parent, const QString& title) {
    QPointer<QColorDialog> dialog = new QColorDialog(
        initialColor.isValid() ? initialColor : QColor(Qt::white), parent);
    const auto cleanup = qScopeGuard([&]() { delete dialog.data(); });
    dialog->setWindowTitle(title);
    dialog->setOption(QColorDialog::ShowAlphaChannel, true);
    auto renameAlphaLabels = [dialog]() {
        if (!dialog) {
            return;
        }
        for (QLabel* label : dialog->findChildren<QLabel*>()) {
            const QString text = label->text();
            if (text.contains(QStringLiteral("Alpha"), Qt::CaseInsensitive)) {
                QString opacityText = text;
                opacityText.replace(QStringLiteral("Alpha channel"), QStringLiteral("Opacity"), Qt::CaseInsensitive);
                opacityText.replace(QStringLiteral("Alpha"), QStringLiteral("Opacity"), Qt::CaseInsensitive);
                label->setText(opacityText);
            }
        }
    };
    renameAlphaLabels();
    QTimer::singleShot(0, dialog.data(), renameAlphaLabels);
    const int result = dialog->exec();
    return dialog && result == QDialog::Accepted ? dialog->selectedColor() : QColor();
}

// ===========================================================================
// CoolLbmScalarBarActor
// ===========================================================================
vtkStandardNewMacro(CoolLbmScalarBarActor);

CoolLbmScalarBarActor::CoolLbmScalarBarActor() {
    foregroundTickCoordinate_ = vtkSmartPointer<vtkCoordinate>::New();
    foregroundTickCoordinate_->SetCoordinateSystemToNormalizedViewport();
    foregroundTickMapper_ = vtkSmartPointer<vtkPolyDataMapper2D>::New();
    foregroundTickMapper_->SetTransformCoordinate(foregroundTickCoordinate_);
    foregroundTickActor_ = vtkSmartPointer<vtkActor2D>::New();
    foregroundTickActor_->SetMapper(foregroundTickMapper_);
    foregroundTickActor_->SetLayerNumber(10);
    foregroundTickActor_->GetProperty()->SetDisplayLocationToForeground();
    foregroundTickActor_->VisibilityOff();
}

void CoolLbmScalarBarActor::setForegroundTickOverlay(vtkPolyData* polyData,
                                                     const QColor& color,
                                                     double lineWidth,
                                                     bool visible) {
    if (foregroundTickActor_ == nullptr || foregroundTickMapper_ == nullptr) {
        return;
    }
    foregroundTickMapper_->SetInputData(polyData);
    foregroundTickActor_->SetVisibility(visible && polyData != nullptr);
    foregroundTickActor_->GetProperty()->SetColor(color.redF(), color.greenF(), color.blueF());
    foregroundTickActor_->GetProperty()->SetOpacity(static_cast<double>(color.alpha()) / 255.0);
    foregroundTickActor_->GetProperty()->SetLineWidth(static_cast<float>(std::max(0.0, lineWidth)));
    foregroundTickActor_->GetProperty()->SetDisplayLocationToForeground();
    foregroundTickActor_->SetLayerNumber(10);
    this->Modified();
}

int CoolLbmScalarBarActor::RenderOverlay(vtkViewport* viewport) {
    int rendered = this->Superclass::RenderOverlay(viewport);
    if (foregroundTickActor_ != nullptr && foregroundTickActor_->GetVisibility()) {
        rendered += foregroundTickActor_->RenderOverlay(viewport);
    }
    return rendered;
}

bool CoolLbmScalarBarActor::scalarBarPixelRect(vtkViewport* viewport, QRectF* rect) {
    if (viewport == nullptr || rect == nullptr || !this->RebuildLayoutIfNeeded(viewport) || this->P == nullptr) {
        return false;
    }
    const vtkScalarBarBox& box = this->P->ScalarBarBox;
    const int* origin = this->PositionCoordinate->GetComputedViewportValue(viewport);
    const bool horizontal = this->GetOrientation() == VTK_ORIENT_HORIZONTAL;
    const int width = horizontal ? box.Size[1] : box.Size[0];
    const int height = horizontal ? box.Size[0] : box.Size[1];
    if (width <= 0 || height <= 0) {
        return false;
    }
    *rect = QRectF(origin[0] + box.Posn[0], origin[1] + box.Posn[1], width, height);
    return true;
}

// ===========================================================================
// ScalarBarOverlayBundle
// ===========================================================================
ScalarBarOverlayBundle::ScalarBarOverlayBundle() = default;

ScalarBarOverlayBundle::~ScalarBarOverlayBundle() {
    detachFromRenderer(attachedRenderer_);
}

void ScalarBarOverlayBundle::attachToRenderer(vtkRenderer* renderer,
                                              vtkRenderWindowInteractor* interactor,
                                              bool enableInteractiveWidget,
                                              int viewportWidth,
                                              int viewportHeight,
                                              InteractionCallback onInteraction) {
    detachFromRenderer(attachedRenderer_);
    if (renderer == nullptr) {
        return;
    }
    attachedRenderer_ = renderer;

    auto addProp = [&](vtkProp* prop) {
        if (prop != nullptr) {
            renderer->AddViewProp(prop);
            managedProps_.push_back(prop);
        }
    };

    backgroundPolyData = vtkSmartPointer<vtkPolyData>::New();
    vtkSmartPointer<vtkPolyDataMapper2D> bgMapper = vtkSmartPointer<vtkPolyDataMapper2D>::New();
    bgMapper->SetInputData(backgroundPolyData);
    vtkSmartPointer<vtkCoordinate> bgCoord = vtkSmartPointer<vtkCoordinate>::New();
    bgCoord->SetCoordinateSystemToNormalizedViewport();
    bgMapper->SetTransformCoordinate(bgCoord);
    scalarBarBackground = vtkSmartPointer<vtkActor2D>::New();
    scalarBarBackground->SetMapper(bgMapper);
    scalarBarBackground->VisibilityOff();
    addProp(scalarBarBackground);

    scalarBar = vtkSmartPointer<CoolLbmScalarBarActor>::New();
    if (baseLookupTable != nullptr) {
        vtkSmartPointer<vtkLookupTable> legendLut = options.reverseLegend
            ? reversedLookupTable(baseLookupTable)
            : baseLookupTable;
        scalarBar->SetLookupTable(legendLut);
    }
    addProp(scalarBar);

    ticksPolyData = vtkSmartPointer<vtkPolyData>::New();
    vtkSmartPointer<vtkPolyDataMapper2D> ticksMapper = vtkSmartPointer<vtkPolyDataMapper2D>::New();
    ticksMapper->SetInputData(ticksPolyData);
    vtkSmartPointer<vtkCoordinate> ticksCoord = vtkSmartPointer<vtkCoordinate>::New();
    ticksCoord->SetCoordinateSystemToNormalizedViewport();
    ticksMapper->SetTransformCoordinate(ticksCoord);
    scalarBarTicks = vtkSmartPointer<vtkActor2D>::New();
    scalarBarTicks->SetMapper(ticksMapper);
    scalarBarTicks->SetLayerNumber(10);
    scalarBarTicks->GetProperty()->SetDisplayLocationToForeground();
    scalarBarTicks->VisibilityOff();
    addProp(scalarBarTicks);

    scalarBarTitle = vtkSmartPointer<vtkTextActor>::New();
    scalarBarTitle->SetTextScaleModeToNone();
    scalarBarTitle->SetLayerNumber(2);
    scalarBarTitle->VisibilityOff();
    addProp(scalarBarTitle);

    outlinePolyData = vtkSmartPointer<vtkPolyData>::New();
    vtkSmartPointer<vtkPolyDataMapper2D> outlineMapper = vtkSmartPointer<vtkPolyDataMapper2D>::New();
    outlineMapper->SetInputData(outlinePolyData);
    vtkSmartPointer<vtkCoordinate> outlineCoord = vtkSmartPointer<vtkCoordinate>::New();
    outlineCoord->SetCoordinateSystemToNormalizedViewport();
    outlineMapper->SetTransformCoordinate(outlineCoord);
    scalarBarOutline = vtkSmartPointer<vtkActor2D>::New();
    scalarBarOutline->SetMapper(outlineMapper);
    scalarBarOutline->VisibilityOff();
    addProp(scalarBarOutline);

    callbackState_ = std::make_shared<CallbackState>();
    callbackState_->bundle = this;
    callbackState_->renderer = renderer;
    callbackState_->viewportWidth = std::max(1, viewportWidth);
    callbackState_->viewportHeight = std::max(1, viewportHeight);
    callbackState_->callback = std::move(onInteraction);

    if (enableInteractiveWidget && interactor != nullptr) {
        scalarBarWidget = vtkSmartPointer<vtkScalarBarWidget>::New();
        scalarBarWidget->SetInteractor(interactor);
        scalarBarWidget->SetScalarBarActor(scalarBar);
        scalarBarWidget->On();

        scalarBarCallback = vtkSmartPointer<vtkCallbackCommand>::New();
        scalarBarCallback->SetClientData(callbackState_.get());
        scalarBarCallback->SetCallback([](vtkObject* caller, unsigned long eventId, void* clientData, void*) {
            auto* state = static_cast<CallbackState*>(clientData);
            auto* widget = vtkScalarBarWidget::SafeDownCast(caller);
            if (state == nullptr || state->bundle == nullptr || widget == nullptr) {
                return;
            }
            ScalarBarOverlayBundle* self = state->bundle;
            if (vtkScalarBarRepresentation* rep = widget->GetScalarBarRepresentation()) {
                const double* pos = rep->GetPositionCoordinate()->GetValue();
                self->options.position[0] = pos[0];
                self->options.position[1] = pos[1];
                self->options.windowLocation = QStringLiteral("Any Location");
                self->syncFromRepresentation();
            }
            int vw = state->viewportWidth;
            int vh = state->viewportHeight;
            if (state->renderer != nullptr && state->renderer->GetRenderWindow() != nullptr) {
                const int* sz = state->renderer->GetRenderWindow()->GetSize();
                if (sz != nullptr && sz[0] > 0 && sz[1] > 0) {
                    vw = sz[0];
                    vh = sz[1];
                }
            }
            self->syncCustomOverlays(state->renderer, vw, vh, self->options);
            self->syncBackgroundAndOutline(vw, vh, self->options);
            if (state->callback) {
                state->callback(self->displayerId, self->options, eventId == vtkCommand::EndInteractionEvent);
            }
        });
        scalarBarWidget->AddObserver(vtkCommand::InteractionEvent, scalarBarCallback);
        scalarBarWidget->AddObserver(vtkCommand::EndInteractionEvent, scalarBarCallback);
    }

    applyOptions(renderer, viewportWidth, viewportHeight, options);
}

void ScalarBarOverlayBundle::detachFromRenderer(vtkRenderer* renderer) {
    if (scalarBarWidget != nullptr) {
        if (scalarBarCallback != nullptr) {
            scalarBarWidget->RemoveObserver(scalarBarCallback);
        }
        scalarBarWidget->Off();
        scalarBarWidget->SetInteractor(nullptr);
        scalarBarWidget = nullptr;
    }
    scalarBarCallback = nullptr;
    if (callbackState_) {
        callbackState_->bundle = nullptr;
        callbackState_->renderer = nullptr;
        callbackState_->callback = {};
    }
    callbackState_.reset();

    vtkRenderer* targetRenderer = renderer != nullptr ? renderer : attachedRenderer_;
    if (targetRenderer != nullptr) {
        for (const auto& prop : std::as_const(managedProps_)) {
            if (prop != nullptr) {
                targetRenderer->RemoveViewProp(prop);
            }
        }
    }
    managedProps_.clear();
    scalarBarTickLabels.clear();
    scalarBar = nullptr;
    scalarBarBackground = nullptr;
    backgroundPolyData = nullptr;
    scalarBarTicks = nullptr;
    ticksPolyData = nullptr;
    scalarBarTitle = nullptr;
    scalarBarOutline = nullptr;
    outlinePolyData = nullptr;
    attachedRenderer_ = nullptr;
}

void ScalarBarOverlayBundle::syncFromRepresentation() {
    if (scalarBar == nullptr || scalarBarWidget == nullptr) {
        return;
    }
    vtkScalarBarRepresentation* rep = scalarBarWidget->GetScalarBarRepresentation();
    if (rep == nullptr) {
        return;
    }
    const double* position = rep->GetPositionCoordinate()->GetValue();
    const double* size = rep->GetPosition2Coordinate()->GetValue();
    scalarBar->GetPositionCoordinate()->SetCoordinateSystemToNormalizedViewport();
    scalarBar->GetPositionCoordinate()->SetValue(position[0], position[1]);
    scalarBar->GetPosition2Coordinate()->SetCoordinateSystemToNormalizedViewport();
    scalarBar->GetPosition2Coordinate()->SetValue(size[0], size[1]);
    scalarBar->Modified();
}

void ScalarBarOverlayBundle::syncLinkedTransferFunctions(const LegendOptions& opts) {
    if (linkedTransferFunctions.isEmpty() || colorMapName.isEmpty()) {
        return;
    }
    const bool effectiveInverted = baseInverted ^ opts.reverseLegend;
    auto rebuilt = ColorMapCatalog::instance().buildLut(
        colorMapName,
        scalarRange[0],
        scalarRange[1],
        effectiveInverted,
        opts.nanColor,
        opts.addRangeAnnotations,
        opts.belowRangeColor,
        opts.aboveRangeColor);
    if (bandedContour) {
        rebuilt->SetDiscretize(1);
        rebuilt->SetNumberOfValues(std::clamp(contourLevels, 2, 128));
    } else {
        rebuilt->SetDiscretize(0);
    }
    rebuilt->Build();

    for (auto& tf : linkedTransferFunctions) {
        if (tf == nullptr) {
            continue;
        }
        const int vecMode = tf->GetVectorMode();
        const int vecComp = tf->GetVectorComponent();
        tf->DeepCopy(rebuilt);
        tf->SetVectorMode(vecMode);
        tf->SetVectorComponent(vecComp);
        tf->Build();
        tf->Modified();
    }
}

void ScalarBarOverlayBundle::syncCustomOverlays(vtkRenderer* renderer,
                                                int viewportWidth,
                                                int viewportHeight,
                                                const LegendOptions& opts) {
    if (scalarBar == nullptr) {
        return;
    }
    int vw = std::max(1, viewportWidth);
    int vh = std::max(1, viewportHeight);
    if (renderer != nullptr) {
        const int* renSize = renderer->GetSize();
        if (renSize != nullptr && renSize[0] > 1 && renSize[1] > 1) {
            vw = renSize[0];
            vh = renSize[1];
        }
    }
    const double invW = 1.0 / static_cast<double>(vw);
    const double invH = 1.0 / static_cast<double>(vh);

    QRectF barRect;
    scalarBar->scalarBarPixelRect(renderer, &barRect);
    if (barRect.isEmpty()) {
        vtkCoordinate* posCoord = nullptr;
        vtkCoordinate* sizeCoord = nullptr;
        if (scalarBarWidget != nullptr && scalarBarWidget->GetScalarBarRepresentation() != nullptr) {
            auto* rep = scalarBarWidget->GetScalarBarRepresentation();
            posCoord = rep->GetPositionCoordinate();
            sizeCoord = rep->GetPosition2Coordinate();
        } else {
            posCoord = scalarBar->GetPositionCoordinate();
            sizeCoord = scalarBar->GetPosition2Coordinate();
        }
        if (posCoord != nullptr && sizeCoord != nullptr) {
            const double* position = posCoord->GetValue();
            const double* size = sizeCoord->GetValue();
            const double frameX = position[0] * vw;
            const double frameY = position[1] * vh;
            const double frameWidth = size[0] * vw;
            const double frameHeight = size[1] * vh;
            const double thickness = std::max(1, opts.colorBarThickness);
            if (vtkLegendOrientation(opts.orientation) == VTK_ORIENT_HORIZONTAL) {
                barRect = QRectF(frameX,
                                 frameY + std::max(0.0, frameHeight - thickness) * 0.5,
                                 frameWidth,
                                 std::min(thickness, frameHeight));
            } else {
                barRect = QRectF(frameX + std::max(0.0, frameWidth - thickness) * 0.5,
                                 frameY,
                                 std::min(thickness, frameWidth),
                                 frameHeight);
            }
        }
    }

    auto setTextNormalizedPos = [&](vtkTextActor* actor, double px, double py) {
        actor->GetPositionCoordinate()->SetCoordinateSystemToNormalizedViewport();
        actor->GetPositionCoordinate()->SetValue(px * invW, py * invH);
    };

    if (scalarBarTitle != nullptr) {
        const QString titleText = formattedLegendTitleText(opts);
        if (titleText.isEmpty() || barRect.isEmpty()) {
            scalarBarTitle->VisibilityOff();
        } else {
            const QByteArray titleUtf8 = titleText.toUtf8();
            scalarBarTitle->SetInput(titleUtf8.constData());
            scalarBarTitle->SetTextScaleModeToNone();
            setLegendTextPropertyFont(scalarBarTitle->GetTextProperty(), opts.titleFont);

            vtkTextProperty* property = scalarBarTitle->GetTextProperty();
            const bool verticalTitle = canonicalLegendTitleOrientation(opts.titleOrientation) == QStringLiteral("Vertical");
            const QString titlePosition = canonicalLegendTitlePosition(opts.titlePosition);
            const QString titleJustification = canonicalLegendJustification(opts.titleJustification);
            const int componentPadding = !opts.componentTitle.trimmed().isEmpty()
                    && legendComponentFormatUsesNewLine(opts.componentFormat)
                ? 10
                : 0;
            const int titlePadding = effectiveLegendTitlePaddingPixels(opts, scalarBar->GetLookupTable())
                + componentPadding;

            auto justifiedBarX = [&]() {
                if (titleJustification == QStringLiteral("Left")) return barRect.left();
                if (titleJustification == QStringLiteral("Right")) return barRect.right();
                return barRect.left() + barRect.width() * 0.5;
            };
            auto centeredVerticalTitleX = [&](double y, bool topSide) {
                QFontMetrics metrics(legendQtFont(opts.titleFont));
                const QStringList lines = titleText.split(QLatin1Char('\n'));
                const int lineCount = std::max(1, static_cast<int>(lines.size()));
                int textWidth = 0;
                for (const QString& line : lines) {
                    textWidth = std::max(textWidth, metrics.horizontalAdvance(line));
                }
                const double halfRotatedWidth = std::max(1, metrics.height() * lineCount) * 0.5;
                const double halfRotatedHeight = std::max(1, textWidth) * 0.5;
                double x = barRect.left() + barRect.width() * 0.5;
                if (titleJustification == QStringLiteral("Left")) {
                    x = barRect.left() + halfRotatedWidth;
                } else if (titleJustification == QStringLiteral("Right")) {
                    x = barRect.right() - halfRotatedWidth;
                }
                return QPointF(x, y + (topSide ? halfRotatedHeight : -halfRotatedHeight));
            };

            if (verticalTitle) {
                scalarBarTitle->SetOrientation(90.0f);
                property->SetJustificationToCentered();
                property->SetVerticalJustificationToCentered();
                const int titleSideFootprint = QFontMetrics(legendQtFont(opts.titleFont)).height();
                if (titlePosition == QStringLiteral("Right")) {
                    setTextNormalizedPos(scalarBarTitle,
                                         barRect.right() + titlePadding + titleSideFootprint * 0.5,
                                         barRect.top() + barRect.height() * 0.5);
                } else if (titlePosition == QStringLiteral("Top")) {
                    const QPointF position = centeredVerticalTitleX(barRect.top() + barRect.height() + titlePadding, true);
                    setTextNormalizedPos(scalarBarTitle, position.x(), position.y());
                } else if (titlePosition == QStringLiteral("Bottom")) {
                    const QPointF position = centeredVerticalTitleX(barRect.top() - titlePadding, false);
                    setTextNormalizedPos(scalarBarTitle, position.x(), position.y());
                } else {
                    setTextNormalizedPos(scalarBarTitle,
                                         barRect.left() - titlePadding - titleSideFootprint * 0.5,
                                         barRect.top() + barRect.height() * 0.5);
                }
            } else {
                scalarBarTitle->SetOrientation(0.0f);
                if (titlePosition == QStringLiteral("Right")) {
                    property->SetJustificationToLeft();
                    property->SetVerticalJustificationToCentered();
                    setTextNormalizedPos(scalarBarTitle,
                                         barRect.right() + titlePadding,
                                         barRect.top() + barRect.height() * 0.5);
                } else if (titlePosition == QStringLiteral("Bottom")) {
                    setLegendTitleJustification(property, opts.titleJustification);
                    property->SetVerticalJustificationToTop();
                    setTextNormalizedPos(scalarBarTitle, justifiedBarX(), barRect.top() - titlePadding);
                } else if (titlePosition == QStringLiteral("Left")) {
                    property->SetJustificationToRight();
                    property->SetVerticalJustificationToCentered();
                    setTextNormalizedPos(scalarBarTitle,
                                         barRect.left() - titlePadding,
                                         barRect.top() + barRect.height() * 0.5);
                } else {
                    setLegendTitleJustification(property, opts.titleJustification);
                    property->SetVerticalJustificationToBottom();
                    setTextNormalizedPos(scalarBarTitle, justifiedBarX(), barRect.top() + barRect.height() + titlePadding);
                }
            }
            scalarBarTitle->VisibilityOn();
        }
    }

    if (scalarBarTicks == nullptr || ticksPolyData == nullptr) {
        return;
    }
    const int tickCount = legendTotalTickLabelCount(opts);
    auto hideTickLabels = [&]() {
        for (vtkSmartPointer<vtkTextActor>& labelActor : scalarBarTickLabels) {
            if (labelActor != nullptr) {
                labelActor->VisibilityOff();
            }
        }
    };

    if (opts.drawTickLabels && tickCount > 0 && !barRect.isEmpty() && scalarBar->GetLookupTable() != nullptr) {
        while (scalarBarTickLabels.size() < tickCount) {
            vtkSmartPointer<vtkTextActor> labelActor = vtkSmartPointer<vtkTextActor>::New();
            labelActor->SetTextScaleModeToNone();
            labelActor->SetLayerNumber(2);
            labelActor->GetPositionCoordinate()->SetCoordinateSystemToNormalizedViewport();
            if (renderer != nullptr) {
                renderer->AddActor2D(labelActor);
                managedProps_.push_back(labelActor.GetPointer());
            }
            scalarBarTickLabels.push_back(labelActor);
        }
        for (int index = tickCount; index < scalarBarTickLabels.size(); ++index) {
            if (scalarBarTickLabels[index] != nullptr) {
                scalarBarTickLabels[index]->VisibilityOff();
            }
        }

        double range[2] = {0.0, 1.0};
        if (vtkScalarsToColors* lookupTable = scalarBar->GetLookupTable()) {
            double* lookupRange = lookupTable->GetRange();
            if (lookupRange != nullptr) {
                range[0] = lookupRange[0];
                range[1] = lookupRange[1];
            }
        }
        const QString labelFormat = opts.automaticLabelFormat
            ? QStringLiteral("%-#6.3g")
            : vtkLegendLabelFormat(opts.labelFormat, QStringLiteral("%-#6.3g"));
        const QString rangeFormat = opts.automaticLabelFormat
            ? QStringLiteral("%-#6.3g")
            : vtkLegendLabelFormat(opts.rangeLabelFormat, labelFormat);
        const bool horizontal = vtkLegendOrientation(opts.orientation) == VTK_ORIENT_HORIZONTAL;
        const bool precede = canonicalLegendTickAnnotationPosition(opts.tickAnnotationPosition).startsWith(QStringLiteral("Ticks left"));
        const double labelPadding = std::max(0, opts.tickLabelsPadding);

        for (int i = 0; i < tickCount; ++i) {
            vtkTextActor* labelActor = scalarBarTickLabels[i];
            if (labelActor == nullptr) {
                continue;
            }
            const double t = legendTickFractionForIndex(i, opts);
            const double value = range[0] + (range[1] - range[0]) * t;
            const bool isEndpoint = opts.addRangeLabels && (i == 0 || i == tickCount - 1);
            const QByteArray labelUtf8 = formattedLegendNumber(value, isEndpoint ? rangeFormat : labelFormat).toUtf8();
            labelActor->SetInput(labelUtf8.constData());
            labelActor->SetTextScaleModeToNone();
            setLegendTextPropertyFont(labelActor->GetTextProperty(), opts.textFont);
            labelActor->SetOrientation(0.0f);
            if (horizontal) {
                labelActor->GetTextProperty()->SetJustificationToCentered();
                if (precede) {
                    labelActor->GetTextProperty()->SetVerticalJustificationToTop();
                    setTextNormalizedPos(labelActor,
                                         barRect.left() + barRect.width() * t,
                                         barRect.top() - labelPadding);
                } else {
                    labelActor->GetTextProperty()->SetVerticalJustificationToBottom();
                    setTextNormalizedPos(labelActor,
                                         barRect.left() + barRect.width() * t,
                                         barRect.top() + barRect.height() + labelPadding);
                }
            } else {
                labelActor->GetTextProperty()->SetVerticalJustificationToCentered();
                if (precede) {
                    labelActor->GetTextProperty()->SetJustificationToRight();
                    setTextNormalizedPos(labelActor,
                                         barRect.left() - labelPadding,
                                         barRect.top() + barRect.height() * t);
                } else {
                    labelActor->GetTextProperty()->SetJustificationToLeft();
                    setTextNormalizedPos(labelActor,
                                         barRect.left() + barRect.width() + labelPadding,
                                         barRect.top() + barRect.height() * t);
                }
            }
            labelActor->VisibilityOn();
        }
    } else {
        hideTickLabels();
    }

    if (!opts.drawTickMarks || tickCount <= 0 || barRect.isEmpty()) {
        scalarBarTicks->VisibilityOff();
        scalarBar->setForegroundTickOverlay(nullptr, QColor(0, 0, 0), 0.0, false);
        return;
    }

    vtkNew<vtkPoints> points;
    vtkNew<vtkCellArray> lines;
    const bool horizontal = vtkLegendOrientation(opts.orientation) == VTK_ORIENT_HORIZONTAL;
    const bool precede = canonicalLegendTickAnnotationPosition(opts.tickAnnotationPosition).startsWith(QStringLiteral("Ticks left"));
    const QString tickDirection = canonicalLegendTickDirection(opts.tickDirection);
    const double tickLength = std::max(0, opts.tickLength);
    double outsideLength = tickLength;
    double insideLength = 0.0;
    if (tickDirection == QStringLiteral("Centered")) {
        outsideLength = tickLength * 0.5;
        insideLength = tickLength * 0.5;
    } else if (tickDirection == QStringLiteral("Inward")) {
        outsideLength = 0.0;
        insideLength = tickLength;
    }
    for (int i = 0; i < tickCount; ++i) {
        const double t = legendTickFractionForIndex(i, opts);
        double x1 = 0.0;
        double y1 = 0.0;
        double x2 = 0.0;
        double y2 = 0.0;
        if (horizontal) {
            const double x = barRect.left() + barRect.width() * t;
            const double edgeY = precede ? barRect.top() : barRect.top() + barRect.height();
            const double directionSign = precede ? -1.0 : 1.0;
            x1 = x;
            x2 = x;
            if (tickDirection == QStringLiteral("Through")) {
                y1 = barRect.top();
                y2 = barRect.top() + barRect.height();
            } else {
                y1 = edgeY - directionSign * insideLength;
                y2 = edgeY + directionSign * outsideLength;
            }
        } else {
            const double y = barRect.top() + barRect.height() * t;
            const double edgeX = precede ? barRect.left() : barRect.left() + barRect.width();
            const double directionSign = precede ? -1.0 : 1.0;
            y1 = y;
            y2 = y;
            if (tickDirection == QStringLiteral("Through")) {
                x1 = barRect.left();
                x2 = barRect.left() + barRect.width();
            } else {
                x1 = edgeX - directionSign * insideLength;
                x2 = edgeX + directionSign * outsideLength;
            }
        }
        const vtkIdType first = points->InsertNextPoint(x1 * invW, y1 * invH, 0.0);
        const vtkIdType second = points->InsertNextPoint(x2 * invW, y2 * invH, 0.0);
        vtkIdType ids[2] = {first, second};
        lines->InsertNextCell(2, ids);
    }

    ticksPolyData->SetPoints(points);
    ticksPolyData->SetLines(lines);
    ticksPolyData->Modified();
    const QColor color = opts.tickColor.isValid() ? opts.tickColor : QColor(0, 0, 0);
    scalarBarTicks->GetProperty()->SetColor(color.redF(), color.greenF(), color.blueF());
    scalarBarTicks->GetProperty()->SetOpacity(static_cast<double>(color.alpha()) / 255.0);
    scalarBarTicks->GetProperty()->SetDisplayLocationToForeground();
    scalarBarTicks->SetLayerNumber(10);
    scalarBarTicks->GetProperty()->SetLineWidth(1.75f);
    scalarBar->setForegroundTickOverlay(ticksPolyData, color, 1.75, true);
    scalarBarTicks->VisibilityOff();
}

void ScalarBarOverlayBundle::syncBackgroundAndOutline(int viewportWidth,
                                                      int viewportHeight,
                                                      const LegendOptions& opts) {
    if (scalarBar == nullptr) {
        return;
    }

    auto hideBackgroundAndOutline = [&]() {
        if (scalarBarBackground != nullptr) scalarBarBackground->VisibilityOff();
        if (scalarBarOutline != nullptr) scalarBarOutline->VisibilityOff();
    };

    const bool drawBackground = opts.drawBackground && scalarBarBackground != nullptr && backgroundPolyData != nullptr;
    const bool drawOutline = opts.drawScalarBarOutline && scalarBarOutline != nullptr && outlinePolyData != nullptr;
    if (!drawBackground && !drawOutline) {
        hideBackgroundAndOutline();
        return;
    }

    vtkCoordinate* positionCoordinate = nullptr;
    vtkCoordinate* sizeCoordinate = nullptr;
    if (scalarBarWidget != nullptr && scalarBarWidget->GetScalarBarRepresentation() != nullptr) {
        vtkScalarBarRepresentation* rep = scalarBarWidget->GetScalarBarRepresentation();
        positionCoordinate = rep->GetPositionCoordinate();
        sizeCoordinate = rep->GetPosition2Coordinate();
    } else {
        positionCoordinate = scalarBar->GetPositionCoordinate();
        sizeCoordinate = scalarBar->GetPosition2Coordinate();
    }
    if (positionCoordinate == nullptr || sizeCoordinate == nullptr) {
        hideBackgroundAndOutline();
        return;
    }

    const double* position = positionCoordinate->GetValue();
    const double* size = sizeCoordinate->GetValue();
    const int vw = std::max(1, viewportWidth);
    const int vh = std::max(1, viewportHeight);
    const double padX = static_cast<double>(std::max(0, opts.backgroundPadding)) / vw;
    const double padY = static_cast<double>(std::max(0, opts.backgroundPadding)) / vh;
    const double minX = std::clamp(std::min(position[0], position[0] + size[0]) - padX, -1.0, 2.0);
    const double maxX = std::clamp(std::max(position[0], position[0] + size[0]) + padX, -1.0, 2.0);
    const double minY = std::clamp(std::min(position[1], position[1] + size[1]) - padY, -1.0, 2.0);
    const double maxY = std::clamp(std::max(position[1], position[1] + size[1]) + padY, -1.0, 2.0);
    if (maxX <= minX || maxY <= minY) {
        hideBackgroundAndOutline();
        return;
    }

    auto updateRectanglePoints = [&](vtkPolyData* polyData) {
        vtkNew<vtkPoints> points;
        points->SetNumberOfPoints(4);
        points->SetPoint(0, minX, minY, 0.0);
        points->SetPoint(1, maxX, minY, 0.0);
        points->SetPoint(2, maxX, maxY, 0.0);
        points->SetPoint(3, minX, maxY, 0.0);
        polyData->SetPoints(points);
    };

    if (drawBackground) {
        updateRectanglePoints(backgroundPolyData);
        vtkNew<vtkCellArray> polys;
        vtkIdType ids[4] = {0, 1, 2, 3};
        polys->InsertNextCell(4, ids);
        backgroundPolyData->SetPolys(polys);
        backgroundPolyData->Modified();

        const QColor color = opts.backgroundColor.isValid() ? opts.backgroundColor : QColor(128, 128, 128);
        scalarBarBackground->GetProperty()->SetColor(color.redF(), color.greenF(), color.blueF());
        scalarBarBackground->GetProperty()->SetOpacity(color.alphaF());
        scalarBarBackground->VisibilityOn();
    } else if (scalarBarBackground != nullptr) {
        scalarBarBackground->VisibilityOff();
    }

    if (drawOutline) {
        updateRectanglePoints(outlinePolyData);
        vtkNew<vtkCellArray> lines;
        vtkIdType ids[5] = {0, 1, 2, 3, 0};
        lines->InsertNextCell(5, ids);
        outlinePolyData->SetLines(lines);
        outlinePolyData->Modified();

        const QColor color = opts.scalarBarOutlineColor.isValid() ? opts.scalarBarOutlineColor : QColor(255, 255, 255);
        scalarBarOutline->GetProperty()->SetColor(color.redF(), color.greenF(), color.blueF());
        scalarBarOutline->GetProperty()->SetOpacity(color.alphaF());
        scalarBarOutline->GetProperty()->SetLineWidth(static_cast<float>(std::max(0.0, opts.scalarBarOutlineThickness)));
        scalarBarOutline->VisibilityOn();
    } else if (scalarBarOutline != nullptr) {
        scalarBarOutline->VisibilityOff();
    }
}

void ScalarBarOverlayBundle::applyOptions(vtkRenderer* renderer,
                                          int viewportWidth,
                                          int viewportHeight,
                                          const LegendOptions& nextOptions) {
    options = nextOptions;
    if (!options.titleEdited || options.title.trimmed().isEmpty()) {
        if (!defaultTitle.trimmed().isEmpty()) {
            options.title = defaultTitle.trimmed();
            options.titleEdited = false;
        }
    }
    if (callbackState_) {
        callbackState_->viewportWidth = std::max(1, viewportWidth);
        callbackState_->viewportHeight = std::max(1, viewportHeight);
    }

    syncLinkedTransferFunctions(options);

    if (scalarBar == nullptr) {
        return;
    }

    vtkLookupTable* baseLut = baseLookupTable != nullptr
        ? baseLookupTable.GetPointer()
        : vtkLookupTable::SafeDownCast(scalarBar->GetLookupTable());
    if (baseLut != nullptr) {
        vtkSmartPointer<vtkLookupTable> legendLut = options.reverseLegend
            ? reversedLookupTable(baseLut)
            : baseLookupTable;
        scalarBar->SetLookupTable(legendLut != nullptr ? legendLut.GetPointer() : baseLut);
    }
    if (vtkLookupTable* lookupTable = vtkLookupTable::SafeDownCast(scalarBar->GetLookupTable())) {
        const QColor nanColor = options.nanColor.isValid() ? options.nanColor : QColor(128, 128, 128);
        lookupTable->SetNanColor(nanColor.redF(), nanColor.greenF(), nanColor.blueF(), nanColor.alphaF());
        const QColor belowColor = options.belowRangeColor.isValid() ? options.belowRangeColor : QColor(0, 0, 0);
        const QColor aboveColor = options.aboveRangeColor.isValid() ? options.aboveRangeColor : QColor(255, 255, 255);
        lookupTable->SetBelowRangeColor(belowColor.redF(), belowColor.greenF(), belowColor.blueF(), belowColor.alphaF());
        lookupTable->SetAboveRangeColor(aboveColor.redF(), aboveColor.greenF(), aboveColor.blueF(), aboveColor.alphaF());
        lookupTable->SetUseBelowRangeColor(options.addRangeAnnotations ? 1 : 0);
        lookupTable->SetUseAboveRangeColor(options.addRangeAnnotations ? 1 : 0);
        lookupTable->Build();
    }

    scalarBar->SetTitle("");
    scalarBar->SetComponentTitle("");
    scalarBar->SetOrientation(vtkLegendOrientation(options.orientation));
    scalarBar->SetUnconstrainedFontSize(true);

    setLegendTextPropertyFont(scalarBar->GetTitleTextProperty(), options.titleFont);
    setLegendTitleJustification(scalarBar->GetTitleTextProperty(), options.titleJustification);
    setLegendTextPropertyFont(scalarBar->GetLabelTextProperty(), options.textFont);
    setLegendTextPropertyFont(scalarBar->GetAnnotationTextProperty(), options.textFont);

    scalarBar->SetNumberOfLabels(0);
    const QString labelFormat = options.automaticLabelFormat
        ? QStringLiteral("%-#6.3g")
        : vtkLegendLabelFormat(options.labelFormat, QStringLiteral("%-#6.3g"));
    const QByteArray labelFormatUtf8 = labelFormat.toUtf8();
    scalarBar->SetLabelFormat(labelFormatUtf8.constData());
    scalarBar->SetDrawTickLabels(0);
    scalarBar->SetDrawAnnotations((options.drawAnnotations || options.drawNanAnnotation || options.addRangeAnnotations) ? 1 : 0);
    scalarBar->SetDrawNanAnnotation(options.drawNanAnnotation ? 1 : 0);
    scalarBar->SetAnnotationLeaderPadding(8.0);
    const QByteArray nanAnnotation = options.nanAnnotation.toUtf8();
    scalarBar->SetNanAnnotation(nanAnnotation.constData());
    scalarBar->SetTextPosition(
        canonicalLegendTickAnnotationPosition(options.tickAnnotationPosition).startsWith(QStringLiteral("Ticks left"))
            ? vtkScalarBarActor::PrecedeScalarBar
            : vtkScalarBarActor::SucceedScalarBar);

    scalarBar->SetDrawBackground(0);
    if (scalarBar->GetBackgroundProperty() != nullptr) {
        const QColor color = options.backgroundColor.isValid() ? options.backgroundColor : QColor(128, 128, 128);
        scalarBar->GetBackgroundProperty()->SetColor(color.redF(), color.greenF(), color.blueF());
        scalarBar->GetBackgroundProperty()->SetOpacity(color.alphaF());
    }
    scalarBar->SetTextPad(1);
    scalarBar->SetDrawFrame(0);
    if (scalarBar->GetFrameProperty() != nullptr) {
        const QColor color = options.scalarBarOutlineColor.isValid() ? options.scalarBarOutlineColor : QColor(255, 255, 255);
        scalarBar->GetFrameProperty()->SetColor(color.redF(), color.greenF(), color.blueF());
        scalarBar->GetFrameProperty()->SetOpacity(color.alphaF());
        scalarBar->GetFrameProperty()->SetLineWidth(static_cast<float>(std::max(0.0, options.scalarBarOutlineThickness)));
    }
    scalarBar->SetDrawBelowRangeSwatch(options.addRangeAnnotations);
    scalarBar->SetDrawAboveRangeSwatch(options.addRangeAnnotations);

    scalarBar->SetUseCustomLabels(false);
    scalarBar->SetCustomLabels(nullptr);

    const int orientation = vtkLegendOrientation(options.orientation);
    const double length = std::clamp(options.colorBarLength, 0.01, 1.0);
    const int vw = std::max(1, viewportWidth);
    const int vh = std::max(1, viewportHeight);

    const double barPixelThickness = std::max(1, options.colorBarThickness);
    const QFontMetrics labelMetrics(legendQtFont(options.textFont));
    scalarBar->SetVerticalTitleSeparation(0);
    const int labelSideFootprint = options.drawTickLabels
        ? estimateLegendAnnotationWidthPixels(options, scalarBar->GetLookupTable()) + std::max(0, options.tickLabelsPadding) + 8
        : 0;
    const int labelTopFootprint = options.drawTickLabels
        ? labelMetrics.height() + std::max(0, options.tickLabelsPadding) + 8
        : 0;
    const int frameWidthPixels = orientation == VTK_ORIENT_HORIZONTAL
        ? std::max(1, static_cast<int>(std::round(length * vw)))
        : std::clamp(static_cast<int>(std::round(barPixelThickness)) + labelSideFootprint,
                     48,
                     std::max(48, static_cast<int>(std::round(vw * 0.45))));
    const int frameHeightPixels = orientation == VTK_ORIENT_HORIZONTAL
        ? std::clamp(static_cast<int>(std::round(barPixelThickness)) + labelTopFootprint,
                     42,
                     std::max(42, static_cast<int>(std::round(vh * 0.35))))
        : std::max(1, static_cast<int>(std::round(length * vh)));
    const double sizeX = orientation == VTK_ORIENT_HORIZONTAL
        ? length
        : std::clamp(static_cast<double>(frameWidthPixels) / vw, 0.01, 0.98);
    const double sizeY = orientation == VTK_ORIENT_HORIZONTAL
        ? std::clamp(static_cast<double>(frameHeightPixels) / vh, 0.01, 0.98)
        : length;
    const double barRatio = orientation == VTK_ORIENT_HORIZONTAL
        ? barPixelThickness / std::max(1.0, sizeY * vh)
        : barPixelThickness / std::max(1.0, sizeX * vw);
    scalarBar->SetBarRatio(std::clamp(barRatio, 0.035, 0.45));
    baseMaxWidthPx_ = std::max(1, static_cast<int>(std::round(sizeX * vw)));
    baseMaxHeightPx_ = std::max(1, static_cast<int>(std::round(sizeY * vh)));
    baseOutlineThickness_ = std::max(0.0, options.scalarBarOutlineThickness);
    scalarBar->SetMaximumWidthInPixels(baseMaxWidthPx_);
    scalarBar->SetMaximumHeightInPixels(baseMaxHeightPx_);
    scalarBar->SetWidth(sizeX);
    scalarBar->SetHeight(sizeY);

    const double effectiveX = std::clamp(options.position[0], -10.0, 0.98 - sizeX);
    const double effectiveY = std::clamp(options.position[1], -10.0, 0.98 - sizeY);
    scalarBar->GetPositionCoordinate()->SetCoordinateSystemToNormalizedViewport();
    scalarBar->GetPositionCoordinate()->SetValue(effectiveX, effectiveY);
    scalarBar->GetPosition2Coordinate()->SetCoordinateSystemToNormalizedViewport();
    scalarBar->GetPosition2Coordinate()->SetValue(sizeX, sizeY);

    if (scalarBarWidget != nullptr) {
        if (vtkScalarBarRepresentation* rep = scalarBarWidget->GetScalarBarRepresentation()) {
            rep->SetAutoOrient(options.autoOrient);
            rep->SetOrientation(orientation);
            rep->SetWindowLocation(vtkLegendWindowLocation(options.windowLocation));
            rep->GetPositionCoordinate()->SetCoordinateSystemToNormalizedViewport();
            rep->GetPositionCoordinate()->SetValue(effectiveX, effectiveY);
            rep->GetPosition2Coordinate()->SetCoordinateSystemToNormalizedViewport();
            rep->GetPosition2Coordinate()->SetValue(sizeX, sizeY);
            rep->UpdateWindowLocation();
            syncFromRepresentation();
        }
    }

    scalarBar->Modified();
    syncCustomOverlays(renderer, vw, vh, options);
    syncBackgroundAndOutline(vw, vh, options);
}

bool ScalarBarOverlayBundle::containsNormalizedPoint(double normalizedX, double normalizedY) const {
    vtkCoordinate* position = nullptr;
    vtkCoordinate* position2 = nullptr;
    if (scalarBarWidget != nullptr && scalarBarWidget->GetScalarBarRepresentation() != nullptr) {
        vtkScalarBarRepresentation* rep = scalarBarWidget->GetScalarBarRepresentation();
        position = rep->GetPositionCoordinate();
        position2 = rep->GetPosition2Coordinate();
    } else if (scalarBar != nullptr) {
        position = scalarBar->GetPositionCoordinate();
        position2 = scalarBar->GetPosition2Coordinate();
    }
    if (position == nullptr || position2 == nullptr) {
        return false;
    }
    const double* origin = position->GetValue();
    const double* size = position2->GetValue();
    constexpr double kLegendPickPadding = 0.04;
    const double minX = std::min(origin[0], origin[0] + size[0]) - kLegendPickPadding;
    const double maxX = std::max(origin[0], origin[0] + size[0]) + kLegendPickPadding;
    const double minY = std::min(origin[1], origin[1] + size[1]) - kLegendPickPadding;
    const double maxY = std::max(origin[1], origin[1] + size[1]) + kLegendPickPadding;
    return normalizedX >= minX && normalizedX <= maxX && normalizedY >= minY && normalizedY <= maxY;
}

bool ScalarBarOverlayBundle::readAppliedPosition(double outPos[2]) const {
    if (outPos == nullptr) {
        return false;
    }
    vtkCoordinate* posCoord = nullptr;
    if (scalarBarWidget != nullptr && scalarBarWidget->GetScalarBarRepresentation() != nullptr) {
        posCoord = scalarBarWidget->GetScalarBarRepresentation()->GetPositionCoordinate();
    } else if (scalarBar != nullptr) {
        posCoord = scalarBar->GetPositionCoordinate();
    }
    if (posCoord == nullptr) {
        return false;
    }
    const double* pos = posCoord->GetValue();
    outPos[0] = pos[0];
    outPos[1] = pos[1];
    return true;
}

void ScalarBarOverlayBundle::setExportScaleFactor(int scale) {
    const int s = std::clamp(scale, 1, 8);
    if (scalarBar != nullptr) {
        scalarBar->SetMaximumWidthInPixels(std::max(1, baseMaxWidthPx_ * s));
        scalarBar->SetMaximumHeightInPixels(std::max(1, baseMaxHeightPx_ * s));
        scalarBar->GetTitleTextProperty()->SetFontSize(std::clamp(options.titleFont.size * s, 1, 400));
        scalarBar->GetLabelTextProperty()->SetFontSize(std::clamp(options.textFont.size * s, 1, 400));
        scalarBar->GetAnnotationTextProperty()->SetFontSize(std::clamp(options.textFont.size * s, 1, 400));
        if (options.drawTickMarks && ticksPolyData != nullptr) {
            const QColor tickCol = options.tickColor.isValid() ? options.tickColor : QColor(0, 0, 0);
            scalarBar->setForegroundTickOverlay(ticksPolyData, tickCol, 1.75 * static_cast<double>(s), true);
        }
        scalarBar->Modified();
    }
    if (scalarBarTitle != nullptr) {
        scalarBarTitle->GetTextProperty()->SetFontSize(std::clamp(options.titleFont.size * s, 1, 400));
        scalarBarTitle->Modified();
    }
    for (auto& labelActor : scalarBarTickLabels) {
        if (labelActor != nullptr) {
            labelActor->GetTextProperty()->SetFontSize(std::clamp(options.textFont.size * s, 1, 400));
            labelActor->Modified();
        }
    }
    if (scalarBarOutline != nullptr) {
        scalarBarOutline->GetProperty()->SetLineWidth(static_cast<float>(baseOutlineThickness_ * static_cast<double>(s)));
        scalarBarOutline->Modified();
    }
}

// ===========================================================================
// Full StreamCenter+ Edit Color Legend Properties Dialog
// ===========================================================================
bool showLegendPropertiesDialog(
    QWidget* parent,
    const LegendOptions& initialIn,
    const QString& defaultTitleIn,
    vtkScalarsToColors* lookupTable,
    const std::function<void(const LegendOptions&, double outAppliedPos[2])>& onLivePreview,
    LegendOptions* acceptedOut) {
    LegendOptions initialOptions = initialIn;
    const QString currentDefaultTitle = defaultTitleIn.trimmed().isEmpty()
        ? QStringLiteral("Colors")
        : defaultTitleIn.trimmed();
    if (!initialOptions.titleEdited || initialOptions.title.trimmed().isEmpty()) {
        initialOptions.title = currentDefaultTitle;
        initialOptions.titleEdited = false;
    }
    if (initialOptions.titlePadding < 0) {
        initialOptions.titlePadding = defaultLegendTitlePaddingPixels(initialOptions, lookupTable);
    }

    QPointer<LegendPropertiesDialog> dialogGuard = new LegendPropertiesDialog(parent);
    const auto dialogCleanup = qScopeGuard([&]() { delete dialogGuard.data(); });
    LegendPropertiesDialog& dialog = *dialogGuard;
    dialog.setObjectName(QStringLiteral("legend_properties_dialog"));
    dialog.setWindowTitle(QObject::tr("Edit Color Legend Properties"));
    constexpr int kLegendDialogWidth = 486;
    dialog.setMinimumWidth(kLegendDialogWidth);
    dialog.resize(kLegendDialogWidth, 760);

    const QFont dialogFont = dialog.font();
    const int controlHeight = legendCompactControlHeight(dialogFont);
    const int inputControlHeight = legendInputControlHeight(dialogFont);
    const int comboControlHeight = legendComboControlHeight(dialogFont);
    const int colorPickerControlHeight = legendColorPickerControlHeight(dialogFont);
    const int miniColorPickerWidth = legendMiniColorPickerWidth(inputControlHeight);
    const int rowHeight = legendRowHeight(dialogFont);
    const int fieldLabelBaseWidth = legendFieldLabelWidth(dialogFont);
    const int legendFontPx = legendFontPixelSize(dialogFont);

    const auto cssColor = [](QColor color) {
        return QStringLiteral("rgba(%1, %2, %3, %4)")
            .arg(color.red())
            .arg(color.green())
            .arg(color.blue())
            .arg(QString::number(color.alphaF(), 'f', 3));
    };
    QColor checkedBackground = dialog.palette().color(QPalette::Highlight);
    checkedBackground.setAlpha(42);
    QColor checkedHoverBackground = dialog.palette().color(QPalette::Highlight);
    checkedHoverBackground.setAlpha(58);
    QColor checkedBorder = dialog.palette().color(QPalette::Highlight);
    checkedBorder.setAlpha(150);

    dialog.setStyleSheet(QStringLiteral(
        "QDialog#legend_properties_dialog QLabel,"
        "QDialog#legend_properties_dialog QLineEdit,"
        "QDialog#legend_properties_dialog QComboBox,"
        "QDialog#legend_properties_dialog QSpinBox,"
        "QDialog#legend_properties_dialog QDoubleSpinBox,"
        "QDialog#legend_properties_dialog QCheckBox,"
        "QDialog#legend_properties_dialog QPushButton,"
        "QDialog#legend_properties_dialog QToolButton{font-size:%1px;}"
        "QDialog#legend_properties_dialog QLabel[visualizationFieldLabel=\"true\"]{padding:0px 6px 0px 2px;}"
        "QDialog#legend_properties_dialog QLineEdit,"
        "QDialog#legend_properties_dialog QSpinBox,"
        "QDialog#legend_properties_dialog QDoubleSpinBox{padding:0px 6px 0px 6px;min-height:%2px;max-height:%2px;}"
        "QDialog#legend_properties_dialog QComboBox{padding:0px 14px 0px 6px;min-height:%3px;max-height:%3px;}"
        "QDialog#legend_properties_dialog QPushButton#visualization_color_picker[visualizationColorPicker=\"true\"]{padding:0px 10px 0px 5px;min-height:%4px;max-height:%4px;}"
        "QDialog#legend_properties_dialog QPushButton#visualization_color_picker[visualizationMiniColorPicker=\"true\"]{padding:0px;margin:0px;min-width:%9px;min-height:%2px;max-width:%9px;max-height:%2px;}"
        "QDialog#legend_properties_dialog QCheckBox[visualizationCheckField=\"true\"]{padding:0px;margin:0px;}"
        "QDialog#legend_properties_dialog QToolButton#visualization_object_advanced_button{padding:0px;margin:0px;border:1px solid %7;border-radius:3px;background-color:transparent;border-image:none;min-width:%5px;min-height:%5px;max-width:%5px;max-height:%5px;}"
        "QDialog#legend_properties_dialog QToolButton#visualization_object_advanced_button:checked{background-color:%6;border:1px solid %7;border-image:none;}"
        "QDialog#legend_properties_dialog QToolButton#visualization_object_advanced_button:checked:hover,"
        "QDialog#legend_properties_dialog QToolButton#visualization_object_advanced_button:checked:pressed{background-color:%8;border:1px solid %7;border-image:none;}"
        "QDialog#legend_properties_dialog QToolButton[legendFontStyleButton=\"true\"]{padding:0px;margin:0px;min-width:%2px;min-height:%2px;max-width:%2px;max-height:%2px;}")
        .arg(QString::number(legendFontPx),
             QString::number(inputControlHeight),
             QString::number(comboControlHeight),
             QString::number(colorPickerControlHeight),
             QString::number(inputControlHeight),
             cssColor(checkedBackground),
             cssColor(checkedBorder),
             cssColor(checkedHoverBackground),
             QString::number(miniColorPickerWidth)));

    auto* rootLayout = new QVBoxLayout(&dialog);
    rootLayout->setContentsMargins(kLegendFormLeftMargin,
                                   kLegendFormTopMargin,
                                   kLegendFormRightMargin,
                                   8);
    rootLayout->setSpacing(0);

    auto* filterRow = new LegendConfigurationRowWidget(&dialog);
    filterRow->setProperty("visualizationConfigurationRow", true);
    filterRow->setFixedHeight(rowHeight);
    filterRow->setMinimumWidth(0);
    filterRow->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    auto* filterLayout = new QHBoxLayout(filterRow);
    filterLayout->setContentsMargins(0, kLegendFormRowVerticalPadding, 4, kLegendFormRowVerticalPadding);
    filterLayout->setSpacing(kLegendFormControlSpacing);

    auto* searchEdit = new QLineEdit(filterRow);
    searchEdit->setObjectName(QStringLiteral("visualization_object_filter_edit"));
    searchEdit->setFixedHeight(inputControlHeight);
    makeLegendWidthShrinkable(searchEdit);
    searchEdit->setPlaceholderText(QObject::tr("Search ... (use Esc to clear text)"));
    dialog.setSearchEdit(searchEdit);

    auto* advancedButton = new QToolButton(filterRow);
    advancedButton->setObjectName(QStringLiteral("visualization_object_advanced_button"));
    advancedButton->setCheckable(true);
    advancedButton->setToolTip(QObject::tr("Advanced options"));
    advancedButton->setIcon(makeLegendAdvancedOptionsIcon(dialog.palette().color(QPalette::ButtonText)));
    advancedButton->setFixedSize(inputControlHeight, inputControlHeight);
    advancedButton->setIconSize(QSize(16, 16));
    advancedButton->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    advancedButton->setToolButtonStyle(Qt::ToolButtonIconOnly);
    advancedButton->setAutoRaise(true);
    advancedButton->setCursor(Qt::PointingHandCursor);
    advancedButton->setFocusPolicy(Qt::NoFocus);

    filterLayout->addWidget(searchEdit, 1);
    filterLayout->addWidget(advancedButton, 0, Qt::AlignRight | Qt::AlignVCenter);
    rootLayout->addWidget(filterRow);

    auto* filterBottomPad = new QWidget(&dialog);
    filterBottomPad->setFixedHeight(2);
    filterBottomPad->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    filterBottomPad->setAutoFillBackground(true);
    QPalette filterBottomPalette = filterBottomPad->palette();
    filterBottomPalette.setColor(QPalette::Window, dialog.palette().color(QPalette::Window));
    filterBottomPad->setPalette(filterBottomPalette);
    rootLayout->addWidget(filterBottomPad);

    auto* scrollArea = new QScrollArea(&dialog);
    scrollArea->setWidgetResizable(true);
    scrollArea->setFrameShape(QFrame::NoFrame);
    auto* content = new QWidget(scrollArea);
    content->setObjectName(QStringLiteral("configuration_page"));
    content->setProperty("visualizationConfigurationPage", true);
    content->setMinimumWidth(0);
    content->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    auto* contentLayout = new QVBoxLayout(content);
    contentLayout->setContentsMargins(0, 0, 0, 0);
    contentLayout->setSpacing(kLegendFormRowSpacing);
    scrollArea->setWidget(content);
    rootLayout->addWidget(scrollArea, 1);

    struct FilterItem {
        QWidget* widget = nullptr;
        QString searchText;
        bool advancedOnly = false;
        std::function<bool()> dependency;
    };
    QVector<FilterItem> filterItems;

    auto addFilterItem = [&](QWidget* widget,
                             const QString& searchText,
                             bool advancedOnly = false,
                             std::function<bool()> dependency = {}) {
        filterItems.push_back({widget, searchText, advancedOnly, std::move(dependency)});
    };

    auto makeSection = [&](const QString& title, bool advancedOnly = false) {
        auto* section = new QWidget(content);
        section->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
        auto* sectionLayout = new QVBoxLayout(section);
        sectionLayout->setContentsMargins(0, 0, 0, 1);
        sectionLayout->setSpacing(1);
        auto* label = new QLabel(title, section);
        QFont sectionFont = label->font();
        sectionFont.setBold(false);
        sectionFont.setItalic(true);
        label->setFont(sectionFont);
        label->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
        QColor sectionTextColor = label->palette().color(QPalette::WindowText);
        sectionTextColor.setAlphaF(0.80);
        label->setStyleSheet(QStringLiteral("QLabel{color:%1;}").arg(cssColor(sectionTextColor)));
        const int sectionLabelHeight = std::max(label->fontMetrics().height() + 1, legendFontPx + 3) + 1;
        section->setFixedHeight(sectionLabelHeight + 3);
        label->setFixedHeight(sectionLabelHeight);
        label->setContentsMargins(0, 2, 0, 0);
        auto* line = new QFrame(section);
        line->setFrameShape(QFrame::HLine);
        line->setFrameShadow(QFrame::Plain);
        line->setFixedHeight(1);
        line->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
        line->setStyleSheet(QStringLiteral("QFrame{color:rgba(128,128,128,0.30);}"));
        sectionLayout->addWidget(label);
        sectionLayout->addWidget(line);
        contentLayout->addWidget(section);
        addFilterItem(section, title, advancedOnly);
        return section;
    };

    auto makeRowWidget = [&](const QString& labelText,
                             const QString& searchText,
                             bool advancedOnly = false,
                             std::function<bool()> dependency = {}) {
        auto* row = new LegendConfigurationRowWidget(content);
        row->setProperty("visualizationConfigurationRow", true);
        row->setMinimumWidth(0);
        row->setFixedHeight(rowHeight);
        row->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
        auto* rowLayout = new QHBoxLayout(row);
        rowLayout->setContentsMargins(0, kLegendFormRowVerticalPadding, 4, kLegendFormRowVerticalPadding);
        rowLayout->setSpacing(kLegendFormControlSpacing);
        if (!labelText.isEmpty()) {
            auto* label = new QLabel(labelText, row);
            label->setProperty("visualizationFieldLabel", true);
            label->setProperty("visualizationFieldLabelBaseWidth", fieldLabelBaseWidth);
            label->setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
            label->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
            label->setFixedHeight(controlHeight);
            label->setToolTip(labelText);
            rowLayout->addWidget(label, 0, Qt::AlignVCenter);
            updateLegendFieldLabelWidthForRow(row);
        }
        contentLayout->addWidget(row);
        addFilterItem(row, labelText + QLatin1Char(' ') + searchText, advancedOnly, std::move(dependency));
        return rowLayout;
    };

    auto makeCompactControlGroup = [](QHBoxLayout* rowLayout) {
        auto* groupWidget = new QWidget(rowLayout->parentWidget());
        groupWidget->setMinimumWidth(0);
        groupWidget->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
        auto* groupLayout = new QHBoxLayout(groupWidget);
        groupLayout->setContentsMargins(0, 0, 0, 0);
        groupLayout->setSpacing(kLegendFormCompactControlSpacing);
        rowLayout->addWidget(groupWidget, 1);
        return groupLayout;
    };

    auto configureControl = [&](QWidget* widget, int height = -1) {
        if (widget == nullptr) return;
        widget->setMinimumWidth(0);
        widget->setFixedHeight(height > 0 ? height : controlHeight);
        widget->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
        makeLegendWidthShrinkable(widget);
    };

    auto makeLineEdit = [&](const QString& text) {
        auto* edit = new QLineEdit(text, content);
        configureControl(edit, inputControlHeight);
        return edit;
    };

    auto makeSpin = [&](double minValue, double maxValue, double value, double step, int decimals) {
        auto* spin = new QDoubleSpinBox(content);
        spin->setRange(minValue, maxValue);
        spin->setSingleStep(step);
        spin->setDecimals(decimals);
        spin->setButtonSymbols(QAbstractSpinBox::NoButtons);
        spin->setKeyboardTracking(false);
        spin->setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
        configureControl(spin, inputControlHeight);
        spin->setValue(value);
        return spin;
    };

    auto makeColorButton = [&](const QColor& color, const QString& title) {
        auto* button = new QPushButton(content);
        button->setObjectName(QStringLiteral("visualization_color_picker"));
        button->setProperty("visualizationColorPicker", true);
        button->setProperty("visualizationColorLabel", title);
        button->setAutoDefault(false);
        button->setMinimumWidth(0);
        button->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
        button->setFixedHeight(colorPickerControlHeight);
        makeLegendWidthShrinkable(button);
        button->setToolTip(title);
        setLegendColorButton(button, color);
        const QPointer<QPushButton> buttonGuard(button);
        QObject::connect(button, &QPushButton::clicked, &dialog, [buttonGuard, dialogGuard, title]() {
            if (!buttonGuard || !dialogGuard) return;
            const QColor chosen = chooseLegendColor(legendButtonColor(buttonGuard), dialogGuard, title);
            if (buttonGuard && dialogGuard && chosen.isValid()) {
                setLegendColorButton(buttonGuard, chosen);
            }
        });
        return button;
    };

    auto makeMiniColorButton = [&](const QColor& color, const QString& title) {
        auto* button = new LegendMiniColorButton(content);
        button->setObjectName(QStringLiteral("visualization_color_picker"));
        button->setProperty("visualizationColorPicker", true);
        button->setProperty("visualizationMiniColorPicker", true);
        button->setAutoDefault(false);
        button->setFixedSize(miniColorPickerWidth, inputControlHeight);
        button->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
        button->setToolTip(title);
        setLegendColorButton(button, color);
        const QPointer<QPushButton> buttonGuard(button);
        QObject::connect(button, &QPushButton::clicked, &dialog, [buttonGuard, dialogGuard, title]() {
            if (!buttonGuard || !dialogGuard) return;
            const QColor chosen = chooseLegendColor(legendButtonColor(buttonGuard), dialogGuard, title);
            if (buttonGuard && dialogGuard && chosen.isValid()) {
                setLegendColorButton(buttonGuard, chosen);
            }
        });
        return button;
    };

    auto makeCombo = [&](const QStringList& items, const QString& value) {
        auto* combo = new QComboBox(content);
        combo->addItems(items);
        const int index = combo->findText(value);
        combo->setCurrentIndex(index >= 0 ? index : 0);
        combo->setMinimumContentsLength(0);
        combo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        combo->setProperty("visualizationComboBox", true);
        configureControl(combo, comboControlHeight);
        return combo;
    };

    auto makeCheckRow = [&](const QString& labelText,
                            bool checked,
                            bool advancedOnly = false,
                            std::function<bool()> dependency = {}) {
        auto* check = new LegendCheckBox(labelText, content);
        check->setChecked(checked);
        check->setProperty("visualizationCheckField", true);
        check->setSizePolicy(QSizePolicy::Minimum, QSizePolicy::Fixed);
        check->setMinimumWidth(check->sizeHint().width());
        check->setFixedHeight(controlHeight);
        auto* rowLayout = makeRowWidget(QString(), labelText, advancedOnly, std::move(dependency));
        const QMargins margins = rowLayout->contentsMargins();
        rowLayout->setContentsMargins(kLegendCheckRowLeftPadding, margins.top(), margins.right(), margins.bottom());
        rowLayout->addWidget(check, 1, Qt::AlignVCenter);
        return check;
    };

    struct FontControls {
        QComboBox* family = nullptr;
        QSpinBox* size = nullptr;
        QPushButton* color = nullptr;
        QDoubleSpinBox* opacity = nullptr;
        QToolButton* bold = nullptr;
        QToolButton* italic = nullptr;
        QToolButton* shadow = nullptr;
    };

    auto makeStyleButton = [&](const QString& text, const QString& toolTip, bool checked) {
        auto* button = new QToolButton(content);
        button->setText(text);
        button->setToolTip(toolTip);
        button->setCheckable(true);
        button->setChecked(checked);
        button->setProperty("legendFontStyleButton", true);
        button->setToolButtonStyle(Qt::ToolButtonTextOnly);
        button->setFixedSize(inputControlHeight, inputControlHeight);
        button->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
        if (text == QStringLiteral("B")) {
            QFont f = button->font();
            f.setBold(true);
            button->setFont(f);
        } else if (text == QStringLiteral("I")) {
            QFont f = button->font();
            f.setItalic(true);
            button->setFont(f);
        }
        return button;
    };

    QVector<QComboBox*> fontFamilyCombos;
    auto populateFontFamilyCombo = [&](QComboBox* combo, const QString& selectedFamily) {
        if (combo == nullptr) return;
        const QSignalBlocker blocker(combo);
        combo->clear();
        for (const QString& family : legendAvailableFontFamilies()) {
            combo->addItem(family);
            const int itemIndex = combo->count() - 1;
            combo->setItemData(itemIndex, QFont(legendQtFontFamilyName(family)), Qt::FontRole);
        }
        combo->insertSeparator(combo->count());
        combo->addItem(QObject::tr(kLegendImportFontLabel));

        const QString canonical = canonicalLegendFontFamily(selectedFamily);
        const int index = combo->findText(canonical);
        combo->setCurrentIndex(index >= 0 ? index : combo->findText(QStringLiteral("Arial")));
        const QString currentFamily = combo->currentText();
        combo->setFont(QFont(legendQtFontFamilyName(currentFamily)));
        combo->setProperty("legendPreviousFontFamily", currentFamily);
    };
    auto refreshFontFamilyCombos = [&](QComboBox* importingCombo, const QString& importedFamily) {
        for (QComboBox* combo : std::as_const(fontFamilyCombos)) {
            const QString previous = combo != nullptr
                ? combo->property("legendPreviousFontFamily").toString()
                : QString();
            populateFontFamilyCombo(combo, combo == importingCombo ? importedFamily : previous);
        }
    };

    auto makeFontControls = [&](const LegendFontOptions& font, const QString& labelText, const QString& searchText) {
        FontControls controls;
        auto* rowLayout = makeRowWidget(labelText, searchText);
        auto* controlLayout = makeCompactControlGroup(rowLayout);
        controlLayout->setContentsMargins(0, 0, kLegendFontRowRightPadding, 0);
        controls.family = new QComboBox(content);
        controls.family->setMinimumContentsLength(0);
        controls.family->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        controls.family->setProperty("visualizationComboBox", true);
        configureControl(controls.family, comboControlHeight);
        fontFamilyCombos.push_back(controls.family);
        populateFontFamilyCombo(controls.family, canonicalLegendFontFamily(font.family));
        QObject::connect(controls.family, &QComboBox::currentTextChanged, &dialog, [&, combo = controls.family](const QString& text) {
            if (text == QObject::tr(kLegendImportFontLabel)) {
                const QString previousFamily = combo->property("legendPreviousFontFamily").toString();
                const QString fontDir = legendProjectFontDirectory();
                const QString startDirectory = !fontDir.isEmpty() && QDir(fontDir).exists()
                    ? fontDir
                    : QStandardPaths::writableLocation(QStandardPaths::FontsLocation);
                const QString fontPath = QFileDialog::getOpenFileName(
                    &dialog,
                    QObject::tr("Import Font File"),
                    startDirectory,
                    QObject::tr("Font files (*.ttf *.otf *.ttc *.otc);;All files (*.*)"));
                QString importedFamily;
                if (!fontPath.isEmpty() && importLegendFontFile(fontPath, &dialog, &importedFamily)) {
                    refreshFontFamilyCombos(combo, importedFamily);
                } else {
                    populateFontFamilyCombo(combo, previousFamily);
                }
                return;
            }
            combo->setFont(QFont(legendQtFontFamilyName(text)));
            combo->setProperty("legendPreviousFontFamily", text);
        });
        controls.size = new QSpinBox(content);
        controls.size->setRange(1, 200);
        controls.size->setValue(std::clamp(font.size, 1, 200));
        controls.size->setButtonSymbols(QAbstractSpinBox::UpDownArrows);
        controls.size->setKeyboardTracking(false);
        configureControl(controls.size, inputControlHeight);
        controls.color = makeMiniColorButton(font.color, QObject::tr("Color"));
        controls.opacity = makeSpin(0.0, 1.0, std::clamp(font.opacity, 0.0, 1.0), 0.05, 2);
        controls.bold = makeStyleButton(QStringLiteral("B"), QObject::tr("Bold"), font.bold);
        controls.italic = makeStyleButton(QStringLiteral("I"), QObject::tr("Italic"), font.italic);
        controls.shadow = makeStyleButton(QStringLiteral("S"), QObject::tr("Shadow"), font.shadow);
        controlLayout->addWidget(controls.family, 1, Qt::AlignVCenter);
        controlLayout->addWidget(controls.size, 1, Qt::AlignVCenter);
        controlLayout->addWidget(controls.color, 0, Qt::AlignVCenter);
        controlLayout->addWidget(controls.opacity, 0, Qt::AlignVCenter);
        controlLayout->addWidget(controls.bold, 0, Qt::AlignVCenter);
        controlLayout->addWidget(controls.italic, 0, Qt::AlignVCenter);
        controlLayout->addWidget(controls.shadow, 0, Qt::AlignVCenter);
        return controls;
    };

    auto readFont = [&](const FontControls& controls) {
        LegendFontOptions font;
        const QString selectedFamily = controls.family->currentText();
        font.family = selectedFamily == QObject::tr(kLegendImportFontLabel)
            ? controls.family->property("legendPreviousFontFamily").toString()
            : selectedFamily;
        font.size = controls.size->value();
        font.color = legendButtonColor(controls.color);
        font.opacity = controls.opacity->value();
        font.bold = controls.bold->isChecked();
        font.italic = controls.italic->isChecked();
        font.shadow = controls.shadow->isChecked();
        return font;
    };

    auto writeFont = [&](const FontControls& controls, const LegendFontOptions& font) {
        populateFontFamilyCombo(controls.family, canonicalLegendFontFamily(font.family));
        controls.size->setValue(std::clamp(font.size, 1, 200));
        setLegendColorButton(controls.color, font.color);
        controls.opacity->setValue(std::clamp(font.opacity, 0.0, 1.0));
        controls.bold->setChecked(font.bold);
        controls.italic->setChecked(font.italic);
        controls.shadow->setChecked(font.shadow);
    };

    // Section 1: Legend layout
    makeSection(QObject::tr("Legend layout"));
    auto* autoOrientCheck = makeCheckRow(QObject::tr("Auto orient"), initialOptions.autoOrient);
    auto* orientationCombo = makeCombo({QStringLiteral("Vertical"), QStringLiteral("Horizontal")},
                                       canonicalLegendOrientation(initialOptions.orientation));
    makeRowWidget(QObject::tr("Orientation"), QObject::tr("Orientation"), false, [autoOrientCheck]() {
        return !autoOrientCheck->isChecked();
    })->addWidget(orientationCombo, 1);
    auto* locationCombo = makeCombo({QStringLiteral("Any location"),
                                     QStringLiteral("Lower left"),
                                     QStringLiteral("Lower right"),
                                     QStringLiteral("Lower center"),
                                     QStringLiteral("Upper left"),
                                     QStringLiteral("Upper right"),
                                     QStringLiteral("Upper center")},
                                    legendWindowLocationDisplay(initialOptions.windowLocation));
    makeRowWidget(QObject::tr("Legend location"), QObject::tr("Legend location Window location"))->addWidget(locationCombo, 1);
    auto* positionRow = makeRowWidget(QObject::tr("Position"), QObject::tr("Position"));
    auto* positionXSpin = makeSpin(-10.0, 10.0, initialOptions.position[0], 0.01, 6);
    auto* positionYSpin = makeSpin(-10.0, 10.0, initialOptions.position[1], 0.01, 6);
    auto* positionControls = makeCompactControlGroup(positionRow);
    positionControls->addWidget(positionXSpin, 1, Qt::AlignVCenter);
    positionControls->addWidget(positionYSpin, 1, Qt::AlignVCenter);

    // Section 2: Title
    makeSection(QObject::tr("Title"));
    auto* titleEdit = makeLineEdit(initialOptions.title);
    makeRowWidget(QObject::tr("Title content"), QObject::tr("Title content"))->addWidget(titleEdit, 1);
    auto* componentTitleEdit = makeLineEdit(initialOptions.componentTitle);
    makeRowWidget(QObject::tr("Component title"), QObject::tr("Component title"))->addWidget(componentTitleEdit, 1);
    auto* componentFormatCombo = makeCombo(legendComponentFormatItems(),
                                           canonicalLegendComponentFormat(initialOptions.componentFormat));
    makeRowWidget(QObject::tr("Component format"),
                  QObject::tr("Component format"),
                  true,
                  [componentTitleEdit]() { return !componentTitleEdit->text().trimmed().isEmpty(); })
        ->addWidget(componentFormatCombo, 1);
    auto* justificationCombo = makeCombo({QStringLiteral("Centered"), QStringLiteral("Left"), QStringLiteral("Right")},
                                         canonicalLegendJustification(initialOptions.titleJustification));
    makeRowWidget(QObject::tr("Title justification"), QObject::tr("Title justification"))->addWidget(justificationCombo, 1);
    auto* titleOrientationCombo = makeCombo({QStringLiteral("Vertical"), QStringLiteral("Horizontal")},
                                            canonicalLegendTitleOrientation(initialOptions.titleOrientation));
    makeRowWidget(QObject::tr("Title orientation"), QObject::tr("Title orientation"))->addWidget(titleOrientationCombo, 1);
    auto* titlePositionCombo = makeCombo(legendTitlePositionItems(),
                                         canonicalLegendTitlePosition(initialOptions.titlePosition));
    makeRowWidget(QObject::tr("Title position"), QObject::tr("Title position"), true)->addWidget(titlePositionCombo, 1);
    auto* titlePaddingSpin = makeSpin(0.0, 512.0, initialOptions.titlePadding, 1.0, 0);
    makeRowWidget(QObject::tr("Title padding"), QObject::tr("Title padding"), true)->addWidget(titlePaddingSpin, 1);
    FontControls titleFontControls = makeFontControls(initialOptions.titleFont, QObject::tr("Title fonts"), QObject::tr("Title font"));

    // Section 3: Colorbar
    makeSection(QObject::tr("Colorbar"));
    auto* thicknessSpin = makeSpin(1.0, 512.0, initialOptions.colorBarThickness, 1.0, 0);
    makeRowWidget(QObject::tr("Colorbar thickness"), QObject::tr("Colorbar thickness"))->addWidget(thicknessSpin, 1);
    auto* lengthSpin = makeSpin(0.01, 1.0, initialOptions.colorBarLength, 0.01, 3);
    makeRowWidget(QObject::tr("Colorbar length"), QObject::tr("Colorbar length"))->addWidget(lengthSpin, 1);
    auto* addRangeAnnotationsCheck = makeCheckRow(QObject::tr("Draw range annotations"), initialOptions.addRangeAnnotations, true);
    auto* rangeColorRow = makeRowWidget(QString(), QObject::tr("Below color Above color"), true, [addRangeAnnotationsCheck]() {
        return addRangeAnnotationsCheck->isChecked();
    });
    auto* rangeColorControls = makeCompactControlGroup(rangeColorRow);
    auto* belowRangeColorButton = makeColorButton(initialOptions.belowRangeColor, QObject::tr("Below color"));
    auto* aboveRangeColorButton = makeColorButton(initialOptions.aboveRangeColor, QObject::tr("Above color"));
    rangeColorControls->addWidget(belowRangeColorButton, 1, Qt::AlignVCenter);
    rangeColorControls->addWidget(aboveRangeColorButton, 1, Qt::AlignVCenter);
    auto* drawNanAnnotationCheck = makeCheckRow(QObject::tr("Draw NaN annotations"), initialOptions.drawNanAnnotation, true);
    auto* nanAnnotationEdit = makeLineEdit(initialOptions.nanAnnotation);
    makeRowWidget(QObject::tr("NaN annotation"), QObject::tr("NaN annotation"), true, [drawNanAnnotationCheck]() {
        return drawNanAnnotationCheck->isChecked();
    })->addWidget(nanAnnotationEdit, 1);
    auto* nanColorButton = makeColorButton(initialOptions.nanColor, QObject::tr("NaN color"));
    makeRowWidget(QString(), QObject::tr("NaN color"), true, [drawNanAnnotationCheck]() {
        return drawNanAnnotationCheck->isChecked();
    })->addWidget(nanColorButton, 1);
    auto* reverseLegendCheck = makeCheckRow(QObject::tr("Reverse colorbar"), initialOptions.reverseLegend, true);

    // Section 4: Ticks and labels
    makeSection(QObject::tr("Ticks and labels"));
    auto* drawTickMarksCheck = makeCheckRow(QObject::tr("Draw ticks"), initialOptions.drawTickMarks);
    auto* drawTickLabelsCheck = makeCheckRow(QObject::tr("Draw tick labels"), initialOptions.drawTickLabels);
    auto* labelCountSpin = makeSpin(0.0, 64.0, initialOptions.labelCount, 1.0, 0);
    labelCountSpin->setButtonSymbols(QAbstractSpinBox::UpDownArrows);
    makeRowWidget(QObject::tr("Tick label number"), QObject::tr("Tick label number Number of tick labels"))->addWidget(labelCountSpin, 1);
    auto* tickFormatRow = makeRowWidget(QObject::tr("Tick format"),
                                        QObject::tr("Tick format Tick direction Tick color Tick length"),
                                        false,
                                        [drawTickMarksCheck]() { return drawTickMarksCheck->isChecked(); });
    auto* tickFormatControls = makeCompactControlGroup(tickFormatRow);
    auto* tickDirectionCombo = makeCombo({QStringLiteral("Outward"),
                                          QStringLiteral("Centered"),
                                          QStringLiteral("Inward"),
                                          QStringLiteral("Through")},
                                         canonicalLegendTickDirection(initialOptions.tickDirection));
    auto* tickColorButton = makeMiniColorButton(initialOptions.tickColor, QObject::tr("Tick color"));
    auto* tickLengthSpin = makeSpin(0.0, 128.0, std::max(0, initialOptions.tickLength), 1.0, 0);
    tickLengthSpin->setButtonSymbols(QAbstractSpinBox::UpDownArrows);
    tickFormatControls->addWidget(tickDirectionCombo, 1, Qt::AlignVCenter);
    tickFormatControls->addWidget(tickLengthSpin, 1, Qt::AlignVCenter);
    tickFormatControls->addWidget(tickColorButton, 0, Qt::AlignRight | Qt::AlignVCenter);
    auto* tickLabelsPaddingSpin = makeSpin(0.0, 64.0, initialOptions.tickLabelsPadding, 1.0, 0);
    makeRowWidget(QObject::tr("Labels padding"), QObject::tr("Labels padding Tick labels padding"), true, [drawTickLabelsCheck]() {
        return drawTickLabelsCheck->isChecked();
    })->addWidget(tickLabelsPaddingSpin, 1);
    auto* autoLabelFormatCheck = makeCheckRow(QObject::tr("Automatic label format"), initialOptions.automaticLabelFormat, true, [drawTickLabelsCheck]() {
        return drawTickLabelsCheck->isChecked();
    });
    auto* addRangeLabelsCheck = makeCheckRow(QObject::tr("Add range labels"), initialOptions.addRangeLabels, true, [drawTickMarksCheck, drawTickLabelsCheck]() {
        return drawTickMarksCheck->isChecked() || drawTickLabelsCheck->isChecked();
    });
    auto* labelFormatEdit = makeLineEdit(initialOptions.labelFormat);
    makeRowWidget(QObject::tr("Label format"), QObject::tr("Label format"), true, [drawTickLabelsCheck, autoLabelFormatCheck]() {
        return drawTickLabelsCheck->isChecked() && !autoLabelFormatCheck->isChecked();
    })->addWidget(labelFormatEdit, 1);
    auto* rangeLabelFormatEdit = makeLineEdit(initialOptions.rangeLabelFormat);
    makeRowWidget(QObject::tr("Range label format"), QObject::tr("Range label format"), true, [drawTickMarksCheck, addRangeLabelsCheck, autoLabelFormatCheck]() {
        return drawTickMarksCheck->isChecked() && addRangeLabelsCheck->isChecked() && !autoLabelFormatCheck->isChecked();
    })->addWidget(rangeLabelFormatEdit, 1);
    auto* tickPositionCombo = makeCombo(legendTickPositionItems(initialOptions.orientation),
                                        legendTickPositionDisplay(initialOptions.tickAnnotationPosition,
                                                                  initialOptions.orientation));
    makeRowWidget(QObject::tr("Tick position"), QObject::tr("Tick position Tick and annotation positions"))->addWidget(tickPositionCombo, 1);
    FontControls textFontControls = makeFontControls(initialOptions.textFont, QObject::tr("Label fonts"), QObject::tr("Label font Text annotation font"));

    // Section 5: Background and outline
    makeSection(QObject::tr("Background and outline"), true);
    auto* drawBackgroundCheck = makeCheckRow(QObject::tr("Draw background"), initialOptions.drawBackground, true);
    auto* backgroundColorButton = makeColorButton(initialOptions.backgroundColor, QObject::tr("Background color"));
    makeRowWidget(QString(), QObject::tr("Background color"), true, [drawBackgroundCheck]() {
        return drawBackgroundCheck->isChecked();
    })->addWidget(backgroundColorButton, 1);
    auto* drawOutlineCheck = makeCheckRow(QObject::tr("Draw outline"), initialOptions.drawScalarBarOutline, true);
    auto* backgroundPaddingSpin = makeSpin(0.0, 64.0, initialOptions.backgroundPadding, 1.0, 0);
    makeRowWidget(QObject::tr("Background padding"), QObject::tr("Background padding"), true, [drawBackgroundCheck, drawOutlineCheck]() {
        return drawBackgroundCheck->isChecked() || drawOutlineCheck->isChecked();
    })->addWidget(backgroundPaddingSpin, 1);
    auto* outlineColorButton = makeColorButton(initialOptions.scalarBarOutlineColor, QObject::tr("Outline color"));
    makeRowWidget(QString(), QObject::tr("Outline color"), true, [drawOutlineCheck]() {
        return drawOutlineCheck->isChecked();
    })->addWidget(outlineColorButton, 1);
    auto* outlineThicknessSpin = makeSpin(0.0, 64.0, initialOptions.scalarBarOutlineThickness, 0.5, 1);
    makeRowWidget(QObject::tr("Outline thickness"), QObject::tr("Outline thickness"), true, [drawOutlineCheck]() {
        return drawOutlineCheck->isChecked();
    })->addWidget(outlineThicknessSpin, 1);
    contentLayout->addStretch(1);

    const LegendOptions originalOptions = initialOptions;
    LegendOptions dialogOptions = initialOptions;
    bool controlsUpdating = false;

    auto populateTickPositionCombo = [&](const QString& storedPosition, const QString& orientation) {
        const QSignalBlocker blocker(tickPositionCombo);
        tickPositionCombo->clear();
        tickPositionCombo->addItems(legendTickPositionItems(orientation));
        tickPositionCombo->setCurrentText(legendTickPositionDisplay(storedPosition, orientation));
    };

    auto writeOptionsToControls = [&](const LegendOptions& options) {
        controlsUpdating = true;
        dialogOptions = options;
        autoOrientCheck->setChecked(options.autoOrient);
        orientationCombo->setCurrentText(canonicalLegendOrientation(options.orientation));
        locationCombo->setCurrentText(legendWindowLocationDisplay(options.windowLocation));
        positionXSpin->setValue(options.position[0]);
        positionYSpin->setValue(options.position[1]);
        titleEdit->setText(options.title);
        componentTitleEdit->setText(options.componentTitle);
        componentFormatCombo->setCurrentText(canonicalLegendComponentFormat(options.componentFormat));
        justificationCombo->setCurrentText(canonicalLegendJustification(options.titleJustification));
        titleOrientationCombo->setCurrentText(canonicalLegendTitleOrientation(options.titleOrientation));
        titlePositionCombo->setCurrentText(canonicalLegendTitlePosition(options.titlePosition));
        titlePaddingSpin->setValue(std::clamp(options.titlePadding, 0, 512));
        writeFont(titleFontControls, options.titleFont);
        writeFont(textFontControls, options.textFont);
        thicknessSpin->setValue(options.colorBarThickness);
        lengthSpin->setValue(options.colorBarLength);
        addRangeAnnotationsCheck->setChecked(options.addRangeAnnotations);
        setLegendColorButton(belowRangeColorButton, options.belowRangeColor);
        setLegendColorButton(aboveRangeColorButton, options.aboveRangeColor);
        drawNanAnnotationCheck->setChecked(options.drawNanAnnotation);
        nanAnnotationEdit->setText(options.nanAnnotation);
        setLegendColorButton(nanColorButton, options.nanColor);
        reverseLegendCheck->setChecked(options.reverseLegend);
        drawTickMarksCheck->setChecked(options.drawTickMarks);
        labelCountSpin->setValue(options.labelCount);
        drawTickLabelsCheck->setChecked(options.drawTickLabels);
        tickLabelsPaddingSpin->setValue(options.tickLabelsPadding);
        tickDirectionCombo->setCurrentText(canonicalLegendTickDirection(options.tickDirection));
        setLegendColorButton(tickColorButton, options.tickColor);
        tickLengthSpin->setValue(std::clamp(options.tickLength, 0, 128));
        autoLabelFormatCheck->setChecked(options.automaticLabelFormat);
        addRangeLabelsCheck->setChecked(options.addRangeLabels);
        labelFormatEdit->setText(options.labelFormat);
        rangeLabelFormatEdit->setText(options.rangeLabelFormat);
        populateTickPositionCombo(options.tickAnnotationPosition, options.orientation);
        drawBackgroundCheck->setChecked(options.drawBackground);
        setLegendColorButton(backgroundColorButton, options.backgroundColor);
        backgroundPaddingSpin->setValue(options.backgroundPadding);
        drawOutlineCheck->setChecked(options.drawScalarBarOutline);
        setLegendColorButton(outlineColorButton, options.scalarBarOutlineColor);
        outlineThicknessSpin->setValue(options.scalarBarOutlineThickness);
        controlsUpdating = false;
    };

    auto readOptionsFromControls = [&]() {
        LegendOptions options = dialogOptions;
        options.autoOrient = autoOrientCheck->isChecked();
        options.orientation = orientationCombo->currentText();
        options.windowLocation = canonicalLegendWindowLocation(locationCombo->currentText());
        options.position[0] = positionXSpin->value();
        options.position[1] = positionYSpin->value();
        options.title = titleEdit->text();
        options.titleEdited = options.title.trimmed().compare(currentDefaultTitle, Qt::CaseSensitive) != 0;
        options.componentTitle = componentTitleEdit->text();
        options.componentFormat = canonicalLegendComponentFormat(componentFormatCombo->currentText());
        options.titleJustification = canonicalLegendJustification(justificationCombo->currentText());
        options.titleOrientation = canonicalLegendTitleOrientation(titleOrientationCombo->currentText());
        options.titlePosition = canonicalLegendTitlePosition(titlePositionCombo->currentText());
        options.titlePadding = static_cast<int>(std::round(titlePaddingSpin->value()));
        options.titleFont = readFont(titleFontControls);
        options.textFont = readFont(textFontControls);
        options.colorBarThickness = static_cast<int>(std::round(thicknessSpin->value()));
        options.colorBarLength = lengthSpin->value();
        options.addRangeAnnotations = addRangeAnnotationsCheck->isChecked();
        options.belowRangeColor = legendButtonColor(belowRangeColorButton);
        options.aboveRangeColor = legendButtonColor(aboveRangeColorButton);
        options.drawNanAnnotation = drawNanAnnotationCheck->isChecked();
        options.nanAnnotation = nanAnnotationEdit->text();
        options.nanColor = legendButtonColor(nanColorButton);
        options.reverseLegend = reverseLegendCheck->isChecked();
        options.drawTickMarks = drawTickMarksCheck->isChecked();
        options.labelCount = static_cast<int>(std::round(labelCountSpin->value()));
        options.drawTickLabels = drawTickLabelsCheck->isChecked();
        options.tickLabelsPadding = static_cast<int>(std::round(tickLabelsPaddingSpin->value()));
        options.tickDirection = canonicalLegendTickDirection(tickDirectionCombo->currentText());
        options.tickColor = legendButtonColor(tickColorButton);
        options.tickLength = static_cast<int>(std::round(tickLengthSpin->value()));
        options.automaticLabelFormat = autoLabelFormatCheck->isChecked();
        options.addRangeLabels = addRangeLabelsCheck->isChecked();
        options.labelFormat = labelFormatEdit->text().trimmed();
        options.rangeLabelFormat = rangeLabelFormatEdit->text().trimmed();
        options.tickAnnotationPosition = legendTickPositionFromDisplay(tickPositionCombo->currentText());
        options.drawBackground = drawBackgroundCheck->isChecked();
        options.backgroundColor = legendButtonColor(backgroundColorButton);
        options.backgroundPadding = static_cast<int>(std::round(backgroundPaddingSpin->value()));
        options.drawScalarBarOutline = drawOutlineCheck->isChecked();
        options.scalarBarOutlineColor = legendButtonColor(outlineColorButton);
        options.scalarBarOutlineThickness = outlineThicknessSpin->value();
        return options;
    };

    auto updateRowVisibility = [&]() {
        const QString filter = searchEdit->text().trimmed().toLower();
        const bool showAdvanced = advancedButton->isChecked();
        for (const FilterItem& item : std::as_const(filterItems)) {
            if (item.widget == nullptr) continue;
            const bool visibleByMode = !item.advancedOnly || showAdvanced;
            const bool visibleBySearch = filter.isEmpty() || item.searchText.toLower().contains(filter);
            const bool visibleByDependency = !item.dependency || item.dependency();
            item.widget->setVisible(visibleByMode && visibleBySearch && visibleByDependency);
        }
    };

    auto applyControls = [&]() {
        if (controlsUpdating) return;
        LegendOptions updated = readOptionsFromControls();
        dialogOptions = updated;
        if (onLivePreview) {
            double appliedPos[2] = {updated.position[0], updated.position[1]};
            onLivePreview(updated, appliedPos);
            updated.position[0] = appliedPos[0];
            updated.position[1] = appliedPos[1];
            dialogOptions = updated;
            const QSignalBlocker bx(positionXSpin);
            const QSignalBlocker by(positionYSpin);
            positionXSpin->setValue(updated.position[0]);
            positionYSpin->setValue(updated.position[1]);
        }
    };

    auto refreshAndApply = [&]() {
        updateRowVisibility();
        applyControls();
    };

    auto connectCheck = [&](QCheckBox* check) { QObject::connect(check, &QCheckBox::toggled, &dialog, refreshAndApply); };
    auto connectCombo = [&](QComboBox* combo) { QObject::connect(combo, &QComboBox::currentTextChanged, &dialog, applyControls); };
    auto connectLine = [&](QLineEdit* edit) { QObject::connect(edit, &QLineEdit::editingFinished, &dialog, applyControls); };
    auto connectDoubleSpin = [&](QDoubleSpinBox* spin) { QObject::connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), &dialog, applyControls); };
    auto connectSpin = [&](QSpinBox* spin) { QObject::connect(spin, qOverload<int>(&QSpinBox::valueChanged), &dialog, applyControls); };
    auto connectButton = [&](QAbstractButton* button) { QObject::connect(button, &QAbstractButton::clicked, &dialog, applyControls); };
    auto connectFont = [&](const FontControls& controls) {
        connectCombo(controls.family);
        connectSpin(controls.size);
        connectButton(controls.color);
        connectDoubleSpin(controls.opacity);
        connectButton(controls.bold);
        connectButton(controls.italic);
        connectButton(controls.shadow);
    };

    connectCheck(autoOrientCheck);
    connectCheck(addRangeAnnotationsCheck);
    connectButton(belowRangeColorButton);
    connectButton(aboveRangeColorButton);
    connectCheck(drawNanAnnotationCheck);
    connectLine(nanAnnotationEdit);
    connectButton(nanColorButton);
    connectCheck(reverseLegendCheck);
    connectCheck(drawTickMarksCheck);
    connectDoubleSpin(labelCountSpin);
    connectCheck(drawTickLabelsCheck);
    connectDoubleSpin(tickLabelsPaddingSpin);
    connectCombo(tickDirectionCombo);
    connectButton(tickColorButton);
    connectDoubleSpin(tickLengthSpin);
    connectCheck(autoLabelFormatCheck);
    connectCheck(addRangeLabelsCheck);
    connectLine(labelFormatEdit);
    connectLine(rangeLabelFormatEdit);
    connectCombo(tickPositionCombo);
    connectCheck(drawBackgroundCheck);
    connectButton(backgroundColorButton);
    connectDoubleSpin(backgroundPaddingSpin);
    connectCheck(drawOutlineCheck);
    connectButton(outlineColorButton);
    connectDoubleSpin(outlineThicknessSpin);

    QObject::connect(orientationCombo, &QComboBox::currentTextChanged, &dialog, [&](const QString& text) {
        if (!controlsUpdating) {
            const QString storedTickPosition = legendTickPositionFromDisplay(tickPositionCombo->currentText());
            populateTickPositionCombo(storedTickPosition, text);
        }
        applyControls();
    });
    connectCombo(locationCombo);

    auto connectPositionSpin = [&](QDoubleSpinBox* spin) {
        QObject::connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), &dialog, [&]() {
            if (!controlsUpdating) {
                const QSignalBlocker blocker(locationCombo);
                locationCombo->setCurrentText(legendWindowLocationDisplay(QStringLiteral("Any Location")));
            }
            applyControls();
        });
    };
    connectPositionSpin(positionXSpin);
    connectPositionSpin(positionYSpin);
    connectLine(titleEdit);
    QObject::connect(componentTitleEdit, &QLineEdit::editingFinished, &dialog, refreshAndApply);
    connectCombo(componentFormatCombo);
    connectCombo(justificationCombo);
    connectCombo(titleOrientationCombo);
    connectCombo(titlePositionCombo);
    connectDoubleSpin(titlePaddingSpin);
    connectFont(titleFontControls);
    connectFont(textFontControls);

    QObject::connect(advancedButton, &QToolButton::toggled, &dialog, updateRowVisibility);
    QObject::connect(searchEdit, &QLineEdit::textChanged, &dialog, updateRowVisibility);

    writeOptionsToControls(initialOptions);
    updateRowVisibility();

    auto* buttons = new QDialogButtonBox(Qt::Horizontal, &dialog);
    auto* resetButton = buttons->addButton(QObject::tr("Reset"), QDialogButtonBox::ResetRole);
    buttons->addButton(QDialogButtonBox::Cancel);
    auto* okButton = buttons->addButton(QDialogButtonBox::Ok);
    for (QPushButton* button : buttons->findChildren<QPushButton*>()) {
        button->setAutoDefault(false);
        button->setDefault(false);
    }
    rootLayout->addSpacing(kLegendFooterTopPadding);
    rootLayout->addWidget(buttons);

    QObject::connect(resetButton, &QPushButton::clicked, &dialog, [&]() {
        LegendOptions resetOptions;
        resetOptions.title = currentDefaultTitle;
        resetOptions.titleEdited = false;
        resetOptions.titlePadding = defaultLegendTitlePaddingPixels(resetOptions, lookupTable);
        writeOptionsToControls(resetOptions);
        updateRowVisibility();
        applyControls();
    });
    QObject::connect(okButton, &QPushButton::clicked, &dialog, [&]() {
        applyControls();
        if (dialogGuard) {
            dialog.accept();
        }
    });
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);

    const int result = dialog.exec();
    if (result == QDialog::Accepted) {
        if (acceptedOut != nullptr) {
            *acceptedOut = dialogOptions;
        }
        return true;
    }

    if (onLivePreview) {
        double dummy[2] = {originalOptions.position[0], originalOptions.position[1]};
        onLivePreview(originalOptions, dummy);
    }
    return false;
}

// ===========================================================================
// StreamCenter+ ColorMapComboItemDelegate & ColorMapComboBox
// ===========================================================================
ColorMapComboItemDelegate::ColorMapComboItemDelegate(QObject* parent)
    : QStyledItemDelegate(parent) {}

void ColorMapComboItemDelegate::paint(QPainter* painter,
                                      const QStyleOptionViewItem& option,
                                      const QModelIndex& index) const {
    QStyleOptionViewItem itemOption(option);
    initStyleOption(&itemOption, index);
    itemOption.icon = QIcon();

    QStyle* drawStyle = itemOption.widget != nullptr ? itemOption.widget->style() : QApplication::style();
    drawStyle->drawPrimitive(QStyle::PE_PanelItemViewItem, &itemOption, painter, itemOption.widget);

    const int spacing = 8;
    const QRect previewRect(itemOption.rect.right() - kColorMapPreviewWidth - spacing,
                            itemOption.rect.top(),
                            kColorMapPreviewWidth,
                            itemOption.rect.height());
    const QRect textRect = itemOption.rect.adjusted(6, 0, -(kColorMapPreviewWidth + spacing * 2), 0);

    painter->save();
    painter->setPen(itemOption.palette.color(itemOption.state & QStyle::State_Selected
                                                 ? QPalette::HighlightedText
                                                 : QPalette::Text));
    painter->drawText(textRect,
                      Qt::AlignVCenter | Qt::AlignLeft,
                      itemOption.fontMetrics.elidedText(itemOption.text, Qt::ElideRight, std::max(0, textRect.width())));
    painter->restore();

    drawColorMapPreviewBar(painter,
                           previewRect,
                           index.data(kColorMapPreviewRole),
                           index.data(kColorMapImportRole).toBool(),
                           itemOption.palette);
}

QSize ColorMapComboItemDelegate::sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const {
    QSize size = QStyledItemDelegate::sizeHint(option, index);
    size.setWidth(size.width() + kColorMapPreviewWidth + 16);
    size.setHeight(std::max(size.height(), option.fontMetrics.height() + 8));
    return size;
}

ColorMapComboBox::ColorMapComboBox(QWidget* parent)
    : QComboBox(parent) {
    setItemDelegate(new ColorMapComboItemDelegate(this));
    setMaxVisibleItems(18);
}

void ColorMapComboBox::populateFromCatalog(const QString& selectedName, bool includeImportAction) {
    const QSignalBlocker blocker(this);
    clear();
    const QVector<ColorMapDefinition> defs = ColorMapCatalog::instance().definitions();
    for (const ColorMapDefinition& def : defs) {
        addItem(def.name);
        const int idx = count() - 1;
        setItemData(idx, ColorMapCatalog::instance().previewPixmap(def.name, kColorMapPreviewWidth, 14), kColorMapPreviewRole);
        setItemData(idx, false, kColorMapImportRole);
    }
    if (includeImportAction) {
        addItem(QObject::tr(kColorMapImportLabel));
        const int idx = count() - 1;
        setItemData(idx, QVariant(), kColorMapPreviewRole);
        setItemData(idx, true, kColorMapImportRole);
    }

    int targetIdx = -1;
    for (int i = 0; i < count(); ++i) {
        if (!isImportActionIndex(i) && itemText(i).compare(selectedName.trimmed(), Qt::CaseInsensitive) == 0) {
            targetIdx = i;
            break;
        }
    }
    if (targetIdx < 0 && count() > 0 && !isImportActionIndex(0)) {
        targetIdx = 0;
    }
    if (targetIdx >= 0) {
        setCurrentIndex(targetIdx);
    }
}

bool ColorMapComboBox::isImportActionIndex(int index) const {
    return index >= 0 && index < count() && itemData(index, kColorMapImportRole).toBool();
}

void ColorMapComboBox::paintEvent(QPaintEvent*) {
    QStylePainter painter(this);
    QStyleOptionComboBox option;
    initStyleOption(&option);
    option.currentText.clear();
    option.currentIcon = QIcon();
    painter.drawComplexControl(QStyle::CC_ComboBox, option);

    const QRect fieldRect = style()->subControlRect(QStyle::CC_ComboBox, &option, QStyle::SC_ComboBoxEditField, this);
    const int spacing = 4;
    const int previewW = std::min(32, std::max(24, fieldRect.width() / 4));
    const QRect previewRect(fieldRect.right() - previewW,
                            fieldRect.top(),
                            previewW,
                            fieldRect.height());
    const QRect textRect = fieldRect.adjusted(0, 0, -(previewW + spacing), 0);
    painter.setPen(palette().color(isEnabled() ? QPalette::Active : QPalette::Disabled, QPalette::Text));
    painter.drawText(textRect,
                     Qt::AlignVCenter | Qt::AlignLeft,
                     fontMetrics().elidedText(currentText(), Qt::ElideRight, std::max(0, textRect.width())));

    QVariant previewData = itemData(currentIndex(), kColorMapPreviewRole);
    if (!previewData.isValid() && !isImportActionIndex(currentIndex()) && !currentText().isEmpty()) {
        previewData = ColorMapCatalog::instance().previewPixmap(currentText(), previewW, 14);
    }
    drawColorMapPreviewBar(&painter,
                           previewRect,
                           previewData,
                           isImportActionIndex(currentIndex()),
                           palette());
}

// ===========================================================================
// ColorMapPreviewWidget
// ===========================================================================
ColorMapPreviewWidget::ColorMapPreviewWidget(QWidget* parent)
    : QWidget(parent) {
    setMinimumHeight(58);
}

void ColorMapPreviewWidget::setDefinition(const ColorMapDefinition& definition) {
    definition_ = definition;
    update();
}

void ColorMapPreviewWidget::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);
    const QRect barRect = rect().adjusted(10, 12, -10, -24);
    if (barRect.isEmpty()) {
        return;
    }
    const QImage preview = renderColorMapPreview(definition_, barRect.size());
    painter.drawImage(barRect, preview);
    painter.setPen(palette().color(QPalette::Mid));
    painter.drawRect(barRect.adjusted(0, 0, -1, -1));

    if (definition_.points.isEmpty()) {
        return;
    }
    const double minX = definition_.points.front().x;
    const double maxX = definition_.points.back().x;
    const double span = maxX > minX ? maxX - minX : 1.0;
    painter.setPen(palette().color(QPalette::Text));
    painter.setBrush(palette().color(QPalette::Base));
    for (const ColorMapPoint& point : std::as_const(definition_.points)) {
        const double t = std::clamp((point.x - minX) / span, 0.0, 1.0);
        const int markerX = barRect.left() + static_cast<int>(std::round(t * barRect.width()));
        QPolygon triangle;
        triangle << QPoint(markerX, barRect.bottom() + 2)
                 << QPoint(markerX - 4, barRect.bottom() + 10)
                 << QPoint(markerX + 4, barRect.bottom() + 10);
        painter.drawPolygon(triangle);
    }
}

// ===========================================================================
// ColorMapEditDialog
// ===========================================================================
ColorMapEditDialog::ColorMapEditDialog(const ColorMapDefinition& definition,
                                       const QVector<ColorMapDefinition>& existingDefinitions,
                                       const QString& ignoredName,
                                       QWidget* parent)
    : QDialog(parent)
    , originalDefinition_(definition)
    , acceptedDefinition_(definition)
    , existingDefinitions_(existingDefinitions)
    , ignoredName_(ignoredName) {
    setWindowTitle(QObject::tr("Edit Color Map"));
    resize(640, 520);

    auto* rootLayout = new QVBoxLayout(this);
    rootLayout->setContentsMargins(12, 12, 12, 12);
    rootLayout->setSpacing(8);

    auto* form = new QFormLayout();
    form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
    nameEdit_ = new QLineEdit(this);
    form->addRow(QObject::tr("Name"), nameEdit_);

    colorSpaceCombo_ = new QComboBox(this);
    colorSpaceCombo_->setEditable(true);
    colorSpaceCombo_->addItems({QStringLiteral("RGB"),
                                QStringLiteral("HSV"),
                                QStringLiteral("Lab"),
                                QStringLiteral("CIELAB"),
                                QStringLiteral("Diverging"),
                                QStringLiteral("Step"),
                                QStringLiteral("LabCIEDE2000")});
    form->addRow(QObject::tr("Color space"), colorSpaceCombo_);

    nanColorButton_ = new QPushButton(this);
    nanColorButton_->setCursor(Qt::PointingHandCursor);
    form->addRow(QObject::tr("NaN color"), nanColorButton_);
    rootLayout->addLayout(form);

    preview_ = new ColorMapPreviewWidget(this);
    rootLayout->addWidget(preview_);

    table_ = new QTableWidget(this);
    table_->setColumnCount(3);
    table_->setHorizontalHeaderLabels({QObject::tr("Position"), QObject::tr("Color"), QString()});
    table_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
    table_->horizontalHeader()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
    table_->horizontalHeader()->setSectionResizeMode(2, QHeaderView::ResizeToContents);
    table_->verticalHeader()->hide();
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    rootLayout->addWidget(table_, 1);

    auto* actionRow = new QHBoxLayout();
    addPointButton_ = new QPushButton(QObject::tr("Add point"), this);
    deletePointButton_ = new QPushButton(QObject::tr("Delete point"), this);
    actionRow->addWidget(addPointButton_);
    actionRow->addWidget(deletePointButton_);
    actionRow->addStretch(1);
    rootLayout->addLayout(actionRow);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    rootLayout->addWidget(buttons);

    connect(nanColorButton_, &QPushButton::clicked, this, [this]() {
        const QColor chosen = QColorDialog::getColor(currentNanColor_, this, QObject::tr("Select NaN Color"));
        if (!chosen.isValid()) return;
        currentNanColor_ = chosen;
        setColorButton(nanColorButton_, currentNanColor_);
        updatePreview();
    });
    connect(colorSpaceCombo_, &QComboBox::currentTextChanged, this, [this]() { updatePreview(); });
    connect(addPointButton_, &QPushButton::clicked, this, [this]() { addPoint(); });
    connect(deletePointButton_, &QPushButton::clicked, this, [this]() { deleteSelectedPoint(); });
    connect(buttons, &QDialogButtonBox::accepted, this, &ColorMapEditDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &ColorMapEditDialog::reject);

    loadDefinition(definition);
}

void ColorMapEditDialog::accept() {
    ColorMapDefinition next;
    QString error;
    if (!collectDefinition(&next, &error)) {
        QMessageBox::warning(this, QObject::tr("Edit Color Map"), error);
        return;
    }
    acceptedDefinition_ = next;
    QDialog::accept();
}

void ColorMapEditDialog::setColorButton(QPushButton* button, const QColor& color) {
    if (button == nullptr) return;
    button->setText(color.name(QColor::HexRgb).toUpper());
    button->setStyleSheet(QStringLiteral(
        "QPushButton{background:%1;color:%2;border:1px solid #7f8a94;border-radius:3px;padding:2px 8px;}").arg(
        color.name(QColor::HexRgb),
        color.lightnessF() < 0.45 ? QStringLiteral("#ffffff") : QStringLiteral("#111111")));
    button->setProperty("storedColor", color);
}

void ColorMapEditDialog::loadDefinition(const ColorMapDefinition& definition) {
    updatingTable_ = true;
    nameEdit_->setText(definition.name);
    colorSpaceCombo_->setCurrentText(definition.colorSpace);
    currentNanColor_ = definition.nanColor;
    setColorButton(nanColorButton_, currentNanColor_);
    table_->setRowCount(0);
    for (const ColorMapPoint& point : definition.points) {
        appendPointRow(point);
    }
    updatingTable_ = false;
    updatePreview();
}

int ColorMapEditDialog::rowForWidget(QWidget* widget) const {
    if (widget == nullptr) return -1;
    for (int row = 0; row < table_->rowCount(); ++row) {
        for (int col = 0; col < table_->columnCount(); ++col) {
            if (table_->cellWidget(row, col) == widget) {
                return row;
            }
        }
    }
    return -1;
}

void ColorMapEditDialog::appendPointRow(const ColorMapPoint& point) {
    const int row = table_->rowCount();
    table_->insertRow(row);

    auto* spin = new QDoubleSpinBox(table_);
    spin->setRange(-1.0e12, 1.0e12);
    spin->setDecimals(6);
    spin->setSingleStep(0.01);
    spin->setValue(point.x);
    table_->setCellWidget(row, 0, spin);
    connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this]() { updatePreview(); });

    auto* colorButton = new QPushButton(table_);
    colorButton->setCursor(Qt::PointingHandCursor);
    setColorButton(colorButton, point.color);
    table_->setCellWidget(row, 1, colorButton);
    connect(colorButton, &QPushButton::clicked, this, [this, colorButton]() {
        const QColor current = colorButton->property("storedColor").value<QColor>();
        const QColor chosen = QColorDialog::getColor(current.isValid() ? current : QColor(Qt::white),
                                                     this,
                                                     QObject::tr("Select Control Point Color"));
        if (!chosen.isValid()) return;
        setColorButton(colorButton, chosen);
        updatePreview();
    });

    auto* deleteButton = new QPushButton(QObject::tr("Delete"), table_);
    table_->setCellWidget(row, 2, deleteButton);
    connect(deleteButton, &QPushButton::clicked, this, [this, deleteButton]() {
        const int deleteRow = rowForWidget(deleteButton);
        if (deleteRow >= 0 && table_->rowCount() > 2) {
            table_->removeRow(deleteRow);
            updatePreview();
        }
    });
}

bool ColorMapEditDialog::collectDefinition(ColorMapDefinition* definition, QString* errorMessage) const {
    if (definition == nullptr) return false;

    ColorMapDefinition collected = originalDefinition_;
    collected.name = nameEdit_->text().trimmed();
    if (collected.name.isEmpty()) {
        if (errorMessage != nullptr) *errorMessage = QObject::tr("Color map name cannot be empty.");
        return false;
    }
    const QString uniqueName = uniqueColorMapName(existingDefinitions_, collected.name, ignoredName_);
    if (uniqueName.compare(collected.name, Qt::CaseInsensitive) != 0) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("A color map named \"%1\" already exists.").arg(collected.name);
        }
        return false;
    }

    collected.colorSpace = colorSpaceCombo_->currentText().trimmed();
    if (collected.colorSpace.isEmpty()) collected.colorSpace = QStringLiteral("RGB");
    collected.nanColor = currentNanColor_.isValid() ? currentNanColor_ : QColor::fromRgbF(0.5, 0.5, 0.5);
    collected.points.clear();
    for (int row = 0; row < table_->rowCount(); ++row) {
        auto* spin = qobject_cast<QDoubleSpinBox*>(table_->cellWidget(row, 0));
        auto* colorButton = qobject_cast<QPushButton*>(table_->cellWidget(row, 1));
        if (spin == nullptr || colorButton == nullptr) continue;
        ColorMapPoint point;
        point.x = spin->value();
        const QColor color = colorButton->property("storedColor").value<QColor>();
        point.color = color.isValid() ? color : QColor(Qt::white);
        collected.points.push_back(point);
    }

    if (collected.points.size() < 2) {
        if (errorMessage != nullptr) *errorMessage = QObject::tr("A color map needs at least two control points.");
        return false;
    }
    std::stable_sort(collected.points.begin(), collected.points.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.x < rhs.x;
    });
    for (int index = 1; index < collected.points.size(); ++index) {
        if (std::abs(collected.points.at(index - 1).x - collected.points.at(index).x) < 1.0e-12) {
            if (errorMessage != nullptr) *errorMessage = QObject::tr("Control point positions must be distinct.");
            return false;
        }
    }
    if (!(collected.points.back().x > collected.points.front().x)) {
        if (errorMessage != nullptr) *errorMessage = QObject::tr("Control point positions must cover a non-zero range.");
        return false;
    }

    *definition = collected;
    return true;
}

void ColorMapEditDialog::updatePreview() {
    if (updatingTable_) return;
    ColorMapDefinition previewDefinition;
    QString ignored;
    if (collectDefinition(&previewDefinition, &ignored)) {
        preview_->setDefinition(previewDefinition);
    }
}

void ColorMapEditDialog::addPoint() {
    ColorMapDefinition current;
    QString ignored;
    if (!collectDefinition(&current, &ignored)) {
        current = originalDefinition_;
    }
    const double x = current.points.isEmpty()
        ? 0.5
        : current.points.front().x + (current.points.back().x - current.points.front().x) * 0.5;
    ColorMapPoint point;
    point.x = x;
    point.color = current.points.isEmpty() ? QColor(Qt::white) : sampleColorMap(current, 0.5);
    appendPointRow(point);
    table_->selectRow(table_->rowCount() - 1);
    updatePreview();
}

void ColorMapEditDialog::deleteSelectedPoint() {
    if (table_->rowCount() <= 2) return;
    const int row = table_->currentRow();
    if (row >= 0) {
        table_->removeRow(row);
        updatePreview();
    }
}

// ===========================================================================
// ColorMapManagerDialog (Ported from showVisualizationColorMapEditor)
// ===========================================================================
ColorMapManagerResult showColorMapManagerDialog(QWidget* parent, const QString& preferredName) {
    ColorMapManagerResult result;
    QVector<ColorMapDefinition> definitions = ColorMapCatalog::instance().definitions();
    if (definitions.isEmpty()) {
        QMessageBox::warning(parent, QObject::tr("Color Maps"), QObject::tr("No color maps are loaded."));
        return result;
    }

    QDialog dialog(parent);
    dialog.setWindowTitle(QObject::tr("Color Maps"));
    dialog.resize(540, 560);
    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(12, 12, 12, 12);
    layout->setSpacing(8);

    auto* searchEdit = new QLineEdit(&dialog);
    searchEdit->setPlaceholderText(QObject::tr("Filter color maps..."));
    searchEdit->setClearButtonEnabled(true);
    layout->addWidget(searchEdit);

    auto* list = new QListWidget(&dialog);
    list->setSelectionMode(QAbstractItemView::SingleSelection);
    list->setIconSize(QSize(96, 18));
    layout->addWidget(list, 1);

    auto* buttons = new QDialogButtonBox(&dialog);
    QPushButton* importButton = buttons->addButton(QObject::tr("Import..."), QDialogButtonBox::ActionRole);
    QPushButton* editButton = buttons->addButton(QObject::tr("Edit"), QDialogButtonBox::ActionRole);
    QPushButton* deleteButton = buttons->addButton(QObject::tr("Delete"), QDialogButtonBox::ActionRole);
    buttons->addButton(QDialogButtonBox::Close);
    layout->addWidget(buttons);

    auto repopulateList = [&](const QString& selectName) {
        list->clear();
        const QString filter = searchEdit->text().trimmed().toLower();
        int targetRow = -1;
        for (int index = 0; index < definitions.size(); ++index) {
            const ColorMapDefinition& def = definitions.at(index);
            if (!filter.isEmpty() && !def.name.toLower().contains(filter)) {
                continue;
            }
            const QPixmap preview = ColorMapCatalog::instance().previewPixmap(def.name, 96, 18);
            auto* item = new QListWidgetItem(QIcon(preview), def.name);
            item->setData(Qt::UserRole, index);
            item->setSizeHint(QSize(item->sizeHint().width(), std::max(28, list->fontMetrics().height() + 12)));
            list->addItem(item);
            if (!selectName.isEmpty() && def.name.compare(selectName, Qt::CaseInsensitive) == 0) {
                targetRow = list->count() - 1;
            }
        }
        if (targetRow >= 0) {
            list->setCurrentRow(targetRow);
            list->scrollToItem(list->currentItem(), QAbstractItemView::PositionAtCenter);
        } else if (list->count() > 0) {
            list->setCurrentRow(0);
        }
        deleteButton->setEnabled(definitions.size() > 1 && list->currentItem() != nullptr);
    };

    auto editSelected = [&]() {
        QListWidgetItem* item = list->currentItem();
        if (item == nullptr) return;
        bool ok = false;
        const int sourceIndex = item->data(Qt::UserRole).toInt(&ok);
        if (!ok || sourceIndex < 0 || sourceIndex >= definitions.size()) return;

        QMessageBox modeBox(&dialog);
        modeBox.setWindowTitle(QObject::tr("Edit Color Map"));
        modeBox.setText(QObject::tr("Edit the current color map or create an editable copy?"));
        QPushButton* currentButton = modeBox.addButton(QObject::tr("Edit current"), QMessageBox::AcceptRole);
        QPushButton* copyButton = modeBox.addButton(QObject::tr("Edit copy"), QMessageBox::ActionRole);
        modeBox.addButton(QMessageBox::Cancel);
        modeBox.exec();
        if (modeBox.clickedButton() != currentButton && modeBox.clickedButton() != copyButton) {
            return;
        }
        const bool editCopy = (modeBox.clickedButton() == copyButton);

        ColorMapDefinition editDef = definitions.at(sourceIndex);
        const QString previousName = editDef.name;
        QString ignoredName = previousName;
        if (editCopy) {
            editDef.name = uniqueColorMapName(definitions, QObject::tr("%1 Copy").arg(previousName));
            editDef.source.insert(QStringLiteral("Name"), editDef.name);
            ignoredName.clear();
        }

        ColorMapEditDialog editor(editDef, definitions, ignoredName, &dialog);
        if (editor.exec() != QDialog::Accepted) {
            return;
        }

        QVector<ColorMapDefinition> nextDefs = definitions;
        const ColorMapDefinition editedDef = editor.definition();
        if (editCopy) {
            nextDefs.push_back(editedDef);
        } else {
            nextDefs[sourceIndex] = editedDef;
            if (previousName.compare(editedDef.name, Qt::CaseInsensitive) != 0) {
                result.renamedMaps.push_back({previousName, editedDef.name});
            }
        }

        QString error;
        if (!ColorMapCatalog::instance().saveDefinitions(nextDefs, &error)) {
            QMessageBox::warning(&dialog, QObject::tr("Color Maps"), error);
            return;
        }
        definitions = ColorMapCatalog::instance().definitions();
        result.modified = true;
        result.selectedColorMap = editedDef.name;
        repopulateList(editedDef.name);
    };

    repopulateList(preferredName);
    QObject::connect(searchEdit, &QLineEdit::textChanged, &dialog, [&](const QString&) {
        const QString keep = list->currentItem() ? list->currentItem()->text() : preferredName;
        repopulateList(keep);
    });
    QObject::connect(list, &QListWidget::itemDoubleClicked, &dialog, [&](QListWidgetItem*) { editSelected(); });
    QObject::connect(list, &QListWidget::currentItemChanged, &dialog, [&](QListWidgetItem* cur, QListWidgetItem*) {
        deleteButton->setEnabled(definitions.size() > 1 && cur != nullptr);
    });
    QObject::connect(editButton, &QPushButton::clicked, &dialog, editSelected);
    QObject::connect(deleteButton, &QPushButton::clicked, &dialog, [&]() {
        if (definitions.size() <= 1) return;
        QListWidgetItem* item = list->currentItem();
        if (item == nullptr) return;
        bool ok = false;
        const int sourceIndex = item->data(Qt::UserRole).toInt(&ok);
        if (!ok || sourceIndex < 0 || sourceIndex >= definitions.size()) return;
        const QString removedName = definitions.at(sourceIndex).name;
        if (QMessageBox::question(&dialog,
                                  QObject::tr("Delete Color Map"),
                                  QObject::tr("Delete color map \"%1\" from the active catalog?").arg(removedName),
                                  QMessageBox::Yes | QMessageBox::No) != QMessageBox::Yes) {
            return;
        }
        QVector<ColorMapDefinition> nextDefs = definitions;
        nextDefs.removeAt(sourceIndex);
        QString error;
        if (!ColorMapCatalog::instance().saveDefinitions(nextDefs, &error)) {
            QMessageBox::warning(&dialog, QObject::tr("Color Maps"), error);
            return;
        }
        definitions = ColorMapCatalog::instance().definitions();
        result.modified = true;
        repopulateList(QString());
    });
    QObject::connect(importButton, &QPushButton::clicked, &dialog, [&]() {
        const QString path = QFileDialog::getOpenFileName(
            &dialog,
            QObject::tr("Import Color Maps"),
            QString(),
            QObject::tr("ColorMaps JSON (*.json);;All files (*.*)"));
        if (path.isEmpty()) return;
        int importedCount = 0;
        QString err;
        QStringList importedNames;
        if (!ColorMapCatalog::instance().importJsonFile(path, importedCount, err, &importedNames)) {
            QMessageBox::warning(&dialog, QObject::tr("Import Color Maps"), err);
            return;
        }
        definitions = ColorMapCatalog::instance().definitions();
        result.modified = true;
        const QString focusName = importedNames.isEmpty() ? QString() : importedNames.first();
        if (!focusName.isEmpty()) {
            result.selectedColorMap = focusName;
        }
        repopulateList(focusName);
    });
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    dialog.exec();
    if (result.selectedColorMap.isEmpty() && list->currentItem() != nullptr) {
        result.selectedColorMap = list->currentItem()->text();
    }
    return result;
}

} // namespace coollbm::gui
