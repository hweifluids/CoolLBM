#pragma once

#include "viz/ColorMapCatalog.hpp"
#include "viz/LegendOptions.hpp"

#include <QColor>
#include <QComboBox>
#include <QDialog>
#include <QPair>
#include <QRectF>
#include <QString>
#include <QStringList>
#include <QStyledItemDelegate>
#include <QVector>
#include <QWidget>

#include <vtkActor2D.h>
#include <vtkCallbackCommand.h>
#include <vtkDiscretizableColorTransferFunction.h>
#include <vtkLookupTable.h>
#include <vtkPolyData.h>
#include <vtkPolyDataMapper2D.h>
#include <vtkProp.h>
#include <vtkScalarBarActor.h>
#include <vtkScalarBarWidget.h>
#include <vtkSmartPointer.h>
#include <vtkTextActor.h>

#include <functional>
#include <memory>

class QLineEdit;
class QPushButton;
class QTableWidget;
class vtkCoordinate;
class vtkRenderer;
class vtkRenderWindowInteractor;
class vtkScalarsToColors;
class vtkTextProperty;
class vtkViewport;

namespace coollbm::gui {

// ===========================================================================
// Project Font Registry (.ttf / .otf / .ttc / .otc)
// ===========================================================================
void scanLegendProjectFonts(const QString& visualizationDirectory);
QString legendProjectFontDirectory();
QStringList legendAvailableFontFamilies();
QString legendProjectFontFile(const QString& family);
bool importLegendFontFile(const QString& sourcePath, QWidget* parent, QString* importedFamily = nullptr);
QString nativeLegendFontFile(const QString& family, bool bold, bool italic);
void setLegendTextPropertyFont(vtkTextProperty* property, const LegendFontOptions& font);

// ===========================================================================
// Canonical Option Normalizers & Formatting Helpers
// ===========================================================================
QString canonicalLegendOrientation(const QString& value);
int vtkLegendOrientation(const QString& value);
QString canonicalLegendWindowLocation(const QString& value);
QString legendWindowLocationDisplay(const QString& value);
int vtkLegendWindowLocation(const QString& value);
QString canonicalLegendJustification(const QString& value);
QString canonicalLegendTitleOrientation(const QString& value);
QStringList legendTitlePositionItems();
QString canonicalLegendTitlePosition(const QString& value);
QString canonicalLegendFontFamily(const QString& value);
QString canonicalLegendTickAnnotationPosition(const QString& value);
QStringList legendTickPositionItems(const QString& orientation);
QString legendTickPositionDisplay(const QString& storedPosition, const QString& orientation);
QString legendTickPositionFromDisplay(const QString& displayPosition);
QString canonicalLegendTickDirection(const QString& value);
QStringList legendComponentFormatItems();
QString canonicalLegendComponentFormat(const QString& value);
bool legendComponentFormatUsesNewLine(const QString& value);
QString formattedLegendTitleText(const LegendOptions& options);
QString vtkLegendLabelFormat(const QString& value, const QString& fallback);
QString formattedLegendNumber(double value, const QString& format);
int legendInteriorTickLabelCount(const LegendOptions& options);
int legendTotalTickLabelCount(const LegendOptions& options);
double legendTickFractionForIndex(int index, const LegendOptions& options);
int estimateLegendAnnotationWidthPixels(const LegendOptions& options, vtkScalarsToColors* lookupTable);
int defaultLegendTitlePaddingPixels(const LegendOptions& options, vtkScalarsToColors* lookupTable);
int effectiveLegendTitlePaddingPixels(const LegendOptions& options, vtkScalarsToColors* lookupTable);
vtkSmartPointer<vtkLookupTable> reversedLookupTable(vtkLookupTable* source);

// StreamCenter+-style color dialog with alpha channel renamed to "Opacity".
QColor chooseLegendColor(const QColor& initialColor, QWidget* parent, const QString& title);

// ===========================================================================
// Publication-Grade Scalar Bar Actor (Ported from StreamcenterScalarBarActor)
// ===========================================================================
class CoolLbmScalarBarActor final : public vtkScalarBarActor {
public:
    static CoolLbmScalarBarActor* New();
    vtkTypeMacro(CoolLbmScalarBarActor, vtkScalarBarActor);

    void setForegroundTickOverlay(vtkPolyData* polyData, const QColor& color, double lineWidth, bool visible);
    int RenderOverlay(vtkViewport* viewport) override;
    bool scalarBarPixelRect(vtkViewport* viewport, QRectF* rect);

protected:
    CoolLbmScalarBarActor();
    ~CoolLbmScalarBarActor() override = default;

private:
    vtkSmartPointer<vtkCoordinate> foregroundTickCoordinate_;
    vtkSmartPointer<vtkPolyDataMapper2D> foregroundTickMapper_;
    vtkSmartPointer<vtkActor2D> foregroundTickActor_;
};

// ===========================================================================
// Per-Displayer Complete VTK Colorbar Assembly (Actor + Widget + Custom Overlays)
// ===========================================================================
class ScalarBarOverlayBundle {
public:
    using InteractionCallback = std::function<void(const QString& displayerId,
                                                   const LegendOptions& updated,
                                                   bool finished)>;

    ScalarBarOverlayBundle();
    ~ScalarBarOverlayBundle();

    QString displayerId;
    QString displayerName;
    QString defaultTitle;
    QString defaultComponentTitle;
    QString colorMapName;
    double scalarRange[2] = {0.0, 1.0};
    bool baseInverted = false;
    bool bandedContour = false;
    int contourLevels = 16;

    LegendOptions options;

    vtkSmartPointer<CoolLbmScalarBarActor> scalarBar;
    vtkSmartPointer<vtkLookupTable> baseLookupTable;
    vtkSmartPointer<vtkActor2D> scalarBarBackground;
    vtkSmartPointer<vtkPolyData> backgroundPolyData;
    vtkSmartPointer<vtkActor2D> scalarBarTicks;
    vtkSmartPointer<vtkPolyData> ticksPolyData;
    vtkSmartPointer<vtkTextActor> scalarBarTitle;
    QVector<vtkSmartPointer<vtkTextActor>> scalarBarTickLabels;
    vtkSmartPointer<vtkActor2D> scalarBarOutline;
    vtkSmartPointer<vtkPolyData> outlinePolyData;
    vtkSmartPointer<vtkScalarBarWidget> scalarBarWidget;
    vtkSmartPointer<vtkCallbackCommand> scalarBarCallback;

    // Linked 3D field transfer functions updated live when reverse/NaN/below/above change.
    QVector<vtkSmartPointer<vtkDiscretizableColorTransferFunction>> linkedTransferFunctions;

    void attachToRenderer(vtkRenderer* renderer,
                          vtkRenderWindowInteractor* interactor,
                          bool enableInteractiveWidget,
                          int viewportWidth,
                          int viewportHeight,
                          InteractionCallback onInteraction);

    void detachFromRenderer(vtkRenderer* renderer);

    void applyOptions(vtkRenderer* renderer,
                      int viewportWidth,
                      int viewportHeight,
                      const LegendOptions& nextOptions);

    void syncFromRepresentation();
    void syncCustomOverlays(vtkRenderer* renderer, int viewportWidth, int viewportHeight, const LegendOptions& opts);
    void syncBackgroundAndOutline(int viewportWidth, int viewportHeight, const LegendOptions& opts);
    void syncLinkedTransferFunctions(const LegendOptions& opts);
    bool containsNormalizedPoint(double normalizedX, double normalizedY) const;
    bool readAppliedPosition(double outPos[2]) const;
    void setExportScaleFactor(int scale);

private:
    int baseMaxWidthPx_ = 256;
    int baseMaxHeightPx_ = 256;
    double baseOutlineThickness_ = 1.0;
    struct CallbackState {
        ScalarBarOverlayBundle* bundle = nullptr;
        vtkRenderer* renderer = nullptr;
        int viewportWidth = 800;
        int viewportHeight = 600;
        InteractionCallback callback;
    };
    std::shared_ptr<CallbackState> callbackState_;
    vtkRenderer* attachedRenderer_ = nullptr;
    QVector<vtkSmartPointer<vtkProp>> managedProps_;
};

// ===========================================================================
// Full StreamCenter+ Edit Color Legend Properties Dialog
// ===========================================================================
bool showLegendPropertiesDialog(
    QWidget* parent,
    const LegendOptions& initialOptions,
    const QString& defaultTitle,
    vtkScalarsToColors* lookupTable,
    const std::function<void(const LegendOptions&, double outAppliedPos[2])>& onLivePreview,
    LegendOptions* acceptedOut = nullptr);

// ===========================================================================
// StreamCenter+ ColorMap UI Widgets & Dialogs
// ===========================================================================
constexpr int kColorMapPreviewRole = Qt::UserRole + 31;
constexpr int kColorMapImportRole = Qt::UserRole + 32;
constexpr int kColorMapPreviewWidth = 68;

class ColorMapComboItemDelegate final : public QStyledItemDelegate {
    Q_OBJECT

public:
    explicit ColorMapComboItemDelegate(QObject* parent = nullptr);

    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
    QSize sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const override;
};

class ColorMapComboBox final : public QComboBox {
    Q_OBJECT

public:
    explicit ColorMapComboBox(QWidget* parent = nullptr);

    void populateFromCatalog(const QString& selectedName, bool includeImportAction = true);
    bool isImportActionIndex(int index) const;

protected:
    void paintEvent(QPaintEvent* event) override;
};

class ColorMapPreviewWidget final : public QWidget {
    Q_OBJECT

public:
    explicit ColorMapPreviewWidget(QWidget* parent = nullptr);
    void setDefinition(const ColorMapDefinition& definition);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    ColorMapDefinition definition_;
};

class ColorMapEditDialog final : public QDialog {
    Q_OBJECT

public:
    ColorMapEditDialog(const ColorMapDefinition& definition,
                       const QVector<ColorMapDefinition>& existingDefinitions,
                       const QString& ignoredName,
                       QWidget* parent = nullptr);

    ColorMapDefinition definition() const { return acceptedDefinition_; }

protected:
    void accept() override;

private:
    static void setColorButton(QPushButton* button, const QColor& color);
    void loadDefinition(const ColorMapDefinition& definition);
    int rowForWidget(QWidget* widget) const;
    void appendPointRow(const ColorMapPoint& point);
    bool collectDefinition(ColorMapDefinition* definition, QString* errorMessage) const;
    void updatePreview();
    void addPoint();
    void deleteSelectedPoint();

    ColorMapDefinition originalDefinition_;
    ColorMapDefinition acceptedDefinition_;
    QVector<ColorMapDefinition> existingDefinitions_;
    QString ignoredName_;
    QLineEdit* nameEdit_ = nullptr;
    QComboBox* colorSpaceCombo_ = nullptr;
    QPushButton* nanColorButton_ = nullptr;
    ColorMapPreviewWidget* preview_ = nullptr;
    QTableWidget* table_ = nullptr;
    QPushButton* addPointButton_ = nullptr;
    QPushButton* deletePointButton_ = nullptr;
    QColor currentNanColor_;
    bool updatingTable_ = false;
};

struct ColorMapManagerResult {
    bool modified = false;
    QString selectedColorMap;
    QVector<QPair<QString, QString>> renamedMaps; // (oldName, newName)
};

// Opens the full StreamCenter+ Color Map Manager / Editor dialog.
// If preferredName is non-empty, highlights it in the list.
ColorMapManagerResult showColorMapManagerDialog(QWidget* parent, const QString& preferredName = QString());

} // namespace coollbm::gui
