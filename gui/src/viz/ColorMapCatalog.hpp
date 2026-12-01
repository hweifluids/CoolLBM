#pragma once

#include <QColor>
#include <QImage>
#include <QJsonObject>
#include <QPixmap>
#include <QSize>
#include <QString>
#include <QStringList>
#include <QVector>

#include <vtkDiscretizableColorTransferFunction.h>
#include <vtkLookupTable.h>
#include <vtkSmartPointer.h>

class vtkDataArray;

namespace coollbm::gui {

struct ColorMapPoint {
    double x = 0.0;
    QColor color = QColor::fromRgbF(0.0, 0.0, 0.0);
};

struct ColorMapDefinition {
    QString name;
    QString colorSpace = QStringLiteral("RGB");
    QColor nanColor = QColor::fromRgbF(0.5, 0.5, 0.5);
    QVector<ColorMapPoint> points;
    QJsonObject source;
};

// Complete scientific color map catalog API (ported from StreamCenter+ V2603).
QString defaultColorMapsFilePath();
QString projectColorMapsFilePath(const QString& visualizationDirectory);
bool ensureProjectColorMapsFile(const QString& visualizationDirectory,
                                QString* errorMessage = nullptr,
                                bool* changed = nullptr);

bool loadColorMapsFile(const QString& path,
                       QVector<ColorMapDefinition>* definitions,
                       QString* errorMessage = nullptr);
bool writeColorMapsFile(const QString& path,
                        const QVector<ColorMapDefinition>& definitions,
                        QString* errorMessage = nullptr);
bool appendImportedColorMaps(const QString& projectColorMapsPath,
                             const QString& importPath,
                             QStringList* importedNames = nullptr,
                             QString* errorMessage = nullptr);

QString firstColorMapName(const QVector<ColorMapDefinition>& definitions);
const ColorMapDefinition* findColorMap(const QVector<ColorMapDefinition>& definitions, const QString& name);
QString uniqueColorMapName(const QVector<ColorMapDefinition>& definitions,
                           const QString& preferredName,
                           const QString& ignoredName = QString());
QJsonObject colorMapToJsonObject(const ColorMapDefinition& definition);

QColor sampleColorMap(const ColorMapDefinition& definition, double t);
QImage renderColorMapPreview(const ColorMapDefinition& definition, const QSize& size);
void fillLookupTable(vtkLookupTable* table,
                     const ColorMapDefinition& definition,
                     int tableSize = 256,
                     bool inverted = false);

void setActiveColorMapsFile(const QString& path);
void setActiveColorMaps(const QVector<ColorMapDefinition>& definitions,
                        const QString& sourcePath = QString());
QString activeColorMapsFile();
bool reloadActiveColorMaps(QString* errorMessage = nullptr);
QVector<ColorMapDefinition> activeColorMaps();
const ColorMapDefinition* activeColorMapByName(const QString& name);
QString activeDefaultColorMapName();

// Exact nth_element scalar/vector-component percentile helper.
// component < 0 computes vector magnitude when array has multiple components.
bool scalarArrayPercentile(vtkDataArray* array,
                           int component,
                           double percentile,
                           double* value,
                           QString* errorMessage = nullptr);

// Singleton convenience facade backed by the active color map catalog.
class ColorMapCatalog {
public:
    static ColorMapCatalog& instance();

    void ensureInitialized();
    bool activateProjectVisualizationDirectory(const QString& visualizationDirectory,
                                               QString* errorMessage = nullptr);

    QStringList names() const;
    QVector<ColorMapDefinition> definitions() const;
    bool contains(const QString& name) const;
    ColorMapDefinition definition(const QString& name) const;

    bool saveDefinitions(const QVector<ColorMapDefinition>& defs, QString* errorMessage = nullptr);
    bool importJsonFile(const QString& jsonPath, int& importedCount, QString& error, QStringList* importedNamesOut = nullptr);

    vtkSmartPointer<vtkDiscretizableColorTransferFunction> buildLut(
        const QString& name,
        double minVal,
        double maxVal,
        bool inverted = false,
        const QColor& nanOverride = QColor(),
        bool useRangeBoundsColors = false,
        const QColor& belowRangeColor = QColor(0, 0, 0),
        const QColor& aboveRangeColor = QColor(255, 255, 255)) const;

    vtkSmartPointer<vtkLookupTable> buildLookupTable(
        const QString& name,
        double minVal,
        double maxVal,
        int tableSize = 256,
        bool inverted = false) const;

    QPixmap previewPixmap(const QString& name, int width, int height) const;
    void invalidatePreviewCache();

private:
    ColorMapCatalog();
};

} // namespace coollbm::gui
