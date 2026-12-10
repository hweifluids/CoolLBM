#include "ColorMapCatalog.hpp"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QObject>
#include <QSaveFile>
#include <QStandardPaths>

#include <vtkColorTransferFunction.h>
#include <vtkDataArray.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

static void initCoolLbmColorMapResources() {
    Q_INIT_RESOURCE(resources);
}

namespace coollbm::gui {
namespace {

constexpr auto kColorMapsFileName = "ColorMaps.json";

QString normalizedPath(const QString& path) {
    return QDir::fromNativeSeparators(QDir::cleanPath(path));
}

QVector<ColorMapDefinition>& activeDefinitionsStorage() {
    static QVector<ColorMapDefinition> definitions;
    return definitions;
}

QString& activeFileStorage() {
    static QString path;
    return path;
}

QHash<QString, QPixmap>& previewCacheStorage() {
    static QHash<QString, QPixmap> cache;
    return cache;
}

bool isFinite(double value) {
    return std::isfinite(value);
}

double normalizedColorComponent(double value) {
    if (!isFinite(value)) {
        return 0.0;
    }
    if (value > 1.0 && value <= 255.0) {
        value /= 255.0;
    }
    return std::clamp(value, 0.0, 1.0);
}

QColor colorFromJsonArray(const QJsonArray& array, const QColor& fallback) {
    if (array.size() < 3) {
        return fallback;
    }
    const double red = normalizedColorComponent(array.at(0).toDouble(fallback.redF()));
    const double green = normalizedColorComponent(array.at(1).toDouble(fallback.greenF()));
    const double blue = normalizedColorComponent(array.at(2).toDouble(fallback.blueF()));
    const double alpha = array.size() >= 4
        ? normalizedColorComponent(array.at(3).toDouble(fallback.alphaF()))
        : fallback.alphaF();
    return QColor::fromRgbF(red, green, blue, alpha);
}

QJsonArray colorToJsonArray(const QColor& color) {
    QJsonArray array;
    array.append(color.redF());
    array.append(color.greenF());
    array.append(color.blueF());
    if (color.alphaF() < 1.0) {
        array.append(color.alphaF());
    }
    return array;
}

QJsonArray pointsToJsonArray(const QVector<ColorMapPoint>& points) {
    QJsonArray array;
    for (const ColorMapPoint& point : points) {
        array.append(point.x);
        array.append(point.color.redF());
        array.append(point.color.greenF());
        array.append(point.color.blueF());
    }
    return array;
}

QJsonArray colorMapArrayFromDocument(const QJsonDocument& document) {
    if (document.isArray()) {
        return document.array();
    }
    if (!document.isObject()) {
        return {};
    }

    const QJsonObject object = document.object();
    for (const QString& key : {QStringLiteral("ColorMaps"),
                               QStringLiteral("colorMaps"),
                               QStringLiteral("colormaps"),
                               QStringLiteral("Maps"),
                               QStringLiteral("maps")}) {
        if (object.value(key).isArray()) {
            return object.value(key).toArray();
        }
    }
    if (object.value(QStringLiteral("Name")).isString()
        && object.value(QStringLiteral("RGBPoints")).isArray()) {
        QJsonArray array;
        array.append(object);
        return array;
    }
    return {};
}

QByteArray stripJsonTrailingCommas(const QByteArray& input) {
    QByteArray output;
    output.reserve(input.size());

    bool inString = false;
    bool escaped = false;
    for (qsizetype index = 0; index < input.size(); ++index) {
        const char ch = input.at(index);
        if (inString) {
            output.append(ch);
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                inString = false;
            }
            continue;
        }

        if (ch == '"') {
            inString = true;
            output.append(ch);
            continue;
        }

        if (ch == ',') {
            qsizetype lookahead = index + 1;
            while (lookahead < input.size()
                   && (input.at(lookahead) == ' '
                       || input.at(lookahead) == '\t'
                       || input.at(lookahead) == '\r'
                       || input.at(lookahead) == '\n')) {
                ++lookahead;
            }
            if (lookahead < input.size()
                && (input.at(lookahead) == ']' || input.at(lookahead) == '}')) {
                continue;
            }
        }

        output.append(ch);
    }
    return output;
}

bool parseColorMapObject(const QJsonObject& object,
                         ColorMapDefinition* definition,
                         QString* errorMessage) {
    if (definition == nullptr) {
        return false;
    }

    ColorMapDefinition parsed;
    parsed.source = object;
    parsed.name = object.value(QStringLiteral("Name")).toString().trimmed();
    if (parsed.name.isEmpty()) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Color map entry is missing a non-empty Name field.");
        }
        return false;
    }

    parsed.colorSpace = object.value(QStringLiteral("ColorSpace")).toString(QStringLiteral("RGB")).trimmed();
    if (parsed.colorSpace.isEmpty()) {
        parsed.colorSpace = QStringLiteral("RGB");
    }
    parsed.nanColor = colorFromJsonArray(object.value(QStringLiteral("NanColor")).toArray(), parsed.nanColor);

    const QJsonArray rgbPoints = object.value(QStringLiteral("RGBPoints")).toArray();
    if (rgbPoints.size() < 8 || rgbPoints.size() % 4 != 0) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Color map \"%1\" has an invalid RGBPoints array.").arg(parsed.name);
        }
        return false;
    }

    for (int index = 0; index + 3 < rgbPoints.size(); index += 4) {
        const double x = rgbPoints.at(index).toDouble(std::numeric_limits<double>::quiet_NaN());
        const double r = rgbPoints.at(index + 1).toDouble(std::numeric_limits<double>::quiet_NaN());
        const double g = rgbPoints.at(index + 2).toDouble(std::numeric_limits<double>::quiet_NaN());
        const double b = rgbPoints.at(index + 3).toDouble(std::numeric_limits<double>::quiet_NaN());
        if (!isFinite(x) || !isFinite(r) || !isFinite(g) || !isFinite(b)) {
            if (errorMessage != nullptr) {
                *errorMessage = QObject::tr("Color map \"%1\" contains a non-numeric RGBPoints value.").arg(parsed.name);
            }
            return false;
        }
        ColorMapPoint point;
        point.x = x;
        point.color = QColor::fromRgbF(normalizedColorComponent(r),
                                       normalizedColorComponent(g),
                                       normalizedColorComponent(b));
        parsed.points.push_back(point);
    }

    std::stable_sort(parsed.points.begin(), parsed.points.end(), [](const ColorMapPoint& lhs, const ColorMapPoint& rhs) {
        return lhs.x < rhs.x;
    });
    if (parsed.points.size() < 2 || !(parsed.points.back().x > parsed.points.front().x)) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Color map \"%1\" needs at least two distinct control point positions.").arg(parsed.name);
        }
        return false;
    }

    *definition = parsed;
    return true;
}

void applyColorSpace(vtkColorTransferFunction* transfer, const QString& rawColorSpace) {
    if (transfer == nullptr) {
        return;
    }
    const QString colorSpace = rawColorSpace.trimmed().toLower();
    if (colorSpace.contains(QStringLiteral("ciede2000"))) {
        transfer->SetColorSpaceToLabCIEDE2000();
    } else if (colorSpace.contains(QStringLiteral("diverging"))) {
        transfer->SetColorSpaceToDiverging();
    } else if (colorSpace.contains(QStringLiteral("lab")) || colorSpace.contains(QStringLiteral("cielab"))) {
        transfer->SetColorSpaceToLab();
    } else if (colorSpace.contains(QStringLiteral("hsv"))) {
        transfer->SetColorSpaceToHSV();
    } else if (colorSpace.contains(QStringLiteral("step"))) {
        transfer->SetColorSpaceToStep();
    } else {
        transfer->SetColorSpaceToRGB();
    }
}

vtkSmartPointer<vtkColorTransferFunction> makeTransferFunction(const ColorMapDefinition& definition) {
    vtkSmartPointer<vtkColorTransferFunction> transfer = vtkSmartPointer<vtkColorTransferFunction>::New();
    applyColorSpace(transfer.GetPointer(), definition.colorSpace);
    transfer->ClampingOn();
    for (const ColorMapPoint& point : definition.points) {
        transfer->AddRGBPoint(point.x, point.color.redF(), point.color.greenF(), point.color.blueF());
    }
    return transfer;
}

QColor sampleTransfer(vtkColorTransferFunction* transfer,
                      const ColorMapDefinition& definition,
                      double t) {
    if (transfer == nullptr || definition.points.isEmpty()) {
        return QColor::fromRgbF(0.0, 0.0, 0.0);
    }
    if (definition.points.size() == 1) {
        return definition.points.front().color;
    }
    const double boundedT = std::clamp(t, 0.0, 1.0);
    const double minX = definition.points.front().x;
    const double maxX = definition.points.back().x;
    const double x = minX + boundedT * (maxX - minX);
    double rgb[3] = {0.0, 0.0, 0.0};
    transfer->GetColor(x, rgb);
    return QColor::fromRgbF(normalizedColorComponent(rgb[0]),
                            normalizedColorComponent(rgb[1]),
                            normalizedColorComponent(rgb[2]));
}

ColorMapDefinition fallbackCoolToWarm() {
    ColorMapDefinition fallback;
    fallback.name = QStringLiteral("Cool to Warm");
    fallback.colorSpace = QStringLiteral("Diverging");
    fallback.nanColor = QColor::fromRgbF(0.25, 0.0, 0.0);
    fallback.points = {
        {0.0, QColor::fromRgbF(0.231373, 0.298039, 0.752941)},
        {0.5, QColor::fromRgbF(0.865003, 0.865003, 0.865003)},
        {1.0, QColor::fromRgbF(0.705882, 0.0156863, 0.14902)}
    };
    return fallback;
}

QString fallbackUserColorMapsPath() {
    const QString dir = QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation))
                            .filePath(QStringLiteral("visualization"));
    return projectColorMapsFilePath(dir);
}

} // namespace

QString defaultColorMapsFilePath() {
    initCoolLbmColorMapResources();
    return QStringLiteral(":/coollbm/") + QString::fromLatin1(kColorMapsFileName);
}

QString projectColorMapsFilePath(const QString& visualizationDirectory) {
    return normalizedPath(QDir(visualizationDirectory).absoluteFilePath(QString::fromLatin1(kColorMapsFileName)));
}

bool ensureProjectColorMapsFile(const QString& visualizationDirectory, QString* errorMessage, bool* changed) {
    if (changed != nullptr) {
        *changed = false;
    }
    if (visualizationDirectory.trimmed().isEmpty()) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Project visualization directory is empty.");
        }
        return false;
    }

    if (!QDir().mkpath(visualizationDirectory)) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Cannot create visualization directory: %1").arg(visualizationDirectory);
        }
        return false;
    }

    const QString path = projectColorMapsFilePath(visualizationDirectory);
    const QString defaultPath = defaultColorMapsFilePath();
    if (!QFileInfo::exists(defaultPath)) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Default color map file was not found: %1").arg(defaultPath);
        }
        return false;
    }

    if (QFileInfo::exists(path)) {
        const QFileDevice::Permissions writablePermissions =
            QFile::permissions(path) | QFileDevice::WriteOwner | QFileDevice::WriteUser;
        QFile::setPermissions(path, writablePermissions);
        QVector<ColorMapDefinition> projectDefinitions;
        if (!loadColorMapsFile(path, &projectDefinitions, errorMessage)) {
            return false;
        }

        QVector<ColorMapDefinition> defaultDefinitions;
        if (!loadColorMapsFile(defaultPath, &defaultDefinitions, nullptr)) {
            return true;
        }

        bool appended = false;
        for (const ColorMapDefinition& definition : std::as_const(defaultDefinitions)) {
            if (findColorMap(projectDefinitions, definition.name) != nullptr) {
                continue;
            }
            projectDefinitions.push_back(definition);
            appended = true;
        }

        if (!appended) {
            return true;
        }
        if (!writeColorMapsFile(path, projectDefinitions, errorMessage)) {
            return false;
        }
        if (changed != nullptr) {
            *changed = true;
        }
        return true;
    }

    QVector<ColorMapDefinition> defaultDefinitions;
    if (!loadColorMapsFile(defaultPath, &defaultDefinitions, errorMessage)) {
        return false;
    }

    if (!QFile::copy(defaultPath, path)) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Cannot copy default color maps to project: %1").arg(path);
        }
        return false;
    }
    const QFileDevice::Permissions writablePermissions =
        QFile::permissions(path) | QFileDevice::WriteOwner | QFileDevice::WriteUser;
    if (!QFile::setPermissions(path, writablePermissions)) {
        QFile::remove(path);
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Cannot make the project color map file writable: %1").arg(path);
        }
        return false;
    }
    if (changed != nullptr) {
        *changed = true;
    }
    return true;
}

bool loadColorMapsFile(const QString& path,
                       QVector<ColorMapDefinition>* definitions,
                       QString* errorMessage) {
    if (definitions != nullptr) {
        definitions->clear();
    }

    QFile file(path);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Cannot open color map file %1: %2").arg(path, file.errorString());
        }
        return false;
    }

    const QByteArray contents = file.readAll();
    QJsonParseError parseError{};
    QJsonDocument document = QJsonDocument::fromJson(contents, &parseError);
    if (parseError.error != QJsonParseError::NoError) {
        QJsonParseError tolerantParseError{};
        const QByteArray repairedContents = stripJsonTrailingCommas(contents);
        const QJsonDocument repairedDocument = QJsonDocument::fromJson(repairedContents, &tolerantParseError);
        if (tolerantParseError.error == QJsonParseError::NoError) {
            document = repairedDocument;
            parseError = tolerantParseError;
        }
    }
    if (parseError.error != QJsonParseError::NoError) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Cannot parse color map file %1: %2").arg(path, parseError.errorString());
        }
        return false;
    }

    const QJsonArray array = colorMapArrayFromDocument(document);
    if (array.isEmpty()) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Color map file %1 does not contain any color map entries.").arg(path);
        }
        return false;
    }

    QVector<ColorMapDefinition> parsed;
    QStringList errors;
    for (const QJsonValue& value : array) {
        if (!value.isObject()) {
            continue;
        }
        ColorMapDefinition definition;
        QString entryError;
        if (parseColorMapObject(value.toObject(), &definition, &entryError)) {
            parsed.push_back(definition);
        } else if (!entryError.isEmpty()) {
            errors.push_back(entryError);
        }
    }

    if (parsed.isEmpty()) {
        if (errorMessage != nullptr) {
            *errorMessage = errors.isEmpty()
                ? QObject::tr("Color map file %1 did not contain a valid color map.").arg(path)
                : errors.join(QStringLiteral("\n"));
        }
        return false;
    }

    if (definitions != nullptr) {
        *definitions = parsed;
    }
    return true;
}

bool writeColorMapsFile(const QString& path,
                        const QVector<ColorMapDefinition>& definitions,
                        QString* errorMessage) {
    if (definitions.isEmpty()) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Cannot save an empty color map list.");
        }
        return false;
    }

    const QFileInfo info(path);
    if (!QDir().mkpath(info.absolutePath())) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Cannot create color map directory: %1").arg(info.absolutePath());
        }
        return false;
    }

    QJsonArray array;
    for (const ColorMapDefinition& definition : definitions) {
        array.append(colorMapToJsonObject(definition));
    }

    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Cannot write color map file %1: %2").arg(path, file.errorString());
        }
        return false;
    }
    file.write(QJsonDocument(array).toJson(QJsonDocument::Indented));
    if (!file.commit()) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Cannot commit color map file %1: %2").arg(path, file.errorString());
        }
        return false;
    }
    return true;
}

bool appendImportedColorMaps(const QString& projectColorMapsPath,
                             const QString& importPath,
                             QStringList* importedNames,
                             QString* errorMessage) {
    if (importedNames != nullptr) {
        importedNames->clear();
    }

    QVector<ColorMapDefinition> existing;
    if (QFileInfo::exists(projectColorMapsPath)
        && !loadColorMapsFile(projectColorMapsPath, &existing, errorMessage)) {
        return false;
    }

    QVector<ColorMapDefinition> imported;
    if (!loadColorMapsFile(importPath, &imported, errorMessage)) {
        return false;
    }

    for (ColorMapDefinition definition : imported) {
        definition.name = uniqueColorMapName(existing, definition.name);
        definition.source.insert(QStringLiteral("Name"), definition.name);
        existing.push_back(definition);
        if (importedNames != nullptr) {
            importedNames->push_back(definition.name);
        }
    }

    return writeColorMapsFile(projectColorMapsPath, existing, errorMessage);
}

QString firstColorMapName(const QVector<ColorMapDefinition>& definitions) {
    return definitions.isEmpty() ? QString() : definitions.front().name;
}

const ColorMapDefinition* findColorMap(const QVector<ColorMapDefinition>& definitions, const QString& name) {
    const QString trimmed = name.trimmed();
    if (trimmed.isEmpty()) {
        return nullptr;
    }
    for (const ColorMapDefinition& definition : definitions) {
        if (definition.name.compare(trimmed, Qt::CaseInsensitive) == 0) {
            return &definition;
        }
    }
    return nullptr;
}

QString uniqueColorMapName(const QVector<ColorMapDefinition>& definitions,
                           const QString& preferredName,
                           const QString& ignoredName) {
    const QString base = preferredName.trimmed().isEmpty()
        ? QObject::tr("Color map")
        : preferredName.trimmed();
    auto exists = [&](const QString& candidate) {
        if (!ignoredName.trimmed().isEmpty()
            && candidate.compare(ignoredName.trimmed(), Qt::CaseInsensitive) == 0) {
            return false;
        }
        return findColorMap(definitions, candidate) != nullptr;
    };

    if (!exists(base)) {
        return base;
    }

    int suffix = 2;
    while (true) {
        const QString candidate = QStringLiteral("%1 (%2)").arg(base).arg(suffix++);
        if (!exists(candidate)) {
            return candidate;
        }
    }
}

QJsonObject colorMapToJsonObject(const ColorMapDefinition& definition) {
    QJsonObject object = definition.source;
    object.insert(QStringLiteral("Name"), definition.name);
    object.insert(QStringLiteral("ColorSpace"), definition.colorSpace.trimmed().isEmpty()
                      ? QStringLiteral("RGB")
                      : definition.colorSpace.trimmed());
    object.insert(QStringLiteral("NanColor"), colorToJsonArray(definition.nanColor));
    object.insert(QStringLiteral("RGBPoints"), pointsToJsonArray(definition.points));
    return object;
}

QColor sampleColorMap(const ColorMapDefinition& definition, double t) {
    if (definition.points.isEmpty()) {
        return QColor::fromRgbF(0.0, 0.0, 0.0);
    }
    vtkSmartPointer<vtkColorTransferFunction> transfer = makeTransferFunction(definition);
    return sampleTransfer(transfer.GetPointer(), definition, t);
}

QImage renderColorMapPreview(const ColorMapDefinition& definition, const QSize& size) {
    const QSize boundedSize(std::max(1, size.width()), std::max(1, size.height()));
    QImage image(boundedSize, QImage::Format_ARGB32_Premultiplied);
    if (definition.points.isEmpty()) {
        image.fill(QColor(128, 128, 128).rgba());
        return image;
    }

    vtkSmartPointer<vtkColorTransferFunction> transfer = makeTransferFunction(definition);
    for (int x = 0; x < image.width(); ++x) {
        const double t = image.width() <= 1 ? 0.0 : static_cast<double>(x) / static_cast<double>(image.width() - 1);
        const QColor color = sampleTransfer(transfer.GetPointer(), definition, t);
        for (int y = 0; y < image.height(); ++y) {
            image.setPixelColor(x, y, color);
        }
    }
    return image;
}

void fillLookupTable(vtkLookupTable* table,
                     const ColorMapDefinition& definition,
                     int tableSize,
                     bool inverted) {
    if (table == nullptr) {
        return;
    }
    const int boundedSize = std::max(2, tableSize);
    table->SetNumberOfTableValues(boundedSize);
    table->SetTableRange(0.0, 1.0);
    vtkSmartPointer<vtkColorTransferFunction> transfer = makeTransferFunction(definition);
    for (int index = 0; index < boundedSize; ++index) {
        double t = boundedSize <= 1 ? 0.0 : static_cast<double>(index) / static_cast<double>(boundedSize - 1);
        if (inverted) {
            t = 1.0 - t;
        }
        const QColor color = sampleTransfer(transfer.GetPointer(), definition, t);
        table->SetTableValue(index, color.redF(), color.greenF(), color.blueF(), 1.0);
    }
    table->SetNanColor(definition.nanColor.redF(),
                       definition.nanColor.greenF(),
                       definition.nanColor.blueF(),
                       definition.nanColor.alphaF());
    table->Build();
}

void setActiveColorMapsFile(const QString& path) {
    activeFileStorage() = normalizedPath(path);
    previewCacheStorage().clear();
    reloadActiveColorMaps(nullptr);
}

void setActiveColorMaps(const QVector<ColorMapDefinition>& definitions,
                        const QString& sourcePath) {
    activeFileStorage() = normalizedPath(sourcePath);
    activeDefinitionsStorage() = definitions;
    previewCacheStorage().clear();
}

QString activeColorMapsFile() {
    return activeFileStorage();
}

bool reloadActiveColorMaps(QString* errorMessage) {
    activeDefinitionsStorage().clear();
    previewCacheStorage().clear();
    const QString path = activeFileStorage();
    if (path.trimmed().isEmpty()) {
        return loadColorMapsFile(defaultColorMapsFilePath(), &activeDefinitionsStorage(), errorMessage);
    }
    if (loadColorMapsFile(path, &activeDefinitionsStorage(), errorMessage)) {
        return true;
    }
    return loadColorMapsFile(defaultColorMapsFilePath(), &activeDefinitionsStorage(), nullptr);
}

QVector<ColorMapDefinition> activeColorMaps() {
    if (activeDefinitionsStorage().isEmpty()) {
        ColorMapCatalog::instance().ensureInitialized();
    }
    return activeDefinitionsStorage();
}

const ColorMapDefinition* activeColorMapByName(const QString& name) {
    if (activeDefinitionsStorage().isEmpty()) {
        ColorMapCatalog::instance().ensureInitialized();
    }
    return findColorMap(activeDefinitionsStorage(), name);
}

QString activeDefaultColorMapName() {
    if (activeDefinitionsStorage().isEmpty()) {
        ColorMapCatalog::instance().ensureInitialized();
    }
    return firstColorMapName(activeDefinitionsStorage());
}

bool scalarArrayPercentile(vtkDataArray* array,
                           int component,
                           double percentile,
                           double* value,
                           QString* errorMessage) {
    if (value == nullptr) {
        if (errorMessage != nullptr) {
            *errorMessage = QStringLiteral("Internal error: percentile output pointer is null.");
        }
        return false;
    }
    if (!std::isfinite(percentile) || percentile < 0.0 || percentile > 100.0) {
        if (errorMessage != nullptr) {
            *errorMessage = QStringLiteral("Percentile must be a finite value in the range [0, 100].");
        }
        return false;
    }
    if (array == nullptr) {
        if (errorMessage != nullptr) {
            *errorMessage = QStringLiteral("Cannot compute a percentile without a scalar array.");
        }
        return false;
    }

    const int numComp = array->GetNumberOfComponents();
    if (numComp <= 0) {
        if (errorMessage != nullptr) {
            *errorMessage = QStringLiteral("Scalar array has zero components.");
        }
        return false;
    }

    const vtkIdType tupleCount = array->GetNumberOfTuples();
    std::vector<double> finiteValues;
    try {
        if (tupleCount > 0) {
            finiteValues.reserve(static_cast<std::size_t>(tupleCount));
        }
        for (vtkIdType tupleIndex = 0; tupleIndex < tupleCount; ++tupleIndex) {
            double sample = 0.0;
            if (numComp > 1 && component < 0) {
                double sumSq = 0.0;
                for (int c = 0; c < numComp; ++c) {
                    const double v = array->GetComponent(tupleIndex, c);
                    sumSq += v * v;
                }
                sample = std::sqrt(sumSq);
            } else {
                const int c = std::clamp(component, 0, numComp - 1);
                sample = array->GetComponent(tupleIndex, c);
            }
            if (std::isfinite(sample)) {
                finiteValues.push_back(sample);
            }
        }
    } catch (const std::exception&) {
        if (errorMessage != nullptr) {
            *errorMessage = QStringLiteral("Unable to allocate memory for exact percentile calculation.");
        }
        return false;
    }

    if (finiteValues.empty()) {
        if (errorMessage != nullptr) {
            *errorMessage = QStringLiteral("Scalar field contains no finite values for percentile calculation.");
        }
        return false;
    }

    const double rank = (percentile / 100.0) * static_cast<double>(finiteValues.size() - 1);
    const std::size_t lowerIndex = static_cast<std::size_t>(std::floor(rank));
    const std::size_t upperIndex = static_cast<std::size_t>(std::ceil(rank));
    const double fraction = rank - static_cast<double>(lowerIndex);
    auto lowerIt = finiteValues.begin() + static_cast<std::vector<double>::difference_type>(lowerIndex);
    std::nth_element(finiteValues.begin(), lowerIt, finiteValues.end());
    const double lowerValue = *lowerIt;
    if (upperIndex == lowerIndex) {
        *value = lowerValue;
        return true;
    }
    auto upperIt = finiteValues.begin() + static_cast<std::vector<double>::difference_type>(upperIndex);
    std::nth_element(finiteValues.begin(), upperIt, finiteValues.end());
    *value = lowerValue * (1.0 - fraction) + *upperIt * fraction;
    return true;
}

ColorMapCatalog::ColorMapCatalog() {
    ensureInitialized();
}

ColorMapCatalog& ColorMapCatalog::instance() {
    static ColorMapCatalog catalog;
    return catalog;
}

void ColorMapCatalog::ensureInitialized() {
    if (!activeDefinitionsStorage().isEmpty()) {
        return;
    }
    QString err;
    if (!loadColorMapsFile(defaultColorMapsFilePath(), &activeDefinitionsStorage(), &err)
        || activeDefinitionsStorage().isEmpty()) {
        activeDefinitionsStorage().push_back(fallbackCoolToWarm());
    }
}

bool ColorMapCatalog::activateProjectVisualizationDirectory(const QString& visualizationDirectory,
                                                            QString* errorMessage) {
    if (visualizationDirectory.trimmed().isEmpty()) {
        activeFileStorage().clear();
        return reloadActiveColorMaps(errorMessage);
    }
    if (!ensureProjectColorMapsFile(visualizationDirectory, errorMessage, nullptr)) {
        return false;
    }
    setActiveColorMapsFile(projectColorMapsFilePath(visualizationDirectory));
    return !activeDefinitionsStorage().isEmpty();
}

QStringList ColorMapCatalog::names() const {
    const QVector<ColorMapDefinition> defs = activeColorMaps();
    QStringList out;
    out.reserve(defs.size());
    for (const auto& m : defs) {
        out.append(m.name);
    }
    return out;
}

QVector<ColorMapDefinition> ColorMapCatalog::definitions() const {
    return activeColorMaps();
}

bool ColorMapCatalog::contains(const QString& name) const {
    return activeColorMapByName(name) != nullptr;
}

ColorMapDefinition ColorMapCatalog::definition(const QString& name) const {
    if (const ColorMapDefinition* found = activeColorMapByName(name)) {
        return *found;
    }
    const QVector<ColorMapDefinition> defs = activeColorMaps();
    return defs.isEmpty() ? fallbackCoolToWarm() : defs.front();
}

bool ColorMapCatalog::saveDefinitions(const QVector<ColorMapDefinition>& defs, QString* errorMessage) {
    if (defs.isEmpty()) {
        if (errorMessage != nullptr) {
            *errorMessage = QObject::tr("Cannot save an empty color map list.");
        }
        return false;
    }
    QString targetPath = activeColorMapsFile();
    if (targetPath.trimmed().isEmpty() || targetPath.startsWith(QLatin1Char(':'))) {
        targetPath = fallbackUserColorMapsPath();
    }
    if (!writeColorMapsFile(targetPath, defs, errorMessage)) {
        return false;
    }
    setActiveColorMaps(defs, targetPath);
    return true;
}

bool ColorMapCatalog::importJsonFile(const QString& jsonPath,
                                     int& importedCount,
                                     QString& error,
                                     QStringList* importedNamesOut) {
    importedCount = 0;
    QString targetPath = activeColorMapsFile();
    if (targetPath.trimmed().isEmpty() || targetPath.startsWith(QLatin1Char(':'))) {
        targetPath = fallbackUserColorMapsPath();
        const QString vizDir = QFileInfo(targetPath).absolutePath();
        ensureProjectColorMapsFile(vizDir, nullptr, nullptr);
    }

    QStringList importedNames;
    if (!appendImportedColorMaps(targetPath, jsonPath, &importedNames, &error)) {
        return false;
    }
    setActiveColorMapsFile(targetPath);
    importedCount = importedNames.size();
    if (importedNamesOut != nullptr) {
        *importedNamesOut = importedNames;
    }
    return importedCount > 0;
}

vtkSmartPointer<vtkDiscretizableColorTransferFunction> ColorMapCatalog::buildLut(
    const QString& name,
    double minVal,
    double maxVal,
    bool inverted,
    const QColor& nanOverride,
    bool useRangeBoundsColors,
    const QColor& belowRangeColor,
    const QColor& aboveRangeColor) const {
    const ColorMapDefinition def = definition(name);
    auto lut = vtkSmartPointer<vtkDiscretizableColorTransferFunction>::New();
    applyColorSpace(lut.GetPointer(), def.colorSpace);
    lut->ClampingOn();

    if (!std::isfinite(minVal) || !std::isfinite(maxVal) || maxVal <= minVal) {
        if (!std::isfinite(minVal)) minVal = 0.0;
        maxVal = minVal + 1.0e-6;
    }
    const double span = maxVal - minVal;
    const double ptMin = def.points.isEmpty() ? 0.0 : def.points.front().x;
    const double ptMax = def.points.isEmpty() ? 1.0 : def.points.back().x;
    const double ptSpan = (ptMax > ptMin) ? (ptMax - ptMin) : 1.0;

    for (const auto& s : def.points) {
        const double normT = std::clamp((s.x - ptMin) / ptSpan, 0.0, 1.0);
        const double t = inverted ? (1.0 - normT) : normT;
        lut->AddRGBPoint(minVal + t * span, s.color.redF(), s.color.greenF(), s.color.blueF());
    }

    const QColor effectiveNan = nanOverride.isValid()
        ? nanOverride
        : (def.nanColor.isValid() ? def.nanColor : QColor(128, 128, 128));
    lut->SetNanColor(effectiveNan.redF(), effectiveNan.greenF(), effectiveNan.blueF());
    lut->SetUseBelowRangeColor(useRangeBoundsColors ? 1 : 0);
    lut->SetUseAboveRangeColor(useRangeBoundsColors ? 1 : 0);
    if (belowRangeColor.isValid()) {
        lut->SetBelowRangeColor(belowRangeColor.redF(), belowRangeColor.greenF(), belowRangeColor.blueF());
    }
    if (aboveRangeColor.isValid()) {
        lut->SetAboveRangeColor(aboveRangeColor.redF(), aboveRangeColor.greenF(), aboveRangeColor.blueF());
    }
    lut->Build();
    return lut;
}

vtkSmartPointer<vtkLookupTable> ColorMapCatalog::buildLookupTable(
    const QString& name,
    double minVal,
    double maxVal,
    int tableSize,
    bool inverted) const {
    const ColorMapDefinition def = definition(name);
    auto table = vtkSmartPointer<vtkLookupTable>::New();
    fillLookupTable(table.GetPointer(), def, tableSize, inverted);
    if (!std::isfinite(minVal) || !std::isfinite(maxVal) || maxVal <= minVal) {
        if (!std::isfinite(minVal)) minVal = 0.0;
        maxVal = minVal + 1.0e-6;
    }
    table->SetTableRange(minVal, maxVal);
    table->Build();
    return table;
}

QPixmap ColorMapCatalog::previewPixmap(const QString& name, int width, int height) const {
    const int w = std::max(16, width);
    const int h = std::max(8, height);
    const QString key = QStringLiteral("%1|%2x%3").arg(name.toLower()).arg(w).arg(h);
    auto& cache = previewCacheStorage();
    if (const auto it = cache.constFind(key); it != cache.constEnd()) {
        return it.value();
    }
    const ColorMapDefinition def = definition(name);
    const QPixmap pm = QPixmap::fromImage(renderColorMapPreview(def, QSize(w, h)));
    if (cache.size() > 1024) {
        cache.clear();
    }
    cache.insert(key, pm);
    return pm;
}

void ColorMapCatalog::invalidatePreviewCache() {
    previewCacheStorage().clear();
}

} // namespace coollbm::gui
