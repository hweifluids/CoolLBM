#include "SimulationModel.hpp"

#include "box_nesting_plan.hpp"

#include <QJsonArray>
#include <QUuid>

#include <algorithm>
#include <cmath>

namespace coollbm::gui {

namespace {

QJsonArray vec3ToJson(const std::array<double, 3>& v) {
    return QJsonArray{v[0], v[1], v[2]};
}

std::array<double, 3> vec3FromJson(const QJsonValue& val, const std::array<double, 3>& fallback) {
    if (!val.isArray()) return fallback;
    const QJsonArray a = val.toArray();
    if (a.size() != 3) return fallback;
    return {a[0].toDouble(fallback[0]), a[1].toDouble(fallback[1]), a[2].toDouble(fallback[2])};
}

QString newId() {
    return QUuid::createUuid().toString(QUuid::WithoutBraces).left(12);
}

QJsonArray stringListToJson(const QStringList& list) {
    QJsonArray arr;
    for (const QString& s : list) arr.append(s);
    return arr;
}

QStringList stringListFromJson(const QJsonValue& val) {
    QStringList out;
    for (const QJsonValue& v : val.toArray()) {
        const QString s = v.toString().trimmed();
        if (!s.isEmpty()) out.append(s);
    }
    return out;
}

} // namespace

QString derivedPartKindName(const DerivedPartKind kind) {
    switch (kind) {
    case DerivedPartKind::PlaneSection:   return QStringLiteral("Plane Section");
    case DerivedPartKind::Clip:           return QStringLiteral("Clip");
    case DerivedPartKind::BoxThreshold:   return QStringLiteral("Box Threshold");
    case DerivedPartKind::Isosurface:     return QStringLiteral("Isosurface");
    case DerivedPartKind::StreamlinePart: return QStringLiteral("Streamline");
    }
    return QStringLiteral("Plane Section");
}

DerivedPartKind derivedPartKindFromName(const QString& name) {
    const QString k = name.trimmed().toLower();
    if (k == "clip") return DerivedPartKind::Clip;
    if (k == "box threshold" || k == "boxthreshold" || k == "boxcrop") return DerivedPartKind::BoxThreshold;
    if (k == "isosurface") return DerivedPartKind::Isosurface;
    if (k == "streamline" || k == "streamlinepart") return DerivedPartKind::StreamlinePart;
    return DerivedPartKind::PlaneSection;
}

QString displayerKindName(const DisplayerKind kind) {
    switch (kind) {
    case DisplayerKind::Outline:    return QStringLiteral("Outline");
    case DisplayerKind::Geometry:   return QStringLiteral("Geometry");
    case DisplayerKind::Scalar:     return QStringLiteral("Scalar");
    case DisplayerKind::Vector:     return QStringLiteral("Vector");
    case DisplayerKind::Streamline: return QStringLiteral("Streamline");
    case DisplayerKind::SurfaceLic: return QStringLiteral("Surface LIC");
    case DisplayerKind::Volume:     return QStringLiteral("Volume");
    case DisplayerKind::Particle:   return QStringLiteral("Particle");
    }
    return QStringLiteral("Geometry");
}

DisplayerKind displayerKindFromName(const QString& name) {
    const QString k = name.trimmed().toLower();
    if (k == "outline") return DisplayerKind::Outline;
    if (k == "scalar") return DisplayerKind::Scalar;
    if (k == "vector") return DisplayerKind::Vector;
    if (k == "streamline") return DisplayerKind::Streamline;
    if (k == "surface lic" || k == "surfacelic") return DisplayerKind::SurfaceLic;
    if (k == "volume") return DisplayerKind::Volume;
    if (k == "particle" || k == "particlecloud") return DisplayerKind::Particle;
    return DisplayerKind::Geometry;
}

QString representationName(const SurfaceRepresentation rep) {
    switch (rep) {
    case SurfaceRepresentation::Surface:          return QStringLiteral("Surface");
    case SurfaceRepresentation::Wireframe:        return QStringLiteral("Wireframe");
    case SurfaceRepresentation::SurfaceWithEdges: return QStringLiteral("Surface With Edges");
    case SurfaceRepresentation::Points:           return QStringLiteral("Points");
    }
    return QStringLiteral("Surface");
}

SurfaceRepresentation representationFromName(const QString& name) {
    const QString k = name.trimmed().toLower();
    if (k == "wireframe") return SurfaceRepresentation::Wireframe;
    if (k == "surface with edges" || k == "surfacewithedges") return SurfaceRepresentation::SurfaceWithEdges;
    if (k == "points") return SurfaceRepresentation::Points;
    return SurfaceRepresentation::Surface;
}

QString plotKindName(const PlotKind kind) {
    switch (kind) {
    case PlotKind::Residuals:    return QStringLiteral("Residuals");
    case PlotKind::Forces:       return QStringLiteral("Aerodynamic Forces");
    case PlotKind::Energy:       return QStringLiteral("Energy & Mass");
    case PlotKind::Performance:  return QStringLiteral("Performance");
    case PlotKind::ProbeMonitor:        return QStringLiteral("Monitor Plot");
    case PlotKind::XYProfile:           return QStringLiteral("XY Plot");
    case PlotKind::AcousticSignal:      return QStringLiteral("Acoustic Signal");
    case PlotKind::AcousticSpectrum:    return QStringLiteral("Acoustic Spectrum");
    case PlotKind::AcousticDirectivity: return QStringLiteral("Acoustic Directivity");
    }
    return QStringLiteral("Monitor Plot");
}

PlotKind plotKindFromName(const QString& name) {
    const QString k = name.trimmed().toLower();
    if (k == "residuals") return PlotKind::Residuals;
    if (k == "forces" || k == "aerodynamic forces" || k == "force") return PlotKind::Forces;
    if (k == "energy" || k == "energy & mass" || k == "energy and mass") return PlotKind::Energy;
    if (k == "performance") return PlotKind::Performance;
    if (k == "xy plot" || k == "xyprofile") return PlotKind::XYProfile;
    if (k == "acoustic signal" || k == "acousticsignal") return PlotKind::AcousticSignal;
    if (k == "acoustic spectrum" || k == "acousticspectrum") return PlotKind::AcousticSpectrum;
    if (k == "acoustic directivity" || k == "acousticdirectivity") return PlotKind::AcousticDirectivity;
    return PlotKind::ProbeMonitor;
}

QString reportKindName(const ReportKind kind) {
    switch (kind) {
    case ReportKind::SurfaceAverage:    return QStringLiteral("Surface Average");
    case ReportKind::SurfaceIntegral:   return QStringLiteral("Surface Integral");
    case ReportKind::MassFlowRate:      return QStringLiteral("Mass Flow Rate");
    case ReportKind::VolumeAverage:     return QStringLiteral("Volume Average");
    case ReportKind::VolumeMinMax:      return QStringLiteral("Volume Min/Max");
    case ReportKind::ForceCoefficients: return QStringLiteral("Force Coefficients");
    }
    return QStringLiteral("Volume Average");
}

ReportKind reportKindFromName(const QString& name) {
    const QString k = name.trimmed().toLower();
    if (k == "surface average" || k == "surfaceaverage") return ReportKind::SurfaceAverage;
    if (k == "surface integral" || k == "surfaceintegral") return ReportKind::SurfaceIntegral;
    if (k == "mass flow rate" || k == "massflowrate" || k == "mass flow") return ReportKind::MassFlowRate;
    if (k == "volume min/max" || k == "volumeminmax") return ReportKind::VolumeMinMax;
    if (k == "force coefficients" || k == "forcecoefficients" || k == "aerodynamics") return ReportKind::ForceCoefficients;
    return ReportKind::VolumeAverage;
}

QJsonObject DerivedPartSpec::toJson() const {
    QJsonObject o;
    o["id"] = id.isEmpty() ? newId() : id;
    o["name"] = name;
    o["kind"] = derivedPartKindName(kind);
    o["planeOrigin"] = vec3ToJson(planeOrigin);
    o["planeNormal"] = vec3ToJson(planeNormal);
    o["clipInvert"] = clipInvert;
    o["interactivePlane"] = interactivePlane;
    o["boxMin"] = vec3ToJson(boxMin);
    o["boxMax"] = vec3ToJson(boxMax);
    o["interactiveBox"] = interactiveBox;
    o["isoField"] = isoField;
    o["isoComponent"] = isoComponent;
    QJsonArray isos;
    for (double v : isoValues) isos.append(v);
    o["isoValues"] = isos;
    o["autoP90Iso"] = autoP90Iso;
    o["vectorField"] = vectorField;
    o["seedStart"] = vec3ToJson(seedStart);
    o["seedEnd"] = vec3ToJson(seedEnd);
    o["seedCount"] = seedCount;
    o["integrationDirection"] = integrationDirection;
    o["maxPropagation"] = maxPropagation;
    o["interactiveLine"] = interactiveLine;
    return o;
}

DerivedPartSpec DerivedPartSpec::fromJson(const QJsonObject& o) {
    DerivedPartSpec d;
    d.id = o["id"].toString(newId());
    d.name = o["name"].toString(QStringLiteral("Derived Part"));
    d.kind = derivedPartKindFromName(o["kind"].toString());
    d.planeOrigin = vec3FromJson(o["planeOrigin"], d.planeOrigin);
    d.planeNormal = vec3FromJson(o["planeNormal"], d.planeNormal);
    d.clipInvert = o["clipInvert"].toBool(false);
    d.interactivePlane = o["interactivePlane"].toBool(false);
    d.boxMin = vec3FromJson(o["boxMin"], d.boxMin);
    d.boxMax = vec3FromJson(o["boxMax"], d.boxMax);
    d.interactiveBox = o["interactiveBox"].toBool(false);
    d.isoField = o["isoField"].toString(QStringLiteral("velocity"));
    d.isoComponent = o["isoComponent"].toInt(-1);
    for (const QJsonValue& iv : o["isoValues"].toArray()) d.isoValues.push_back(iv.toDouble());
    d.autoP90Iso = o["autoP90Iso"].toBool(true);
    d.vectorField = o["vectorField"].toString(QStringLiteral("velocity"));
    d.seedStart = vec3FromJson(o["seedStart"], d.seedStart);
    d.seedEnd = vec3FromJson(o["seedEnd"], d.seedEnd);
    d.seedCount = std::clamp(o["seedCount"].toInt(24), 2, 512);
    d.integrationDirection = std::clamp(o["integrationDirection"].toInt(0), 0, 2);
    d.maxPropagation = o["maxPropagation"].toDouble(0.0);
    d.interactiveLine = o["interactiveLine"].toBool(false);
    return d;
}

QJsonObject DisplayerSpec::toJson() const {
    QJsonObject o;
    o["id"] = id.isEmpty() ? newId() : id;
    o["name"] = name;
    o["kind"] = displayerKindName(kind);
    o["visible"] = visible;
    o["partRefs"] = stringListToJson(partRefs);
    o["representation"] = representationName(representation);
    o["fieldFunction"] = fieldFunction;
    o["component"] = component;
    o["colorMap"] = colorMap;
    o["invertColorMap"] = invertColorMap;
    o["autoRange"] = autoRange;
    o["rangeMin"] = rangeMin;
    o["rangeMax"] = rangeMax;
    o["bandedContour"] = bandedContour;
    o["contourLevels"] = contourLevels;
    o["opacity"] = opacity;
    o["solidColorMode"] = solidColorMode;
    o["solidColor"] = solidColor.name(QColor::HexArgb);
    o["showColorBar"] = showColorBar;
    o["legend"] = legend.toJson();
    o["colorByBoundaryType"] = colorByBoundaryType;
    o["showNestingPlanes"] = showNestingPlanes;
    o["showProbes"] = showProbes;
    o["showAcoustics"] = showAcoustics;
    o["glyphScale"] = glyphScale;
    o["glyphStride"] = glyphStride;
    o["tubeRadius"] = tubeRadius;
    o["licSteps"] = licSteps;
    o["licStepSize"] = licStepSize;
    o["volumeOpacityScale"] = volumeOpacityScale;
    o["particlePointSize"] = particlePointSize;
    return o;
}

DisplayerSpec DisplayerSpec::fromJson(const QJsonObject& o) {
    DisplayerSpec d;
    d.id = o["id"].toString(newId());
    d.name = o["name"].toString(QStringLiteral("Displayer"));
    d.kind = displayerKindFromName(o["kind"].toString());
    d.visible = o["visible"].toBool(true);
    d.partRefs = stringListFromJson(o["partRefs"]);
    d.representation = representationFromName(o["representation"].toString());
    d.fieldFunction = o["fieldFunction"].toString(QStringLiteral("velocity"));
    d.component = o["component"].toInt(-1);
    d.colorMap = o["colorMap"].toString(QStringLiteral("Cool to Warm"));
    d.invertColorMap = o["invertColorMap"].toBool(false);
    d.autoRange = o["autoRange"].toBool(true);
    d.rangeMin = o["rangeMin"].toDouble(0.0);
    d.rangeMax = o["rangeMax"].toDouble(1.0);
    d.bandedContour = o["bandedContour"].toBool(false);
    d.contourLevels = std::clamp(o["contourLevels"].toInt(16), 2, 128);
    d.opacity = std::clamp(o["opacity"].toDouble(1.0), 0.02, 1.0);
    d.solidColorMode = o["solidColorMode"].toBool(false);
    d.solidColor = QColor(o["solidColor"].toString(QStringLiteral("#8ea4b4")));
    d.showColorBar = o["showColorBar"].toBool(true);
    if (o["legend"].isObject()) {
        d.legend = LegendOptions::fromJson(o["legend"].toObject(), d.legend);
    }
    d.colorByBoundaryType = o["colorByBoundaryType"].toBool(true);
    d.showNestingPlanes = o["showNestingPlanes"].toBool(true);
    d.showProbes = o["showProbes"].toBool(false);
    d.showAcoustics = o["showAcoustics"].toBool(true);
    d.glyphScale = o["glyphScale"].toDouble(1.0);
    d.glyphStride = std::clamp(o["glyphStride"].toInt(6), 1, 256);
    d.tubeRadius = o["tubeRadius"].toDouble(0.0);
    d.licSteps = std::clamp(o["licSteps"].toInt(20), 4, 100);
    d.licStepSize = o["licStepSize"].toDouble(1.0);
    d.volumeOpacityScale = std::clamp(o["volumeOpacityScale"].toDouble(0.25), 0.02, 1.0);
    d.particlePointSize = std::clamp(o["particlePointSize"].toDouble(4.0), 1.0, 24.0);
    return d;
}

QJsonObject CameraPreset::toJson() const {
    QJsonObject o;
    o["name"] = name;
    o["position"] = vec3ToJson(position);
    o["focalPoint"] = vec3ToJson(focalPoint);
    o["viewUp"] = vec3ToJson(viewUp);
    o["viewAngle"] = viewAngle;
    o["parallelProjection"] = parallelProjection;
    o["parallelScale"] = parallelScale;
    return o;
}

CameraPreset CameraPreset::fromJson(const QJsonObject& o) {
    CameraPreset c;
    c.name = o["name"].toString(QStringLiteral("View"));
    c.position = vec3FromJson(o["position"], c.position);
    c.focalPoint = vec3FromJson(o["focalPoint"], c.focalPoint);
    c.viewUp = vec3FromJson(o["viewUp"], c.viewUp);
    c.viewAngle = o["viewAngle"].toDouble(30.0);
    c.parallelProjection = o["parallelProjection"].toBool(false);
    c.parallelScale = o["parallelScale"].toDouble(1.0);
    return c;
}

QJsonObject SceneVisualSettings::toJson() const {
    QJsonObject o;
    o["backgroundTop"] = backgroundTop.name(QColor::HexRgb);
    o["backgroundBottom"] = backgroundBottom.name(QColor::HexRgb);
    o["useGradientBackground"] = useGradientBackground;
    o["showOrientationAxes"] = showOrientationAxes;
    o["showCoordinateGrid"] = showCoordinateGrid;
    o["lightingMode"] = lightingMode;
    o["pbrMetallic"] = pbrMetallic;
    o["pbrRoughness"] = pbrRoughness;
    o["osprayEnabled"] = osprayEnabled;
    o["ospraySamples"] = ospraySamples;
    o["osprayDenoiser"] = osprayDenoiser;
    return o;
}

SceneVisualSettings SceneVisualSettings::fromJson(const QJsonObject& o) {
    SceneVisualSettings v;
    v.backgroundTop = QColor(o["backgroundTop"].toString(QStringLiteral("#cfd8e2")));
    v.backgroundBottom = QColor(o["backgroundBottom"].toString(QStringLiteral("#f5f7fa")));
    v.useGradientBackground = o["useGradientBackground"].toBool(true);
    v.showOrientationAxes = o["showOrientationAxes"].toBool(true);
    v.showCoordinateGrid = o["showCoordinateGrid"].toBool(false);
    v.lightingMode = o["lightingMode"].toString(QStringLiteral("Headlight"));
    v.pbrMetallic = o["pbrMetallic"].toDouble(0.06);
    v.pbrRoughness = o["pbrRoughness"].toDouble(0.48);
    v.osprayEnabled = o["osprayEnabled"].toBool(false);
    v.ospraySamples = std::clamp(o["ospraySamples"].toInt(8), 1, 256);
    v.osprayDenoiser = o["osprayDenoiser"].toBool(true);
    return v;
}

SceneSpec SceneSpec::createGeometryScene(const QString& name) {
    SceneSpec s;
    s.id = newId();
    s.name = name;

    DisplayerSpec outline;
    outline.id = newId();
    outline.name = QStringLiteral("Outline 1");
    outline.kind = DisplayerKind::Outline;
    outline.partRefs = {QStringLiteral("domain_outline"), QStringLiteral("nesting")};
    s.displayers.append(outline);

    DisplayerSpec geom;
    geom.id = newId();
    geom.name = QStringLiteral("Geometry 1");
    geom.kind = DisplayerKind::Geometry;
    geom.partRefs = {QStringLiteral("boundaries"), QStringLiteral("geometries")};
    geom.colorByBoundaryType = true;
    geom.showNestingPlanes = true;
    geom.showProbes = false;
    geom.opacity = 1.0;
    s.displayers.append(geom);
    return s;
}

SceneSpec SceneSpec::createScalarScene(const QString& name, const QString& field, const QStringList& partRefs) {
    SceneSpec s;
    s.id = newId();
    s.name = name;

    DisplayerSpec outline;
    outline.id = newId();
    outline.name = QStringLiteral("Outline 1");
    outline.kind = DisplayerKind::Outline;
    outline.partRefs = {QStringLiteral("domain_outline")};
    s.displayers.append(outline);

    DisplayerSpec scalar;
    scalar.id = newId();
    scalar.name = QStringLiteral("Scalar 1");
    scalar.kind = DisplayerKind::Scalar;
    scalar.fieldFunction = field;
    scalar.partRefs = partRefs.isEmpty() ? QStringList{QStringLiteral("domain_surface")} : partRefs;
    scalar.colorMap = QStringLiteral("Cool to Warm");
    scalar.showColorBar = true;
    s.displayers.append(scalar);
    return s;
}

SceneSpec SceneSpec::createVectorScene(const QString& name, const QStringList& partRefs) {
    SceneSpec s;
    s.id = newId();
    s.name = name;

    DisplayerSpec outline;
    outline.id = newId();
    outline.name = QStringLiteral("Outline 1");
    outline.kind = DisplayerKind::Outline;
    outline.partRefs = {QStringLiteral("domain_outline")};
    s.displayers.append(outline);

    DisplayerSpec vec;
    vec.id = newId();
    vec.name = QStringLiteral("Vector 1");
    vec.kind = DisplayerKind::Vector;
    vec.fieldFunction = QStringLiteral("velocity");
    vec.partRefs = partRefs.isEmpty() ? QStringList{QStringLiteral("domain_surface")} : partRefs;
    vec.colorMap = QStringLiteral("Viridis");
    vec.showColorBar = true;
    s.displayers.append(vec);
    return s;
}

SceneSpec SceneSpec::createEmptyScene(const QString& name) {
    SceneSpec s;
    s.id = newId();
    s.name = name;
    return s;
}

QJsonObject SceneSpec::toJson() const {
    QJsonObject o;
    o["id"] = id.isEmpty() ? newId() : id;
    o["name"] = name;
    QJsonArray disps;
    for (const auto& d : displayers) disps.append(d.toJson());
    o["displayers"] = disps;
    o["attributes"] = attributes.toJson();
    o["currentView"] = currentView.toJson();
    o["hasSavedView"] = hasSavedView;
    return o;
}

SceneSpec SceneSpec::fromJson(const QJsonObject& o) {
    SceneSpec s;
    s.id = o["id"].toString(newId());
    s.name = o["name"].toString(QStringLiteral("Scene"));
    for (const QJsonValue& v : o["displayers"].toArray()) {
        s.displayers.append(DisplayerSpec::fromJson(v.toObject()));
    }
    s.attributes = SceneVisualSettings::fromJson(o["attributes"].toObject());
    s.currentView = CameraPreset::fromJson(o["currentView"].toObject());
    s.hasSavedView = o["hasSavedView"].toBool(false);
    return s;
}

QJsonObject PlotSpec::toJson() const {
    QJsonObject o;
    o["id"] = id.isEmpty() ? newId() : id;
    o["name"] = name;
    o["kind"] = plotKindName(kind);
    o["logScaleY"] = logScaleY;
    o["forceCoefficientMode"] = forceCoefficientMode;
    o["xAxisTitle"] = xAxisTitle;
    o["yAxisTitle"] = yAxisTitle;
    o["sourceProbeName"] = sourceProbeName;
    o["xyFieldFunction"] = xyFieldFunction;
    o["xyComponent"] = xyComponent;
    o["xyAxisMode"] = xyAxisMode;
    o["xyStart"] = vec3ToJson(xyStart);
    o["xyEnd"] = vec3ToJson(xyEnd);
    o["xySamples"] = xySamples;
    return o;
}

PlotSpec PlotSpec::fromJson(const QJsonObject& o) {
    PlotSpec p;
    p.id = o["id"].toString(newId());
    p.name = o["name"].toString(QStringLiteral("Plot"));
    p.kind = plotKindFromName(o["kind"].toString());
    p.logScaleY = o["logScaleY"].toBool(false);
    p.forceCoefficientMode = o["forceCoefficientMode"].toBool(false);
    p.xAxisTitle = o["xAxisTitle"].toString();
    p.yAxisTitle = o["yAxisTitle"].toString();
    p.sourceProbeName = o["sourceProbeName"].toString();
    p.xyFieldFunction = o["xyFieldFunction"].toString(QStringLiteral("velocity"));
    p.xyComponent = o["xyComponent"].toInt(-1);
    p.xyAxisMode = std::clamp(o["xyAxisMode"].toInt(0), 0, 3);
    p.xyStart = vec3FromJson(o["xyStart"], p.xyStart);
    p.xyEnd = vec3FromJson(o["xyEnd"], p.xyEnd);
    p.xySamples = std::clamp(o["xySamples"].toInt(64), 4, 2048);
    return p;
}

QJsonObject UserFieldFunctionSpec::toJson() const {
    QJsonObject o;
    o["id"] = id.isEmpty() ? newId() : id;
    o["name"] = name;
    o["expression"] = expression;
    o["unit"] = unit;
    return o;
}

UserFieldFunctionSpec UserFieldFunctionSpec::fromJson(const QJsonObject& o) {
    UserFieldFunctionSpec f;
    f.id = o["id"].toString(newId());
    f.name = o["name"].toString(QStringLiteral("Custom Field"));
    f.expression = o["expression"].toString(QStringLiteral("u_mag"));
    f.unit = o["unit"].toString();
    return f;
}

QJsonObject ReportSpec::toJson() const {
    QJsonObject o;
    o["id"] = id.isEmpty() ? newId() : id;
    o["name"] = name;
    o["kind"] = reportKindName(kind);
    o["partRef"] = partRef;
    o["fieldFunction"] = fieldFunction;
    o["component"] = component;
    o["hasEvaluated"] = hasEvaluated;
    o["lastValue"] = lastValue;
    o["lastMin"] = lastMin;
    o["lastMax"] = lastMax;
    o["lastUnit"] = lastUnit;
    o["lastDetail"] = lastDetail;
    return o;
}

ReportSpec ReportSpec::fromJson(const QJsonObject& o) {
    ReportSpec r;
    r.id = o["id"].toString(newId());
    r.name = o["name"].toString(QStringLiteral("Report"));
    r.kind = reportKindFromName(o["kind"].toString());
    r.partRef = o["partRef"].toString(QStringLiteral("domain_volume"));
    r.fieldFunction = o["fieldFunction"].toString(QStringLiteral("velocity"));
    r.component = o["component"].toInt(-1);
    r.hasEvaluated = o["hasEvaluated"].toBool(false);
    r.lastValue = o["lastValue"].toDouble(0.0);
    r.lastMin = o["lastMin"].toDouble(0.0);
    r.lastMax = o["lastMax"].toDouble(0.0);
    r.lastUnit = o["lastUnit"].toString();
    r.lastDetail = o["lastDetail"].toString();
    return r;
}

QJsonObject ParametricRunItem::toJson() const {
    QJsonObject o;
    o["id"] = id.isEmpty() ? newId() : id;
    o["name"] = name;
    o["enabled"] = enabled;
    o["parameterKey"] = parameterKey;
    o["parameterValue"] = parameterValue;
    o["status"] = status;
    o["resultDir"] = resultDir;
    o["hasMetrics"] = hasMetrics;
    o["finalStep"] = static_cast<qint64>(finalStep);
    o["finalResidualU"] = finalResidualU;
    o["finalMaxU"] = finalMaxU;
    o["finalCd"] = finalCd;
    o["finalCl"] = finalCl;
    o["finalKineticEnergy"] = finalKineticEnergy;
    return o;
}

ParametricRunItem ParametricRunItem::fromJson(const QJsonObject& o) {
    ParametricRunItem r;
    r.id = o["id"].toString(newId());
    r.name = o["name"].toString(QStringLiteral("DesignPoint"));
    r.enabled = o["enabled"].toBool(true);
    r.parameterKey = o["parameterKey"].toString(QStringLiteral("physics.kinematic_viscosity"));
    r.parameterValue = o["parameterValue"].toString();
    r.status = o["status"].toString(QStringLiteral("Pending"));
    r.resultDir = o["resultDir"].toString();
    r.hasMetrics = o["hasMetrics"].toBool(false);
    r.finalStep = static_cast<std::uint64_t>(o["finalStep"].toDouble(0.0));
    r.finalResidualU = o["finalResidualU"].toDouble(0.0);
    r.finalMaxU = o["finalMaxU"].toDouble(0.0);
    r.finalCd = o["finalCd"].toDouble(0.0);
    r.finalCl = o["finalCl"].toDouble(0.0);
    r.finalKineticEnergy = o["finalKineticEnergy"].toDouble(0.0);
    return r;
}

QJsonObject PluginJobSpec::toJson() const {
    QJsonObject o;
    o["id"] = id.isEmpty() ? newId() : id;
    o["name"] = name;
    o["solverName"] = solverName;
    o["executablePath"] = executablePath;
    o["argumentsTemplate"] = argumentsTemplate;
    o["inputSource"] = inputSource;
    o["status"] = status;
    return o;
}

PluginJobSpec PluginJobSpec::fromJson(const QJsonObject& o) {
    PluginJobSpec j;
    j.id = o["id"].toString(newId());
    j.name = o["name"].toString(QStringLiteral("Plugin Job"));
    j.solverName = o["solverName"].toString();
    j.executablePath = o["executablePath"].toString();
    j.argumentsTemplate = o["argumentsTemplate"].toString();
    j.inputSource = o["inputSource"].toString(QStringLiteral("latest_results"));
    j.status = o["status"].toString(QStringLiteral("Ready"));
    return j;
}

void SimulationModel::ensureDefaultScenesAndPlots() {
    if (scenes.isEmpty()) {
        // STAR-CCM+ starts with Geometry Scene 1 only — zero forced slices or post-processing assumptions!
        scenes.append(SceneSpec::createGeometryScene(QStringLiteral("Geometry Scene 1")));
    }
    if (!findPlot(QStringLiteral("plot_residuals"))) {
        PlotSpec res;
        res.id = QStringLiteral("plot_residuals");
        res.name = QStringLiteral("Residuals");
        res.kind = PlotKind::Residuals;
        res.logScaleY = true;
        res.xAxisTitle = QStringLiteral("Iteration (Step)");
        res.yAxisTitle = QStringLiteral("Residual");
        plots.append(res);
    }
    if (!findPlot(QStringLiteral("plot_forces"))) {
        PlotSpec forces;
        forces.id = QStringLiteral("plot_forces");
        forces.name = QStringLiteral("Aerodynamic Forces");
        forces.kind = PlotKind::Forces;
        forces.logScaleY = false;
        forces.xAxisTitle = QStringLiteral("Iteration (Step)");
        forces.yAxisTitle = QStringLiteral("Force (N)");
        plots.append(forces);
    }
    if (!findPlot(QStringLiteral("plot_energy"))) {
        PlotSpec energy;
        energy.id = QStringLiteral("plot_energy");
        energy.name = QStringLiteral("Energy & Mass");
        energy.kind = PlotKind::Energy;
        energy.logScaleY = false;
        energy.xAxisTitle = QStringLiteral("Iteration (Step)");
        energy.yAxisTitle = QStringLiteral("Energy (J) / Mass (kg)");
        plots.append(energy);
    }
    if (!findPlot(QStringLiteral("plot_performance"))) {
        PlotSpec perf;
        perf.id = QStringLiteral("plot_performance");
        perf.name = QStringLiteral("Solver Performance");
        perf.kind = PlotKind::Performance;
        perf.logScaleY = false;
        perf.xAxisTitle = QStringLiteral("Iteration (Step)");
        perf.yAxisTitle = QStringLiteral("MLUPS / GB/s");
        plots.append(perf);
    }
    if (!findPlot(QStringLiteral("plot_probes"))) {
        PlotSpec prb;
        prb.id = QStringLiteral("plot_probes");
        prb.name = QStringLiteral("Probe Monitors");
        prb.kind = PlotKind::ProbeMonitor;
        prb.logScaleY = false;
        prb.xAxisTitle = QStringLiteral("Physical Time (s)");
        prb.yAxisTitle = QStringLiteral("Velocity Magnitude");
        plots.append(prb);
    }
    if (deck.acoustics.any_active()) {
        if (!findPlot(QStringLiteral("plot_acoustic_signal"))) {
            PlotSpec sig;
            sig.id = QStringLiteral("plot_acoustic_signal");
            sig.name = QStringLiteral("Acoustic Signal");
            sig.kind = PlotKind::AcousticSignal;
            sig.logScaleY = false;
            sig.xAxisTitle = QStringLiteral("Time (s)");
            sig.yAxisTitle = QStringLiteral("Acoustic Pressure p' (Pa)");
            plots.append(sig);
        }
        if (!findPlot(QStringLiteral("plot_acoustic_spectrum"))) {
            PlotSpec spec;
            spec.id = QStringLiteral("plot_acoustic_spectrum");
            spec.name = QStringLiteral("Acoustic Spectrum");
            spec.kind = PlotKind::AcousticSpectrum;
            spec.logScaleY = false;
            spec.xAxisTitle = QStringLiteral("Frequency (Hz)");
            spec.yAxisTitle = QStringLiteral("SPL (dB re 20 uPa)");
            plots.append(spec);
        }
        if (!findPlot(QStringLiteral("plot_acoustic_directivity"))) {
            PlotSpec dir;
            dir.id = QStringLiteral("plot_acoustic_directivity");
            dir.name = QStringLiteral("Acoustic Directivity");
            dir.kind = PlotKind::AcousticDirectivity;
            dir.logScaleY = false;
            dir.xAxisTitle = QStringLiteral("Observer Angle (deg)");
            dir.yAxisTitle = QStringLiteral("OASPL (dB re 20 uPa)");
            plots.append(dir);
        }
    }
}

SceneSpec* SimulationModel::findScene(const QString& sceneId) {
    for (auto& s : scenes) {
        if (s.id == sceneId) return &s;
    }
    return nullptr;
}

const SceneSpec* SimulationModel::findScene(const QString& sceneId) const {
    for (const auto& s : scenes) {
        if (s.id == sceneId) return &s;
    }
    return nullptr;
}

DerivedPartSpec* SimulationModel::findDerivedPart(const QString& partId) {
    for (auto& p : derivedParts) {
        if (p.id == partId) return &p;
    }
    return nullptr;
}

const DerivedPartSpec* SimulationModel::findDerivedPart(const QString& partId) const {
    for (const auto& p : derivedParts) {
        if (p.id == partId) return &p;
    }
    return nullptr;
}

PlotSpec* SimulationModel::findPlot(const QString& plotId) {
    for (auto& p : plots) {
        if (p.id == plotId) return &p;
    }
    return nullptr;
}

const PlotSpec* SimulationModel::findPlot(const QString& plotId) const {
    for (const auto& p : plots) {
        if (p.id == plotId) return &p;
    }
    return nullptr;
}

UserFieldFunctionSpec* SimulationModel::findFieldFunction(const QString& fnId) {
    for (auto& f : fieldFunctions) {
        if (f.id == fnId) return &f;
    }
    return nullptr;
}

const UserFieldFunctionSpec* SimulationModel::findFieldFunction(const QString& fnId) const {
    for (const auto& f : fieldFunctions) {
        if (f.id == fnId) return &f;
    }
    return nullptr;
}

ReportSpec* SimulationModel::findReport(const QString& reportId) {
    for (auto& r : reports) {
        if (r.id == reportId) return &r;
    }
    return nullptr;
}

const ReportSpec* SimulationModel::findReport(const QString& reportId) const {
    for (const auto& r : reports) {
        if (r.id == reportId) return &r;
    }
    return nullptr;
}

SimulationModel SimulationModel::createTemplate(const CaseTemplateKind kind) {
    SimulationModel m;
    auto& d = m.deck;

    if (kind == CaseTemplateKind::EmptySimulation) {
        d.case_name = "Simulation_1";
        d.unit_mode = coollbm::generic::UnitMode::SI;
        d.reference_velocity = 1.0;
        d.lbm_reference_velocity = 0.08;
        d.density = 1.225;
        d.has_size = true;
        d.size = {1.0, 1.0, 1.0};
        d.origin = {0.0, 0.0, 0.0};
        d.cell_size = 0.025;
        d.velocity_set = Momentum_Lattice::Q19;
        d.ddf_storage = DDF_Storage::FP16C;
        d.has_steps = true;
        d.steps = 1000u;
        d.kinematic_viscosity = 1.48e-5;
        for (int f = 0; f < 6; ++f) d.faces[f].type = coollbm::generic::BoundaryType::Wall;
        d.output_vtk = true;
        d.output_vtkhdf = false;
        d.unsteady_interval = 0u;
    } else if (kind == CaseTemplateKind::LidDrivenCavity3D) {
        d.case_name = "lid_driven_cavity_3d";
        d.unit_mode = coollbm::generic::UnitMode::Lattice;
        d.lbm_reference_velocity = 0.08;
        d.density = 1.0;
        d.has_resolution = true;
        d.has_size = false;
        d.resolution = {64u, 64u, 64u};
        d.origin = {0.0, 0.0, 0.0};
        d.velocity_set = Momentum_Lattice::Q19;
        d.ddf_storage = DDF_Storage::FP16C;
        d.has_steps = true;
        d.steps = 2000u;
        d.kinematic_viscosity = 0.0128;
        for (int f = 0; f < 5; ++f) d.faces[f].type = coollbm::generic::BoundaryType::Wall;
        d.faces[5].type = coollbm::generic::BoundaryType::Velocity;
        d.faces[5].velocity = {0.08, 0.0, 0.0};
        coollbm::generic::ProbeSpec pCenter;
        pCenter.name = "center_probe";
        pCenter.position = {32.0, 32.0, 32.0};
        pCenter.interval = 25u;
        d.probes.push_back(pCenter);
        d.output_vtk = true;
        d.unsteady_interval = 500u;
    } else if (kind == CaseTemplateKind::CylinderWakeNestedIbmParticles) {
        d.case_name = "cylinder_nested_ibm_particles";
        d.unit_mode = coollbm::generic::UnitMode::SI;
        d.reference_velocity = 1.0;
        d.lbm_reference_velocity = 0.08;
        d.density = 1.225;
        d.has_size = true;
        d.size = {4.0, 2.0, 1.6};
        d.origin = {0.0, 0.0, 0.0};
        d.cell_size = 0.05;
        d.velocity_set = Momentum_Lattice::Q19;
        d.ddf_storage = DDF_Storage::FP16C;
        d.has_steps = true;
        d.steps = 1500u;
        d.kinematic_viscosity = 1.5e-3;
        d.sgs.enabled = true;
        d.sgs.smagorinsky_constant = 0.14f;
        d.surface_ibm.enabled = true;
        d.surface_ibm.forcing_iterations = 8u;
        d.surface_ibm.marker_spacing_lu = 0.75f;
        d.initial_velocity = {1.0, 0.0, 0.0};
        d.faces[0].type = coollbm::generic::BoundaryType::Velocity;
        d.faces[0].velocity = {1.0, 0.0, 0.0};
        d.faces[1].type = coollbm::generic::BoundaryType::Open;
        d.faces[2].type = coollbm::generic::BoundaryType::FreeSlip;
        d.faces[3].type = coollbm::generic::BoundaryType::FreeSlip;
        d.faces[4].type = coollbm::generic::BoundaryType::Wall;
        d.faces[5].type = coollbm::generic::BoundaryType::FreeSlip;

        coollbm::generic::GeometrySpec cyl;
        cyl.kind = coollbm::generic::GeometryKind::Cylinder;
        cyl.name = "cylinder_body";
        cyl.center = {1.0, 1.0, 0.45};
        cyl.radius = 0.20;
        cyl.height = 0.90;
        cyl.axis = 'z';
        cyl.tessellation = 64;
        cyl.surface_ibm = true;
        d.geometries.push_back(cyl);

        d.nesting_enabled = true;
        d.nesting_z_interfaces = {0.8};

        d.particles.enabled = true;
        d.particles.mode = coollbm::particle_advection::Mode::Automatic;
        d.particles.integrator = coollbm::particle_advection::Integrator::Rk4;
        d.particles.release_time_s = 0.05;
        d.particles.release_interval_s = 0.25;
        d.particles.automatic_min_m = std::array<double, 3>{0.35, 0.55, 0.15};
        d.particles.automatic_max_m = std::array<double, 3>{0.35, 1.45, 0.75};
        d.particles.automatic_spacing_m = std::array<double, 3>{0.10, 0.10, 0.10};
        d.particles.output_interval_s = 0.25;

        coollbm::generic::ProbeSpec wake;
        wake.name = "wake_probe";
        wake.position = {1.8, 1.0, 0.45};
        wake.interval = 20u;
        d.probes.push_back(wake);

        d.statistics_enabled = true;
        d.statistics_window_steps = 500u;
        d.output_vtk = true;
        d.unsteady_interval = 500u;
    } else if (kind == CaseTemplateKind::TurbulentChannelWallModel) {
        d.case_name = "turbulent_channel_les_wall";
        d.unit_mode = coollbm::generic::UnitMode::SI;
        d.reference_velocity = 5.0;
        d.lbm_reference_velocity = 0.08;
        d.density = 1.225;
        d.has_size = true;
        d.size = {12.0, 4.0, 2.0};
        d.origin = {0.0, 0.0, 0.0};
        d.cell_size = 0.125;
        d.velocity_set = Momentum_Lattice::Q19;
        d.ddf_storage = DDF_Storage::FP16C;
        d.has_steps = true;
        d.steps = 3000u;
        d.kinematic_viscosity = 1.48e-5;
        d.body_force = {0.08, 0.0, 0.0};
        d.sgs.enabled = true;
        d.sgs.smagorinsky_constant = 0.17f;
        d.wall_model.enabled = true;
        d.wall_model.z0_ground_m = 0.002f;
        d.wall_model.z0_building_m = 0.002f;
        d.initial_velocity = {5.0, 0.0, 0.0};
        d.faces[0].type = coollbm::generic::BoundaryType::Periodic;
        d.faces[1].type = coollbm::generic::BoundaryType::Periodic;
        d.faces[2].type = coollbm::generic::BoundaryType::Periodic;
        d.faces[3].type = coollbm::generic::BoundaryType::Periodic;
        d.faces[4].type = coollbm::generic::BoundaryType::Wall;
        d.faces[5].type = coollbm::generic::BoundaryType::Wall;

        coollbm::generic::ProbeSpec profile;
        profile.name = "wall_normal_profile";
        profile.is_line = true;
        profile.start = {6.0, 2.0, 0.125};
        profile.end = {6.0, 2.0, 1.875};
        profile.count = 16u;
        profile.interval = 100u;
        d.probes.push_back(profile);

        d.statistics_enabled = true;
        d.statistics_window_steps = 1000u;
        d.statistics_turbulence.tke = true;
        d.statistics_turbulence.ti = true;
        d.statistics_turbulence.tls = true;
        d.output_vtk = true;
        d.unsteady_interval = 1000u;
    } else if (kind == CaseTemplateKind::RayleighBenardThermal) {
        d.case_name = "rayleigh_benard_convection";
        d.unit_mode = coollbm::generic::UnitMode::SI;
        d.reference_velocity = 0.25;
        d.lbm_reference_velocity = 0.05;
        d.density = 1.225;
        d.reference_temperature = 293.15;
        d.temperature_scale = 10.0;
        d.has_size = true;
        d.size = {2.0, 2.0, 1.0};
        d.origin = {0.0, 0.0, 0.0};
        d.cell_size = 0.04;
        d.velocity_set = Momentum_Lattice::Q19;
        d.ddf_storage = DDF_Storage::FP32;
        d.thermal_enabled = true;
        d.thermal_lattice = Temperature_Lattice::Q7;
        d.has_steps = true;
        d.steps = 4000u;
        d.kinematic_viscosity = 1.5e-4;
        d.thermal_diffusivity = 2.1e-4;
        d.buoyancy = true;
        d.gravity = {0.0, 0.0, -9.81};
        d.thermal_expansion = 3.4e-3;
        d.initial_temperature = 293.15;
        d.faces[0].type = coollbm::generic::BoundaryType::Periodic;
        d.faces[1].type = coollbm::generic::BoundaryType::Periodic;
        d.faces[2].type = coollbm::generic::BoundaryType::Periodic;
        d.faces[3].type = coollbm::generic::BoundaryType::Periodic;
        d.faces[4].type = coollbm::generic::BoundaryType::Wall;
        d.faces[4].temperature = 303.15;
        d.faces[5].type = coollbm::generic::BoundaryType::Wall;
        d.faces[5].temperature = 283.15;
        d.output_vtk = true;
        d.unsteady_interval = 1000u;
    } else if (kind == CaseTemplateKind::RotatingRotorHover) {
        d.case_name = "rotating_rotor_hover";
        d.unit_mode = coollbm::generic::UnitMode::SI;
        d.reference_velocity = 80.0;
        d.lbm_reference_velocity = 0.12;
        d.density = 1.225;
        d.has_size = true;
        d.size = {4.0, 4.0, 4.0};
        d.origin = {-2.0, -2.0, 0.0};
        d.cell_size = 0.04;
        d.velocity_set = Momentum_Lattice::Q19;
        d.collision = Collision_Operator::MRT;
        d.ddf_storage = DDF_Storage::FP16C;
        d.has_steps = true;
        d.steps = 2000u;
        d.kinematic_viscosity = 1.48e-5;
        d.sgs.enabled = true;
        d.sgs.smagorinsky_constant = 0.14f;
        d.surface_ibm.enabled = true;
        d.surface_ibm.forcing_iterations = 4u;
        d.surface_ibm.marker_spacing_lu = 0.85f;
        d.faces[0].type = coollbm::generic::BoundaryType::Pressure;
        d.faces[1].type = coollbm::generic::BoundaryType::Pressure;
        d.faces[2].type = coollbm::generic::BoundaryType::Pressure;
        d.faces[3].type = coollbm::generic::BoundaryType::Pressure;
        d.faces[4].type = coollbm::generic::BoundaryType::Open;
        d.faces[5].type = coollbm::generic::BoundaryType::Pressure;
        d.aero_ref_area = 1.94;
        d.aero_ref_length = 1.57;
        d.aero_flow_dir = {0.0, 0.0, -1.0};
        d.aero_lift_dir = {0.0, 0.0, 1.0};
        d.aero_moment_center = {0.0, 0.0, 2.5};

        coollbm::generic::GeometrySpec rotor;
        rotor.kind = coollbm::generic::GeometryKind::Box;
        rotor.name = "rotor_blade";
        rotor.has_min_max = false;
        rotor.center = {0.0, 0.0, 2.5};
        rotor.size = {1.50, 0.14, 0.04};
        rotor.rotate_deg = {12.0, 0.0, 0.0};
        rotor.has_rotation_center = true;
        rotor.rotation_center = {0.0, 0.0, 2.5};
        rotor.has_rotation_axis = true;
        rotor.rotation_axis = {0.0, 0.0, 1.0};
        rotor.rpm = 1000.0;
        rotor.ramp_duration = 0.02;
        rotor.surface_ibm = true;
        d.geometries.push_back(rotor);

        d.output_vtk = true;
        d.unsteady_interval = 100u;
    } else if (kind == CaseTemplateKind::BoxNestedExternalAero) {
        d.case_name = "box_nested_external_aero";
        d.unit_mode = coollbm::generic::UnitMode::SI;
        d.reference_velocity = 40.0;
        d.lbm_reference_velocity = 0.08;
        d.density = 1.204;
        d.has_size = true;
        d.size = {12.0, 6.0, 4.0};
        d.origin = {-4.0, -3.0, 0.0};
        d.cell_size = 0.10;
        d.velocity_set = Momentum_Lattice::Q27;
        d.collision = Collision_Operator::MRT;
        d.ddf_storage = DDF_Storage::FP16C;
        d.has_steps = true;
        d.steps = 2000u;
        d.kinematic_viscosity = 1.506e-5;
        d.sgs.enabled = true;
        d.sgs.model = Subgrid_Model::WALE;
        d.sgs.wale_constant = 0.325f;
        d.curved_wall.enabled = true;
        d.curved_wall.mode = coollbm::solver::Curved_Wall_Mode::WallModel;
        d.curved_wall.exchange_distance_lu = 1.5f;
        d.curved_wall.kappa = 0.41f;
        d.curved_wall.smooth_wall_B = 5.2f;
        d.initial_velocity = {40.0, 0.0, 0.0};
        d.faces[0].type = coollbm::generic::BoundaryType::Velocity;
        d.faces[0].velocity = {40.0, 0.0, 0.0};
        d.faces[1].type = coollbm::generic::BoundaryType::Pressure;
        d.faces[1].density = 1.204;
        d.faces[2].type = coollbm::generic::BoundaryType::FreeSlip;
        d.faces[3].type = coollbm::generic::BoundaryType::FreeSlip;
        d.faces[4].type = coollbm::generic::BoundaryType::Velocity;
        d.faces[4].velocity = {40.0, 0.0, 0.0};
        d.faces[5].type = coollbm::generic::BoundaryType::FreeSlip;

        coollbm::generic::GeometrySpec body;
        body.kind = coollbm::generic::GeometryKind::Sphere;
        body.name = "aero_body";
        body.center = {0.0, 0.0, 0.60};
        body.radius = 0.40;
        body.tessellation = 64;
        body.curved_wall = true;
        d.geometries.push_back(body);

        d.nesting_enabled = true;
        coollbm::generic::BoxRefinementSpec b1;
        b1.name = "L1_wake_2x";
        b1.min_corner = {-1.2, -1.2, 0.0};
        b1.max_corner = {3.6, 1.2, 1.8};
        coollbm::generic::BoxRefinementSpec b2;
        b2.name = "L2_near_4x";
        b2.min_corner = {-0.7, -0.7, 0.0};
        b2.max_corner = {1.5, 0.7, 1.3};
        d.nesting_boxes = {b1, b2};

        d.aero_ref_area = 0.502655;
        d.aero_ref_length = 0.80;
        d.aero_flow_dir = {1.0, 0.0, 0.0};
        d.aero_lift_dir = {0.0, 0.0, 1.0};
        d.aero_moment_center = {0.0, 0.0, 0.60};

        coollbm::generic::ProbeSpec wakeLine;
        wakeLine.name = "wake_centerline";
        wakeLine.is_line = true;
        wakeLine.start = {0.6, 0.0, 0.6};
        wakeLine.end = {3.4, 0.0, 0.6};
        wakeLine.count = 29u;
        wakeLine.interval = 25u;
        d.probes.push_back(wakeLine);

        d.statistics_enabled = true;
        d.statistics_window_steps = 800u;
        d.output_vtk = true;
        d.unsteady_interval = 500u;
    } else {
        d.case_name = "bluff_body_aerodynamics";
        d.unit_mode = coollbm::generic::UnitMode::SI;
        d.reference_velocity = 10.0;
        d.lbm_reference_velocity = 0.08;
        d.density = 1.225;
        d.has_size = true;
        d.size = {24.0, 12.0, 8.0};
        d.origin = {0.0, 0.0, 0.0};
        d.cell_size = 0.25;
        d.velocity_set = Momentum_Lattice::Q19;
        d.ddf_storage = DDF_Storage::FP16C;
        d.has_steps = true;
        d.steps = 2500u;
        d.kinematic_viscosity = 1.48e-5;
        d.sgs.enabled = true;
        d.sgs.smagorinsky_constant = 0.17f;
        d.wall_model.enabled = true;
        d.wall_model.z0_ground_m = 0.03f;
        d.wall_model.z0_building_m = 0.01f;
        d.initial_velocity = {10.0, 0.0, 0.0};
        d.faces[0].type = coollbm::generic::BoundaryType::Velocity;
        d.faces[0].velocity = {10.0, 0.0, 0.0};
        d.faces[1].type = coollbm::generic::BoundaryType::Open;
        d.faces[2].type = coollbm::generic::BoundaryType::FreeSlip;
        d.faces[3].type = coollbm::generic::BoundaryType::FreeSlip;
        d.faces[4].type = coollbm::generic::BoundaryType::Wall;
        d.faces[5].type = coollbm::generic::BoundaryType::FreeSlip;
        d.buffer_nudging.enabled = true;
        d.buffer_nudging.thickness = 2.0;
        d.buffer_nudging.tau = 0.5;
        d.buffer_nudging.downstream_face = "east";
        d.top_sponge.enabled = true;
        d.top_sponge.thickness = 1.5;
        d.top_sponge.tau = 0.4;

        coollbm::generic::GeometrySpec block;
        block.kind = coollbm::generic::GeometryKind::Box;
        block.name = "bluff_prism";
        block.has_min_max = false;
        block.center = {6.0, 6.0, 1.5};
        block.size = {2.0, 2.0, 3.0};
        block.surface_ibm = false;
        d.geometries.push_back(block);

        coollbm::generic::ProbeSpec wakeLine;
        wakeLine.name = "wake_rake";
        wakeLine.is_line = true;
        wakeLine.start = {9.0, 3.0, 1.5};
        wakeLine.end = {9.0, 9.0, 1.5};
        wakeLine.count = 25u;
        wakeLine.interval = 50u;
        d.probes.push_back(wakeLine);

        d.statistics_enabled = true;
        d.statistics_window_steps = 1000u;
        d.output_vtk = true;
        d.unsteady_interval = 500u;
    }

    std::string err;
    coollbm::generic::resolve_coollbm_deck(m.deck, err);
    m.ensureDefaultScenesAndPlots();
    return m;
}

SimulationDiagnostics SimulationModel::computeDiagnostics() const {
    SimulationDiagnostics out;
    coollbm::generic::CoolLBMDeck copy = deck;
    std::string err;
    if (!coollbm::generic::resolve_coollbm_deck(copy, err)) {
        out.valid = false;
        out.errorMessage = QString::fromStdString(err);
        return out;
    }

    out.valid = true;
    out.grid = copy.resolved_grid;
    out.baseCells = static_cast<std::uint64_t>(out.grid[0]) *
                    static_cast<std::uint64_t>(out.grid[1]) *
                    static_cast<std::uint64_t>(out.grid[2]);
    out.dx = copy.resolved_dx;
    out.dt = copy.resolved_dt;
    out.steps = copy.resolved_steps;
    out.nuLbm = copy.resolved_nu_lbm;
    out.tau = copy.is_kbc_compressible()
        ? (out.nuLbm / static_cast<double>(copy.kbc.reference_temperature) + 0.5)
        : (3.0 * out.nuLbm + 0.5);

    const double uLbmRef = copy.lbm_reference_velocity;
    out.mach = uLbmRef / copy.sound_speed_lbm();
    const double charLen = std::max(out.dx, static_cast<double>(std::min({out.grid[0], out.grid[1], out.grid[2]})) * out.dx);
    if (copy.unit_mode == coollbm::generic::UnitMode::SI && copy.kinematic_viscosity > 0.0) {
        out.reynolds = copy.reference_velocity * charLen / copy.kinematic_viscosity;
    } else if (out.nuLbm > 0.0) {
        out.reynolds = uLbmRef * static_cast<double>(std::min({out.grid[0], out.grid[1], out.grid[2]})) / out.nuLbm;
    }

    std::uint64_t nestedCells = out.baseCells;
    out.totalUpdatesPerCoarseStep = static_cast<double>(out.baseCells);
    if (copy.nesting_enabled && !copy.nesting_boxes.empty()) {
        std::vector<coollbm::BoxRefinementRegion> regions;
        regions.reserve(copy.nesting_boxes.size());
        for (const auto& b : copy.nesting_boxes) {
            regions.push_back(coollbm::BoxRefinementRegion{b.name, b.min_corner, b.max_corner});
        }
        const std::array<bool, 3> periodic = {
            copy.faces[0].type == coollbm::generic::BoundaryType::Periodic &&
                copy.faces[1].type == coollbm::generic::BoundaryType::Periodic,
            copy.faces[2].type == coollbm::generic::BoundaryType::Periodic &&
                copy.faces[3].type == coollbm::generic::BoundaryType::Periodic,
            copy.faces[4].type == coollbm::generic::BoundaryType::Periodic &&
                copy.faces[5].type == coollbm::generic::BoundaryType::Periodic
        };
        coollbm::BoxNestingPlan plan;
        std::string planErr;
        if (coollbm::build_box_nesting_plan(out.grid, copy.origin, out.dx, out.dt, periodic, regions, plan, planErr, copy.gpu_split)) {
            std::uint64_t sumCells = 0u;
            double sumUpdates = 0.0;
            out.boxLevels.reserve(static_cast<int>(plan.levels.size()));
            for (std::size_t li = 0u; li < plan.levels.size(); ++li) {
                const auto& lv = plan.levels[li];
                BoxLevelDiag bld;
                bld.label = QString::fromStdString(lv.label);
                bld.ratio = lv.ratio_to_coarse;
                bld.res = lv.resolution;
                bld.dx = lv.dx_si;
                bld.dt = lv.dt_si;
                bld.cells = lv.cell_count();
                sumCells += bld.cells;
                sumUpdates += static_cast<double>(bld.cells) * static_cast<double>(bld.ratio);
                out.boxLevels.push_back(bld);
            }
            nestedCells = sumCells;
            out.totalUpdatesPerCoarseStep = sumUpdates;
        } else {
            out.warnings.push_back(QStringLiteral("3D box nesting geometry issue: %1").arg(QString::fromStdString(planErr)));
        }
    } else if (copy.nesting_enabled && !copy.nesting_z_interfaces.empty()) {
        const double lz = static_cast<double>(out.grid[2]) * out.dx;
        double fineFrac = 0.0;
        for (std::size_t i = 0; i < copy.nesting_z_interfaces.size(); ++i) {
            const double frac = std::clamp(copy.nesting_z_interfaces[i] / std::max(1.0e-9, lz), 0.05, 0.95);
            const double mult = std::pow(8.0, static_cast<double>(copy.nesting_z_interfaces.size() - i));
            fineFrac += frac * (mult - 1.0);
        }
        nestedCells = static_cast<std::uint64_t>(static_cast<double>(out.baseCells) * (1.0 + fineFrac));
        out.totalUpdatesPerCoarseStep = static_cast<double>(nestedCells);
    }
    out.totalNestedCells = nestedCells;

    out.totalGpus = static_cast<int>(std::max<std::uint32_t>(1u, copy.gpu_split[0] * copy.gpu_split[1] * copy.gpu_split[2]));
    const double q = (copy.velocity_set == Momentum_Lattice::Q27) ? 27.0 : 19.0;
    const double ddfBytes = (copy.ddf_storage == DDF_Storage::FP32) ? 4.0 : 2.0;
    double bytesPerCell = q * ddfBytes + 17.0;
    if (copy.sgs.enabled && copy.sgs.model != Subgrid_Model::Smagorinsky) {
        bytesPerCell += 16.0; // WALE/Vreman double-buffered FP16 velocity gradient snapshots (sgs_vel_a/b)
    }
    if (copy.curved_wall.enabled) {
        bytesPerCell += 2.0;  // sparse boundary q-links + off-wall probe buffers amortized
    }
    if (copy.thermal_enabled) {
        const double qTemp = (copy.thermal_lattice == Temperature_Lattice::Q27) ? 27.0
            : ((copy.thermal_lattice == Temperature_Lattice::Q19) ? 19.0 : 7.0);
        bytesPerCell += qTemp * ddfBytes + 4.0;
    }
    if (copy.is_kbc_compressible() && copy.kbc.cubic_correction) {
        bytesPerCell += 16.0; // double-buffered FP16 cubic-defect snapshots (comp_defect_a/b)
    }
    if (copy.statistics_enabled) {
        bytesPerCell += 28.0;
    }
    out.estimatedVramMiBPerGpu = (static_cast<double>(nestedCells) * bytesPerCell) /
                                 (static_cast<double>(out.totalGpus) * 1024.0 * 1024.0);

    if (out.tau < 0.505 && !copy.sgs.enabled) {
        out.warnings.push_back(QStringLiteral("Low relaxation time (tau=%1) without SGS LES; consider enabling WALE, Vreman, or Smagorinsky-Lilly LES or increasing viscosity.").arg(out.tau, 0, 'f', 5));
    }
    if (!copy.is_kbc_compressible() && out.mach > 0.25) {
        out.warnings.push_back(QStringLiteral("Lattice Mach number (Ma=%1) exceeds recommended weakly-compressible limit (0.25).").arg(out.mach, 0, 'f', 3));
    } else if (copy.is_kbc_compressible() && out.mach > 0.85) {
        out.warnings.push_back(QStringLiteral("Compressible KBC Mach number (Ma=%1) approaches standard D3Q27 CFL limit; consider lowering kbc_reference_temperature T0.").arg(out.mach, 0, 'f', 3));
    }
    if (out.estimatedVramMiBPerGpu > 20000.0) {
        out.warnings.push_back(QStringLiteral("Estimated VRAM per GPU (~%1 MiB) is high; verify GPU memory or increase GPU split.").arg(out.estimatedVramMiBPerGpu, 0, 'f', 0));
    }
    if (copy.buoyancy && !copy.thermal_enabled) {
        out.warnings.push_back(QStringLiteral("Boussinesq buoyancy requires Thermal Energy Transport to be enabled."));
    }
    for (std::size_t gi = 0u; gi < copy.geometries.size(); ++gi) {
        const auto& g = copy.geometries[gi];
        if (!g.is_rotating()) continue;
        double omegaPhys = 0.0;
        if (std::fabs(g.rpm) > 1.0e-12) {
            omegaPhys = std::fabs(g.rpm) * (2.0 * 3.14159265358979323846 / 60.0);
        } else {
            omegaPhys = std::sqrt(g.angular_velocity[0] * g.angular_velocity[0] +
                                  g.angular_velocity[1] * g.angular_velocity[1] +
                                  g.angular_velocity[2] * g.angular_velocity[2]);
        }
        double estRadius = 0.0;
        if (g.kind == coollbm::generic::GeometryKind::Box) {
            const double lx = g.has_min_max ? (g.max_corner[0] - g.min_corner[0]) : g.size[0];
            const double ly = g.has_min_max ? (g.max_corner[1] - g.min_corner[1]) : g.size[1];
            const double lz = g.has_min_max ? (g.max_corner[2] - g.min_corner[2]) : g.size[2];
            estRadius = 0.5 * std::max({lx, ly, lz});
        } else if (g.kind == coollbm::generic::GeometryKind::Sphere || g.kind == coollbm::generic::GeometryKind::Cylinder) {
            estRadius = g.radius;
        }
        if (estRadius > 0.0) {
            const double vTipPhys = omegaPhys * estRadius;
            const double vTipLbm = vTipPhys * copy.resolved_u_scale;
            const double tipMachLbm = vTipLbm * std::sqrt(3.0);
            if (tipMachLbm > 0.30) {
                const QString partName = g.name.empty() ? QStringLiteral("Part %1").arg(gi + 1u) : QString::fromStdString(g.name);
                out.warnings.push_back(QStringLiteral("Rotating part '%1' has high lattice tip Mach (Ma_tip=%2); increase Reference Velocity or decrease LBM Reference Velocity.")
                                           .arg(partName)
                                           .arg(tipMachLbm, 0, 'f', 3));
            }
        }
    }
    return out;
}

QJsonObject SimulationModel::toJson() const {
    QJsonObject o;
    o["schema"] = QStringLiteral("coollbm.project.v2");
    o["deck_toml"] = QString::fromStdString(coollbm::generic::format_coollbm_deck_toml(deck));
    o["activeResultPath"] = activeResultPath;
    o["notes"] = notes;

    QJsonArray parts;
    for (const auto& p : derivedParts) parts.append(p.toJson());
    o["derivedParts"] = parts;

    QJsonArray sc;
    for (const auto& s : scenes) sc.append(s.toJson());
    o["scenes"] = sc;

    QJsonArray pl;
    for (const auto& p : plots) pl.append(p.toJson());
    o["plots"] = pl;

    QJsonArray fns;
    for (const auto& f : fieldFunctions) fns.append(f.toJson());
    o["fieldFunctions"] = fns;

    QJsonArray rpts;
    for (const auto& r : reports) rpts.append(r.toJson());
    o["reports"] = rpts;

    QJsonArray cams;
    for (const auto& c : cameraPresets) cams.append(c.toJson());
    o["cameraPresets"] = cams;

    QJsonArray batch;
    for (const auto& b : batchCases) batch.append(b.toJson());
    o["batchCases"] = batch;

    QJsonArray plugins;
    for (const auto& j : pluginJobs) plugins.append(j.toJson());
    o["pluginJobs"] = plugins;
    return o;
}

bool SimulationModel::fromJson(const QJsonObject& o, SimulationModel& out, QString& error) {
    out = SimulationModel{};
    const QString toml = o["deck_toml"].toString();
    if (toml.isEmpty()) {
        error = QStringLiteral("Project file is missing embedded CoolLBM deck_toml.");
        return false;
    }
    std::string deckErr;
    if (!coollbm::generic::parse_coollbm_deck_text(toml.toStdString(), std::filesystem::path{}, out.deck, deckErr)) {
        error = QString::fromStdString(deckErr);
        return false;
    }
    out.activeResultPath = o["activeResultPath"].toString();
    out.notes = o["notes"].toString();
    for (const QJsonValue& pv : o["derivedParts"].toArray()) {
        out.derivedParts.push_back(DerivedPartSpec::fromJson(pv.toObject()));
    }
    for (const QJsonValue& sv : o["scenes"].toArray()) {
        out.scenes.push_back(SceneSpec::fromJson(sv.toObject()));
    }
    for (const QJsonValue& plv : o["plots"].toArray()) {
        out.plots.push_back(PlotSpec::fromJson(plv.toObject()));
    }
    for (const QJsonValue& fv : o["fieldFunctions"].toArray()) {
        out.fieldFunctions.push_back(UserFieldFunctionSpec::fromJson(fv.toObject()));
    }
    for (const QJsonValue& rv : o["reports"].toArray()) {
        out.reports.push_back(ReportSpec::fromJson(rv.toObject()));
    }
    for (const QJsonValue& cv : o["cameraPresets"].toArray()) {
        out.cameraPresets.push_back(CameraPreset::fromJson(cv.toObject()));
    }
    for (const QJsonValue& bv : o["batchCases"].toArray()) {
        out.batchCases.push_back(ParametricRunItem::fromJson(bv.toObject()));
    }
    for (const QJsonValue& jv : o["pluginJobs"].toArray()) {
        out.pluginJobs.push_back(PluginJobSpec::fromJson(jv.toObject()));
    }
    out.ensureDefaultScenesAndPlots();
    return true;
}

} // namespace coollbm::gui
