#pragma once

#include "generic/deck.hpp"

#include <QColor>
#include <QJsonObject>
#include <QString>
#include <QStringList>
#include <QVector>

#include <array>
#include <cstdint>

namespace coollbm::gui {

enum class CaseTemplateKind {
    EmptySimulation,
    LidDrivenCavity3D,
    CylinderWakeNestedIbmParticles,
    TurbulentChannelWallModel,
    RayleighBenardThermal,
    BluffBodyAerodynamics
};

// Pure STAR-CCM+ Derived Part geometry/extraction objects (NO display styling here).
enum class DerivedPartKind {
    PlaneSection,
    Clip,
    BoxThreshold,
    Isosurface,
    StreamlinePart
};

struct DerivedPartSpec {
    QString id;
    QString name;
    DerivedPartKind kind = DerivedPartKind::PlaneSection;

    // PlaneSection / Clip
    std::array<double, 3> planeOrigin = {0.0, 0.0, 0.0};
    std::array<double, 3> planeNormal = {0.0, 0.0, 1.0};
    bool clipInvert = false;
    bool interactivePlane = false;

    // BoxThreshold
    std::array<double, 3> boxMin = {0.0, 0.0, 0.0};
    std::array<double, 3> boxMax = {1.0, 1.0, 1.0};

    // Isosurface
    QString isoField = QStringLiteral("velocity");
    int isoComponent = -1; // -1 = Magnitude, 0=X, 1=Y, 2=Z
    QVector<double> isoValues;
    bool autoP90Iso = true;

    // StreamlinePart
    QString vectorField = QStringLiteral("velocity");
    std::array<double, 3> seedStart = {0.0, 0.0, 0.0};
    std::array<double, 3> seedEnd = {0.0, 1.0, 0.0};
    int seedCount = 24;
    int integrationDirection = 0; // 0=Both, 1=Forward, 2=Backward
    double maxPropagation = 0.0;  // 0 = auto domain diagonal

    QJsonObject toJson() const;
    static DerivedPartSpec fromJson(const QJsonObject& obj);
};

// STAR-CCM+ Displayer types inside a Scene.
enum class DisplayerKind {
    Outline,
    Geometry,
    Scalar,
    Vector,
    Streamline,
    SurfaceLic,
    Volume,
    Particle
};

enum class SurfaceRepresentation {
    Surface,
    Wireframe,
    SurfaceWithEdges,
    Points
};

struct DisplayerSpec {
    QString id;
    QString name;
    DisplayerKind kind = DisplayerKind::Geometry;
    bool visible = true;

    // Part bindings: "domain_surface", "geometries", "boundaries", "nesting",
    // "probes", "boundary:west".."boundary:top", "derived:<id>", "particles"
    QStringList partRefs;

    SurfaceRepresentation representation = SurfaceRepresentation::Surface;
    QString fieldFunction = QStringLiteral("velocity");
    int component = -1; // -1 = Magnitude, 0=X, 1=Y, 2=Z
    QString colorMap = QStringLiteral("Cool to Warm");
    bool invertColorMap = false;
    bool autoRange = true;
    double rangeMin = 0.0;
    double rangeMax = 1.0;
    bool bandedContour = false;
    int contourLevels = 16;
    double opacity = 1.0;
    bool solidColorMode = false;
    QColor solidColor = QColor("#8ea4b4");
    bool showColorBar = true;

    // Geometry displayer specifics
    bool colorByBoundaryType = true;
    bool showNestingPlanes = true;
    bool showProbes = true;

    // Vector / Streamline / LIC / Volume / Particle specifics
    double glyphScale = 1.0;
    int glyphStride = 6;
    double tubeRadius = 0.0; // 0 = auto
    int licSteps = 20;
    double licStepSize = 1.0;
    double volumeOpacityScale = 0.25;
    double particlePointSize = 4.0;

    QJsonObject toJson() const;
    static DisplayerSpec fromJson(const QJsonObject& obj);
};

struct CameraPreset {
    QString name;
    std::array<double, 3> position = {1.0, 1.0, 1.0};
    std::array<double, 3> focalPoint = {0.0, 0.0, 0.0};
    std::array<double, 3> viewUp = {0.0, 0.0, 1.0};
    double viewAngle = 30.0;
    bool parallelProjection = false;
    double parallelScale = 1.0;

    QJsonObject toJson() const;
    static CameraPreset fromJson(const QJsonObject& obj);
};

struct SceneVisualSettings {
    QColor backgroundTop = QColor("#cfd8e2");
    QColor backgroundBottom = QColor("#f5f7fa");
    bool useGradientBackground = true;
    bool showOrientationAxes = true;
    QString lightingMode = QStringLiteral("Headlight"); // Headlight, SceneLight, Directional
    double pbrMetallic = 0.06;
    double pbrRoughness = 0.48;
    bool osprayEnabled = false;
    int ospraySamples = 8;
    bool osprayDenoiser = true;

    QJsonObject toJson() const;
    static SceneVisualSettings fromJson(const QJsonObject& obj);
};

struct SceneSpec {
    QString id;
    QString name;
    QVector<DisplayerSpec> displayers;
    SceneVisualSettings attributes;
    CameraPreset currentView;
    bool hasSavedView = false;

    static SceneSpec createGeometryScene(const QString& name = QStringLiteral("Geometry Scene 1"));
    static SceneSpec createScalarScene(const QString& name = QStringLiteral("Scalar Scene 1"),
                                       const QString& field = QStringLiteral("velocity"),
                                       const QStringList& partRefs = {QStringLiteral("domain_surface")});
    static SceneSpec createVectorScene(const QString& name = QStringLiteral("Vector Scene 1"),
                                       const QStringList& partRefs = {QStringLiteral("domain_surface")});
    static SceneSpec createEmptyScene(const QString& name = QStringLiteral("Scene"));

    QJsonObject toJson() const;
    static SceneSpec fromJson(const QJsonObject& obj);
};

enum class PlotKind {
    Residuals,
    Performance,
    ProbeMonitor,
    XYProfile
};

struct PlotSpec {
    QString id;
    QString name;
    PlotKind kind = PlotKind::Residuals;
    bool logScaleY = false;
    QString xAxisTitle;
    QString yAxisTitle;
    QString sourceProbeName; // for XYProfile / ProbeMonitor

    QJsonObject toJson() const;
    static PlotSpec fromJson(const QJsonObject& obj);
};

struct ParametricRunItem {
    QString id;
    QString name;
    bool enabled = true;
    QString parameterKey = QStringLiteral("physics.kinematic_viscosity");
    QString parameterValue;
    QString status = QStringLiteral("Pending");
    QString resultDir;

    QJsonObject toJson() const;
    static ParametricRunItem fromJson(const QJsonObject& obj);
};

struct PluginJobSpec {
    QString id;
    QString name;
    QString solverName;
    QString executablePath;
    QString argumentsTemplate;
    QString inputSource = QStringLiteral("latest_results");
    QString status = QStringLiteral("Ready");

    QJsonObject toJson() const;
    static PluginJobSpec fromJson(const QJsonObject& obj);
};

struct SimulationDiagnostics {
    bool valid = false;
    QString errorMessage;
    QStringList warnings;
    std::array<std::uint32_t, 3> grid = {0u, 0u, 0u};
    std::uint64_t baseCells = 0u;
    std::uint64_t totalNestedCells = 0u;
    double dx = 1.0;
    double dt = 1.0;
    std::uint64_t steps = 0u;
    double nuLbm = 0.0;
    double tau = 0.5;
    double mach = 0.0;
    double reynolds = 0.0;
    double estimatedVramMiBPerGpu = 0.0;
    int totalGpus = 1;
};

struct SimulationModel {
    coollbm::generic::CoolLBMDeck deck;
    QVector<DerivedPartSpec> derivedParts;
    QVector<SceneSpec> scenes;
    QVector<PlotSpec> plots;
    QVector<CameraPreset> cameraPresets;
    QVector<ParametricRunItem> batchCases;
    QVector<PluginJobSpec> pluginJobs;
    QString activeResultPath;
    QString notes;

    static SimulationModel createTemplate(CaseTemplateKind kind);
    void ensureDefaultScenesAndPlots();
    SimulationDiagnostics computeDiagnostics() const;

    SceneSpec* findScene(const QString& sceneId);
    const SceneSpec* findScene(const QString& sceneId) const;
    DerivedPartSpec* findDerivedPart(const QString& partId);
    const DerivedPartSpec* findDerivedPart(const QString& partId) const;
    PlotSpec* findPlot(const QString& plotId);
    const PlotSpec* findPlot(const QString& plotId) const;

    QJsonObject toJson() const;
    static bool fromJson(const QJsonObject& obj, SimulationModel& out, QString& error);
};

QString derivedPartKindName(DerivedPartKind kind);
DerivedPartKind derivedPartKindFromName(const QString& name);
QString displayerKindName(DisplayerKind kind);
DisplayerKind displayerKindFromName(const QString& name);
QString representationName(SurfaceRepresentation rep);
SurfaceRepresentation representationFromName(const QString& name);
QString plotKindName(PlotKind kind);
PlotKind plotKindFromName(const QString& name);

} // namespace coollbm::gui
