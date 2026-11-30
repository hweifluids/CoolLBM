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
    LidDrivenCavity3D,
    CylinderWakeNestedIbmParticles,
    TurbulentChannelWallModel,
    RayleighBenardThermal,
    BluffBodyAerodynamics
};

enum class DerivedPartKind {
    DomainSurface,
    Slice,
    Clip,
    BoxCrop,
    Isosurface,
    Streamline,
    VectorGlyph,
    SurfaceLic,
    Volume,
    ParticleCloud
};

struct DerivedPartSpec {
    QString id;
    QString name;
    DerivedPartKind kind = DerivedPartKind::Slice;
    bool visible = true;
    bool applied = true;
    QString fieldName = QStringLiteral("velocity");
    int component = -1; // -1 = Magnitude, 0=X, 1=Y, 2=Z
    QString colorMap = QStringLiteral("Cool to Warm");
    bool autoRange = true;
    double rangeMin = 0.0;
    double rangeMax = 1.0;
    double opacity = 1.0;
    bool showWireframe = false;
    bool showEdges = false;
    bool solidColorMode = false;
    QColor solidColor = QColor("#8ea8b8");

    // Slice / Clip plane
    std::array<double, 3> planeOrigin = {0.0, 0.0, 0.0};
    std::array<double, 3> planeNormal = {0.0, 0.0, 1.0};
    bool interactiveWidget = false;

    // Box crop
    std::array<double, 3> boxMin = {0.0, 0.0, 0.0};
    std::array<double, 3> boxMax = {1.0, 1.0, 1.0};

    // Isosurface
    QVector<double> isoValues;
    bool autoP90Iso = true;

    // Streamlines
    std::array<double, 3> seedStart = {0.0, 0.0, 0.0};
    std::array<double, 3> seedEnd = {0.0, 1.0, 0.0};
    int seedCount = 24;
    double maxPropagation = 0.0; // 0 = auto domain diagonal
    double tubeRadius = 0.0;     // 0 = auto dx * 0.15

    // Vector Glyphs
    double glyphScale = 1.0;
    int glyphStride = 4;

    // Surface LIC
    int licSteps = 20;
    double licStepSize = 1.0;

    // Volume / Particles
    double volumeOpacityScale = 0.25;
    double particlePointSize = 4.0;

    QJsonObject toJson() const;
    static DerivedPartSpec fromJson(const QJsonObject& obj);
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
    QColor backgroundTop = QColor("#dce6ee");
    QColor backgroundBottom = QColor("#f7fafc");
    bool useGradientBackground = true;
    bool showDomainOutline = true;
    bool showBoundaryBadges = true;
    bool showNestingPlanes = true;
    bool showGeometryParts = true;
    bool showProbes = true;
    bool showOrientationAxes = true;
    bool showScalarBar = true;
    QString lightingMode = QStringLiteral("Headlight"); // Headlight, SceneLight, Directional
    double pbrMetallic = 0.08;
    double pbrRoughness = 0.45;
    bool osprayEnabled = false;
    int ospraySamples = 8;
    bool osprayDenoiser = true;

    QJsonObject toJson() const;
    static SceneVisualSettings fromJson(const QJsonObject& obj);
};

struct ParametricRunItem {
    QString id;
    QString name;
    bool enabled = true;
    QString parameterKey = QStringLiteral("physics.kinematic_viscosity");
    QString parameterValue;
    QString status = QStringLiteral("Pending"); // Pending, Running, Completed, Failed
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
    QVector<CameraPreset> cameraPresets;
    SceneVisualSettings visual;
    QVector<ParametricRunItem> batchCases;
    QVector<PluginJobSpec> pluginJobs;
    QString activeResultPath;
    QString notes;

    static SimulationModel createTemplate(CaseTemplateKind kind);
    SimulationDiagnostics computeDiagnostics() const;
    void syncDefaultDerivedPartsToDomain();

    QJsonObject toJson() const;
    static bool fromJson(const QJsonObject& obj, SimulationModel& out, QString& error);
};

QString derivedPartKindName(DerivedPartKind kind);
DerivedPartKind derivedPartKindFromName(const QString& name);

} // namespace coollbm::gui
