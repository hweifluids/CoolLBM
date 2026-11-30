#include "SimulationModel.hpp"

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
    return QUuid::createUuid().toString(QUuid::WithoutBraces);
}

} // namespace

QString derivedPartKindName(const DerivedPartKind kind) {
    switch (kind) {
    case DerivedPartKind::DomainSurface: return QStringLiteral("DomainSurface");
    case DerivedPartKind::Slice:         return QStringLiteral("Slice");
    case DerivedPartKind::Clip:          return QStringLiteral("Clip");
    case DerivedPartKind::BoxCrop:       return QStringLiteral("BoxCrop");
    case DerivedPartKind::Isosurface:    return QStringLiteral("Isosurface");
    case DerivedPartKind::Streamline:    return QStringLiteral("Streamline");
    case DerivedPartKind::VectorGlyph:   return QStringLiteral("VectorGlyph");
    case DerivedPartKind::SurfaceLic:    return QStringLiteral("SurfaceLic");
    case DerivedPartKind::Volume:        return QStringLiteral("Volume");
    case DerivedPartKind::ParticleCloud: return QStringLiteral("ParticleCloud");
    }
    return QStringLiteral("Slice");
}

DerivedPartKind derivedPartKindFromName(const QString& name) {
    const QString k = name.trimmed().toLower();
    if (k == "domainsurface") return DerivedPartKind::DomainSurface;
    if (k == "clip") return DerivedPartKind::Clip;
    if (k == "boxcrop") return DerivedPartKind::BoxCrop;
    if (k == "isosurface") return DerivedPartKind::Isosurface;
    if (k == "streamline") return DerivedPartKind::Streamline;
    if (k == "vectorglyph") return DerivedPartKind::VectorGlyph;
    if (k == "surfacelic") return DerivedPartKind::SurfaceLic;
    if (k == "volume") return DerivedPartKind::Volume;
    if (k == "particlecloud") return DerivedPartKind::ParticleCloud;
    return DerivedPartKind::Slice;
}

QJsonObject DerivedPartSpec::toJson() const {
    QJsonObject o;
    o["id"] = id.isEmpty() ? newId() : id;
    o["name"] = name;
    o["kind"] = derivedPartKindName(kind);
    o["visible"] = visible;
    o["applied"] = applied;
    o["fieldName"] = fieldName;
    o["component"] = component;
    o["colorMap"] = colorMap;
    o["autoRange"] = autoRange;
    o["rangeMin"] = rangeMin;
    o["rangeMax"] = rangeMax;
    o["opacity"] = opacity;
    o["showWireframe"] = showWireframe;
    o["showEdges"] = showEdges;
    o["solidColorMode"] = solidColorMode;
    o["solidColor"] = solidColor.name(QColor::HexArgb);
    o["planeOrigin"] = vec3ToJson(planeOrigin);
    o["planeNormal"] = vec3ToJson(planeNormal);
    o["interactiveWidget"] = interactiveWidget;
    o["boxMin"] = vec3ToJson(boxMin);
    o["boxMax"] = vec3ToJson(boxMax);
    QJsonArray isos;
    for (double v : isoValues) isos.append(v);
    o["isoValues"] = isos;
    o["autoP90Iso"] = autoP90Iso;
    o["seedStart"] = vec3ToJson(seedStart);
    o["seedEnd"] = vec3ToJson(seedEnd);
    o["seedCount"] = seedCount;
    o["maxPropagation"] = maxPropagation;
    o["tubeRadius"] = tubeRadius;
    o["glyphScale"] = glyphScale;
    o["glyphStride"] = glyphStride;
    o["licSteps"] = licSteps;
    o["licStepSize"] = licStepSize;
    o["volumeOpacityScale"] = volumeOpacityScale;
    o["particlePointSize"] = particlePointSize;
    return o;
}

DerivedPartSpec DerivedPartSpec::fromJson(const QJsonObject& o) {
    DerivedPartSpec d;
    d.id = o["id"].toString(newId());
    d.name = o["name"].toString("Derived Part");
    d.kind = derivedPartKindFromName(o["kind"].toString());
    d.visible = o["visible"].toBool(true);
    d.applied = o["applied"].toBool(true);
    d.fieldName = o["fieldName"].toString("velocity");
    d.component = o["component"].toInt(-1);
    d.colorMap = o["colorMap"].toString("Cool to Warm");
    d.autoRange = o["autoRange"].toBool(true);
    d.rangeMin = o["rangeMin"].toDouble(0.0);
    d.rangeMax = o["rangeMax"].toDouble(1.0);
    d.opacity = o["opacity"].toDouble(1.0);
    d.showWireframe = o["showWireframe"].toBool(false);
    d.showEdges = o["showEdges"].toBool(false);
    d.solidColorMode = o["solidColorMode"].toBool(false);
    d.solidColor = QColor(o["solidColor"].toString("#8ea8b8"));
    d.planeOrigin = vec3FromJson(o["planeOrigin"], d.planeOrigin);
    d.planeNormal = vec3FromJson(o["planeNormal"], d.planeNormal);
    d.interactiveWidget = o["interactiveWidget"].toBool(false);
    d.boxMin = vec3FromJson(o["boxMin"], d.boxMin);
    d.boxMax = vec3FromJson(o["boxMax"], d.boxMax);
    for (const QJsonValue& iv : o["isoValues"].toArray()) d.isoValues.push_back(iv.toDouble());
    d.autoP90Iso = o["autoP90Iso"].toBool(true);
    d.seedStart = vec3FromJson(o["seedStart"], d.seedStart);
    d.seedEnd = vec3FromJson(o["seedEnd"], d.seedEnd);
    d.seedCount = std::clamp(o["seedCount"].toInt(24), 2, 512);
    d.maxPropagation = o["maxPropagation"].toDouble(0.0);
    d.tubeRadius = o["tubeRadius"].toDouble(0.0);
    d.glyphScale = o["glyphScale"].toDouble(1.0);
    d.glyphStride = std::clamp(o["glyphStride"].toInt(4), 1, 64);
    d.licSteps = std::clamp(o["licSteps"].toInt(20), 4, 100);
    d.licStepSize = o["licStepSize"].toDouble(1.0);
    d.volumeOpacityScale = o["volumeOpacityScale"].toDouble(0.25);
    d.particlePointSize = o["particlePointSize"].toDouble(4.0);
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
    c.name = o["name"].toString("View");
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
    o["showDomainOutline"] = showDomainOutline;
    o["showBoundaryBadges"] = showBoundaryBadges;
    o["showNestingPlanes"] = showNestingPlanes;
    o["showGeometryParts"] = showGeometryParts;
    o["showProbes"] = showProbes;
    o["showOrientationAxes"] = showOrientationAxes;
    o["showScalarBar"] = showScalarBar;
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
    v.backgroundTop = QColor(o["backgroundTop"].toString("#dce6ee"));
    v.backgroundBottom = QColor(o["backgroundBottom"].toString("#f7fafc"));
    v.useGradientBackground = o["useGradientBackground"].toBool(true);
    v.showDomainOutline = o["showDomainOutline"].toBool(true);
    v.showBoundaryBadges = o["showBoundaryBadges"].toBool(true);
    v.showNestingPlanes = o["showNestingPlanes"].toBool(true);
    v.showGeometryParts = o["showGeometryParts"].toBool(true);
    v.showProbes = o["showProbes"].toBool(true);
    v.showOrientationAxes = o["showOrientationAxes"].toBool(true);
    v.showScalarBar = o["showScalarBar"].toBool(true);
    v.lightingMode = o["lightingMode"].toString("Headlight");
    v.pbrMetallic = o["pbrMetallic"].toDouble(0.08);
    v.pbrRoughness = o["pbrRoughness"].toDouble(0.45);
    v.osprayEnabled = o["osprayEnabled"].toBool(false);
    v.ospraySamples = std::clamp(o["ospraySamples"].toInt(8), 1, 256);
    v.osprayDenoiser = o["osprayDenoiser"].toBool(true);
    return v;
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
    return o;
}

ParametricRunItem ParametricRunItem::fromJson(const QJsonObject& o) {
    ParametricRunItem r;
    r.id = o["id"].toString(newId());
    r.name = o["name"].toString("DesignPoint");
    r.enabled = o["enabled"].toBool(true);
    r.parameterKey = o["parameterKey"].toString("physics.kinematic_viscosity");
    r.parameterValue = o["parameterValue"].toString();
    r.status = o["status"].toString("Pending");
    r.resultDir = o["resultDir"].toString();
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
    j.name = o["name"].toString("Post-Processing Job");
    j.solverName = o["solverName"].toString();
    j.executablePath = o["executablePath"].toString();
    j.argumentsTemplate = o["argumentsTemplate"].toString();
    j.inputSource = o["inputSource"].toString("latest_results");
    j.status = o["status"].toString("Ready");
    return j;
}

void SimulationModel::syncDefaultDerivedPartsToDomain() {
    const auto d = computeDiagnostics();
    const double lx = d.valid ? d.grid[0] * d.dx : std::max(1.0, deck.size[0]);
    const double ly = d.valid ? d.grid[1] * d.dx : std::max(1.0, deck.size[1]);
    const double lz = d.valid ? d.grid[2] * d.dx : std::max(1.0, deck.size[2]);
    const double ox = deck.origin[0];
    const double oy = deck.origin[1];
    const double oz = deck.origin[2];

    derivedParts.clear();

    DerivedPartSpec sliceY;
    sliceY.id = newId();
    sliceY.name = QStringLiteral("Mid-Plane Slice (Y)");
    sliceY.kind = DerivedPartKind::Slice;
    sliceY.planeOrigin = {ox + 0.5 * lx, oy + 0.5 * ly, oz + 0.5 * lz};
    sliceY.planeNormal = {0.0, 1.0, 0.0};
    sliceY.fieldName = QStringLiteral("velocity");
    sliceY.colorMap = QStringLiteral("Cool to Warm");
    derivedParts.push_back(sliceY);

    DerivedPartSpec sliceZ;
    sliceZ.id = newId();
    sliceZ.name = QStringLiteral("Horizontal Plane (Z)");
    sliceZ.kind = DerivedPartKind::Slice;
    sliceZ.visible = false;
    sliceZ.planeOrigin = {ox + 0.5 * lx, oy + 0.5 * ly, oz + 0.25 * lz};
    sliceZ.planeNormal = {0.0, 0.0, 1.0};
    sliceZ.fieldName = QStringLiteral("velocity");
    sliceZ.colorMap = QStringLiteral("Viridis");
    derivedParts.push_back(sliceZ);

    DerivedPartSpec stream;
    stream.id = newId();
    stream.name = QStringLiteral("Streamlines");
    stream.kind = DerivedPartKind::Streamline;
    stream.visible = false;
    stream.seedStart = {ox + 0.1 * lx, oy + 0.15 * ly, oz + 0.5 * lz};
    stream.seedEnd = {ox + 0.1 * lx, oy + 0.85 * ly, oz + 0.5 * lz};
    stream.seedCount = 24;
    stream.fieldName = QStringLiteral("velocity");
    stream.colorMap = QStringLiteral("Turbo");
    derivedParts.push_back(stream);

    DerivedPartSpec iso;
    iso.id = newId();
    iso.name = QStringLiteral("Velocity Isosurface");
    iso.kind = DerivedPartKind::Isosurface;
    iso.visible = false;
    iso.autoP90Iso = true;
    iso.opacity = 0.72;
    iso.fieldName = QStringLiteral("velocity");
    iso.colorMap = QStringLiteral("Plasma");
    derivedParts.push_back(iso);
}

SimulationModel SimulationModel::createTemplate(const CaseTemplateKind kind) {
    SimulationModel m;
    using namespace coollbm::generic;

    auto setWall = [](FaceBoundarySpec& f) { f = FaceBoundarySpec{}; f.type = BoundaryType::Wall; };
    auto setPeriodic = [](FaceBoundarySpec& f) { f = FaceBoundarySpec{}; f.type = BoundaryType::Periodic; };

    switch (kind) {
    case CaseTemplateKind::LidDrivenCavity3D: {
        m.deck.case_name = "lid_driven_cavity_3d";
        m.deck.unit_mode = UnitMode::Lattice;
        m.deck.has_resolution = true;
        m.deck.resolution = {48u, 48u, 48u};
        m.deck.has_steps = true;
        m.deck.steps = 1500u;
        m.deck.velocity_set = Momentum_Lattice::Q19;
        m.deck.ddf_storage = DDF_Storage::FP16C;
        m.deck.kinematic_viscosity = 0.012; // Re = 0.1 * 48 / 0.012 = 400
        for (int i = 0; i < 6; ++i) setWall(m.deck.faces[i]);
        m.deck.faces[static_cast<int>(FaceId::Top)].velocity = {0.1, 0.0, 0.0};

        ProbeSpec p;
        p.name = "center_point";
        p.position = {24.0, 24.0, 24.0};
        p.interval = 10u;
        m.deck.probes.push_back(p);

        ProbeSpec line;
        line.name = "vertical_centerline";
        line.is_line = true;
        line.start = {24.0, 24.0, 1.0};
        line.end = {24.0, 24.0, 47.0};
        line.count = 32u;
        line.interval = 50u;
        m.deck.probes.push_back(line);

        m.deck.statistics_enabled = true;
        m.deck.statistics_window_steps = 500u;
        m.deck.output_vtk = true;
        m.deck.output_vtkhdf = true;
        m.deck.unsteady_interval = 500u;
        break;
    }
    case CaseTemplateKind::CylinderWakeNestedIbmParticles: {
        m.deck.case_name = "cylinder_nested_ibm_particles";
        m.deck.unit_mode = UnitMode::SI;
        m.deck.reference_velocity = 8.0;
        m.deck.lbm_reference_velocity = 0.08;
        m.deck.density = 1.225;
        m.deck.has_size = true;
        m.deck.size = {64.0, 32.0, 24.0};
        m.deck.cell_size = 1.0;
        m.deck.has_steps = true;
        m.deck.steps = 600u;
        m.deck.kinematic_viscosity = 0.01;
        m.deck.sgs.enabled = true;
        m.deck.sgs.smagorinsky_constant = 0.12f;
        m.deck.wall_model.enabled = true;
        m.deck.wall_model.surface_ibm = true;
        m.deck.surface_ibm.enabled = true;
        m.deck.initial_velocity = {8.0, 0.0, 0.0};

        for (int i = 0; i < 6; ++i) setPeriodic(m.deck.faces[i]);
        m.deck.faces[static_cast<int>(FaceId::West)].type = BoundaryType::Velocity;
        m.deck.faces[static_cast<int>(FaceId::West)].velocity = {8.0, 0.0, 0.0};
        m.deck.faces[static_cast<int>(FaceId::East)].type = BoundaryType::Open;
        m.deck.faces[static_cast<int>(FaceId::Bottom)].type = BoundaryType::Wall;
        m.deck.faces[static_cast<int>(FaceId::Top)].type = BoundaryType::FreeSlip;

        GeometrySpec cyl;
        cyl.kind = GeometryKind::Cylinder;
        cyl.name = "CircularCylinder";
        cyl.center = {20.0, 16.0, 8.0};
        cyl.radius = 3.0;
        cyl.height = 14.0;
        cyl.axis = 'z';
        cyl.surface_ibm = true;
        m.deck.geometries.push_back(cyl);

        m.deck.nesting_enabled = true;
        m.deck.nesting_z_interfaces = {12.0};

        m.deck.particles.enabled = true;
        m.deck.particles.mode = coollbm::particle_advection::Mode::Automatic;
        m.deck.particles.integrator = coollbm::particle_advection::Integrator::Rk4;
        m.deck.particles.release_time_s = 0.0;
        m.deck.particles.release_interval_s = 0.25;
        m.deck.particles.automatic_spacing_m = std::array<double, 3>{8.0, 4.0, 4.0};
        m.deck.particles.output_interval_s = 0.5;
        m.deck.particles.lifetime_s = 6.0;
        m.deck.particles.max_particles = 50000u;

        ProbeSpec wake;
        wake.name = "wake_probe";
        wake.position = {32.0, 16.0, 8.0};
        wake.interval = 5u;
        m.deck.probes.push_back(wake);

        m.deck.statistics_enabled = true;
        m.deck.statistics_window_steps = 300u;
        m.deck.output_vtk = true;
        m.deck.output_vtkhdf = true;
        break;
    }
    case CaseTemplateKind::TurbulentChannelWallModel: {
        m.deck.case_name = "turbulent_channel_wmles";
        m.deck.unit_mode = UnitMode::SI;
        m.deck.reference_velocity = 10.0;
        m.deck.lbm_reference_velocity = 0.08;
        m.deck.density = 1.225;
        m.deck.has_size = true;
        m.deck.size = {80.0, 32.0, 24.0};
        m.deck.cell_size = 1.0;
        m.deck.has_steps = true;
        m.deck.steps = 1200u;
        m.deck.kinematic_viscosity = 1.5e-5;
        m.deck.sgs.enabled = true;
        m.deck.sgs.smagorinsky_constant = 0.10f;
        m.deck.wall_model.enabled = true;
        m.deck.wall_model.z0_ground_m = 0.005f;
        m.deck.wall_model.z0_building_m = 0.005f;
        m.deck.wall_model.sgs_layers = 0u;
        m.deck.initial_velocity = {10.0, 0.0, 0.0};

        for (int i = 0; i < 6; ++i) setPeriodic(m.deck.faces[i]);
        m.deck.faces[static_cast<int>(FaceId::West)].type = BoundaryType::Velocity;
        m.deck.faces[static_cast<int>(FaceId::West)].velocity = {10.0, 0.0, 0.0};
        m.deck.faces[static_cast<int>(FaceId::East)].type = BoundaryType::Open;
        m.deck.faces[static_cast<int>(FaceId::Bottom)].type = BoundaryType::Wall;
        m.deck.faces[static_cast<int>(FaceId::Top)].type = BoundaryType::Wall;

        m.deck.vk_inlet.enable = true;
        m.deck.vk_inlet.ti = 0.10f;
        m.deck.vk_inlet.L_si = 10.0f;
        m.deck.vk_inlet.nmodes = 128;

        ProbeSpec prof;
        prof.name = "wall_normal_profile";
        prof.is_line = true;
        prof.start = {60.0, 16.0, 0.5};
        prof.end = {60.0, 16.0, 23.5};
        prof.count = 24u;
        prof.interval = 10u;
        m.deck.probes.push_back(prof);

        m.deck.statistics_enabled = true;
        m.deck.statistics_window_steps = 600u;
        m.deck.output_vtk = true;
        m.deck.output_vtkhdf = true;
        break;
    }
    case CaseTemplateKind::RayleighBenardThermal: {
        m.deck.case_name = "rayleigh_benard_convection";
        m.deck.unit_mode = UnitMode::SI;
        m.deck.reference_velocity = 1.0;
        m.deck.lbm_reference_velocity = 0.06;
        m.deck.density = 1.2;
        m.deck.reference_temperature = 300.0;
        m.deck.temperature_scale = 10.0;
        m.deck.has_size = true;
        m.deck.size = {48.0, 24.0, 24.0};
        m.deck.cell_size = 1.0;
        m.deck.has_steps = true;
        m.deck.steps = 1500u;
        m.deck.thermal_enabled = true;
        m.deck.thermal_lattice = Temperature_Lattice::Q7;
        m.deck.buoyancy = true;
        m.deck.gravity = {0.0, 0.0, -9.81};
        m.deck.thermal_expansion = 3.3e-3;
        m.deck.kinematic_viscosity = 0.02;
        m.deck.thermal_diffusivity = 0.028;
        m.deck.initial_temperature = 300.0;

        for (int i = 0; i < 6; ++i) setPeriodic(m.deck.faces[i]);
        m.deck.faces[static_cast<int>(FaceId::Bottom)].type = BoundaryType::Wall;
        m.deck.faces[static_cast<int>(FaceId::Bottom)].temperature = 310.0;
        m.deck.faces[static_cast<int>(FaceId::Top)].type = BoundaryType::Wall;
        m.deck.faces[static_cast<int>(FaceId::Top)].temperature = 290.0;

        m.deck.output_vtk = true;
        m.deck.output_vtkhdf = true;
        m.deck.unsteady_interval = 300u;
        break;
    }
    case CaseTemplateKind::BluffBodyAerodynamics: {
        m.deck.case_name = "bluff_body_aerodynamics";
        m.deck.unit_mode = UnitMode::SI;
        m.deck.reference_velocity = 12.0;
        m.deck.lbm_reference_velocity = 0.08;
        m.deck.density = 1.225;
        m.deck.has_size = true;
        m.deck.size = {96.0, 48.0, 32.0};
        m.deck.cell_size = 1.0;
        m.deck.has_steps = true;
        m.deck.steps = 1000u;
        m.deck.kinematic_viscosity = 1.48e-5;
        m.deck.sgs.enabled = true;
        m.deck.sgs.smagorinsky_constant = 0.10f;
        m.deck.wall_model.enabled = true;
        m.deck.wall_model.z0_ground_m = 0.003f;
        m.deck.wall_model.z0_building_m = 0.01f;
        m.deck.wall_model.sgs_layers = 0u;
        m.deck.surface_ibm.enabled = true;
        m.deck.initial_velocity = {12.0, 0.0, 0.0};

        for (int i = 0; i < 6; ++i) setPeriodic(m.deck.faces[i]);
        m.deck.faces[static_cast<int>(FaceId::West)].type = BoundaryType::Velocity;
        m.deck.faces[static_cast<int>(FaceId::West)].velocity = {12.0, 0.0, 0.0};
        m.deck.faces[static_cast<int>(FaceId::East)].type = BoundaryType::Open;
        m.deck.faces[static_cast<int>(FaceId::Bottom)].type = BoundaryType::Wall;
        m.deck.faces[static_cast<int>(FaceId::Top)].type = BoundaryType::FreeSlip;

        m.deck.top_sponge.enabled = true;
        m.deck.top_sponge.thickness = 8.0;
        m.deck.top_sponge.tau = 4.0;

        GeometrySpec box;
        box.kind = GeometryKind::Box;
        box.name = "HighRisePrism";
        box.has_min_max = true;
        box.min_corner = {26.0, 19.0, 0.0};
        box.max_corner = {36.0, 29.0, 18.0};
        box.surface_ibm = true;
        m.deck.geometries.push_back(box);

        ProbeSpec rake;
        rake.name = "wake_rake";
        rake.is_line = true;
        rake.start = {46.0, 14.0, 6.0};
        rake.end = {46.0, 34.0, 6.0};
        rake.count = 16u;
        rake.interval = 5u;
        m.deck.probes.push_back(rake);

        m.deck.statistics_enabled = true;
        m.deck.statistics_window_steps = 500u;
        m.deck.output_vtk = true;
        m.deck.output_vtkhdf = true;
        break;
    }
    }

    std::string err;
    coollbm::generic::resolve_coollbm_deck(m.deck, err);
    m.syncDefaultDerivedPartsToDomain();
    return m;
}

SimulationDiagnostics SimulationModel::computeDiagnostics() const {
    SimulationDiagnostics diag;
    coollbm::generic::CoolLBMDeck copy = deck;
    std::string err;
    diag.valid = coollbm::generic::resolve_coollbm_deck(copy, err);
    if (!diag.valid) {
        diag.errorMessage = QString::fromStdString(err);
        return diag;
    }

    diag.grid = copy.resolved_grid;
    diag.dx = copy.resolved_dx;
    diag.dt = copy.resolved_dt;
    diag.steps = copy.resolved_steps;
    diag.nuLbm = copy.resolved_nu_lbm;
    diag.tau = 3.0 * copy.resolved_nu_lbm + 0.5;
    diag.baseCells = static_cast<std::uint64_t>(diag.grid[0]) * diag.grid[1] * diag.grid[2];
    diag.totalGpus = std::max(1, static_cast<int>(copy.gpu_split[0] * copy.gpu_split[1] * copy.gpu_split[2]));

    // Estimate total cells including vertical nesting refinement
    std::uint64_t totalCells = diag.baseCells;
    if (copy.nesting_enabled && !copy.nesting_z_interfaces.empty()) {
        double h = copy.nesting_z_interfaces.front();
        const double zAir = std::max(1e-6, static_cast<double>(diag.grid[2]) * diag.dx);
        const double frac = std::clamp(h / zAir, 0.0, 1.0);
        // 2x refinement in x,y,z = 8x cells in the refined layer
        totalCells = static_cast<std::uint64_t>(diag.baseCells * (1.0 - frac + 8.0 * frac));
        if (copy.nesting_z_interfaces.size() >= 2u) {
            const double frac2 = std::clamp(copy.nesting_z_interfaces[0] / zAir, 0.0, 1.0);
            totalCells += static_cast<std::uint64_t>(diag.baseCells * 56.0 * frac2);
        }
    }
    diag.totalNestedCells = totalCells;

    // Characteristic velocity & dimensionless numbers
    double uChar = copy.unit_mode == coollbm::generic::UnitMode::SI
        ? std::max(copy.reference_velocity, 1e-6)
        : 0.0;
    if (copy.unit_mode == coollbm::generic::UnitMode::Lattice) {
        for (const auto& f : copy.faces) {
            const double m = std::sqrt(f.velocity[0] * f.velocity[0] + f.velocity[1] * f.velocity[1] + f.velocity[2] * f.velocity[2]);
            uChar = std::max(uChar, m);
        }
        const double u0 = std::sqrt(copy.initial_velocity[0] * copy.initial_velocity[0] +
                                    copy.initial_velocity[1] * copy.initial_velocity[1] +
                                    copy.initial_velocity[2] * copy.initial_velocity[2]);
        uChar = std::max(uChar, u0);
        if (uChar <= 1e-12) uChar = 0.08;
    }
    const double uLbm = uChar * copy.resolved_u_scale;
    diag.mach = uLbm * std::sqrt(3.0);
    const double lChar = std::min({diag.grid[0] * diag.dx, diag.grid[1] * diag.dx, diag.grid[2] * diag.dx});
    diag.reynolds = copy.kinematic_viscosity > 0.0 ? (uChar * lChar / copy.kinematic_viscosity) : 0.0;

    // Accurate VRAM estimator matching CoolLBM field_table
    const double q = (copy.velocity_set == Momentum_Lattice::Q27) ? 27.0 : 19.0;
    const double ddfBytesPerPop = (copy.ddf_storage == DDF_Storage::FP32) ? 4.0 : 2.0;
    double bytesPerCell = q * ddfBytesPerPop + 17.0; // DDF + rho(4) + u(12) + flags(1)
    if (copy.thermal_enabled) {
        const double qT = (copy.thermal_lattice == Temperature_Lattice::Q19) ? 19.0 : 7.0;
        bytesPerCell += qT * 4.0 + 4.0;
    }
    if (copy.statistics_enabled) {
        bytesPerCell += copy.thermal_enabled ? 32.0 : 28.0; // Welford mean + M2
    }
    if (copy.surface_ibm.enabled) {
        bytesPerCell += 12.0; // forcing buffer overhead
    }
    diag.estimatedVramMiBPerGpu =
        (static_cast<double>(totalCells) * bytesPerCell / static_cast<double>(diag.totalGpus)) / (1024.0 * 1024.0);

    if (diag.tau < 0.505 && !copy.sgs.enabled) {
        diag.warnings << QStringLiteral("Low relaxation time tau=%1 without SGS LES may be unstable; enable Smagorinsky SGS or increase resolution.")
                             .arg(diag.tau, 0, 'f', 5);
    }
    if (diag.mach > 0.30) {
        diag.warnings << QStringLiteral("Estimated lattice Mach number Ma=%1 exceeds 0.30 (weakly compressible limit); reduce lbm_reference_velocity.")
                             .arg(diag.mach, 0, 'f', 3);
    }
    if (copy.surface_ibm.enabled && copy.geometries.empty()) {
        diag.warnings << QStringLiteral("SurfaceIBM is enabled, but no geometry part has been added yet.");
    }
    return diag;
}

QJsonObject SimulationModel::toJson() const {
    QJsonObject root;
    root["schema"] = QStringLiteral("coollbm.project.v1");
    root["deck_toml"] = QString::fromStdString(coollbm::generic::format_coollbm_deck_toml(deck));
    root["visual"] = visual.toJson();
    root["activeResultPath"] = activeResultPath;
    root["notes"] = notes;

    QJsonArray dpArr;
    for (const auto& dp : derivedParts) dpArr.append(dp.toJson());
    root["derivedParts"] = dpArr;

    QJsonArray camArr;
    for (const auto& cam : cameraPresets) camArr.append(cam.toJson());
    root["cameraPresets"] = camArr;

    QJsonArray batchArr;
    for (const auto& b : batchCases) batchArr.append(b.toJson());
    root["batchCases"] = batchArr;

    QJsonArray plugArr;
    for (const auto& p : pluginJobs) plugArr.append(p.toJson());
    root["pluginJobs"] = plugArr;
    return root;
}

bool SimulationModel::fromJson(const QJsonObject& obj, SimulationModel& out, QString& error) {
    SimulationModel parsed;
    const QString toml = obj["deck_toml"].toString();
    if (toml.isEmpty()) {
        error = QStringLiteral("Project metadata is missing 'deck_toml'.");
        return false;
    }
    std::string parseErr;
    if (!coollbm::generic::parse_coollbm_deck_text(toml.toStdString(), {}, parsed.deck, parseErr)) {
        error = QString::fromStdString(parseErr);
        return false;
    }
    if (obj["visual"].isObject()) {
        parsed.visual = SceneVisualSettings::fromJson(obj["visual"].toObject());
    }
    parsed.activeResultPath = obj["activeResultPath"].toString();
    parsed.notes = obj["notes"].toString();

    for (const QJsonValue& v : obj["derivedParts"].toArray()) {
        if (v.isObject()) parsed.derivedParts.push_back(DerivedPartSpec::fromJson(v.toObject()));
    }
    for (const QJsonValue& v : obj["cameraPresets"].toArray()) {
        if (v.isObject()) parsed.cameraPresets.push_back(CameraPreset::fromJson(v.toObject()));
    }
    for (const QJsonValue& v : obj["batchCases"].toArray()) {
        if (v.isObject()) parsed.batchCases.push_back(ParametricRunItem::fromJson(v.toObject()));
    }
    for (const QJsonValue& v : obj["pluginJobs"].toArray()) {
        if (v.isObject()) parsed.pluginJobs.push_back(PluginJobSpec::fromJson(v.toObject()));
    }
    if (parsed.derivedParts.isEmpty()) parsed.syncDefaultDerivedPartsToDomain();
    out = std::move(parsed);
    return true;
}

} // namespace coollbm::gui
