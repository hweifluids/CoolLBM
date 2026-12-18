#include "deck.hpp"
#include "toml_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>

namespace coollbm::generic {

CoolLBMDeck::CoolLBMDeck() {
    // Generic solver defaults: plain no-slip/periodic, SGS off unless requested,
    // wall model off unless requested, VK inlet off unless requested.
    sgs.enabled = false;
    sgs.smagorinsky_constant = 0.173265956f;
    sgs.scalar_coupling = true;
    sgs.turbulent_prandtl = 1.0f;

    wall_model.enabled = false;
    wall_model.z0_ground_m = 0.0f;
    wall_model.z0_building_m = 0.0f;
    wall_model.sgs_layers = 3u;
    wall_model.surface_ibm = true;

    vk_inlet.enable = false;
    vk_inlet.inflow_only = true;

    statistics_turbulence.tke = true;
    statistics_turbulence.ti = true;
    statistics_turbulence.tls = true;
}

const char* unit_mode_name(const UnitMode mode) noexcept {
    return mode == UnitMode::SI ? "si" : "lattice";
}

const char* face_name(const FaceId face) noexcept {
    switch (face) {
    case FaceId::West: return "west";
    case FaceId::East: return "east";
    case FaceId::South: return "south";
    case FaceId::North: return "north";
    case FaceId::Bottom: return "bottom";
    case FaceId::Top: return "top";
    }
    return "unknown";
}

const char* boundary_type_name(const BoundaryType type) noexcept {
    switch (type) {
    case BoundaryType::Periodic: return "periodic";
    case BoundaryType::Wall: return "wall";
    case BoundaryType::FreeSlip: return "free_slip";
    case BoundaryType::Velocity: return "velocity";
    case BoundaryType::Pressure: return "pressure";
    case BoundaryType::Open: return "open";
    }
    return "unknown";
}

namespace {

const char* pressure_integration_name(coollbm::solver::Curved_Wall_Pressure_Integration mode) {
    using Integration = coollbm::solver::Curved_Wall_Pressure_Integration;
    switch (mode) {
        case Integration::MomentumBalance: return "momentum_balance";
        case Integration::GaussLinks: return "gauss_links";
        case Integration::StlExact: return "stl_exact";
        case Integration::StlTangent: return "stl_tangent";
    }
    return "unknown";
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool read_bool(const TomlValue& tbl, const std::string& key, bool& out, std::string& error) {
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (v->type != TomlValue::Type::Bool) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a boolean";
        return false;
    }
    out = v->bool_val;
    return true;
}

bool read_string(const TomlValue& tbl, const std::string& key, std::string& out, std::string& error) {
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (v->type != TomlValue::Type::String) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a string";
        return false;
    }
    out = v->string_val;
    return true;
}

bool read_double(const TomlValue& tbl, const std::string& key, double& out, bool& present, std::string& error) {
    present = false;
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (!v->is_number() || !std::isfinite(v->as_number())) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a finite number";
        return false;
    }
    out = v->as_number();
    present = true;
    return true;
}

bool read_double(const TomlValue& tbl, const std::string& key, double& out, std::string& error) {
    bool present = false;
    return read_double(tbl, key, out, present, error);
}

bool read_u64(const TomlValue& tbl, const std::string& key, std::uint64_t& out, bool& present, std::string& error) {
    present = false;
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (v->type != TomlValue::Type::Int || v->int_val < 0) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a non-negative integer";
        return false;
    }
    out = static_cast<std::uint64_t>(v->int_val);
    present = true;
    return true;
}

bool read_u64(const TomlValue& tbl, const std::string& key, std::uint64_t& out, std::string& error) {
    bool present = false;
    return read_u64(tbl, key, out, present, error);
}

bool read_vec3_double(const TomlValue& tbl, const std::string& key, std::array<double, 3>& out,
                      bool& present, std::string& error) {
    present = false;
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (!v->is_array() || v->array_val.size() != 3u) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a 3-element numeric array";
        return false;
    }
    for (std::size_t i = 0u; i < 3u; ++i) {
        if (!v->array_val[i].is_number() || !std::isfinite(v->array_val[i].as_number())) {
            error = "line " + std::to_string(v->line) + ": key '" + key + "' elements must be finite numbers";
            return false;
        }
        out[i] = v->array_val[i].as_number();
    }
    present = true;
    return true;
}

bool read_vec3_double(const TomlValue& tbl, const std::string& key, std::array<double, 3>& out, std::string& error) {
    bool present = false;
    return read_vec3_double(tbl, key, out, present, error);
}

bool read_vec3_u32(const TomlValue& tbl, const std::string& key, std::array<std::uint32_t, 3>& out,
                   bool& present, std::string& error) {
    present = false;
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (!v->is_array() || v->array_val.size() != 3u) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a 3-element positive integer array";
        return false;
    }
    for (std::size_t i = 0u; i < 3u; ++i) {
        if (v->array_val[i].type != TomlValue::Type::Int || v->array_val[i].int_val <= 0 ||
            v->array_val[i].int_val > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
            error = "line " + std::to_string(v->line) + ": key '" + key + "' elements must be positive 32-bit integers";
            return false;
        }
        out[i] = static_cast<std::uint32_t>(v->array_val[i].int_val);
    }
    present = true;
    return true;
}

bool read_double_list(const TomlValue& tbl, const std::string& key, std::vector<double>& out,
                      bool& present, std::string& error) {
    present = false;
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (!v->is_array()) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be an array";
        return false;
    }
    out.clear();
    out.reserve(v->array_val.size());
    for (const TomlValue& elem : v->array_val) {
        if (!elem.is_number() || !std::isfinite(elem.as_number())) {
            error = "line " + std::to_string(elem.line) + ": key '" + key + "' elements must be finite numbers";
            return false;
        }
        out.push_back(elem.as_number());
    }
    present = true;
    return true;
}

bool parse_boundary_face(const TomlValue& tbl, const std::string& sec_name,
                         FaceBoundarySpec& face, std::string& error) {
    static const std::set<std::string> allowed = {
        "type", "velocity", "density", "profile", "profile_file", "temperature"
    };
    if (!validate_allowed_keys(tbl, sec_name, allowed, error)) return false;

    std::string type_str;
    if (!read_string(tbl, "type", type_str, error)) return false;
    if (!type_str.empty()) {
        const std::string t = to_lower(type_str);
        if (t == "periodic") face.type = BoundaryType::Periodic;
        else if (t == "wall" || t == "no_slip" || t == "noslip") face.type = BoundaryType::Wall;
        else if (t == "free_slip" || t == "freeslip" || t == "slip") face.type = BoundaryType::FreeSlip;
        else if (t == "velocity" || t == "inlet" || t == "dirichlet") face.type = BoundaryType::Velocity;
        else if (t == "pressure" || t == "outlet_pressure") face.type = BoundaryType::Pressure;
        else if (t == "open" || t == "outflow" || t == "outlet") face.type = BoundaryType::Open;
        else {
            error = "[" + sec_name + "]: unknown boundary type '" + type_str + "'";
            return false;
        }
    }

    if (!read_vec3_double(tbl, "velocity", face.velocity, error)) return false;

    double dens = 0.0;
    bool has_dens = false;
    if (!read_double(tbl, "density", dens, has_dens, error)) return false;
    if (has_dens) {
        if (!(dens > 0.0)) {
            error = "[" + sec_name + "]: density must be positive";
            return false;
        }
        face.density = dens;
    }

    std::string prof_str;
    if (!read_string(tbl, "profile", prof_str, error)) return false;
    if (!prof_str.empty()) {
        const std::string p = to_lower(prof_str);
        if (p == "uniform") face.profile = VelocityProfileKind::Uniform;
        else if (p == "parabolic" || p == "poiseuille") face.profile = VelocityProfileKind::Parabolic;
        else if (p == "table" || p == "csv") face.profile = VelocityProfileKind::Table;
        else {
            error = "[" + sec_name + "]: unknown profile '" + prof_str + "'";
            return false;
        }
    }
    if (!read_string(tbl, "profile_file", face.profile_file, error)) return false;
    if (face.profile == VelocityProfileKind::Table && face.profile_file.empty()) {
        error = "[" + sec_name + "]: profile='table' requires profile_file";
        return false;
    }

    double temp = 0.0;
    bool has_temp = false;
    if (!read_double(tbl, "temperature", temp, has_temp, error)) return false;
    if (has_temp) face.temperature = temp;
    return true;
}

bool parse_geometry_entry(const TomlValue& tbl, const std::size_t idx,
                          GeometrySpec& g, std::string& error) {
    const std::string sec = "geometry[" + std::to_string(idx) + "]";
    static const std::set<std::string> allowed = {
        "type", "name", "min", "max", "center", "size", "radius", "height",
        "axis", "tessellation", "file", "translate", "rotate", "rotate_deg", "scale",
        "velocity", "angular_velocity",
        "rotation_center", "rotation_axis", "rpm", "initial_angle_deg", "ramp_duration", "ramp_steps",
        "surface_ibm", "curved_wall", "moving_voxels", "flag", "temperature"
    };
    if (!validate_allowed_keys(tbl, sec, allowed, error)) return false;

    std::string type_str;
    if (!read_string(tbl, "type", type_str, error)) return false;
    const std::string t = to_lower(type_str);
    if (t == "box" || t == "cuboid" || t == "block") g.kind = GeometryKind::Box;
    else if (t == "sphere") g.kind = GeometryKind::Sphere;
    else if (t == "cylinder") g.kind = GeometryKind::Cylinder;
    else if (t == "stl" || t == "mesh") g.kind = GeometryKind::Stl;
    else {
        error = "[" + sec + "]: missing or unknown geometry type '" + type_str +
                "' (expected box, sphere, cylinder, or stl)";
        return false;
    }

    if (!read_string(tbl, "name", g.name, error)) return false;
    bool has_min = false, has_max = false, has_center = false, has_size = false;
    if (!read_vec3_double(tbl, "min", g.min_corner, has_min, error)) return false;
    if (!read_vec3_double(tbl, "max", g.max_corner, has_max, error)) return false;
    if (!read_vec3_double(tbl, "center", g.center, has_center, error)) return false;
    if (!read_vec3_double(tbl, "size", g.size, has_size, error)) return false;
    if (!read_double(tbl, "radius", g.radius, error)) return false;
    if (!read_double(tbl, "height", g.height, error)) return false;

    std::string axis_str;
    if (!read_string(tbl, "axis", axis_str, error)) return false;
    if (!axis_str.empty()) {
        const std::string a = to_lower(axis_str);
        if (a == "x") g.axis = 'x';
        else if (a == "y") g.axis = 'y';
        else if (a == "z") g.axis = 'z';
        else {
            error = "[" + sec + "]: axis must be 'x', 'y', or 'z'";
            return false;
        }
    }

    std::uint64_t tess = 48u;
    bool has_tess = false;
    if (!read_u64(tbl, "tessellation", tess, has_tess, error)) return false;
    if (has_tess) {
        if (tess < 8u || tess > 1024u) {
            error = "[" + sec + "]: tessellation must be in [8, 1024]";
            return false;
        }
        g.tessellation = static_cast<int>(tess);
    }

    if (!read_string(tbl, "file", g.file, error)) return false;
    if (!read_vec3_double(tbl, "translate", g.translate, error)) return false;
    bool has_rot = false;
    if (!read_vec3_double(tbl, "rotate_deg", g.rotate_deg, has_rot, error)) return false;
    if (!has_rot) {
        if (!read_vec3_double(tbl, "rotate", g.rotate_deg, error)) return false;
    }
    if (!read_double(tbl, "scale", g.scale, error)) return false;
    if (!read_vec3_double(tbl, "velocity", g.velocity, error)) return false;
    if (!read_vec3_double(tbl, "angular_velocity", g.angular_velocity, error)) return false;
    if (!read_vec3_double(tbl, "rotation_center", g.rotation_center, g.has_rotation_center, error)) return false;
    if (!read_vec3_double(tbl, "rotation_axis", g.rotation_axis, g.has_rotation_axis, error)) return false;
    if (!read_double(tbl, "rpm", g.rpm, error)) return false;
    if (!read_double(tbl, "initial_angle_deg", g.initial_angle_deg, error)) return false;
    if (!read_double(tbl, "ramp_duration", g.ramp_duration, error)) return false;
    if (!read_u64(tbl, "ramp_steps", g.ramp_steps, error)) return false;
    if (!read_bool(tbl, "surface_ibm", g.surface_ibm, error)) return false;
    if (tbl.find("curved_wall") != nullptr) {
        bool cw_val = false;
        if (!read_bool(tbl, "curved_wall", cw_val, error)) return false;
        g.curved_wall = cw_val;
    }
    if (!read_bool(tbl, "moving_voxels", g.moving_voxels, error)) return false;

    const bool has_ang_vel =
        (g.angular_velocity[0] != 0.0 || g.angular_velocity[1] != 0.0 || g.angular_velocity[2] != 0.0);
    if (g.rpm != 0.0 && has_ang_vel) {
        error = "[" + sec + "]: specify either 'rpm' (with 'rotation_axis') or 'angular_velocity', not both";
        return false;
    }
    if (g.has_rotation_axis || g.rpm != 0.0) {
        const double ax_len = std::sqrt(
            g.rotation_axis[0] * g.rotation_axis[0] +
            g.rotation_axis[1] * g.rotation_axis[1] +
            g.rotation_axis[2] * g.rotation_axis[2]);
        if (!(ax_len > 1.0e-12) || !std::isfinite(ax_len)) {
            error = "[" + sec + "]: rotation_axis must be a non-zero finite vector";
            return false;
        }
    }
    if (!std::isfinite(g.rpm) || !std::isfinite(g.initial_angle_deg) ||
        !std::isfinite(g.ramp_duration) || g.ramp_duration < 0.0) {
        error = "[" + sec + "]: rotation parameters must be finite and ramp_duration >= 0";
        return false;
    }

    std::string flag_str;
    if (!read_string(tbl, "flag", flag_str, error)) return false;
    if (!flag_str.empty()) {
        const std::string f = to_lower(flag_str);
        if (f == "solid") g.flag = GeometryFlag::Solid;
        else if (f == "equilibrium") g.flag = GeometryFlag::Equilibrium;
        else {
            error = "[" + sec + "]: flag must be 'solid' or 'equilibrium'";
            return false;
        }
    }

    double temp = 0.0;
    bool has_temp = false;
    if (!read_double(tbl, "temperature", temp, has_temp, error)) return false;
    if (has_temp) g.temperature = temp;

    // Shape-specific validation
    if (g.kind == GeometryKind::Box) {
        if (has_min || has_max) {
            if (!has_min || !has_max) {
                error = "[" + sec + "]: box requires both 'min' and 'max'";
                return false;
            }
            for (int k = 0; k < 3; ++k) {
                if (!(g.max_corner[k] > g.min_corner[k])) {
                    error = "[" + sec + "]: box max must be strictly greater than min";
                    return false;
                }
            }
            g.has_min_max = true;
        } else if (has_center && has_size) {
            for (int k = 0; k < 3; ++k) {
                if (!(g.size[k] > 0.0)) {
                    error = "[" + sec + "]: box size components must be positive";
                    return false;
                }
                g.min_corner[k] = g.center[k] - 0.5 * g.size[k];
                g.max_corner[k] = g.center[k] + 0.5 * g.size[k];
            }
            g.has_min_max = true;
        } else {
            error = "[" + sec + "]: box requires either (min, max) or (center, size)";
            return false;
        }
    } else if (g.kind == GeometryKind::Sphere) {
        if (!has_center || !(g.radius > 0.0)) {
            error = "[" + sec + "]: sphere requires 'center' and positive 'radius'";
            return false;
        }
    } else if (g.kind == GeometryKind::Cylinder) {
        if (!has_center || !(g.radius > 0.0) || !(g.height > 0.0)) {
            error = "[" + sec + "]: cylinder requires 'center', positive 'radius', and positive 'height'";
            return false;
        }
    } else if (g.kind == GeometryKind::Stl) {
        if (g.file.empty() || !(g.scale > 0.0)) {
            error = "[" + sec + "]: stl requires non-empty 'file' and positive 'scale'";
            return false;
        }
    }
    return true;
}

bool parse_acoustic_receiver_entry(const TomlValue& tbl,
                                   const std::string& sec,
                                   const std::string& default_prefix,
                                   const std::size_t idx,
                                   coollbm::acoustics::ReceiverSpec& r,
                                   std::string& error) {
    static const std::set<std::string> allowed = {
        "name", "kind", "type", "position", "start", "end",
        "center", "axis", "radius", "start_angle_deg", "end_angle_deg", "count",
        "co_rotating"
    };
    if (!validate_allowed_keys(tbl, sec, allowed, error)) return false;

    if (!read_string(tbl, "name", r.name, error)) return false;
    if (r.name.empty()) r.name = default_prefix + "_" + std::to_string(idx);
    if (!read_bool(tbl, "co_rotating", r.co_rotating, error)) return false;

    std::string kind_str;
    if (!read_string(tbl, "kind", kind_str, error)) return false;
    if (kind_str.empty()) {
        if (!read_string(tbl, "type", kind_str, error)) return false;
    }

    bool has_pos = false, has_start = false, has_end = false, has_center = false;
    if (!read_vec3_double(tbl, "position", r.position, has_pos, error)) return false;
    if (!read_vec3_double(tbl, "start", r.start, has_start, error)) return false;
    if (!read_vec3_double(tbl, "end", r.end, has_end, error)) return false;
    if (!read_vec3_double(tbl, "center", r.center, has_center, error)) return false;
    if (!read_vec3_double(tbl, "axis", r.axis, error)) return false;
    bool has_radius = false;
    if (!read_double(tbl, "radius", r.radius, has_radius, error)) return false;
    if (!read_double(tbl, "start_angle_deg", r.start_angle_deg, error)) return false;
    if (!read_double(tbl, "end_angle_deg", r.end_angle_deg, error)) return false;
    std::uint64_t cnt = 1u;
    bool has_cnt = false;
    if (!read_u64(tbl, "count", cnt, has_cnt, error)) return false;

    if (!kind_str.empty()) {
        if (!coollbm::acoustics::parse_array_kind(kind_str, r.kind)) {
            error = "[" + sec + "]: unknown array kind '" + kind_str + "' (expected point, line, or circle)";
            return false;
        }
    } else if (has_center || has_radius) {
        r.kind = coollbm::acoustics::ArrayKind::Circle;
    } else if (has_start || has_end) {
        r.kind = coollbm::acoustics::ArrayKind::Line;
    } else {
        r.kind = coollbm::acoustics::ArrayKind::Point;
    }

    if (r.kind == coollbm::acoustics::ArrayKind::Point) {
        if (!has_pos) {
            error = "[" + sec + "]: point receiver requires 'position = [x, y, z]'";
            return false;
        }
        r.count = 1u;
    } else if (r.kind == coollbm::acoustics::ArrayKind::Line) {
        if (!has_start || !has_end) {
            error = "[" + sec + "]: line array requires both 'start' and 'end'";
            return false;
        }
        r.count = has_cnt ? static_cast<std::uint32_t>(std::max<std::uint64_t>(1u, cnt)) : 2u;
    } else {
        if (!has_center || !(r.radius > 0.0)) {
            error = "[" + sec + "]: circle array requires 'center' and positive 'radius'";
            return false;
        }
        r.count = has_cnt ? static_cast<std::uint32_t>(std::max<std::uint64_t>(1u, cnt)) : 12u;
    }
    return true;
}

bool parse_probe_entry(const TomlValue& tbl, const std::size_t idx, ProbeSpec& p, std::string& error) {
    const std::string sec = "probes[" + std::to_string(idx) + "]";
    static const std::set<std::string> allowed = {
        "name", "position", "start", "end", "count", "interval"
    };
    if (!validate_allowed_keys(tbl, sec, allowed, error)) return false;

    if (!read_string(tbl, "name", p.name, error)) return false;
    if (p.name.empty()) p.name = "probe_" + std::to_string(idx);

    bool has_pos = false, has_start = false, has_end = false;
    if (!read_vec3_double(tbl, "position", p.position, has_pos, error)) return false;
    if (!read_vec3_double(tbl, "start", p.start, has_start, error)) return false;
    if (!read_vec3_double(tbl, "end", p.end, has_end, error)) return false;
    std::uint64_t cnt = 1u;
    bool has_cnt = false;
    if (!read_u64(tbl, "count", cnt, has_cnt, error)) return false;
    if (!read_u64(tbl, "interval", p.interval, error)) return false;
    if (p.interval == 0u) {
        error = "[" + sec + "]: interval must be >= 1";
        return false;
    }

    if (has_pos && (has_start || has_end)) {
        error = "[" + sec + "]: specify either 'position' (point) or 'start'/'end' (line), not both";
        return false;
    }
    if (has_start || has_end) {
        if (!has_start || !has_end) {
            error = "[" + sec + "]: line probe requires both 'start' and 'end'";
            return false;
        }
        p.is_line = true;
        if (!has_cnt || cnt < 2u || cnt > 65536u) {
            error = "[" + sec + "]: line probe requires 'count' in [2, 65536]";
            return false;
        }
        p.count = static_cast<std::uint32_t>(cnt);
    } else if (has_pos) {
        p.is_line = false;
        p.count = 1u;
    } else {
        error = "[" + sec + "]: probe requires 'position' or ('start', 'end', 'count')";
        return false;
    }
    return true;
}

bool resolve_and_validate(CoolLBMDeck& deck, std::string& error) {
    // 1. Validate opposing periodic faces are symmetric
    const auto check_periodic_pair = [&](FaceId a, FaceId b) -> bool {
        const bool pa = deck.faces[static_cast<int>(a)].type == BoundaryType::Periodic;
        const bool pb = deck.faces[static_cast<int>(b)].type == BoundaryType::Periodic;
        if (pa != pb) {
            error = std::string("periodic boundary mismatch: [boundaries.") + face_name(a) +
                    "] and [boundaries." + face_name(b) + "] must both be periodic or both non-periodic";
            return false;
        }
        return true;
    };
    if (!check_periodic_pair(FaceId::West, FaceId::East) ||
        !check_periodic_pair(FaceId::South, FaceId::North) ||
        !check_periodic_pair(FaceId::Bottom, FaceId::Top)) {
        return false;
    }

    // 1b. Validate & normalize compressible KBC settings before unit/grid scaling
    const bool comp_kbc = deck.is_kbc_compressible();
    if (comp_kbc) {
        if (deck.velocity_set != Momentum_Lattice::Q27) {
            error = "[lattice]: kbc_compressible = true requires velocity_set = \"D3Q27\"";
            return false;
        }
        if (!(std::isfinite(deck.kbc.adiabatic_gamma) && deck.kbc.adiabatic_gamma > 1.001f && deck.kbc.adiabatic_gamma <= 2.5f)) {
            error = "[lattice]: kbc_gamma must be finite and in (1.001, 2.5]";
            return false;
        }
        if (!(std::isfinite(deck.kbc.prandtl) && deck.kbc.prandtl >= 0.05f && deck.kbc.prandtl <= 10.0f)) {
            error = "[lattice]: kbc_prandtl must be finite and in [0.05, 10.0]";
            return false;
        }
        if (!(std::isfinite(deck.kbc.reference_temperature) &&
              deck.kbc.reference_temperature >= 0.08f && deck.kbc.reference_temperature <= 0.45f)) {
            error = "[lattice]: kbc_reference_temperature must be finite and in [0.08, 0.45]";
            return false;
        }
        if (!(std::isfinite(deck.kbc.energy_ghost_blend) &&
              deck.kbc.energy_ghost_blend >= 0.0f && deck.kbc.energy_ghost_blend <= 1.0f)) {
            error = "[lattice]: kbc_energy_ghost_blend must be finite and in [0.0, 1.0]";
            return false;
        }
        if (!(std::isfinite(deck.kbc.viscosity_temp_exponent) &&
              deck.kbc.viscosity_temp_exponent >= 0.0f && deck.kbc.viscosity_temp_exponent <= 1.5f)) {
            error = "[lattice]: kbc_viscosity_temp_exponent must be finite and in [0.0, 1.5]";
            return false;
        }
        if (!(std::isfinite(deck.kbc.entropic_thermal_coeff) &&
              deck.kbc.entropic_thermal_coeff >= 0.0f && deck.kbc.entropic_thermal_coeff <= 5.0f)) {
            error = "[lattice]: kbc_entropic_thermal_coeff must be finite and in [0.0, 5.0]";
            return false;
        }
        if (!(std::isfinite(deck.kbc.specific_gas_constant) && deck.kbc.specific_gas_constant > 0.0f)) {
            error = "[lattice]: kbc_gas_constant must be positive and finite";
            return false;
        }
        // Fully compressible two-population DDF-KBC always carries D3Q27 total energy g_i.
        deck.thermal_enabled = true;
        deck.thermal_lattice = Temperature_Lattice::Q27;
        if (!deck.has_stop_max_mach_guard) {
            deck.stop_max_mach_guard = 1.20;
        }
    } else if (deck.thermal_lattice == Temperature_Lattice::Q27) {
        error = "[lattice]: thermal_lattice = \"D3Q27\" is currently supported with collision = \"KBC\" and kbc_compressible = true";
        return false;
    }

    const double max_u_lbm = comp_kbc
        ? std::min(0.85, std::sqrt(std::max(0.05, 0.96 - static_cast<double>(deck.kbc.reference_temperature))))
        : 0.3;

    // 2. Resolve grid dimensions & unit scaling
    if (deck.unit_mode == UnitMode::Lattice) {
        if (!deck.has_resolution) {
            error = "[domain]: 'resolution = [Nx, Ny, Nz]' is required when units.mode = \"lattice\"";
            return false;
        }
        if (!(deck.lbm_reference_velocity > 0.0 && deck.lbm_reference_velocity < max_u_lbm) ||
            !std::isfinite(deck.lbm_reference_velocity)) {
            error = "[units]: 'lbm_reference_velocity' must be in (0, " + std::to_string(max_u_lbm) + ")";
            return false;
        }
        deck.resolved_grid = deck.resolution;
        deck.resolved_dx = 1.0;
        deck.resolved_dt = 1.0;
        deck.resolved_u_scale = 1.0;
        deck.resolved_nu_lbm = deck.kinematic_viscosity;
        deck.resolved_alpha_lbm = comp_kbc
            ? (deck.resolved_nu_lbm / static_cast<double>(deck.kbc.prandtl))
            : deck.thermal_diffusivity;
        deck.density = 1.0;
        if (!deck.has_steps) {
            error = "[time]: 'steps' is required when units.mode = \"lattice\"";
            return false;
        }
        deck.resolved_steps = deck.steps;
    } else {
        if (!(deck.reference_velocity > 0.0) || !std::isfinite(deck.reference_velocity)) {
            error = "[units]: 'reference_velocity' must be positive in SI mode";
            return false;
        }
        if (comp_kbc) {
            if (!(deck.reference_temperature > 0.0) || !std::isfinite(deck.reference_temperature)) {
                error = "[units]: 'reference_temperature' (K) must be positive for compressible KBC";
                return false;
            }
            if (deck.kbc.match_physical_mach) {
                const double c_si = std::sqrt(static_cast<double>(deck.kbc.adiabatic_gamma) *
                                              static_cast<double>(deck.kbc.specific_gas_constant) *
                                              deck.reference_temperature);
                const double c_lbm = deck.sound_speed_lbm();
                deck.lbm_reference_velocity = (deck.reference_velocity / c_si) * c_lbm;
            }
        }
        if (!(deck.lbm_reference_velocity > 0.0 && deck.lbm_reference_velocity < max_u_lbm) ||
            !std::isfinite(deck.lbm_reference_velocity)) {
            error = "[units]: 'lbm_reference_velocity' must be in (0, " + std::to_string(max_u_lbm) + ")";
            return false;
        }
        if (!(deck.density > 0.0) || !std::isfinite(deck.density)) {
            error = "[units]: 'density' must be positive";
            return false;
        }
        if (!(deck.temperature_scale > 0.0) || !std::isfinite(deck.temperature_scale)) {
            error = "[units]: 'temperature_scale' must be positive";
            return false;
        }
        if (!deck.has_size) {
            error = "[domain]: 'size = [Lx, Ly, Lz]' is required in SI mode";
            return false;
        }
        for (int k = 0; k < 3; ++k) {
            if (!(deck.size[k] > 0.0)) {
                error = "[domain]: all components of 'size' must be positive";
                return false;
            }
        }
        if (deck.has_resolution && deck.cell_size > 0.0) {
            error = "[domain]: specify either 'cell_size' or 'resolution', not both";
            return false;
        }
        if (deck.has_resolution) {
            deck.resolved_grid = deck.resolution;
            const double dx_x = deck.size[0] / static_cast<double>(deck.resolution[0]);
            const double dx_y = deck.size[1] / static_cast<double>(deck.resolution[1]);
            const double dx_z = deck.size[2] / static_cast<double>(deck.resolution[2]);
            const double dx_max = std::max({dx_x, dx_y, dx_z});
            const double dx_min = std::min({dx_x, dx_y, dx_z});
            if ((dx_max - dx_min) / dx_max > 1.0e-3) {
                error = "[domain]: 'size' and 'resolution' imply non-cubic cells (LBM requires isotropic dx)";
                return false;
            }
            deck.resolved_dx = dx_x;
        } else if (deck.cell_size > 0.0) {
            deck.resolved_dx = deck.cell_size;
            for (int k = 0; k < 3; ++k) {
                const double n_real = deck.size[k] / deck.cell_size;
                const std::uint64_t n_int = static_cast<std::uint64_t>(std::llround(n_real));
                if (n_int < 2u || n_int > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
                    error = "[domain]: computed grid dimension is out of valid range (>= 2)";
                    return false;
                }
                deck.resolved_grid[k] = static_cast<std::uint32_t>(n_int);
            }
        } else {
            error = "[domain]: specify either 'cell_size' or 'resolution'";
            return false;
        }

        deck.resolved_u_scale = deck.lbm_reference_velocity / deck.reference_velocity;
        deck.resolved_dt = deck.resolved_dx * deck.resolved_u_scale;
        const double nu_scale = deck.resolved_dt / (deck.resolved_dx * deck.resolved_dx);
        deck.resolved_nu_lbm = deck.kinematic_viscosity * nu_scale;
        deck.resolved_alpha_lbm = comp_kbc
            ? (deck.resolved_nu_lbm / static_cast<double>(deck.kbc.prandtl))
            : (deck.thermal_diffusivity * nu_scale);

        if (deck.has_steps && deck.has_duration) {
            error = "[time]: specify either 'steps' or 'duration', not both";
            return false;
        }
        if (deck.has_steps) {
            deck.resolved_steps = deck.steps;
        } else if (deck.has_duration) {
            if (!(deck.duration > 0.0)) {
                error = "[time]: 'duration' must be positive";
                return false;
            }
            deck.resolved_steps = std::max<std::uint64_t>(
                1u, static_cast<std::uint64_t>(std::llround(deck.duration / deck.resolved_dt)));
        } else {
            error = "[time]: specify 'steps' or 'duration'";
            return false;
        }
    }

    // Validate and align grid dimensions against gpu_split in both SI and Lattice modes.
    for (int k = 0; k < 3; ++k) {
        if (deck.gpu_split[k] == 0u) {
            error = "[domain]: all components of 'gpu_split' must be >= 1";
            return false;
        }
        if (deck.resolved_grid[k] < 2u * deck.gpu_split[k]) {
            error = "[domain]: grid dimension must be >= 2 * gpu_split along every axis";
            return false;
        }
        // Align to multiple of gpu_split (matching Solver::Decomposition::fitted)
        deck.resolved_grid[k] = (deck.resolved_grid[k] / deck.gpu_split[k]) * deck.gpu_split[k];
    }

    if (!std::isfinite(deck.checkpoint_interval_minutes) || deck.checkpoint_interval_minutes < 0.0) {
        error = "[output]: checkpoint_interval_minutes must be finite and >= 0";
        return false;
    }
    if (deck.stop_residual_u.has_value() &&
        (!std::isfinite(*deck.stop_residual_u) || *deck.stop_residual_u < 0.0)) {
        error = "[stopping]: residual_u must be finite and >= 0";
        return false;
    }

    if (!(deck.resolved_nu_lbm > 0.0) || !std::isfinite(deck.resolved_nu_lbm)) {
        error = "[physics]: resolved lattice kinematic viscosity must be positive and finite";
        return false;
    }
    if (deck.thermal_enabled && (!(deck.resolved_alpha_lbm > 0.0) || !std::isfinite(deck.resolved_alpha_lbm))) {
        error = "[physics]: resolved lattice thermal diffusivity must be positive and finite";
        return false;
    }

    // 3. Validate nesting interfaces (vertical z_interfaces OR 3D [[nesting.boxes]])
    if (deck.nesting_enabled) {
        const bool has_z = !deck.nesting_z_interfaces.empty();
        const bool has_boxes = !deck.nesting_boxes.empty();
        if (has_z && has_boxes) {
            error = "[nesting]: specify either 'z_interfaces' (vertical nesting) or '[[nesting.boxes]]' (3D box nesting), not both";
            return false;
        }
        if (!has_z && !has_boxes) {
            error = "[nesting]: enabled = true requires either 'z_interfaces' or at least one '[[nesting.boxes]]' entry";
            return false;
        }
        if (has_z) {
            if (deck.nesting_z_interfaces.size() > 2u) {
                error = "[nesting]: 'z_interfaces' must contain 1 (2x/1x) or 2 (4x/2x/1x) positive heights";
                return false;
            }
            if (deck.gpu_split[2] != 1u) {
                error = "[nesting]: vertical nesting requires gpu_split[2] == 1";
                return false;
            }
            for (std::size_t i = 0u; i < deck.nesting_z_interfaces.size(); ++i) {
                if (!(deck.nesting_z_interfaces[i] > 0.0)) {
                    error = "[nesting]: all 'z_interfaces' heights must be positive";
                    return false;
                }
                if (i > 0u && !(deck.nesting_z_interfaces[i] > deck.nesting_z_interfaces[i - 1u])) {
                    error = "[nesting]: 'z_interfaces' must be strictly increasing";
                    return false;
                }
            }
        } else {
            if (deck.nesting_boxes.size() > 4u) {
                error = "[nesting]: at most 4 nested 3D refinement boxes (up to 16x refinement) are supported";
                return false;
            }
            for (std::size_t i = 0u; i < deck.nesting_boxes.size(); ++i) {
                const auto& bx = deck.nesting_boxes[i];
                for (int a = 0; a < 3; ++a) {
                    if (!std::isfinite(bx.min_corner[a]) || !std::isfinite(bx.max_corner[a]) ||
                        !(bx.max_corner[a] > bx.min_corner[a])) {
                        error = "[nesting.boxes] #" + std::to_string(i) + ": 'max' must be strictly greater than 'min' on all 3 axes";
                        return false;
                    }
                }
            }
        }
    }

    // 4. Validate particle advection config
    if (deck.particles.enabled) {
        if (deck.particles.max_particles == 0u) {
            error = "[particles]: max_particles must be a positive integer";
            return false;
        }
        if (deck.particles.release_time_s.has_value() &&
            (!std::isfinite(*deck.particles.release_time_s) || *deck.particles.release_time_s < 0.0)) {
            error = "[particles]: release_time must be finite and >= 0";
            return false;
        }
        if (deck.particles.lifetime_s.has_value() &&
            (!std::isfinite(*deck.particles.lifetime_s) || !(*deck.particles.lifetime_s > 0.0))) {
            error = "[particles]: lifetime must be finite and > 0";
            return false;
        }
        if (deck.particles.output_interval_s.has_value() &&
            (!std::isfinite(*deck.particles.output_interval_s) || !(*deck.particles.output_interval_s > 0.0))) {
            error = "[particles]: output_interval must be finite and > 0";
            return false;
        }
        if (deck.particles.mode == coollbm::particle_advection::Mode::Automatic) {
            if (!deck.particles.automatic_spacing_m.has_value()) {
                error = "[particles]: automatic mode requires 'automatic_spacing = [dx, dy, dz]'";
                return false;
            }
            for (const double s : *deck.particles.automatic_spacing_m) {
                if (!std::isfinite(s) || !(s > 0.0)) {
                    error = "[particles]: automatic_spacing components must be finite and > 0";
                    return false;
                }
            }
            if (!deck.particles.release_interval_s.has_value() ||
                !std::isfinite(*deck.particles.release_interval_s) ||
                !(*deck.particles.release_interval_s > 0.0)) {
                error = "[particles]: automatic mode requires positive finite 'release_interval'";
                return false;
            }
        }
    }

    // 5. Validate SurfaceIBM config using core validator
    if (deck.surface_ibm.enabled) {
        if (!coollbm::surface_ibm::validate_config(deck.surface_ibm, error)) {
            error = "[physics.surface_ibm]: " + error;
            return false;
        }
        if (deck.nesting_enabled && !deck.nesting_boxes.empty()) {
            error = "[physics.surface_ibm]: SurfaceIBM cannot be combined with 3D [[nesting.boxes]]; use [physics.curved_wall] for curved surfaces inside 3D box nesting, or vertical z_interfaces for SurfaceIBM";
            return false;
        }
        for (std::size_t gi = 0u; gi < deck.geometries.size(); ++gi) {
            if (deck.geometries[gi].curved_wall.has_value() && *deck.geometries[gi].curved_wall) {
                error = "[[geometry]] #" + std::to_string(gi) +
                        ": curved_wall = true cannot be combined with [physics.surface_ibm] enabled = true";
                return false;
            }
        }
    }

    // 6. Resolve linked rotating FWH zone/body & validate acoustics config
    if (deck.acoustics.enabled) {
        auto& fw = deck.acoustics.fwh;
        if (fw.enabled && !fw.lrf_zone.empty()) {
            bool matched = false;
            for (const auto& bx : deck.nesting_boxes) {
                if (bx.name == fw.lrf_zone && bx.rotating_frame) {
                    fw.rotating = true;
                    fw.use_quintic_ramp = true;
                    fw.rotation_center = bx.has_rotation_center ? bx.rotation_center
                        : std::array<double, 3>{
                            0.5 * (bx.min_corner[0] + bx.max_corner[0]),
                            0.5 * (bx.min_corner[1] + bx.max_corner[1]),
                            0.5 * (bx.min_corner[2] + bx.max_corner[2])};
                    fw.rotation_axis = bx.rotation_axis;
                    fw.rpm = bx.rpm;
                    fw.angular_velocity = bx.angular_velocity;
                    fw.initial_angle_deg = bx.initial_angle_deg;
                    fw.ramp_duration = bx.ramp_duration;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                for (const auto& g : deck.geometries) {
                    if (g.name == fw.lrf_zone) {
                        fw.rotating = true;
                        fw.use_quintic_ramp = false;
                        fw.rotation_center = g.has_rotation_center ? g.rotation_center : g.center;
                        fw.rotation_axis = g.rotation_axis;
                        fw.rpm = g.rpm;
                        fw.angular_velocity = g.angular_velocity;
                        fw.initial_angle_deg = g.initial_angle_deg;
                        fw.ramp_duration = g.ramp_duration;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                error = "[acoustics.fwh]: lrf_zone '" + fw.lrf_zone +
                        "' did not match any [[nesting.boxes]] (with sliding_lrf=true) or [[geometry]] name";
                return false;
            }
        }
        if (!coollbm::acoustics::validate_config(deck.acoustics, deck.unit_mode == UnitMode::SI, error)) {
            return false;
        }
    }

    // 7. Validate VTKHDF availability if requested
    if (deck.output_vtkhdf && !COOLLBM_HAS_VTKHDF) {
        error = "[output]: vtkhdf = true requested, but this CoolLBM build does not include HDF5/VTKHDF support";
        return false;
    }

    if (deck.output_prefix.empty()) {
        deck.output_prefix = deck.case_name;
    }
    if (deck.output_stride == 0u) {
        error = "[output]: stride must be >= 1";
        return false;
    }
    if (deck.output_clip_enabled) {
        for (int a = 0; a < 3; ++a) {
            if (!(std::isfinite(deck.output_clip_min[a]) && std::isfinite(deck.output_clip_max[a])) ||
                deck.output_clip_max[a] <= deck.output_clip_min[a]) {
                error = "[output]: clip_max must be strictly greater than clip_min on all 3 axes";
                return false;
            }
        }
    }
    return true;
}

} // namespace

bool parse_coollbm_deck_text(const std::string& text,
                             const std::filesystem::path& base_dir,
                             CoolLBMDeck& deck,
                             std::string& error) {
    deck = CoolLBMDeck();
    deck.base_dir = base_dir;
    TomlValue root;
    if (!parse_toml(text, root, error)) return false;

    static const std::set<std::string> top_allowed = {
        "case", "units", "domain", "lattice", "time", "physics",
        "initial", "boundaries", "geometry", "nesting",
        "particles", "acoustics", "probes", "statistics", "output",
        "aerodynamics", "stopping"
    };
    if (!validate_allowed_keys(root, "root", top_allowed, error)) return false;

    // [case]
    if (const TomlValue* t = root.find("case")) {
        if (!validate_allowed_keys(*t, "case", {"name", "output_dir"}, error)) return false;
        if (!read_string(*t, "name", deck.case_name, error)) return false;
        if (!read_string(*t, "output_dir", deck.output_dir, error)) return false;
    }

    // [units]
    if (const TomlValue* t = root.find("units")) {
        if (!validate_allowed_keys(*t, "units", {
                "mode", "reference_velocity", "lbm_reference_velocity",
                "density", "reference_temperature", "temperature_scale"}, error)) return false;
        std::string mode_str;
        if (!read_string(*t, "mode", mode_str, error)) return false;
        if (!mode_str.empty()) {
            const std::string m = to_lower(mode_str);
            if (m == "si") deck.unit_mode = UnitMode::SI;
            else if (m == "lattice" || m == "lbm") deck.unit_mode = UnitMode::Lattice;
            else {
                error = "[units]: unknown mode '" + mode_str + "' (expected 'si' or 'lattice')";
                return false;
            }
        }
        if (!read_double(*t, "reference_velocity", deck.reference_velocity, error)) return false;
        if (!read_double(*t, "lbm_reference_velocity", deck.lbm_reference_velocity, error)) return false;
        if (!read_double(*t, "density", deck.density, error)) return false;
        if (!read_double(*t, "reference_temperature", deck.reference_temperature, error)) return false;
        if (!read_double(*t, "temperature_scale", deck.temperature_scale, error)) return false;
    }

    // [domain]
    if (const TomlValue* t = root.find("domain")) {
        if (!validate_allowed_keys(*t, "domain", {
                "size", "origin", "cell_size", "resolution", "gpu_split"}, error)) return false;
        if (!read_vec3_double(*t, "size", deck.size, deck.has_size, error)) return false;
        if (!read_vec3_double(*t, "origin", deck.origin, error)) return false;
        if (!read_double(*t, "cell_size", deck.cell_size, error)) return false;
        if (!read_vec3_u32(*t, "resolution", deck.resolution, deck.has_resolution, error)) return false;
        bool has_split = false;
        if (!read_vec3_u32(*t, "gpu_split", deck.gpu_split, has_split, error)) return false;
    }

    // [lattice]
    if (const TomlValue* t = root.find("lattice")) {
        if (!validate_allowed_keys(*t, "lattice", {
                "velocity_set", "collision", "trt_magic",
                "mrt_s_e", "mrt_s_eps", "mrt_s_q", "mrt_s_pi", "mrt_s_m",
                "kbc_variant", "kbc_equilibrium", "kbc_fallback",
                "kbc_omega_h_min", "kbc_omega_h_max", "kbc_denom_eps",
                "kbc_newton_iters", "kbc_positivity_guard",
                "kbc_compressible", "kbc_gamma", "kbc_prandtl",
                "kbc_reference_temperature", "kbc_cubic_correction",
                "kbc_energy_ghost", "kbc_energy_ghost_blend",
                "kbc_viscosity_temp_exponent",
                "kbc_entropic_thermal_coeff",
                "kbc_match_physical_mach", "kbc_gas_constant",
                "ddf_storage", "thermal_enabled", "thermal_lattice"}, error)) return false;
        std::string vset;
        if (!read_string(*t, "velocity_set", vset, error)) return false;
        if (!vset.empty()) {
            const std::string v = to_lower(vset);
            if (v == "d3q19") deck.velocity_set = Momentum_Lattice::Q19;
            else if (v == "d3q27") deck.velocity_set = Momentum_Lattice::Q27;
            else {
                error = "[lattice]: unknown velocity_set '" + vset + "' (expected D3Q19 or D3Q27)";
                return false;
            }
        }
        std::string coll;
        if (!read_string(*t, "collision", coll, error)) return false;
        if (!coll.empty()) {
            const std::string c = to_lower(coll);
            if (c == "srt" || c == "bgk") deck.collision = Collision_Operator::SRT;
            else if (c == "trt") deck.collision = Collision_Operator::TRT;
            else if (c == "mrt") deck.collision = Collision_Operator::MRT;
            else if (c == "kbc" || c == "entropic" || c == "elbm") deck.collision = Collision_Operator::KBC;
            else {
                error = "[lattice]: unknown collision '" + coll + "' (expected SRT, TRT, MRT, or KBC)";
                return false;
            }
        }
        if (!read_double(*t, "trt_magic", deck.trt_magic, error)) return false;
        if (!(std::isfinite(deck.trt_magic) && deck.trt_magic > 0.0)) {
            error = "[lattice]: trt_magic must be positive and finite";
            return false;
        }
        auto read_mrt_rate = [&](const char* key, float& out_rate) -> bool {
            double v = static_cast<double>(out_rate);
            if (!read_double(*t, key, v, error)) return false;
            if (!(std::isfinite(v) && v > 0.0 && v < 2.0)) {
                error = std::string("[lattice]: ") + key + " must be strictly in (0, 2)";
                return false;
            }
            out_rate = static_cast<float>(v);
            return true;
        };
        if (!read_mrt_rate("mrt_s_e", deck.mrt_rates.s_e)) return false;
        if (!read_mrt_rate("mrt_s_eps", deck.mrt_rates.s_eps)) return false;
        if (!read_mrt_rate("mrt_s_q", deck.mrt_rates.s_q)) return false;
        if (!read_mrt_rate("mrt_s_pi", deck.mrt_rates.s_pi)) return false;
        if (!read_mrt_rate("mrt_s_m", deck.mrt_rates.s_m)) return false;

        std::string kbc_var;
        if (!read_string(*t, "kbc_variant", kbc_var, error)) return false;
        if (!kbc_var.empty()) {
            std::string kv = to_lower(kbc_var);
            if (kv.rfind("kbc-", 0u) == 0u || kv.rfind("kbc_", 0u) == 0u) kv = kv.substr(4u);
            if (kv == "auto") deck.kbc.variant = KBC_Variant::Auto;
            else if (kv == "n1") deck.kbc.variant = KBC_Variant::N1;
            else if (kv == "n2") deck.kbc.variant = KBC_Variant::N2;
            else if (kv == "n3") deck.kbc.variant = KBC_Variant::N3;
            else if (kv == "n4") deck.kbc.variant = KBC_Variant::N4;
            else if (kv == "c1") deck.kbc.variant = KBC_Variant::C1;
            else if (kv == "c2") deck.kbc.variant = KBC_Variant::C2;
            else if (kv == "c3") deck.kbc.variant = KBC_Variant::C3;
            else if (kv == "c4") deck.kbc.variant = KBC_Variant::C4;
            else {
                error = "[lattice]: unknown kbc_variant '" + kbc_var +
                        "' (expected auto, N1, N2, N3, N4, C1, C2, C3, or C4)";
                return false;
            }
        }
        std::string kbc_eq;
        if (!read_string(*t, "kbc_equilibrium", kbc_eq, error)) return false;
        if (!kbc_eq.empty()) {
            const std::string ke = to_lower(kbc_eq);
            if (ke == "product" || ke == "tensor_product" || ke == "tensor-product")
                deck.kbc.equilibrium = KBC_Equilibrium::Product;
            else if (ke == "entropic" || ke == "max_entropy" || ke == "max-entropy")
                deck.kbc.equilibrium = KBC_Equilibrium::Entropic;
            else if (ke == "polynomial" || ke == "hermite" || ke == "bgk")
                deck.kbc.equilibrium = KBC_Equilibrium::Polynomial;
            else {
                error = "[lattice]: unknown kbc_equilibrium '" + kbc_eq +
                        "' (expected product, entropic, or polynomial)";
                return false;
            }
        }
        std::string kbc_fb;
        if (!read_string(*t, "kbc_fallback", kbc_fb, error)) return false;
        if (!kbc_fb.empty()) {
            const std::string kf = to_lower(kbc_fb);
            if (kf == "regularized" || kf == "rlbm")
                deck.kbc.fallback = KBC_Fallback_Mode::Regularized;
            else if (kf == "bgk" || kf == "srt")
                deck.kbc.fallback = KBC_Fallback_Mode::BGK;
            else {
                error = "[lattice]: unknown kbc_fallback '" + kbc_fb + "' (expected regularized or bgk)";
                return false;
            }
        }
        {
            double oh_min = static_cast<double>(deck.kbc.omega_h_min);
            double oh_max = static_cast<double>(deck.kbc.omega_h_max);
            double eps = static_cast<double>(deck.kbc.denom_eps);
            if (!read_double(*t, "kbc_omega_h_min", oh_min, error)) return false;
            if (!read_double(*t, "kbc_omega_h_max", oh_max, error)) return false;
            if (!read_double(*t, "kbc_denom_eps", eps, error)) return false;
            if (!(std::isfinite(oh_min) && std::isfinite(oh_max) && oh_min >= 0.0 && oh_max <= 2.0 && oh_min <= oh_max)) {
                error = "[lattice]: kbc_omega_h_min/max must satisfy 0 <= min <= max <= 2";
                return false;
            }
            if (!(std::isfinite(eps) && eps > 0.0)) {
                error = "[lattice]: kbc_denom_eps must be positive and finite";
                return false;
            }
            deck.kbc.omega_h_min = static_cast<float>(oh_min);
            deck.kbc.omega_h_max = static_cast<float>(oh_max);
            deck.kbc.denom_eps = static_cast<float>(eps);
        }
        {
            std::uint64_t niters = deck.kbc.newton_iters;
            bool has_niters = false;
            if (!read_u64(*t, "kbc_newton_iters", niters, has_niters, error)) return false;
            if (has_niters) {
                if (niters > 16u) {
                    error = "[lattice]: kbc_newton_iters must be in [0, 16]";
                    return false;
                }
                deck.kbc.newton_iters = static_cast<uint>(niters);
            }
        }
        if (!read_bool(*t, "kbc_positivity_guard", deck.kbc.positivity_guard, error)) return false;
        if (!read_bool(*t, "kbc_compressible", deck.kbc.compressible, error)) return false;
        {
            double gamma = static_cast<double>(deck.kbc.adiabatic_gamma);
            double prandtl = static_cast<double>(deck.kbc.prandtl);
            double ref_T = static_cast<double>(deck.kbc.reference_temperature);
            double eg_blend = static_cast<double>(deck.kbc.energy_ghost_blend);
            double visc_exp = static_cast<double>(deck.kbc.viscosity_temp_exponent);
            double ent_th = static_cast<double>(deck.kbc.entropic_thermal_coeff);
            double gas_R = static_cast<double>(deck.kbc.specific_gas_constant);
            if (!read_double(*t, "kbc_gamma", gamma, error)) return false;
            if (!read_double(*t, "kbc_prandtl", prandtl, error)) return false;
            if (!read_double(*t, "kbc_reference_temperature", ref_T, error)) return false;
            if (!read_double(*t, "kbc_energy_ghost_blend", eg_blend, error)) return false;
            if (!read_double(*t, "kbc_viscosity_temp_exponent", visc_exp, error)) return false;
            if (!read_double(*t, "kbc_entropic_thermal_coeff", ent_th, error)) return false;
            if (!read_double(*t, "kbc_gas_constant", gas_R, error)) return false;
            deck.kbc.adiabatic_gamma = static_cast<float>(gamma);
            deck.kbc.prandtl = static_cast<float>(prandtl);
            deck.kbc.reference_temperature = static_cast<float>(ref_T);
            deck.kbc.energy_ghost_blend = static_cast<float>(eg_blend);
            deck.kbc.viscosity_temp_exponent = static_cast<float>(visc_exp);
            deck.kbc.entropic_thermal_coeff = static_cast<float>(ent_th);
            deck.kbc.specific_gas_constant = static_cast<float>(gas_R);
        }
        if (!read_bool(*t, "kbc_cubic_correction", deck.kbc.cubic_correction, error)) return false;
        {
            std::string eg;
            if (!read_string(*t, "kbc_energy_ghost", eg, error)) return false;
            if (!eg.empty()) {
                const std::string egl = to_lower(eg);
                if (egl == "bgk" || egl == "srt") deck.kbc.energy_ghost = KBC_Energy_Ghost_Mode::BGK;
                else if (egl == "entropic" || egl == "kbc") deck.kbc.energy_ghost = KBC_Energy_Ghost_Mode::Entropic;
                else if (egl == "regularized" || egl == "rlbm") deck.kbc.energy_ghost = KBC_Energy_Ghost_Mode::Regularized;
                else if (egl == "hybrid" || egl == "hrr") deck.kbc.energy_ghost = KBC_Energy_Ghost_Mode::Hybrid;
                else {
                    error = "[lattice]: unknown kbc_energy_ghost '" + eg +
                            "' (expected bgk, entropic, regularized, or hybrid)";
                    return false;
                }
            }
        }
        if (!read_bool(*t, "kbc_match_physical_mach", deck.kbc.match_physical_mach, error)) return false;
        std::string storage;
        if (!read_string(*t, "ddf_storage", storage, error)) return false;
        if (!storage.empty()) {
            const std::string s = to_lower(storage);
            if (s == "fp16c") deck.ddf_storage = DDF_Storage::FP16C;
            else if (s == "fp16s") deck.ddf_storage = DDF_Storage::FP16S;
            else if (s == "fp32") deck.ddf_storage = DDF_Storage::FP32;
            else {
                error = "[lattice]: unknown ddf_storage '" + storage + "' (expected FP16C, FP16S, or FP32)";
                return false;
            }
        }
        if (!read_bool(*t, "thermal_enabled", deck.thermal_enabled, error)) return false;
        std::string tlat;
        if (!read_string(*t, "thermal_lattice", tlat, error)) return false;
        if (!tlat.empty()) {
            const std::string tl = to_lower(tlat);
            if (tl == "d3q7") deck.thermal_lattice = Temperature_Lattice::Q7;
            else if (tl == "d3q19") deck.thermal_lattice = Temperature_Lattice::Q19;
            else if (tl == "d3q27") deck.thermal_lattice = Temperature_Lattice::Q27;
            else {
                error = "[lattice]: unknown thermal_lattice '" + tlat + "' (expected D3Q7, D3Q19, or D3Q27)";
                return false;
            }
        }
    }

    // [time]
    if (const TomlValue* t = root.find("time")) {
        if (!validate_allowed_keys(*t, "time", {"steps", "duration"}, error)) return false;
        if (!read_u64(*t, "steps", deck.steps, deck.has_steps, error)) return false;
        if (!read_double(*t, "duration", deck.duration, deck.has_duration, error)) return false;
    }

    // [physics]
    if (const TomlValue* t = root.find("physics")) {
        if (!validate_allowed_keys(*t, "physics", {
                "kinematic_viscosity", "thermal_diffusivity", "body_force",
                "rotation", "gravity", "buoyancy", "thermal_expansion",
                "sgs", "wall_model", "surface_ibm", "curved_wall"}, error)) return false;
        if (!read_double(*t, "kinematic_viscosity", deck.kinematic_viscosity, error)) return false;
        if (!read_double(*t, "thermal_diffusivity", deck.thermal_diffusivity, error)) return false;
        if (!read_vec3_double(*t, "body_force", deck.body_force, error)) return false;
        if (!read_vec3_double(*t, "rotation", deck.rotation, error)) return false;
        if (!read_vec3_double(*t, "gravity", deck.gravity, error)) return false;
        if (!read_bool(*t, "buoyancy", deck.buoyancy, error)) return false;
        if (!read_double(*t, "thermal_expansion", deck.thermal_expansion, error)) return false;

        if (const TomlValue* s = t->find("sgs")) {
            if (!validate_allowed_keys(*s, "physics.sgs", {
                    "enabled", "model", "cs", "cs_squared", "cw", "cv", "scalar_coupling",
                    "turbulent_prandtl", "fixed_eddy_viscosity", "diagnostics_interval"}, error)) return false;
            if (!read_bool(*s, "enabled", deck.sgs.enabled, error)) return false;
            std::string sgs_model;
            if (!read_string(*s, "model", sgs_model, error)) return false;
            if (!sgs_model.empty()) {
                const std::string m = to_lower(sgs_model);
                if (m == "smagorinsky" || m == "smagorinsky_lilly") {
                    deck.sgs.model = Subgrid_Model::Smagorinsky;
                } else if (m == "wale") {
                    deck.sgs.model = Subgrid_Model::WALE;
                } else if (m == "vreman") {
                    deck.sgs.model = Subgrid_Model::Vreman;
                } else {
                    error = "[physics.sgs]: unknown model '" + sgs_model + "' (expected smagorinsky, wale, or vreman)";
                    return false;
                }
            }
            double cs = 0.0, cs2 = 0.0;
            bool has_cs = false, has_cs2 = false;
            if (!read_double(*s, "cs", cs, has_cs, error)) return false;
            if (!read_double(*s, "cs_squared", cs2, has_cs2, error)) return false;
            if (has_cs && has_cs2) {
                error = "[physics.sgs]: 'cs' and 'cs_squared' are mutually exclusive";
                return false;
            }
            if (has_cs) {
                if (cs < 0.0) { error = "[physics.sgs]: cs must be non-negative"; return false; }
                deck.sgs.smagorinsky_constant = static_cast<float>(cs);
            } else if (has_cs2) {
                if (cs2 < 0.0) { error = "[physics.sgs]: cs_squared must be non-negative"; return false; }
                deck.sgs.smagorinsky_constant = static_cast<float>(std::sqrt(cs2));
            }
            double cw = deck.sgs.wale_constant;
            bool has_cw = false;
            if (!read_double(*s, "cw", cw, has_cw, error)) return false;
            if (has_cw) {
                if (!std::isfinite(cw) || cw < 0.0) { error = "[physics.sgs]: cw must be finite and non-negative"; return false; }
                deck.sgs.wale_constant = static_cast<float>(cw);
            }
            double cv = deck.sgs.vreman_constant;
            bool has_cv = false;
            if (!read_double(*s, "cv", cv, has_cv, error)) return false;
            if (has_cv) {
                if (!std::isfinite(cv) || cv < 0.0) { error = "[physics.sgs]: cv must be finite and non-negative"; return false; }
                deck.sgs.vreman_constant = static_cast<float>(cv);
            }
            if (!read_bool(*s, "scalar_coupling", deck.sgs.scalar_coupling, error)) return false;
            double prt = deck.sgs.turbulent_prandtl;
            if (!read_double(*s, "turbulent_prandtl", prt, error)) return false;
            if (!(prt > 0.0)) { error = "[physics.sgs]: turbulent_prandtl must be positive"; return false; }
            deck.sgs.turbulent_prandtl = static_cast<float>(prt);
            double fixed_nu_t = deck.sgs.fixed_eddy_viscosity;
            bool has_fixed_nu_t = false;
            if (!read_double(*s, "fixed_eddy_viscosity", fixed_nu_t, has_fixed_nu_t, error)) return false;
            if (has_fixed_nu_t) {
                if (!std::isfinite(fixed_nu_t)) { error = "[physics.sgs]: fixed_eddy_viscosity must be finite"; return false; }
                deck.sgs.fixed_eddy_viscosity = static_cast<float>(fixed_nu_t);
            }
            if (!read_u64(*s, "diagnostics_interval", deck.sgs_diagnostics_interval, error)) return false;
        }

        if (const TomlValue* w = t->find("wall_model")) {
            if (!validate_allowed_keys(*w, "physics.wall_model", {
                    "enabled", "kappa", "smooth_wall_b", "z0_horizontal",
                    "z0_vertical", "molecular_nu_m2_s", "sgs_layers", "apply_to_ibm"}, error)) return false;
            if (!read_bool(*w, "enabled", deck.wall_model.enabled, error)) return false;
            double kappa = deck.wall_model.kappa, b = deck.wall_model.smooth_wall_B;
            double z0h = deck.wall_model.z0_ground_m, z0v = deck.wall_model.z0_building_m;
            double mol_nu = deck.wall_model.molecular_nu_m2_s;
            if (!read_double(*w, "kappa", kappa, error)) return false;
            if (!read_double(*w, "smooth_wall_b", b, error)) return false;
            if (!read_double(*w, "z0_horizontal", z0h, error)) return false;
            if (!read_double(*w, "z0_vertical", z0v, error)) return false;
            if (!read_double(*w, "molecular_nu_m2_s", mol_nu, error)) return false;
            if (!(kappa > 0.0 && kappa <= 1.0)) { error = "[physics.wall_model]: kappa must be in (0, 1]"; return false; }
            if (z0h < 0.0 || z0v < 0.0) { error = "[physics.wall_model]: roughness lengths must be >= 0"; return false; }
            if (!(mol_nu > 0.0) || !std::isfinite(mol_nu)) { error = "[physics.wall_model]: molecular_nu_m2_s must be positive"; return false; }
            deck.wall_model.kappa = static_cast<float>(kappa);
            deck.wall_model.smooth_wall_B = static_cast<float>(b);
            deck.wall_model.z0_ground_m = static_cast<float>(z0h);
            deck.wall_model.z0_building_m = static_cast<float>(z0v);
            deck.wall_model.molecular_nu_m2_s = static_cast<float>(mol_nu);
            std::uint64_t layers = deck.wall_model.sgs_layers;
            if (!read_u64(*w, "sgs_layers", layers, error)) return false;
            deck.wall_model.sgs_layers = static_cast<uint>(layers);
            if (!read_bool(*w, "apply_to_ibm", deck.wall_model.surface_ibm, error)) return false;
        }

        if (const TomlValue* ibm = t->find("surface_ibm")) {
            if (!validate_allowed_keys(*ibm, "physics.surface_ibm", {
                    "enabled", "delta_kernel", "geometry_policy", "marker_spacing_lu",
                    "forcing_iterations", "relaxation", "residual_tolerance",
                    "retraction_lu", "support_thickness_lu", "max_markers",
                    "strict_geometry", "diagnostics_interval"}, error)) return false;
            if (!read_bool(*ibm, "enabled", deck.surface_ibm.enabled, error)) return false;
            std::string kernel_str, policy_str;
            if (!read_string(*ibm, "delta_kernel", kernel_str, error)) return false;
            if (!kernel_str.empty()) {
                const std::string k = to_lower(kernel_str);
                if (k == "roma3_point" || k == "roma3") {
                    deck.surface_ibm.delta_kernel = coollbm::surface_ibm::DeltaKernel::Roma3Point;
                } else if (k == "linear2_point" || k == "linear2") {
                    deck.surface_ibm.delta_kernel = coollbm::surface_ibm::DeltaKernel::Linear2Point;
                } else {
                    error = "[physics.surface_ibm]: unsupported delta_kernel '" + kernel_str + "'";
                    return false;
                }
            }
            if (!read_string(*ibm, "geometry_policy", policy_str, error)) return false;
            if (!policy_str.empty()) {
                const std::string p = to_lower(policy_str);
                if (p == "exterior_union") {
                    deck.surface_ibm.geometry_policy = coollbm::surface_ibm::GeometryPolicy::ExteriorUnion;
                } else if (p == "all_triangles") {
                    deck.surface_ibm.geometry_policy = coollbm::surface_ibm::GeometryPolicy::AllTriangles;
                } else {
                    error = "[physics.surface_ibm]: unknown geometry_policy '" + policy_str + "'";
                    return false;
                }
            }
            double spacing = deck.surface_ibm.marker_spacing_lu;
            double relax = deck.surface_ibm.relaxation;
            double tol = deck.surface_ibm.residual_tolerance;
            double retr = deck.surface_ibm.retraction_lu;
            double thick = deck.surface_ibm.support_thickness_lu;
            bool has_thick = false;
            if (!read_double(*ibm, "marker_spacing_lu", spacing, error)) return false;
            if (!read_double(*ibm, "relaxation", relax, error)) return false;
            if (!read_double(*ibm, "residual_tolerance", tol, error)) return false;
            if (!read_double(*ibm, "retraction_lu", retr, error)) return false;
            if (!read_double(*ibm, "support_thickness_lu", thick, has_thick, error)) return false;
            deck.surface_ibm.marker_spacing_lu = static_cast<float>(spacing);
            deck.surface_ibm.relaxation = static_cast<float>(relax);
            deck.surface_ibm.residual_tolerance = static_cast<float>(tol);
            deck.surface_ibm.retraction_lu = static_cast<float>(retr);
            deck.surface_ibm.support_thickness_lu = static_cast<float>(has_thick ? thick : spacing);
            std::uint64_t iters = deck.surface_ibm.forcing_iterations;
            std::uint64_t maxm = deck.surface_ibm.max_markers;
            std::uint64_t diag = deck.surface_ibm.diagnostics_interval;
            if (!read_u64(*ibm, "forcing_iterations", iters, error)) return false;
            if (!read_u64(*ibm, "max_markers", maxm, error)) return false;
            if (!read_u64(*ibm, "diagnostics_interval", diag, error)) return false;
            deck.surface_ibm.forcing_iterations = static_cast<std::uint32_t>(iters);
            deck.surface_ibm.max_markers = static_cast<std::uint32_t>(maxm);
            deck.surface_ibm.diagnostics_interval = static_cast<std::uint32_t>(diag);
            if (!read_bool(*ibm, "strict_geometry", deck.surface_ibm.strict_geometry, error)) return false;
        }

        if (const TomlValue* cw = t->find("curved_wall")) {
            if (!validate_allowed_keys(*cw, "physics.curved_wall", {
                    "enabled", "mode", "wall_model", "exchange_distance_lu",
                    "kappa", "smooth_wall_b", "z0_m", "pressure_integration", "confined_bounce_back",
                    "friction_length_m", "transition_re"}, error)) return false;
            if (!read_bool(*cw, "enabled", deck.curved_wall.enabled, error)) return false;
            if (!read_bool(*cw, "confined_bounce_back", deck.curved_wall.confined_bounce_back, error)) return false;
            std::string integration = pressure_integration_name(deck.curved_wall.pressure_integration);
            if (!read_string(*cw, "pressure_integration", integration, error)) return false;
            using Integration = coollbm::solver::Curved_Wall_Pressure_Integration;
            integration = to_lower(integration);
            if (integration == "momentum_balance") deck.curved_wall.pressure_integration = Integration::MomentumBalance;
            else if (integration == "gauss_links") deck.curved_wall.pressure_integration = Integration::GaussLinks;
            else if (integration == "stl_exact") deck.curved_wall.pressure_integration = Integration::StlExact;
            else if (integration == "stl_tangent") deck.curved_wall.pressure_integration = Integration::StlTangent;
            else {
                error = "[physics.curved_wall]: pressure_integration must be momentum_balance, gauss_links, stl_exact or stl_tangent";
                return false;
            }
            std::string mode_str;
            if (!read_string(*cw, "mode", mode_str, error)) return false;
            if (mode_str.empty()) {
                if (!read_string(*cw, "wall_model", mode_str, error)) return false;
            }
            if (!mode_str.empty()) {
                const std::string m = to_lower(mode_str);
                if (m == "auto") deck.curved_wall.mode = coollbm::solver::Curved_Wall_Mode::Auto;
                else if (m == "bouzidi" || m == "off" || m == "no_slip" || m == "noslip")
                    deck.curved_wall.mode = coollbm::solver::Curved_Wall_Mode::Bouzidi;
                else if (m == "wall_model" || m == "reichardt" || m == "on")
                    deck.curved_wall.mode = coollbm::solver::Curved_Wall_Mode::WallModel;
                else {
                    error = "[physics.curved_wall]: unknown mode '" + mode_str + "' (expected auto, bouzidi, or wall_model)";
                    return false;
                }
            }
            double ex_d = deck.curved_wall.exchange_distance_lu;
            double kap = deck.curved_wall.kappa;
            double b = deck.curved_wall.smooth_wall_B;
            double z0 = deck.curved_wall.z0_m;
            double length = deck.curved_wall.friction_length_m;
            double re = deck.curved_wall.transition_re;
            if (!read_double(*cw, "friction_length_m", length, error)) return false;
            if (!read_double(*cw, "transition_re", re, error)) return false;
            if (!(length >= 0.0) || !std::isfinite(static_cast<float>(length))) {
                error = "[physics.curved_wall]: friction_length_m must be finite and nonnegative";
                return false;
            }
            if (!(static_cast<float>(re) > 0.0f) || !std::isfinite(static_cast<float>(re))) {
                error = "[physics.curved_wall]: transition_re must be finite and positive";
                return false;
            }
            deck.curved_wall.friction_length_m = static_cast<float>(length);
            deck.curved_wall.transition_re = static_cast<float>(re);
            if (!read_double(*cw, "exchange_distance_lu", ex_d, error)) return false;
            if (!read_double(*cw, "kappa", kap, error)) return false;
            if (!read_double(*cw, "smooth_wall_b", b, error)) return false;
            if (!read_double(*cw, "z0_m", z0, error)) return false;
            if (!(ex_d >= 0.5 && ex_d <= 3.0)) { error = "[physics.curved_wall]: exchange_distance_lu must be in [0.5, 3.0]"; return false; }
            if (!(kap > 0.0 && kap <= 1.0)) { error = "[physics.curved_wall]: kappa must be in (0, 1]"; return false; }
            if (z0 < 0.0) { error = "[physics.curved_wall]: z0_m must be >= 0"; return false; }
            deck.curved_wall.exchange_distance_lu = static_cast<float>(ex_d);
            deck.curved_wall.kappa = static_cast<float>(kap);
            deck.curved_wall.smooth_wall_B = static_cast<float>(b);
            deck.curved_wall.z0_m = static_cast<float>(z0);
        }
    }

    // [initial]
    if (const TomlValue* t = root.find("initial")) {
        if (!validate_allowed_keys(*t, "initial", {
                "velocity", "density", "temperature", "profile_file"}, error)) return false;
        if (!read_vec3_double(*t, "velocity", deck.initial_velocity, error)) return false;
        double dens = 0.0, temp = 0.0;
        bool has_d = false, has_t = false;
        if (!read_double(*t, "density", dens, has_d, error)) return false;
        if (has_d) deck.initial_density = dens;
        if (!read_double(*t, "temperature", temp, has_t, error)) return false;
        if (has_t) deck.initial_temperature = temp;
        if (!read_string(*t, "profile_file", deck.initial_profile_file, error)) return false;
    }

    // [boundaries]
    if (const TomlValue* b = root.find("boundaries")) {
        if (!validate_allowed_keys(*b, "boundaries", {
                "west", "east", "south", "north", "bottom", "top",
                "buffer_nudging", "top_sponge", "vk_inlet"}, error)) return false;
        const std::array<std::pair<const char*, FaceId>, 6> face_entries = {{
            {"west", FaceId::West}, {"east", FaceId::East},
            {"south", FaceId::South}, {"north", FaceId::North},
            {"bottom", FaceId::Bottom}, {"top", FaceId::Top}
        }};
        for (const auto& fe : face_entries) {
            if (const TomlValue* ft = b->find(fe.first)) {
                if (!parse_boundary_face(*ft, std::string("boundaries.") + fe.first,
                                         deck.faces[static_cast<int>(fe.second)], error)) return false;
            }
        }
        if (const TomlValue* bn = b->find("buffer_nudging")) {
            if (!validate_allowed_keys(*bn, "boundaries.buffer_nudging", {
                    "enabled", "thickness", "cells", "tau", "nudge_vertical", "downstream_face"}, error)) return false;
            if (!read_bool(*bn, "enabled", deck.buffer_nudging.enabled, error)) return false;
            if (!read_double(*bn, "thickness", deck.buffer_nudging.thickness, error)) return false;
            std::uint64_t c = 0u;
            bool has_c = false;
            if (!read_u64(*bn, "cells", c, has_c, error)) return false;
            if (has_c) deck.buffer_nudging.cells = static_cast<int>(c);
            if (!read_double(*bn, "tau", deck.buffer_nudging.tau, error)) return false;
            if (!read_bool(*bn, "nudge_vertical", deck.buffer_nudging.nudge_vertical, error)) return false;
            if (!read_string(*bn, "downstream_face", deck.buffer_nudging.downstream_face, error)) return false;
        }
        if (const TomlValue* ts = b->find("top_sponge")) {
            if (!validate_allowed_keys(*ts, "boundaries.top_sponge", {
                    "enabled", "thickness", "cells", "tau"}, error)) return false;
            if (!read_bool(*ts, "enabled", deck.top_sponge.enabled, error)) return false;
            if (!read_double(*ts, "thickness", deck.top_sponge.thickness, error)) return false;
            std::uint64_t c = 0u;
            bool has_c = false;
            if (!read_u64(*ts, "cells", c, has_c, error)) return false;
            if (has_c) deck.top_sponge.cells = static_cast<int>(c);
            if (!read_double(*ts, "tau", deck.top_sponge.tau, error)) return false;
        }
        if (const TomlValue* vk = b->find("vk_inlet")) {
            if (!validate_allowed_keys(*vk, "boundaries.vk_inlet", {
                    "enabled", "ti", "sigma", "length_scale", "nmodes", "seed",
                    "update_stride", "uc_mode", "same_realization_all_faces",
                    "stride_interpolation", "inflow_only", "face_mode", "anisotropy"}, error)) return false;
            if (!read_bool(*vk, "enabled", deck.vk_inlet.enable, error)) return false;
            double ti = deck.vk_inlet.ti, sigma = deck.vk_inlet.sigma_si, L = deck.vk_inlet.L_si;
            if (!read_double(*vk, "ti", ti, error)) return false;
            if (!read_double(*vk, "sigma", sigma, error)) return false;
            if (!read_double(*vk, "length_scale", L, error)) return false;
            deck.vk_inlet.ti = static_cast<float>(ti);
            deck.vk_inlet.sigma_si = static_cast<float>(sigma);
            deck.vk_inlet.L_si = static_cast<float>(L);
            std::uint64_t nm = static_cast<std::uint64_t>(deck.vk_inlet.nmodes);
            std::uint64_t sd = deck.vk_inlet.seed;
            std::uint64_t st = static_cast<std::uint64_t>(deck.vk_inlet.update_stride);
            if (!read_u64(*vk, "nmodes", nm, error)) return false;
            if (!read_u64(*vk, "seed", sd, error)) return false;
            if (!read_u64(*vk, "update_stride", st, error)) return false;
            deck.vk_inlet.nmodes = static_cast<int>(nm);
            deck.vk_inlet.seed = static_cast<ulong>(sd);
            deck.vk_inlet.update_stride = static_cast<int>(std::max<std::uint64_t>(1u, st));
            std::string uc, fm;
            if (!read_string(*vk, "uc_mode", uc, error)) return false;
            if (!uc.empty()) {
                const std::string u = to_lower(uc);
                if (u == "norm_mean") deck.vk_inlet.uc_mode = coollbm::bc::VkInletUcMode::NORM_MEAN;
                else if (u == "normal_component") deck.vk_inlet.uc_mode = coollbm::bc::VkInletUcMode::NORMAL_COMPONENT;
                else { error = "[boundaries.vk_inlet]: unknown uc_mode '" + uc + "'"; return false; }
            }
            if (!read_bool(*vk, "same_realization_all_faces", deck.vk_inlet.same_realization_all_faces, error)) return false;
            if (!read_bool(*vk, "stride_interpolation", deck.vk_inlet.stride_interpolation, error)) return false;
            if (!read_bool(*vk, "inflow_only", deck.vk_inlet.inflow_only, error)) return false;
            if (!read_string(*vk, "face_mode", fm, error)) return false;
            if (!fm.empty()) {
                const std::string f = to_lower(fm);
                if (f == "auto_sides") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::AUTO_SIDES;
                else if (f == "target_inflow") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::TARGET_INFLOW;
                else if (f == "exclude_downstream") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::EXCLUDE_DOWNSTREAM;
                else if (f == "exclude_downstream_sides") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::EXCLUDE_DOWNSTREAM_SIDES;
                else if (f == "all_sides") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::ALL_SIDES;
                else if (f == "all_selected") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::ALL_SELECTED;
                else { error = "[boundaries.vk_inlet]: unknown face_mode '" + fm + "'"; return false; }
            }
            std::array<double, 3> aniso = {1.0, 1.0, 1.0};
            if (!read_vec3_double(*vk, "anisotropy", aniso, error)) return false;
            deck.vk_inlet.anisotropy_scale = float3(
                static_cast<float>(aniso[0]), static_cast<float>(aniso[1]), static_cast<float>(aniso[2]));
        }
    }

    // [[geometry]]
    if (const TomlValue* g = root.find("geometry")) {
        if (!g->is_array()) {
            error = "line " + std::to_string(g->line) + ": geometry must be an array of tables ([[geometry]])";
            return false;
        }
        deck.geometries.reserve(g->array_val.size());
        for (std::size_t i = 0u; i < g->array_val.size(); ++i) {
            GeometrySpec spec;
            if (!parse_geometry_entry(g->array_val[i], i, spec, error)) return false;
            deck.geometries.push_back(std::move(spec));
        }
    }

    // [nesting]
    if (const TomlValue* n = root.find("nesting")) {
        if (!validate_allowed_keys(*n, "nesting", {"enabled", "z_interfaces", "boxes"}, error)) return false;
        if (!read_bool(*n, "enabled", deck.nesting_enabled, error)) return false;
        bool has_z = false;
        if (!read_double_list(*n, "z_interfaces", deck.nesting_z_interfaces, has_z, error)) return false;
        if (const TomlValue* b = n->find("boxes")) {
            if (!b->is_array()) {
                error = "line " + std::to_string(b->line) + ": nesting.boxes must be an array of tables ([[nesting.boxes]])";
                return false;
            }
            deck.nesting_boxes.reserve(b->array_val.size());
            for (std::size_t i = 0u; i < b->array_val.size(); ++i) {
                const TomlValue& entry = b->array_val[i];
                if (!entry.is_table()) {
                    error = "[[nesting.boxes]] #" + std::to_string(i) + " must be a table";
                    return false;
                }
                if (!validate_allowed_keys(entry, "nesting.boxes", {
                        "name", "min", "max",
                        "rotating_frame", "rotation_center", "rotation_axis",
                        "rpm", "angular_velocity", "initial_angle_deg", "ramp_duration",
                        "sliding_radius", "sliding_s_min", "sliding_s_max",
                        "sliding_z_min", "sliding_z_max"}, error)) return false;
                BoxRefinementSpec spec;
                if (!read_string(entry, "name", spec.name, error)) return false;
                bool has_min = false, has_max = false;
                if (!read_vec3_double(entry, "min", spec.min_corner, has_min, error)) return false;
                if (!read_vec3_double(entry, "max", spec.max_corner, has_max, error)) return false;
                if (!has_min || !has_max) {
                    error = "[[nesting.boxes]] #" + std::to_string(i) + " requires both 'min = [x,y,z]' and 'max = [x,y,z]'";
                    return false;
                }
                if (!read_bool(entry, "rotating_frame", spec.rotating_frame, error)) return false;
                if (!read_vec3_double(entry, "rotation_center", spec.rotation_center, spec.has_rotation_center, error)) return false;
                if (!read_vec3_double(entry, "rotation_axis", spec.rotation_axis, spec.has_rotation_axis, error)) return false;
                if (!read_double(entry, "rpm", spec.rpm, error)) return false;
                if (!read_vec3_double(entry, "angular_velocity", spec.angular_velocity, error)) return false;
                if (!read_double(entry, "initial_angle_deg", spec.initial_angle_deg, error)) return false;
                if (!read_double(entry, "ramp_duration", spec.ramp_duration, error)) return false;
                if (!read_double(entry, "sliding_radius", spec.sliding_radius, error)) return false;
                bool has_smin = false, has_smax = false, has_zmin = false, has_zmax = false;
                if (!read_double(entry, "sliding_s_min", spec.sliding_s_min, has_smin, error)) return false;
                if (!read_double(entry, "sliding_s_max", spec.sliding_s_max, has_smax, error)) return false;
                if (!read_double(entry, "sliding_z_min", spec.sliding_z_min, has_zmin, error)) return false;
                if (!read_double(entry, "sliding_z_max", spec.sliding_z_max, has_zmax, error)) return false;
                if (has_smin != has_smax) {
                    error = "[[nesting.boxes]] #" + std::to_string(i) + ": specify both sliding_s_min and sliding_s_max";
                    return false;
                }
                if (has_zmin != has_zmax) {
                    error = "[[nesting.boxes]] #" + std::to_string(i) + ": specify both sliding_z_min and sliding_z_max";
                    return false;
                }
                if (has_smin && has_zmin) {
                    error = "[[nesting.boxes]] #" + std::to_string(i) + ": sliding_s_min/max and sliding_z_min/max are mutually exclusive";
                    return false;
                }
                spec.has_sliding_axial = has_smin;
                spec.has_sliding_z = has_zmin;
                if (spec.ramp_duration < 0.0 || spec.sliding_radius < 0.0) {
                    error = "[[nesting.boxes]] #" + std::to_string(i) + ": ramp_duration and sliding_radius must be >= 0";
                    return false;
                }
                deck.nesting_boxes.push_back(std::move(spec));
            }
        }
    }

    // [particles]
    if (const TomlValue* p = root.find("particles")) {
        if (!validate_allowed_keys(*p, "particles", {
                "enabled", "mode", "integrator", "seed_file", "release_time",
                "release_interval", "automatic_spacing", "automatic_min", "automatic_max",
                "output_interval", "lifetime", "max_particles"}, error)) return false;
        if (!read_bool(*p, "enabled", deck.particles.enabled, error)) return false;
        std::string mode_str, integ_str;
        if (!read_string(*p, "mode", mode_str, error)) return false;
        if (!mode_str.empty()) {
            const std::string m = to_lower(mode_str);
            if (m == "prescribed") deck.particles.mode = coollbm::particle_advection::Mode::Prescribed;
            else if (m == "automatic") deck.particles.mode = coollbm::particle_advection::Mode::Automatic;
            else { error = "[particles]: unknown mode '" + mode_str + "'"; return false; }
        }
        if (!read_string(*p, "integrator", integ_str, error)) return false;
        if (!integ_str.empty()) {
            const std::string ig = to_lower(integ_str);
            if (ig == "euler") deck.particles.integrator = coollbm::particle_advection::Integrator::Euler;
            else if (ig == "rk2" || ig == "heun") deck.particles.integrator = coollbm::particle_advection::Integrator::HeunRk2;
            else if (ig == "rk4") deck.particles.integrator = coollbm::particle_advection::Integrator::Rk4;
            else if (ig == "rk6") deck.particles.integrator = coollbm::particle_advection::Integrator::Rk6;
            else { error = "[particles]: unknown integrator '" + integ_str + "'"; return false; }
        }
        std::string seed_file_str;
        if (!read_string(*p, "seed_file", seed_file_str, error)) return false;
        if (!seed_file_str.empty()) deck.particles.particle_file = seed_file_str;
        double val = 0.0;
        bool present = false;
        if (!read_double(*p, "release_time", val, present, error)) return false;
        if (present) deck.particles.release_time_s = val;
        if (!read_double(*p, "release_interval", val, present, error)) return false;
        if (present) deck.particles.release_interval_s = val;
        std::array<double, 3> sp = {0.0, 0.0, 0.0};
        if (!read_vec3_double(*p, "automatic_spacing", sp, present, error)) return false;
        if (present) deck.particles.automatic_spacing_m = sp;
        std::array<double, 3> amin = {0.0, 0.0, 0.0};
        if (!read_vec3_double(*p, "automatic_min", amin, present, error)) return false;
        if (present) deck.particles.automatic_min_m = amin;
        std::array<double, 3> amax = {0.0, 0.0, 0.0};
        if (!read_vec3_double(*p, "automatic_max", amax, present, error)) return false;
        if (present) deck.particles.automatic_max_m = amax;
        if (!read_double(*p, "output_interval", val, present, error)) return false;
        if (present) deck.particles.output_interval_s = val;
        if (!read_double(*p, "lifetime", val, present, error)) return false;
        if (present) deck.particles.lifetime_s = val;
        std::uint64_t mp = deck.particles.max_particles;
        if (!read_u64(*p, "max_particles", mp, error)) return false;
        deck.particles.max_particles = mp;
    }

    // [acoustics]
    if (const TomlValue* ac = root.find("acoustics")) {
        if (!validate_allowed_keys(*ac, "acoustics", {
                "enabled", "start_step", "sample_stride", "reference_pressure",
                "ambient_pressure", "speed_of_sound", "freestream_velocity",
                "compute_spectra", "welch_segments", "flush_interval_steps",
                "near_field", "microphones", "fwh"}, error)) return false;
        if (!read_bool(*ac, "enabled", deck.acoustics.enabled, error)) return false;
        if (!read_u64(*ac, "start_step", deck.acoustics.start_step, error)) return false;
        if (!read_u64(*ac, "sample_stride", deck.acoustics.sample_stride, error)) return false;
        if (!read_double(*ac, "reference_pressure", deck.acoustics.reference_pressure, error)) return false;
        if (!read_double(*ac, "ambient_pressure", deck.acoustics.ambient_pressure, error)) return false;
        if (!read_double(*ac, "speed_of_sound", deck.acoustics.speed_of_sound, error)) return false;
        if (!read_vec3_double(*ac, "freestream_velocity", deck.acoustics.freestream_velocity, error)) return false;
        if (!read_bool(*ac, "compute_spectra", deck.acoustics.compute_spectra, error)) return false;
        std::uint64_t ws = deck.acoustics.welch_segments;
        if (!read_u64(*ac, "welch_segments", ws, error)) return false;
        deck.acoustics.welch_segments = static_cast<std::uint32_t>(std::max<std::uint64_t>(1u, ws));
        std::uint64_t fi_steps = deck.acoustics.flush_interval_steps;
        if (!read_u64(*ac, "flush_interval_steps", fi_steps, error)) return false;
        deck.acoustics.flush_interval_steps = static_cast<std::uint32_t>(fi_steps);

        if (const TomlValue* nf = ac->find("near_field")) {
            if (!validate_allowed_keys(*nf, "acoustics.near_field", {
                    "enabled", "field_enabled", "field_stride",
                    "roi_enabled", "roi_min", "roi_max",
                    "trilinear_interpolation"}, error)) return false;
            if (!read_bool(*nf, "enabled", deck.acoustics.near_field.enabled, error)) return false;
            if (!read_bool(*nf, "field_enabled", deck.acoustics.near_field.field_enabled, error)) return false;
            if (!read_u64(*nf, "field_stride", deck.acoustics.near_field.field_stride, error)) return false;
            if (!read_bool(*nf, "roi_enabled", deck.acoustics.near_field.roi_enabled, error)) return false;
            if (!read_vec3_double(*nf, "roi_min", deck.acoustics.near_field.roi_min, error)) return false;
            if (!read_vec3_double(*nf, "roi_max", deck.acoustics.near_field.roi_max, error)) return false;
            if (!read_bool(*nf, "trilinear_interpolation", deck.acoustics.near_field.trilinear_interpolation, error)) return false;
        }

        if (const TomlValue* mics = ac->find("microphones")) {
            if (!mics->is_array()) {
                error = "line " + std::to_string(mics->line) + ": acoustics.microphones must be an array of tables ([[acoustics.microphones]])";
                return false;
            }
            deck.acoustics.microphones.reserve(mics->array_val.size());
            for (std::size_t i = 0u; i < mics->array_val.size(); ++i) {
                coollbm::acoustics::ReceiverSpec spec;
                if (!parse_acoustic_receiver_entry(
                        mics->array_val[i],
                        "acoustics.microphones[" + std::to_string(i) + "]",
                        "mic",
                        i,
                        spec,
                        error)) return false;
                deck.acoustics.microphones.push_back(std::move(spec));
            }
        }

        if (const TomlValue* fw = ac->find("fwh")) {
            if (!validate_allowed_keys(*fw, "acoustics.fwh", {
                    "enabled", "surface_kind", "surface_type",
                    "min", "max", "open_faces",
                    "center", "radius", "height", "axis", "tessellation", "include_caps",
                    "file", "translate", "rotate_deg", "scale",
                    "panel_spacing_lu", "sample_offset_lu",
                    "trilinear_interpolation", "convective",
                    "rotating", "lrf_zone", "rotation_center", "rotation_axis",
                    "rpm", "angular_velocity", "initial_angle_deg", "ramp_duration",
                    "observers"}, error)) return false;
            if (!read_bool(*fw, "enabled", deck.acoustics.fwh.enabled, error)) return false;
            std::string sk_str, st_str;
            if (!read_string(*fw, "surface_kind", sk_str, error)) return false;
            if (!sk_str.empty() && !coollbm::acoustics::parse_fwh_surface_kind(sk_str, deck.acoustics.fwh.surface_kind)) {
                error = "[acoustics.fwh]: unknown surface_kind '" + sk_str + "' (expected box, sphere, cylinder, or stl)";
                return false;
            }
            if (!read_string(*fw, "surface_type", st_str, error)) return false;
            if (!st_str.empty() && !coollbm::acoustics::parse_fwh_surface_type(st_str, deck.acoustics.fwh.surface_type)) {
                error = "[acoustics.fwh]: unknown surface_type '" + st_str + "' (expected permeable or impermeable)";
                return false;
            }
            if (!read_vec3_double(*fw, "min", deck.acoustics.fwh.min_corner, error)) return false;
            if (!read_vec3_double(*fw, "max", deck.acoustics.fwh.max_corner, error)) return false;
            if (const TomlValue* of = fw->find("open_faces")) {
                if (!of->is_array()) {
                    error = "[acoustics.fwh]: open_faces must be an array of face names";
                    return false;
                }
                deck.acoustics.fwh.open_face_mask = coollbm::acoustics::FWH_OPEN_NONE;
                for (const TomlValue& item : of->array_val) {
                    if (item.type != TomlValue::Type::String) {
                        error = "[acoustics.fwh]: open_faces elements must be strings";
                        return false;
                    }
                    std::uint32_t bit = 0u;
                    if (!coollbm::acoustics::parse_open_face_name(item.string_val, bit)) {
                        error = "[acoustics.fwh]: unknown face name '" + item.string_val + "' in open_faces";
                        return false;
                    }
                    deck.acoustics.fwh.open_face_mask |= bit;
                }
            }
            if (!read_vec3_double(*fw, "center", deck.acoustics.fwh.center, error)) return false;
            if (!read_double(*fw, "radius", deck.acoustics.fwh.radius, error)) return false;
            if (!read_double(*fw, "height", deck.acoustics.fwh.height, error)) return false;
            std::string ax_str;
            if (!read_string(*fw, "axis", ax_str, error)) return false;
            if (!ax_str.empty()) {
                const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(ax_str[0])));
                if (c != 'x' && c != 'y' && c != 'z') {
                    error = "[acoustics.fwh]: axis must be 'x', 'y', or 'z'";
                    return false;
                }
                deck.acoustics.fwh.axis = c;
            }
            std::uint64_t tess = deck.acoustics.fwh.tessellation;
            if (!read_u64(*fw, "tessellation", tess, error)) return false;
            deck.acoustics.fwh.tessellation = static_cast<std::uint32_t>(std::max<std::uint64_t>(8u, tess));
            if (!read_bool(*fw, "include_caps", deck.acoustics.fwh.include_caps, error)) return false;
            if (!read_string(*fw, "file", deck.acoustics.fwh.stl_file, error)) return false;
            if (!read_vec3_double(*fw, "translate", deck.acoustics.fwh.translate, error)) return false;
            if (!read_vec3_double(*fw, "rotate_deg", deck.acoustics.fwh.rotate_deg, error)) return false;
            if (!read_double(*fw, "scale", deck.acoustics.fwh.scale, error)) return false;
            if (!read_double(*fw, "panel_spacing_lu", deck.acoustics.fwh.panel_spacing_lu, error)) return false;
            if (!read_double(*fw, "sample_offset_lu", deck.acoustics.fwh.sample_offset_lu, error)) return false;
            if (!read_bool(*fw, "trilinear_interpolation", deck.acoustics.fwh.trilinear_interpolation, error)) return false;
            if (!read_bool(*fw, "convective", deck.acoustics.fwh.convective, error)) return false;
            if (!read_bool(*fw, "rotating", deck.acoustics.fwh.rotating, error)) return false;
            if (!read_string(*fw, "lrf_zone", deck.acoustics.fwh.lrf_zone, error)) return false;
            if (!read_vec3_double(*fw, "rotation_center", deck.acoustics.fwh.rotation_center, error)) return false;
            if (!read_vec3_double(*fw, "rotation_axis", deck.acoustics.fwh.rotation_axis, error)) return false;
            if (!read_double(*fw, "rpm", deck.acoustics.fwh.rpm, error)) return false;
            if (!read_vec3_double(*fw, "angular_velocity", deck.acoustics.fwh.angular_velocity, error)) return false;
            if (!read_double(*fw, "initial_angle_deg", deck.acoustics.fwh.initial_angle_deg, error)) return false;
            if (!read_double(*fw, "ramp_duration", deck.acoustics.fwh.ramp_duration, error)) return false;
            if (!deck.acoustics.fwh.lrf_zone.empty()) deck.acoustics.fwh.rotating = true;

            if (const TomlValue* obs = fw->find("observers")) {
                if (!obs->is_array()) {
                    error = "line " + std::to_string(obs->line) + ": acoustics.fwh.observers must be an array of tables ([[acoustics.fwh.observers]])";
                    return false;
                }
                deck.acoustics.fwh.observers.reserve(obs->array_val.size());
                for (std::size_t i = 0u; i < obs->array_val.size(); ++i) {
                    coollbm::acoustics::ReceiverSpec spec;
                    if (!parse_acoustic_receiver_entry(
                            obs->array_val[i],
                            "acoustics.fwh.observers[" + std::to_string(i) + "]",
                            "observer",
                            i,
                            spec,
                            error)) return false;
                    deck.acoustics.fwh.observers.push_back(std::move(spec));
                }
            }
        }
    }

    // [[probes]]
    if (const TomlValue* pr = root.find("probes")) {
        if (!pr->is_array()) {
            error = "line " + std::to_string(pr->line) + ": probes must be an array of tables ([[probes]])";
            return false;
        }
        deck.probes.reserve(pr->array_val.size());
        for (std::size_t i = 0u; i < pr->array_val.size(); ++i) {
            ProbeSpec spec;
            if (!parse_probe_entry(pr->array_val[i], i, spec, error)) return false;
            deck.probes.push_back(std::move(spec));
        }
    }

    // [statistics]
    if (const TomlValue* st = root.find("statistics")) {
        if (!validate_allowed_keys(*st, "statistics", {
                "enabled", "start_step", "window_steps", "stride", "turbulence_fields"}, error)) return false;
        if (!read_bool(*st, "enabled", deck.statistics_enabled, error)) return false;
        if (!read_u64(*st, "start_step", deck.statistics_start_step, deck.has_statistics_start_step, error)) return false;
        if (!read_u64(*st, "window_steps", deck.statistics_window_steps, error)) return false;
        if (!read_u64(*st, "stride", deck.statistics_stride, error)) return false;
        if (deck.statistics_stride == 0u) {
            error = "[statistics]: stride must be >= 1";
            return false;
        }
        if (const TomlValue* tf = st->find("turbulence_fields")) {
            if (!tf->is_array()) {
                error = "[statistics]: turbulence_fields must be a string array";
                return false;
            }
            deck.statistics_turbulence.tke = false;
            deck.statistics_turbulence.ti = false;
            deck.statistics_turbulence.tls = false;
            for (const TomlValue& item : tf->array_val) {
                if (item.type != TomlValue::Type::String) {
                    error = "[statistics]: turbulence_fields elements must be strings";
                    return false;
                }
                const std::string s = to_lower(item.string_val);
                if (s == "tke") deck.statistics_turbulence.tke = true;
                else if (s == "ti") deck.statistics_turbulence.ti = true;
                else if (s == "tls") deck.statistics_turbulence.tls = true;
                else {
                    error = "[statistics]: unknown turbulence field '" + item.string_val + "'";
                    return false;
                }
            }
        }
    }

    // [output]
    if (const TomlValue* o = root.find("output")) {
        if (!validate_allowed_keys(*o, "output", {
                "directory", "prefix", "vtk", "vtkhdf", "netcdf", "raw_vtk",
                "unsteady_interval", "unsteady_start_step",
                "clip_enabled", "clip_min", "clip_max", "stride",
                "checkpoint_interval_steps", "checkpoint_interval_minutes", "checkpoint_keep_count"}, error)) return false;
        if (!read_string(*o, "directory", deck.output_dir, error)) return false;
        if (!read_string(*o, "prefix", deck.output_prefix, error)) return false;
        if (!read_bool(*o, "vtk", deck.output_vtk, error)) return false;
        if (!read_bool(*o, "vtkhdf", deck.output_vtkhdf, error)) return false;
        if (!read_bool(*o, "netcdf", deck.output_netcdf, error)) return false;
        if (!read_bool(*o, "raw_vtk", deck.output_raw_vtk, error)) return false;
        if (!read_u64(*o, "unsteady_interval", deck.unsteady_interval, error)) return false;
        if (!read_u64(*o, "unsteady_start_step", deck.unsteady_start_step, error)) return false;
        if (!read_bool(*o, "clip_enabled", deck.output_clip_enabled, error)) return false;
        if (!read_vec3_double(*o, "clip_min", deck.output_clip_min, error)) return false;
        if (!read_vec3_double(*o, "clip_max", deck.output_clip_max, error)) return false;
        std::uint64_t stride_val = deck.output_stride;
        if (!read_u64(*o, "stride", stride_val, error)) return false;
        deck.output_stride = static_cast<std::uint32_t>(std::min<std::uint64_t>(stride_val, 64u));
        if (!read_u64(*o, "checkpoint_interval_steps", deck.checkpoint_interval_steps, error)) return false;
        if (!read_double(*o, "checkpoint_interval_minutes", deck.checkpoint_interval_minutes, error)) return false;
        std::uint64_t keep_val = deck.checkpoint_keep_count;
        if (!read_u64(*o, "checkpoint_keep_count", keep_val, error)) return false;
        deck.checkpoint_keep_count = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(keep_val, 1u, 16u));
    }

    // [aerodynamics]
    if (const TomlValue* a = root.find("aerodynamics")) {
        if (!validate_allowed_keys(*a, "aerodynamics", {
                "ref_area", "ref_length", "flow_dir", "lift_dir", "moment_center"}, error)) return false;
        if (!read_double(*a, "ref_area", deck.aero_ref_area, error)) return false;
        if (!read_double(*a, "ref_length", deck.aero_ref_length, error)) return false;
        if (!read_vec3_double(*a, "flow_dir", deck.aero_flow_dir, error)) return false;
        if (!read_vec3_double(*a, "lift_dir", deck.aero_lift_dir, error)) return false;
        if (!read_vec3_double(*a, "moment_center", deck.aero_moment_center, error)) return false;
    }

    // [stopping]
    if (const TomlValue* sp = root.find("stopping")) {
        if (!validate_allowed_keys(*sp, "stopping", {
                "residual_u", "residual_patience", "max_mach_guard"}, error)) return false;
        double ru = 0.0;
        bool has_ru = false;
        if (!read_double(*sp, "residual_u", ru, has_ru, error)) return false;
        if (has_ru) {
            if (!std::isfinite(ru) || ru < 0.0) {
                error = "[stopping]: residual_u must be finite and >= 0";
                return false;
            }
            if (ru > 0.0) deck.stop_residual_u = ru;
        }
        std::uint64_t pat = deck.stop_residual_patience;
        if (!read_u64(*sp, "residual_patience", pat, error)) return false;
        deck.stop_residual_patience = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(pat, 1u, 1000u));
        if (!read_double(*sp, "max_mach_guard", deck.stop_max_mach_guard, deck.has_stop_max_mach_guard, error)) return false;
    }

    return resolve_and_validate(deck, error);
}

bool parse_coollbm_deck(const std::filesystem::path& deck_path,
                        CoolLBMDeck& deck,
                        std::string& error) {
    std::ifstream in(deck_path, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        error = "could not open deck file '" + deck_path.string() + "'";
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::filesystem::path abs_path = std::filesystem::weakly_canonical(deck_path);
    if (!parse_coollbm_deck_text(ss.str(), abs_path.parent_path(), deck, error)) {
        return false;
    }
    deck.deck_path = abs_path;
    return true;
}

bool resolve_coollbm_deck(CoolLBMDeck& deck, std::string& error) {
    return resolve_and_validate(deck, error);
}

namespace {

std::string toml_quote(const std::string& s) {
    std::string out = "\"";
    for (const char ch : s) {
        if (ch == '\\') out += "\\\\";
        else if (ch == '"') out += "\\\"";
        else if (ch == '\n') out += "\\n";
        else if (ch == '\r') out += "\\r";
        else if (ch == '\t') out += "\\t";
        else out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

std::string toml_num(const double v) {
    std::ostringstream ss;
    ss << std::setprecision(12) << v;
    std::string s = ss.str();
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

std::string toml_vec3(const std::array<double, 3>& v) {
    return "[" + toml_num(v[0]) + ", " + toml_num(v[1]) + ", " + toml_num(v[2]) + "]";
}

const char* vk_uc_mode_toml(const coollbm::bc::VkInletUcMode mode) noexcept {
    return mode == coollbm::bc::VkInletUcMode::NORMAL_COMPONENT ? "normal_component" : "norm_mean";
}

const char* vk_face_mode_toml(const coollbm::bc::VkInletFaceMode mode) noexcept {
    switch (mode) {
    case coollbm::bc::VkInletFaceMode::AUTO_SIDES: return "auto_sides";
    case coollbm::bc::VkInletFaceMode::TARGET_INFLOW: return "target_inflow";
    case coollbm::bc::VkInletFaceMode::EXCLUDE_DOWNSTREAM: return "exclude_downstream";
    case coollbm::bc::VkInletFaceMode::EXCLUDE_DOWNSTREAM_SIDES: return "exclude_downstream_sides";
    case coollbm::bc::VkInletFaceMode::ALL_SIDES: return "all_sides";
    case coollbm::bc::VkInletFaceMode::ALL_SELECTED: return "all_selected";
    }
    return "auto_sides";
}

const char* particle_integrator_toml_name(const coollbm::particle_advection::Integrator ig) noexcept {
    switch (ig) {
    case coollbm::particle_advection::Integrator::Euler: return "euler";
    case coollbm::particle_advection::Integrator::HeunRk2: return "rk2";
    case coollbm::particle_advection::Integrator::Rk4: return "rk4";
    case coollbm::particle_advection::Integrator::Rk6: return "rk6";
    }
    return "rk4";
}

void write_acoustic_receiver_toml(std::ostringstream& out,
                                  const char* header,
                                  const coollbm::acoustics::ReceiverSpec& r) {
    out << header << "\n";
    out << "name = " << toml_quote(r.name) << "\n";
    out << "kind = " << toml_quote(coollbm::acoustics::array_kind_name(r.kind)) << "\n";
    if (r.kind == coollbm::acoustics::ArrayKind::Point) {
        out << "position = " << toml_vec3(r.position) << "\n";
    } else if (r.kind == coollbm::acoustics::ArrayKind::Line) {
        out << "start = " << toml_vec3(r.start) << "\n";
        out << "end = " << toml_vec3(r.end) << "\n";
        out << "count = " << r.count << "\n";
    } else {
        out << "center = " << toml_vec3(r.center) << "\n";
        out << "axis = " << toml_vec3(r.axis) << "\n";
        out << "radius = " << toml_num(r.radius) << "\n";
        out << "start_angle_deg = " << toml_num(r.start_angle_deg) << "\n";
        out << "end_angle_deg = " << toml_num(r.end_angle_deg) << "\n";
        out << "count = " << r.count << "\n";
    }
    if (r.co_rotating) {
        out << "co_rotating = true\n";
    }
    out << "\n";
}

} // namespace

std::string format_coollbm_deck_toml(const CoolLBMDeck& deck) {
    std::ostringstream out;
    out << "# CoolLBM Simulation Deck (.coollbm)\n\n";

    out << "[case]\n";
    out << "name = " << toml_quote(deck.case_name) << "\n\n";

    out << "[units]\n";
    out << "mode = " << toml_quote(unit_mode_name(deck.unit_mode)) << "\n";
    if (deck.unit_mode == UnitMode::SI) {
        out << "reference_velocity = " << toml_num(deck.reference_velocity) << "\n";
        out << "lbm_reference_velocity = " << toml_num(deck.lbm_reference_velocity) << "\n";
        out << "density = " << toml_num(deck.density) << "\n";
        out << "reference_temperature = " << toml_num(deck.reference_temperature) << "\n";
        out << "temperature_scale = " << toml_num(deck.temperature_scale) << "\n";
    } else {
        out << "lbm_reference_velocity = " << toml_num(deck.lbm_reference_velocity) << "\n";
    }
    out << "\n";

    out << "[domain]\n";
    if (deck.has_size && deck.size[0] > 0.0 && deck.size[1] > 0.0 && deck.size[2] > 0.0) {
        out << "size = " << toml_vec3(deck.size) << "\n";
    }
    out << "origin = " << toml_vec3(deck.origin) << "\n";
    if (deck.has_resolution && deck.resolution[0] > 0u && deck.resolution[1] > 0u && deck.resolution[2] > 0u) {
        out << "resolution = [" << deck.resolution[0] << ", " << deck.resolution[1] << ", " << deck.resolution[2] << "]\n";
    } else if (deck.cell_size > 0.0) {
        out << "cell_size = " << toml_num(deck.cell_size) << "\n";
    } else if (deck.resolved_grid[0] > 0u) {
        out << "resolution = [" << deck.resolved_grid[0] << ", " << deck.resolved_grid[1] << ", " << deck.resolved_grid[2] << "]\n";
    }
    out << "gpu_split = [" << deck.gpu_split[0] << ", " << deck.gpu_split[1] << ", " << deck.gpu_split[2] << "]\n\n";

    out << "[lattice]\n";
    out << "velocity_set = " << toml_quote(deck.velocity_set == Momentum_Lattice::Q27 ? "D3Q27" : "D3Q19") << "\n";
    out << "collision = " << toml_quote(
        deck.collision == Collision_Operator::TRT ? "TRT"
        : (deck.collision == Collision_Operator::MRT ? "MRT"
           : (deck.collision == Collision_Operator::KBC ? "KBC" : "SRT"))) << "\n";
    if (deck.collision == Collision_Operator::TRT && std::fabs(deck.trt_magic - 0.1875) > 1.0e-7) {
        out << "trt_magic = " << toml_num(deck.trt_magic) << "\n";
    }
    if (deck.collision == Collision_Operator::MRT) {
        const MRT_Relaxation_Rates def{};
        if (std::fabs(deck.mrt_rates.s_e - def.s_e) > 1.0e-6f) out << "mrt_s_e = " << toml_num(deck.mrt_rates.s_e) << "\n";
        if (std::fabs(deck.mrt_rates.s_eps - def.s_eps) > 1.0e-6f) out << "mrt_s_eps = " << toml_num(deck.mrt_rates.s_eps) << "\n";
        if (std::fabs(deck.mrt_rates.s_q - def.s_q) > 1.0e-6f) out << "mrt_s_q = " << toml_num(deck.mrt_rates.s_q) << "\n";
        if (std::fabs(deck.mrt_rates.s_pi - def.s_pi) > 1.0e-6f) out << "mrt_s_pi = " << toml_num(deck.mrt_rates.s_pi) << "\n";
        if (std::fabs(deck.mrt_rates.s_m - def.s_m) > 1.0e-6f) out << "mrt_s_m = " << toml_num(deck.mrt_rates.s_m) << "\n";
    }
    if (deck.collision == Collision_Operator::KBC) {
        const KBC_Configuration def{};
        out << "kbc_variant = " << toml_quote(get_kbc_variant_name(deck.kbc.variant)) << "\n";
        out << "kbc_equilibrium = " << toml_quote(get_kbc_equilibrium_name(deck.kbc.equilibrium)) << "\n";
        if (deck.kbc.fallback != def.fallback)
            out << "kbc_fallback = " << toml_quote(get_kbc_fallback_name(deck.kbc.fallback)) << "\n";
        if (std::fabs(deck.kbc.omega_h_min - def.omega_h_min) > 1.0e-6f)
            out << "kbc_omega_h_min = " << toml_num(deck.kbc.omega_h_min) << "\n";
        if (std::fabs(deck.kbc.omega_h_max - def.omega_h_max) > 1.0e-6f)
            out << "kbc_omega_h_max = " << toml_num(deck.kbc.omega_h_max) << "\n";
        if (std::fabs(deck.kbc.denom_eps - def.denom_eps) > 1.0e-18f)
            out << "kbc_denom_eps = " << toml_num(deck.kbc.denom_eps) << "\n";
        if (deck.kbc.newton_iters != def.newton_iters)
            out << "kbc_newton_iters = " << deck.kbc.newton_iters << "\n";
        if (deck.kbc.positivity_guard != def.positivity_guard)
            out << "kbc_positivity_guard = " << (deck.kbc.positivity_guard ? "true" : "false") << "\n";
        if (deck.kbc.compressible) {
            out << "kbc_compressible = true\n";
            out << "kbc_gamma = " << toml_num(deck.kbc.adiabatic_gamma) << "\n";
            out << "kbc_prandtl = " << toml_num(deck.kbc.prandtl) << "\n";
            out << "kbc_reference_temperature = " << toml_num(deck.kbc.reference_temperature) << "\n";
            out << "kbc_cubic_correction = " << (deck.kbc.cubic_correction ? "true" : "false") << "\n";
            out << "kbc_energy_ghost = " << toml_quote(get_kbc_energy_ghost_name(deck.kbc.energy_ghost)) << "\n";
            if (std::fabs(deck.kbc.energy_ghost_blend - def.energy_ghost_blend) > 1.0e-6f)
                out << "kbc_energy_ghost_blend = " << toml_num(deck.kbc.energy_ghost_blend) << "\n";
            if (std::fabs(deck.kbc.viscosity_temp_exponent - def.viscosity_temp_exponent) > 1.0e-6f)
                out << "kbc_viscosity_temp_exponent = " << toml_num(deck.kbc.viscosity_temp_exponent) << "\n";
            if (std::fabs(deck.kbc.entropic_thermal_coeff - def.entropic_thermal_coeff) > 1.0e-6f)
                out << "kbc_entropic_thermal_coeff = " << toml_num(deck.kbc.entropic_thermal_coeff) << "\n";
            if (deck.kbc.match_physical_mach != def.match_physical_mach)
                out << "kbc_match_physical_mach = " << (deck.kbc.match_physical_mach ? "true" : "false") << "\n";
            if (std::fabs(deck.kbc.specific_gas_constant - def.specific_gas_constant) > 1.0e-3f)
                out << "kbc_gas_constant = " << toml_num(deck.kbc.specific_gas_constant) << "\n";
        }
    }
    out << "ddf_storage = " << toml_quote(
        deck.ddf_storage == DDF_Storage::FP16S ? "FP16S"
        : (deck.ddf_storage == DDF_Storage::FP16C ? "FP16C" : "FP32")) << "\n";
    out << "thermal_enabled = " << (deck.thermal_enabled ? "true" : "false") << "\n";
    out << "thermal_lattice = " << toml_quote(
        deck.thermal_lattice == Temperature_Lattice::Q27 ? "D3Q27"
        : (deck.thermal_lattice == Temperature_Lattice::Q19 ? "D3Q19" : "D3Q7")) << "\n\n";

    out << "[time]\n";
    if (deck.has_duration && deck.duration > 0.0 && !deck.has_steps) {
        out << "duration = " << toml_num(deck.duration) << "\n\n";
    } else {
        const std::uint64_t s = deck.has_steps ? deck.steps : deck.resolved_steps;
        out << "steps = " << s << "\n\n";
    }

    out << "[physics]\n";
    out << "kinematic_viscosity = " << toml_num(deck.kinematic_viscosity) << "\n";
    if (deck.thermal_enabled) {
        out << "thermal_diffusivity = " << toml_num(deck.thermal_diffusivity) << "\n";
    }
    if (deck.body_force[0] != 0.0 || deck.body_force[1] != 0.0 || deck.body_force[2] != 0.0) {
        out << "body_force = " << toml_vec3(deck.body_force) << "\n";
    }
    if (deck.rotation[0] != 0.0 || deck.rotation[1] != 0.0 || deck.rotation[2] != 0.0) {
        out << "rotation = " << toml_vec3(deck.rotation) << "\n";
    }
    if (deck.buoyancy) {
        out << "buoyancy = true\n";
        out << "gravity = " << toml_vec3(deck.gravity) << "\n";
        out << "thermal_expansion = " << toml_num(deck.thermal_expansion) << "\n";
    }
    out << "\n";

    out << "[physics.sgs]\n";
    out << "enabled = " << (deck.sgs.enabled ? "true" : "false") << "\n";
    out << "model = " << toml_quote(
        deck.sgs.model == Subgrid_Model::WALE ? "wale"
        : (deck.sgs.model == Subgrid_Model::Vreman ? "vreman" : "smagorinsky")) << "\n";
    out << "cs = " << toml_num(deck.sgs.smagorinsky_constant) << "\n";
    if (deck.sgs.model == Subgrid_Model::WALE) {
        out << "cw = " << toml_num(deck.sgs.wale_constant) << "\n";
    } else if (deck.sgs.model == Subgrid_Model::Vreman) {
        out << "cv = " << toml_num(deck.sgs.vreman_constant) << "\n";
    }
    out << "scalar_coupling = " << (deck.sgs.scalar_coupling ? "true" : "false") << "\n";
    out << "turbulent_prandtl = " << toml_num(deck.sgs.turbulent_prandtl) << "\n";
    if (deck.sgs.fixed_eddy_viscosity >= 0.0f) {
        out << "fixed_eddy_viscosity = " << toml_num(deck.sgs.fixed_eddy_viscosity) << "\n";
    }
    out << "diagnostics_interval = " << deck.sgs_diagnostics_interval << "\n\n";

    out << "[physics.wall_model]\n";
    out << "enabled = " << (deck.wall_model.enabled ? "true" : "false") << "\n";
    out << "kappa = " << toml_num(deck.wall_model.kappa) << "\n";
    out << "smooth_wall_b = " << toml_num(deck.wall_model.smooth_wall_B) << "\n";
    out << "z0_horizontal = " << toml_num(deck.wall_model.z0_ground_m) << "\n";
    out << "z0_vertical = " << toml_num(deck.wall_model.z0_building_m) << "\n";
    out << "molecular_nu_m2_s = " << toml_num(deck.wall_model.molecular_nu_m2_s) << "\n";
    out << "sgs_layers = " << deck.wall_model.sgs_layers << "\n";
    out << "apply_to_ibm = " << (deck.wall_model.surface_ibm ? "true" : "false") << "\n\n";

    out << "[physics.surface_ibm]\n";
    out << "enabled = " << (deck.surface_ibm.enabled ? "true" : "false") << "\n";
    out << "delta_kernel = " << toml_quote(
        coollbm::surface_ibm::delta_kernel_name(deck.surface_ibm.delta_kernel)) << "\n";
    out << "geometry_policy = " << toml_quote(
        deck.surface_ibm.geometry_policy == coollbm::surface_ibm::GeometryPolicy::AllTriangles
            ? "all_triangles" : "exterior_union") << "\n";
    out << "marker_spacing_lu = " << toml_num(deck.surface_ibm.marker_spacing_lu) << "\n";
    out << "forcing_iterations = " << deck.surface_ibm.forcing_iterations << "\n";
    out << "relaxation = " << toml_num(deck.surface_ibm.relaxation) << "\n";
    out << "residual_tolerance = " << toml_num(deck.surface_ibm.residual_tolerance) << "\n";
    out << "retraction_lu = " << toml_num(deck.surface_ibm.retraction_lu) << "\n";
    out << "support_thickness_lu = " << toml_num(deck.surface_ibm.support_thickness_lu) << "\n";
    out << "max_markers = " << deck.surface_ibm.max_markers << "\n";
    out << "strict_geometry = " << (deck.surface_ibm.strict_geometry ? "true" : "false") << "\n";
    out << "diagnostics_interval = " << deck.surface_ibm.diagnostics_interval << "\n\n";

    const bool cw_non_default =
        deck.curved_wall.enabled ||
        deck.curved_wall.mode != coollbm::solver::Curved_Wall_Mode::Auto ||
        deck.curved_wall.pressure_integration != coollbm::solver::Curved_Wall_Pressure_Integration::MomentumBalance ||
        deck.curved_wall.confined_bounce_back ||
        deck.curved_wall.friction_length_m > 0.0f ||
        deck.curved_wall.transition_re != 5.e5f ||
        deck.curved_wall.exchange_distance_lu != 1.5f ||
        deck.curved_wall.kappa != 0.41f ||
        deck.curved_wall.smooth_wall_B != 5.2f ||
        deck.curved_wall.z0_m > 0.0f;
    if (cw_non_default) {
        out << "[physics.curved_wall]\n";
        out << "enabled = " << (deck.curved_wall.enabled ? "true" : "false") << "\n";
        const char* cwm = deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::Bouzidi ? "bouzidi"
            : (deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::WallModel ? "wall_model" : "auto");
        out << "mode = " << toml_quote(cwm) << "\n";
        out << "pressure_integration = " << toml_quote(pressure_integration_name(deck.curved_wall.pressure_integration)) << "\n";
        if (deck.curved_wall.confined_bounce_back) out << "confined_bounce_back = true\n";
        if (deck.curved_wall.friction_length_m > 0.0f)
            out << "friction_length_m = " << toml_num(deck.curved_wall.friction_length_m) << "\n";
        if (deck.curved_wall.friction_length_m > 0.0f || deck.curved_wall.transition_re != 5.e5f)
            out << "transition_re = " << toml_num(deck.curved_wall.transition_re) << "\n";
        out << "exchange_distance_lu = " << toml_num(deck.curved_wall.exchange_distance_lu) << "\n";
        out << "kappa = " << toml_num(deck.curved_wall.kappa) << "\n";
        out << "smooth_wall_b = " << toml_num(deck.curved_wall.smooth_wall_B) << "\n";
        if (deck.curved_wall.z0_m > 0.0f) out << "z0_m = " << toml_num(deck.curved_wall.z0_m) << "\n";
        out << "\n";
    }

    out << "[initial]\n";
    out << "velocity = " << toml_vec3(deck.initial_velocity) << "\n";
    if (deck.initial_density.has_value()) {
        out << "density = " << toml_num(*deck.initial_density) << "\n";
    }
    if (deck.initial_temperature.has_value()) {
        out << "temperature = " << toml_num(*deck.initial_temperature) << "\n";
    }
    if (!deck.initial_profile_file.empty()) {
        out << "profile_file = " << toml_quote(deck.initial_profile_file) << "\n";
    }
    out << "\n";

    for (int i = 0; i < 6; ++i) {
        const auto& f = deck.faces[i];
        out << "[boundaries." << face_name(static_cast<FaceId>(i)) << "]\n";
        out << "type = " << toml_quote(boundary_type_name(f.type)) << "\n";
        if (f.type == BoundaryType::Velocity || f.type == BoundaryType::Wall) {
            if (f.type == BoundaryType::Velocity ||
                f.velocity[0] != 0.0 || f.velocity[1] != 0.0 || f.velocity[2] != 0.0) {
                out << "velocity = " << toml_vec3(f.velocity) << "\n";
            }
        }
        if (f.type == BoundaryType::Velocity) {
            const char* pstr = (f.profile == VelocityProfileKind::Parabolic) ? "parabolic"
                : (f.profile == VelocityProfileKind::Table ? "table" : "uniform");
            out << "profile = " << toml_quote(pstr) << "\n";
            if (!f.profile_file.empty()) {
                out << "profile_file = " << toml_quote(f.profile_file) << "\n";
            }
        }
        if (f.density.has_value()) {
            out << "density = " << toml_num(*f.density) << "\n";
        }
        if (f.temperature.has_value()) {
            out << "temperature = " << toml_num(*f.temperature) << "\n";
        }
        out << "\n";
    }

    if (deck.buffer_nudging.enabled) {
        out << "[boundaries.buffer_nudging]\n";
        out << "enabled = true\n";
        if (deck.buffer_nudging.cells > 0) out << "cells = " << deck.buffer_nudging.cells << "\n";
        else out << "thickness = " << toml_num(deck.buffer_nudging.thickness) << "\n";
        out << "tau = " << toml_num(deck.buffer_nudging.tau) << "\n";
        out << "nudge_vertical = " << (deck.buffer_nudging.nudge_vertical ? "true" : "false") << "\n";
        out << "downstream_face = " << toml_quote(deck.buffer_nudging.downstream_face) << "\n\n";
    }

    if (deck.top_sponge.enabled) {
        out << "[boundaries.top_sponge]\n";
        out << "enabled = true\n";
        if (deck.top_sponge.cells > 0) out << "cells = " << deck.top_sponge.cells << "\n";
        else out << "thickness = " << toml_num(deck.top_sponge.thickness) << "\n";
        out << "tau = " << toml_num(deck.top_sponge.tau) << "\n\n";
    }

    if (deck.vk_inlet.enable) {
        out << "[boundaries.vk_inlet]\n";
        out << "enabled = true\n";
        out << "ti = " << toml_num(deck.vk_inlet.ti) << "\n";
        out << "sigma = " << toml_num(deck.vk_inlet.sigma_si) << "\n";
        out << "length_scale = " << toml_num(deck.vk_inlet.L_si) << "\n";
        out << "nmodes = " << deck.vk_inlet.nmodes << "\n";
        out << "seed = " << deck.vk_inlet.seed << "\n";
        out << "update_stride = " << deck.vk_inlet.update_stride << "\n";
        out << "uc_mode = " << toml_quote(vk_uc_mode_toml(deck.vk_inlet.uc_mode)) << "\n";
        out << "same_realization_all_faces = " << (deck.vk_inlet.same_realization_all_faces ? "true" : "false") << "\n";
        out << "stride_interpolation = " << (deck.vk_inlet.stride_interpolation ? "true" : "false") << "\n";
        out << "inflow_only = " << (deck.vk_inlet.inflow_only ? "true" : "false") << "\n";
        out << "face_mode = " << toml_quote(vk_face_mode_toml(deck.vk_inlet.face_mode)) << "\n";
        out << "anisotropy = " << toml_vec3({deck.vk_inlet.anisotropy_scale.x, deck.vk_inlet.anisotropy_scale.y, deck.vk_inlet.anisotropy_scale.z}) << "\n\n";
    }

    for (const auto& g : deck.geometries) {
        out << "[[geometry]]\n";
        const char* kind = (g.kind == GeometryKind::Box) ? "box"
            : (g.kind == GeometryKind::Sphere ? "sphere"
            : (g.kind == GeometryKind::Cylinder ? "cylinder" : "stl"));
        out << "type = " << toml_quote(kind) << "\n";
        if (!g.name.empty()) out << "name = " << toml_quote(g.name) << "\n";
        if (g.kind == GeometryKind::Box) {
            if (g.has_min_max) {
                out << "min = " << toml_vec3(g.min_corner) << "\n";
                out << "max = " << toml_vec3(g.max_corner) << "\n";
            } else {
                out << "center = " << toml_vec3(g.center) << "\n";
                out << "size = " << toml_vec3(g.size) << "\n";
            }
        } else if (g.kind == GeometryKind::Sphere) {
            out << "center = " << toml_vec3(g.center) << "\n";
            out << "radius = " << toml_num(g.radius) << "\n";
            out << "tessellation = " << g.tessellation << "\n";
        } else if (g.kind == GeometryKind::Cylinder) {
            out << "center = " << toml_vec3(g.center) << "\n";
            out << "radius = " << toml_num(g.radius) << "\n";
            out << "height = " << toml_num(g.height) << "\n";
            out << "axis = " << toml_quote(std::string(1u, g.axis)) << "\n";
            out << "tessellation = " << g.tessellation << "\n";
        } else if (g.kind == GeometryKind::Stl) {
            out << "file = " << toml_quote(g.file) << "\n";
            out << "translate = " << toml_vec3(g.translate) << "\n";
            out << "scale = " << toml_num(g.scale) << "\n";
        }
        if (g.rotate_deg[0] != 0.0 || g.rotate_deg[1] != 0.0 || g.rotate_deg[2] != 0.0) {
            out << "rotate_deg = " << toml_vec3(g.rotate_deg) << "\n";
        }
        if (g.velocity[0] != 0.0 || g.velocity[1] != 0.0 || g.velocity[2] != 0.0) {
            out << "velocity = " << toml_vec3(g.velocity) << "\n";
        }
        if (g.angular_velocity[0] != 0.0 || g.angular_velocity[1] != 0.0 || g.angular_velocity[2] != 0.0) {
            out << "angular_velocity = " << toml_vec3(g.angular_velocity) << "\n";
        }
        if (g.rpm != 0.0) {
            out << "rpm = " << toml_num(g.rpm) << "\n";
        }
        if (g.has_rotation_axis || g.rpm != 0.0) {
            out << "rotation_axis = " << toml_vec3(g.rotation_axis) << "\n";
        }
        if (g.has_rotation_center) {
            out << "rotation_center = " << toml_vec3(g.rotation_center) << "\n";
        }
        if (g.initial_angle_deg != 0.0) {
            out << "initial_angle_deg = " << toml_num(g.initial_angle_deg) << "\n";
        }
        if (g.ramp_duration > 0.0) {
            out << "ramp_duration = " << toml_num(g.ramp_duration) << "\n";
        }
        if (g.ramp_steps > 0u) {
            out << "ramp_steps = " << g.ramp_steps << "\n";
        }
        out << "surface_ibm = " << (g.surface_ibm ? "true" : "false") << "\n";
        if (g.curved_wall.has_value()) {
            out << "curved_wall = " << (*g.curved_wall ? "true" : "false") << "\n";
        }
        if (!g.moving_voxels) {
            out << "moving_voxels = false\n";
        }
        out << "flag = " << toml_quote(g.flag == GeometryFlag::Equilibrium ? "equilibrium" : "solid") << "\n";
        if (g.temperature.has_value()) {
            out << "temperature = " << toml_num(*g.temperature) << "\n";
        }
        out << "\n";
    }

    if (deck.nesting_enabled || !deck.nesting_z_interfaces.empty() || !deck.nesting_boxes.empty()) {
        out << "[nesting]\n";
        out << "enabled = " << (deck.nesting_enabled ? "true" : "false") << "\n";
        if (!deck.nesting_z_interfaces.empty()) {
            out << "z_interfaces = [";
            for (std::size_t i = 0u; i < deck.nesting_z_interfaces.size(); ++i) {
                if (i > 0u) out << ", ";
                out << toml_num(deck.nesting_z_interfaces[i]);
            }
            out << "]\n\n";
        } else {
            out << "\n";
            for (const auto& bx : deck.nesting_boxes) {
                out << "[[nesting.boxes]]\n";
                if (!bx.name.empty()) out << "name = " << toml_quote(bx.name) << "\n";
                out << "min = " << toml_vec3(bx.min_corner) << "\n";
                out << "max = " << toml_vec3(bx.max_corner) << "\n";
                if (bx.rotating_frame) {
                    out << "rotating_frame = true\n";
                    if (bx.has_rotation_center) out << "rotation_center = " << toml_vec3(bx.rotation_center) << "\n";
                    if (bx.has_rotation_axis) out << "rotation_axis = " << toml_vec3(bx.rotation_axis) << "\n";
                    if (bx.rpm != 0.0) out << "rpm = " << toml_num(bx.rpm) << "\n";
                    if (bx.angular_velocity[0] != 0.0 || bx.angular_velocity[1] != 0.0 || bx.angular_velocity[2] != 0.0) {
                        out << "angular_velocity = " << toml_vec3(bx.angular_velocity) << "\n";
                    }
                    if (bx.initial_angle_deg != 0.0) out << "initial_angle_deg = " << toml_num(bx.initial_angle_deg) << "\n";
                    if (bx.ramp_duration > 0.0) out << "ramp_duration = " << toml_num(bx.ramp_duration) << "\n";
                    if (bx.sliding_radius > 0.0) out << "sliding_radius = " << toml_num(bx.sliding_radius) << "\n";
                    if (bx.has_sliding_axial) {
                        out << "sliding_s_min = " << toml_num(bx.sliding_s_min) << "\n";
                        out << "sliding_s_max = " << toml_num(bx.sliding_s_max) << "\n";
                    } else if (bx.has_sliding_z) {
                        out << "sliding_z_min = " << toml_num(bx.sliding_z_min) << "\n";
                        out << "sliding_z_max = " << toml_num(bx.sliding_z_max) << "\n";
                    }
                }
                out << "\n";
            }
        }
    }

    if (deck.particles.enabled) {
        out << "[particles]\n";
        out << "enabled = true\n";
        out << "mode = " << toml_quote(deck.particles.mode == coollbm::particle_advection::Mode::Automatic ? "automatic" : "prescribed") << "\n";
        out << "integrator = " << toml_quote(particle_integrator_toml_name(deck.particles.integrator)) << "\n";
        if (!deck.particles.particle_file.empty()) {
            out << "seed_file = " << toml_quote(deck.particles.particle_file.generic_string()) << "\n";
        }
        if (deck.particles.release_time_s.has_value()) out << "release_time = " << toml_num(*deck.particles.release_time_s) << "\n";
        if (deck.particles.release_interval_s.has_value()) out << "release_interval = " << toml_num(*deck.particles.release_interval_s) << "\n";
        if (deck.particles.automatic_spacing_m.has_value()) out << "automatic_spacing = " << toml_vec3(*deck.particles.automatic_spacing_m) << "\n";
        if (deck.particles.automatic_min_m.has_value()) out << "automatic_min = " << toml_vec3(*deck.particles.automatic_min_m) << "\n";
        if (deck.particles.automatic_max_m.has_value()) out << "automatic_max = " << toml_vec3(*deck.particles.automatic_max_m) << "\n";
        if (deck.particles.output_interval_s.has_value()) out << "output_interval = " << toml_num(*deck.particles.output_interval_s) << "\n";
        if (deck.particles.lifetime_s.has_value()) out << "lifetime = " << toml_num(*deck.particles.lifetime_s) << "\n";
        out << "max_particles = " << deck.particles.max_particles << "\n\n";
    }

    if (deck.acoustics.enabled || deck.acoustics.near_field.enabled || deck.acoustics.fwh.enabled ||
        !deck.acoustics.microphones.empty() || !deck.acoustics.fwh.observers.empty()) {
        const auto& ac = deck.acoustics;
        out << "[acoustics]\n";
        out << "enabled = " << (ac.enabled ? "true" : "false") << "\n";
        if (ac.start_step > 0u) out << "start_step = " << ac.start_step << "\n";
        out << "sample_stride = " << std::max<std::uint64_t>(1u, ac.sample_stride) << "\n";
        out << "reference_pressure = " << toml_num(ac.reference_pressure) << "\n";
        if (ac.ambient_pressure > 0.0) out << "ambient_pressure = " << toml_num(ac.ambient_pressure) << "\n";
        if (ac.speed_of_sound > 0.0) out << "speed_of_sound = " << toml_num(ac.speed_of_sound) << "\n";
        if (ac.freestream_velocity[0] != 0.0 || ac.freestream_velocity[1] != 0.0 || ac.freestream_velocity[2] != 0.0) {
            out << "freestream_velocity = " << toml_vec3(ac.freestream_velocity) << "\n";
        }
        out << "compute_spectra = " << (ac.compute_spectra ? "true" : "false") << "\n";
        if (ac.welch_segments != 4u) out << "welch_segments = " << ac.welch_segments << "\n";
        if (ac.flush_interval_steps > 0u) out << "flush_interval_steps = " << ac.flush_interval_steps << "\n";
        out << "\n";

        out << "[acoustics.near_field]\n";
        out << "enabled = " << (ac.near_field.enabled ? "true" : "false") << "\n";
        out << "field_enabled = " << (ac.near_field.field_enabled ? "true" : "false") << "\n";
        out << "field_stride = " << std::max<std::uint64_t>(1u, ac.near_field.field_stride) << "\n";
        if (ac.near_field.roi_enabled) {
            out << "roi_enabled = true\n";
            out << "roi_min = " << toml_vec3(ac.near_field.roi_min) << "\n";
            out << "roi_max = " << toml_vec3(ac.near_field.roi_max) << "\n";
        }
        out << "trilinear_interpolation = " << (ac.near_field.trilinear_interpolation ? "true" : "false") << "\n\n";

        for (const auto& m : ac.microphones) {
            write_acoustic_receiver_toml(out, "[[acoustics.microphones]]", m);
        }

        out << "[acoustics.fwh]\n";
        out << "enabled = " << (ac.fwh.enabled ? "true" : "false") << "\n";
        out << "surface_kind = " << toml_quote(coollbm::acoustics::fwh_surface_kind_name(ac.fwh.surface_kind)) << "\n";
        out << "surface_type = " << toml_quote(coollbm::acoustics::fwh_surface_type_name(ac.fwh.surface_type)) << "\n";
        if (ac.fwh.surface_kind == coollbm::acoustics::FwhSurfaceKind::Box) {
            out << "min = " << toml_vec3(ac.fwh.min_corner) << "\n";
            out << "max = " << toml_vec3(ac.fwh.max_corner) << "\n";
            if (ac.fwh.open_face_mask != 0u) {
                const auto names = coollbm::acoustics::open_face_names(ac.fwh.open_face_mask);
                out << "open_faces = [";
                for (std::size_t i = 0u; i < names.size(); ++i) {
                    if (i > 0u) out << ", ";
                    out << toml_quote(names[i]);
                }
                out << "]\n";
            }
        } else if (ac.fwh.surface_kind == coollbm::acoustics::FwhSurfaceKind::Sphere) {
            out << "center = " << toml_vec3(ac.fwh.center) << "\n";
            out << "radius = " << toml_num(ac.fwh.radius) << "\n";
            out << "tessellation = " << ac.fwh.tessellation << "\n";
        } else if (ac.fwh.surface_kind == coollbm::acoustics::FwhSurfaceKind::Cylinder) {
            out << "center = " << toml_vec3(ac.fwh.center) << "\n";
            out << "radius = " << toml_num(ac.fwh.radius) << "\n";
            out << "height = " << toml_num(ac.fwh.height) << "\n";
            out << "axis = " << toml_quote(std::string(1u, ac.fwh.axis)) << "\n";
            out << "tessellation = " << ac.fwh.tessellation << "\n";
            out << "include_caps = " << (ac.fwh.include_caps ? "true" : "false") << "\n";
        } else {
            out << "file = " << toml_quote(ac.fwh.stl_file) << "\n";
            if (ac.fwh.translate[0] != 0.0 || ac.fwh.translate[1] != 0.0 || ac.fwh.translate[2] != 0.0) {
                out << "translate = " << toml_vec3(ac.fwh.translate) << "\n";
            }
            if (ac.fwh.rotate_deg[0] != 0.0 || ac.fwh.rotate_deg[1] != 0.0 || ac.fwh.rotate_deg[2] != 0.0) {
                out << "rotate_deg = " << toml_vec3(ac.fwh.rotate_deg) << "\n";
            }
            if (ac.fwh.scale != 1.0) out << "scale = " << toml_num(ac.fwh.scale) << "\n";
        }
        out << "panel_spacing_lu = " << toml_num(ac.fwh.panel_spacing_lu) << "\n";
        if (ac.fwh.sample_offset_lu > 0.0) out << "sample_offset_lu = " << toml_num(ac.fwh.sample_offset_lu) << "\n";
        out << "trilinear_interpolation = " << (ac.fwh.trilinear_interpolation ? "true" : "false") << "\n";
        out << "convective = " << (ac.fwh.convective ? "true" : "false") << "\n";
        if (ac.fwh.rotating || !ac.fwh.lrf_zone.empty()) {
            out << "rotating = " << (ac.fwh.rotating ? "true" : "false") << "\n";
            if (!ac.fwh.lrf_zone.empty()) {
                out << "lrf_zone = " << toml_quote(ac.fwh.lrf_zone) << "\n";
            }
            out << "rotation_center = " << toml_vec3(ac.fwh.rotation_center) << "\n";
            out << "rotation_axis = " << toml_vec3(ac.fwh.rotation_axis) << "\n";
            if (ac.fwh.rpm != 0.0) out << "rpm = " << toml_num(ac.fwh.rpm) << "\n";
            if (ac.fwh.angular_velocity[0] != 0.0 || ac.fwh.angular_velocity[1] != 0.0 || ac.fwh.angular_velocity[2] != 0.0) {
                out << "angular_velocity = " << toml_vec3(ac.fwh.angular_velocity) << "\n";
            }
            if (ac.fwh.initial_angle_deg != 0.0) out << "initial_angle_deg = " << toml_num(ac.fwh.initial_angle_deg) << "\n";
            if (ac.fwh.ramp_duration > 0.0) out << "ramp_duration = " << toml_num(ac.fwh.ramp_duration) << "\n";
        }
        out << "\n";

        for (const auto& o : ac.fwh.observers) {
            write_acoustic_receiver_toml(out, "[[acoustics.fwh.observers]]", o);
        }
    }

    for (const auto& pr : deck.probes) {
        out << "[[probes]]\n";
        out << "name = " << toml_quote(pr.name) << "\n";
        if (pr.is_line) {
            out << "start = " << toml_vec3(pr.start) << "\n";
            out << "end = " << toml_vec3(pr.end) << "\n";
            out << "count = " << pr.count << "\n";
        } else {
            out << "position = " << toml_vec3(pr.position) << "\n";
        }
        out << "interval = " << pr.interval << "\n\n";
    }

    out << "[statistics]\n";
    out << "enabled = " << (deck.statistics_enabled ? "true" : "false") << "\n";
    if (deck.has_statistics_start_step) out << "start_step = " << deck.statistics_start_step << "\n";
    if (deck.statistics_window_steps > 0u) out << "window_steps = " << deck.statistics_window_steps << "\n";
    out << "stride = " << std::max<std::uint64_t>(1u, deck.statistics_stride) << "\n";
    out << "turbulence_fields = [";
    bool first_tf = true;
    auto push_tf = [&](const char* name, bool en) {
        if (!en) return;
        if (!first_tf) out << ", ";
        out << toml_quote(name);
        first_tf = false;
    };
    push_tf("tke", deck.statistics_turbulence.tke);
    push_tf("ti", deck.statistics_turbulence.ti);
    push_tf("tls", deck.statistics_turbulence.tls);
    out << "]\n\n";

    out << "[output]\n";
    out << "directory = " << toml_quote(deck.output_dir) << "\n";
    if (!deck.output_prefix.empty()) out << "prefix = " << toml_quote(deck.output_prefix) << "\n";
    out << "vtk = " << (deck.output_vtk ? "true" : "false") << "\n";
    out << "vtkhdf = " << (deck.output_vtkhdf ? "true" : "false") << "\n";
    out << "netcdf = " << (deck.output_netcdf ? "true" : "false") << "\n";
    out << "raw_vtk = " << (deck.output_raw_vtk ? "true" : "false") << "\n";
    out << "unsteady_interval = " << deck.unsteady_interval << "\n";
    out << "unsteady_start_step = " << deck.unsteady_start_step << "\n";
    if (deck.output_clip_enabled) {
        out << "clip_enabled = true\n";
        out << "clip_min = " << toml_vec3(deck.output_clip_min) << "\n";
        out << "clip_max = " << toml_vec3(deck.output_clip_max) << "\n";
    }
    if (deck.output_stride > 1u) {
        out << "stride = " << deck.output_stride << "\n";
    }
    if (deck.checkpoint_interval_steps > 0u) {
        out << "checkpoint_interval_steps = " << deck.checkpoint_interval_steps << "\n";
    }
    if (deck.checkpoint_interval_minutes > 0.0) {
        out << "checkpoint_interval_minutes = " << toml_num(deck.checkpoint_interval_minutes) << "\n";
    }
    if (deck.checkpoint_keep_count != 2u) {
        out << "checkpoint_keep_count = " << deck.checkpoint_keep_count << "\n";
    }

    if (deck.aero_ref_area > 0.0 || deck.aero_ref_length != 1.0 ||
        deck.aero_flow_dir[0] != 1.0 || deck.aero_flow_dir[1] != 0.0 || deck.aero_flow_dir[2] != 0.0 ||
        deck.aero_lift_dir[0] != 0.0 || deck.aero_lift_dir[1] != 0.0 || deck.aero_lift_dir[2] != 1.0 ||
        deck.aero_moment_center[0] != 0.0 || deck.aero_moment_center[1] != 0.0 || deck.aero_moment_center[2] != 0.0) {
        out << "\n[aerodynamics]\n";
        out << "ref_area = " << toml_num(deck.aero_ref_area) << "\n";
        out << "ref_length = " << toml_num(deck.aero_ref_length) << "\n";
        out << "flow_dir = " << toml_vec3(deck.aero_flow_dir) << "\n";
        out << "lift_dir = " << toml_vec3(deck.aero_lift_dir) << "\n";
        out << "moment_center = " << toml_vec3(deck.aero_moment_center) << "\n";
    }

    const double default_mach_guard = deck.is_kbc_compressible() ? 1.20 : 0.65;
    if (deck.stop_residual_u.has_value() || deck.has_stop_max_mach_guard ||
        std::fabs(deck.stop_max_mach_guard - default_mach_guard) > 1.0e-9 || deck.stop_residual_patience != 5u) {
        out << "\n[stopping]\n";
        if (deck.stop_residual_u.has_value()) {
            out << "residual_u = " << toml_num(*deck.stop_residual_u) << "\n";
        }
        out << "residual_patience = " << deck.stop_residual_patience << "\n";
        out << "max_mach_guard = " << toml_num(deck.stop_max_mach_guard) << "\n";
    }

    return out.str();
}

bool write_coollbm_deck_toml(const CoolLBMDeck& deck,
                             const std::filesystem::path& path,
                             std::string& error) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        error = "could not open deck file '" + path.string() + "' for writing";
        return false;
    }
    const std::string text = format_coollbm_deck_toml(deck);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    return out.good();
}

std::string format_coollbm_deck_dump(const CoolLBMDeck& deck) {
    std::ostringstream out;
    out << std::setprecision(12);
    out << "[case]\n";
    out << "name = " << deck.case_name << "\n";
    out << "output_dir = " << deck.output_dir << "\n";
    out << "output_prefix = " << deck.output_prefix << "\n\n";

    out << "[units]\n";
    out << "mode = " << unit_mode_name(deck.unit_mode) << "\n";
    out << "dx = " << deck.resolved_dx << "\n";
    out << "dt = " << deck.resolved_dt << "\n";
    out << "u_scale = " << deck.resolved_u_scale << "\n";
    out << "density = " << deck.density << "\n\n";

    out << "[domain]\n";
    out << "grid = [" << deck.resolved_grid[0] << ", " << deck.resolved_grid[1] << ", " << deck.resolved_grid[2] << "]\n";
    out << "origin = [" << deck.origin[0] << ", " << deck.origin[1] << ", " << deck.origin[2] << "]\n";
    out << "gpu_split = [" << deck.gpu_split[0] << ", " << deck.gpu_split[1] << ", " << deck.gpu_split[2] << "]\n\n";

    out << "[lattice]\n";
    out << "velocity_set = " << (deck.velocity_set == Momentum_Lattice::Q27 ? "D3Q27" : "D3Q19") << "\n";
    out << "collision = "
        << (deck.collision == Collision_Operator::TRT ? "TRT"
            : (deck.collision == Collision_Operator::MRT ? "MRT"
               : (deck.collision == Collision_Operator::KBC ? "KBC" : "SRT")))
        << "\n";
    if (deck.collision == Collision_Operator::KBC) {
        out << "kbc_variant = " << get_kbc_variant_name(deck.kbc.variant) << "\n";
        out << "kbc_resolved_variant = " << get_kbc_variant_name(deck.kbc.resolved_variant()) << "\n";
        out << "kbc_equilibrium = " << get_kbc_equilibrium_name(deck.kbc.equilibrium) << "\n";
        out << "kbc_fallback = " << get_kbc_fallback_name(deck.kbc.fallback) << "\n";
        out << "kbc_omega_h_range = [" << deck.kbc.omega_h_min << ", " << deck.kbc.omega_h_max << "]\n";
        out << "kbc_denom_eps = " << deck.kbc.denom_eps << "\n";
        out << "kbc_newton_iters = " << deck.kbc.newton_iters << "\n";
        out << "kbc_positivity_guard = " << (deck.kbc.positivity_guard ? "true" : "false") << "\n";
        out << "kbc_compressible = " << (deck.kbc.compressible ? "true" : "false") << "\n";
        if (deck.kbc.compressible) {
            out << "kbc_gamma = " << deck.kbc.adiabatic_gamma << "\n";
            out << "kbc_prandtl = " << deck.kbc.prandtl << "\n";
            out << "kbc_reference_temperature = " << deck.kbc.reference_temperature << "\n";
            out << "kbc_cubic_correction = " << (deck.kbc.cubic_correction ? "true" : "false") << "\n";
            out << "kbc_energy_ghost = " << get_kbc_energy_ghost_name(deck.kbc.energy_ghost) << "\n";
            out << "kbc_energy_ghost_blend = " << deck.kbc.energy_ghost_blend << "\n";
            out << "kbc_viscosity_temp_exponent = " << deck.kbc.viscosity_temp_exponent << "\n";
            out << "kbc_entropic_thermal_coeff = " << deck.kbc.entropic_thermal_coeff << "\n";
            out << "kbc_match_physical_mach = " << (deck.kbc.match_physical_mach ? "true" : "false") << "\n";
            out << "kbc_gas_constant = " << deck.kbc.specific_gas_constant << "\n";
        }
    }
    out << "ddf_storage = "
        << (deck.ddf_storage == DDF_Storage::FP16S ? "FP16S" : (deck.ddf_storage == DDF_Storage::FP16C ? "FP16C" : "FP32"))
        << "\n";
    out << "thermal_enabled = " << (deck.thermal_enabled ? "true" : "false") << "\n";
    out << "thermal_lattice = "
        << (deck.thermal_lattice == Temperature_Lattice::Q27 ? "D3Q27"
            : (deck.thermal_lattice == Temperature_Lattice::Q19 ? "D3Q19" : "D3Q7"))
        << "\n\n";

    out << "[time]\n";
    out << "steps = " << deck.resolved_steps << "\n\n";

    out << "[physics]\n";
    out << "nu_lbm = " << deck.resolved_nu_lbm << "\n";
    out << "alpha_lbm = " << deck.resolved_alpha_lbm << "\n";
    out << "sgs_enabled = " << (deck.sgs.enabled ? "true" : "false") << "\n";
    out << "sgs_model = " << (deck.sgs.model == Subgrid_Model::WALE ? "wale"
        : (deck.sgs.model == Subgrid_Model::Vreman ? "vreman" : "smagorinsky")) << "\n";
    out << "wall_model_enabled = " << (deck.wall_model.enabled ? "true" : "false") << "\n";
    out << "surface_ibm_enabled = " << (deck.surface_ibm.enabled ? "true" : "false") << "\n";
    out << "curved_wall_enabled = " << (deck.curved_wall.enabled ? "true" : "false") << "\n";
    out << "curved_wall_pressure_integration = "
        << pressure_integration_name(deck.curved_wall.pressure_integration) << "\n";
    out << "curved_wall_confined_bounce_back = " << (deck.curved_wall.confined_bounce_back ? "true" : "false") << "\n";
    out << "curved_wall_friction_length_m = " << deck.curved_wall.friction_length_m << "\n";
    out << "curved_wall_transition_re = " << deck.curved_wall.transition_re << "\n\n";

    out << "[boundaries]\n";
    for (int i = 0; i < 6; ++i) {
        out << face_name(static_cast<FaceId>(i)) << " = " << boundary_type_name(deck.faces[i].type) << "\n";
    }
    out << "geometries = " << deck.geometries.size() << "\n";
    out << "nesting_enabled = " << (deck.nesting_enabled ? "true" : "false") << "\n";
    out << "particles_enabled = " << (deck.particles.enabled ? "true" : "false") << "\n";
    out << "acoustics_enabled = " << (deck.acoustics.enabled ? "true" : "false") << "\n";
    out << "acoustics_near_field_enabled = " << (deck.acoustics.near_field.enabled ? "true" : "false") << "\n";
    out << "acoustics_fwh_enabled = " << (deck.acoustics.fwh.enabled ? "true" : "false") << "\n";
    out << "probes = " << deck.probes.size() << "\n";
    return out.str();
}

bool write_coollbm_deck_dump(const CoolLBMDeck& deck,
                             const std::filesystem::path& path,
                             std::string& error) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        error = "could not open dump file '" + path.string() + "'";
        return false;
    }
    out << format_coollbm_deck_dump(deck);
    return out.good();
}

} // namespace coollbm::generic
