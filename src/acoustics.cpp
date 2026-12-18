#include "acoustics.hpp"

#include "coollbm_mpi.hpp"
#include "core/core.hpp"
#include "core/mesh.hpp"
#include "gpu/gpu.hpp"
#include "sliding_lrf.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace coollbm::acoustics {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Host-side temporary stencil before deduplicating into compact support_cells[] indices.
struct HostRawStencil {
    coollbm::core::ulong cells[8] = {};
    float weights[8] = {};
    coollbm::core::uint count = 0u;
};

// Must match exact layout in src/device/acoustics_kernels.cu.
struct DeviceAcousticStencilDesc {
    coollbm::core::uint cells[8] = {};
    float weights[8] = {};
    coollbm::core::uint count = 0u;
    coollbm::core::uint pad = 0u;
};
static_assert(sizeof(DeviceAcousticStencilDesc) == 72u, "DeviceAcousticStencilDesc ABI mismatch");

struct DeviceFwhPanelDesc {
    DeviceAcousticStencilDesc stencil;
    float yx = 0.0f, yy = 0.0f, yz = 0.0f;
    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
    float area = 0.0f;
    coollbm::core::uint surface_type = 0u;
    coollbm::core::uint pad0 = 0u, pad1 = 0u;
};
static_assert(sizeof(DeviceFwhPanelDesc) == 112u, "DeviceFwhPanelDesc ABI mismatch");

struct HostFwhPairCoeff {
    coollbm::core::uint panel_idx = 0u;
    float alpha = 0.0f;
    float c_dQ = 0.0f;
    float c_Q = 0.0f;
    float c_dLx = 0.0f;
    float c_dLy = 0.0f;
    float c_dLz = 0.0f;
    float c_Lx = 0.0f;
    float c_Ly = 0.0f;
    float c_Lz = 0.0f;
};

struct DeviceFwhBinGroup {
    coollbm::core::uint obs_idx = 0u;
    coollbm::core::uint bin_offset = 0u;
    coollbm::core::uint pair_begin = 0u;
    coollbm::core::uint pair_count = 0u;
};
static_assert(sizeof(DeviceFwhBinGroup) == 16u, "DeviceFwhBinGroup ABI mismatch");

struct DeviceFwhMotionStep {
    float r00 = 1.0f, r01 = 0.0f, r02 = 0.0f, pad0 = 0.0f;
    float r10 = 0.0f, r11 = 1.0f, r12 = 0.0f, pad1 = 0.0f;
    float r20 = 0.0f, r21 = 0.0f, r22 = 1.0f, pad2 = 0.0f;
    float ox = 0.0f, oy = 0.0f, oz = 0.0f, pad3 = 0.0f;
    float ax = 0.0f, ay = 0.0f, az = 0.0f, pad4 = 0.0f;
    double tau_emit = 0.0;
    double pad5 = 0.0;
};
static_assert(sizeof(DeviceFwhMotionStep) == 96u, "DeviceFwhMotionStep ABI mismatch");

void resolve_fwh_axis_and_omega(const FwhConfig& fw,
                                std::array<double, 3>& unit_axis,
                                double& omega_target) noexcept {
    const double ang_mag = std::sqrt(
        fw.angular_velocity[0] * fw.angular_velocity[0] +
        fw.angular_velocity[1] * fw.angular_velocity[1] +
        fw.angular_velocity[2] * fw.angular_velocity[2]);
    const double ax_mag = std::sqrt(
        fw.rotation_axis[0] * fw.rotation_axis[0] +
        fw.rotation_axis[1] * fw.rotation_axis[1] +
        fw.rotation_axis[2] * fw.rotation_axis[2]);
    if (std::abs(fw.rpm) > 0.0) {
        unit_axis = (ax_mag > 1.0e-12)
            ? std::array<double, 3>{fw.rotation_axis[0] / ax_mag, fw.rotation_axis[1] / ax_mag, fw.rotation_axis[2] / ax_mag}
            : std::array<double, 3>{0.0, 0.0, 1.0};
        omega_target = fw.rpm * (2.0 * kPi / 60.0);
    } else if (ang_mag > 1.0e-12) {
        unit_axis = {fw.angular_velocity[0] / ang_mag, fw.angular_velocity[1] / ang_mag, fw.angular_velocity[2] / ang_mag};
        omega_target = ang_mag;
    } else {
        unit_axis = (ax_mag > 1.0e-12)
            ? std::array<double, 3>{fw.rotation_axis[0] / ax_mag, fw.rotation_axis[1] / ax_mag, fw.rotation_axis[2] / ax_mag}
            : std::array<double, 3>{0.0, 0.0, 1.0};
        omega_target = 0.0;
    }
}

DeviceFwhMotionStep evaluate_fwh_motion_at_time(const FwhConfig& fw,
                                                const double t_phys) noexcept {
    std::array<double, 3> axis = {0.0, 0.0, 1.0};
    double omega0 = 0.0;
    resolve_fwh_axis_and_omega(fw, axis, omega0);

    double theta = fw.initial_angle_deg * (kPi / 180.0);
    double omega = omega0;
    double alpha = 0.0;

    if (fw.use_quintic_ramp) {
        coollbm::SlidingLrfSpec spec;
        spec.enabled = true;
        spec.center_si = fw.rotation_center;
        spec.axis = axis;
        spec.omega_rad_s = omega0;
        spec.initial_angle_rad = theta;
        spec.ramp_duration_s = fw.ramp_duration;
        const auto ks = coollbm::evaluate_sliding_lrf_kinematics(spec, t_phys);
        theta = ks.theta_rad;
        omega = ks.omega_rad_s;
        alpha = ks.alpha_rad_s2;
    } else {
        const double tr = fw.ramp_duration;
        if (tr <= 0.0 || t_phys >= tr) {
            theta += omega0 * (t_phys - 0.5 * tr);
            omega = omega0;
            alpha = 0.0;
        } else if (t_phys > 0.0) {
            const double phi = kPi * t_phys / tr;
            omega = 0.5 * omega0 * (1.0 - std::cos(phi));
            alpha = 0.5 * omega0 * (kPi / tr) * std::sin(phi);
            theta += 0.5 * omega0 * (t_phys - (tr / kPi) * std::sin(phi));
        } else {
            omega = 0.0;
            alpha = 0.0;
        }
    }

    const auto R = coollbm::sliding_lrf_rotation_matrix(axis, theta);
    DeviceFwhMotionStep ms;
    ms.r00 = static_cast<float>(R[0]); ms.r01 = static_cast<float>(R[1]); ms.r02 = static_cast<float>(R[2]);
    ms.r10 = static_cast<float>(R[3]); ms.r11 = static_cast<float>(R[4]); ms.r12 = static_cast<float>(R[5]);
    ms.r20 = static_cast<float>(R[6]); ms.r21 = static_cast<float>(R[7]); ms.r22 = static_cast<float>(R[8]);
    ms.ox = static_cast<float>(omega * axis[0]);
    ms.oy = static_cast<float>(omega * axis[1]);
    ms.oz = static_cast<float>(omega * axis[2]);
    ms.ax = static_cast<float>(alpha * axis[0]);
    ms.ay = static_cast<float>(alpha * axis[1]);
    ms.az = static_cast<float>(alpha * axis[2]);
    ms.tau_emit = t_phys;
    return ms;
}

bool point_inside_lrf_cylinder(const coollbm::SlidingLrfSpec& lrf,
                               const std::array<double, 3>& pt) noexcept {
    if (!lrf.enabled || !(lrf.cylinder_radius_si > 0.0)) return false;
    const double dx = pt[0] - lrf.center_si[0];
    const double dy = pt[1] - lrf.center_si[1];
    const double dz = pt[2] - lrf.center_si[2];
    const double s = dx * lrf.axis[0] + dy * lrf.axis[1] + dz * lrf.axis[2];
    if (lrf.has_axial_bounds && (s < lrf.cylinder_s_min_si || s > lrf.cylinder_s_max_si)) {
        return false;
    }
    const double rx = dx - s * lrf.axis[0];
    const double ry = dy - s * lrf.axis[1];
    const double rz = dz - s * lrf.axis[2];
    return (rx * rx + ry * ry + rz * rz) <= (lrf.cylinder_radius_si * lrf.cylinder_radius_si);
}

struct HostFwhPanel {
    std::array<double, 3> centroid = {0.0, 0.0, 0.0};
    std::array<double, 3> normal = {0.0, 0.0, 1.0};
    double area = 0.0;
};

struct Float2 {
    float x = 0.0f;
    float y = 0.0f;
};
static_assert(sizeof(Float2) == 8u, "Float2 ABI mismatch");

struct Float4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};
static_assert(sizeof(Float4) == 16u, "Float4 ABI mismatch");

std::array<double, 3> rotate_zyx_deg(const std::array<double, 3>& p, const std::array<double, 3>& deg) {
    const double rx = deg[0] * (kPi / 180.0);
    const double ry = deg[1] * (kPi / 180.0);
    const double rz = deg[2] * (kPi / 180.0);
    const double cx = std::cos(rx), sx = std::sin(rx);
    const double cy = std::cos(ry), sy = std::sin(ry);
    const double cz = std::cos(rz), sz = std::sin(rz);
    // Roll X -> Pitch Y -> Yaw Z
    const double x1 = p[0];
    const double y1 = cx * p[1] - sx * p[2];
    const double z1 = sx * p[1] + cx * p[2];
    const double x2 = cy * x1 + sy * z1;
    const double y2 = y1;
    const double z2 = -sy * x1 + cy * z1;
    return {
        cz * x2 - sz * y2,
        sz * x2 + cz * y2,
        z2
    };
}

std::string sanitize_filename(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? std::string("group") : out;
}

bool build_fwh_panels(const FwhConfig& fwh,
                      const double dx_ref,
                      const std::filesystem::path& case_dir,
                      std::vector<HostFwhPanel>& out_panels,
                      std::string& error) {
    out_panels.clear();
    const double ds = std::max(0.25, fwh.panel_spacing_lu) * std::max(1.0e-12, dx_ref);

    if (fwh.surface_kind == FwhSurfaceKind::Box) {
        const auto& lo = fwh.min_corner;
        const auto& hi = fwh.max_corner;
        const double Lx = hi[0] - lo[0];
        const double Ly = hi[1] - lo[1];
        const double Lz = hi[2] - lo[2];
        const std::uint32_t nx = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(std::llround(Lx / ds)));
        const std::uint32_t ny = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(std::llround(Ly / ds)));
        const std::uint32_t nz = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(std::llround(Lz / ds)));
        const double dxp = Lx / static_cast<double>(nx);
        const double dyp = Ly / static_cast<double>(ny);
        const double dzp = Lz / static_cast<double>(nz);

        // West (-x) and East (+x)
        if ((fwh.open_face_mask & FWH_OPEN_WEST) == 0u) {
            for (std::uint32_t k = 0u; k < nz; ++k) {
                for (std::uint32_t j = 0u; j < ny; ++j) {
                    out_panels.push_back({{lo[0], lo[1] + (j + 0.5) * dyp, lo[2] + (k + 0.5) * dzp},
                                          {-1.0, 0.0, 0.0}, dyp * dzp});
                }
            }
        }
        if ((fwh.open_face_mask & FWH_OPEN_EAST) == 0u) {
            for (std::uint32_t k = 0u; k < nz; ++k) {
                for (std::uint32_t j = 0u; j < ny; ++j) {
                    out_panels.push_back({{hi[0], lo[1] + (j + 0.5) * dyp, lo[2] + (k + 0.5) * dzp},
                                          {1.0, 0.0, 0.0}, dyp * dzp});
                }
            }
        }
        // South (-y) and North (+y)
        if ((fwh.open_face_mask & FWH_OPEN_SOUTH) == 0u) {
            for (std::uint32_t k = 0u; k < nz; ++k) {
                for (std::uint32_t i = 0u; i < nx; ++i) {
                    out_panels.push_back({{lo[0] + (i + 0.5) * dxp, lo[1], lo[2] + (k + 0.5) * dzp},
                                          {0.0, -1.0, 0.0}, dxp * dzp});
                }
            }
        }
        if ((fwh.open_face_mask & FWH_OPEN_NORTH) == 0u) {
            for (std::uint32_t k = 0u; k < nz; ++k) {
                for (std::uint32_t i = 0u; i < nx; ++i) {
                    out_panels.push_back({{lo[0] + (i + 0.5) * dxp, hi[1], lo[2] + (k + 0.5) * dzp},
                                          {0.0, 1.0, 0.0}, dxp * dzp});
                }
            }
        }
        // Bottom (-z) and Top (+z)
        if ((fwh.open_face_mask & FWH_OPEN_BOTTOM) == 0u) {
            for (std::uint32_t j = 0u; j < ny; ++j) {
                for (std::uint32_t i = 0u; i < nx; ++i) {
                    out_panels.push_back({{lo[0] + (i + 0.5) * dxp, lo[1] + (j + 0.5) * dyp, lo[2]},
                                          {0.0, 0.0, -1.0}, dxp * dyp});
                }
            }
        }
        if ((fwh.open_face_mask & FWH_OPEN_TOP) == 0u) {
            for (std::uint32_t j = 0u; j < ny; ++j) {
                for (std::uint32_t i = 0u; i < nx; ++i) {
                    out_panels.push_back({{lo[0] + (i + 0.5) * dxp, lo[1] + (j + 0.5) * dyp, hi[2]},
                                          {0.0, 0.0, 1.0}, dxp * dyp});
                }
            }
        }
        return !out_panels.empty();
    }

    if (fwh.surface_kind == FwhSurfaceKind::Sphere) {
        // Equal-area spherical quadrature in u = cos(theta) in [-1, 1] and phi in [0, 2*pi).
        const double R = fwh.radius;
        const std::uint32_t n_phi = std::max<std::uint32_t>(
            12u,
            std::max<std::uint32_t>(fwh.tessellation,
                                    static_cast<std::uint32_t>(std::llround(2.0 * kPi * R / ds))));
        const std::uint32_t n_u = std::max<std::uint32_t>(8u, n_phi / 2u);
        const double panel_area = (4.0 * kPi * R * R) / static_cast<double>(n_u * n_phi);
        const double dphi = 2.0 * kPi / static_cast<double>(n_phi);
        const double du = 2.0 / static_cast<double>(n_u);
        out_panels.reserve(static_cast<std::size_t>(n_u) * static_cast<std::size_t>(n_phi));
        for (std::uint32_t iu = 0u; iu < n_u; ++iu) {
            const double cos_t = -1.0 + (static_cast<double>(iu) + 0.5) * du;
            const double sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
            for (std::uint32_t ip = 0u; ip < n_phi; ++ip) {
                const double phi = (static_cast<double>(ip) + 0.5) * dphi;
                const double nx = sin_t * std::cos(phi);
                const double ny = sin_t * std::sin(phi);
                const double nz = cos_t;
                out_panels.push_back({
                    {fwh.center[0] + R * nx, fwh.center[1] + R * ny, fwh.center[2] + R * nz},
                    {nx, ny, nz},
                    panel_area
                });
            }
        }
        return !out_panels.empty();
    }

    if (fwh.surface_kind == FwhSurfaceKind::Cylinder) {
        const double R = fwh.radius;
        const double H = fwh.height;
        const std::uint32_t n_phi = std::max<std::uint32_t>(
            12u,
            std::max<std::uint32_t>(fwh.tessellation,
                                    static_cast<std::uint32_t>(std::llround(2.0 * kPi * R / ds))));
        const std::uint32_t n_h = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(std::llround(H / ds)));
        const double dphi = 2.0 * kPi / static_cast<double>(n_phi);
        const double dh = H / static_cast<double>(n_h);
        const double side_area = R * dphi * dh;

        auto to_world = [&](const double u_rad, const double v_rad, const double w_ax) -> std::array<double, 3> {
            if (fwh.axis == 'x') return {fwh.center[0] + w_ax, fwh.center[1] + u_rad, fwh.center[2] + v_rad};
            if (fwh.axis == 'y') return {fwh.center[0] + v_rad, fwh.center[1] + w_ax, fwh.center[2] + u_rad};
            return {fwh.center[0] + u_rad, fwh.center[1] + v_rad, fwh.center[2] + w_ax};
        };
        auto norm_world = [&](const double u_rad, const double v_rad, const double w_ax) -> std::array<double, 3> {
            if (fwh.axis == 'x') return {w_ax, u_rad, v_rad};
            if (fwh.axis == 'y') return {v_rad, w_ax, u_rad};
            return {u_rad, v_rad, w_ax};
        };

        for (std::uint32_t ih = 0u; ih < n_h; ++ih) {
            const double w = -0.5 * H + (static_cast<double>(ih) + 0.5) * dh;
            for (std::uint32_t ip = 0u; ip < n_phi; ++ip) {
                const double phi = (static_cast<double>(ip) + 0.5) * dphi;
                const double cp = std::cos(phi), sp = std::sin(phi);
                out_panels.push_back({to_world(R * cp, R * sp, w), norm_world(cp, sp, 0.0), side_area});
            }
        }
        if (fwh.include_caps) {
            const std::uint32_t n_r = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(std::llround(R / ds)));
            const double dr = R / static_cast<double>(n_r);
            for (int side = -1; side <= 1; side += 2) {
                const double w = 0.5 * H * static_cast<double>(side);
                const auto nvec = norm_world(0.0, 0.0, static_cast<double>(side));
                for (std::uint32_t ir = 0u; ir < n_r; ++ir) {
                    const double r0 = static_cast<double>(ir) * dr;
                    const double r1 = static_cast<double>(ir + 1u) * dr;
                    const double rm = 0.5 * (r0 + r1);
                    const double cap_area = 0.5 * (r1 * r1 - r0 * r0) * dphi;
                    for (std::uint32_t ip = 0u; ip < n_phi; ++ip) {
                        const double phi = (static_cast<double>(ip) + 0.5) * dphi;
                        out_panels.push_back({to_world(rm * std::cos(phi), rm * std::sin(phi), w), nvec, cap_area});
                    }
                }
            }
        }
        return !out_panels.empty();
    }

    // STL surface
    std::filesystem::path stl_path(fwh.stl_file);
    if (stl_path.is_relative() && !case_dir.empty()) {
        stl_path = case_dir / stl_path;
    }
    if (!std::filesystem::exists(stl_path)) {
        error = "FWH STL surface file not found: " + stl_path.string();
        return false;
    }
    std::unique_ptr<::Mesh> mesh(coollbm::core::stl_detail::parse_binary_stl(
        stl_path.string(),
        false,
        coollbm::core::float3(1.0f),
        coollbm::core::float3(0.0f),
        coollbm::core::float3x3(1.0f),
        -static_cast<float>(fwh.scale)));
    if (!mesh || mesh->triangle_number == 0u) {
        error = "Failed to load binary STL FWH surface: " + stl_path.string();
        return false;
    }
    out_panels.reserve(mesh->triangle_number);
    for (coollbm::core::uint ti = 0u; ti < mesh->triangle_number; ++ti) {
        auto xform = [&](const coollbm::core::float3& v) {
            std::array<double, 3> p = {v.x, v.y, v.z};
            p = rotate_zyx_deg(p, fwh.rotate_deg);
            return std::array<double, 3>{p[0] + fwh.translate[0], p[1] + fwh.translate[1], p[2] + fwh.translate[2]};
        };
        const auto a = xform(mesh->p0[ti]);
        const auto b = xform(mesh->p1[ti]);
        const auto c = xform(mesh->p2[ti]);
        const std::array<double, 3> e1 = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const std::array<double, 3> e2 = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const std::array<double, 3> cr = {
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0]
        };
        const double mag = std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
        if (mag <= 1.0e-15) continue;
        HostFwhPanel pan;
        pan.centroid = {(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0};
        pan.normal = {cr[0] / mag, cr[1] / mag, cr[2] / mag};
        pan.area = 0.5 * mag;
        out_panels.push_back(pan);
    }
    if (out_panels.empty()) {
        error = "FWH STL surface produced zero valid triangles: " + stl_path.string();
        return false;
    }
    return true;
}

bool is_interior_local_coord(const coollbm::solver::Subdomain& sub,
                             const coollbm::solver::Decomposition& grid,
                             const int lx, const int ly, const int lz) {
    const int min_x = grid.split(0u) > 1u ? 1 : 0;
    const int max_x = static_cast<int>(sub.extent(0u)) - (grid.split(0u) > 1u ? 2 : 1);
    const int min_y = grid.split(1u) > 1u ? 1 : 0;
    const int max_y = static_cast<int>(sub.extent(1u)) - (grid.split(1u) > 1u ? 2 : 1);
    const int min_z = grid.split(2u) > 1u ? 1 : 0;
    const int max_z = static_cast<int>(sub.extent(2u)) - (grid.split(2u) > 1u ? 2 : 1);
    return lx >= min_x && lx <= max_x && ly >= min_y && ly <= max_y && lz >= min_z && lz <= max_z;
}

bool build_subdomain_stencil(const coollbm::solver::Subdomain& sub,
                             const coollbm::solver::Decomposition& grid,
                             const double gx, const double gy, const double gz,
                             const bool trilinear,
                             HostRawStencil& out_stencil) {
    out_stencil = HostRawStencil{};
    const auto& pl = sub.placement();
    const double lx = gx - static_cast<double>(pl.origin[0]);
    const double ly = gy - static_cast<double>(pl.origin[1]);
    const double lz = gz - static_cast<double>(pl.origin[2]);
    const int ix_near = static_cast<int>(std::llround(lx));
    const int iy_near = static_cast<int>(std::llround(ly));
    const int iz_near = static_cast<int>(std::llround(lz));
    if (!is_interior_local_coord(sub, grid, ix_near, iy_near, iz_near)) {
        return false;
    }

    const auto& flags_buf = sub.fields().flags;
    const coollbm::core::uint ex = sub.extent(0u);
    const coollbm::core::uint ey = sub.extent(1u);
    auto cell_index = [&](int x, int y, int z) -> coollbm::core::ulong {
        return static_cast<coollbm::core::ulong>(x) +
               (static_cast<coollbm::core::ulong>(y) +
                static_cast<coollbm::core::ulong>(z) * static_cast<coollbm::core::ulong>(ey)) *
                   static_cast<coollbm::core::ulong>(ex);
    };
    auto is_fluid = [&](int x, int y, int z) -> bool {
        if (!is_interior_local_coord(sub, grid, x, y, z)) return false;
        const coollbm::core::uchar fl = flags_buf[cell_index(x, y, z)];
        return (fl & CELL_BOUNDARY_MASK) != CELL_SOLID && (fl & CELL_MASKED) == 0u;
    };

    if (!trilinear) {
        if (!is_fluid(ix_near, iy_near, iz_near)) return false;
        out_stencil.cells[0] = cell_index(ix_near, iy_near, iz_near);
        out_stencil.weights[0] = 1.0f;
        out_stencil.count = 1u;
        return true;
    }

    const int x0 = static_cast<int>(std::floor(lx));
    const int y0 = static_cast<int>(std::floor(ly));
    const int z0 = static_cast<int>(std::floor(lz));
    const double fx = std::clamp(lx - static_cast<double>(x0), 0.0, 1.0);
    const double fy = std::clamp(ly - static_cast<double>(y0), 0.0, 1.0);
    const double fz = std::clamp(lz - static_cast<double>(z0), 0.0, 1.0);

    double wsum = 0.0;
    coollbm::core::uint cnt = 0u;
    for (int dz = 0; dz <= 1; ++dz) {
        const double wz = dz ? fz : (1.0 - fz);
        for (int dy = 0; dy <= 1; ++dy) {
            const double wy = dy ? fy : (1.0 - fy);
            for (int dx = 0; dx <= 1; ++dx) {
                const double wx = dx ? fx : (1.0 - fx);
                const double w = wx * wy * wz;
                if (w <= 1.0e-7) continue;
                const int cx = x0 + dx;
                const int cy = y0 + dy;
                const int cz = z0 + dz;
                if (!is_fluid(cx, cy, cz)) continue;
                out_stencil.cells[cnt] = cell_index(cx, cy, cz);
                out_stencil.weights[cnt] = static_cast<float>(w);
                wsum += w;
                ++cnt;
            }
        }
    }
    if (cnt == 0u || !(wsum > 0.0)) {
        if (!is_fluid(ix_near, iy_near, iz_near)) return false;
        out_stencil.cells[0] = cell_index(ix_near, iy_near, iz_near);
        out_stencil.weights[0] = 1.0f;
        out_stencil.count = 1u;
        return true;
    }
    const float inv_w = static_cast<float>(1.0 / wsum);
    for (coollbm::core::uint i = 0u; i < cnt; ++i) {
        out_stencil.weights[i] *= inv_w;
    }
    out_stencil.count = cnt;
    return true;
}

bool write_fwh_surface_vtk(const std::filesystem::path& path,
                           const std::vector<HostFwhPanel>& panels) {
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) return false;
    out << "# vtk DataFile Version 3.0\n";
    out << "CoolLBM FWH Acoustic Integration Surface\n";
    out << "ASCII\n";
    out << "DATASET POLYDATA\n";
    out << "POINTS " << panels.size() << " float\n";
    out << std::setprecision(7);
    for (const auto& p : panels) {
        out << p.centroid[0] << ' ' << p.centroid[1] << ' ' << p.centroid[2] << '\n';
    }
    out << "VERTICES " << panels.size() << ' ' << (panels.size() * 2u) << '\n';
    for (std::size_t i = 0u; i < panels.size(); ++i) {
        out << "1 " << i << '\n';
    }
    out << "POINT_DATA " << panels.size() << '\n';
    out << "SCALARS panel_area float 1\nLOOKUP_TABLE default\n";
    for (const auto& p : panels) out << p.area << '\n';
    out << "NORMALS normals float\n";
    for (const auto& p : panels) {
        out << p.normal[0] << ' ' << p.normal[1] << ' ' << p.normal[2] << '\n';
    }
    return out.good();
}

bool write_acoustics_field_vtk(const std::filesystem::path& path,
                               const std::uint32_t nx, const std::uint32_t ny, const std::uint32_t nz,
                               const std::array<double, 3>& origin,
                               const double spacing,
                               const std::vector<float>& p_fluct,
                               const std::vector<float>& p_mean,
                               const std::vector<float>& p_rms,
                               const std::vector<float>& oaspl_db) {
    std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
    std::ostringstream hdr;
    hdr << "# vtk DataFile Version 3.0\n";
    hdr << "CoolLBM Near-Field Direct Acoustic Field\n";
    hdr << "BINARY\n";
    hdr << "DATASET STRUCTURED_POINTS\n";
    hdr << "DIMENSIONS " << nx << ' ' << ny << ' ' << nz << '\n';
    hdr << std::setprecision(10);
    hdr << "ORIGIN " << origin[0] << ' ' << origin[1] << ' ' << origin[2] << '\n';
    hdr << "SPACING " << spacing << ' ' << spacing << ' ' << spacing << '\n';
    hdr << "POINT_DATA " << n << '\n';
    const std::string hdr_str = hdr.str();
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));

    auto write_be_scalar = [&](const char* name, const std::vector<float>& data) {
        std::string sh = std::string("SCALARS ") + name + " float 1\nLOOKUP_TABLE default\n";
        out.write(sh.data(), static_cast<std::streamsize>(sh.size()));
        std::vector<std::uint32_t> be(n);
        for (std::size_t i = 0u; i < n; ++i) {
            std::uint32_t bits = 0u;
            std::memcpy(&bits, &data[i], sizeof(bits));
            be[i] = ((bits & 0x000000FFu) << 24u) |
                    ((bits & 0x0000FF00u) << 8u) |
                    ((bits & 0x00FF0000u) >> 8u) |
                    ((bits & 0xFF000000u) >> 24u);
        }
        out.write(reinterpret_cast<const char*>(be.data()), static_cast<std::streamsize>(n * sizeof(std::uint32_t)));
        const char nl = '\n';
        out.write(&nl, 1);
    };
    write_be_scalar("p_fluct", p_fluct);
    write_be_scalar("p_mean", p_mean);
    write_be_scalar("p_rms", p_rms);
    write_be_scalar("OASPL_dB", oaspl_db);
    return out.good();
}

} // namespace

class AcousticsRuntime::Impl {
public:
    struct SubdomainState {
        std::size_t level_idx = 0u;
        coollbm::core::uint local_idx = 0u;
        coollbm::solver::Subdomain* sub = nullptr;

        // Deduplicated sorted support-cell DDF ring cache shared by mics & FWH panels
        std::uint32_t support_count = 0u;
        gpu::MirroredBuffer<coollbm::core::ulong> support_cells;
        gpu::Buffer<Float4> support_urho_ring;
        gpu::Buffer<float> support_p_ring;
        gpu::Launch support_eval_kernel;
        coollbm::core::uint support_slot_bslot = 0u;
        coollbm::core::uint support_slot_t = 0u;

        // Batched fused mic + FWH sampling kernel (invoked once per sample_batch_cap_ steps)
        bool has_sample_batch = false;
        gpu::Launch sample_batch_kernel;
        coollbm::core::uint sample_batch_slot_len = 0u;
        coollbm::core::uint sample_batch_slot_mic_h = 0u;
        coollbm::core::uint sample_batch_slot_fwh_r = 0u;

        // Near-field microphones owned by this subdomain (static or co-rotating LRF)
        std::vector<std::uint32_t> mic_global_indices;
        gpu::MirroredBuffer<DeviceAcousticStencilDesc> mic_stencils;
        gpu::MirroredBuffer<Float4> mic_history;
        gpu::MirroredBuffer<double> mic_stats;

        // Dynamic stationary lab-frame microphones inside a Sliding-Mesh LRF level
        std::vector<std::uint32_t> lab_lrf_mic_global_indices;
        gpu::MirroredBuffer<Float4> lab_lrf_mic_positions;
        gpu::MirroredBuffer<Float4> lab_lrf_mic_history;
        gpu::Launch lab_lrf_mic_kernel;
        coollbm::core::uint lab_lrf_slot_h = 0u;
        coollbm::core::uint lab_lrf_slot_t = 0u;
        coollbm::core::uint lab_lrf_slot_r00 = 0u;
        coollbm::core::uint lab_lrf_slot_omx = 0u;

        // Near-field direct acoustic field (Level 0 subdomains)
        bool has_field = false;
        bool field_roi_mode = false;
        coollbm::core::uint roi_x0 = 0u, roi_y0 = 0u, roi_z0 = 0u;
        coollbm::core::uint roi_nx = 0u, roi_ny = 0u, roi_nz = 0u;
        gpu::MirroredBuffer<Float2> field_p_stats;
        gpu::MirroredBuffer<float> field_p_last;
        gpu::Launch field_kernel;
        coollbm::core::uint field_slot_t = 0u;
        coollbm::core::uint field_slot_inv_n = 0u;

        // Far-field FWH panels owned by this subdomain
        std::uint32_t fwh_panel_count = 0u;
        bool fwh_use_grouped = false;
        bool fwh_use_rotating = false;
        bool fwh_use_rotating_lrf = false;
        bool fwh_use_moving_inertial = false;
        gpu::MirroredBuffer<DeviceFwhPanelDesc> fwh_panels;
        gpu::Buffer<Float4> fwh_ql_ring; // kFwhRingCap * panel_count (GPU-only)
        gpu::Buffer<coollbm::core::uchar> fwh_valid_ring; // kFwhRingCap * panel_count (moving inertial only)
        gpu::MirroredBuffer<coollbm::core::uint> fwh_pair_panel_idx;
        gpu::MirroredBuffer<Float4> fwh_pair_c0;
        gpu::MirroredBuffer<Float4> fwh_pair_c1;
        gpu::MirroredBuffer<float> fwh_pair_c2;
        gpu::MirroredBuffer<DeviceFwhBinGroup> fwh_bin_groups;
        gpu::MirroredBuffer<Float4> fwh_observers;
        gpu::MirroredBuffer<double> fwh_obs_t0;
        gpu::MirroredBuffer<double> fwh_obs_pT; // obs_count * obs_bins
        gpu::MirroredBuffer<double> fwh_obs_pL; // obs_count * obs_bins
        gpu::Launch fwh_sample_lrf_batch_kernel;
        coollbm::core::uint fwh_lrf_slot_len = 0u;
        coollbm::core::uint fwh_lrf_slot_rstart = 0u;
        coollbm::core::uint fwh_lrf_slot_first_tau = 0u;
        gpu::Launch fwh_sample_moving_kernel;
        coollbm::core::uint fwh_mov_slot_rslot = 0u;
        coollbm::core::uint fwh_mov_slot_t = 0u;
        coollbm::core::uint fwh_mov_slot_r00 = 0u;
        coollbm::core::uint fwh_mov_slot_omx = 0u;
        gpu::Launch fwh_integrate_kernel;
        coollbm::core::uint fwh_int_slot_prev = 0u;
        coollbm::core::uint fwh_int_slot_mid = 0u;
        coollbm::core::uint fwh_int_slot_next = 0u;
        coollbm::core::uint fwh_int_slot_tau = 0u;
        coollbm::core::uint fwh_batch_slot_first_mid = 0u;
        coollbm::core::uint fwh_batch_slot_len = 0u;
        coollbm::core::uint fwh_batch_slot_first_emit = 0u;
        coollbm::core::uint fwh_rot_slot_has_prev = 0u;
        coollbm::core::uint fwh_rot_slot_first_tau = 0u;
    };

    Impl(std::vector<LevelBinding> levels,
         Config config,
         ScalingInfo scaling,
         const std::uint64_t total_coarse_steps,
         std::filesystem::path case_dir,
         std::filesystem::path output_dir,
         std::string output_prefix)
        : levels_(std::move(levels)),
          config_(std::move(config)),
          scaling_(scaling),
          total_steps_(total_coarse_steps),
          case_dir_(std::move(case_dir)),
          output_dir_(std::move(output_dir)),
          output_prefix_(std::move(output_prefix)) {}

    bool initialize(std::string& error) {
        if (!config_.any_active() || levels_.empty()) return true;
        if (!validate_config(config_, scaling_.si_mode, error)) return false;

        // Resolve physical speed of sound c0 (either user override or exact LBM c_s * dx / dt).
        c0_eff_ = (config_.speed_of_sound > 0.0)
            ? config_.speed_of_sound
            : (scaling_.c0_lbm * scaling_.u_scale);
        if (!(c0_eff_ > 0.0) || !std::isfinite(c0_eff_)) {
            error = "Resolved acoustic speed of sound is invalid.";
            return false;
        }
        p0_lbm_eff_ = (config_.ambient_pressure > 0.0 && scaling_.p_scale > 0.0)
            ? (config_.ambient_pressure / scaling_.p_scale)
            : scaling_.p0_lbm;

        const double M2 = (config_.freestream_velocity[0] * config_.freestream_velocity[0] +
                           config_.freestream_velocity[1] * config_.freestream_velocity[1] +
                           config_.freestream_velocity[2] * config_.freestream_velocity[2]) /
                          (c0_eff_ * c0_eff_);
        use_convective_ = config_.fwh.convective && (M2 > 1.0e-10);
        if (use_convective_ && M2 >= 0.98) {
            error = "Convective FWH requires subsonic freestream Mach number |M_inf| < 0.99.";
            return false;
        }

        dt_emit_ = static_cast<double>(std::max<std::uint64_t>(1u, config_.sample_stride)) * scaling_.dt_coarse;
        const std::uint64_t active_steps = (total_steps_ >= config_.start_step)
            ? (total_steps_ - config_.start_step + 1u)
            : 1u;
        const std::uint64_t max_emit_samples =
            (active_steps + std::max<std::uint64_t>(1u, config_.sample_stride) - 1u) /
            std::max<std::uint64_t>(1u, config_.sample_stride) + 2u;

        // Create SubdomainState for every local subdomain on every level.
        for (std::size_t li = 0u; li < levels_.size(); ++li) {
            auto* solver = levels_[li].solver;
            if (!solver) continue;
            for (coollbm::core::uint d = 0u; d < solver->local_count(); ++d) {
                SubdomainState st;
                st.level_idx = li;
                st.local_idx = d;
                st.sub = &solver->local(d);
                // Sync device flags (incl. GPU voxelization & nested masking) once at init.
                st.sub->fields().flags.download();
                sub_states_.push_back(std::move(st));
            }
        }

        // Helper: find finest level & local subdomain owning a physical point, respecting inertial vs LRF frame.
        //   want_lrf == false: strictly skip Sliding-Mesh LRF levels (so stationary inertial mics/FWH never mis-bind).
        //   want_lrf == true : search only Sliding-Mesh LRF levels (matching target_level when >= 0).
        auto bind_point_to_level = [&](const std::array<double, 3>& pt_phys,
                                       const bool trilinear,
                                       const bool want_lrf,
                                       const int target_level,
                                       std::size_t& out_sub_idx,
                                       HostRawStencil& out_stencil) -> bool {
            for (std::size_t rev = levels_.size(); rev > 0u; --rev) {
                const std::size_t li = rev - 1u;
                if (target_level >= 0 && static_cast<int>(li) != target_level) continue;
                const auto& lb = levels_[li];
                if (!lb.solver) continue;
                if (lb.lrf.enabled != want_lrf) continue;
                const auto& grid = lb.solver->grid();
                const double gx = (pt_phys[0] - lb.origin_phys[0]) / lb.dx_phys;
                const double gy = (pt_phys[1] - lb.origin_phys[1]) / lb.dx_phys;
                const double gz = (pt_phys[2] - lb.origin_phys[2]) / lb.dx_phys;
                if (gx < -0.5 || gy < -0.5 || gz < -0.5 ||
                    gx > static_cast<double>(grid.size(0u)) - 0.5 ||
                    gy > static_cast<double>(grid.size(1u)) - 0.5 ||
                    gz > static_cast<double>(grid.size(2u)) - 0.5) {
                    continue;
                }
                for (std::size_t si = 0u; si < sub_states_.size(); ++si) {
                    if (sub_states_[si].level_idx != li) continue;
                    if (build_subdomain_stencil(*sub_states_[si].sub, grid, gx, gy, gz, trilinear, out_stencil)) {
                        out_sub_idx = si;
                        return true;
                    }
                }
            }
            return false;
        };

        // 1. Collect Near-Field Direct Microphone raw stencils (+ dynamic Lab-in-LRF microphones)
        std::vector<std::vector<HostRawStencil>> per_sub_mic_raw(sub_states_.size());
        std::vector<std::vector<std::uint32_t>> per_lrf_level_lab_mics(levels_.size());
        if (config_.has_near_field_mics()) {
            expanded_mics_ = expand_receivers(config_.microphones, "mic");
            mic_results_.resize(expanded_mics_.size());
            for (std::size_t i = 0u; i < expanded_mics_.size(); ++i) {
                mic_results_[i].info = expanded_mics_[i];
            }
            mic_chunk_cap_ = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                std::max<std::uint64_t>(64u, max_emit_samples), 4096u));
            for (std::uint32_t mi = 0u; mi < expanded_mics_.size(); ++mi) {
                std::size_t si = 0u;
                HostRawStencil st;
                const auto& m = expanded_mics_[mi];
                if (m.co_rotating) {
                    // Co-rotating blade-mounted sensor: bind statically inside the LRF grid (fallback to inertial).
                    if (bind_point_to_level(m.position, config_.near_field.trilinear_interpolation, true, -1, si, st) ||
                        bind_point_to_level(m.position, config_.near_field.trilinear_interpolation, false, -1, si, st)) {
                        sub_states_[si].mic_global_indices.push_back(mi);
                        per_sub_mic_raw[si].push_back(st);
                    }
                } else {
                    // Stationary lab-frame sensor: prefer finest inertial level; if masked inside an LRF cylinder,
                    // bind dynamically to that LRF level with on-the-fly R^T(theta) / omega x r GPU transform!
                    if (bind_point_to_level(m.position, config_.near_field.trilinear_interpolation, false, -1, si, st)) {
                        sub_states_[si].mic_global_indices.push_back(mi);
                        per_sub_mic_raw[si].push_back(st);
                    } else {
                        for (std::size_t rev = levels_.size(); rev > 0u; --rev) {
                            const std::size_t li = rev - 1u;
                            if (levels_[li].solver && point_inside_lrf_cylinder(levels_[li].lrf, m.position)) {
                                per_lrf_level_lab_mics[li].push_back(mi);
                                has_any_lab_lrf_mics_ = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 2. Setup Near-Field Direct Acoustic Field (Level 0)
        if (config_.has_near_field_volume() && levels_[0].solver) {
            const auto& lb0 = levels_[0];
            const auto& grid0 = lb0.solver->grid();
            const bool use_roi = config_.near_field.roi_enabled;
            field_uses_full_domain_macros_ = !use_roi;

            int gx0 = 0, gy0 = 0, gz0 = 0;
            int gx1 = static_cast<int>(grid0.size(0u)) - 1;
            int gy1 = static_cast<int>(grid0.size(1u)) - 1;
            int gz1 = static_cast<int>(grid0.size(2u)) - 1;
            if (use_roi) {
                gx0 = std::clamp(static_cast<int>(std::floor((config_.near_field.roi_min[0] - lb0.origin_phys[0]) / lb0.dx_phys)),
                                 0, static_cast<int>(grid0.size(0u)) - 1);
                gy0 = std::clamp(static_cast<int>(std::floor((config_.near_field.roi_min[1] - lb0.origin_phys[1]) / lb0.dx_phys)),
                                 0, static_cast<int>(grid0.size(1u)) - 1);
                gz0 = std::clamp(static_cast<int>(std::floor((config_.near_field.roi_min[2] - lb0.origin_phys[2]) / lb0.dx_phys)),
                                 0, static_cast<int>(grid0.size(2u)) - 1);
                gx1 = std::clamp(static_cast<int>(std::ceil((config_.near_field.roi_max[0] - lb0.origin_phys[0]) / lb0.dx_phys)),
                                 gx0, static_cast<int>(grid0.size(0u)) - 1);
                gy1 = std::clamp(static_cast<int>(std::ceil((config_.near_field.roi_max[1] - lb0.origin_phys[1]) / lb0.dx_phys)),
                                 gy0, static_cast<int>(grid0.size(1u)) - 1);
                gz1 = std::clamp(static_cast<int>(std::ceil((config_.near_field.roi_max[2] - lb0.origin_phys[2]) / lb0.dx_phys)),
                                 gz0, static_cast<int>(grid0.size(2u)) - 1);
            }
            field_global_min_ = {static_cast<std::uint32_t>(gx0), static_cast<std::uint32_t>(gy0), static_cast<std::uint32_t>(gz0)};
            field_global_max_ = {static_cast<std::uint32_t>(gx1), static_cast<std::uint32_t>(gy1), static_cast<std::uint32_t>(gz1)};

            for (auto& s : sub_states_) {
                if (s.level_idx != 0u) continue;
                const auto& pl = s.sub->placement();
                const int lx_min = grid0.split(0u) > 1u ? 1 : 0;
                const int lx_max = static_cast<int>(s.sub->extent(0u)) - (grid0.split(0u) > 1u ? 2 : 1);
                const int ly_min = grid0.split(1u) > 1u ? 1 : 0;
                const int ly_max = static_cast<int>(s.sub->extent(1u)) - (grid0.split(1u) > 1u ? 2 : 1);
                const int lz_min = grid0.split(2u) > 1u ? 1 : 0;
                const int lz_max = static_cast<int>(s.sub->extent(2u)) - (grid0.split(2u) > 1u ? 2 : 1);

                const int ox0 = std::max(lx_min, gx0 - pl.origin[0]);
                const int oy0 = std::max(ly_min, gy0 - pl.origin[1]);
                const int oz0 = std::max(lz_min, gz0 - pl.origin[2]);
                const int ox1 = std::min(lx_max, gx1 - pl.origin[0]);
                const int oy1 = std::min(ly_max, gy1 - pl.origin[1]);
                const int oz1 = std::min(lz_max, gz1 - pl.origin[2]);
                if (ox0 > ox1 || oy0 > oy1 || oz0 > oz1) continue;

                auto& dev = s.sub->device();
                auto& f = s.sub->fields();
                const coollbm::solver::index_t ncells = s.sub->cells();
                s.field_p_stats = gpu::MirroredBuffer<Float2>(dev, ncells, 1u, gpu::HostOnDemand{});
                s.field_p_last = gpu::MirroredBuffer<float>(dev, ncells, 1u, gpu::HostOnDemand{});
                s.field_p_stats.zero_device_async();
                s.field_p_last.zero_device_async();
                s.has_field = true;
                s.field_roi_mode = use_roi;
                s.roi_x0 = static_cast<coollbm::core::uint>(ox0);
                s.roi_y0 = static_cast<coollbm::core::uint>(oy0);
                s.roi_z0 = static_cast<coollbm::core::uint>(oz0);
                s.roi_nx = static_cast<coollbm::core::uint>(ox1 - ox0 + 1);
                s.roi_ny = static_cast<coollbm::core::uint>(oy1 - oy0 + 1);
                s.roi_nz = static_cast<coollbm::core::uint>(oz1 - oz0 + 1);

                if (use_roi) {
                    const coollbm::core::ulong roi_cells =
                        static_cast<coollbm::core::ulong>(s.roi_nx) *
                        static_cast<coollbm::core::ulong>(s.roi_ny) *
                        static_cast<coollbm::core::ulong>(s.roi_nz);
                    s.field_kernel = gpu::Launch(dev, "coollbm_acoustics_accumulate_field_roi", roi_cells);
                    s.field_kernel.push(f.ddf, f.density, f.velocity, f.flags);
                    if (s.sub->features().temperature_enabled) {
                        s.field_kernel.push(f.thermal_ddf, f.temperature);
                    }
                    s.field_slot_t = s.field_kernel.slot_count();
                    s.field_kernel.push(static_cast<coollbm::core::ulong>(0ull));
                    s.field_kernel.push(s.roi_x0, s.roi_y0, s.roi_z0, s.roi_nx, s.roi_ny, s.roi_nz);
                    s.field_kernel.push(s.field_p_stats, s.field_p_last,
                                        static_cast<float>(p0_lbm_eff_),
                                        static_cast<float>(scaling_.p_scale));
                    s.field_slot_inv_n = s.field_kernel.slot_count();
                    s.field_kernel.push(1.0f);
                } else {
                    s.field_kernel = gpu::Launch(dev, "coollbm_acoustics_accumulate_field_macros", (ncells + 3ull) / 4ull);
                    s.field_kernel.push(f.density, f.flags);
                    if (s.sub->features().temperature_enabled) {
                        s.field_kernel.push(f.temperature);
                    }
                    s.field_kernel.push(s.field_p_stats, static_cast<float*>(nullptr),
                                        static_cast<float>(p0_lbm_eff_),
                                        static_cast<float>(scaling_.p_scale));
                    s.field_slot_inv_n = s.field_kernel.slot_count();
                    s.field_kernel.push(1.0f);
                }
            }
        }

        // 3. Collect Far-Field FWH panels & determine stationary vs rotating (co-rotating LRF / moving inertial)
        struct RawFwhPanelBinding {
            HostRawStencil raw_stencil;
            DeviceFwhPanelDesc desc;
        };
        std::vector<std::vector<RawFwhPanelBinding>> per_sub_fwh_raw(sub_states_.size());
        std::vector<DeviceFwhPanelDesc> moving_inertial_fwh_descs;
        std::vector<Float4> obs_f4;
        std::uint32_t n_obs = 0u;
        const double Mx = use_convective_ ? (config_.freestream_velocity[0] / c0_eff_) : 0.0;
        const double My = use_convective_ ? (config_.freestream_velocity[1] / c0_eff_) : 0.0;
        const double Mz = use_convective_ ? (config_.freestream_velocity[2] / c0_eff_) : 0.0;
        const double beta2 = std::max(1.0 - (Mx * Mx + My * My + Mz * Mz), 1.0e-6);

        fwh_rotating_ = config_.has_fwh() && config_.fwh.rotating;
        fwh_in_lrf_ = false;
        fwh_lrf_level_idx_ = -1;
        fwh_inertial_level_idx_ = 0;
        for (std::size_t rev = levels_.size(); rev > 0u; --rev) {
            if (levels_[rev - 1u].solver && !levels_[rev - 1u].lrf.enabled) {
                fwh_inertial_level_idx_ = static_cast<int>(rev - 1u);
                break;
            }
        }

        if (fwh_rotating_) {
            std::array<double, 3> fw_ax = {0.0, 0.0, 1.0};
            double fw_om = 0.0;
            resolve_fwh_axis_and_omega(config_.fwh, fw_ax, fw_om);
            for (std::size_t li = 0u; li < levels_.size(); ++li) {
                const auto& lb = levels_[li];
                if (!lb.solver || !lb.lrf.enabled) continue;
                const bool name_match = !config_.fwh.lrf_zone.empty() && (lb.label == config_.fwh.lrf_zone);
                const double dc = std::sqrt(
                    (config_.fwh.rotation_center[0] - lb.lrf.center_si[0]) * (config_.fwh.rotation_center[0] - lb.lrf.center_si[0]) +
                    (config_.fwh.rotation_center[1] - lb.lrf.center_si[1]) * (config_.fwh.rotation_center[1] - lb.lrf.center_si[1]) +
                    (config_.fwh.rotation_center[2] - lb.lrf.center_si[2]) * (config_.fwh.rotation_center[2] - lb.lrf.center_si[2]));
                const double dom = std::sqrt(
                    (fw_om * fw_ax[0] - lb.lrf.omega_rad_s * lb.lrf.axis[0]) * (fw_om * fw_ax[0] - lb.lrf.omega_rad_s * lb.lrf.axis[0]) +
                    (fw_om * fw_ax[1] - lb.lrf.omega_rad_s * lb.lrf.axis[1]) * (fw_om * fw_ax[1] - lb.lrf.omega_rad_s * lb.lrf.axis[1]) +
                    (fw_om * fw_ax[2] - lb.lrf.omega_rad_s * lb.lrf.axis[2]) * (fw_om * fw_ax[2] - lb.lrf.omega_rad_s * lb.lrf.axis[2]));
                const bool kin_match = (dc <= std::max(2.0 * lb.dx_phys, 1.0e-4)) &&
                                       (dom <= 1.0e-2 * std::max(1.0, std::abs(lb.lrf.omega_rad_s)));
                if (name_match || kin_match) {
                    fwh_in_lrf_ = true;
                    fwh_lrf_level_idx_ = static_cast<int>(li);
                    config_.fwh.use_quintic_ramp = true;
                    break;
                }
            }
        }

        if (config_.has_fwh()) {
            expanded_observers_ = expand_receivers(config_.fwh.observers, "observer");
            n_obs = static_cast<std::uint32_t>(expanded_observers_.size());
            if (n_obs > 0u) {
                const double dx_fwh_ref = fwh_in_lrf_
                    ? levels_[static_cast<std::size_t>(fwh_lrf_level_idx_)].dx_phys
                    : levels_[static_cast<std::size_t>(fwh_inertial_level_idx_)].dx_phys;
                if (!build_fwh_panels(config_.fwh, dx_fwh_ref, case_dir_, host_fwh_panels_, error)) {
                    return false;
                }

                const double offset_lu = (config_.fwh.sample_offset_lu > 0.0)
                    ? config_.fwh.sample_offset_lu
                    : (config_.fwh.surface_type == FwhSurfaceType::Impermeable ? 0.75 : 0.0);
                fwh_sample_offset_lu_ = offset_lu;

                std::vector<HostFwhPanel> accepted_panels;
                accepted_panels.reserve(host_fwh_panels_.size());

                obs_r_min_.assign(n_obs, std::numeric_limits<double>::infinity());
                obs_r_max_.assign(n_obs, 0.0);

                std::array<double, 3> rot_ax = {0.0, 0.0, 1.0};
                double rot_om_tmp = 0.0;
                if (fwh_rotating_) resolve_fwh_axis_and_omega(config_.fwh, rot_ax, rot_om_tmp);

                auto accumulate_obs_range = [&](const std::array<double, 3>& pt) {
                    const int n_az = fwh_rotating_ ? 16 : 1;
                    const double r0x = pt[0] - config_.fwh.rotation_center[0];
                    const double r0y = pt[1] - config_.fwh.rotation_center[1];
                    const double r0z = pt[2] - config_.fwh.rotation_center[2];
                    for (int ai = 0; ai < n_az; ++ai) {
                        std::array<double, 3> y = pt;
                        if (fwh_rotating_) {
                            const double ang = (2.0 * kPi * static_cast<double>(ai)) / static_cast<double>(n_az);
                            const auto R = coollbm::sliding_lrf_rotation_matrix(rot_ax, ang);
                            y[0] = config_.fwh.rotation_center[0] + R[0] * r0x + R[1] * r0y + R[2] * r0z;
                            y[1] = config_.fwh.rotation_center[1] + R[3] * r0x + R[4] * r0y + R[5] * r0z;
                            y[2] = config_.fwh.rotation_center[2] + R[6] * r0x + R[7] * r0y + R[8] * r0z;
                        }
                        for (std::uint32_t oi = 0u; oi < n_obs; ++oi) {
                            const auto& ob = expanded_observers_[oi].position;
                            const double dx = ob[0] - y[0];
                            const double dy = ob[1] - y[1];
                            const double dz = ob[2] - y[2];
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            double Rdist = std::sqrt(d2);
                            if (use_convective_) {
                                const double d_dot_M = dx * Mx + dy * My + dz * Mz;
                                const double R_star = std::sqrt(beta2 * d2 + d_dot_M * d_dot_M);
                                Rdist = (-d_dot_M + R_star) / beta2;
                            }
                            obs_r_min_[oi] = std::min(obs_r_min_[oi], Rdist);
                            obs_r_max_[oi] = std::max(obs_r_max_[oi], Rdist);
                        }
                    }
                };

                if (fwh_rotating_ && !fwh_in_lrf_) {
                    // Moving blade / shroud in an inertial grid: dynamically sampled on GPU at each step.
                    moving_inertial_fwh_descs.reserve(host_fwh_panels_.size());
                    for (const auto& pan : host_fwh_panels_) {
                        DeviceFwhPanelDesc dp;
                        dp.yx = static_cast<float>(pan.centroid[0]);
                        dp.yy = static_cast<float>(pan.centroid[1]);
                        dp.yz = static_cast<float>(pan.centroid[2]);
                        dp.nx = static_cast<float>(pan.normal[0]);
                        dp.ny = static_cast<float>(pan.normal[1]);
                        dp.nz = static_cast<float>(pan.normal[2]);
                        dp.area = static_cast<float>(pan.area);
                        dp.surface_type = (config_.fwh.surface_type == FwhSurfaceType::Impermeable) ? 1u : 0u;
                        moving_inertial_fwh_descs.push_back(dp);
                        accepted_panels.push_back(pan);
                        total_fwh_area_ += pan.area;
                        accumulate_obs_range(pan.centroid);
                    }
                } else {
                    // Stationary inertial FWH OR Co-rotating LRF FWH: static stencils in the owning level!
                    const bool want_lrf = fwh_in_lrf_;
                    const int target_lv = fwh_in_lrf_ ? fwh_lrf_level_idx_ : -1;
                    for (const auto& pan : host_fwh_panels_) {
                        bool bound = false;
                        std::size_t chosen_si = 0u;
                        HostRawStencil st;
                        const int max_tries = (config_.fwh.surface_type == FwhSurfaceType::Impermeable) ? 4 : 1;
                        for (int tries = 0; tries < max_tries && !bound; ++tries) {
                            const double off = (offset_lu + 0.5 * static_cast<double>(tries)) * dx_fwh_ref;
                            const std::array<double, 3> sample_pt = {
                                pan.centroid[0] + off * pan.normal[0],
                                pan.centroid[1] + off * pan.normal[1],
                                pan.centroid[2] + off * pan.normal[2]
                            };
                            bound = bind_point_to_level(sample_pt,
                                                        config_.fwh.trilinear_interpolation,
                                                        want_lrf,
                                                        target_lv,
                                                        chosen_si, st);
                        }
                        if (!bound) continue;

                        DeviceFwhPanelDesc dp;
                        dp.yx = static_cast<float>(pan.centroid[0]);
                        dp.yy = static_cast<float>(pan.centroid[1]);
                        dp.yz = static_cast<float>(pan.centroid[2]);
                        dp.nx = static_cast<float>(pan.normal[0]);
                        dp.ny = static_cast<float>(pan.normal[1]);
                        dp.nz = static_cast<float>(pan.normal[2]);
                        dp.area = static_cast<float>(pan.area);
                        dp.surface_type = (config_.fwh.surface_type == FwhSurfaceType::Impermeable) ? 1u : 0u;
                        per_sub_fwh_raw[chosen_si].push_back({st, dp});
                        accepted_panels.push_back(pan);
                        total_fwh_area_ += pan.area;
                        accumulate_obs_range(pan.centroid);
                    }
                }

                if (coollbm::mpi_is_distributed()) {
                    const int nr = coollbm::mpi_size();
                    std::vector<double> all_min(static_cast<std::size_t>(nr) * n_obs, 0.0);
                    std::vector<double> all_max(static_cast<std::size_t>(nr) * n_obs, 0.0);
                    coollbm::mpi_allgather_equal_bytes(obs_r_min_.data(), n_obs * sizeof(double), all_min.data());
                    coollbm::mpi_allgather_equal_bytes(obs_r_max_.data(), n_obs * sizeof(double), all_max.data());
                    for (std::uint32_t oi = 0u; oi < n_obs; ++oi) {
                        double mn = std::numeric_limits<double>::infinity();
                        double mx = 0.0;
                        for (int r = 0; r < nr; ++r) {
                            mn = std::min(mn, all_min[static_cast<std::size_t>(r) * n_obs + oi]);
                            mx = std::max(mx, all_max[static_cast<std::size_t>(r) * n_obs + oi]);
                        }
                        obs_r_min_[oi] = mn;
                        obs_r_max_[oi] = mx;
                    }
                }

                host_fwh_panels_.swap(accepted_panels);
                total_fwh_panels_ = static_cast<std::uint64_t>(host_fwh_panels_.size());

                const double tau_start = static_cast<double>(config_.start_step) * scaling_.dt_coarse;
                obs_t0_.resize(n_obs, 0.0);
                double max_spread_bins = 0.0;
                for (std::uint32_t oi = 0u; oi < n_obs; ++oi) {
                    if (!std::isfinite(obs_r_min_[oi])) {
                        obs_r_min_[oi] = 0.0;
                        obs_r_max_[oi] = 0.0;
                    }
                    obs_t0_[oi] = tau_start + obs_r_min_[oi] / c0_eff_;
                    const double spread = (obs_r_max_[oi] - obs_r_min_[oi]) / (c0_eff_ * dt_emit_);
                    max_spread_bins = std::max(max_spread_bins, spread);
                }
                fwh_obs_bins_ = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(max_emit_samples + static_cast<std::uint64_t>(std::ceil(max_spread_bins)) + 8u,
                                            10000000ull));

                obs_f4.resize(n_obs);
                for (std::uint32_t oi = 0u; oi < n_obs; ++oi) {
                    obs_f4[oi] = {
                        static_cast<float>(expanded_observers_[oi].position[0]),
                        static_cast<float>(expanded_observers_[oi].position[1]),
                        static_cast<float>(expanded_observers_[oi].position[2]),
                        0.0f
                    };
                }
            }
        }

        // 4. Deduplicate support cells per subdomain and bind GPU-resident mic & FWH kernels
        for (std::size_t si = 0u; si < sub_states_.size(); ++si) {
            auto& s = sub_states_[si];
            const auto& lb = levels_[s.level_idx];
            auto& dev = s.sub->device();
            auto& f = s.sub->fields();
            const std::uint32_t mcnt = static_cast<std::uint32_t>(per_sub_mic_raw[si].size());
            const std::uint32_t static_pcnt = static_cast<std::uint32_t>(per_sub_fwh_raw[si].size());
            const bool is_moving_inertial_sub =
                fwh_rotating_ && !fwh_in_lrf_ && !moving_inertial_fwh_descs.empty() &&
                static_cast<int>(s.level_idx) == fwh_inertial_level_idx_;
            const std::uint32_t moving_pcnt = is_moving_inertial_sub
                ? static_cast<std::uint32_t>(moving_inertial_fwh_descs.size()) : 0u;
            const auto& lab_lrf_mics = per_lrf_level_lab_mics[s.level_idx];

            // 4A. Dynamic Lab-in-LRF stationary microphones (inside Sliding-Mesh LRF levels)
            if (!lab_lrf_mics.empty()) {
                s.lab_lrf_mic_global_indices = lab_lrf_mics;
                const std::uint32_t dmcnt = static_cast<std::uint32_t>(lab_lrf_mics.size());
                s.lab_lrf_mic_positions = gpu::MirroredBuffer<Float4>(dev, dmcnt);
                for (std::uint32_t k = 0u; k < dmcnt; ++k) {
                    const auto& pos = expanded_mics_[lab_lrf_mics[k]].position;
                    s.lab_lrf_mic_positions[k] = {
                        static_cast<float>(pos[0]), static_cast<float>(pos[1]), static_cast<float>(pos[2]), 0.0f
                    };
                }
                s.lab_lrf_mic_positions.upload();
                s.lab_lrf_mic_history = gpu::MirroredBuffer<Float4>(
                    dev, static_cast<coollbm::core::ulong>(mic_chunk_cap_) * dmcnt, 1u, gpu::HostMemory::pinned);
                const auto& pl = s.sub->placement();
                const auto& grid_lv = lb.solver->grid();
                const coollbm::core::uint hx = grid_lv.split(0u) > 1u ? 1u : 0u;
                const coollbm::core::uint hy = grid_lv.split(1u) > 1u ? 1u : 0u;
                const coollbm::core::uint hz = grid_lv.split(2u) > 1u ? 1u : 0u;
                const coollbm::core::uint ix = s.sub->extent(0u) - 2u * hx;
                const coollbm::core::uint iy = s.sub->extent(1u) - 2u * hy;
                const coollbm::core::uint iz = s.sub->extent(2u) - 2u * hz;
                s.lab_lrf_mic_kernel = gpu::Launch(dev, "coollbm_acoustics_sample_mics_lab_in_lrf", dmcnt);
                s.lab_lrf_mic_kernel.push(f.ddf, f.density, f.velocity, f.flags);
                if (s.sub->features().temperature_enabled) {
                    s.lab_lrf_mic_kernel.push(f.thermal_ddf, f.temperature);
                }
                s.lab_lrf_mic_kernel.push(s.lab_lrf_mic_positions, dmcnt);
                s.lab_lrf_slot_h = s.lab_lrf_mic_kernel.slot_count();
                s.lab_lrf_mic_kernel.push(0u);
                s.lab_lrf_slot_t = s.lab_lrf_mic_kernel.slot_count();
                s.lab_lrf_mic_kernel.push(static_cast<coollbm::core::ulong>(0ull));
                s.lab_lrf_mic_kernel.push(
                    static_cast<float>(p0_lbm_eff_),
                    static_cast<float>(scaling_.p_scale),
                    static_cast<float>(scaling_.u_scale),
                    static_cast<float>(lb.origin_phys[0]),
                    static_cast<float>(lb.origin_phys[1]),
                    static_cast<float>(lb.origin_phys[2]),
                    static_cast<float>(1.0 / lb.dx_phys),
                    pl.origin[0], pl.origin[1], pl.origin[2],
                    hx, hy, hz,
                    ix, iy, iz,
                    static_cast<float>(lb.lrf.center_si[0]),
                    static_cast<float>(lb.lrf.center_si[1]),
                    static_cast<float>(lb.lrf.center_si[2]));
                s.lab_lrf_slot_r00 = s.lab_lrf_mic_kernel.slot_count();
                s.lab_lrf_mic_kernel.push(1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f);
                s.lab_lrf_slot_omx = s.lab_lrf_mic_kernel.slot_count();
                s.lab_lrf_mic_kernel.push(0.0f, 0.0f, 0.0f);
                s.lab_lrf_mic_kernel.push(
                    config_.near_field.trilinear_interpolation ? 1u : 0u,
                    s.lab_lrf_mic_history);
            }

            if (mcnt == 0u && static_pcnt == 0u && moving_pcnt == 0u) continue;

            // 4B. Deduplicated support-cell cache (used by static mics, static FWH, and co-rotating LRF FWH)
            std::unordered_map<coollbm::core::ulong, coollbm::core::uint> cell_to_compact;
            auto remap_stencil = [&](const HostRawStencil& rs) {
                DeviceAcousticStencilDesc ds;
                ds.count = rs.count;
                for (coollbm::core::uint k = 0u; k < rs.count; ++k) {
                    ds.cells[k] = cell_to_compact[rs.cells[k]];
                    ds.weights[k] = rs.weights[k];
                }
                return ds;
            };

            if (mcnt > 0u || static_pcnt > 0u) {
                std::vector<coollbm::core::ulong> uniq_cells;
                uniq_cells.reserve(static_cast<std::size_t>(mcnt + static_pcnt) * 4u);
                for (const auto& rs : per_sub_mic_raw[si]) {
                    for (coollbm::core::uint k = 0u; k < rs.count; ++k) uniq_cells.push_back(rs.cells[k]);
                }
                for (const auto& rb : per_sub_fwh_raw[si]) {
                    for (coollbm::core::uint k = 0u; k < rb.raw_stencil.count; ++k) uniq_cells.push_back(rb.raw_stencil.cells[k]);
                }
                std::sort(uniq_cells.begin(), uniq_cells.end());
                uniq_cells.erase(std::unique(uniq_cells.begin(), uniq_cells.end()), uniq_cells.end());

                cell_to_compact.reserve(uniq_cells.size() * 2u);
                for (std::size_t ui = 0u; ui < uniq_cells.size(); ++ui) {
                    cell_to_compact[uniq_cells[ui]] = static_cast<coollbm::core::uint>(ui);
                }

                s.support_count = static_cast<std::uint32_t>(uniq_cells.size());
                if (s.support_count > 0u) {
                    const std::uint64_t bytes_per_slot = static_cast<std::uint64_t>(s.support_count) * 20ull;
                    const std::uint32_t cap_for_sub = static_cast<std::uint32_t>(
                        std::clamp<std::uint64_t>((64ull * 1024ull * 1024ull) / std::max<std::uint64_t>(1ull, bytes_per_slot),
                                                  1ull, static_cast<std::uint64_t>(kFwhBatchSize)));
                    sample_batch_cap_ = std::min(sample_batch_cap_, cap_for_sub);
                }
                s.support_cells = gpu::MirroredBuffer<coollbm::core::ulong>(dev, s.support_count);
                std::copy(uniq_cells.begin(), uniq_cells.end(), s.support_cells.data());
                s.support_cells.upload();
                const coollbm::core::ulong ring_cells =
                    static_cast<coollbm::core::ulong>(s.support_count) * static_cast<coollbm::core::ulong>(kFwhBatchSize);
                s.support_urho_ring = gpu::Buffer<Float4>(dev, ring_cells);
                s.support_p_ring = gpu::Buffer<float>(dev, scaling_.compressible_kbc ? ring_cells : 1ull);

                s.support_eval_kernel = gpu::Launch(dev, "coollbm_acoustics_eval_support_cells", s.support_count);
                s.support_eval_kernel.push(f.ddf, f.density, f.velocity, f.flags);
                if (s.sub->features().temperature_enabled) {
                    s.support_eval_kernel.push(f.thermal_ddf, f.temperature);
                }
                s.support_eval_kernel.push(s.support_cells, s.support_count);
                s.support_slot_bslot = s.support_eval_kernel.slot_count();
                s.support_eval_kernel.push(0u);
                s.support_slot_t = s.support_eval_kernel.slot_count();
                s.support_eval_kernel.push(static_cast<coollbm::core::ulong>(0ull));
                s.support_eval_kernel.push(s.support_urho_ring, s.support_p_ring);
            }

            if (mcnt > 0u) {
                s.mic_stencils = gpu::MirroredBuffer<DeviceAcousticStencilDesc>(dev, mcnt);
                for (std::uint32_t mi = 0u; mi < mcnt; ++mi) {
                    s.mic_stencils[mi] = remap_stencil(per_sub_mic_raw[si][mi]);
                }
                s.mic_stencils.upload();
                s.mic_history = gpu::MirroredBuffer<Float4>(
                    dev, static_cast<coollbm::core::ulong>(mic_chunk_cap_) * mcnt, 1u, gpu::HostMemory::pinned);
                s.mic_stats = gpu::MirroredBuffer<double>(
                    dev, static_cast<coollbm::core::ulong>(mcnt) * 3ull, 1u, gpu::HostMemory::pinned, 0.0);
                s.mic_stats.upload();
            }

            const std::uint32_t pcnt = is_moving_inertial_sub ? moving_pcnt : static_pcnt;
            if (pcnt > 0u && n_obs > 0u) {
                s.fwh_panel_count = pcnt;
                s.fwh_use_rotating = fwh_rotating_;
                s.fwh_use_rotating_lrf = fwh_rotating_ && fwh_in_lrf_;
                s.fwh_use_moving_inertial = is_moving_inertial_sub;

                s.fwh_panels = gpu::MirroredBuffer<DeviceFwhPanelDesc>(dev, pcnt);
                if (is_moving_inertial_sub) {
                    std::copy(moving_inertial_fwh_descs.begin(), moving_inertial_fwh_descs.end(), s.fwh_panels.data());
                } else {
                    for (std::uint32_t pi = 0u; pi < pcnt; ++pi) {
                        DeviceFwhPanelDesc dp = per_sub_fwh_raw[si][pi].desc;
                        dp.stencil = remap_stencil(per_sub_fwh_raw[si][pi].raw_stencil);
                        s.fwh_panels[pi] = dp;
                    }
                }
                s.fwh_panels.upload();

                s.fwh_ql_ring = gpu::Buffer<Float4>(dev, static_cast<coollbm::core::ulong>(pcnt) * static_cast<coollbm::core::ulong>(kFwhRingCap));
                s.fwh_ql_ring.zero_async();
                if (is_moving_inertial_sub) {
                    s.fwh_valid_ring = gpu::Buffer<coollbm::core::uchar>(dev, static_cast<coollbm::core::ulong>(pcnt) * static_cast<coollbm::core::ulong>(kFwhRingCap));
                    s.fwh_valid_ring.zero_async();
                }

                s.fwh_observers = gpu::MirroredBuffer<Float4>(dev, n_obs);
                std::copy(obs_f4.begin(), obs_f4.end(), s.fwh_observers.data());
                s.fwh_observers.upload();

                s.fwh_obs_t0 = gpu::MirroredBuffer<double>(dev, n_obs);
                std::copy(obs_t0_.begin(), obs_t0_.end(), s.fwh_obs_t0.data());
                s.fwh_obs_t0.upload();

                const coollbm::core::ulong total_bins =
                    static_cast<coollbm::core::ulong>(n_obs) * static_cast<coollbm::core::ulong>(fwh_obs_bins_);
                s.fwh_obs_pT = gpu::MirroredBuffer<double>(dev, total_bins, 1u, gpu::HostOnDemand{});
                s.fwh_obs_pL = gpu::MirroredBuffer<double>(dev, total_bins, 1u, gpu::HostOnDemand{});
                s.fwh_obs_pT.zero_device_async();
                s.fwh_obs_pL.zero_device_async();
            }

            // 4C. Bind sampling kernels
            const std::uint32_t fused_static_fwh_pcnt = (!fwh_rotating_ && s.fwh_panel_count > 0u) ? s.fwh_panel_count : 0u;
            if (mcnt > 0u || fused_static_fwh_pcnt > 0u) {
                s.has_sample_batch = true;
                s.sample_batch_kernel = gpu::Launch(
                    dev, "coollbm_acoustics_sample_mics_and_fwh_batch",
                    static_cast<coollbm::core::ulong>(mcnt) + static_cast<coollbm::core::ulong>(fused_static_fwh_pcnt));
                s.sample_batch_kernel.push(s.support_urho_ring, s.support_p_ring, s.support_count);
                s.sample_batch_slot_len = s.sample_batch_kernel.slot_count();
                s.sample_batch_kernel.push(1u);
                if (mcnt > 0u) {
                    s.sample_batch_kernel.push(s.mic_stencils, mcnt);
                } else {
                    s.sample_batch_kernel.push(static_cast<DeviceAcousticStencilDesc*>(nullptr), 0u);
                }
                s.sample_batch_slot_mic_h = s.sample_batch_kernel.slot_count();
                s.sample_batch_kernel.push(0u);
                if (mcnt > 0u) {
                    s.sample_batch_kernel.push(s.mic_history, s.mic_stats);
                } else {
                    s.sample_batch_kernel.push(static_cast<Float4*>(nullptr), static_cast<double*>(nullptr));
                }
                if (fused_static_fwh_pcnt > 0u) {
                    s.sample_batch_kernel.push(s.fwh_panels, fused_static_fwh_pcnt, kFwhRingCap);
                } else {
                    s.sample_batch_kernel.push(static_cast<DeviceFwhPanelDesc*>(nullptr), 0u, kFwhRingCap);
                }
                s.sample_batch_slot_fwh_r = s.sample_batch_kernel.slot_count();
                s.sample_batch_kernel.push(0u);
                s.sample_batch_kernel.push(
                    static_cast<float>(scaling_.rho0_lbm),
                    static_cast<float>(p0_lbm_eff_),
                    static_cast<float>(scaling_.rho_phys),
                    static_cast<float>(scaling_.u_scale),
                    static_cast<float>(scaling_.p_scale),
                    static_cast<float>(config_.freestream_velocity[0]),
                    static_cast<float>(config_.freestream_velocity[1]),
                    static_cast<float>(config_.freestream_velocity[2]),
                    use_convective_ ? 1u : 0u);
                if (fused_static_fwh_pcnt > 0u) {
                    s.sample_batch_kernel.push(s.fwh_ql_ring);
                } else {
                    s.sample_batch_kernel.push(static_cast<Float4*>(nullptr));
                }
            }

            std::array<double, 3> rot_unit_axis = {0.0, 0.0, 1.0};
            double rot_omega0 = 0.0;
            if (fwh_rotating_) {
                resolve_fwh_axis_and_omega(config_.fwh, rot_unit_axis, rot_omega0);
            }
            const double rot_theta0 = config_.fwh.initial_angle_deg * (kPi / 180.0);
            const coollbm::core::uint rot_use_quintic = config_.fwh.use_quintic_ramp ? 1u : 0u;

            if (s.fwh_use_rotating_lrf && s.fwh_panel_count > 0u) {
                s.fwh_sample_lrf_batch_kernel = gpu::Launch(
                    dev, "coollbm_acoustics_sample_fwh_rotating_lrf_batch", s.fwh_panel_count);
                s.fwh_sample_lrf_batch_kernel.push(s.support_urho_ring, s.support_p_ring, s.support_count);
                s.fwh_lrf_slot_len = s.fwh_sample_lrf_batch_kernel.slot_count();
                s.fwh_sample_lrf_batch_kernel.push(1u);
                s.fwh_sample_lrf_batch_kernel.push(s.fwh_panels, s.fwh_panel_count, kFwhRingCap);
                s.fwh_lrf_slot_rstart = s.fwh_sample_lrf_batch_kernel.slot_count();
                s.fwh_sample_lrf_batch_kernel.push(0u);
                s.fwh_lrf_slot_first_tau = s.fwh_sample_lrf_batch_kernel.slot_count();
                s.fwh_sample_lrf_batch_kernel.push(0.0);
                s.fwh_sample_lrf_batch_kernel.push(
                    dt_emit_,
                    static_cast<float>(config_.fwh.rotation_center[0]),
                    static_cast<float>(config_.fwh.rotation_center[1]),
                    static_cast<float>(config_.fwh.rotation_center[2]),
                    static_cast<float>(rot_unit_axis[0]),
                    static_cast<float>(rot_unit_axis[1]),
                    static_cast<float>(rot_unit_axis[2]),
                    rot_omega0,
                    rot_theta0,
                    config_.fwh.ramp_duration,
                    rot_use_quintic,
                    static_cast<float>(scaling_.rho0_lbm),
                    static_cast<float>(p0_lbm_eff_),
                    static_cast<float>(scaling_.rho_phys),
                    static_cast<float>(scaling_.u_scale),
                    static_cast<float>(scaling_.p_scale),
                    static_cast<float>(config_.freestream_velocity[0]),
                    static_cast<float>(config_.freestream_velocity[1]),
                    static_cast<float>(config_.freestream_velocity[2]),
                    use_convective_ ? 1u : 0u,
                    s.fwh_ql_ring);
            }

            if (s.fwh_use_moving_inertial && s.fwh_panel_count > 0u) {
                const auto& pl = s.sub->placement();
                const auto& grid_lv = lb.solver->grid();
                const coollbm::core::uint hx = grid_lv.split(0u) > 1u ? 1u : 0u;
                const coollbm::core::uint hy = grid_lv.split(1u) > 1u ? 1u : 0u;
                const coollbm::core::uint hz = grid_lv.split(2u) > 1u ? 1u : 0u;
                const coollbm::core::uint ix = s.sub->extent(0u) - 2u * hx;
                const coollbm::core::uint iy = s.sub->extent(1u) - 2u * hy;
                const coollbm::core::uint iz = s.sub->extent(2u) - 2u * hz;
                s.fwh_sample_moving_kernel = gpu::Launch(
                    dev, "coollbm_acoustics_sample_fwh_moving_inertial", s.fwh_panel_count);
                s.fwh_sample_moving_kernel.push(f.ddf, f.density, f.velocity, f.flags);
                if (s.sub->features().temperature_enabled) {
                    s.fwh_sample_moving_kernel.push(f.thermal_ddf, f.temperature);
                }
                s.fwh_sample_moving_kernel.push(s.fwh_panels, s.fwh_panel_count, kFwhRingCap);
                s.fwh_mov_slot_rslot = s.fwh_sample_moving_kernel.slot_count();
                s.fwh_sample_moving_kernel.push(0u);
                s.fwh_mov_slot_t = s.fwh_sample_moving_kernel.slot_count();
                s.fwh_sample_moving_kernel.push(static_cast<coollbm::core::ulong>(0ull));
                s.fwh_sample_moving_kernel.push(
                    static_cast<float>(lb.origin_phys[0]),
                    static_cast<float>(lb.origin_phys[1]),
                    static_cast<float>(lb.origin_phys[2]),
                    static_cast<float>(lb.dx_phys),
                    static_cast<float>(1.0 / lb.dx_phys),
                    pl.origin[0], pl.origin[1], pl.origin[2],
                    hx, hy, hz,
                    ix, iy, iz,
                    static_cast<float>(config_.fwh.rotation_center[0]),
                    static_cast<float>(config_.fwh.rotation_center[1]),
                    static_cast<float>(config_.fwh.rotation_center[2]));
                s.fwh_mov_slot_r00 = s.fwh_sample_moving_kernel.slot_count();
                s.fwh_sample_moving_kernel.push(1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f);
                s.fwh_mov_slot_omx = s.fwh_sample_moving_kernel.slot_count();
                s.fwh_sample_moving_kernel.push(0.0f, 0.0f, 0.0f);
                s.fwh_sample_moving_kernel.push(
                    static_cast<float>(fwh_sample_offset_lu_),
                    config_.fwh.trilinear_interpolation ? 1u : 0u,
                    static_cast<float>(scaling_.rho0_lbm),
                    static_cast<float>(p0_lbm_eff_),
                    static_cast<float>(scaling_.rho_phys),
                    static_cast<float>(scaling_.u_scale),
                    static_cast<float>(scaling_.p_scale),
                    static_cast<float>(config_.freestream_velocity[0]),
                    static_cast<float>(config_.freestream_velocity[1]),
                    static_cast<float>(config_.freestream_velocity[2]),
                    use_convective_ ? 1u : 0u,
                    s.fwh_ql_ring,
                    s.fwh_valid_ring);
            }

            // 4D. Bind FWH integration kernels (rotating Farassat 1A + Casalino OR static SoA warp-reduced)
            if (s.fwh_panel_count > 0u && n_obs > 0u && fwh_rotating_) {
                const coollbm::core::ulong pair_count =
                    static_cast<coollbm::core::ulong>(s.fwh_panel_count) * static_cast<coollbm::core::ulong>(n_obs);
                s.fwh_integrate_kernel = gpu::Launch(
                    dev, "coollbm_acoustics_fwh_integrate_rotating_batch", pair_count);
                s.fwh_integrate_kernel.push(s.fwh_panels, s.fwh_ql_ring);
                if (s.fwh_use_moving_inertial) {
                    s.fwh_integrate_kernel.push(s.fwh_valid_ring);
                } else {
                    s.fwh_integrate_kernel.push(static_cast<coollbm::core::uchar*>(nullptr));
                }
                s.fwh_integrate_kernel.push(s.fwh_panel_count, kFwhRingCap);
                s.fwh_batch_slot_first_mid = s.fwh_integrate_kernel.slot_count();
                s.fwh_integrate_kernel.push(1u);
                s.fwh_batch_slot_len = s.fwh_integrate_kernel.slot_count();
                s.fwh_integrate_kernel.push(1u);
                s.fwh_rot_slot_has_prev = s.fwh_integrate_kernel.slot_count();
                s.fwh_integrate_kernel.push(0u);
                s.fwh_rot_slot_first_tau = s.fwh_integrate_kernel.slot_count();
                s.fwh_integrate_kernel.push(0.0);
                s.fwh_integrate_kernel.push(
                    static_cast<float>(config_.fwh.rotation_center[0]),
                    static_cast<float>(config_.fwh.rotation_center[1]),
                    static_cast<float>(config_.fwh.rotation_center[2]),
                    static_cast<float>(rot_unit_axis[0]),
                    static_cast<float>(rot_unit_axis[1]),
                    static_cast<float>(rot_unit_axis[2]),
                    rot_omega0,
                    rot_theta0,
                    config_.fwh.ramp_duration,
                    rot_use_quintic,
                    static_cast<float>(0.5 / dt_emit_),
                    s.fwh_observers,
                    s.fwh_obs_t0,
                    n_obs,
                    fwh_obs_bins_,
                    dt_emit_,
                    c0_eff_,
                    static_cast<float>(config_.freestream_velocity[0]),
                    static_cast<float>(config_.freestream_velocity[1]),
                    static_cast<float>(config_.freestream_velocity[2]),
                    use_convective_ ? 1u : 0u,
                    s.fwh_obs_pT,
                    s.fwh_obs_pL);
            } else if (s.fwh_panel_count > 0u && n_obs > 0u) {

                const coollbm::core::ulong pair_count =
                    static_cast<coollbm::core::ulong>(pcnt) * static_cast<coollbm::core::ulong>(n_obs);
                constexpr coollbm::core::ulong kMaxPrecomputedPairs = 4000000ull;
                if (pair_count <= kMaxPrecomputedPairs) {
                    struct KeyedPair {
                        std::uint32_t obs_idx = 0u;
                        std::uint32_t bin_offset = 0u;
                        HostFwhPairCoeff coeff;
                    };
                    std::vector<KeyedPair> keyed;
                    keyed.reserve(static_cast<std::size_t>(pair_count));
                    const double inv_4pi = 1.0 / (4.0 * kPi);
                    const double inv_c0 = 1.0 / c0_eff_;
                    const double M2_val = Mx * Mx + My * My + Mz * Mz;
                    for (std::uint32_t oi = 0u; oi < n_obs; ++oi) {
                        const auto& ob = expanded_observers_[oi].position;
                        for (std::uint32_t pi = 0u; pi < pcnt; ++pi) {
                            const auto& pan = s.fwh_panels[pi];
                            const double dx = ob[0] - static_cast<double>(pan.yx);
                            const double dy = ob[1] - static_cast<double>(pan.yy);
                            const double dz = ob[2] - static_cast<double>(pan.yz);
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 <= 1.0e-20) continue;

                            const double scale = static_cast<double>(pan.area) * inv_4pi;
                            double R = 0.0;
                            HostFwhPairCoeff c;
                            c.panel_idx = pi;
                            if (use_convective_) {
                                const double d_dot_M = dx * Mx + dy * My + dz * Mz;
                                const double R_star = std::sqrt(beta2 * d2 + d_dot_M * d_dot_M);
                                R = (-d_dot_M + R_star) / beta2;
                                if (R <= 1.0e-12) continue;
                                const double inv_R = 1.0 / R;
                                const double rx = (dx - Mx * R) * inv_R;
                                const double ry = (dy - My * R) * inv_R;
                                const double rz = (dz - Mz * R) * inv_R;
                                const double Mr = -(Mx * rx + My * ry + Mz * rz);
                                const double one_m_Mr = std::max(R_star * inv_R, 1.0e-6);
                                const double inv_omMr2 = 1.0 / (one_m_Mr * one_m_Mr);
                                const double inv_omMr3 = inv_omMr2 / one_m_Mr;
                                const double Mr_m_M2 = Mr - M2_val;

                                c.c_dQ = static_cast<float>(scale * inv_R * inv_omMr2);
                                c.c_Q  = static_cast<float>(scale * c0_eff_ * Mr_m_M2 * inv_R * inv_R * inv_omMr3);
                                const double k_dL = scale * inv_c0 * inv_R * inv_omMr2;
                                c.c_dLx = static_cast<float>(k_dL * rx);
                                c.c_dLy = static_cast<float>(k_dL * ry);
                                c.c_dLz = static_cast<float>(k_dL * rz);
                                const double k_Lr = scale * inv_R * inv_R * (inv_omMr2 + Mr_m_M2 * inv_omMr3);
                                const double k_LM = scale * inv_R * inv_R * inv_omMr2;
                                c.c_Lx = static_cast<float>(k_Lr * rx + k_LM * Mx);
                                c.c_Ly = static_cast<float>(k_Lr * ry + k_LM * My);
                                c.c_Lz = static_cast<float>(k_Lr * rz + k_LM * Mz);
                            } else {
                                R = std::sqrt(d2);
                                const double inv_R = 1.0 / R;
                                const double rx = dx * inv_R;
                                const double ry = dy * inv_R;
                                const double rz = dz * inv_R;
                                c.c_dQ = static_cast<float>(scale * inv_R);
                                c.c_Q  = 0.0f;
                                const double k_dL = scale * inv_c0 * inv_R;
                                c.c_dLx = static_cast<float>(k_dL * rx);
                                c.c_dLy = static_cast<float>(k_dL * ry);
                                c.c_dLz = static_cast<float>(k_dL * rz);
                                const double k_L = scale * inv_R * inv_R;
                                c.c_Lx = static_cast<float>(k_L * rx);
                                c.c_Ly = static_cast<float>(k_L * ry);
                                c.c_Lz = static_cast<float>(k_L * rz);
                            }
                            const double rel_bins = std::max(0.0, (R - obs_r_min_[oi]) / (c0_eff_ * dt_emit_));
                            const std::uint32_t b_off = static_cast<std::uint32_t>(std::floor(rel_bins));
                            c.alpha = static_cast<float>(rel_bins - static_cast<double>(b_off));
                            keyed.push_back({oi, b_off, c});
                        }
                    }
                    std::sort(keyed.begin(), keyed.end(), [](const KeyedPair& a, const KeyedPair& b) {
                        if (a.obs_idx != b.obs_idx) return a.obs_idx < b.obs_idx;
                        if (a.bin_offset != b.bin_offset) return a.bin_offset < b.bin_offset;
                        return a.coeff.panel_idx < b.coeff.panel_idx;
                    });
                    std::vector<coollbm::core::uint> flat_pi;
                    std::vector<Float4> flat_c0, flat_c1;
                    std::vector<float> flat_c2;
                    flat_pi.reserve(keyed.size());
                    flat_c0.reserve(keyed.size());
                    flat_c1.reserve(keyed.size());
                    flat_c2.reserve(keyed.size());
                    std::vector<DeviceFwhBinGroup> groups;
                    for (std::size_t k = 0u; k < keyed.size(); ) {
                        const std::uint32_t oi = keyed[k].obs_idx;
                        const std::uint32_t bo = keyed[k].bin_offset;
                        const std::uint32_t begin = static_cast<std::uint32_t>(flat_pi.size());
                        while (k < keyed.size() && keyed[k].obs_idx == oi && keyed[k].bin_offset == bo) {
                            const auto& c = keyed[k].coeff;
                            flat_pi.push_back(c.panel_idx);
                            flat_c0.push_back({c.alpha, c.c_dQ, c.c_Q, c.c_dLx});
                            flat_c1.push_back({c.c_dLy, c.c_dLz, c.c_Lx, c.c_Ly});
                            flat_c2.push_back(c.c_Lz);
                            ++k;
                        }
                        const std::uint32_t count = static_cast<std::uint32_t>(flat_pi.size()) - begin;
                        groups.push_back({oi, bo, begin, count});
                    }
                    if (!groups.empty() && !flat_pi.empty()) {
                        s.fwh_use_grouped = true;
                        const std::uint32_t gcnt = static_cast<std::uint32_t>(groups.size());
                        const std::size_t n_pairs = flat_pi.size();
                        s.fwh_pair_panel_idx = gpu::MirroredBuffer<coollbm::core::uint>(dev, n_pairs);
                        s.fwh_pair_c0 = gpu::MirroredBuffer<Float4>(dev, n_pairs);
                        s.fwh_pair_c1 = gpu::MirroredBuffer<Float4>(dev, n_pairs);
                        s.fwh_pair_c2 = gpu::MirroredBuffer<float>(dev, n_pairs);
                        std::copy(flat_pi.begin(), flat_pi.end(), s.fwh_pair_panel_idx.data());
                        std::copy(flat_c0.begin(), flat_c0.end(), s.fwh_pair_c0.data());
                        std::copy(flat_c1.begin(), flat_c1.end(), s.fwh_pair_c1.data());
                        std::copy(flat_c2.begin(), flat_c2.end(), s.fwh_pair_c2.data());
                        s.fwh_pair_panel_idx.upload();
                        s.fwh_pair_c0.upload();
                        s.fwh_pair_c1.upload();
                        s.fwh_pair_c2.upload();
                        s.fwh_bin_groups = gpu::MirroredBuffer<DeviceFwhBinGroup>(dev, gcnt);
                        std::copy(groups.begin(), groups.end(), s.fwh_bin_groups.data());
                        s.fwh_bin_groups.upload();

                        s.fwh_integrate_kernel = gpu::Launch(
                            dev, "coollbm_acoustics_fwh_integrate_grouped_batch",
                            static_cast<coollbm::core::ulong>(gcnt) * 32ull);
                        s.fwh_integrate_kernel.push(
                            s.fwh_bin_groups, gcnt,
                            s.fwh_pair_panel_idx, s.fwh_pair_c0, s.fwh_pair_c1, s.fwh_pair_c2,
                            s.fwh_ql_ring, pcnt, kFwhRingCap);
                        s.fwh_batch_slot_first_mid = s.fwh_integrate_kernel.slot_count();
                        s.fwh_integrate_kernel.push(1u);
                        s.fwh_batch_slot_len = s.fwh_integrate_kernel.slot_count();
                        s.fwh_integrate_kernel.push(1u);
                        s.fwh_integrate_kernel.push(static_cast<float>(0.5 / dt_emit_));
                        s.fwh_batch_slot_first_emit = s.fwh_integrate_kernel.slot_count();
                        s.fwh_integrate_kernel.push(0ll);
                        s.fwh_integrate_kernel.push(fwh_obs_bins_, s.fwh_obs_pT, s.fwh_obs_pL);
                    }
                }
                if (!s.fwh_use_grouped) {
                    s.fwh_integrate_kernel = gpu::Launch(dev, "coollbm_acoustics_fwh_integrate", pair_count);
                    s.fwh_integrate_kernel.push(s.fwh_panels, s.fwh_ql_ring, pcnt, kFwhRingCap);
                    s.fwh_int_slot_prev = s.fwh_integrate_kernel.slot_count();
                    s.fwh_integrate_kernel.push(0u);
                    s.fwh_int_slot_mid = s.fwh_integrate_kernel.slot_count();
                    s.fwh_integrate_kernel.push(1u);
                    s.fwh_int_slot_next = s.fwh_integrate_kernel.slot_count();
                    s.fwh_integrate_kernel.push(2u);
                    s.fwh_integrate_kernel.push(static_cast<float>(0.5 / dt_emit_));
                    s.fwh_int_slot_tau = s.fwh_integrate_kernel.slot_count();
                    s.fwh_integrate_kernel.push(0.0);
                    s.fwh_integrate_kernel.push(
                        s.fwh_observers,
                        s.fwh_obs_t0,
                        n_obs,
                        fwh_obs_bins_,
                        dt_emit_,
                        c0_eff_,
                        Mx, My, Mz,
                        use_convective_ ? 1u : 0u,
                        s.fwh_obs_pT,
                        s.fwh_obs_pL);
                }
            }
        }

        initialized_ = true;
        return true;
    }

    bool needs_full_domain_pressure_at_step(const std::uint64_t next_step) const noexcept {
        if (!initialized_ || !field_uses_full_domain_macros_) return false;
        if (next_step < config_.start_step) return false;
        const std::uint64_t fstride = std::max<std::uint64_t>(1u, config_.near_field.field_stride);
        return ((next_step - config_.start_step) % fstride) == 0u;
    }

    void sample_step(const std::uint64_t completed_step) {
        if (!initialized_ || completed_step < config_.start_step) return;
        const std::uint64_t rel = completed_step - config_.start_step;

        // 1. Near-field direct acoustic field accumulation
        if (config_.has_near_field_volume()) {
            const std::uint64_t fstride = std::max<std::uint64_t>(1u, config_.near_field.field_stride);
            if ((rel % fstride) == 0u) {
                ++field_samples_;
                const float inv_n = 1.0f / static_cast<float>(field_samples_);
                for (auto& s : sub_states_) {
                    if (!s.has_field) continue;
                    if (s.field_roi_mode) {
                        s.field_kernel
                            .bind(s.field_slot_t, static_cast<coollbm::core::ulong>(s.sub->time()))
                            .bind(s.field_slot_inv_n, inv_n)
                            .submit();
                    } else {
                        s.field_kernel
                            .bind(s.field_slot_inv_n, inv_n)
                            .submit();
                    }
                }
            }
        }

        // 2. Microphones + FWH surface sampling & integration (1-kernel-per-step support cache + 16-step batched flush!)
        const std::uint64_t sstride = std::max<std::uint64_t>(1u, config_.sample_stride);
        if ((rel % sstride) != 0u) return;

        const double t_phys = static_cast<double>(completed_step) * scaling_.dt_coarse;
        const bool do_mics = config_.has_near_field_mics();
        const bool do_fwh = config_.has_fwh();

        if (do_mics || do_fwh) {
            const coollbm::core::uint bslot = pending_sample_batch_;
            for (auto& s : sub_states_) {
                if (s.support_count > 0u) {
                    s.support_eval_kernel
                        .bind(s.support_slot_bslot, bslot)
                        .bind(s.support_slot_t, static_cast<coollbm::core::ulong>(s.sub->time()))
                        .submit();
                }
                if (do_mics && !s.lab_lrf_mic_global_indices.empty()) {
                    const auto& lrf = levels_[s.level_idx].lrf;
                    const auto ks = coollbm::evaluate_sliding_lrf_kinematics(lrf, t_phys);
                    const auto R = coollbm::sliding_lrf_rotation_matrix(lrf.axis, ks.theta_rad);
                    const coollbm::core::uint hslot = mic_chunk_count_ + bslot;
                    s.lab_lrf_mic_kernel
                        .bind(s.lab_lrf_slot_h, hslot)
                        .bind(s.lab_lrf_slot_t, static_cast<coollbm::core::ulong>(s.sub->time()))
                        .bind(s.lab_lrf_slot_r00 + 0u, static_cast<float>(R[0]))
                        .bind(s.lab_lrf_slot_r00 + 1u, static_cast<float>(R[1]))
                        .bind(s.lab_lrf_slot_r00 + 2u, static_cast<float>(R[2]))
                        .bind(s.lab_lrf_slot_r00 + 3u, static_cast<float>(R[3]))
                        .bind(s.lab_lrf_slot_r00 + 4u, static_cast<float>(R[4]))
                        .bind(s.lab_lrf_slot_r00 + 5u, static_cast<float>(R[5]))
                        .bind(s.lab_lrf_slot_r00 + 6u, static_cast<float>(R[6]))
                        .bind(s.lab_lrf_slot_r00 + 7u, static_cast<float>(R[7]))
                        .bind(s.lab_lrf_slot_r00 + 8u, static_cast<float>(R[8]))
                        .bind(s.lab_lrf_slot_omx + 0u, static_cast<float>(ks.omega_rad_s * lrf.axis[0]))
                        .bind(s.lab_lrf_slot_omx + 1u, static_cast<float>(ks.omega_rad_s * lrf.axis[1]))
                        .bind(s.lab_lrf_slot_omx + 2u, static_cast<float>(ks.omega_rad_s * lrf.axis[2]))
                        .submit();
                }
            }
            if (do_fwh && fwh_rotating_ && !fwh_in_lrf_) {
                const DeviceFwhMotionStep ms = evaluate_fwh_motion_at_time(config_.fwh, t_phys);
                const coollbm::core::uint rslot =
                    static_cast<coollbm::core::uint>((fwh_samples_ + static_cast<std::uint64_t>(bslot)) % kFwhRingCap);
                for (auto& s : sub_states_) {
                    if (!s.fwh_use_moving_inertial || s.fwh_panel_count == 0u) continue;
                    s.fwh_sample_moving_kernel
                        .bind(s.fwh_mov_slot_rslot, rslot)
                        .bind(s.fwh_mov_slot_t, static_cast<coollbm::core::ulong>(s.sub->time()))
                        .bind(s.fwh_mov_slot_r00 + 0u, ms.r00)
                        .bind(s.fwh_mov_slot_r00 + 1u, ms.r01)
                        .bind(s.fwh_mov_slot_r00 + 2u, ms.r02)
                        .bind(s.fwh_mov_slot_r00 + 3u, ms.r10)
                        .bind(s.fwh_mov_slot_r00 + 4u, ms.r11)
                        .bind(s.fwh_mov_slot_r00 + 5u, ms.r12)
                        .bind(s.fwh_mov_slot_r00 + 6u, ms.r20)
                        .bind(s.fwh_mov_slot_r00 + 7u, ms.r21)
                        .bind(s.fwh_mov_slot_r00 + 8u, ms.r22)
                        .bind(s.fwh_mov_slot_omx + 0u, ms.ox)
                        .bind(s.fwh_mov_slot_omx + 1u, ms.oy)
                        .bind(s.fwh_mov_slot_omx + 2u, ms.oz)
                        .submit();
                }
            }
            if (do_mics) {
                mic_chunk_times_.push_back(t_phys);
            }
            if (do_fwh) {
                if (fwh_samples_ == 0u && pending_sample_batch_ == 0u) {
                    fwh_first_tau_ = t_phys;
                }
                fwh_last_tau_ = t_phys;
                fwh_batch_taus_[bslot] = t_phys;
            }
            ++pending_sample_batch_;
            const bool mic_chunk_full = do_mics && (mic_chunk_count_ + pending_sample_batch_ >= mic_chunk_cap_);
            if (pending_sample_batch_ >= sample_batch_cap_ || mic_chunk_full) {
                flush_sample_batch();
            }
        }

        ++samples_recorded_;
        last_step_ = completed_step;
        last_time_s_ = t_phys;
    }

    bool finalize(std::vector<AcousticArtifact>* artifacts) {
        if (!initialized_) return true;

        // Flush any remaining batched support-cell, microphone, and FWH samples on GPU.
        if (pending_sample_batch_ > 0u) {
            flush_sample_batch();
        }

        // Synchronize all local devices before downloading GPU-resident results.
        for (auto& s : sub_states_) {
            s.sub->synchronize();
        }

        if (config_.has_near_field_mics() && mic_chunk_count_ > 0u) {
            drain_microphone_chunk();
        }

        const std::filesystem::path ac_dir = output_dir_ / "acoustics";
        if (coollbm::mpi_is_root()) {
            std::error_code ec;
            std::filesystem::create_directories(ac_dir, ec);
        }

        // Gather & analyze near-field microphones
        if (config_.has_near_field_mics()) {
            finalize_microphones(ac_dir, artifacts);
        }

        // Gather & analyze far-field FWH observers
        if (config_.has_fwh()) {
            finalize_fwh(ac_dir, artifacts);
        }

        // Gather & export near-field direct acoustic field (VTK)
        if (config_.has_near_field_volume() && field_samples_ > 0u) {
            finalize_near_field_volume(ac_dir, artifacts);
        }

        // Write unified acoustics summary CSV on root rank
        if (coollbm::mpi_is_root()) {
            write_summary_csv(ac_dir, artifacts);
        }
        return true;
    }

    RuntimeSummary summary() const {
        RuntimeSummary s;
        s.microphone_count = static_cast<std::uint64_t>(expanded_mics_.size());
        s.fwh_panel_count = total_fwh_panels_;
        s.fwh_observer_count = static_cast<std::uint64_t>(expanded_observers_.size());
        s.samples_recorded = samples_recorded_;
        s.field_samples_recorded = field_samples_;
        s.effective_sound_speed = c0_eff_;
        s.total_fwh_area = total_fwh_area_;
        for (const auto& m : mic_results_) s.max_mic_oaspl_db = std::max(s.max_mic_oaspl_db, m.oaspl_db);
        for (const auto& o : fwh_results_) s.max_fwh_oaspl_db = std::max(s.max_fwh_oaspl_db, o.oaspl_db);
        return s;
    }

    const std::vector<MicrophoneResult>& microphone_results() const { return mic_results_; }
    const std::vector<FwhObserverResult>& fwh_results() const { return fwh_results_; }

private:
    static constexpr coollbm::core::uint kFwhBatchSize = 16u;
    static constexpr coollbm::core::uint kFwhRingCap = kFwhBatchSize + 3u; // 19 slots: keeps (first_mid - 2) intact for rotating Casalino continuity!

    void flush_sample_batch() {
        const coollbm::core::uint n_s = pending_sample_batch_;
        if (n_s == 0u) return;

        const bool do_mics = config_.has_near_field_mics();
        const bool do_fwh = config_.has_fwh();
        const coollbm::core::uint mic_h_start = do_mics ? mic_chunk_count_ : 0u;
        const coollbm::core::uint fwh_r_start = do_fwh ? static_cast<coollbm::core::uint>(fwh_samples_ % kFwhRingCap) : 0u;

        // 1A. Sample static mics & static FWH panels in ONE batched kernel per GPU.
        for (auto& s : sub_states_) {
            if (!s.has_sample_batch) continue;
            s.sample_batch_kernel
                .bind(s.sample_batch_slot_len, n_s)
                .bind(s.sample_batch_slot_mic_h, mic_h_start)
                .bind(s.sample_batch_slot_fwh_r, fwh_r_start)
                .submit();
        }

        // 1B. Sample co-rotating LRF FWH panels (if active) using exact GPU-resident kinematics.
        if (do_fwh && fwh_rotating_ && fwh_in_lrf_) {
            const double first_batch_tau = fwh_batch_taus_[0];
            for (auto& s : sub_states_) {
                if (!s.fwh_use_rotating_lrf || s.fwh_panel_count == 0u) continue;
                s.fwh_sample_lrf_batch_kernel
                    .bind(s.fwh_lrf_slot_len, n_s)
                    .bind(s.fwh_lrf_slot_rstart, fwh_r_start)
                    .bind(s.fwh_lrf_slot_first_tau, first_batch_tau)
                    .submit();
            }
        }

        if (do_mics) {
            mic_chunk_count_ += n_s;
            if (mic_chunk_count_ >= mic_chunk_cap_) {
                drain_microphone_chunk();
            }
        }

        // 2. Integrate all newly ready centered FWH emission steps in ONE batched kernel per GPU.
        if (do_fwh) {
            const std::uint64_t prev_samples = fwh_samples_;
            fwh_samples_ += static_cast<std::uint64_t>(n_s);
            if (fwh_samples_ >= 3u) {
                const std::uint64_t total_ready = fwh_samples_ - 2u;
                const std::uint64_t first_mid_sample = fwh_integrated_steps_ + 1u;
                const std::uint64_t ready_now = (total_ready > fwh_integrated_steps_) ? (total_ready - fwh_integrated_steps_) : 0u;
                if (ready_now > 0u) {
                    const coollbm::core::uint first_mid_slot = static_cast<coollbm::core::uint>(first_mid_sample % kFwhRingCap);
                    const long long first_emit_idx = static_cast<long long>(first_mid_sample);
                    if (fwh_rotating_) {
                        const coollbm::core::uint has_prev = (fwh_integrated_steps_ > 0u) ? 1u : 0u;
                        const std::uint64_t first_eval_sample = (has_prev != 0u) ? (first_mid_sample - 1u) : first_mid_sample;
                        const double first_eval_tau = fwh_first_tau_ + static_cast<double>(first_eval_sample) * dt_emit_;
                        for (auto& s : sub_states_) {
                            if (s.fwh_panel_count == 0u || !s.fwh_use_rotating) continue;
                            s.fwh_integrate_kernel
                                .bind(s.fwh_batch_slot_first_mid, first_mid_slot)
                                .bind(s.fwh_batch_slot_len, static_cast<coollbm::core::uint>(ready_now))
                                .bind(s.fwh_rot_slot_has_prev, has_prev)
                                .bind(s.fwh_rot_slot_first_tau, first_eval_tau)
                                .submit();
                        }
                    } else {
                        for (auto& s : sub_states_) {
                            if (s.fwh_panel_count == 0u) continue;
                            if (s.fwh_use_grouped) {
                                s.fwh_integrate_kernel
                                    .bind(s.fwh_batch_slot_first_mid, first_mid_slot)
                                    .bind(s.fwh_batch_slot_len, static_cast<coollbm::core::uint>(ready_now))
                                    .bind(s.fwh_batch_slot_first_emit, first_emit_idx)
                                    .submit();
                            } else {
                                for (std::uint64_t k = 0u; k < ready_now; ++k) {
                                    const std::uint64_t mid_idx = first_mid_sample + k;
                                    const coollbm::core::uint s_prev = static_cast<coollbm::core::uint>((mid_idx - 1u) % kFwhRingCap);
                                    const coollbm::core::uint s_mid  = static_cast<coollbm::core::uint>(mid_idx % kFwhRingCap);
                                    const coollbm::core::uint s_next = static_cast<coollbm::core::uint>((mid_idx + 1u) % kFwhRingCap);
                                    const std::uint64_t next_idx = mid_idx + 1u;
                                    const double t_next = (next_idx >= prev_samples && (next_idx - prev_samples) < n_s)
                                        ? fwh_batch_taus_[next_idx - prev_samples]
                                        : (fwh_first_tau_ + static_cast<double>(next_idx) * dt_emit_);
                                    const double tau_mid = t_next - dt_emit_;
                                    s.fwh_integrate_kernel
                                        .bind(s.fwh_int_slot_prev, s_prev)
                                        .bind(s.fwh_int_slot_mid, s_mid)
                                        .bind(s.fwh_int_slot_next, s_next)
                                        .bind(s.fwh_int_slot_tau, tau_mid)
                                        .submit();
                                }
                            }
                        }
                    }
                    fwh_integrated_steps_ += ready_now;
                }
            }
        }

        pending_sample_batch_ = 0u;
    }

    void drain_microphone_chunk() {
        if (mic_chunk_count_ == 0u) return;
        for (auto& s : sub_states_) {
            if (!s.mic_global_indices.empty()) s.mic_history.download_async();
            if (!s.lab_lrf_mic_global_indices.empty()) s.lab_lrf_mic_history.download_async();
        }
        // Static / co-rotating microphones (1 unique owning subdomain per mic)
        for (auto& s : sub_states_) {
            if (s.mic_global_indices.empty()) continue;
            s.sub->synchronize();
            const std::uint32_t lcnt = static_cast<std::uint32_t>(s.mic_global_indices.size());
            const Float4* h = s.mic_history.data();
            for (std::uint32_t li = 0u; li < lcnt; ++li) {
                auto& mr = mic_results_[s.mic_global_indices[li]];
                mr.times.reserve(mr.times.size() + mic_chunk_count_);
                mr.p_fluct.reserve(mr.p_fluct.size() + mic_chunk_count_);
                mr.ux.reserve(mr.ux.size() + mic_chunk_count_);
                mr.uy.reserve(mr.uy.size() + mic_chunk_count_);
                mr.uz.reserve(mr.uz.size() + mic_chunk_count_);
                for (std::uint32_t ti = 0u; ti < mic_chunk_count_; ++ti) {
                    const Float4 v = h[static_cast<std::size_t>(ti) * lcnt + li];
                    mr.times.push_back(mic_chunk_times_[ti]);
                    mr.p_fluct.push_back(static_cast<double>(v.x));
                    mr.ux.push_back(static_cast<double>(v.y));
                    mr.uy.push_back(static_cast<double>(v.z));
                    mr.uz.push_back(static_cast<double>(v.w));
                }
            }
        }
        // Dynamic Lab-in-LRF microphones (disjoint ownership across subdomains of an LRF level -> sum across subdomains)
        if (has_any_lab_lrf_mics_) {
            std::unordered_map<std::uint32_t, std::vector<Float4>> merged;
            for (auto& s : sub_states_) {
                if (s.lab_lrf_mic_global_indices.empty()) continue;
                s.sub->synchronize();
                const std::uint32_t dcnt = static_cast<std::uint32_t>(s.lab_lrf_mic_global_indices.size());
                const Float4* h = s.lab_lrf_mic_history.data();
                for (std::uint32_t li = 0u; li < dcnt; ++li) {
                    auto& acc = merged[s.lab_lrf_mic_global_indices[li]];
                    if (acc.empty()) acc.resize(mic_chunk_count_, Float4{0.0f, 0.0f, 0.0f, 0.0f});
                    for (std::uint32_t ti = 0u; ti < mic_chunk_count_; ++ti) {
                        const Float4 v = h[static_cast<std::size_t>(ti) * dcnt + li];
                        acc[ti].x += v.x;
                        acc[ti].y += v.y;
                        acc[ti].z += v.z;
                        acc[ti].w += v.w;
                    }
                }
            }
            for (const auto& kv : merged) {
                auto& mr = mic_results_[kv.first];
                const auto& acc = kv.second;
                mr.times.reserve(mr.times.size() + mic_chunk_count_);
                mr.p_fluct.reserve(mr.p_fluct.size() + mic_chunk_count_);
                mr.ux.reserve(mr.ux.size() + mic_chunk_count_);
                mr.uy.reserve(mr.uy.size() + mic_chunk_count_);
                mr.uz.reserve(mr.uz.size() + mic_chunk_count_);
                for (std::uint32_t ti = 0u; ti < mic_chunk_count_; ++ti) {
                    mr.times.push_back(mic_chunk_times_[ti]);
                    mr.p_fluct.push_back(static_cast<double>(acc[ti].x));
                    mr.ux.push_back(static_cast<double>(acc[ti].y));
                    mr.uy.push_back(static_cast<double>(acc[ti].z));
                    mr.uz.push_back(static_cast<double>(acc[ti].w));
                }
            }
        }
        mic_chunk_count_ = 0u;
        mic_chunk_times_.clear();
    }

    void finalize_microphones(const std::filesystem::path& ac_dir,
                              std::vector<AcousticArtifact>* artifacts) {
        const std::size_t nm = mic_results_.size();
        const std::size_t nt = static_cast<std::size_t>(samples_recorded_);
        // If distributed via MPI, gather local microphone signals to rank 0.
        if (coollbm::mpi_is_distributed() && nt > 0u) {
            std::vector<double> local_p(nm * nt, 0.0);
            std::vector<double> local_ux(nm * nt, 0.0);
            std::vector<double> local_uy(nm * nt, 0.0);
            std::vector<double> local_uz(nm * nt, 0.0);
            for (std::size_t i = 0u; i < nm; ++i) {
                const std::size_t ncopy = std::min(nt, mic_results_[i].p_fluct.size());
                for (std::size_t t = 0u; t < ncopy; ++t) {
                    local_p[i * nt + t] = mic_results_[i].p_fluct[t];
                    local_ux[i * nt + t] = mic_results_[i].ux[t];
                    local_uy[i * nt + t] = mic_results_[i].uy[t];
                    local_uz[i * nt + t] = mic_results_[i].uz[t];
                }
            }
            const int nr = coollbm::mpi_size();
            std::vector<double> all_p, all_ux, all_uy, all_uz;
            if (coollbm::mpi_is_root()) {
                all_p.assign(static_cast<std::size_t>(nr) * nm * nt, 0.0);
                all_ux.assign(static_cast<std::size_t>(nr) * nm * nt, 0.0);
                all_uy.assign(static_cast<std::size_t>(nr) * nm * nt, 0.0);
                all_uz.assign(static_cast<std::size_t>(nr) * nm * nt, 0.0);
            }
            coollbm::mpi_gather_equal_bytes(local_p.data(), nm * nt * sizeof(double), all_p.data());
            coollbm::mpi_gather_equal_bytes(local_ux.data(), nm * nt * sizeof(double), all_ux.data());
            coollbm::mpi_gather_equal_bytes(local_uy.data(), nm * nt * sizeof(double), all_uy.data());
            coollbm::mpi_gather_equal_bytes(local_uz.data(), nm * nt * sizeof(double), all_uz.data());
            if (coollbm::mpi_is_root()) {
                for (std::size_t i = 0u; i < nm; ++i) {
                    mic_results_[i].times.resize(nt);
                    mic_results_[i].p_fluct.assign(nt, 0.0);
                    mic_results_[i].ux.assign(nt, 0.0);
                    mic_results_[i].uy.assign(nt, 0.0);
                    mic_results_[i].uz.assign(nt, 0.0);
                    for (std::size_t t = 0u; t < nt; ++t) {
                        mic_results_[i].times[t] =
                            static_cast<double>(config_.start_step) * scaling_.dt_coarse +
                            static_cast<double>(t) * dt_emit_;
                        for (int r = 0; r < nr; ++r) {
                            const std::size_t idx = (static_cast<std::size_t>(r) * nm + i) * nt + t;
                            mic_results_[i].p_fluct[t] += all_p[idx];
                            mic_results_[i].ux[t] += all_ux[idx];
                            mic_results_[i].uy[t] += all_uy[idx];
                            mic_results_[i].uz[t] += all_uz[idx];
                        }
                    }
                }
            }
        }

        if (!coollbm::mpi_is_root()) return;

        // Compute pure-C++ statistics and Welch spectra per microphone.
        for (auto& m : mic_results_) {
            if (m.p_fluct.empty()) continue;
            if (config_.compute_spectra) {
                m.spectrum = compute_acoustic_spectrum(
                    m.p_fluct, dt_emit_, config_.reference_pressure, config_.welch_segments);
                m.mean_p = m.spectrum.mean_p;
                m.rms_p = m.spectrum.rms_p;
                m.oaspl_db = m.spectrum.oaspl_db;
            } else {
                double sum = 0.0;
                for (double v : m.p_fluct) sum += v;
                m.mean_p = sum / static_cast<double>(m.p_fluct.size());
                double sq = 0.0;
                for (double v : m.p_fluct) sq += (v - m.mean_p) * (v - m.mean_p);
                m.rms_p = std::sqrt(sq / static_cast<double>(m.p_fluct.size()));
                m.oaspl_db = compute_oaspl_db(m.rms_p, config_.reference_pressure);
            }
        }

        // Write per-group microphone time-series & spectrum CSVs.
        std::vector<std::string> group_order;
        std::unordered_map<std::string, std::vector<std::size_t>> by_group;
        for (std::size_t i = 0u; i < mic_results_.size(); ++i) {
            const auto& g = mic_results_[i].info.group_name;
            if (by_group.find(g) == by_group.end()) group_order.push_back(g);
            by_group[g].push_back(i);
        }

        for (const auto& g : group_order) {
            const auto& idxs = by_group[g];
            const std::string slug = sanitize_filename(g);
            const std::filesystem::path ts_path = ac_dir / (output_prefix_ + "_mic_" + slug + ".csv");
            {
                std::ofstream out(ts_path, std::ios::out | std::ios::trunc);
                if (out.is_open()) {
                    out << std::setprecision(10);
                    out << "time,point_index,x,y,z,angle_deg,p_fluct,ux,uy,uz\n";
                    const std::size_t n_t = idxs.empty() ? 0u : mic_results_[idxs[0]].times.size();
                    for (std::size_t ti = 0u; ti < n_t; ++ti) {
                        for (std::size_t idx : idxs) {
                            const auto& m = mic_results_[idx];
                            if (ti >= m.times.size()) continue;
                            out << m.times[ti] << ',' << m.info.index_in_group << ','
                                << m.info.position[0] << ',' << m.info.position[1] << ',' << m.info.position[2] << ','
                                << m.info.angle_deg << ',' << m.p_fluct[ti] << ','
                                << m.ux[ti] << ',' << m.uy[ti] << ',' << m.uz[ti] << '\n';
                        }
                    }
                    if (artifacts) {
                        artifacts->push_back({"acoustics_mic_csv", "csv", ts_path.string(), last_step_, last_time_s_});
                    }
                }
            }
            if (config_.compute_spectra) {
                write_group_spectra(ac_dir, "mic_" + slug, idxs, /*is_fwh=*/false, artifacts);
            }
        }
    }

    void finalize_fwh(const std::filesystem::path& ac_dir,
                      std::vector<AcousticArtifact>* artifacts) {
        const std::uint32_t n_obs = static_cast<std::uint32_t>(expanded_observers_.size());
        const std::size_t total_bins = static_cast<std::size_t>(n_obs) * static_cast<std::size_t>(fwh_obs_bins_);
        std::vector<double> sum_pT(total_bins, 0.0);
        std::vector<double> sum_pL(total_bins, 0.0);

        for (auto& s : sub_states_) {
            if (s.fwh_panel_count == 0u) continue;
            s.fwh_obs_pT.attach_host(false);
            s.fwh_obs_pL.attach_host(false);
            s.fwh_obs_pT.download();
            s.fwh_obs_pL.download();
            const double* pT = s.fwh_obs_pT.data();
            const double* pL = s.fwh_obs_pL.data();
            for (std::size_t k = 0u; k < total_bins; ++k) {
                sum_pT[k] += pT[k];
                sum_pL[k] += pL[k];
            }
        }

        if (coollbm::mpi_is_distributed()) {
            const int nr = coollbm::mpi_size();
            std::vector<double> all_pT, all_pL;
            if (coollbm::mpi_is_root()) {
                all_pT.assign(static_cast<std::size_t>(nr) * total_bins, 0.0);
                all_pL.assign(static_cast<std::size_t>(nr) * total_bins, 0.0);
            }
            coollbm::mpi_gather_equal_bytes(sum_pT.data(), total_bins * sizeof(double), all_pT.data());
            coollbm::mpi_gather_equal_bytes(sum_pL.data(), total_bins * sizeof(double), all_pL.data());
            if (coollbm::mpi_is_root()) {
                std::fill(sum_pT.begin(), sum_pT.end(), 0.0);
                std::fill(sum_pL.begin(), sum_pL.end(), 0.0);
                for (int r = 0; r < nr; ++r) {
                    const std::size_t off = static_cast<std::size_t>(r) * total_bins;
                    for (std::size_t k = 0u; k < total_bins; ++k) {
                        sum_pT[k] += all_pT[off + k];
                        sum_pL[k] += all_pL[off + k];
                    }
                }
            }
        }

        if (!coollbm::mpi_is_root()) return;

        // Export generated FWH integration surface for 3D inspection.
        if (!host_fwh_panels_.empty()) {
            const std::filesystem::path surf_path = ac_dir / (output_prefix_ + "_fwh_surface.vtk");
            if (write_fwh_surface_vtk(surf_path, host_fwh_panels_) && artifacts) {
                artifacts->push_back({"acoustics_surface_vtk", "vtk", surf_path.string(), last_step_, last_time_s_});
            }
        }

        fwh_results_.resize(n_obs);
        const double tau_emit_first = fwh_first_tau_ + dt_emit_;
        const double tau_emit_last = std::max(tau_emit_first, fwh_last_tau_ - dt_emit_);

        for (std::uint32_t oi = 0u; oi < n_obs; ++oi) {
            auto& r = fwh_results_[oi];
            r.info = expanded_observers_[oi];
            r.t0 = obs_t0_[oi];
            r.dt = dt_emit_;
            // Valid overlap window where EVERY panel on the FWH surface has arrived at observer oi:
            r.valid_t_start = tau_emit_first + obs_r_max_[oi] / c0_eff_ + dt_emit_;
            r.valid_t_end   = tau_emit_last + obs_r_min_[oi] / c0_eff_ - dt_emit_;

            const std::size_t base = static_cast<std::size_t>(oi) * static_cast<std::size_t>(fwh_obs_bins_);
            // Trim trailing zero bins beyond tau_emit_last + R_max / c0 + 2*dt
            const double t_end_max = tau_emit_last + obs_r_max_[oi] / c0_eff_ + 2.0 * dt_emit_;
            std::size_t used_bins = static_cast<std::size_t>(
                std::max<long long>(0ll, static_cast<long long>(std::ceil((t_end_max - r.t0) / dt_emit_)) + 1ll));
            used_bins = std::min<std::size_t>(used_bins, fwh_obs_bins_);

            r.times.resize(used_bins);
            r.p_total.resize(used_bins);
            r.p_thickness.resize(used_bins);
            r.p_loading.resize(used_bins);
            r.valid_coverage.resize(used_bins, 0u);

            std::vector<double> valid_sig;
            valid_sig.reserve(used_bins);
            for (std::size_t bi = 0u; bi < used_bins; ++bi) {
                const double t_bin = r.t0 + static_cast<double>(bi) * dt_emit_;
                const double pt = sum_pT[base + bi];
                const double pl = sum_pL[base + bi];
                r.times[bi] = t_bin;
                r.p_thickness[bi] = pt;
                r.p_loading[bi] = pl;
                r.p_total[bi] = pt + pl;
                const bool cov = (fwh_integrated_steps_ >= 3u) &&
                                 (t_bin >= r.valid_t_start) && (t_bin <= r.valid_t_end);
                r.valid_coverage[bi] = cov ? 1u : 0u;
                if (cov) valid_sig.push_back(pt + pl);
            }

            const std::vector<double>& spec_src = (!valid_sig.empty()) ? valid_sig : r.p_total;
            if (!spec_src.empty()) {
                if (config_.compute_spectra) {
                    r.spectrum = compute_acoustic_spectrum(
                        spec_src, dt_emit_, config_.reference_pressure, config_.welch_segments);
                    r.mean_p = r.spectrum.mean_p;
                    r.rms_p = r.spectrum.rms_p;
                    r.oaspl_db = r.spectrum.oaspl_db;
                } else {
                    double sum = 0.0;
                    for (double v : spec_src) sum += v;
                    r.mean_p = sum / static_cast<double>(spec_src.size());
                    double sq = 0.0;
                    for (double v : spec_src) sq += (v - r.mean_p) * (v - r.mean_p);
                    r.rms_p = std::sqrt(sq / static_cast<double>(spec_src.size()));
                    r.oaspl_db = compute_oaspl_db(r.rms_p, config_.reference_pressure);
                }
            }
        }

        // Write per-group FWH observer time-series & spectrum CSVs.
        std::vector<std::string> group_order;
        std::unordered_map<std::string, std::vector<std::size_t>> by_group;
        for (std::size_t i = 0u; i < fwh_results_.size(); ++i) {
            const auto& g = fwh_results_[i].info.group_name;
            if (by_group.find(g) == by_group.end()) group_order.push_back(g);
            by_group[g].push_back(i);
        }

        for (const auto& g : group_order) {
            const auto& idxs = by_group[g];
            const std::string slug = sanitize_filename(g);
            const std::filesystem::path ts_path = ac_dir / (output_prefix_ + "_fwh_" + slug + ".csv");
            {
                std::ofstream out(ts_path, std::ios::out | std::ios::trunc);
                if (out.is_open()) {
                    out << std::setprecision(10);
                    out << "time,observer_index,x,y,z,angle_deg,valid_coverage,p_total,p_thickness,p_loading\n";
                    for (std::size_t idx : idxs) {
                        const auto& o = fwh_results_[idx];
                        for (std::size_t bi = 0u; bi < o.times.size(); ++bi) {
                            out << o.times[bi] << ',' << o.info.index_in_group << ','
                                << o.info.position[0] << ',' << o.info.position[1] << ',' << o.info.position[2] << ','
                                << o.info.angle_deg << ',' << static_cast<int>(o.valid_coverage[bi]) << ','
                                << o.p_total[bi] << ',' << o.p_thickness[bi] << ',' << o.p_loading[bi] << '\n';
                        }
                    }
                    if (artifacts) {
                        artifacts->push_back({"acoustics_fwh_csv", "csv", ts_path.string(), last_step_, last_time_s_});
                    }
                }
            }
            if (config_.compute_spectra) {
                write_group_spectra(ac_dir, "fwh_" + slug, idxs, /*is_fwh=*/true, artifacts);
            }
        }
    }

    void write_group_spectra(const std::filesystem::path& ac_dir,
                             const std::string& tag,
                             const std::vector<std::size_t>& idxs,
                             const bool is_fwh,
                             std::vector<AcousticArtifact>* artifacts) {
        const std::filesystem::path sp_path = ac_dir / (output_prefix_ + "_" + tag + "_spectrum.csv");
        {
            std::ofstream out(sp_path, std::ios::out | std::ios::trunc);
            if (out.is_open()) {
                out << std::setprecision(10);
                out << "receiver_index,label,angle_deg,freq_hz,psd,spl_db\n";
                for (std::size_t idx : idxs) {
                    const auto& info = is_fwh ? fwh_results_[idx].info : mic_results_[idx].info;
                    const auto& sp = is_fwh ? fwh_results_[idx].spectrum : mic_results_[idx].spectrum;
                    if (!sp.valid) continue;
                    for (std::size_t k = 0u; k < sp.freq_hz.size(); ++k) {
                        out << info.index_in_group << ',' << info.label << ',' << info.angle_deg << ','
                            << sp.freq_hz[k] << ',' << sp.psd[k] << ',' << sp.spl_db[k] << '\n';
                    }
                }
                if (artifacts) {
                    artifacts->push_back({"acoustics_spectrum_csv", "csv", sp_path.string(), last_step_, last_time_s_});
                }
            }
        }
        const std::filesystem::path o3_path = ac_dir / (output_prefix_ + "_" + tag + "_oct3.csv");
        {
            std::ofstream out(o3_path, std::ios::out | std::ios::trunc);
            if (out.is_open()) {
                out << std::setprecision(10);
                out << "receiver_index,label,angle_deg,band_freq_hz,spl_db\n";
                for (std::size_t idx : idxs) {
                    const auto& info = is_fwh ? fwh_results_[idx].info : mic_results_[idx].info;
                    const auto& sp = is_fwh ? fwh_results_[idx].spectrum : mic_results_[idx].spectrum;
                    if (!sp.valid) continue;
                    for (std::size_t k = 0u; k < sp.oct3_freq_hz.size(); ++k) {
                        out << info.index_in_group << ',' << info.label << ',' << info.angle_deg << ','
                            << sp.oct3_freq_hz[k] << ',' << sp.oct3_spl_db[k] << '\n';
                    }
                }
                if (artifacts) {
                    artifacts->push_back({"acoustics_oct3_csv", "csv", o3_path.string(), last_step_, last_time_s_});
                }
            }
        }
    }

    void finalize_near_field_volume(const std::filesystem::path& ac_dir,
                                    std::vector<AcousticArtifact>* artifacts) {
        const auto& lb0 = levels_[0];
        const std::uint32_t gnx = field_global_max_[0] - field_global_min_[0] + 1u;
        const std::uint32_t gny = field_global_max_[1] - field_global_min_[1] + 1u;
        const std::uint32_t gnz = field_global_max_[2] - field_global_min_[2] + 1u;
        const std::size_t n_tot = static_cast<std::size_t>(gnx) * static_cast<std::size_t>(gny) * static_cast<std::size_t>(gnz);

        std::vector<float> p_fluct(n_tot, 0.0f);
        std::vector<float> p_mean(n_tot, 0.0f);
        std::vector<float> p_rms(n_tot, 0.0f);
        std::vector<float> oaspl(n_tot, -120.0f);

        const double denom = static_cast<double>(std::max<std::uint64_t>(1u, field_samples_));
        for (auto& s : sub_states_) {
            if (!s.has_field) continue;
            s.field_p_stats.attach_host(false);
            s.field_p_stats.download();
            const Float2* st = s.field_p_stats.data();
            const float* pl = nullptr;
            const float* rho_fin = nullptr;
            const float* t_fin = nullptr;
            if (s.field_roi_mode) {
                s.field_p_last.attach_host(false);
                s.field_p_last.download();
                pl = s.field_p_last.data();
            } else {
                s.sub->fields().density.download();
                rho_fin = s.sub->fields().density.data();
                if (scaling_.compressible_kbc && s.sub->features().temperature_enabled) {
                    s.sub->fields().temperature.download();
                    t_fin = s.sub->fields().temperature.data();
                }
            }
            const auto& placement = s.sub->placement();
            const coollbm::core::uint ex = s.sub->extent(0u);
            const coollbm::core::uint ey = s.sub->extent(1u);
            const coollbm::core::uchar* fl_host = s.sub->fields().flags.data();
            for (coollbm::core::uint lz = 0u; lz < s.roi_nz; ++lz) {
                const coollbm::core::uint z = s.roi_z0 + lz;
                const std::uint32_t gz = static_cast<std::uint32_t>(static_cast<int>(z) + placement.origin[2]) - field_global_min_[2];
                for (coollbm::core::uint ly = 0u; ly < s.roi_ny; ++ly) {
                    const coollbm::core::uint y = s.roi_y0 + ly;
                    const std::uint32_t gy = static_cast<std::uint32_t>(static_cast<int>(y) + placement.origin[1]) - field_global_min_[1];
                    for (coollbm::core::uint lx = 0u; lx < s.roi_nx; ++lx) {
                        const coollbm::core::uint x = s.roi_x0 + lx;
                        const std::uint32_t gx = static_cast<std::uint32_t>(static_cast<int>(x) + placement.origin[0]) - field_global_min_[0];
                        const std::size_t lidx = static_cast<std::size_t>(x) +
                            (static_cast<std::size_t>(y) + static_cast<std::size_t>(z) * ey) * ex;
                        if (fl_host) {
                            const coollbm::core::uchar fl = fl_host[lidx];
                            if ((fl & CELL_BOUNDARY_MASK) == CELL_SOLID ||
                                (fl & CELL_MASKED) != 0u) {
                                continue;
                            }
                        }
                        const std::size_t gidx = static_cast<std::size_t>(gx) +
                            (static_cast<std::size_t>(gy) + static_cast<std::size_t>(gz) * gny) * gnx;
                        const float mean = st[lidx].x;
                        const float m2 = std::max(0.0f, st[lidx].y);
                        const float rms = static_cast<float>(std::sqrt(static_cast<double>(m2) / denom));
                        float p_last_val = mean;
                        if (pl) {
                            p_last_val = pl[lidx];
                        } else if (rho_fin) {
                            const float p_lbm = t_fin ? (rho_fin[lidx] * std::clamp(t_fin[lidx], 0.04f, 0.90f))
                                                      : (rho_fin[lidx] * (1.0f / 3.0f));
                            p_last_val = static_cast<float>((static_cast<double>(p_lbm) - p0_lbm_eff_) * scaling_.p_scale);
                        }
                        p_mean[gidx] = mean;
                        p_fluct[gidx] = p_last_val - mean;
                        p_rms[gidx] = rms;
                        oaspl[gidx] = static_cast<float>(compute_oaspl_db(rms, config_.reference_pressure));
                    }
                }
            }
        }

        if (coollbm::mpi_is_distributed()) {
            const int nr = coollbm::mpi_size();
            std::vector<float> all_pf, all_pm, all_pr;
            if (coollbm::mpi_is_root()) {
                all_pf.assign(static_cast<std::size_t>(nr) * n_tot, 0.0f);
                all_pm.assign(static_cast<std::size_t>(nr) * n_tot, 0.0f);
                all_pr.assign(static_cast<std::size_t>(nr) * n_tot, 0.0f);
            }
            coollbm::mpi_gather_equal_bytes(p_fluct.data(), n_tot * sizeof(float), all_pf.data());
            coollbm::mpi_gather_equal_bytes(p_mean.data(), n_tot * sizeof(float), all_pm.data());
            coollbm::mpi_gather_equal_bytes(p_rms.data(), n_tot * sizeof(float), all_pr.data());
            if (coollbm::mpi_is_root()) {
                std::fill(p_fluct.begin(), p_fluct.end(), 0.0f);
                std::fill(p_mean.begin(), p_mean.end(), 0.0f);
                std::fill(p_rms.begin(), p_rms.end(), 0.0f);
                for (int r = 0; r < nr; ++r) {
                    const std::size_t off = static_cast<std::size_t>(r) * n_tot;
                    for (std::size_t k = 0u; k < n_tot; ++k) {
                        p_fluct[k] += all_pf[off + k];
                        p_mean[k] += all_pm[off + k];
                        p_rms[k] += all_pr[off + k];
                    }
                }
                for (std::size_t k = 0u; k < n_tot; ++k) {
                    oaspl[k] = static_cast<float>(compute_oaspl_db(p_rms[k], config_.reference_pressure));
                }
            }
        }

        if (!coollbm::mpi_is_root()) return;

        const std::array<double, 3> out_origin = {
            lb0.origin_phys[0] + static_cast<double>(field_global_min_[0]) * lb0.dx_phys,
            lb0.origin_phys[1] + static_cast<double>(field_global_min_[1]) * lb0.dx_phys,
            lb0.origin_phys[2] + static_cast<double>(field_global_min_[2]) * lb0.dx_phys
        };
        const std::filesystem::path vtk_path = ac_dir / (output_prefix_ + "_acoustics_field.vtk");
        if (write_acoustics_field_vtk(vtk_path, gnx, gny, gnz, out_origin, lb0.dx_phys, p_fluct, p_mean, p_rms, oaspl)) {
            if (artifacts) {
                AcousticArtifact art;
                art.category = "acoustics_field_vtk";
                art.format = "vtk";
                art.path = vtk_path.string();
                art.step = last_step_;
                art.time_s = last_time_s_;
                art.dimensions = {gnx, gny, gnz};
                art.origin = out_origin;
                art.spacing = lb0.dx_phys;
                artifacts->push_back(std::move(art));
            }
        }
    }

    void write_summary_csv(const std::filesystem::path& ac_dir,
                           std::vector<AcousticArtifact>* artifacts) {
        const std::filesystem::path sum_path = ac_dir / (output_prefix_ + "_acoustics_summary.csv");
        std::ofstream out(sum_path, std::ios::out | std::ios::trunc);
        if (!out.is_open()) return;
        out << std::setprecision(10);
        out << "kind,group,label,index,x,y,z,angle_deg,samples,mean_p,rms_p,oaspl_db,peak_freq_hz,peak_spl_db\n";
        for (const auto& m : mic_results_) {
            out << "near_field_mic," << m.info.group_name << ',' << m.info.label << ',' << m.info.index_in_group << ','
                << m.info.position[0] << ',' << m.info.position[1] << ',' << m.info.position[2] << ','
                << m.info.angle_deg << ',' << m.p_fluct.size() << ','
                << m.mean_p << ',' << m.rms_p << ',' << m.oaspl_db << ','
                << m.spectrum.peak_freq_hz << ',' << m.spectrum.peak_spl_db << '\n';
        }
        for (const auto& o : fwh_results_) {
            out << "far_field_fwh," << o.info.group_name << ',' << o.info.label << ',' << o.info.index_in_group << ','
                << o.info.position[0] << ',' << o.info.position[1] << ',' << o.info.position[2] << ','
                << o.info.angle_deg << ',' << o.p_total.size() << ','
                << o.mean_p << ',' << o.rms_p << ',' << o.oaspl_db << ','
                << o.spectrum.peak_freq_hz << ',' << o.spectrum.peak_spl_db << '\n';
        }
        if (artifacts) {
            artifacts->push_back({"acoustics_summary_csv", "csv", sum_path.string(), last_step_, last_time_s_});
        }
    }

    std::vector<LevelBinding> levels_;
    Config config_;
    ScalingInfo scaling_;
    std::uint64_t total_steps_ = 0u;
    std::filesystem::path case_dir_;
    std::filesystem::path output_dir_;
    std::string output_prefix_;

    bool initialized_ = false;
    bool use_convective_ = false;
    bool field_uses_full_domain_macros_ = false;
    double c0_eff_ = 0.0;
    double p0_lbm_eff_ = 1.0 / 3.0;
    double dt_emit_ = 1.0;

    std::vector<SubdomainState> sub_states_;

    std::vector<ExpandedReceiver> expanded_mics_;
    std::vector<MicrophoneResult> mic_results_;
    std::uint32_t mic_chunk_cap_ = 4096u;
    std::uint32_t mic_chunk_count_ = 0u;
    std::vector<double> mic_chunk_times_;

    std::array<std::uint32_t, 3> field_global_min_ = {0u, 0u, 0u};
    std::array<std::uint32_t, 3> field_global_max_ = {0u, 0u, 0u};
    std::uint64_t field_samples_ = 0u;

    std::vector<HostFwhPanel> host_fwh_panels_;
    std::vector<ExpandedReceiver> expanded_observers_;
    std::vector<double> obs_r_min_;
    std::vector<double> obs_r_max_;
    std::vector<double> obs_t0_;
    std::uint32_t fwh_obs_bins_ = 0u;
    std::uint64_t total_fwh_panels_ = 0u;
    double total_fwh_area_ = 0.0;
    std::uint64_t fwh_samples_ = 0u;
    std::uint64_t fwh_integrated_steps_ = 0u;
    coollbm::core::uint sample_batch_cap_ = kFwhBatchSize;
    coollbm::core::uint pending_sample_batch_ = 0u;
    std::array<double, kFwhBatchSize> fwh_batch_taus_ = {};
    bool has_any_lab_lrf_mics_ = false;
    bool fwh_rotating_ = false;
    bool fwh_in_lrf_ = false;
    int fwh_lrf_level_idx_ = -1;
    int fwh_inertial_level_idx_ = 0;
    double fwh_sample_offset_lu_ = 0.0;
    double fwh_first_tau_ = 0.0;
    double fwh_last_tau_ = 0.0;
    std::vector<FwhObserverResult> fwh_results_;

    std::uint64_t samples_recorded_ = 0u;
    std::uint64_t last_step_ = 0u;
    double last_time_s_ = 0.0;
};

AcousticsRuntime::AcousticsRuntime(std::vector<LevelBinding> levels,
                                   Config config,
                                   ScalingInfo scaling,
                                   const std::uint64_t total_coarse_steps,
                                   std::filesystem::path case_dir,
                                   std::filesystem::path output_dir,
                                   std::string output_prefix)
    : impl_(std::make_unique<Impl>(std::move(levels),
                                   std::move(config),
                                   scaling,
                                   total_coarse_steps,
                                   std::move(case_dir),
                                   std::move(output_dir),
                                   std::move(output_prefix))) {}

AcousticsRuntime::~AcousticsRuntime() = default;

bool AcousticsRuntime::initialize(std::string& error) {
    return impl_->initialize(error);
}

bool AcousticsRuntime::needs_full_domain_pressure_at_step(const std::uint64_t next_coarse_step) const noexcept {
    return impl_->needs_full_domain_pressure_at_step(next_coarse_step);
}

void AcousticsRuntime::sample_step(const std::uint64_t completed_coarse_step) {
    impl_->sample_step(completed_coarse_step);
}

bool AcousticsRuntime::finalize(std::vector<AcousticArtifact>* artifacts) {
    return impl_->finalize(artifacts);
}

RuntimeSummary AcousticsRuntime::summary() const {
    return impl_->summary();
}

const std::vector<MicrophoneResult>& AcousticsRuntime::microphone_results() const {
    return impl_->microphone_results();
}

const std::vector<FwhObserverResult>& AcousticsRuntime::fwh_results() const {
    return impl_->fwh_results();
}

} // namespace coollbm::acoustics
