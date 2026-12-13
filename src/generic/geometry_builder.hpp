#pragma once

#include "deck.hpp"
#include "core/mesh.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace coollbm::solver {
class Solver;
}

namespace coollbm::generic {

struct BuiltGeometryItem {
    const GeometrySpec* spec = nullptr;
    std::unique_ptr<Mesh> mesh_lu; // triangle mesh in coarse lattice coordinates
    float3 center_lu{};
    float3 velocity_lu{};
    float3 angular_velocity_lu{};
    bool is_rotating = false;
    float3 rotation_center_lu{};
    float3 rotation_axis{0.0f, 0.0f, 1.0f};
    float omega_lu = 0.0f; // signed rad/coarse-step along rotation_axis
    double initial_angle_rad = 0.0;
    std::uint64_t ramp_steps = 0u;
    uchar cell_flag = CELL_SOLID;
    bool use_surface_ibm = false;
    bool use_curved_wall = false;
    bool use_moving_curved_wall = false;
    bool needs_moving_voxels = false;
};

struct BuiltGeometrySet {
    std::vector<BuiltGeometryItem> items;
    // Combined solid mesh in coarse lattice coordinates (all solid items; used for
    // aerodynamic reference area and diagnostics).
    std::unique_ptr<Mesh> combined_solid_mesh_lu;
    std::unique_ptr<Mesh> combined_ibm_mesh_lu;
    // Static-only subsets (excluding rotating items) for static rasterization / static IBM.
    std::unique_ptr<Mesh> combined_static_solid_mesh_lu;
    std::unique_ptr<Mesh> combined_static_ibm_mesh_lu;
    bool has_rotating_geometries = false;
    bool needs_moving_solid_voxels = false;
    bool has_curved_wall_geometries = false;
    bool has_moving_curved_wall_geometries = false;
};

// Converts physical/deck coordinates into coarse lattice coordinates where
// cell (i,j,k) has center at origin + (i+0.5, j+0.5, k+0.5)*dx -> lattice (i,j,k).
inline float3 phys_to_lattice(const std::array<double, 3>& p,
                              const std::array<double, 3>& origin,
                              const double dx) noexcept {
    return float3(
        static_cast<float>((p[0] - origin[0]) / dx - 0.5),
        static_cast<float>((p[1] - origin[1]) / dx - 0.5),
        static_cast<float>((p[2] - origin[2]) / dx - 0.5));
}

// Builds watertight outward-oriented triangle meshes in coarse lattice
// coordinates for all [[geometry]] entries in `deck`.
bool build_geometries(const CoolLBMDeck& deck,
                      BuiltGeometrySet& out,
                      std::string& error);

// Apply each level's geometries on the local subdomains. On a parent level
// skip meshes wholly contained in the finer region.
void voxelize_geometries(coollbm::solver::Solver& solver,
                         const CoolLBMDeck& deck,
                         const BuiltGeometrySet& geometries,
                         const std::function<bool(const BuiltGeometryItem&)>& covered_by_child = {});

} // namespace coollbm::generic
