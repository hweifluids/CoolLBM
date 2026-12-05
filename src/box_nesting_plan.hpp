#pragma once

// CPU-only 3D local box-refinement snapping and layout planner (Rohde et al. 2006).
// Shared between the CUDA solver (src/box_nesting.cpp) and the Qt6/VTK GUI
// (coollbm_gui_deck) with zero CUDA header dependencies.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace coollbm {

struct BoxRefinementRegion {
    std::string name;
    std::array<double, 3> min_si = {0.0, 0.0, 0.0};
    std::array<double, 3> max_si = {0.0, 0.0, 0.0};
};

struct BoxLevelPlan {
    std::uint32_t level_index = 0u;
    std::uint32_t ratio_to_coarse = 1u;
    std::string label;
    std::array<std::uint32_t, 3> resolution = {0u, 0u, 0u};
    double dx_si = 1.0;
    double dt_si = 1.0;
    std::array<double, 3> origin_si = {0.0, 0.0, 0.0};

    // Faces: 0=-x, 1=+x, 2=-y, 3=+y, 4=-z, 5=+z.
    // True when the face lies on the global outer physical boundary.
    std::array<bool, 6> is_physical_face = {true, true, true, true, true, true};
    // True when the box spans the entire periodic parent axis.
    std::array<bool, 3> is_periodic_axis = {false, false, false};

    // Relationship to parent (valid when level_index > 0):
    // Half-open parent cell range [parent_min, parent_max) covered by this level's
    // physical cells [phys_lo, phys_hi).
    std::array<std::uint32_t, 3> parent_min = {0u, 0u, 0u};
    std::array<std::uint32_t, 3> parent_max = {0u, 0u, 0u};
    std::array<std::uint32_t, 3> ghost_lo = {0u, 0u, 0u};
    std::array<std::uint32_t, 3> ghost_hi = {0u, 0u, 0u};
    std::array<std::uint32_t, 3> phys_lo = {0u, 0u, 0u};
    std::array<std::uint32_t, 3> phys_hi = {0u, 0u, 0u};

    // Relationship to immediate child (valid when has_child == true):
    // Parent cells in [child_min, child_max) are tagged CELL_GAS (skipped by
    // coarse stream_collide) and replaced by the finer level.
    bool has_child = false;
    std::array<std::uint32_t, 3> child_min = {0u, 0u, 0u};
    std::array<std::uint32_t, 3> child_max = {0u, 0u, 0u};

    std::uint64_t cell_count() const noexcept {
        return static_cast<std::uint64_t>(resolution[0]) *
               static_cast<std::uint64_t>(resolution[1]) *
               static_cast<std::uint64_t>(resolution[2]);
    }
};

struct BoxNestingPlan {
    std::vector<BoxLevelPlan> levels;

    bool valid() const noexcept { return levels.size() >= 2u; }
    std::size_t level_count() const noexcept { return levels.size(); }
};

// Snaps user-specified 3D refinement boxes onto a valid nested chain of 2:1
// parent-aligned boxes with coplanar physical boundary planes. When `gpu_split`
// has components > 1, every level's resolution along axis a is snapped to an
// exact multiple of `gpu_split[a]` (with >= 2 cells per subdomain) so multi-GPU
// and multi-node MPI decompositions never truncate any nested box level.
bool build_box_nesting_plan(
    const std::array<std::uint32_t, 3>& root_grid,
    const std::array<double, 3>& root_origin_si,
    double root_dx_si,
    double root_dt_si,
    const std::array<bool, 3>& periodic_axes,
    const std::vector<BoxRefinementRegion>& boxes,
    BoxNestingPlan& out,
    std::string& error,
    const std::array<std::uint32_t, 3>& gpu_split = {1u, 1u, 1u});

} // namespace coollbm
