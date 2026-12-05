#include "box_nesting_plan.hpp"

#include <algorithm>
#include <cmath>

namespace coollbm {

bool build_box_nesting_plan(
    const std::array<std::uint32_t, 3>& root_grid,
    const std::array<double, 3>& root_origin_si,
    const double root_dx_si,
    const double root_dt_si,
    const std::array<bool, 3>& periodic_axes,
    const std::vector<BoxRefinementRegion>& boxes,
    BoxNestingPlan& out,
    std::string& error,
    const std::array<std::uint32_t, 3>& gpu_split) {
    out = BoxNestingPlan{};
    if (boxes.empty()) {
        error = "box nesting requires at least one [[nesting.boxes]] region";
        return false;
    }
    if (!(root_dx_si > 0.0) || !(root_dt_si > 0.0)) {
        error = "box nesting requires positive root dx and dt";
        return false;
    }
    for (int a = 0; a < 3; ++a) {
        if (gpu_split[a] == 0u) {
            error = "box nesting requires positive gpu_split along every axis";
            return false;
        }
        if (root_grid[a] < 8u) {
            error = "box nesting requires root grid dimension >= 8 along every axis";
            return false;
        }
        if (root_grid[a] % gpu_split[a] != 0u || root_grid[a] / gpu_split[a] < 2u) {
            error = "box nesting root grid dimension " + std::to_string(root_grid[a]) +
                    " along axis " + std::to_string(a) + " must be divisible by gpu_split[" +
                    std::to_string(a) + "]=" + std::to_string(gpu_split[a]) +
                    " with >= 2 cells per subdomain";
            return false;
        }
    }

    BoxLevelPlan root{};
    root.level_index = 0u;
    root.ratio_to_coarse = 1u;
    root.label = "L0";
    root.resolution = root_grid;
    root.dx_si = root_dx_si;
    root.dt_si = root_dt_si;
    root.origin_si = root_origin_si;
    root.is_physical_face = {true, true, true, true, true, true};
    root.is_periodic_axis = periodic_axes;
    root.phys_lo = {0u, 0u, 0u};
    root.phys_hi = root_grid;
    out.levels.push_back(root);

    for (std::size_t bi = 0u; bi < boxes.size(); ++bi) {
        const BoxRefinementRegion& reg = boxes[bi];
        BoxLevelPlan& parent = out.levels.back();
        const double pdx = parent.dx_si;

        BoxLevelPlan child{};
        child.level_index = static_cast<std::uint32_t>(bi + 1u);
        child.ratio_to_coarse = parent.ratio_to_coarse * 2u;
        child.label = reg.name.empty() ? ("L" + std::to_string(child.level_index)) : reg.name;
        child.dx_si = pdx * 0.5;
        child.dt_si = parent.dt_si * 0.5;

        for (int a = 0; a < 3; ++a) {
            if (!(reg.max_si[a] > reg.min_si[a])) {
                error = "[[nesting.boxes]] #" + std::to_string(bi) +
                        " requires max > min along every axis";
                return false;
            }
            const std::uint32_t split_a = gpu_split[a];
            const bool parent_phys_lo = parent.is_physical_face[2 * a];
            const bool parent_phys_hi = parent.is_physical_face[2 * a + 1];
            const bool parent_per = parent.is_periodic_axis[a];

            const std::uint32_t min_allowed = parent_per ? 0u : (parent_phys_lo ? 1u : 3u);
            const std::uint32_t max_allowed = parent_per ? parent.resolution[a]
                                                         : (parent_phys_hi ? (parent.resolution[a] - 1u)
                                                                           : (parent.resolution[a] - 3u));
            if (max_allowed <= min_allowed + 3u) {
                error = "[[nesting.boxes]] #" + std::to_string(bi) +
                        ": parent level '" + parent.label + "' is too narrow along axis " + std::to_string(a);
                return false;
            }

            const double rel_lo = (reg.min_si[a] - parent.origin_si[a]) / pdx;
            const double rel_hi = (reg.max_si[a] - parent.origin_si[a]) / pdx;

            const bool touch_lo = !parent_per && parent_phys_lo && (rel_lo <= 1.5);
            const bool touch_hi = !parent_per && parent_phys_hi && (rel_hi >= static_cast<double>(parent.resolution[a]) - 1.5);
            const bool full_per = parent_per && (rel_lo <= 0.5) && (rel_hi >= static_cast<double>(parent.resolution[a]) - 0.5);

            std::uint32_t c0 = 0u;
            std::uint32_t c1 = 0u;
            if (full_per) {
                c0 = 0u;
                c1 = parent.resolution[a];
                child.is_periodic_axis[a] = true;
                child.is_physical_face[2 * a] = true;
                child.is_physical_face[2 * a + 1] = true;
                child.ghost_lo[a] = 0u;
                child.ghost_hi[a] = 0u;
            } else {
                const std::uint32_t lo_internal_min = parent_per ? 0u : (parent_phys_lo ? 2u : 3u);
                const std::uint32_t hi_internal_max = parent_per ? parent.resolution[a]
                                                                 : (parent_phys_hi ? (parent.resolution[a] - 2u)
                                                                                   : (parent.resolution[a] - 3u));

                if (touch_lo) {
                    c0 = 1u;
                    child.is_physical_face[2 * a] = true;
                } else {
                    const long long snap0 = static_cast<long long>(std::floor(rel_lo));
                    c0 = static_cast<std::uint32_t>(std::clamp<long long>(
                        snap0, static_cast<long long>(lo_internal_min), static_cast<long long>(max_allowed - 4u)));
                    child.is_physical_face[2 * a] = false;
                }

                if (touch_hi) {
                    c1 = parent.resolution[a] - 1u;
                    child.is_physical_face[2 * a + 1] = true;
                } else {
                    const long long snap1 = static_cast<long long>(std::ceil(rel_hi));
                    c1 = static_cast<std::uint32_t>(std::clamp<long long>(
                        snap1, static_cast<long long>(c0 + 4u), static_cast<long long>(hi_internal_max)));
                    child.is_physical_face[2 * a + 1] = false;
                }

                if (c1 < c0 + 4u) {
                    error = "[[nesting.boxes]] #" + std::to_string(bi) +
                            " collapsed to fewer than 4 parent cells along axis " + std::to_string(a);
                    return false;
                }

                // Multi-GPU / MPI alignment: child.resolution[a] = 2 * (c1 - c0 + 1)
                // must be an exact multiple of split_a with at least 2 interior cells
                // per subdomain (resolution >= 2 * split_a, ideally >= 4 * split_a).
                if (split_a > 1u) {
                    const std::uint32_t w_mod = (split_a % 2u == 0u) ? (split_a / 2u) : split_a;
                    const std::uint32_t min_half_res = std::max<std::uint32_t>(5u, split_a * 2u);
                    const std::uint32_t lo_bound = touch_lo ? 1u : lo_internal_min;
                    const std::uint32_t hi_bound = touch_hi ? (parent.resolution[a] - 1u) : hi_internal_max;
                    const std::uint32_t max_half_res = (hi_bound >= lo_bound) ? (hi_bound - lo_bound + 1u) : 0u;

                    std::uint32_t half_res = (c1 - c0) + 1u;
                    std::uint32_t target = std::max(half_res, min_half_res);
                    const std::uint32_t rem = target % w_mod;
                    if (rem != 0u) target += (w_mod - rem);
                    if (target > max_half_res) {
                        // Fall back to largest valid multiple <= max_half_res.
                        target = (max_half_res / w_mod) * w_mod;
                    }
                    const std::uint32_t hard_min_half = std::max<std::uint32_t>(5u, split_a);
                    if (target < hard_min_half || target > max_half_res) {
                        error = "[[nesting.boxes]] #" + std::to_string(bi) +
                                " cannot align child resolution along axis " + std::to_string(a) +
                                " to gpu_split[" + std::to_string(a) + "]=" + std::to_string(split_a) +
                                " within parent bounds (max span " + std::to_string(max_half_res) +
                                " parent cells)";
                        return false;
                    }
                    if (target > half_res) {
                        std::uint32_t add = target - half_res;
                        // Expand symmetrically toward unlocked sides while keeping coplanar faces pinned.
                        while (add > 0u) {
                            bool progressed = false;
                            if (!touch_hi && c1 < hi_bound && add > 0u) { ++c1; --add; progressed = true; }
                            if (!touch_lo && c0 > lo_bound && add > 0u) { --c0; --add; progressed = true; }
                            if (!progressed) break;
                        }
                    } else if (target < half_res) {
                        std::uint32_t sub = half_res - target;
                        while (sub > 0u) {
                            bool progressed = false;
                            if (!touch_hi && c1 > c0 + 4u && sub > 0u) { --c1; --sub; progressed = true; }
                            if (!touch_lo && c1 > c0 + 4u && sub > 0u) { ++c0; --sub; progressed = true; }
                            if (!progressed) break;
                        }
                    }
                    if (((2u * (c1 - c0 + 1u)) % split_a) != 0u || (2u * (c1 - c0 + 1u)) / split_a < 2u) {
                        error = "[[nesting.boxes]] #" + std::to_string(bi) +
                                " (with pinned physical boundary faces) cannot satisfy gpu_split[" +
                                std::to_string(a) + "]=" + std::to_string(split_a) +
                                " along axis " + std::to_string(a);
                        return false;
                    }
                }

                child.is_periodic_axis[a] = false;
                child.ghost_lo[a] = 1u;
                child.ghost_hi[a] = 1u;
            }

            child.parent_min[a] = c0;
            child.parent_max[a] = c1;
            child.phys_lo[a] = child.ghost_lo[a];
            child.phys_hi[a] = child.ghost_lo[a] + 2u * (c1 - c0);
            child.resolution[a] = child.phys_hi[a] + child.ghost_hi[a];
            child.origin_si[a] = parent.origin_si[a] +
                                 static_cast<double>(c0) * pdx -
                                 static_cast<double>(child.ghost_lo[a]) * child.dx_si;
        }

        parent.has_child = true;
        parent.child_min = child.parent_min;
        parent.child_max = child.parent_max;
        out.levels.push_back(child);
    }

    return true;
}

} // namespace coollbm
