#pragma once

// Cylindrical Sliding-Mesh Local Rotating Reference Frame (LRF) bridge.
//
// Couples a stationary outer Cartesian level (Parent, lab frame) with a nested
// 2:1 finer rotating cylindrical subdomain (Child, local rotating frame) across
// single-GPU (zero-copy direct VRAM), local multi-GPU (P2P async), and
// multi-node MPI (CUDA-aware GPU-direct or pinned-host fallback).
//
// Geometry and donor shells are static across all rotation angles theta in
// [0, 2*pi). Push-down (Parent -> Child) packs and exchanges the Parent donor
// shell once per coarse step and reuses it on both fine substeps at theta(t_P)
// and theta(t_P + dt_C). Pull-up (Child -> Parent) uses conservative 2x2x2
// anti-aliased super-cell restriction when Child subdomains have even extents,
// with exact Dupuis-Chopard stress scaling and closed-form Guo LRF de-shift.

#include "box_nesting_plan.hpp"
#include "solver/solver.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace coollbm {

struct SlidingLrfKinematicsState {
    double theta_rad = 0.0;
    double omega_rad_s = 0.0;
    double alpha_rad_s2 = 0.0;
};

// Evaluates C^2 quintic-ramped rotation angle, angular velocity, and angular
// acceleration at continuous physical time `time_si` (seconds).
SlidingLrfKinematicsState evaluate_sliding_lrf_kinematics(
    const SlidingLrfSpec& spec,
    double time_si) noexcept;

// Computes row-major 3x3 Rodrigues rotation matrix R(axis, theta) mapping
// LRF vectors to lab-frame vectors: v_lab = R * v_lrf.
std::array<double, 9> sliding_lrf_rotation_matrix(
    const std::array<double, 3>& unit_axis,
    double theta_rad) noexcept;

// Tags Child cells outside the sliding cylinder C(R_c, s_min, s_max) as
// CELL_MASKED and Parent cells inside the overlapping inner hole
// H(R_c - 2.5*dx_P, s_min + 2.5*dx_P, s_max - 2.5*dx_P) as CELL_MASKED.
void mark_sliding_lrf_host_flags(
    const BoxLevelPlan& parent_plan,
    coollbm::solver::Solver& parent,
    const BoxLevelPlan& child_plan,
    coollbm::solver::Solver& child);

class SlidingLrfBridge {
public:
    SlidingLrfBridge();
    ~SlidingLrfBridge();
    SlidingLrfBridge(SlidingLrfBridge&&) noexcept;
    SlidingLrfBridge& operator=(SlidingLrfBridge&&) noexcept;
    SlidingLrfBridge(const SlidingLrfBridge&) = delete;
    SlidingLrfBridge& operator=(const SlidingLrfBridge&) = delete;

    bool initialize(const BoxLevelPlan& parent_plan,
                    coollbm::solver::Solver& parent,
                    const BoxLevelPlan& child_plan,
                    coollbm::solver::Solver& child,
                    std::string& error);

    // Parent -> Child coupling before Child substep 0 or 1.
    // Updates Child solver LRF omega/alpha for the upcoming fine step at
    // midpoint time (time_si + 0.5*dt_C), exchanges Parent donor shell once on
    // substep == 0, and populates Child ghost incoming DDFs + SGS velocities at
    // theta(time_si).
    void push_down(std::uint32_t substep, double child_step_start_time_si);

    // Child -> Parent coupling after both fine substeps complete (Child at
    // child_end_time_si = parent_start_time_si + parent_dt_si).
    void pull_up(double child_end_time_si);

    // Populates both WALE/Vreman SGS ping-pong velocity buffers on interface
    // ghost cells at initial or checkpoint-resumed time `time_si`.
    void sync_initial_sgs_ghosts(double time_si);

    // Checks asynchronous device status flags for non-finite values.
    bool verify_status(std::string& error);

    // Current lab-from-LRF 3x3 rotation matrix at `time_si`.
    std::array<double, 9> rotation_matrix_at(double time_si) const noexcept;

    std::uint64_t child_ghost_count() const noexcept;
    std::uint64_t parent_ghost_count() const noexcept;
    std::uint64_t parent_donor_count() const noexcept;
    std::uint64_t child_donor_count() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace coollbm
