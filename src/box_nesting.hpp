#pragma once

// General-purpose 3D local box-refinement volumetric nesting (Rohde et al. 2006).
//
// Supports arbitrary chains of nested isotropic 2:1 3D refinement boxes
// (L0 full coarse domain > L1 2x box > L2 4x box > ...) across single-GPU
// (zero-copy direct VRAM), local multi-GPU (P2P async), and multi-node MPI
// (CUDA-aware GPU-direct or pinned-host sparse exchange), with exact 3D mass-,
// momentum-, and thermal-energy-conserving volumetric DDF transfer across all
// 6 internal faces, 12 edges, and 8 corners, coplanar physical boundary
// inheritance, and WALE/Vreman velocity-gradient SGS ghost synchronization.

#include "box_nesting_plan.hpp"
#include "sliding_lrf.hpp"
#include "solver/solver.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace coollbm {

// Tags the child-covered interior [child_min, child_max) on a parent solver's
// local host flags as CELL_MASKED, and tags internal ghost faces on a child solver's
// local host flags as CELL_MASKED (leaving coplanar physical boundary faces untouched).
void mark_box_nesting_host_flags(
    const BoxLevelPlan& plan,
    coollbm::solver::Solver& solver);

// Volumetric Rohde (2006) bridge between adjacent levels L and L+1.
// Uses zero-copy direct-VRAM kernels on single GPU, and exact sparse donor/partial
// transfer edges on multi-GPU and multi-node MPI decompositions.
class BoxVolumetricBridge {
public:
    BoxVolumetricBridge();
    ~BoxVolumetricBridge();
    BoxVolumetricBridge(BoxVolumetricBridge&&) noexcept;
    BoxVolumetricBridge& operator=(BoxVolumetricBridge&&) noexcept;
    BoxVolumetricBridge(const BoxVolumetricBridge&) = delete;
    BoxVolumetricBridge& operator=(const BoxVolumetricBridge&) = delete;

    bool initialize(const BoxLevelPlan& parent_plan,
                    coollbm::solver::Solver& parent,
                    const BoxLevelPlan& child_plan,
                    coollbm::solver::Solver& child,
                    std::string& error);

    void push_down(std::uint32_t substep);
    void stage_s0();
    void apply_s1();
    void sync_initial_sgs_ghosts();
    bool verify_status(std::string& error);

    std::uint64_t fine_bc_cell_count() const noexcept;
    std::uint64_t coarse_outer_cell_count() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Optional per-level hook invoked right before a level advances one step at
// physical time `time_si` (used e.g. for von Karman synthetic turbulence inlet).
using BoxLevelBeforeStepHook = std::function<void(std::size_t level_index, coollbm::solver::Solver& solver, double time_si)>;

// Recursive 2:1 subcycling scheduler for an arbitrary chain of 3D nested boxes.
class BoxNestedScheduler {
public:
    BoxNestedScheduler(const BoxNestingPlan& plan,
                       std::vector<coollbm::solver::Solver*> solvers);
    ~BoxNestedScheduler();

    void set_level_before_step_hook(BoxLevelBeforeStepHook hook);

    bool initialize(std::string& error);
    void restore_clock(std::uint64_t coarse_step);
    bool advance_one_coarse_step(std::string& error);
    bool finish(std::string& error);

    std::uint64_t coarse_step_count() const noexcept { return coarse_step_count_; }
    double physical_time_si() const noexcept { return physical_time_si_; }
    const BoxNestingPlan& plan() const noexcept { return plan_; }
    const std::vector<coollbm::solver::Solver*>& solvers() const noexcept { return solvers_; }
    const SlidingLrfBridge* sliding_bridge(const std::size_t index) const noexcept {
        return index < sliding_bridges_.size() ? sliding_bridges_[index].get() : nullptr;
    }

private:
    void advance_recursive(std::size_t level_index, bool final_common_time, double level_time_si);

    BoxNestingPlan plan_;
    std::vector<coollbm::solver::Solver*> solvers_;
    std::vector<BoxVolumetricBridge> bridges_;
    std::vector<std::unique_ptr<SlidingLrfBridge>> sliding_bridges_;
    BoxLevelBeforeStepHook before_step_hook_;
    bool initialized_ = false;
    std::uint64_t coarse_step_count_ = 0u;
    double physical_time_si_ = 0.0;
};

} // namespace coollbm
