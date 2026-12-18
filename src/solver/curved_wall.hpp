#pragma once

// Sub-cell curved-wall boundary engine (CurvedWallRuntime):
//   - Mode A (No-Slip / Resolved): 2nd-order Bouzidi (2001) interpolated
//     bounce-back with Galilean-invariant moving/tangential wall velocity.
//   - Mode B (High-Re Wall-Modelled): off-lattice fluid-only trilinear probe,
//     C^inf-smooth Reichardt (1951) universal wall law (or rough log law),
//     momentum exchange (MEM) with an independent wall-stress estimate.
//
// Runs as a sparse pre-stream_collide stage on boundary cells only (~0.1% of
// grid), writing directly into exclusive Esoteric-Pull incoming solid-link
// slots so bulk stream_collide incurs 0% register or bandwidth overhead.

#include "rotating_body.hpp"
#include "../core/core.hpp"
#include "../core/mesh.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace coollbm::solver {

class Solver;

enum class Curved_Wall_Mode : uint {
	Auto = 0u,      // follows Wall_Model_Configuration::enabled
	Bouzidi = 1u,   // 2nd-order Bouzidi interpolated no-slip (+ tangential velocity)
	WallModel = 2u  // off-lattice Reichardt / rough log-law curved wall model
};

enum class Curved_Wall_Pressure_Integration : uint {
	GaussLinks = 0u,
	StlExact = 1u, // exact facet area and first moments, interpolated fluid pressure
	StlTangent = 2u, // also correct the tangential centroid of the pressure stencil
	MomentumBalance = 3u // total from reflected links, Gauss pressure for comparison
};

struct Curved_Wall_Configuration {
	bool enabled = false;
	Curved_Wall_Mode mode = Curved_Wall_Mode::Auto;
	float exchange_distance_lu = 1.5f; // off-wall probe distance along outward normal (lu)
	float kappa = 0.41f;               // von Karman constant
	float smooth_wall_B = 5.2f;        // smooth log-law intercept (matches Reichardt C_R)
	float z0_m = 0.0f;                 // optional roughness length in SI metres (0 = smooth)
	Curved_Wall_Pressure_Integration pressure_integration = Curved_Wall_Pressure_Integration::MomentumBalance;
	bool confined_bounce_back = false; // preserve mass and energy in unresolved stationary gaps
	float friction_length_m = 0.0f; // positive enables smooth flat-plate transition estimate for reported loads
	float transition_re = 5.e5f;
	// Set by the caller from the active level, including full-span refinements.
	std::array<bool, 3> periodic_axes{};
};

// Binary-compatible POD descriptor for per-body tangential surface velocity
// evaluated dynamically on the GPU (exact 64 bytes). Must match curved_wall_kernels.cu.
struct CurvedWallBodyDeviceState {
	float pivot_x = 0.0f, pivot_y = 0.0f, pivot_z = 0.0f;
	float omega_x = 0.0f, omega_y = 0.0f, omega_z = 0.0f;
	float lin_vx = 0.0f, lin_vy = 0.0f, lin_vz = 0.0f;
	float z0_lu = 0.0f;
	uint use_wall_model = 0u;
	uint flags = 0u; // bit 0: has_motion
	float friction_length_lu = 0.0f, transition_re = 0.0f, pad2 = 0.0f, pad3 = 0.0f;
};
static_assert(sizeof(CurvedWallBodyDeviceState) == 64u, "CurvedWallBodyDeviceState layout mismatch");

// Compact per-boundary-cell descriptor (exact 152 bytes, 8-byte aligned).
// Must match the identical layout in src/device/curved_wall_kernels.cu.
struct CurvedWallCellDeviceDesc {
	coollbm::core::ulong cell = 0ull;
	float wx = 0.0f, wy = 0.0f, wz = 0.0f;
	float nx = 0.0f, ny = 0.0f, nz = 0.0f;
	float h_n = 0.5f;
	float y_ex = 2.0f;
	uint link_begin = 0u;
	ushort link_count = 0u;
	ushort body_index = 0u;
	ushort probe_count = 0u;
	ushort balance_index = 0u; // independent of the body that owns this cut
	// Bits 0..6: wall model, confined, balance, planar pairs, facet normals, unresolved edge, close plane.
	// Bits 7..8: shared tangent of complete cut triplets (0 none, 1 x, 2 y, 3 z).
	uint flags = 0u;
	float probe_weights[8] = {};
	coollbm::core::ulong probe_cells[8] = {};
};
static_assert(sizeof(CurvedWallCellDeviceDesc) == 152u, "CurvedWallCellDeviceDesc layout mismatch");

struct CurvedWallBodyInput {
	const Mesh* mesh_lu = nullptr;       // static reference mesh in global lattice coordinates
	RotatingBodyKinematics kinematics;   // optional tangential velocity (pivot, axis, omega, ramp, lin_v)
	bool has_motion = false;             // true if omega != 0 or linear_velocity != 0
	bool override_wall_model = false;
	bool use_wall_model = false;
	float z0_lu = 0.0f;                  // roughness length in lattice units (0 = smooth)
};

struct CurvedWallReaction {
	// Preserve precision until the global moment is shifted to its reference point.
	struct Vector { double x, y, z; };
	bool valid = false;
	Vector force_lu{};
	Vector torque_lu{}; // about global lattice origin (0,0,0), matching SurfaceIBM & RotatingVoxel convention
	bool has_breakdown = false;
	Vector force_pressure_lu{};
	Vector torque_pressure_lu{};
	Vector force_friction_lu{};
	Vector torque_friction_lu{};
	Vector force_mem_lu{};
	Vector torque_mem_lu{};
	// Link impulse minus the independent pressure + shear + sublayer estimate.
	Vector force_gap_lu{};
	Vector torque_gap_lu{};
	// Sampled compressible gap terms in CSV order: pressure quadrature,
	// tangential equilibrium, normal-velocity increment, non-equilibrium less shear.
	struct Load { Vector force, torque; };
	Load gap_terms_lu[4]{};
	Load midpoint_pressure_lu{}; // separate linear pressure estimate, excluded from the gap
	// Open-face pressure, advection, total microscopic flux and stored momentum.
	Load control_volume_lu[4]{};
	bool has_gap_terms = false;
	double wm_alpha_sum = 0.0;
	double wm_cell_count = 0.0;
	double wm_yplus_sum = 0.0;
	double wm_area_lu = 0.0;
	Vector force_friction_raw_lu{};
	Vector torque_friction_raw_lu{};
};

struct CurvedWallStatistics {
	std::uint64_t boundary_cells = 0u;
	std::uint64_t solid_links = 0u;
	std::uint64_t probe_cells = 0u;
	bool wall_model_active = false;
};

class CurvedWallRuntime {
public:
	CurvedWallRuntime(Solver& solver,
	                  const Curved_Wall_Configuration& config,
	                  const std::vector<CurvedWallBodyInput>& bodies,
	                  float nu_lbm,
	                  float dx_m);
	~CurvedWallRuntime();

	CurvedWallRuntime(const CurvedWallRuntime&) = delete;
	CurvedWallRuntime& operator=(const CurvedWallRuntime&) = delete;

	// Called inside Solver::initialize() right after flags halo exchange and
	// bake_flag_hints(). Builds per-subdomain curved-wall tables on the exact
	// voxelized lattice and clears CELL_RT_WALL_ADJ on owned boundary cells so
	// staircase apply_wall_model_core does not double-handle them.
	void on_initialize();

	// Called inside Solver::step() as Stage::curved_walls right before
	// Stage::stream_collide. Updates body velocities, reconstructs solid-link
	// incoming populations into Esoteric-Pull slots, and accumulates MEM force.
	void prepare_step();

	// Called after checkpoint resume to sync dynamic body velocities.
	void on_checkpoint_restore(std::uint64_t step);

	// Re-apply curved-wall runtime flag hints after any post-init bake_flag_hints().
	void reapply_flag_hints();

	// Runners can skip the load reduction on unobserved steps. Enabled by
	// default for direct callers. reaction() is invalid after a skipped step.
	void set_collect_reaction(bool collect);

	// Hydrodynamic reaction from the latest step and its wall-stress audit.
	CurvedWallReaction reaction() const;

	CurvedWallStatistics statistics() const;
	bool wall_model_active() const noexcept;

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

} // namespace coollbm::solver
