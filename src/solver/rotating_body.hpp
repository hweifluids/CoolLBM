#pragma once

// Rigid-body rotating machinery kinematics and GPU rotating-voxel runtime.
// Shared by both dynamic voxel solids (no-slip moving bounce-back, moving
// equilibrium wall model, and wall-modelled SurfaceIBM solid cores) and
// dynamic rotating SurfaceIBM markers.

#include "../core/core.hpp"
#include "../core/mesh.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace coollbm::solver {

class Solver;

// Rigid-body rotation kinematics in a single solver's lattice units.
struct RotatingBodyKinematics {
	std::uint32_t body_id = 1u;          // 1-based identifier (0 = static)
	float3 pivot_lu{};                   // rotation center in global lattice coordinates
	float3 axis{0.0f, 0.0f, 1.0f};       // unit rotation axis
	float omega_rad_per_step = 0.0f;     // target angular speed (rad / native LBM step)
	float initial_angle_rad = 0.0f;      // initial azimuth phase at step 0 (rad)
	std::uint64_t ramp_steps = 0u;       // smooth half-cosine spin-up steps (0 = impulsive)
	float3 linear_velocity_lu{};         // optional constant translational velocity (lu/step)
	bool has_temperature = false;        // optional Dirichlet temperature on solid voxels
	float temperature_lbm = 1.0f;

	// Exact C^2-continuous analytical integral of the cosine ramp velocity profile.
	void evaluate(const std::uint64_t step, double& angle_rad_out, float& omega_out) const noexcept {
		constexpr double kPi = 3.14159265358979323846;
		constexpr double kTwoPi = 2.0 * kPi;
		const double w0 = static_cast<double>(omega_rad_per_step);
		const double theta0 = static_cast<double>(initial_angle_rad);
		const double s = static_cast<double>(step);
		double theta = theta0;
		double w = w0;
		if (ramp_steps == 0u || step >= ramp_steps) {
			theta = theta0 + w0 * (s - 0.5 * static_cast<double>(ramp_steps));
			w = w0;
		} else {
			const double tr = static_cast<double>(ramp_steps);
			const double phi = kPi * s / tr;
			w = 0.5 * w0 * (1.0 - std::cos(phi));
			theta = theta0 + 0.5 * w0 * (s - (tr / kPi) * std::sin(phi));
		}
		// Wrap modulo 2*pi in double precision so trig stays exact over millions of steps.
		theta = std::fmod(theta, kTwoPi);
		if (theta > kPi) theta -= kTwoPi;
		if (theta < -kPi) theta += kTwoPi;
		angle_rad_out = theta;
		omega_out = static_cast<float>(w);
	}

	static void rodrigues_row_major(const float3& unit_axis, const double angle_rad,
	                                float R[9], float RT[9]) noexcept {
		const double ax = static_cast<double>(unit_axis.x);
		const double ay = static_cast<double>(unit_axis.y);
		const double az = static_cast<double>(unit_axis.z);
		const double len = std::sqrt(ax * ax + ay * ay + az * az);
		const double ux = len > 1.0e-12 ? ax / len : 0.0;
		const double uy = len > 1.0e-12 ? ay / len : 0.0;
		const double uz = len > 1.0e-12 ? az / len : 1.0;
		const double c = std::cos(angle_rad);
		const double s = std::sin(angle_rad);
		const double t = 1.0 - c;
		const double m00 = t * ux * ux + c;
		const double m01 = t * ux * uy - s * uz;
		const double m02 = t * ux * uz + s * uy;
		const double m10 = t * ux * uy + s * uz;
		const double m11 = t * uy * uy + c;
		const double m12 = t * uy * uz - s * ux;
		const double m20 = t * ux * uz - s * uy;
		const double m21 = t * uy * uz + s * ux;
		const double m22 = t * uz * uz + c;
		R[0] = static_cast<float>(m00); R[1] = static_cast<float>(m01); R[2] = static_cast<float>(m02);
		R[3] = static_cast<float>(m10); R[4] = static_cast<float>(m11); R[5] = static_cast<float>(m12);
		R[6] = static_cast<float>(m20); R[7] = static_cast<float>(m21); R[8] = static_cast<float>(m22);
		RT[0] = R[0]; RT[1] = R[3]; RT[2] = R[6];
		RT[3] = R[1]; RT[4] = R[4]; RT[5] = R[7];
		RT[6] = R[2]; RT[7] = R[5]; RT[8] = R[8];
	}
};

// Binary-compatible POD descriptor uploaded to GPU kernels (exact 176 bytes).
// Must match the identical layout in src/device/lbm_kernels.cu & surface_ibm_kernels.cu.
struct RotatingBodyDeviceState {
	float pivot_x = 0.0f, pivot_y = 0.0f, pivot_z = 0.0f;
	float omega_x = 0.0f, omega_y = 0.0f, omega_z = 0.0f;
	float lin_vx = 0.0f, lin_vy = 0.0f, lin_vz = 0.0f;
	float r00 = 1.0f, r01 = 0.0f, r02 = 0.0f;
	float r10 = 0.0f, r11 = 1.0f, r12 = 0.0f;
	float r20 = 0.0f, r21 = 0.0f, r22 = 1.0f;
	float rt00 = 1.0f, rt01 = 0.0f, rt02 = 0.0f;
	float rt10 = 0.0f, rt11 = 1.0f, rt12 = 0.0f;
	float rt20 = 0.0f, rt21 = 0.0f, rt22 = 1.0f;
	float sdf_origin_x = 0.0f, sdf_origin_y = 0.0f, sdf_origin_z = 0.0f;
	float sdf_inv_step = 1.0f;
	uint sdf_nx = 0u, sdf_ny = 0u, sdf_nz = 0u;
	uint flags = 0u; // bit 0: has_temperature
	float temperature_lbm = 1.0f;
	coollbm::core::ulong sdf_offset = 0ull;
	int swept_x0 = 0, swept_y0 = 0, swept_z0 = 0;
	int swept_x1 = -1, swept_y1 = -1, swept_z1 = -1;
};

static_assert(sizeof(RotatingBodyDeviceState) == 176u, "RotatingBodyDeviceState layout mismatch");

struct RotatingVoxelBodyInput {
	RotatingBodyKinematics kinematics;
	const Mesh* mesh_lu = nullptr; // reference mesh at theta = 0 in lattice coordinates
};

struct RotatingCurvedWallConfig {
	bool enabled = false;              // true = 2nd-order moving Bouzidi / Reichardt WM on GPU SDF
	bool wall_model = false;           // false = Mode A Bouzidi no-slip, true = Mode B Reichardt WM
	float exchange_distance_lu = 1.0f; // local off-wall probe offset along outward normal (0.5..1.5 lu)
	float kappa = 0.41f;               // von Karman constant
	float smooth_wall_B = 5.2f;        // smooth log-law intercept (Reichardt C_R)
	float z0_lu = 0.0f;                // optional roughness length in lattice units (0 = smooth)
	float nu_lbm = 1.0f / 6.0f;        // molecular kinematic viscosity in lattice units
};

struct RotatingVoxelReaction {
	bool valid = false;
	float3 force_lu{};
	float3 torque_lu{}; // about global lattice origin (0,0,0), matching SurfaceIBM convention
};

// GPU-accelerated rotating rigid-body voxel runtime (inverse-rotation body-frame
// exact narrow-band analytical 3D SDF, 2nd-order non-equilibrium fresh-fluid refill,
// optional 2nd-order moving curved-wall Bouzidi / Reichardt wall model, hint
// maintenance, and MEM force/torque reduction). Owned by Solver when attached.
class RotatingVoxelRuntime {
public:
	RotatingVoxelRuntime(Solver& solver,
	                     const std::vector<RotatingVoxelBodyInput>& bodies,
	                     const RotatingCurvedWallConfig& curved_cfg = {});
	~RotatingVoxelRuntime();

	RotatingVoxelRuntime(const RotatingVoxelRuntime&) = delete;
	RotatingVoxelRuntime& operator=(const RotatingVoxelRuntime&) = delete;

	// Stamps initial rotating solid flags at `step` before Solver::initialize()
	// or restores exact rotating solid flags after checkpoint resume.
	void apply_state_at_step(std::uint64_t step, bool update_host_flags);

	// Called inside Solver::step() as Stage::rotating_voxels before SurfaceIBM
	// and stream_collide. Advances rotating voxels to `solver.time() + 1`,
	// refills newly uncovered cells, updates local hint bits, applies dynamic
	// moving curved-wall boundary conditions when enabled, and resets MEM.
	void prepare_step();

	// Returns the momentum-exchange reaction force & torque from the latest step.
	RotatingVoxelReaction reaction() const;

	std::uint32_t body_count() const noexcept;
	bool curved_wall_active() const noexcept;
	bool wall_model_active() const noexcept;

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

} // namespace coollbm::solver
