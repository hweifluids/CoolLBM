#pragma once

// Runtime lattice selections of the CoolLBM solver (deck options) and the
// constants derived from them. They are process-wide settings: a solver
// freezes them at construction, and they cannot change while one exists.
//
//   momentum lattice    D3Q19 / D3Q27
//   collision operator  SRT / TRT / MRT      (JIT-specialized, zero overhead)
//   DDF storage         FP16C / FP16S / FP32
//   temperature lattice D3Q7 / D3Q19
//   subgrid model       Smagorinsky-Lilly configuration
//   wall model          equilibrium wall-stress law, per nesting level

#include "../core/build_features.hpp"
#include "../core/core.hpp"
#include "../core/lattice_units.hpp"
#include "../surface_ibm_config.hpp"

#include <atomic>
#include <cstdint>

enum class Temperature_Lattice : uint {
	Q7 = 7u,
	Q19 = 19u,
	Q27 = 27u
};

// Runtime scalar outlet orientation. Values deliberately match the
// downstream-face convention used by the setup/buffer code.
enum class Temperature_Outlet_Face : int {
	None = 0,
	West = 1,
	East = 2,
	South = 3,
	North = 4
};

bool set_temperature_lattice(Temperature_Lattice lattice);
Temperature_Lattice get_temperature_lattice();
bool set_thermal_lattice_enabled(bool enabled);
bool get_thermal_lattice_enabled();
// Scoped override for whether newly constructed solvers allocate and step the
// thermal lattice (default true for direct solver callers and unit tests).
class Thermal_Lattice_Scope {
public:
	explicit Thermal_Lattice_Scope(bool enabled);
	~Thermal_Lattice_Scope();
	Thermal_Lattice_Scope(const Thermal_Lattice_Scope&) = delete;
	Thermal_Lattice_Scope& operator=(const Thermal_Lattice_Scope&) = delete;
private:
	bool previous_enabled = true;
};
uint get_temperature_set();
uint get_temperature_transfers();
float get_temperature_lattice_cs2();
float get_temperature_tau(const float alpha);
const char* get_temperature_lattice_name();

// Momentum velocity set and DDF storage format, selected from the deck before
// the first solver is created (culbm_velocity_set, culbm_ddf_storage).
enum class Momentum_Lattice : uint {
	Q19 = 19u,
	Q27 = 27u
};
enum class Collision_Operator : uint {
	SRT = 0u, // single-relaxation-time (BGK)
	TRT = 1u, // two-relaxation-time (even/odd relaxation with magic parameter Lambda)
	MRT = 2u, // multi-relaxation-time (Galilean-invariant central-moment MRT)
	KBC = 3u  // Karlin-Bosch-Chikatamarla entropic multi-relaxation-time (N1-N4, C1-C4)
};
enum class KBC_Variant : uint {
	N1 = 0u, // Natural moments: s = {D}         (shear only; fluctuating bulk viscosity)
	N2 = 1u, // Natural moments: s = {D, T}      (shear + trace; fixed bulk viscosity)
	N3 = 2u, // Natural moments: s = {D, Q}      (shear + 3rd-order Q; fluctuating bulk viscosity)
	N4 = 3u, // Natural moments: s = {D, T, Q}   (shear + trace + 3rd-order Q; fixed bulk viscosity)
	C1 = 4u, // Central moments: s = {D}         (co-moving shear only; fluctuating bulk viscosity)
	C2 = 5u, // Central moments: s = {D, T}      (co-moving shear + trace; fixed bulk viscosity)
	C3 = 6u, // Central moments: s = {D, Q}      (co-moving shear + 3rd-order Q; fluctuating bulk viscosity)
	C4 = 7u, // Central moments: s = {D, T, Q}   (co-moving shear + trace + 3rd-order Q; fixed bulk viscosity)
	Auto = 8u // Resolve at kernel selection so switching the compressible mode also updates the default.
};
enum class KBC_Equilibrium : uint {
	Product    = 0u, // Exact 3D tensor-product equilibrium (D3Q27 6th-order / D3Q19 4th-order)
	Entropic   = 1u, // Ansumali-Karlin-Ottinger maximum-entropy product equilibrium (Bosch 2015 Eq. 3)
	Polynomial = 2u  // Standard 2nd-order Hermite/BGK polynomial equilibrium
};
enum class KBC_Fallback_Mode : uint {
	BGK         = 0u, // omega_h = omega (gamma = 2) when <dh|dh> <= denom_eps
	Regularized = 1u  // omega_h = 1.0 (gamma = 1/beta) when <dh|dh> <= denom_eps
};
enum class KBC_Energy_Ghost_Mode : uint {
	BGK         = 0u, // Standard quasi-equilibrium BGK relaxation on total-energy DDF g_i
	Entropic    = 1u, // Relax non-hydrodynamic ghost modes of g_i at local KBC rate omega_h
	Regularized = 2u, // Project non-hydrodynamic ghost modes of g_i to 0 (omega_g = 1.0)
	Hybrid      = 3u  // Hybrid-regularized relaxation: omega_{h,g} = 1 + blend * max(w1 - 1, 0)
};
struct KBC_Configuration {
	KBC_Variant variant = KBC_Variant::Auto;
	KBC_Equilibrium equilibrium = KBC_Equilibrium::Product;
	KBC_Fallback_Mode fallback = KBC_Fallback_Mode::Regularized;
	// Bounds on effective higher-order relaxation rate omega_h = beta * gamma in [0, 2].
	float omega_h_min = 0.0f;
	float omega_h_max = 2.0f;
	// Entropic inner-product denominator floor <dh|dh> below which fallback is used.
	float denom_eps = 1.0e-12f;
	// Optional exact discrete Boltzmann H-theorem Newton-Raphson refinement steps (0 = closed-form).
	uint newton_iters = 0u;
	// Optional single-pass positivity safeguard pulling omega_h toward 1.0 if any f_q' <= 0.
	bool positivity_guard = false;
	// Fully compressible two-population (D3Q27 f_i + D3Q27 total-energy g_i) KBC mode
	// (Saadat, Bosch & Karlin, Phys. Rev. E 99, 013306, 2019).
	bool compressible = false;
	KBC_Variant resolved_variant() const noexcept {
		if(variant != KBC_Variant::Auto) return variant;
		// Leave the stress trace to the entropic relaxation in the two-population model.
		return compressible ? KBC_Variant::N1 : KBC_Variant::N4;
	}
	// Polytropic adiabatic index gamma = c_p / c_v > 1 (1.4 for diatomic air, 5/3 monatomic).
	float adiabatic_gamma = 1.4f;
	// Molecular Prandtl number Pr = c_p * mu / kappa (0.71 for air).
	float prandtl = 0.71f;
	// Reference ambient lattice temperature T_0 (sound speed c_0 = sqrt(gamma * T_0)).
	// Default T_0 = 0.24 keeps D3Q27 1D equilibrium weights positive past Ma = 0.53 with CFL margin to Ma ~ 0.72.
	float reference_temperature = 0.24f;
	// Exact Strang-split 3rd-order diagonal moment correction Phi_i restoring Galilean
	// invariance of the normal stress tensor on standard D3Q27.
	bool cubic_correction = true;
	// Non-hydrodynamic ghost-mode relaxation policy for the total-energy population g_i.
	KBC_Energy_Ghost_Mode energy_ghost = KBC_Energy_Ghost_Mode::Hybrid;
	// Hybrid energy-ghost blend factor theta in [0, 1]: omega_{h,g} = 1 + theta * max(w1 - 1, 0).
	// Hybrid applies this rate to the higher moments of g - H*f, with H the
	// specific total enthalpy. BGK and Regularized operate directly on g.
	float energy_ghost_blend = 0.40f;
	// Dynamic viscosity temperature power-law exponent: mu(T) = mu_0 * (T / T_0)^eta (0 = const mu).
	float viscosity_temp_exponent = 0.0f;
	// Entropic thermal diffusivity coupling coefficient C_alpha >= 0: adds
	// alpha_ent = C_alpha * T * kn^2 / (kn + 0.05) from KBC's higher-order kinetic
	// H-departure kn = min(sqrt(Delta H_h / rho), 1) so smooth waves remain O(Kn^2)
	// exact while shocks/corners receive matched entropic thermal damping (0 = disabled).
	float entropic_thermal_coeff = 1.0f;
	// SI-mode helper: match true physical Mach number M_ref = U_ref / sqrt(gamma * R * T_ref_SI).
	bool match_physical_mach = false;
	// Specific gas constant R [J/(kg*K)] for SI physical sound speed (287.058 for dry air).
	float specific_gas_constant = 287.058f;
};
enum class DDF_Storage : uint {
	FP16C = 0u, // custom 16-bit format, software conversion
	FP16S = 1u, // range-shifted IEEE half, hardware conversion
	FP32 = 2u
};
// Non-shear relaxation rates of the Galilean-invariant Central-Moment MRT
// collision operator (all strictly in (0, 2)).
// Shear-stress moments always relax at s_nu = 1/tau_eff (exact molecular + SGS
// viscosity). Default rates apply acoustic bulk damping (s_e = 1.50) and exact
// conditional central-moment equilibrium projection (s = 1.00) on 3rd/4th/5th/
// 6th-order ghost modes with cumulant/Hermite 4th-order stress coupling, which
// eliminates the short-wave (lambda ~ 2.6 dx) boundary/bulk instability while
// keeping both D3Q19 and D3Q27 unconditionally stable down to tau -> 0.5 under
// FP16C storage at high Re.
struct MRT_Relaxation_Rates {
	float s_e = 1.50f;   // bulk energy mode (acoustic / pressure damping)
	float s_eps = 1.00f; // 4th/6th-order trace even modes
	float s_q = 1.00f;   // 3rd-order energy-flux odd modes
	float s_pi = 1.00f;  // 4th-order deviatoric even modes
	float s_m = 1.00f;   // 3rd/5th-order ghost odd modes
};
bool set_momentum_lattice(Momentum_Lattice lattice);
Momentum_Lattice get_momentum_lattice();
const char* get_momentum_lattice_name();
bool set_collision_operator(Collision_Operator op);
Collision_Operator get_collision_operator();
const char* get_collision_operator_name();
bool set_trt_magic_parameter(float lambda);
float get_trt_magic_parameter();
bool set_mrt_relaxation_rates(const MRT_Relaxation_Rates& rates);
MRT_Relaxation_Rates get_mrt_relaxation_rates();
const char* get_kbc_variant_name(KBC_Variant variant);
const char* get_kbc_equilibrium_name(KBC_Equilibrium equilibrium);
const char* get_kbc_fallback_name(KBC_Fallback_Mode fallback);
const char* get_kbc_energy_ghost_name(KBC_Energy_Ghost_Mode mode);
bool set_kbc_configuration(const KBC_Configuration& configuration);
KBC_Configuration get_kbc_configuration();
bool set_ddf_storage(DDF_Storage storage);
DDF_Storage get_ddf_storage();
const char* get_ddf_storage_name();
uint get_ddf_bytes(); // bytes per stored DDF

enum class Subgrid_Model : uint {
	Smagorinsky = 0u, // local non-equilibrium stress Smagorinsky-Lilly (zero extra memory)
	WALE = 1u,        // Nicoud & Ducros (1999) Wall-Adapting Local Eddy-viscosity (O(y^3) near-wall, 0 in pure shear)
	Vreman = 2u       // Vreman (2004) algebraic velocity-gradient eddy-viscosity (0 in laminar/2D shear)
};
const char* get_subgrid_model_name(Subgrid_Model model);

struct Subgrid_Configuration {
#ifdef SUBGRID
	bool enabled = true;
#else
	bool enabled = false;
#endif
	Subgrid_Model model = Subgrid_Model::Smagorinsky;
	float smagorinsky_constant = 0.173265956f;
	float wale_constant = 0.325f;
	float vreman_constant = 0.07f;
	bool scalar_coupling = true;
	float turbulent_prandtl = 1.0f;
	// -1 selects the local SGS model value. A non-negative
	// value is an LBM-unit constant eddy viscosity for deterministic tests.
	float fixed_eddy_viscosity = -1.0f;

	bool uses_velocity_gradient() const noexcept {
		return enabled && model != Subgrid_Model::Smagorinsky && fixed_eddy_viscosity < 0.0f;
	}
};

struct Subgrid_Statistics {
	double mean_nu_t = 0.0;
	float max_nu_t = 0.0f;
	double mean_rho_nu_t = 0.0;
	float max_rho_nu_t = 0.0f;
	std::uint64_t count = 0u;
	bool valid = false;
};

bool set_subgrid_configuration(const Subgrid_Configuration& configuration);
Subgrid_Configuration get_subgrid_configuration();

// Equilibrium wall-stress model for link-wise CELL_SOLID bounce-back walls. It is
// frozen into the NVRTC source of every subdomain at construction, so it must
// be set before constructing a solver. Roughness lengths are SI metres; a zero
// roughness selects the smooth-wall log law with the molecular viscosity. The
// library default is off so drivers that construct solvers directly (tests,
// validation) keep plain no-slip walls; the production deck defaults it on.
struct Wall_Model_Configuration {
	bool enabled = false;
	float kappa = 0.41f;
	float smooth_wall_B = 5.2f; // smooth log-law intercept, E = exp(kappa*B)
	float z0_ground_m = 0.03f; // upward-facing horizontal faces (ground, roofs)
	float z0_building_m = 0.01f; // vertical and downward-facing faces
	float molecular_nu_m2_s = 1.48E-5f; // smooth-wall law only
	// Lattice rows above upward-facing walls in which the Smagorinsky length
	// is raised to kappa*z_w (near-wall SGS layer); 0 disables the layer.
	uint sgs_layers = 3u;
	// With SurfaceIBM: also wall-model the immersed surfaces (one-sided
	// log-law stress, voxel core kept with free-slip faces); false keeps them
	// no-slip and wall-models only the voxel walls (ground slab, terrain).
	bool surface_ibm = true;
};

// Lattice constants of one solver; derived from the configuration, the global
// Units scale and the active nesting level scope.
struct Wall_Model_Lattice {
	// The retained voxel represents a full lattice control volume. Its velocity
	// can match a wall law no closer than the first halfway-wall sample.
	static constexpr float first_cell_distance_lu = 0.5f;
	bool enabled = false;
	bool ground_only = false; // SurfaceIBM solver (immersed surfaces handled by the runtime)
	bool smooth_h = false, smooth_v = false;
	float cd_h = 0.0f, cd_v = 0.0f; // (kappa/ln(1+d/z0))^2, d = dx/2
	float nu_lbm = 0.0f; // molecular viscosity in lattice units
	float kappa = 0.41f;
	float log_E = 0.0f;
	float re_laminar = 0.0f; // (y+ at the laminar/log intersection)^2
	float cell_size_m = 1.0f;
	float time_step_s = 1.0f;
	bool sgs = false; // near-wall SGS layer active (requires the SGS model)
	float sgs_layers = 0.0f;
	bool ibm = false; // SurfaceIBM surfaces wall-modelled (ground_only solvers)
	float z0_h_lu = 0.0f, z0_v_lu = 0.0f; // roughness lengths in lattice units
	float ibm_retraction_lu = 0.5f; // marker retraction behind the input surface
};

bool set_wall_model_configuration(const Wall_Model_Configuration& configuration);
Wall_Model_Configuration get_wall_model_configuration();
// Resolve lattice constants for a lattice with cell size dx_m and step dt_s.
Wall_Model_Lattice resolve_wall_model_lattice(const Wall_Model_Configuration& configuration,
	const float dx_m, const float dt_s, const bool ground_only);

// Nested CUDA levels refine dx and dt by ratio_to_coarse relative to the global
// Units scale; solvers constructed inside this scope use the level scale.
// Only the global ground slab owns a physical bottom wall; upper slabs set
// has_ground_wall=false so their internal lower nesting ghost is not mistaken
// for a solid ground base by the near-wall SGS column map.
class Wall_Model_Level_Scope {
public:
	explicit Wall_Model_Level_Scope(const float ratio_to_coarse, const bool has_ground_wall=true);
	~Wall_Model_Level_Scope();
	Wall_Model_Level_Scope(const Wall_Model_Level_Scope&) = delete;
	Wall_Model_Level_Scope& operator=(const Wall_Model_Level_Scope&) = delete;
private:
	float previous_ratio = 1.0f;
	bool previous_has_ground_wall = true;
};
float get_wall_model_level_ratio();
bool get_wall_model_level_has_ground();

// For one locally relaxed non-equilibrium collision mode, 1-omega is the
// per-collision eigenvalue. The warning threshold is deliberately diagnostic:
// it marks less than 2% damping per collision, but is not a stability proof.
constexpr float collision_eigenvalue_warning_threshold = 0.98f;
constexpr float trt_magic_parameter = 3.0f/16.0f;

struct Relaxation_Branch_Diagnostic {
	float tau;
	float omega;
	float eigenvalue_magnitude;
	bool valid;
	bool near_marginal;
};

struct TRT_Relaxation_Diagnostic {
	float magic_parameter;
	Relaxation_Branch_Diagnostic plus;
	Relaxation_Branch_Diagnostic minus;
};

Relaxation_Branch_Diagnostic get_relaxation_branch_diagnostic(
	const float tau);
TRT_Relaxation_Diagnostic get_trt_relaxation_diagnostic(
	const float tau_plus);

struct Damping_Configuration {
	bool buffer_nudging_active = false;
	int buffer_n_cells = 1;
	int buffer_downstream_face_id = 0;
	float buffer_inv_tau_lbmu = 0.0f;
	int buffer_nudge_vertical = 0;
	bool top_sponge_active = false;
	int sponge_n_cells = 1;
	float sponge_inv_tau_lbmu = 0.0f;
	int sponge_ref_mode = 0;
};

struct Coriolis_Configuration {
	float omega_x_lbm = 0.0f;
	float omega_y_lbm = 0.0f;
	float omega_z_lbm = 0.0f;
	float f_lbm = 0.0f;
};

void set_damping_configuration(const Damping_Configuration& cfg);
Damping_Configuration get_damping_configuration();
void set_coriolis_configuration(const Coriolis_Configuration& cfg);
Coriolis_Configuration get_coriolis_configuration();
void reset_runtime_field_controls();

// Legacy compatibility globals owned by coollbm_core (solver/lattice_config.cpp).
extern float coriolis_Omegax_lbmu;
extern float coriolis_Omegay_lbmu;
extern float coriolis_Omegaz_lbmu;
extern float coriolis_f_lbmu;
extern bool buffer_nudging_active;
extern int buffer_n_cells;
extern int buffer_downstream_face_id;
extern float buffer_inv_tau_lbmu;
extern int buffer_nudge_vertical;
extern bool top_sponge_active;
extern int sponge_n_cells;
extern float sponge_inv_tau_lbmu;
extern int sponge_ref_mode;

// Scoped override for whether newly constructed solvers compile in moving/
// rotating solid voxel support (default false for zero overhead on static runs).
bool set_moving_solid_voxels_enabled(bool enabled);
bool get_moving_solid_voxels_enabled();
class Moving_Solid_Voxels_Scope {
public:
	explicit Moving_Solid_Voxels_Scope(bool enabled);
	~Moving_Solid_Voxels_Scope();
	Moving_Solid_Voxels_Scope(const Moving_Solid_Voxels_Scope&) = delete;
	Moving_Solid_Voxels_Scope& operator=(const Moving_Solid_Voxels_Scope&) = delete;
private:
	bool previous_enabled = false;
};

// Scoped override for whether newly constructed solvers compile in specular
// free-slip reflection on outer CELL_SOLID|CELL_BOUNDARY_SPEC faces (zero overhead on
// bulk interior cells via out-of-line boundary helper).
bool set_free_slip_boundaries_enabled(bool enabled);
bool get_free_slip_boundaries_enabled();
class Free_Slip_Boundaries_Scope {
public:
	explicit Free_Slip_Boundaries_Scope(bool enabled);
	~Free_Slip_Boundaries_Scope();
	Free_Slip_Boundaries_Scope(const Free_Slip_Boundaries_Scope&) = delete;
	Free_Slip_Boundaries_Scope& operator=(const Free_Slip_Boundaries_Scope&) = delete;
private:
	bool previous_enabled = false;
};

// Scoped override for whether newly constructed solvers compile in the sparse
// sub-cell curved-wall boundary kernels (zero overhead on stream_collide).
bool set_curved_walls_enabled(bool enabled);
bool get_curved_walls_enabled();
class Curved_Walls_Scope {
public:
	explicit Curved_Walls_Scope(bool enabled);
	~Curved_Walls_Scope();
	Curved_Walls_Scope(const Curved_Walls_Scope&) = delete;
	Curved_Walls_Scope& operator=(const Curved_Walls_Scope&) = delete;
private:
	bool previous_enabled = false;
};

// Local Rotating Reference Frame (LRF) configuration compiled into a rotating
// subdomain solver (zero overhead on stationary solvers when disabled).
struct Local_Rotating_Frame_Configuration {
	bool enabled = false;
	float pivot_x_lu = 0.0f;
	float pivot_y_lu = 0.0f;
	float pivot_z_lu = 0.0f;
};
bool set_local_rotating_frame_configuration(const Local_Rotating_Frame_Configuration& cfg);
Local_Rotating_Frame_Configuration get_local_rotating_frame_configuration();
class Local_Rotating_Frame_Scope {
public:
	explicit Local_Rotating_Frame_Scope(const Local_Rotating_Frame_Configuration& cfg);
	~Local_Rotating_Frame_Scope();
	Local_Rotating_Frame_Scope(const Local_Rotating_Frame_Scope&) = delete;
	Local_Rotating_Frame_Scope& operator=(const Local_Rotating_Frame_Scope&) = delete;
private:
	Local_Rotating_Frame_Configuration previous_cfg;
};

namespace coollbm::solver {

// Snapshot of every runtime selection a solver compiles into its kernels and
// sizes its fields with.
struct FeatureSet {
	uint velocity_set = 19u;     // momentum DDFs per cell
	uint face_ddfs = 5u;         // momentum DDFs crossing one subdomain face
	Collision_Operator collision = Collision_Operator::SRT;
	float trt_magic = trt_magic_parameter;
	MRT_Relaxation_Rates mrt_rates;
	KBC_Configuration kbc;
	DDF_Storage storage = DDF_Storage::FP16C;
	uint ddf_bytes = 2u;         // bytes per stored DDF
	bool temperature_enabled = true;
	Temperature_Lattice temperature = Temperature_Lattice::Q7;
	uint temperature_set = 7u;   // thermal DDFs per cell
	uint temperature_face_ddfs = 1u;
	float temperature_cs2 = 0.25f;
	Subgrid_Configuration subgrid;
	surface_ibm::Config surface_ibm;
	Wall_Model_Lattice wall_model;
	bool moving_solid_voxels = false;
	bool free_slip_boundaries = false;
	bool curved_walls = false;
	Local_Rotating_Frame_Configuration local_rotating_frame;

	bool is_kbc_compressible() const noexcept {
		return collision == Collision_Operator::KBC && kbc.compressible;
	}
	bool uses_kbc_cubic_correction() const noexcept {
		return is_kbc_compressible() && kbc.cubic_correction;
	}

	// The current process-wide selections, with the wall model resolved for
	// the active nesting level and the global Units scale.
	static FeatureSet current();
};

// While a solver exists the lattice selections above are locked.
class SelectionLock {
public:
	SelectionLock();
	~SelectionLock();
	SelectionLock(const SelectionLock&) = delete;
	SelectionLock& operator=(const SelectionLock&) = delete;
	static bool held();
};

} // namespace coollbm::solver
