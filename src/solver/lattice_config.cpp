#include "lattice_config.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

Units units; // global solver scale (SI <-> lattice)

float coriolis_Omegax_lbmu = 0.0f;
float coriolis_Omegay_lbmu = 0.0f;
float coriolis_Omegaz_lbmu = 0.0f;
float coriolis_f_lbmu = 0.0f;
bool buffer_nudging_active = false;
int buffer_n_cells = 1;
int buffer_downstream_face_id = 0;
float buffer_inv_tau_lbmu = 0.0f;
int buffer_nudge_vertical = 0;
bool top_sponge_active = false;
int sponge_n_cells = 1;
float sponge_inv_tau_lbmu = 0.0f;
int sponge_ref_mode = 0;

void set_damping_configuration(const Damping_Configuration& cfg) {
	buffer_nudging_active = cfg.buffer_nudging_active;
	buffer_n_cells = cfg.buffer_n_cells;
	buffer_downstream_face_id = cfg.buffer_downstream_face_id;
	buffer_inv_tau_lbmu = cfg.buffer_inv_tau_lbmu;
	buffer_nudge_vertical = cfg.buffer_nudge_vertical;
	top_sponge_active = cfg.top_sponge_active;
	sponge_n_cells = cfg.sponge_n_cells;
	sponge_inv_tau_lbmu = cfg.sponge_inv_tau_lbmu;
	sponge_ref_mode = cfg.sponge_ref_mode;
}

Damping_Configuration get_damping_configuration() {
	Damping_Configuration cfg;
	cfg.buffer_nudging_active = buffer_nudging_active;
	cfg.buffer_n_cells = buffer_n_cells;
	cfg.buffer_downstream_face_id = buffer_downstream_face_id;
	cfg.buffer_inv_tau_lbmu = buffer_inv_tau_lbmu;
	cfg.buffer_nudge_vertical = buffer_nudge_vertical;
	cfg.top_sponge_active = top_sponge_active;
	cfg.sponge_n_cells = sponge_n_cells;
	cfg.sponge_inv_tau_lbmu = sponge_inv_tau_lbmu;
	cfg.sponge_ref_mode = sponge_ref_mode;
	return cfg;
}

void set_coriolis_configuration(const Coriolis_Configuration& cfg) {
	coriolis_Omegax_lbmu = cfg.omega_x_lbm;
	coriolis_Omegay_lbmu = cfg.omega_y_lbm;
	coriolis_Omegaz_lbmu = cfg.omega_z_lbm;
	coriolis_f_lbmu = cfg.f_lbm;
}

Coriolis_Configuration get_coriolis_configuration() {
	Coriolis_Configuration cfg;
	cfg.omega_x_lbm = coriolis_Omegax_lbmu;
	cfg.omega_y_lbm = coriolis_Omegay_lbmu;
	cfg.omega_z_lbm = coriolis_Omegaz_lbmu;
	cfg.f_lbm = coriolis_f_lbmu;
	return cfg;
}

void reset_runtime_field_controls() {
	set_damping_configuration(Damping_Configuration{});
	set_coriolis_configuration(Coriolis_Configuration{});
}

namespace {

Temperature_Lattice temperature_lattice = Temperature_Lattice::Q7;
bool thermal_lattice_enabled = true;
Momentum_Lattice momentum_lattice = Momentum_Lattice::Q19;
#ifdef COOLLBM_USE_TRT
Collision_Operator collision_operator = Collision_Operator::TRT;
#else
Collision_Operator collision_operator = Collision_Operator::SRT;
#endif
float trt_magic_setting = trt_magic_parameter;
MRT_Relaxation_Rates mrt_relaxation_rates;
KBC_Configuration kbc_configuration;
#ifdef COOLLBM_DISABLE_FP16C
DDF_Storage ddf_storage = DDF_Storage::FP32;
#else
DDF_Storage ddf_storage = DDF_Storage::FP16C;
#endif
Subgrid_Configuration subgrid_configuration;
Wall_Model_Configuration wall_model_configuration;
float wall_model_level_ratio = 1.0f;
bool wall_model_level_has_ground = true;
bool moving_solid_voxels_enabled = false;
#ifdef FREE_SLIP_BOUNDARIES
bool free_slip_boundaries_enabled = true;
#else
bool free_slip_boundaries_enabled = false;
#endif
bool curved_walls_enabled = false;
Local_Rotating_Frame_Configuration local_rotating_frame_cfg;
std::atomic_uint live_solvers{0u};

bool selections_locked() {
	return live_solvers.load(std::memory_order_acquire)>0u;
}

} // namespace

const char* get_subgrid_model_name(const Subgrid_Model model) {
	switch(model) {
	case Subgrid_Model::WALE: return "WALE";
	case Subgrid_Model::Vreman: return "Vreman";
	default: return "Smagorinsky";
	}
}

bool set_subgrid_configuration(
	const Subgrid_Configuration& configuration) {
	if(configuration.model!=Subgrid_Model::Smagorinsky &&
	   configuration.model!=Subgrid_Model::WALE &&
	   configuration.model!=Subgrid_Model::Vreman) return false;
	const bool valid_fixed =
		configuration.fixed_eddy_viscosity==-1.0f ||
		(std::isfinite(configuration.fixed_eddy_viscosity) &&
		 configuration.fixed_eddy_viscosity>=0.0f);
	if(!std::isfinite(configuration.smagorinsky_constant) ||
	   configuration.smagorinsky_constant<0.0f ||
	   !std::isfinite(configuration.wale_constant) ||
	   configuration.wale_constant<0.0f ||
	   !std::isfinite(configuration.vreman_constant) ||
	   configuration.vreman_constant<0.0f ||
	   !std::isfinite(configuration.turbulent_prandtl) ||
	   configuration.turbulent_prandtl<=0.0f || !valid_fixed) return false;
	const float prefactor = 18.0f*std::sqrt(2.0f)*
		configuration.smagorinsky_constant*
		configuration.smagorinsky_constant;
	const float scalar_tau_factor = 1.0f/
		(3.0f*configuration.turbulent_prandtl*(1.0f/4.0f));
	if(!std::isfinite(prefactor) || !std::isfinite(scalar_tau_factor) ||
	   (configuration.fixed_eddy_viscosity>=0.0f &&
	    !std::isfinite(3.0f*configuration.fixed_eddy_viscosity))) return false;
	const bool changes =
		configuration.enabled!=subgrid_configuration.enabled ||
		configuration.model!=subgrid_configuration.model ||
		configuration.smagorinsky_constant!=
			subgrid_configuration.smagorinsky_constant ||
		configuration.wale_constant!=
			subgrid_configuration.wale_constant ||
		configuration.vreman_constant!=
			subgrid_configuration.vreman_constant ||
		configuration.scalar_coupling!=
			subgrid_configuration.scalar_coupling ||
		configuration.turbulent_prandtl!=
			subgrid_configuration.turbulent_prandtl ||
		configuration.fixed_eddy_viscosity!=
			subgrid_configuration.fixed_eddy_viscosity;
	if(!changes) return true;
	if(selections_locked()) return false;
	subgrid_configuration = configuration;
	return true;
}

Subgrid_Configuration get_subgrid_configuration() {
	return subgrid_configuration;
}

bool set_wall_model_configuration(
	const Wall_Model_Configuration& configuration) {
	if(!std::isfinite(configuration.kappa) || configuration.kappa<=0.0f ||
	   configuration.kappa>1.0f ||
	   !std::isfinite(configuration.smooth_wall_B) ||
	   !std::isfinite(configuration.z0_ground_m) ||
	   configuration.z0_ground_m<0.0f ||
	   !std::isfinite(configuration.z0_building_m) ||
	   configuration.z0_building_m<0.0f ||
	   !std::isfinite(configuration.molecular_nu_m2_s) ||
	   configuration.molecular_nu_m2_s<=0.0f ||
	   configuration.sgs_layers>64u) return false;
	const bool changes =
		configuration.enabled!=wall_model_configuration.enabled ||
		configuration.kappa!=wall_model_configuration.kappa ||
		configuration.smooth_wall_B!=wall_model_configuration.smooth_wall_B ||
		configuration.z0_ground_m!=wall_model_configuration.z0_ground_m ||
		configuration.z0_building_m!=wall_model_configuration.z0_building_m ||
		configuration.molecular_nu_m2_s!=
			wall_model_configuration.molecular_nu_m2_s ||
		configuration.sgs_layers!=wall_model_configuration.sgs_layers ||
		configuration.surface_ibm!=wall_model_configuration.surface_ibm;
	if(!changes) return true;
	if(selections_locked()) return false;
	wall_model_configuration = configuration;
	return true;
}

Wall_Model_Configuration get_wall_model_configuration() {
	return wall_model_configuration;
}

Wall_Model_Lattice resolve_wall_model_lattice(
	const Wall_Model_Configuration& configuration,
	const float dx_m, const float dt_s, const bool ground_only) {
	Wall_Model_Lattice lattice;
	lattice.enabled = configuration.enabled;
	lattice.ground_only = ground_only;
	lattice.kappa = configuration.kappa;
	lattice.cell_size_m = dx_m;
	lattice.time_step_s = dt_s;
	if(!configuration.enabled) return lattice;
	if(!(std::isfinite(dx_m) && dx_m>0.0f && std::isfinite(dt_s) && dt_s>0.0f)) {
		throw std::invalid_argument(
			"wall model requires a positive finite lattice cell size and time step");
	}
	// Halfway bounce-back places the wall half a cell below the first node.
	const double d = Wall_Model_Lattice::first_cell_distance_lu*(double)dx_m;
	const double kappa = (double)configuration.kappa;
	const auto drag = [&](const double z0) {
		const double l = std::log1p(d/z0);
		return (float)((kappa/l)*(kappa/l));
	};
	lattice.smooth_h = !(configuration.z0_ground_m>0.0f);
	lattice.smooth_v = !(configuration.z0_building_m>0.0f);
	lattice.cd_h = lattice.smooth_h ? 0.0f : drag((double)configuration.z0_ground_m);
	lattice.cd_v = lattice.smooth_v ? 0.0f : drag((double)configuration.z0_building_m);
	lattice.ibm = ground_only && configuration.surface_ibm;
	lattice.z0_h_lu = lattice.smooth_h ? 0.0f : (float)((double)configuration.z0_ground_m/(double)dx_m);
	lattice.z0_v_lu = lattice.smooth_v ? 0.0f : (float)((double)configuration.z0_building_m/(double)dx_m);
	lattice.nu_lbm = (float)((double)configuration.molecular_nu_m2_s*
		(double)dt_s/((double)dx_m*(double)dx_m));
	lattice.log_E = (float)(kappa*(double)configuration.smooth_wall_B);
	// y+ where u+=y+ meets u+=ln(E*y+)/kappa; Re_d=u*d/nu equals y+^2 there.
	double y = 11.0;
	for(int iteration=0; iteration<200; ++iteration)
		y = ((double)lattice.log_E+std::log(y))/kappa;
	lattice.re_laminar = (float)(y*y);
	const Subgrid_Configuration subgrid = get_subgrid_configuration();
	lattice.sgs = configuration.sgs_layers>0u && subgrid.enabled &&
		subgrid.model==Subgrid_Model::Smagorinsky &&
		subgrid.fixed_eddy_viscosity<0.0f;
	lattice.sgs_layers = lattice.sgs ? (float)configuration.sgs_layers : 0.0f;
	if(!(std::isfinite(lattice.cd_h) && std::isfinite(lattice.cd_v) &&
	     std::isfinite(lattice.nu_lbm) && lattice.nu_lbm>0.0f &&
	     std::isfinite(lattice.re_laminar) && lattice.re_laminar>1.0f)) {
		throw std::invalid_argument("wall model lattice constants are not finite");
	}
	return lattice;
}

Wall_Model_Level_Scope::Wall_Model_Level_Scope(const float ratio_to_coarse, const bool has_ground_wall) {
	if(!(std::isfinite(ratio_to_coarse) && ratio_to_coarse>0.0f)) {
		throw std::invalid_argument("wall model level ratio must be positive");
	}
	previous_ratio = wall_model_level_ratio;
	previous_has_ground_wall = wall_model_level_has_ground;
	wall_model_level_ratio = ratio_to_coarse;
	wall_model_level_has_ground = has_ground_wall;
}

Wall_Model_Level_Scope::~Wall_Model_Level_Scope() {
	wall_model_level_ratio = previous_ratio;
	wall_model_level_has_ground = previous_has_ground_wall;
}

float get_wall_model_level_ratio() {
	return wall_model_level_ratio;
}

bool get_wall_model_level_has_ground() {
	return wall_model_level_has_ground;
}

bool set_temperature_lattice(const Temperature_Lattice lattice) {
	if(lattice!=Temperature_Lattice::Q7 &&
	   lattice!=Temperature_Lattice::Q19 &&
	   lattice!=Temperature_Lattice::Q27) return false;
	if(selections_locked() && lattice!=temperature_lattice) return false;
	temperature_lattice = lattice;
	return true;
}
Temperature_Lattice get_temperature_lattice() {
	return temperature_lattice;
}
bool set_thermal_lattice_enabled(const bool enabled) {
	if(selections_locked() && enabled!=thermal_lattice_enabled) return false;
	thermal_lattice_enabled = enabled;
	return true;
}
bool get_thermal_lattice_enabled() {
	return thermal_lattice_enabled;
}
Thermal_Lattice_Scope::Thermal_Lattice_Scope(const bool enabled) {
	previous_enabled = thermal_lattice_enabled;
	thermal_lattice_enabled = enabled;
}
Thermal_Lattice_Scope::~Thermal_Lattice_Scope() {
	thermal_lattice_enabled = previous_enabled;
}
uint get_temperature_set() {
	return static_cast<uint>(temperature_lattice);
}
uint get_temperature_transfers() {
	if(temperature_lattice==Temperature_Lattice::Q27) return 9u;
	return temperature_lattice==Temperature_Lattice::Q19 ? 5u : 1u;
}
float get_temperature_lattice_cs2() {
	return (temperature_lattice==Temperature_Lattice::Q19 ||
	        temperature_lattice==Temperature_Lattice::Q27)
		? 1.0f/3.0f : 1.0f/4.0f;
}
float get_temperature_tau(const float alpha) {
	return 0.5f+alpha/get_temperature_lattice_cs2();
}
const char* get_temperature_lattice_name() {
	if(temperature_lattice==Temperature_Lattice::Q27) return "D3Q27";
	return temperature_lattice==Temperature_Lattice::Q19
		? "D3Q19" : "D3Q7";
}
bool set_momentum_lattice(const Momentum_Lattice lattice) {
	if(lattice!=Momentum_Lattice::Q19 && lattice!=Momentum_Lattice::Q27) return false;
	if(selections_locked() && lattice!=momentum_lattice) return false;
	momentum_lattice = lattice;
	return true;
}
Momentum_Lattice get_momentum_lattice() {
	return momentum_lattice;
}
const char* get_momentum_lattice_name() {
	return momentum_lattice==Momentum_Lattice::Q27 ? "D3Q27" : "D3Q19";
}
bool set_collision_operator(const Collision_Operator op) {
	if(op!=Collision_Operator::SRT && op!=Collision_Operator::TRT &&
	   op!=Collision_Operator::MRT && op!=Collision_Operator::KBC) return false;
	if(selections_locked() && op!=collision_operator) return false;
	collision_operator = op;
	return true;
}
Collision_Operator get_collision_operator() {
	return collision_operator;
}
const char* get_collision_operator_name() {
	switch(collision_operator) {
	case Collision_Operator::TRT: return "TRT";
	case Collision_Operator::MRT: return "MRT";
	case Collision_Operator::KBC: return "KBC";
	default: return "SRT";
	}
}
bool set_trt_magic_parameter(const float lambda) {
	if(!std::isfinite(lambda) || lambda<=0.0f) return false;
	if(selections_locked() && lambda!=trt_magic_setting) return false;
	trt_magic_setting = lambda;
	return true;
}
float get_trt_magic_parameter() {
	return trt_magic_setting;
}
bool set_mrt_relaxation_rates(const MRT_Relaxation_Rates& rates) {
	const auto valid_rate = [](const float s) {
		return std::isfinite(s) && s>0.0f && s<2.0f;
	};
	if(!valid_rate(rates.s_e) || !valid_rate(rates.s_eps) || !valid_rate(rates.s_q) ||
	   !valid_rate(rates.s_pi) || !valid_rate(rates.s_m)) return false;
	const bool changes =
		rates.s_e!=mrt_relaxation_rates.s_e ||
		rates.s_eps!=mrt_relaxation_rates.s_eps ||
		rates.s_q!=mrt_relaxation_rates.s_q ||
		rates.s_pi!=mrt_relaxation_rates.s_pi ||
		rates.s_m!=mrt_relaxation_rates.s_m;
	if(!changes) return true;
	if(selections_locked()) return false;
	mrt_relaxation_rates = rates;
	return true;
}
MRT_Relaxation_Rates get_mrt_relaxation_rates() {
	return mrt_relaxation_rates;
}
const char* get_kbc_variant_name(const KBC_Variant variant) {
	switch(variant) {
	case KBC_Variant::N1: return "N1";
	case KBC_Variant::N2: return "N2";
	case KBC_Variant::N3: return "N3";
	case KBC_Variant::N4: return "N4";
	case KBC_Variant::C1: return "C1";
	case KBC_Variant::C2: return "C2";
	case KBC_Variant::C3: return "C3";
	case KBC_Variant::C4: return "C4";
	case KBC_Variant::Auto: return "auto";
	default: return "N4";
	}
}
const char* get_kbc_equilibrium_name(const KBC_Equilibrium equilibrium) {
	switch(equilibrium) {
	case KBC_Equilibrium::Entropic: return "entropic";
	case KBC_Equilibrium::Polynomial: return "polynomial";
	default: return "product";
	}
}
const char* get_kbc_fallback_name(const KBC_Fallback_Mode fallback) {
	switch(fallback) {
	case KBC_Fallback_Mode::BGK: return "bgk";
	default: return "regularized";
	}
}
const char* get_kbc_energy_ghost_name(const KBC_Energy_Ghost_Mode mode) {
	switch(mode) {
	case KBC_Energy_Ghost_Mode::BGK: return "bgk";
	case KBC_Energy_Ghost_Mode::Entropic: return "entropic";
	case KBC_Energy_Ghost_Mode::Regularized: return "regularized";
	default: return "hybrid";
	}
}
bool set_kbc_configuration(const KBC_Configuration& configuration) {
	const uint v = static_cast<uint>(configuration.variant);
	const uint e = static_cast<uint>(configuration.equilibrium);
	const uint fb = static_cast<uint>(configuration.fallback);
	const uint eg = static_cast<uint>(configuration.energy_ghost);
	if(v > static_cast<uint>(KBC_Variant::Auto) ||
	   e > static_cast<uint>(KBC_Equilibrium::Polynomial) ||
	   fb > static_cast<uint>(KBC_Fallback_Mode::Regularized) ||
	   eg > static_cast<uint>(KBC_Energy_Ghost_Mode::Hybrid)) return false;
	if(!std::isfinite(configuration.omega_h_min) || !std::isfinite(configuration.omega_h_max) ||
	   configuration.omega_h_min < 0.0f || configuration.omega_h_max > 2.0f ||
	   configuration.omega_h_min > configuration.omega_h_max) return false;
	if(!std::isfinite(configuration.denom_eps) || configuration.denom_eps <= 0.0f) return false;
	if(configuration.newton_iters > 16u) return false;
	if(!std::isfinite(configuration.adiabatic_gamma) ||
	   configuration.adiabatic_gamma <= 1.001f || configuration.adiabatic_gamma > 2.5f) return false;
	if(!std::isfinite(configuration.prandtl) ||
	   configuration.prandtl < 0.05f || configuration.prandtl > 10.0f) return false;
	if(!std::isfinite(configuration.reference_temperature) ||
	   configuration.reference_temperature < 0.08f || configuration.reference_temperature > 0.45f) return false;
	if(!std::isfinite(configuration.energy_ghost_blend) ||
	   configuration.energy_ghost_blend < 0.0f || configuration.energy_ghost_blend > 1.0f) return false;
	if(!std::isfinite(configuration.viscosity_temp_exponent) ||
	   configuration.viscosity_temp_exponent < 0.0f || configuration.viscosity_temp_exponent > 1.5f) return false;
	if(!std::isfinite(configuration.entropic_thermal_coeff) ||
	   configuration.entropic_thermal_coeff < 0.0f || configuration.entropic_thermal_coeff > 5.0f) return false;
	if(!std::isfinite(configuration.specific_gas_constant) ||
	   configuration.specific_gas_constant <= 0.0f) return false;
	const bool changes =
		configuration.variant != kbc_configuration.variant ||
		configuration.equilibrium != kbc_configuration.equilibrium ||
		configuration.fallback != kbc_configuration.fallback ||
		configuration.omega_h_min != kbc_configuration.omega_h_min ||
		configuration.omega_h_max != kbc_configuration.omega_h_max ||
		configuration.denom_eps != kbc_configuration.denom_eps ||
		configuration.newton_iters != kbc_configuration.newton_iters ||
		configuration.positivity_guard != kbc_configuration.positivity_guard ||
		configuration.compressible != kbc_configuration.compressible ||
		configuration.adiabatic_gamma != kbc_configuration.adiabatic_gamma ||
		configuration.prandtl != kbc_configuration.prandtl ||
		configuration.reference_temperature != kbc_configuration.reference_temperature ||
		configuration.cubic_correction != kbc_configuration.cubic_correction ||
		configuration.energy_ghost != kbc_configuration.energy_ghost ||
		configuration.energy_ghost_blend != kbc_configuration.energy_ghost_blend ||
		configuration.viscosity_temp_exponent != kbc_configuration.viscosity_temp_exponent ||
		configuration.entropic_thermal_coeff != kbc_configuration.entropic_thermal_coeff ||
		configuration.match_physical_mach != kbc_configuration.match_physical_mach ||
		configuration.specific_gas_constant != kbc_configuration.specific_gas_constant;
	if(!changes) return true;
	if(selections_locked()) return false;
	kbc_configuration = configuration;
	return true;
}
KBC_Configuration get_kbc_configuration() {
	return kbc_configuration;
}
bool set_ddf_storage(const DDF_Storage storage) {
	if(storage!=DDF_Storage::FP16C && storage!=DDF_Storage::FP16S && storage!=DDF_Storage::FP32) return false;
	if(selections_locked() && storage!=ddf_storage) return false;
	ddf_storage = storage;
	return true;
}
DDF_Storage get_ddf_storage() {
	return ddf_storage;
}
const char* get_ddf_storage_name() {
	return ddf_storage==DDF_Storage::FP16S ? "FP16S" : ddf_storage==DDF_Storage::FP16C ? "FP16C" : "FP32";
}
uint get_ddf_bytes() {
	return ddf_storage==DDF_Storage::FP32 ? 4u : 2u;
}

Relaxation_Branch_Diagnostic get_relaxation_branch_diagnostic(
	const float tau) {
	Relaxation_Branch_Diagnostic diagnostic{};
	diagnostic.tau = tau;
	diagnostic.valid = std::isfinite(tau)&&tau!=0.0f;
	if(!diagnostic.valid) {
		diagnostic.omega = std::numeric_limits<float>::quiet_NaN();
		diagnostic.eigenvalue_magnitude =
			std::numeric_limits<float>::quiet_NaN();
		return diagnostic;
	}
	diagnostic.omega = 1.0f/tau;
	diagnostic.eigenvalue_magnitude =
		std::fabs(1.0f-diagnostic.omega);
	diagnostic.valid = std::isfinite(diagnostic.omega)&&
		std::isfinite(diagnostic.eigenvalue_magnitude);
	diagnostic.near_marginal = diagnostic.valid&&
		diagnostic.eigenvalue_magnitude>
			collision_eigenvalue_warning_threshold;
	return diagnostic;
}

TRT_Relaxation_Diagnostic get_trt_relaxation_diagnostic(
	const float tau_plus) {
	TRT_Relaxation_Diagnostic diagnostic{};
	const float lambda = trt_magic_setting;
	diagnostic.magic_parameter = lambda;
	diagnostic.plus = get_relaxation_branch_diagnostic(tau_plus);
	const float denominator = tau_plus-0.5f;
	const float tau_minus = std::isfinite(denominator)&&denominator>0.0f
		? 0.5f+lambda/denominator
		: std::numeric_limits<float>::quiet_NaN();
	diagnostic.minus = get_relaxation_branch_diagnostic(tau_minus);
	return diagnostic;
}

bool set_moving_solid_voxels_enabled(const bool enabled) {
	if(selections_locked() && enabled!=moving_solid_voxels_enabled) return false;
	moving_solid_voxels_enabled = enabled;
	return true;
}
bool get_moving_solid_voxels_enabled() {
	return moving_solid_voxels_enabled;
}
Moving_Solid_Voxels_Scope::Moving_Solid_Voxels_Scope(const bool enabled) {
	previous_enabled = moving_solid_voxels_enabled;
	moving_solid_voxels_enabled = enabled;
}
Moving_Solid_Voxels_Scope::~Moving_Solid_Voxels_Scope() {
	moving_solid_voxels_enabled = previous_enabled;
}

bool set_free_slip_boundaries_enabled(const bool enabled) {
	if(selections_locked() && enabled!=free_slip_boundaries_enabled) return false;
	free_slip_boundaries_enabled = enabled;
	return true;
}
bool get_free_slip_boundaries_enabled() {
	return free_slip_boundaries_enabled;
}
Free_Slip_Boundaries_Scope::Free_Slip_Boundaries_Scope(const bool enabled) {
	previous_enabled = free_slip_boundaries_enabled;
	free_slip_boundaries_enabled = enabled;
}
Free_Slip_Boundaries_Scope::~Free_Slip_Boundaries_Scope() {
	free_slip_boundaries_enabled = previous_enabled;
}

bool set_curved_walls_enabled(const bool enabled) {
	if(selections_locked() && enabled!=curved_walls_enabled) return false;
	curved_walls_enabled = enabled;
	return true;
}
bool get_curved_walls_enabled() {
	return curved_walls_enabled;
}
Curved_Walls_Scope::Curved_Walls_Scope(const bool enabled) {
	previous_enabled = curved_walls_enabled;
	curved_walls_enabled = enabled;
}
Curved_Walls_Scope::~Curved_Walls_Scope() {
	curved_walls_enabled = previous_enabled;
}

bool set_local_rotating_frame_configuration(const Local_Rotating_Frame_Configuration& cfg) {
	local_rotating_frame_cfg = cfg;
	return true;
}
Local_Rotating_Frame_Configuration get_local_rotating_frame_configuration() {
	return local_rotating_frame_cfg;
}
Local_Rotating_Frame_Scope::Local_Rotating_Frame_Scope(const Local_Rotating_Frame_Configuration& cfg) {
	previous_cfg = local_rotating_frame_cfg;
	local_rotating_frame_cfg = cfg;
}
Local_Rotating_Frame_Scope::~Local_Rotating_Frame_Scope() {
	local_rotating_frame_cfg = previous_cfg;
}

namespace coollbm::solver {

FeatureSet FeatureSet::current() {
	FeatureSet f;
	f.velocity_set = static_cast<uint>(momentum_lattice);
	f.face_ddfs = momentum_lattice==Momentum_Lattice::Q27 ? 9u : 5u;
	f.collision = collision_operator;
	f.trt_magic = trt_magic_setting;
	f.mrt_rates = mrt_relaxation_rates;
	f.kbc = kbc_configuration;
	f.storage = ddf_storage;
	f.ddf_bytes = get_ddf_bytes();
	f.temperature_enabled = get_thermal_lattice_enabled();
	f.temperature = temperature_lattice;
	f.temperature_set = get_temperature_set();
	f.temperature_face_ddfs = get_temperature_transfers();
	f.temperature_cs2 = get_temperature_lattice_cs2();
	if(f.is_kbc_compressible()) {
		// Fully compressible DDF-KBC requires D3Q27 momentum and D3Q27 total-energy g_i.
		f.temperature_enabled = true;
		f.temperature = Temperature_Lattice::Q27;
		f.temperature_set = 27u;
		f.temperature_face_ddfs = 9u;
		f.temperature_cs2 = f.kbc.reference_temperature;
	}
	f.subgrid = subgrid_configuration;
	f.surface_ibm = surface_ibm::get_config();
	// The wall model scales with the nesting level the solver is built for.
	const float level = get_wall_model_level_ratio();
	f.wall_model = resolve_wall_model_lattice(wall_model_configuration,
		units.si_x(1.0f)/level, units.si_t(1ull)/level, f.surface_ibm.enabled);
	if(!get_wall_model_level_has_ground()) {
		f.wall_model.sgs = false;
		f.wall_model.sgs_layers = 0.0f;
	}
	f.wall_model.ibm_retraction_lu = f.surface_ibm.retraction_lu;
	f.moving_solid_voxels = get_moving_solid_voxels_enabled();
	f.free_slip_boundaries = get_free_slip_boundaries_enabled();
	f.curved_walls = get_curved_walls_enabled();
	f.local_rotating_frame = get_local_rotating_frame_configuration();
	return f;
}

SelectionLock::SelectionLock() {
	live_solvers.fetch_add(1u, std::memory_order_acq_rel);
}

SelectionLock::~SelectionLock() {
	live_solvers.fetch_sub(1u, std::memory_order_acq_rel);
}

bool SelectionLock::held() {
	return selections_locked();
}

} // namespace coollbm::solver
