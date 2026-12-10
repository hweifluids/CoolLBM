#pragma once

// Dimensional scaling between physical SI units and dimensionless lattice units.

#include "core.hpp"

namespace coollbm {
namespace core {

struct LatticeScaleFactors {
	float dx_m = 1.0f;          // metres per lattice spacing
	float dm_kg = 1.0f;         // kilograms per lattice mass unit
	float dt_s = 1.0f;          // seconds per lattice step
	float dT_K = 1.0f;          // kelvin per lattice temperature unit
	float T_zero_K = 0.0f;      // SI temperature at lattice T = 0
};

class Units {
public:
	// Calibrates base scales from matched lattice and SI reference quantities.
	void set_m_kg_s_K(const float l_lat, const float u_lat, const float rho_lat, const float T_lat,
		const float l_si, const float u_si, const float rho_si, const float T_si) {
		const float dx = l_si / l_lat;
		scales_.dx_m = dx;
		scales_.dm_kg = (rho_si / rho_lat) * (dx * dx * dx);
		scales_.dt_s = (u_lat / u_si) * dx;
		scales_.dT_K = T_si / T_lat;
		scales_.T_zero_K = 0.0f;
		emit_summary();
	}

	// Sets base SI scale factors explicitly.
	void set_m_kg_s_K(const float dx_m, const float dm_kg, const float dt_s, const float dT_K) {
		scales_.dx_m = dx_m;
		scales_.dm_kg = dm_kg;
		scales_.dt_s = dt_s;
		scales_.dT_K = dT_K;
		scales_.T_zero_K = 0.0f;
		emit_summary();
	}

	void set_temperature_reference(const float T_lat_ref, const float T_si_ref) {
		scales_.T_zero_K = T_si_ref - T_lat_ref * scales_.dT_K;
	}

	const LatticeScaleFactors& factors() const { return scales_; }

	// Physical SI -> lattice units
	float x(const float val_m) const { return val_m / scales_.dx_m; }
	coollbm::core::ulong t(const float val_s) const { return to_ulong(val_s / scales_.dt_s); }
	float u(const float val_ms) const { return val_ms * (scales_.dt_s / scales_.dx_m); }
	float nu(const float val_m2s) const { return val_m2s * scales_.dt_s / (scales_.dx_m * scales_.dx_m); }
	float g(const float val_ms2) const { return val_ms2 * (scales_.dt_s * scales_.dt_s) / scales_.dx_m; }
	float T(const float val_K) const { return (val_K - scales_.T_zero_K) / scales_.dT_K; }
	float dT(const float delta_K) const { return delta_K / scales_.dT_K; }
	float alpha(const float val_m2s) const { return val_m2s * scales_.dt_s / (scales_.dx_m * scales_.dx_m); }
	float beta(const float val_invK) const { return val_invK * scales_.dT_K; }

	// Lattice units -> physical SI
	float si_x(const uint cells) const { return static_cast<float>(cells) * scales_.dx_m; }
	float si_x(const float cells) const { return cells * scales_.dx_m; }
	float si_t(const coollbm::core::ulong steps) const { return static_cast<float>(steps) * scales_.dt_s; }
	float si_u(const float u_lat) const { return u_lat * scales_.dx_m / scales_.dt_s; }
	float si_rho(const float rho_lat) const { return rho_lat * scales_.dm_kg / (scales_.dx_m * scales_.dx_m * scales_.dx_m); }
	float si_nu(const float nu_lat) const { return nu_lat * (scales_.dx_m * scales_.dx_m) / scales_.dt_s; }
	float si_F(const float F_lat) const { return F_lat * scales_.dm_kg * scales_.dx_m / (scales_.dt_s * scales_.dt_s); }
	float si_T(const float T_lat) const { return T_lat * scales_.dT_K + scales_.T_zero_K; }
	float si_dT(const float dT_lat) const { return dT_lat * scales_.dT_K; }

private:
	LatticeScaleFactors scales_{};

	void emit_summary() const {
		log_info("Lattice scale: dx = " + to_string(1000.0f * scales_.dx_m, 3u) +
			" mm, dt = " + to_string(scales_.dt_s, 6u) + " s (" + to_string(t(1.0f)) + " steps/s).");
	}
};

} // namespace core
} // namespace coollbm

using coollbm::core::Units;
extern Units units; // global active scale instance, defined in solver/lattice_config.cpp
