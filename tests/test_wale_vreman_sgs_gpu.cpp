#include "solver/solver.hpp"
#include "generic/deck.hpp"
#include "generic/runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace coollbm::solver;

namespace {

bool check(const bool cond, const std::string& msg) {
	if (!cond) {
		std::cerr << "[FAIL] " << msg << "\n";
		return false;
	}
	return true;
}

Subgrid_Statistics run_pure_shear_case(const Subgrid_Model model) {
	set_momentum_lattice(Momentum_Lattice::Q27);
	set_collision_operator(Collision_Operator::MRT);
	set_ddf_storage(DDF_Storage::FP16C);
	Thermal_Lattice_Scope no_thermal(false);

	Subgrid_Configuration sgs;
	sgs.enabled = true;
	sgs.model = model;
	sgs.smagorinsky_constant = 0.14f;
	sgs.wale_constant = 0.325f;
	sgs.vreman_constant = 0.07f;
	sgs.fixed_eddy_viscosity = -1.0f;
	if (!set_subgrid_configuration(sgs)) {
		std::cerr << "Failed to set subgrid configuration\n";
		std::exit(1);
	}

	const uint nx = 16u, ny = 16u, nz = 32u;
	CaseCoefficients coeff;
	coeff.nu = 0.005f;
	Solver solver(nx, ny, nz, 1u, 1u, 1u, coeff);
	solver.set_step_writes_macros(false);

	const double two_pi = 6.28318530717958647692;
	for (uint z = 0u; z < nz; ++z) {
		const float ux = static_cast<float>(0.08 * std::sin(two_pi * (static_cast<double>(z) + 0.5) / static_cast<double>(nz)));
		for (uint y = 0u; y < ny; ++y) {
			for (uint x = 0u; x < nx; ++x) {
				const ulong idx = static_cast<ulong>(x) + (static_cast<ulong>(y) + static_cast<ulong>(z) * ny) * nx;
				solver.density()[idx] = 1.0f;
				solver.velocity().x[idx] = ux;
				solver.velocity().y[idx] = 0.0f;
				solver.velocity().z[idx] = 0.0f;
				solver.flags()[idx] = 0u;
			}
		}
	}
	solver.initialize();
	solver.run(10u);
	return solver.subgrid_statistics();
}

struct TGResult {
	Subgrid_Statistics sgs;
	double mean_ke = 0.0;
	double max_u = 0.0;
};

TGResult run_taylor_green_3d(const Subgrid_Model model, const uint dx_split) {
	set_momentum_lattice(Momentum_Lattice::Q27);
	set_collision_operator(Collision_Operator::MRT);
	set_ddf_storage(DDF_Storage::FP16C);
	Thermal_Lattice_Scope no_thermal(false);

	Subgrid_Configuration sgs;
	sgs.enabled = true;
	sgs.model = model;
	sgs.smagorinsky_constant = 0.14f;
	sgs.wale_constant = 0.325f;
	sgs.vreman_constant = 0.07f;
	sgs.fixed_eddy_viscosity = -1.0f;
	set_subgrid_configuration(sgs);

	const uint N = 32u;
	CaseCoefficients coeff;
	coeff.nu = 1.0e-4f;
	Solver solver(N, N, N, dx_split, 1u, 1u, coeff);
	solver.set_step_writes_macros(false);

	const double k = 6.28318530717958647692 / static_cast<double>(N);
	const double U0 = 0.08;
	for (uint z = 0u; z < N; ++z) {
		const double Z = k * (static_cast<double>(z) + 0.5);
		for (uint y = 0u; y < N; ++y) {
			const double Y = k * (static_cast<double>(y) + 0.5);
			for (uint x = 0u; x < N; ++x) {
				const double X = k * (static_cast<double>(x) + 0.5);
				const ulong idx = static_cast<ulong>(x) + (static_cast<ulong>(y) + static_cast<ulong>(z) * N) * N;
				const double ux = U0 * std::sin(X) * std::cos(Y) * std::cos(Z);
				const double uy = -U0 * std::cos(X) * std::sin(Y) * std::cos(Z);
				const double p_dev = (U0 * U0 / 16.0) * (std::cos(2.0 * X) + std::cos(2.0 * Y)) * (std::cos(2.0 * Z) + 2.0);
				solver.density()[idx] = static_cast<float>(1.0 + 3.0 * p_dev);
				solver.velocity().x[idx] = static_cast<float>(ux);
				solver.velocity().y[idx] = static_cast<float>(uy);
				solver.velocity().z[idx] = 0.0f;
				solver.flags()[idx] = 0u;
			}
		}
	}
	solver.initialize();
	solver.run(80u);

	TGResult r;
	r.sgs = solver.subgrid_statistics();
	const LiveFieldMetrics lm = solver.live_field_metrics();
	r.mean_ke = lm.fluid_cells > 0u ? (lm.sum_ke / static_cast<double>(lm.fluid_cells)) : 0.0;
	r.max_u = lm.max_u;
	return r;
}

double benchmark_mlups(const Subgrid_Model model) {
	set_momentum_lattice(Momentum_Lattice::Q27);
	set_collision_operator(Collision_Operator::MRT);
	set_ddf_storage(DDF_Storage::FP16C);
	Thermal_Lattice_Scope no_thermal(false);

	Subgrid_Configuration sgs;
	sgs.enabled = true;
	sgs.model = model;
	sgs.smagorinsky_constant = 0.14f;
	sgs.wale_constant = 0.325f;
	sgs.vreman_constant = 0.07f;
	sgs.fixed_eddy_viscosity = -1.0f;
	set_subgrid_configuration(sgs);

	const uint N = 128u;
	CaseCoefficients coeff;
	coeff.nu = 1.0e-3f;
	Solver solver(N, N, N, 1u, 1u, 1u, coeff);
	solver.set_step_writes_macros(false);
	for (ulong i = 0u; i < static_cast<ulong>(N) * N * N; ++i) {
		solver.density()[i] = 1.0f;
		solver.velocity().x[i] = 0.05f;
		solver.velocity().y[i] = 0.0f;
		solver.velocity().z[i] = 0.0f;
		solver.flags()[i] = 0u;
	}
	solver.initialize();
	solver.run(20u); // warmup

	const ulong steps = 200u;
	const auto t0 = std::chrono::steady_clock::now();
	solver.run(steps);
	const auto t1 = std::chrono::steady_clock::now();
	const double sec = std::chrono::duration<double>(t1 - t0).count();
	const double cells = static_cast<double>(N) * N * N;
	return (cells * static_cast<double>(steps)) / (sec * 1.0e6);
}

} // namespace

int main() {
	const auto devs = coollbm::gpu::list_devices();
	if (devs.empty()) {
		std::cout << "[SKIP] No CUDA GPU detected.\n";
		return 77;
	}
	const uint num_gpus = static_cast<uint>(devs.size());
	bool ok = true;

	std::cout << "=== Test 1: Pure Shear Zero-Eddy-Viscosity Property ===\n";
	const Subgrid_Statistics shear_smag = run_pure_shear_case(Subgrid_Model::Smagorinsky);
	const Subgrid_Statistics shear_wale = run_pure_shear_case(Subgrid_Model::WALE);
	const Subgrid_Statistics shear_vreman = run_pure_shear_case(Subgrid_Model::Vreman);
	std::cout << "  Smagorinsky pure shear: mean_nu_t=" << shear_smag.mean_nu_t << ", max_nu_t=" << shear_smag.max_nu_t << "\n";
	std::cout << "  WALE        pure shear: mean_nu_t=" << shear_wale.mean_nu_t << ", max_nu_t=" << shear_wale.max_nu_t << "\n";
	std::cout << "  Vreman      pure shear: mean_nu_t=" << shear_vreman.mean_nu_t << ", max_nu_t=" << shear_vreman.max_nu_t << "\n";
	ok &= check(shear_smag.valid && shear_smag.mean_nu_t > 1.0e-4, "Smagorinsky should be non-zero in pure shear");
	ok &= check(shear_wale.valid && shear_wale.max_nu_t < 1.0e-8f, "WALE must vanish in pure 1D shear");
	ok &= check(shear_vreman.valid && shear_vreman.max_nu_t < 1.0e-8f, "Vreman must vanish in pure 1D shear");

	std::cout << "=== Test 2: 3D High-Re Taylor-Green Vortex Stability & Multi-GPU Parity ===\n";
	const TGResult tg_wale_1 = run_taylor_green_3d(Subgrid_Model::WALE, 1u);
	const TGResult tg_vreman_1 = run_taylor_green_3d(Subgrid_Model::Vreman, 1u);
	std::cout << "  WALE   1-GPU: mean_nu_t=" << tg_wale_1.sgs.mean_nu_t << ", max_nu_t=" << tg_wale_1.sgs.max_nu_t
	          << ", mean_ke=" << tg_wale_1.mean_ke << ", max_u=" << tg_wale_1.max_u << "\n";
	std::cout << "  Vreman 1-GPU: mean_nu_t=" << tg_vreman_1.sgs.mean_nu_t << ", max_nu_t=" << tg_vreman_1.sgs.max_nu_t
	          << ", mean_ke=" << tg_vreman_1.mean_ke << ", max_u=" << tg_vreman_1.max_u << "\n";
	ok &= check(tg_wale_1.sgs.valid && tg_wale_1.sgs.mean_nu_t > 1.0e-6 && tg_wale_1.sgs.max_nu_t < 0.5f, "WALE 3D TGV nu_t valid");
	ok &= check(tg_vreman_1.sgs.valid && tg_vreman_1.sgs.mean_nu_t > 1.0e-6 && tg_vreman_1.sgs.max_nu_t < 0.5f, "Vreman 3D TGV nu_t valid");
	ok &= check(std::isfinite(tg_wale_1.mean_ke) && tg_wale_1.mean_ke > 1.0e-4 && tg_wale_1.max_u < 0.3, "WALE 3D TGV stable");
	ok &= check(std::isfinite(tg_vreman_1.mean_ke) && tg_vreman_1.mean_ke > 1.0e-4 && tg_vreman_1.max_u < 0.3, "Vreman 3D TGV stable");

	if (num_gpus >= 2u) {
		const TGResult tg_wale_2 = run_taylor_green_3d(Subgrid_Model::WALE, 2u);
		const TGResult tg_vreman_2 = run_taylor_green_3d(Subgrid_Model::Vreman, 2u);
		const double rel_wale_ke = std::fabs(tg_wale_1.mean_ke - tg_wale_2.mean_ke) / std::max(1.0e-12, tg_wale_1.mean_ke);
		const double rel_wale_nut = std::fabs(tg_wale_1.sgs.mean_nu_t - tg_wale_2.sgs.mean_nu_t) / std::max(1.0e-12, tg_wale_1.sgs.mean_nu_t);
		const double rel_vreman_ke = std::fabs(tg_vreman_1.mean_ke - tg_vreman_2.mean_ke) / std::max(1.0e-12, tg_vreman_1.mean_ke);
		const double rel_vreman_nut = std::fabs(tg_vreman_1.sgs.mean_nu_t - tg_vreman_2.sgs.mean_nu_t) / std::max(1.0e-12, tg_vreman_1.sgs.mean_nu_t);
		std::cout << "  WALE   1-GPU vs 2-GPU: rel_ke=" << rel_wale_ke << ", rel_nu_t=" << rel_wale_nut << "\n";
		std::cout << "  Vreman 1-GPU vs 2-GPU: rel_ke=" << rel_vreman_ke << ", rel_nu_t=" << rel_vreman_nut << "\n";
		ok &= check(rel_wale_ke < 1.0e-4 && rel_wale_nut < 1.0e-4, "WALE 2-GPU parity");
		ok &= check(rel_vreman_ke < 1.0e-4 && rel_vreman_nut < 1.0e-4, "Vreman 2-GPU parity");
	}

	std::cout << "=== Test 3: Deck TOML Parsing & Round-Trip for WALE/Vreman ===\n";
	{
		const std::string deck_toml = R"(
[case]
name = "wale_deck_test"
[units]
mode = "lattice"
[domain]
resolution = [16, 16, 16]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 10
[physics]
kinematic_viscosity = 0.001
[physics.sgs]
enabled = true
model = "wale"
cw = 0.35
[initial]
velocity = [0.05, 0.0, 0.0]
)";
		coollbm::generic::CoolLBMDeck deck;
		std::string err;
		ok &= check(coollbm::generic::parse_coollbm_deck_text(deck_toml, ".", deck, err), "parse WALE deck: " + err);
		ok &= check(deck.sgs.model == Subgrid_Model::WALE && std::fabs(deck.sgs.wale_constant - 0.35f) < 1e-6f, "WALE deck fields");
		const std::string rt_text = coollbm::generic::format_coollbm_deck_toml(deck);
		coollbm::generic::CoolLBMDeck deck2;
		ok &= check(coollbm::generic::parse_coollbm_deck_text(rt_text, ".", deck2, err), "round-trip WALE deck: " + err);
		ok &= check(deck2.sgs.model == Subgrid_Model::WALE && std::fabs(deck2.sgs.wale_constant - 0.35f) < 1e-6f, "WALE round-trip match");
	}

	std::cout << "=== Test 4: 128^3 D3Q27 MRT FP16C Throughput Benchmark ===\n";
	const double mlups_smag = benchmark_mlups(Subgrid_Model::Smagorinsky);
	const double mlups_wale = benchmark_mlups(Subgrid_Model::WALE);
	const double mlups_vreman = benchmark_mlups(Subgrid_Model::Vreman);
	std::cout << "  Smagorinsky : " << mlups_smag << " MLUPS\n";
	std::cout << "  WALE        : " << mlups_wale << " MLUPS (" << (100.0 * mlups_wale / mlups_smag) << "% of Smagorinsky)\n";
	std::cout << "  Vreman      : " << mlups_vreman << " MLUPS (" << (100.0 * mlups_vreman / mlups_smag) << "% of Smagorinsky)\n";
	ok &= check(mlups_wale > 0.70 * mlups_smag, "WALE throughput >= 70% of Smagorinsky");
	ok &= check(mlups_vreman > 0.70 * mlups_smag, "Vreman throughput >= 70% of Smagorinsky");

	if (!ok) return 1;
	std::cout << "[PASS] All WALE & Vreman SGS GPU tests succeeded!\n";
	return 0;
}
