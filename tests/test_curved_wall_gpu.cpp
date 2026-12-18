#include "generic/deck.hpp"
#include "generic/geometry_builder.hpp"
#include "generic/runner.hpp"
#include "solver/solver.hpp"
#include "solver/curved_wall_quadrature.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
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

struct DeckRunResult {
	bool ok = false;
	double cd = 0.0, cl = 0.0, cs = 0.0;
	double fx = 0.0, fy = 0.0, fz = 0.0;
	double tx = 0.0, ty = 0.0, tz = 0.0;
	double mean_rho = 1.0;
	double mass = 0.0, kinetic = 0.0, thermal = 0.0;
	double min_temp = 0.0, max_temp = 0.0;
	double max_mach = 0.0;
	double mlups = 0.0;
	std::array<double, 6> pressure{};
	std::array<double, 6> gap{}, estimate{};
	std::vector<std::uint64_t> sampling_steps;
	std::array<double, 3> impulse{}, friction_impulse{};
	bool has_balance = false;
	bool has_gap_terms = false;
	std::array<double, 6> gap_sum{};
	std::array<double, 6> midpoint{};
	std::array<double, 6> cv_pressure{}, cv_advection{}, cv_flux{}, cv_momentum{};
	double control_error = 0.0;
	std::size_t control_intervals = 0;
	bool has_pressure = false;
	double friction_x = 0.0, raw_friction_x = 0.0;
	double mean_alpha = 0.0;
	bool has_raw_friction = false;
	double fx_even_odd_amp = 0.0;
};

DeckRunResult run_deck_string(const std::string& toml_text, const std::string& tag, std::uint64_t stride = 0u) {
	DeckRunResult res;
	// Concurrent test executables may use the same deck tag. Only remove
	// a directory created by this invocation.
	const auto base = std::filesystem::temp_directory_path();
	std::filesystem::path tmp_dir;
	for (unsigned attempt = 0;; ++attempt) {
		tmp_dir = base / ("coollbm_cw_test_" + tag + "_" + std::to_string(attempt));
		if (std::filesystem::create_directory(tmp_dir)) break;
	}
	std::error_code ec;

	coollbm::generic::CoolLBMDeck deck;
	std::string err;
	if (!coollbm::generic::parse_coollbm_deck_text(toml_text, tmp_dir, deck, err)) {
		std::cerr << "[ERROR] parse failed (" << tag << "): " << err << "\n";
		return res;
	}
	deck.output_dir = (tmp_dir / "out").string();

	coollbm::generic::RunControlOptions opts;
	opts.emit_telemetry = true;
	opts.telemetry_interval_ms = 50u;
	opts.telemetry_steps = stride;
	coollbm::generic::RunSummary summary;
	if (!coollbm::generic::run_coollbm_case(deck, summary, opts) || !summary.succeeded) {
		std::cerr << "[ERROR] run failed (" << tag << "): " << summary.error << "\n";
		return res;
	}
	res.ok = true;
	const double total_cells = static_cast<double>(deck.resolved_grid[0]) *
	                           static_cast<double>(deck.resolved_grid[1]) *
	                           static_cast<double>(deck.resolved_grid[2]);
	res.mlups = summary.solve_seconds > 1e-6
	    ? (total_cells * static_cast<double>(summary.steps_completed) / (summary.solve_seconds * 1.0e6))
	    : 0.0;

	// Read last line of monitors/<prefix>_monitors.csv
	const std::filesystem::path mon_path =
	    std::filesystem::path(deck.output_dir) / "monitors" / (deck.output_prefix + "_monitors.csv");
	std::ifstream fin(mon_path);
	std::string header, line, last;
	if (std::getline(fin, header)) {
		while (std::getline(fin, line)) {
			if (!line.empty()) last = line;
		}
	}
	if (!last.empty()) {
		auto split_csv = [](const std::string& s) {
			std::vector<std::string> cols;
			std::stringstream ss(s);
			std::string item;
			while (std::getline(ss, item, ',')) cols.push_back(item);
			return cols;
		};
		const auto h = split_csv(header);
		const auto v = split_csv(last);
		auto get = [&](const std::string& col, double& dst) {
			for (std::size_t i = 0u; i < h.size() && i < v.size(); ++i) {
				if (h[i] == col) { dst = std::stod(v[i]); return; }
			}
		};
		get("cd", res.cd);
		get("cl", res.cl);
		get("cs", res.cs);
		get("force_x", res.fx);
		get("force_y", res.fy);
		get("force_z", res.fz);
		get("torque_x", res.tx);
		get("torque_y", res.ty);
		get("torque_z", res.tz);
		get("mean_rho", res.mean_rho);
		get("fluid_mass", res.mass);
		get("kinetic_energy", res.kinetic);
		get("thermal_energy", res.thermal);
		get("min_temp", res.min_temp);
		get("max_temp", res.max_temp);
		get("max_mach", res.max_mach);
		std::ifstream breakdown(mon_path.parent_path() / (deck.output_prefix + "_force_breakdown.csv"));
		std::string names, row;
		if (std::getline(breakdown, names)) {
			const auto fields = split_csv(names);
			auto index = [&](const std::string& key) {
				return static_cast<std::size_t>(std::find(fields.begin(), fields.end(), key) - fields.begin());
			};
			std::array<double, 6> next_momentum{};
			std::vector<double> step_fx;
			while (std::getline(breakdown, line)) if (!line.empty()) {
				row = line;
				if (stride) res.sampling_steps.push_back(std::stoull(line));
				if (stride == 1u) {
					const auto values = split_csv(line);
					if (index("momentum_cv_x") < fields.size()) {
						// Unforced lattice units, no sources within the cut band.
						for (std::size_t k = 0; k < 6; ++k) {
							const auto prefix = std::string(k < 3 ? "force_" : "torque_");
							const auto stored = std::string(k < 3 ? "momentum_cv_" : "angular_momentum_cv_");
							const char axis = "xyz"[k % 3];
							const double p = std::stod(values.at(index(stored + axis)));
							if (res.sampling_steps.size() > 1)
								res.control_error = std::max(res.control_error, std::abs(p - next_momentum[k]));
							next_momentum[k] = p + std::stod(values.at(index(prefix + "cv_flux_" + axis)))
							                     - std::stod(values.at(index(prefix + axis)));
						}
						if (res.sampling_steps.size() > 1) ++res.control_intervals;
					}
					for (std::size_t k = 0; k < 3; ++k) {
						const std::string axis(1, "xyz"[k]);
						res.impulse[k] += std::stod(values.at(index("force_" + axis)));
						res.friction_impulse[k] += std::stod(values.at(index("force_f_" + axis)));
					}
					if (index("force_x") < fields.size()) {
						step_fx.push_back(std::stod(values.at(index("force_x"))));
					}
				}
			}
			if (step_fx.size() >= 20u) {
				const std::size_t n_tail = std::min<std::size_t>(100u, step_fx.size() / 2u);
				const std::size_t start = step_fx.size() - n_tail;
				double sum_alt = 0.0;
				std::size_t cnt_alt = 0u;
				for (std::size_t k = std::max<std::size_t>(start, 1u); k + 1u < step_fx.size(); ++k) {
					sum_alt += std::fabs(step_fx[k] - 0.5 * (step_fx[k - 1u] + step_fx[k + 1u]));
					++cnt_alt;
				}
				if (cnt_alt > 0u) res.fx_even_odd_amp = sum_alt / static_cast<double>(cnt_alt);
			}
			const auto values = split_csv(row);
			const char* keys[] = {"force_p_x", "force_p_y", "force_p_z", "torque_p_x", "torque_p_y", "torque_p_z"};
			res.has_pressure = !values.empty() && values.size() == fields.size();
			if (res.has_pressure) {
				auto read = [&](const char* key, double& value) {
					const auto it = std::find(fields.begin(), fields.end(), key);
					if (it == fields.end()) return false;
					value = std::stod(values[it - fields.begin()]);
					return true;
				};
				res.has_raw_friction = read("force_f_x", res.friction_x) && read("force_f_raw_x", res.raw_friction_x);
				read("wm_mean_alpha", res.mean_alpha);
				res.has_balance = true;
				res.has_gap_terms = true;
				for (std::size_t k = 0; k < 6; ++k) {
					const std::string prefix = k < 3 ? "force_" : "torque_";
					const char axis = "xyz"[k % 3];
					res.has_balance &= read((prefix + "gap_" + axis).c_str(), res.gap[k]);
					res.has_gap_terms &= read((prefix + "p_mid_" + axis).c_str(), res.midpoint[k]);
					res.has_gap_terms &= read((prefix + "cv_p_" + axis).c_str(), res.cv_pressure[k]);
					res.has_gap_terms &= read((prefix + "cv_adv_" + axis).c_str(), res.cv_advection[k]);
					res.has_gap_terms &= read((prefix + "cv_flux_" + axis).c_str(), res.cv_flux[k]);
					const std::string stored = k < 3 ? "momentum_cv_" : "angular_momentum_cv_";
					res.has_gap_terms &= read((stored + axis).c_str(), res.cv_momentum[k]);
					for (const auto term : {"weight_", "tangent_", "normal_", "neq_"}) {
						double value = 0.0;
						res.has_gap_terms &= read((prefix + "gap_" + term + axis).c_str(), value);
						res.gap_sum[k] += value;
					}
					for (const auto term : {"p_", "f_", "m_"}) {
						double value = 0.0;
						res.has_balance &= read((prefix + term + axis).c_str(), value);
						res.estimate[k] += value;
					}
				}
			}
			for (std::size_t k = 0; k < res.pressure.size() && res.has_pressure; ++k) {
				const auto it = std::find(fields.begin(), fields.end(), keys[k]);
				if (it == fields.end()) res.has_pressure = false;
				else res.pressure[k] = std::stod(values[it - fields.begin()]);
			}
		}
	}
	std::filesystem::remove_all(tmp_dir, ec);
	return res;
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

	// An affine pressure on an oblique plane should be sampled at the
	// requested point even when the exterior stencil has asymmetric weights.
	{
		using namespace coollbm::solver::quadrature;
		const Point n{1./3., 2./3., 2./3.}, u{0,1,-1}, v{-4./3.,1./3.,1./3.};
		Point offsets[8] = {};
		double weights[8] = {0.31, 0.29, 0.23, 0.17};
		for (int i = 0; i < 4; ++i) for (int k = 0; k < 3; ++k)
			offsets[i][k] = 0.5*n[k] + (i&1 ? u[k] : -u[k]) + (i&2 ? v[k] : -v[k]);
		center_tangential_weights(n, offsets, weights, 4, 1.0);
		double sum = 0.0, pressure = 0.0;
		for (int i = 0; i < 4; ++i) {
			sum += weights[i];
			pressure += weights[i] * (7.0 + 2.0*dot3(offsets[i],u) - dot3(offsets[i],v));
		}
		ok &= check(std::abs(sum-1.0) < 1.e-12 && std::abs(pressure-7.0) < 1.e-12,
		            "affine tangential interpolation on a tilted patch");
		// The target lies outside this line segment. The limiter must keep
		// the nearer point without introducing negative pressure weights.
		offsets[0] = {1,0,1}; offsets[1] = {2,0,1};
		weights[0] = 0.1; weights[1] = 0.2;
		center_tangential_weights({0,0,1}, offsets, weights, 2, 0.3);
		ok &= check(std::abs(weights[0]-0.3) < 1.e-12 && weights[1] >= 0.0 && weights[1] < 1.e-12,
		            "bounded interpolation on a rank-deficient exterior stencil");
		// The two halves of this rectangle extend beyond both periodic faces.
		// Its active area is 3 x 4, with centroid at (1.5, 1.5, 0).
		const Point a{0,-8,0}, b{3,-8,0}, c{3,10,0}, d{0,10,0};
		std::vector<Point> scratch;
		double area = 0.0, first = 0.0;
		for (auto poly : {std::vector<Point>{a,b,c}, std::vector<Point>{a,c,d}}) {
			clip_period(poly, scratch, 1, 4.0);
			for (std::size_t j = 0; j < poly.size(); ++j) {
				const auto& p = poly[j];
				const auto& q = poly[(j+1) % poly.size()];
				const double twice = cross3(p,q)[2];
				area += twice / 2.0;
				first += (p[1]+q[1]) * twice / 6.0;
			}
		}
		std::vector<Point> cap{{0,-0.5,0},{1,-0.5,0},{1,-0.5,1}};
		clip_period(cap, scratch, 1, 4.0);
		ok &= check(cap.empty() && std::abs(area-12.0) < 1.e-12 && std::abs(first-18.0) < 1.e-12,
		            "one periodic span preserves oriented area and moment and drops the cap");
	}

	// -----------------------------------------------------------------------
	// Test 1: Quiescent sphere zero-force & exact mass conservation
	// -----------------------------------------------------------------------
	std::cout << "=== Test 1: Quiescent Sphere Zero-Force & Exact Mass Conservation ===\n";
	for (const std::string mode : {"bouzidi", "wall_model"}) {
		const std::string deck = R"(
[case]
name = "quiescent_sphere"
[units]
mode = "lattice"
lbm_reference_velocity = 0.05
[domain]
resolution = [32, 32, 32]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 60
[physics]
kinematic_viscosity = 0.005
[physics.sgs]
enabled = false
[physics.curved_wall]
enabled = true
mode = ")" + mode + R"("
[initial]
velocity = [0.0, 0.0, 0.0]
[[geometry]]
type = "sphere"
name = "sphere"
center = [16.0, 16.0, 16.0]
radius = 6.0
tessellation = 48
[output]
vtk = false
)";
		const DeckRunResult r = run_deck_string(deck, "quiescent_" + mode);
		std::cout << "  [" << mode << "] F=(" << r.fx << "," << r.fy << "," << r.fz
		          << "), mean_rho=" << r.mean_rho << ", max_mach=" << r.max_mach << "\n";
		ok &= check(r.ok, "quiescent " + mode + " succeeded");
		ok &= check(std::fabs(r.fx) < 1e-5 && std::fabs(r.fy) < 1e-5 && std::fabs(r.fz) < 1e-5,
		            "quiescent " + mode + " zero force");
		ok &= check(std::fabs(r.mean_rho - 1.0) < 1e-6, "quiescent " + mode + " exact mass");
	}

	// -----------------------------------------------------------------------
	// The lower face is 2^-16 lu below a cell centre. Translating the box by
	// 19 cells, or moving the ray origin to a halo, must retain all three layers.
	for (uint split = 1u; split <= std::min(num_gpus, 2u); ++split) {
		for (const char* z : {"6.7499847412109375", "25.7499847412109375"}) {
			std::ostringstream deck;
			deck << R"(
[units]
mode = "lattice"
[domain]
resolution = [32,32,32]
gpu_split = [1,1,)" << split << R"(]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
ddf_storage = "FP32"
[time]
steps = 1
[physics]
kinematic_viscosity = 0.005
[physics.curved_wall]
enabled = true
mode = "wall_model"
[initial]
velocity = [0.0,0.0,0.0]
temperature = 0.22
[[geometry]]
type = "box"
name = "block"
center = [16.0,16.0,)" << z << R"(]
size = [10.0,8.0,2.5]
[output]
vtk = false
)";
			const auto run = run_deck_string(deck.str(), "translated_" + std::to_string(split));
			ok &= check(run.ok && run.mean_rho > 0. && std::abs(run.mass/run.mean_rho - (32*32*32 - 10*8*3)) < .5,
			            "solid occupancy is invariant under integer translation and z decomposition");
		}
	}

	// With periodic outer faces and a stationary adiabatic obstacle, kinetic
	// energy can decay into internal energy, but neither mass nor total energy
	// can escape. Sub-cell offsets exercise both Bouzidi interpolation branches.
	for (const std::string mode : {"bouzidi", "wall_model"}) {
		const bool model = mode == "wall_model";
		std::ostringstream deck;
		deck << R"(
[units]
mode = "lattice"
[domain]
resolution = [32,32,32]
gpu_split = [)" << (model && num_gpus > 1 ? 2 : 1) << R"(,1,1]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
kbc_gamma = 1.4
kbc_energy_ghost = "hybrid"
ddf_storage = "FP32"
[time]
steps = 600
[physics]
kinematic_viscosity = )" << (model ? 0.0004 : 0.006) << R"(
[physics.curved_wall]
enabled = true
mode = ")" << mode << R"("
[initial]
velocity = [0.047,-0.024,0.02]
temperature = 0.22
[[geometry]]
type = "box"
name = "obstacle"
center = [16.25,15.75,16.15]
size = [13.5,10.0,8.0]
[output]
vtk = false
)";
		const auto r = run_deck_string(deck.str(), "adiabatic_" + mode);
		if (!check(r.ok && r.mass > 0 && r.mass < 32*32*32 && r.mean_rho > 0,
		           mode + " completed with fluid and solid cells")) {
			ok = false;
			continue;
		}
		constexpr double cv = 2.5, T0 = 0.22;
		constexpr double ke0 = 0.5 * (0.047*0.047 + 0.024*0.024 + 0.02*0.02);
		// The telemetry thermal integral is sum(rho * (T - T0)) in lattice units.
		const double mass0 = std::round(r.mass / r.mean_rho);
		const double energy = r.kinetic + cv * (r.thermal + T0*r.mass);
		const double energy0 = mass0 * (cv*T0 + ke0);
		std::cout << "  Closed " << mode << " dM/M=" << r.mean_rho-1.0
		          << " dE/E=" << energy/energy0-1.0 << "\n";
		ok &= check(std::abs(r.mean_rho-1.0) < 2.e-6,
		            mode + " conserves mass around a stationary obstacle");
		ok &= check(r.kinetic > 0 && r.kinetic < mass0*ke0 && r.thermal > 0 &&
		            std::abs(energy/energy0-1.0) < 2.e-6,
		            mode + " converts kinetic to internal energy without net heating");
	}

	// A full planar D3Q27 face can transfer both components of the modelled
	// shear without changing its normal impulse. Offset the two faces from
	// half-way and drive both tangents. The pressure has no tangential part.
	for (const bool rough : {false, true}) {
		std::ostringstream deck;
		deck << R"(
[units]
mode = "lattice"
[domain]
resolution = [32,32,32]
gpu_split = [)" << (rough && num_gpus > 1 ? 2 : 1) << R"(,1,1]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
ddf_storage = "FP32"
[time]
steps = 800
[physics]
kinematic_viscosity = 0.00001
[physics.curved_wall]
enabled = true
mode = "wall_model"
pressure_integration = "momentum_balance"
z0_m = )" << (rough ? 0.02 : 0.0) << R"(
[initial]
temperature = 0.22
velocity = [0.1,-0.05,0.0]
[[geometry]]
type = "box"
name = "slab"
center = [16.0,16.0,13.12]
size = [48.0,48.0,8.0]
curved_wall = true
[output]
vtk = false
)";
		const auto r = run_deck_string(deck.str(), rough ? "rough_traction" : "smooth_traction");
		constexpr double mass = 32.*32.*24.;
		constexpr double ke = 0.5 * mass * (0.1*0.1 + 0.05*0.05);
		const double energy = r.kinetic + 2.5 * (r.thermal + 0.22*r.mass);
		std::cout << "  Planar traction rough=" << rough << " Fx=" << r.fx << " Fy=" << r.fy
		          << " gap=(" << r.gap[0] << "," << r.gap[1] << ")\n";
		ok &= check(r.ok && r.has_balance && r.mean_alpha > 0.99 && r.fx > 0.0 && r.fy < 0.0 &&
		            std::hypot(r.gap[0], r.gap[1]) < 0.001*std::hypot(r.fx, r.fy),
		            "planar link impulse agrees with the independent shear in both tangents");
		ok &= check(std::abs(r.mass / mass - 1.) < 2.e-6 && r.kinetic < ke && r.thermal > 0. &&
		            std::abs(energy / (ke + 0.55*mass) - 1.) < 2.e-6,
		            "stationary traction dissipates kinetic energy and preserves mass and total energy");
	}

	// Abruptly stop a periodic channel at 45 degrees. The two sides have
	// different wall distances, with both three- and nine-link stencils.
	{
		std::ostringstream deck;
		deck << R"(
[units]
mode = "lattice"
[domain]
resolution = [32,32,32]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
ddf_storage = "FP32"
[time]
steps = 800
[physics]
kinematic_viscosity = 0.01
[physics.curved_wall]
enabled = true
mode = "wall_model"
[initial]
temperature = 0.22
velocity = [0.003535533906,0.0,-0.003535533906]
)";
		for (int i = 0; i < 2; ++i) {
			deck << "[[geometry]]\ntype = \"box\"\nname = \"wall_" << i << "\"\n"
			     << "center = [16.0,16.0," << (-2.979 + 32.0*i) << "]\n"
			     << "size = [96.0,48.0,5.65685424949]\nrotate_deg = [0.0,45.0,0.0]\ncurved_wall = true\n";
		}
		deck << "[output]\nvtk = false\n";
		const auto r = run_deck_string(deck.str(), "inclined_decay");
		// Integrate the squared sine series for diffusion from uniform flow.
		double exact = 0.;
		for (int j = 1; j < 24; j += 2) {
			const double m = j*3.141592653589793;
			exact += 8./(m*m) * std::exp(-2.*0.01*800.*m*m/(24.*24./2.));
		}
		const double ratio = r.kinetic / (0.5*32.*32.*24.*0.005*0.005);
		std::cout << "  Inclined decay K/K0=" << ratio << " analytical=" << exact << "\n";
		ok &= check(r.ok && std::abs(ratio-exact) < 0.005 && std::abs(r.mean_rho-1.) < 2.e-6,
		            "paired wall recovers the viscous channel decay");
	}

	// A continuous plane cut by periodic seams is represented by two
	// different bodies. Translating by an integer changes which body owns
	// the stair steps but must preserve the flow through the seam.
	auto oblique = [](int slope, double speed, double offset, int steps, std::uint64_t stride = 0u,
	                  double axial_speed = 0., double viscosity = 1.e-5, double drive = 0.) {
		const int nx = 32*slope;
		const double theta = std::atan(1.0/slope);
		std::ostringstream deck;
		deck << std::setprecision(15) << R"(
[units]
mode = "lattice"
[domain]
resolution = [)" << nx << R"(,6,32]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
ddf_storage = "FP32"
[time]
steps = )" << steps << R"(
[physics]
kinematic_viscosity = )" << viscosity << "\n";
		if (drive != 0.)
			deck << "body_force = [" << drive*std::cos(theta) << ",0.0," << -drive*std::sin(theta) << "]\n";
		deck << R"(
[physics.curved_wall]
enabled = true
mode = "wall_model"
exchange_distance_lu = 2.0
[initial]
temperature = 0.22
velocity = [)" << speed*std::cos(theta) << "," << axial_speed << "," << -speed*std::sin(theta) << R"(]
)";
		for (int i = 0; i < 2; ++i) {
			deck << "[[geometry]]\ntype = \"box\"\nname = \"slab_" << i << "\"\n"
			     << "center = [" << nx/2 << ",3.0," << (-2.979 + offset + 32.0*i) << "]\n"
			     << "size = [" << 3*nx << ",14.0," << 8.*std::cos(theta) << "]\n"
			     << "rotate_deg = [0.0," << theta*180./std::acos(-1.) << ",0.0]\ncurved_wall = true\n";
		}
		deck << "[output]\nvtk = false\n";
		return run_deck_string(deck.str(), "oblique_" + std::to_string(slope) + "_" + std::to_string(offset), stride);
	};
	{
		// On a 1:2 slope the reflected links do not all have partners.
		// A mass correction weighted on these links also changes shear.
		// Integrate the squared transient Poiseuille profile over the gap.
		constexpr double nu = 0.02, speed = 0.01, h2 = 24.*24.*4./5.;
		constexpr int steps = 5760;
		const double energy_scale = 0.5*64.*6.*24.*speed*speed;
		double exact = 0.;
		for (int j = 1; j < 64; j += 2) {
			const double k = j*std::acos(-1.);
			const double a = 32.*(1. - std::exp(-nu*k*k*steps/h2))/(k*k*k);
			exact += 0.5*a*a;
		}
		for (double offset : {0.060, 0.428}) {
			const auto r = oblique(2, 0., offset, steps, 60u, 0., nu, 8.*nu*speed/h2);
			const double ratio = r.kinetic/energy_scale;
			std::cout << "  Inclined start-up K/Kref=" << ratio << " exact=" << exact << "\n";
			ok &= check(r.ok && r.mean_alpha == 0. && std::abs(r.mean_rho-1.) < 2.e-6 &&
			            std::abs(ratio-exact) < 0.02*exact, "unpaired cuts recover inclined Poiseuille start-up");
		}
	}
	{
		// The inclined faces have matched pairs arbitrarily close to the
		// cut. The Stokes solution for a stopped channel has only odd modes.
		constexpr double nu = 0.05, speed = 0.005, h2 = 24.*24./2.;
		constexpr int steps = 1200;
		const auto r = oblique(1, speed, 0., steps, 60u, 0., nu);
		const double pi = std::acos(-1.);
		const double energy0 = 0.5*32.*6.*24.*speed*speed;
		// At this time all higher modes contribute less than 1e-14 to K/K0.
		const double exact = 8./(pi*pi) * std::exp(-2.*nu*pi*pi*steps/h2);
		std::cout << "  Viscous diagonal K/K0=" << r.kinetic/energy0 << " exact=" << exact << "\n";
		ok &= check(r.ok && r.mean_alpha == 0. && r.max_mach < 0.02 &&
		            std::abs(r.kinetic/energy0 - exact) < 0.1*exact,
		            "a viscous matched cut follows unforced Stokes decay");
	}
	{
		const auto r = oblique(2, 0.05, 0, 2400);
		const auto shifted = oblique(2, 0.05, 8, 2400);
		constexpr double mass = 64.*6.*24.;
		constexpr double ke = 0.5 * mass * 0.05 * 0.05;
		std::cout << "  Oblique decay K/K0=" << r.kinetic/ke << "\n";
		ok &= check(r.ok && r.mean_alpha > 0.99 && r.kinetic > 0. && r.kinetic < ke &&
		            r.thermal > 0. && std::abs(r.mass/mass-1.) < 2.e-6,
		            "unforced oblique channel loses kinetic energy in the log layer");
		ok &= check(shifted.ok && std::abs(shifted.kinetic-r.kinetic) < 1.e-4*ke &&
		            std::abs(shifted.thermal-r.thermal) < 1.e-4*ke,
		            "periodic fragments share the mass and energy balance independently of the seam position");
	}
	{
		// All cells see the same uniform tangential flow, including the
		// twelve-cut riser whose centre is only 0.04 lu from the wall.
		const auto r = oblique(8, 0.025, 0, 1);
		const double drag = (8.*r.fx - r.fz)/std::sqrt(65.);
		const double q_area = 0.025*0.025*256.*6.*std::sqrt(65.)/8.;
		std::cout << "  Shallow incline alpha=" << r.mean_alpha << " first impulse/qA=" << drag/q_area << "\n";
		ok &= check(r.ok && r.has_balance && r.mean_alpha > 0.99999 &&
		            drag > 0. && drag < q_area,
		            "one log-layer regime across a shallow plane without a startup impulse above the dynamic head");
	}

	// Compare the initial impulse with the requested shear before a
	// velocity gradient develops. Later the layer can turn relative to its probe.
	for (int sign : {-1, 1}) {
		const double u = 0.05/std::sqrt(2.);
		const auto start = oblique(3, u, 0., 1, 1u, sign*u);
		const auto run = oblique(3, u, 0., 4800, 1u, sign*u);
		std::cout << "  Periodic cut-band balance max = " << run.control_error << "\n";
		ok &= check(run.control_intervals == 4799u && run.control_error < 1.e-3,
		            "periodic transfers include angular momentum crossing global seams");
		auto section = [](const auto& f) { return (3.*f[0] - f[2])/std::sqrt(10.); };
		auto parallel = [&](const auto& f) { return section(f) + sign*f[1]; };
		auto cross = [&](const auto& f) { return section(f) - sign*f[1]; };
		const double first = parallel(start.friction_impulse);
		const double model = parallel(run.friction_impulse);
		const double error = cross(run.impulse) - cross(run.friction_impulse);
		std::cout << "  Mixed tangent sign=" << sign << " startup J/F="
		          << (first > 0. ? parallel(start.impulse)/first : 0.)
		          << " cross error/F=" << (model > 0. ? error/model : 0.) << "\n";
		ok &= check(start.ok && first > 0. && std::abs(parallel(start.impulse)-first) < 0.35*first,
		            "uniform oblique start transfers shear on the kinetic scale");
		ok &= check(run.ok && run.sampling_steps.size() == 4800 && model > 0. &&
		            std::abs(error) < 0.08*model && std::abs(parallel(run.impulse)-model) < 0.12*model,
		            "oblique flow preserves both tangential components of the wall impulse");
		if (sign == 1) {
			const auto sparse = oblique(3, u, 0., 4800, 37u, sign*u);
			ok &= check(sparse.ok && sparse.has_gap_terms && sparse.sampling_steps.size() == 130 &&
			            sparse.sampling_steps.back() == 4800 &&
			            std::abs(sparse.kinetic - run.kinetic) < 1.e-6 &&
			            std::abs(sparse.fx - run.fx) + std::abs(sparse.fy - run.fy) +
			            std::abs(sparse.fz - run.fz) < 1.e-7,
			            "skipping reductions leaves the final impulse and kinetic energy unchanged");
			for (std::size_t k = 0; k < sparse.gap.size(); ++k)
				ok &= check(std::abs(sparse.gap[k] - run.gap[k]) < 1.e-7,
				            "sparse sampling preserves each final force and moment discrepancy");
		}
	}

	// Near-wall fluid can supply much of the initial impulse. Continue
	// through the slower transfer from outside the cut band. Resolve the
	// error along both independent tangents before taking its magnitude.
	{
		const double u = 0.05 / std::sqrt(2.);
		const auto r = oblique(3, u, 0., 36000, 1u, u);
		auto section = [](const auto& f) { return (3.*f[0] - f[2]) / std::sqrt(10.); };
		const double error = std::hypot(section(r.impulse) - section(r.friction_impulse),
		                                r.impulse[1] - r.friction_impulse[1]);
		const double model = std::hypot(section(r.friction_impulse), r.friction_impulse[1]);
		std::cout << "  Developed oblique flow impulse mismatch = "
		          << (model > 0. ? error/model : -1.) << "\n";
		ok &= check(r.ok && r.control_intervals == 35999u && r.control_error < 1.e-3 &&
		            model > 0. && error < 0.25*model,
		            "sustained momentum transfer follows both components of oblique wall shear");
	}

	// A plane with a fluid point almost on the wall still has a unique
	// normal. A floor on the extrapolation distance alone can turn
	// adiabatic shear into an energy source for the bulk motion.
	double first_decay = 0.;
	for (double dz : {0., -0.020}) {
		const auto r = oblique(3, 0.05, dz, 4800, 1u);
		constexpr double mass = 96.*6.*24.;
		constexpr double ke = 0.5*mass*0.05*0.05;
		// The final decay rate can look plausible after excessive braking
		// during startup. Integrate actual and modeled tangential impulse.
		const double drag = 3.*r.impulse[0] - r.impulse[2];
		const double shear = 3.*r.friction_impulse[0] - r.friction_impulse[2];
		std::cout << "  Near-contact decay dz=" << dz << " K/K0=" << r.kinetic/ke
		          << " impulse/shear=" << (shear > 0. ? drag/shear : 0.) << "\n";
		ok &= check(r.sampling_steps.size() == 4800 && shear > 0. && std::abs(drag-shear) < 0.15*shear,
		            "integrated tangential impulse follows the wall law through startup");
		ok &= check(r.ok && r.kinetic > 0. && r.kinetic < ke && r.thermal > 0. &&
		            std::abs(r.mass/mass-1.) < 2.e-6,
		            "an unforced near-contact inclined channel must dissipate kinetic energy");
		if (dz == 0.) first_decay = r.kinetic;
		else ok &= check(std::abs(r.kinetic-first_decay) < 0.01*ke,
		                 "near-contact translation changes decay by less than one percent of initial energy");
	}

	// Each prism has an invariant tangent along its span, including
	// at a ridge. Uniform axial flow has zero transverse mass current.
	// Check the first impulse before different velocity profiles develop.
	// The offset box has rays entering one face and leaving another.
	// Permute all axes to expose coordinate-order dependence at its edges.
	for (int i = 0; i < 9; ++i) {
		const int axis = i % 3;
		const bool diamond = i < 3;
		const int a = (axis + 1) % 3, b = (axis + 2) % 3;
		std::array<int, 3> grid{32,32,32};
		std::array<double, 3> center{16.,16.,16.}, angles{}, velocity{};
		const double width = 5.*std::sqrt(2.);
		std::array<double, 3> size{width,width,width};
		grid[axis] = 6;
		size[axis] = 18.;
		center[axis] = 3.;
		if (i >= 6) {
			center[a] = 16.17;
			center[b] = 16.21;
			size[a] = 5.;
			size[b] = 8.;
			angles[axis] = 23.;
		} else if (diamond) {
			center[a] = 16.5;
			angles[axis] = 45.;
		} else {
			center[a] = 16.17;
			center[b] = 16.21;
			size[a] = 7.;
			size[b] = 8.;
		}
		velocity[axis] = 0.05;
		std::ostringstream deck;
		deck << std::setprecision(15);
		auto triple = [&](const char* key, const auto& v) {
			deck << key << " = [" << v[0] << ", " << v[1] << ", " << v[2] << "]\n";
		};
		deck << "[units]\nmode = \"lattice\"\n[domain]\n";
		triple("resolution", grid);
		deck << R"(
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
ddf_storage = "FP32"
[time]
steps = 1
[physics]
kinematic_viscosity = 0.00001
[physics.curved_wall]
enabled = true
mode = "wall_model"
exchange_distance_lu = 2.0
[initial]
temperature = 0.22
)";
		triple("velocity", velocity);
		deck << "[[geometry]]\nname = \"prism\"\ntype = \"box\"\ncurved_wall = true\n";
		triple("center", center);
		triple("size", size);
		triple("rotate_deg", angles);
		deck << "[output]\nvtk = false\n";
		const auto r = run_deck_string(deck.str(), "prism_" + std::to_string(i), 1u);
		const double shear = r.friction_impulse[axis];
		std::cout << "  Prism axis=" << axis << " angle=" << angles[axis]
		          << " impulse=" << r.impulse[axis] << " shear=" << shear << "\n";
		ok &= check(r.ok && r.has_balance && r.mean_alpha > 0.999 && shear > 0. &&
		            std::abs(r.impulse[axis]-shear) < 0.01*shear &&
		            std::abs(r.impulse[a])+std::abs(r.impulse[b]) < 0.01*shear,
		            "uniform axial flow over a prism transfers its modeled shear without a transverse impulse");
	}

	// A translating pair of adiabatic plates does work U * delta(P_x).
	// A pair held at different temperatures has a linear conduction profile.
	// Reversing the mesh order must not remove the first plate's thermal tag.
	const auto plates = [](const std::string& mode, const bool moving, const bool reverse) {
		std::ostringstream deck;
		deck << R"(
[units]
mode = "lattice"
[domain]
resolution = [16,24,8]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
kbc_gamma = 1.4
kbc_entropic_thermal_coeff = 0.0
ddf_storage = "FP32"
[time]
steps = )" << (moving ? 1 : 4800) << R"(
[physics]
kinematic_viscosity = 0.02
[physics.curved_wall]
enabled = )" << (mode == "plain" ? "false" : "true") << R"(
mode = ")" << (mode == "plain" ? "bouzidi" : mode) << R"("
[initial]
temperature = 0.22
velocity = [0.0,0.0,0.0]
)";
		for (const bool upper : {reverse, !reverse}) {
			deck << "[[geometry]]\ntype = \"box\"\nname = \"" << (upper ? "hot" : "cold") << "\"\n"
			     << "min = [-1.0," << (upper ? 20 : -1) << ",-1.0]\n"
			     << "max = [17.0," << (upper ? 25 : 4) << ",9.0]\n";
			if (moving) deck << "velocity = [0.05,0.0,0.0]\n";
			else deck << "temperature = " << (upper ? 0.24 : 0.20) << "\n";
		}
		deck << "[output]\nvtk = false\n";
		return run_deck_string(deck.str(), "plates_" + mode + (moving ? "_moving" : "_fixed"));
	};
	for (const std::string mode : {"bouzidi", "wall_model"}) {
		const auto r = plates(mode, true, false);
		const double work = -0.05 * r.fx;
		const double delta_e = r.kinetic + 2.5 * r.thermal;
		std::cout << "  Plate work " << mode << " dE=" << delta_e << " -U*Fx=" << work << "\n";
		ok &= check(r.ok && r.mass > 0 && work > 0 && std::abs(r.mean_rho-1.0) < 2.e-6 &&
		            std::abs(delta_e - work) < 0.002 * work, mode + " plate work equals energy gain");
	}
	// The periodic slab advances one z-period over x. Its two box fragments
	// are separate balance groups. Co-translation should not remove bulk
	// kinetic energy at the stair steps, including across a GPU split.
	for (const std::string mode : {"bouzidi", "wall_model"}) {
		std::ostringstream deck;
		deck << R"(
[units]
mode = "lattice"
[domain]
resolution = [128,6,32]
gpu_split = [)" << (num_gpus > 1 ? 2 : 1) << R"(,1,1]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
ddf_storage = "FP32"
[time]
steps = 400
[physics]
kinematic_viscosity = 0.005
[physics.curved_wall]
enabled = true
mode = ")" << mode << R"("
[initial]
temperature = 0.22
velocity = [0.121267812518,0.0,-0.030316953130]
)";
		for (int i = 0; i < 2; ++i) {
			deck << "[[geometry]]\ntype = \"box\"\nname = \"slab_" << i << "\"\n"
			     << "center = [64.0,3.0," << (-2.979 + 32.0*i) << "]\n"
			     << "size = [384.0,14.0,7.761140001]\nrotate_deg = [0.0,14.036243468,0.0]\n"
			     << "velocity = [0.121267812518,0.0,-0.030316953130]\ncurved_wall = true\n";
		}
		deck << "[output]\nvtk = false\n";
		const auto r = run_deck_string(deck.str(), "inclined_" + mode);
		constexpr double mass = 128.0 * 6.0 * 24.0;
		const double rel_ke = r.kinetic / (0.5 * mass * 0.125 * 0.125);
		std::cout << "  Inclined co-flow " << mode << " K/K0=" << rel_ke << ", M=" << r.mass << "\n";
		ok &= check(r.ok && std::abs(r.mass / mass - 1.0) < 2.e-6 && std::abs(rel_ke - 1.0) < 0.005,
		            mode + " translating inclined walls preserve co-flow");
	}
	for (const std::string mode : {"bouzidi", "plain"}) {
		const auto a = plates(mode, false, false);
		const auto b = plates(mode, false, true);
		std::cout << "  Conduction " << mode << " T=[" << a.min_temp << "," << a.max_temp << "]\n";
		// The first and last fluid centres are half a cell from their walls.
		constexpr double half = 0.5 * (0.24 - 0.20) / 16.0;
		ok &= check(a.ok && b.ok && std::abs(a.min_temp - (0.20 + half)) < 0.0006 &&
		            std::abs(a.max_temp - (0.24 - half)) < 0.0006 &&
		            std::abs(a.min_temp-b.min_temp) < 1.e-6 && std::abs(a.max_temp-b.max_temp) < 1.e-6 &&
		            std::abs(a.mean_rho-1.0) < 5.e-6 && std::abs(b.mean_rho-1.0) < 5.e-6,
		            mode + " both prescribed temperatures survive voxelization in either order");
	}

	// Test 1b: nonzero uniform gauge on an offset, rotated, coarsely triangulated
	// surface. A nonuniform control prevents a missing pressure path passing as zero.
	enum class Surface { Box, Extrusion, Sheet, Mixed };
	auto surface_box = [](uint split, bool flowing, bool transition = false, const char* method = "stl_tangent",
	                      Surface shape = Surface::Box, std::uint64_t stride = 5u) {
		const bool through = shape == Surface::Extrusion;
		const bool sheet = shape == Surface::Sheet;
		const bool mixed = shape == Surface::Mixed;
		std::ostringstream deck;
		deck << R"(
[units]
mode = "lattice"
[domain]
resolution = [32, 32, 32]
gpu_split = [)" << split << R"(,1,1]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
ddf_storage = "FP32"
[time]
steps = )" << (flowing && !sheet && !mixed ? 12 : 1) << R"(
[physics]
kinematic_viscosity = )" << (mixed ? 0.0002 : flowing ? 0.00005 : 0.005) << R"(
[physics.curved_wall]
enabled = true
mode = "wall_model"
pressure_integration = ")" << method << R"("
confined_bounce_back = true
friction_length_m = )" << (transition ? 500.0 : 0.0) << R"(
[initial]
density = 1.15
temperature = 0.25
velocity = [)" << (flowing ? 0.05 : 0.0) << R"(, 0.0, 0.0]
[[geometry]]
type = "box"
name = "pitched"
)";
		if (sheet) {
			deck << "center = [16.22, 16.0, 16.0]\nsize = [0.2, 48.0, 48.0]\n";
		} else {
			deck << "center = [15.3, 16.2, 16.7]\n"
			     << "size = [13.0, " << (through ? 48.0 : 7.0) << ", 3.2]\n"
			     << "rotate_deg = " << (through ? "[0.0, 27.0, 0.0]" : "[15.0, 27.0, 8.0]") << "\n";
		}
		deck << R"(
[aerodynamics]
moment_center = [15.3, 16.2, 16.7]
[output]
vtk = false
)";
		return run_deck_string(deck.str(), "surface_" + std::to_string(split) + (flowing ? "_flow" : "_rest"), stride);
	};
	DeckRunResult reference;
	std::array<double, 6> impulse_reference{};
	std::array<double, 6> midpoint_reference{};
	for (uint split = 1u; split <= std::min(num_gpus, 2u); ++split) {
		// A closed body in a linear pressure field has an independent
		// nonzero load. The cut crosses the device boundary in the split run.
		std::ostringstream hydro;
		hydro << R"(
[units]
mode = "lattice"
[domain]
resolution = [48,48,48]
gpu_split = [)" << split << R"(,1,1]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
ddf_storage = "FP32"
[time]
steps = 13824
[physics]
body_force = [0.0,0.0,0.00001]
kinematic_viscosity = 0.08
[physics.curved_wall]
enabled = true
mode = "wall_model"
pressure_integration = "momentum_balance"
exchange_distance_lu = 2.0
[initial]
temperature = 0.22
[boundaries.top]
type = "wall"
[boundaries.bottom]
type = "wall"
[[geometry]]
type = "box"
name = "inclined"
center = [24.25,23.7,24.0]
size = [12.0,12.0,7.2]
rotate_deg = [0.0,23.0,0.0]
curved_wall = true
[output]
vtk = false
)";
		const auto buoyancy = run_deck_string(hydro.str(), "hydrostatic_" + std::to_string(split), 96u);
		constexpr double load = -1.e-5*12.*12.*7.2;
		std::cout << "  Hydrostatic box P/P0=" << buoyancy.pressure[2]/load
		          << " Pmid/P0=" << buoyancy.midpoint[2]/load << " J/P0=" << buoyancy.fz/load << "\n";
		ok &= check(buoyancy.ok && buoyancy.has_gap_terms && buoyancy.max_mach < 0.001 &&
		            std::abs(buoyancy.fz/load - 1.) < 0.04 && std::abs(buoyancy.midpoint[2]/load - 1.) < 0.04 &&
		            std::abs(buoyancy.midpoint[4]/(-24.25*load) - 1.) < 0.05,
		            "hydrostatic force and moment agree with displaced volume");
		if (split == 1u) midpoint_reference = buoyancy.midpoint;
		else for (std::size_t j = 0; j < midpoint_reference.size(); ++j)
			ok &= check(std::abs(buoyancy.midpoint[j]-midpoint_reference[j]) < 1.e-6,
			            "midpoint force and torque are partition independent");

		const auto rest = surface_box(split, false);
		std::cout << "  Surface integration (" << split << " GPU), uniform p: ";
		for (double value : rest.pressure) std::cout << value << ' ';
		std::cout << "\n";
		ok &= check(rest.ok && rest.has_pressure && std::fabs(rest.mean_rho - 1.15) < 1.0e-5 &&
		            std::all_of(rest.pressure.begin(), rest.pressure.end(), [](double v) { return std::abs(v) < 1.0e-5; }),
		            "uniform nonzero pressure cancels all force and torque components");
		const auto span = surface_box(split, false, false, "stl_tangent", Surface::Extrusion);
		ok &= check(span.ok && span.has_pressure &&
		            std::all_of(span.pressure.begin(), span.pressure.end(), [](double v) { return std::abs(v) < 1.e-5; }),
		            "uniform pressure cancels on a periodic extrusion across partitions");
		// No lattice node is solid. Both sides must reflect the normal flow,
		// including links across a partition. The initial impulse is 2 rho U A.
		const auto sheet = surface_box(split, true, false, "momentum_balance", Surface::Sheet);
		ok &= check(sheet.ok && sheet.has_balance && std::abs(sheet.fx - 2.*1.15*.05*32.*32.) < 1.e-3 &&
		            std::abs(sheet.fy) < 1.e-4 && std::abs(sheet.fz) < 1.e-4,
		            "sub-cell sheet blocks fluid-to-fluid links on both sides");
		// At step one the incoming flow is uniform, but different wall
		// distances produce different levels of wall-law activation.
		const auto initial = surface_box(split, true, false, "momentum_balance", Surface::Mixed);
		std::cout << "  Uniform pressure, mean alpha = " << initial.mean_alpha << "\n";
		ok &= check(initial.ok && initial.has_pressure && initial.mean_alpha > 0. && initial.mean_alpha < 1. &&
		            std::all_of(initial.pressure.begin(), initial.pressure.end(), [](double v) { return std::abs(v) < 1.e-5; }),
		            "link pressure cancels independently of local wall-law activation");
		const auto flow = surface_box(split, true);
		ok &= check(flow.ok && flow.has_pressure && std::fabs(flow.pressure[0]) > 1.0e-4, "nonzero pressure drag");
		const auto balanced = surface_box(split, true, false, "momentum_balance");
		const auto dense = surface_box(split, true, false, "momentum_balance", Surface::Box, 1u);
		std::cout << "  Cut-band momentum balance max = " << dense.control_error << "\n";
		ok &= check(dense.ok && dense.has_gap_terms && dense.control_intervals == 11u &&
		            dense.control_error < 1.e-4, "independent momentum and angular momentum from open links");
		for (std::size_t k = 0; k < 6; ++k) {
			ok &= check(std::abs(initial.cv_pressure[k]) < 1.e-5 && std::abs(initial.cv_advection[k]) < 1.e-5,
			            "uniform pressure and advection cancel over the outer control surface");
			ok &= check(std::abs(dense.cv_flux[k]-balanced.cv_flux[k]) < 1.e-6 &&
			            std::abs(dense.cv_momentum[k]-balanced.cv_momentum[k]) < 1.e-6,
			            "independent control flux and storage at a shared monitor step");
		}
		ok &= check(balanced.ok && balanced.has_balance && flow.has_balance &&
		            balanced.sampling_steps == std::vector<std::uint64_t>{5,10,12}, "step cadence including final partial interval");
		const std::array<double, 6> impulse{balanced.fx, balanced.fy, balanced.fz, balanced.tx, balanced.ty, balanced.tz};
		ok &= check(std::abs(balanced.gap[0]) > 1.e-5, "the flow must distinguish measured impulse from stress estimate");
		if (split == 1u) impulse_reference = impulse;
		for (std::size_t k = 0; k < 6; ++k) {
			const double tol = 1.e-6 * std::max(1., std::abs(impulse[k]));
			ok &= check(balanced.has_gap_terms && !flow.has_gap_terms &&
			            std::abs(balanced.gap_sum[k] - balanced.gap[k]) < tol,
			            "sampled kinetic terms explain both force and torque discrepancies");
			ok &= check(std::abs(impulse[k]-balanced.estimate[k]-balanced.gap[k]) < tol &&
			            std::abs(impulse[k]-flow.estimate[k]-flow.gap[k]) < tol &&
			            std::abs(impulse[k]-impulse_reference[k]) < tol,
			            "measured force and torque close independently of surface quadrature and GPU seam");
		}
		if (split == 1u) {
			const auto mixed = surface_box(split, true, true);
			ok &= check(mixed.ok && !flow.has_raw_friction && mixed.has_raw_friction &&
			            mixed.friction_x > 0.0 && mixed.friction_x < mixed.raw_friction_x,
			            "transition estimate reports reduced and raw smooth-wall friction");
			ok &= check(std::abs(mixed.fx - mixed.friction_x + mixed.raw_friction_x - flow.fx) < 1.e-5 &&
			            std::abs(mixed.pressure[0] - flow.pressure[0]) < 1.e-6,
			            "raw loading and pressure independent of transition estimate");
			const auto adjusted = surface_box(split, true, true, "momentum_balance");
			ok &= check(adjusted.ok && adjusted.has_raw_friction && std::abs(adjusted.fx - balanced.fx) < 1.e-5 &&
			            std::abs(adjusted.gap[0] - balanced.gap[0] + adjusted.friction_x - balanced.friction_x) < 1.e-5,
			            "transition estimate changes the audit without changing the link impulse");
		}
		if (split == 1u) reference = flow;
		else for (std::size_t k = 0; k < flow.pressure.size(); ++k) {
			ok &= check(std::fabs(flow.pressure[k] - reference.pressure[k]) < 1.e-6 * std::max(1., std::fabs(reference.pressure[k])),
			            "STL pressure force and torque agree across GPU seam");
		}
	}

	// Test 2: Bouzidi Re=40 cylinder vs Rotating Tangential Cylinder (Magnus lift)
	// -----------------------------------------------------------------------
	std::cout << "=== Test 2: Bouzidi Re=40 Cylinder & Tangential Rotating Magnus Lift ===\n";
	{
		const std::string cyl_static = R"(
[case]
name = "cyl_re40_static"
[units]
mode = "lattice"
lbm_reference_velocity = 0.05
[domain]
resolution = [128, 8, 64]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 800
[physics]
kinematic_viscosity = 0.015
[physics.sgs]
enabled = false
[physics.curved_wall]
enabled = true
mode = "bouzidi"
[initial]
velocity = [0.05, 0.0, 0.0]
[boundaries.west]
type = "velocity"
velocity = [0.05, 0.0, 0.0]
[boundaries.east]
type = "pressure"
density = 1.0
[boundaries.south]
type = "periodic"
[boundaries.north]
type = "periodic"
[boundaries.bottom]
type = "free_slip"
[boundaries.top]
type = "free_slip"
[[geometry]]
type = "cylinder"
name = "cyl"
center = [36.0, 4.0, 32.0]
radius = 6.0
height = 10.0
axis = "y"
tessellation = 64
[aerodynamics]
ref_area = 96.0
ref_length = 12.0
flow_dir = [1.0, 0.0, 0.0]
lift_dir = [0.0, 0.0, 1.0]
moment_center = [36.0, 4.0, 32.0]
[output]
vtk = false
)";
		const DeckRunResult rs = run_deck_string(cyl_static, "cyl_static");
		std::cout << "  Static Re=40 cyl: Cd=" << rs.cd << ", Cl=" << rs.cl
		          << ", mean_rho=" << rs.mean_rho << ", max_mach=" << rs.max_mach << "\n";
		ok &= check(rs.ok && rs.cd > 1.2 && rs.cd < 2.6, "Static Re=40 cylinder Cd physical");
		ok &= check(std::fabs(rs.cl) < 0.08, "Static Re=40 cylinder symmetric Cl ~ 0");

		// Now spin the exact same static cylinder tangentially (moving_voxels = false)!
		// With flow +x and omega = (0, +0.008, 0) rad/step (top moves +x, bottom moves -x):
		// Bernoulli Magnus effect creates strong positive upward lift (+z, Cl > 0.5)!
		const auto spinning_cylinder = [](const bool ramp_test) {
			return std::string(R"(
[case]
name = "cyl_re40_magnus"
[units]
mode = "lattice"
lbm_reference_velocity = 0.05
[domain]
resolution = [128, 8, 64]
[lattice]
velocity_set = "D3Q27"
)") + (ramp_test ? R"(collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
ddf_storage = "FP32"
[time]
steps = 80
)" : R"(collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 800
)") + R"([physics]
kinematic_viscosity = 0.015
[physics.sgs]
enabled = false
[physics.curved_wall]
enabled = true
mode = "bouzidi"
[initial]
velocity = [0.05, 0.0, 0.0]
[boundaries.west]
type = "velocity"
velocity = [0.05, 0.0, 0.0]
[boundaries.east]
type = "pressure"
density = 1.0
[boundaries.south]
type = "periodic"
[boundaries.north]
type = "periodic"
[boundaries.bottom]
type = "free_slip"
[boundaries.top]
type = "free_slip"
[[geometry]]
type = "cylinder"
name = "cyl_spin"
center = [36.0, 4.0, 32.0]
radius = 6.0
height = 10.0
axis = "y"
tessellation = 64
angular_velocity = [0.0, 0.008, 0.0]
rotation_center = [36.0, 4.0, 32.0]
ramp_steps = 100
moving_voxels = false
[aerodynamics]
ref_area = 96.0
ref_length = 12.0
flow_dir = [1.0, 0.0, 0.0]
lift_dir = [0.0, 0.0, 1.0]
moment_center = [36.0, 4.0, 32.0]
[output]
vtk = false
)";
		};
		const DeckRunResult rm = run_deck_string(spinning_cylinder(false), "cyl_spin");
		std::cout << "  Spinning cyl (alpha~1): Cd=" << rm.cd << ", Cl=" << rm.cl
		          << ", Ty=" << rm.ty << ", max_mach=" << rm.max_mach << "\n";
		ok &= check(rm.ok && rm.cl > 0.5, "Spinning tangential cylinder produces strong positive Magnus lift (+z)");
		ok &= check(rm.ty < 0.0, "Spinning cylinder experiences opposing viscous spin torque (Ty < 0)");

		// Stop partway through the ramp. Sharing a pinned staging buffer across
		// pending uploads changes the actual speed history. Unlike force sums,
		// these extrema do not depend on the order of atomic additions.
		const auto ramp = spinning_cylinder(true);
		const auto a = run_deck_string(ramp, "ramp_a");
		const auto b = run_deck_string(ramp, "ramp_b");
		std::cout << "  Ramp repeat: M=" << a.max_mach << "/" << b.max_mach
		          << ", Tmin=" << a.min_temp << "/" << b.min_temp << ", Tmax=" << a.max_temp << "/" << b.max_temp << "\n";
		ok &= check(a.ok && b.ok && a.max_mach > 0.0 && a.min_temp > 0.0 && a.min_temp < a.max_temp &&
		            a.max_mach == b.max_mach && a.min_temp == b.min_temp && a.max_temp == b.max_temp,
		            "Accelerating curved wall reproduces velocity and temperature extrema");
	}

	{
		// Exterior Stokes spin-up in a periodic box. The same cut node can
		// hit several facets with distinct normals. A shared projection can
		// inject radial velocity even though the cylinder remains fixed.
		constexpr double pi = 3.141592653589793;
		constexpr double nu = 0.025, radius = 16., length = 6., speed = 0.004;
		// beta = nu * step / R^2. The unbounded spin-up factor is
		// 2 + 4/pi^2 integral_0^inf exp(-beta*x*x)/(x*(J1^2(x)+Y1^2(x))) dx.
		constexpr double spin_up = 3.2412982809056388; // step 1229
		constexpr double scale = 2.*pi*nu*speed*radius*length*spin_up;
		for (const int sign : {-1, 1}) {
			std::ostringstream deck;
			deck << R"(
[case]
name = "stokes_spin"
[units]
mode = "lattice"
[domain]
resolution = [96, 6, 96]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_variant = "N1"
kbc_compressible = true
kbc_gamma = 1.4
kbc_prandtl = 0.71
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
kbc_energy_ghost_blend = 0.4
kbc_cubic_correction = true
kbc_viscosity_temp_exponent = 0.76
kbc_entropic_thermal_coeff = 1.0
kbc_positivity_guard = true
ddf_storage = "FP32"
[time]
steps = 1229
[physics]
kinematic_viscosity = )" << nu << R"(
[physics.sgs]
enabled = false
[physics.curved_wall]
enabled = true
mode = "wall_model"
exchange_distance_lu = 2.0
z0_m = 0.0
[initial]
velocity = [0.0, 0.0, 0.0]
density = 1.0
temperature = 0.22
[[geometry]]
type = "cylinder"
name = "rotor"
center = [48.231, 3.0, 48.407]
radius = 16.0
height = 18.0
axis = "y"
tessellation = 512
curved_wall = true
moving_voxels = false
rotation_center = [48.231, 3.0, 48.407]
angular_velocity = [0.0, )" << sign*speed/radius << R"(, 0.0]
[aerodynamics]
moment_center = [48.231, 3.0, 48.407]
[output]
prefix = "spin"
vtk = false
)";
			const auto r = run_deck_string(deck.str(), "stokes_spin_" + std::to_string(sign), 20u);
			std::cout << "  Stokes spin sign=" << sign << " torque ratio=" << -sign*r.ty/scale
			          << " pressure torque ratio=" << -sign*r.pressure[4]/scale << "\n";
			ok &= check(r.ok && std::abs(-sign*r.ty/scale - 1.) < 0.01,
			            "Transient exterior spin torque agrees with the Stokes solution within one percent");
			ok &= check(r.ok && r.has_pressure && std::abs(r.pressure[4]) < 0.01*scale,
			            "Pressure produces negligible torque about the cylinder axis");
		}
	}

	// -----------------------------------------------------------------------
	// Test 2b: High-curvature convex near-contact overshoot stability
	// -----------------------------------------------------------------------
	{
		// A half-cell shifted R=16 cylinder at Re=1e5 puts smooth near-contact
		// cells (h_n < 0.01) directly at the accelerating crests (along > ut_ex).
		// Without bounding local-cell extrapolation by the outer probe, Bouzidi
		// q < 0.5 reflection drives a runaway wall jet and negative drag.
		const std::string deck = R"(
[case]
name = "convex_cyl_overshoot"
[units]
mode = "lattice"
lbm_reference_velocity = 0.08324662155306964
[domain]
resolution = [192, 2, 128]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_variant = "N1"
kbc_compressible = true
kbc_gamma = 1.4
kbc_prandtl = 0.71
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
kbc_energy_ghost_blend = 0.4
kbc_cubic_correction = true
kbc_viscosity_temp_exponent = 0.76
kbc_entropic_thermal_coeff = 1.0
kbc_positivity_guard = true
ddf_storage = "FP32"
[time]
steps = 600
[physics]
kinematic_viscosity = 2.6638918896982283e-05
[physics.sgs]
enabled = true
model = "wale"
cw = 0.325
[physics.curved_wall]
enabled = true
mode = "wall_model"
exchange_distance_lu = 2.0
pressure_integration = "momentum_balance"
[initial]
velocity = [0.08324662155306964, 0.0, 0.0]
density = 1.0
temperature = 0.22
[boundaries.west]
type = "velocity"
velocity = [0.08324662155306964, 0.0, 0.0]
[boundaries.east]
type = "pressure"
density = 1.0
[boundaries.bottom]
type = "free_slip"
[boundaries.top]
type = "free_slip"
[[geometry]]
type = "cylinder"
name = "cyl"
center = [64.0, 1.0, 64.5]
radius = 16.0
height = 12.0
axis = "y"
tessellation = 320
curved_wall = true
[output]
vtk = false
)";
		const auto r = run_deck_string(deck, "convex_cyl_overshoot", 1u);
		std::cout << "  Convex near-contact cylinder: Fx=" << r.fx
		          << " eo_amp=" << r.fx_even_odd_amp << " max_mach=" << r.max_mach << "\n";
		ok &= check(r.ok && r.max_mach < 0.40 && r.fx > 0.0 && r.fx_even_odd_amp < 0.005,
		            "Half-cell shifted high-Re cylinder avoids overshoot jet, negative drag, and period-2 oscillation");
	}

	// -----------------------------------------------------------------------
	// Test 2c: Thin tapered blade fluid-side sharp-edge visibility
	// -----------------------------------------------------------------------
	{
		// A periodic tapered thin sheet (thickness 1.2..1.8 lu < sqrt(3) lu)
		// has non-parallel opposing faces (dot(n_top, n_bot) > -1 + 1e-5).
		// Fluid cells on one side must not treat the unseen back face across
		// the solid core as a sharp geometric junction.
		const auto stl_path = std::filesystem::temp_directory_path() / "coollbm_cw_thin_taper_sheet.stl";
		{
			constexpr int nx = 32;
			constexpr float y0 = -4.0f, y1 = 10.0f;
			constexpr float pi = 3.14159265358979323846f;
			auto z_half = [&](int ix) {
				const float x = static_cast<float>(ix);
				return 0.75f + 0.04f * std::cos(2.0f * pi * x / static_cast<float>(nx));
			};
			struct Tri { float n[3], a[3], b[3], c[3]; };
			std::vector<Tri> tris;
			auto add_tri = [&](std::array<float, 3> a, std::array<float, 3> b, std::array<float, 3> c) {
				const float ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
				const float vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
				float nx_v = uy * vz - uz * vy, ny_v = uz * vx - ux * vz, nz_v = ux * vy - uy * vx;
				const float len = std::sqrt(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v);
				if (len > 1.0e-12f) { nx_v /= len; ny_v /= len; nz_v /= len; }
				tris.push_back(Tri{{nx_v, ny_v, nz_v}, {a[0], a[1], a[2]}, {b[0], b[1], b[2]}, {c[0], c[1], c[2]}});
			};
			auto add_quad = [&](std::array<float, 3> a, std::array<float, 3> b,
			                    std::array<float, 3> c, std::array<float, 3> d) {
				add_tri(a, b, c);
				add_tri(a, c, d);
			};
			for (int i = -4; i < nx + 4; ++i) {
				const float x0 = static_cast<float>(i), x1 = static_cast<float>(i + 1);
				const float zt0 = 16.0f + z_half(i), zt1 = 16.0f + z_half(i + 1);
				const float zb0 = 16.0f - z_half(i), zb1 = 16.0f - z_half(i + 1);
				// Top face (+z outward)
				add_quad({x0, y0, zt0}, {x1, y0, zt1}, {x1, y1, zt1}, {x0, y1, zt0});
				// Bottom face (-z outward)
				add_quad({x0, y0, zb0}, {x0, y1, zb0}, {x1, y1, zb1}, {x1, y0, zb1});
				// Side caps at y0 (-y) and y1 (+y)
				add_quad({x0, y0, zb0}, {x1, y0, zb1}, {x1, y0, zt1}, {x0, y0, zt0});
				add_quad({x0, y1, zb0}, {x0, y1, zt0}, {x1, y1, zt1}, {x1, y1, zb1});
			}
			// End caps at x = -4 (-x) and x = nx + 4 (+x)
			const float zt_l = 16.0f + z_half(-4), zb_l = 16.0f - z_half(-4);
			const float zt_r = 16.0f + z_half(nx + 4), zb_r = 16.0f - z_half(nx + 4);
			add_quad({-4.0f, y0, zb_l}, {-4.0f, y0, zt_l}, {-4.0f, y1, zt_l}, {-4.0f, y1, zb_l});
			add_quad({static_cast<float>(nx + 4), y0, zb_r}, {static_cast<float>(nx + 4), y1, zb_r},
			         {static_cast<float>(nx + 4), y1, zt_r}, {static_cast<float>(nx + 4), y0, zt_r});
			std::ofstream fout(stl_path, std::ios::binary);
			char hdr[80] = {};
			fout.write(hdr, 80);
			const std::uint32_t ntri = static_cast<std::uint32_t>(tris.size());
			fout.write(reinterpret_cast<const char*>(&ntri), 4);
			const std::uint16_t attr = 0u;
			for (const Tri& t : tris) {
				fout.write(reinterpret_cast<const char*>(t.n), 12);
				fout.write(reinterpret_cast<const char*>(t.a), 12);
				fout.write(reinterpret_cast<const char*>(t.b), 12);
				fout.write(reinterpret_cast<const char*>(t.c), 12);
				fout.write(reinterpret_cast<const char*>(&attr), 2);
			}
		}
		std::ostringstream deck;
		deck << R"(
[case]
name = "thin_taper_sheet"
[units]
mode = "lattice"
lbm_reference_velocity = 0.08
[domain]
resolution = [32, 4, 32]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_variant = "N1"
kbc_compressible = true
kbc_gamma = 1.4
kbc_prandtl = 0.71
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
kbc_energy_ghost_blend = 0.4
kbc_cubic_correction = true
kbc_viscosity_temp_exponent = 0.76
kbc_entropic_thermal_coeff = 1.0
kbc_positivity_guard = true
ddf_storage = "FP32"
[time]
steps = 1200
[physics]
kinematic_viscosity = 1.0e-5
[physics.sgs]
enabled = false
[physics.curved_wall]
enabled = true
mode = "wall_model"
exchange_distance_lu = 2.0
pressure_integration = "momentum_balance"
[initial]
velocity = [0.08, 0.0, 0.0]
density = 1.0
temperature = 0.22
[[geometry]]
type = "stl"
name = "sheet"
file = ")" << stl_path.generic_string() << R"("
curved_wall = true
[output]
vtk = false
)";
		const auto r = run_deck_string(deck.str(), "thin_taper_sheet", 120u);
		std::error_code rm_ec;
		std::filesystem::remove(stl_path, rm_ec);
		std::cout << "  Thin tapered sheet: Fx=" << r.fx << " gap_x=" << r.gap[0]
		          << " mean_alpha=" << r.mean_alpha << " max_mach=" << r.max_mach << "\n";
		ok &= check(r.ok && r.has_balance && r.mean_alpha > 0.99 && r.max_mach < 0.25 && r.fx > 0.0 &&
		            std::abs(r.gap[0]) < 0.15 * std::abs(r.fx),
		            "Thin tapered sheet keeps fluid-side smooth wall-law behavior without back-face junction collapse");
	}

	// -----------------------------------------------------------------------
	// Test 3: High-Re Wall-Modelled Curved Sphere (WALE + Reichardt WM) & 2-GPU Parity
	// -----------------------------------------------------------------------
	std::cout << "=== Test 3: High-Re Curved Sphere (WALE + Reichardt WM) & Multi-GPU Parity ===\n";
	auto make_sphere_wm_deck = [](const uint dx_split) {
		return std::string(R"(
[case]
name = "sphere_high_re_wm"
[units]
mode = "si"
reference_velocity = 40.0
lbm_reference_velocity = 0.08
density = 1.225
[domain]
size = [2.4, 1.2, 1.2]
origin = [-0.6, -0.6, -0.6]
resolution = [96, 48, 48]
gpu_split = [)") + std::to_string(dx_split) + R"(, 1, 1]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 2000
[physics]
kinematic_viscosity = 1.5e-5
[physics.sgs]
enabled = true
model = "wale"
cw = 0.325
[physics.wall_model]
enabled = true
z0_horizontal = 0.0
z0_vertical = 0.0
[physics.curved_wall]
enabled = true
mode = "wall_model"
exchange_distance_lu = 1.5
[initial]
velocity = [40.0, 0.0, 0.0]
[boundaries.west]
type = "velocity"
velocity = [40.0, 0.0, 0.0]
[boundaries.east]
type = "pressure"
density = 1.225
[boundaries.south]
type = "free_slip"
[boundaries.north]
type = "free_slip"
[boundaries.bottom]
type = "free_slip"
[boundaries.top]
type = "free_slip"
[[geometry]]
type = "sphere"
name = "sphere"
center = [0.0, 0.0, 0.0]
radius = 0.20
tessellation = 64
[aerodynamics]
ref_area = 0.1256637
ref_length = 0.40
flow_dir = [1.0, 0.0, 0.0]
lift_dir = [0.0, 0.0, 1.0]
moment_center = [0.0, 0.0, 0.0]
[output]
vtk = false
)";
	};
	const DeckRunResult sp1 = run_deck_string(make_sphere_wm_deck(1u), "sphere_wm_1gpu");
	std::cout << "  Sphere Re~1.1e6 (1-GPU): Cd=" << sp1.cd << ", Cl=" << sp1.cl << ", Cs=" << sp1.cs
	          << ", mean_rho=" << sp1.mean_rho << ", max_mach=" << sp1.max_mach << "\n";
	ok &= check(sp1.ok && sp1.cd > 0.08 && sp1.cd < 0.75, "High-Re Reichardt curved sphere Cd in physical range");
	ok &= check(std::fabs(sp1.cl) < 0.08 && std::fabs(sp1.cs) < 0.08, "High-Re sphere symmetric Cl, Cs ~ 0");
	ok &= check(sp1.max_mach < 0.40, "High-Re sphere Mach stable");

	if (num_gpus >= 2u) {
		const DeckRunResult sp2 = run_deck_string(make_sphere_wm_deck(2u), "sphere_wm_2gpu");
		const double rel_cd = std::fabs(sp1.cd - sp2.cd) / std::max(1.0e-6, std::fabs(sp1.cd));
		std::cout << "  Sphere Re~1.1e6 (2-GPU cut through sphere): Cd=" << sp2.cd << " (rel diff=" << rel_cd << ")\n";
		ok &= check(sp2.ok && rel_cd < 1.0e-4, "High-Re curved sphere 1-GPU vs 2-GPU cut-plane parity (< 1e-4)");
	}

	// -----------------------------------------------------------------------
	// Test 4: 128^3 Throughput Retention Benchmark (Baseline vs CurvedWall WM)
	// -----------------------------------------------------------------------
	std::cout << "=== Test 4: 128^3 Sphere Throughput Retention Benchmark ===\n";
	auto make_bench = [](const bool cw_on) {
		return std::string(R"(
[case]
name = "cw_bench"
[units]
mode = "lattice"
lbm_reference_velocity = 0.05
[domain]
resolution = [128, 128, 128]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 200
[physics]
kinematic_viscosity = 0.001
[physics.sgs]
enabled = true
model = "smagorinsky"
cs = 0.14
[physics.curved_wall]
enabled = )") + (cw_on ? "true" : "false") + R"(
mode = "wall_model"
[initial]
velocity = [0.05, 0.0, 0.0]
[boundaries.west]
type = "velocity"
velocity = [0.05, 0.0, 0.0]
[boundaries.east]
type = "pressure"
density = 1.0
[boundaries.south]
type = "free_slip"
[boundaries.north]
type = "free_slip"
[boundaries.bottom]
type = "free_slip"
[boundaries.top]
type = "free_slip"
[[geometry]]
type = "sphere"
name = "sphere"
center = [48.0, 64.0, 64.0]
radius = 16.0
tessellation = 48
[output]
vtk = false
)";
	};
	const DeckRunResult b_base = run_deck_string(make_bench(false), "bench_base");
	const DeckRunResult b_cw = run_deck_string(make_bench(true), "bench_cw");
	const double ret = b_base.mlups > 0.0 ? (100.0 * b_cw.mlups / b_base.mlups) : 0.0;
	std::cout << "  Baseline 128^3       : " << b_base.mlups << " MLUPS\n";
	std::cout << "  CurvedWall WM 128^3  : " << b_cw.mlups << " MLUPS (" << ret << "% retention)\n";
	// At tiny 128^3 (2.1M cells), 4 TB/s Hopper GPUs finish stream_collide in <0.5 ms/step,
	// so fixed CUDA launch latency caps small-grid retention near ~82% (whereas >=92% on >=256^3).
	ok &= check(b_base.ok && b_cw.ok && ret >= 80.0, "CurvedWall WM throughput retention >= 80% at 128^3");

	if (!ok) return 1;
	std::cout << "[PASS] All CurvedWall (Bouzidi + Reichardt WM + Tangential Rotating Wall) GPU tests succeeded!\n";
	return 0;
}
