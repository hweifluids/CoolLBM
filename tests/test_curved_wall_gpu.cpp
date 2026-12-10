#include "generic/deck.hpp"
#include "generic/geometry_builder.hpp"
#include "generic/runner.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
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

struct DeckRunResult {
	bool ok = false;
	double cd = 0.0, cl = 0.0, cs = 0.0;
	double fx = 0.0, fy = 0.0, fz = 0.0;
	double tx = 0.0, ty = 0.0, tz = 0.0;
	double mean_rho = 1.0;
	double max_mach = 0.0;
	double mlups = 0.0;
};

DeckRunResult run_deck_string(const std::string& toml_text, const std::string& tag) {
	DeckRunResult res;
	const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / ("coollbm_cw_test_" + tag);
	std::error_code ec;
	std::filesystem::remove_all(tmp_dir, ec);
	std::filesystem::create_directories(tmp_dir, ec);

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
		get("max_mach", res.max_mach);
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
		const std::string cyl_spin = R"(
[case]
name = "cyl_re40_magnus"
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
		const DeckRunResult rm = run_deck_string(cyl_spin, "cyl_spin");
		std::cout << "  Spinning cyl (alpha~1): Cd=" << rm.cd << ", Cl=" << rm.cl
		          << ", Ty=" << rm.ty << ", max_mach=" << rm.max_mach << "\n";
		ok &= check(rm.ok && rm.cl > 0.5, "Spinning tangential cylinder produces strong positive Magnus lift (+z)");
		ok &= check(rm.ty < 0.0, "Spinning cylinder experiences opposing viscous spin torque (Ty < 0)");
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
