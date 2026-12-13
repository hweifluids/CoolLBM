#include "box_nesting.hpp"
#include "generic/deck.hpp"
#include "generic/runner.hpp"
#include "gpu/device.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace coollbm;
using namespace coollbm::generic;

namespace {

bool check(const bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        return false;
    }
    std::cout << "[PASS] " << msg << "\n";
    return true;
}

struct MonitorRow {
    bool valid = false;
    double step = 0.0;
    double mlups = 0.0;
    double max_u = 0.0;
    double mean_u = 0.0;
    double max_mach = 0.0;
    double fluid_mass = 0.0;
    double mean_rho = 0.0;
    double rho_dev_rms = 0.0;
    double mean_temp = 0.0;
    double ke = 0.0;
    double cd = 0.0;
    double cl = 0.0;
    double cs = 0.0;
};

struct RunOut {
    bool ok = false;
    RunSummary summary;
    std::vector<MonitorRow> rows;
};

RunOut run_deck_text(const std::string& toml_text,
                     const std::string& tag,
                     const std::filesystem::path& resume_ckpt = {},
                     const std::filesystem::path& save_ckpt = {},
                     std::uint64_t telemetry_interval_ms = 20u) {
    RunOut out;
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / ("coollbm_box_test_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);

    CoolLBMDeck deck;
    std::string err;
    if (!parse_coollbm_deck_text(toml_text, tmp, deck, err)) {
        std::cerr << "Deck parse failed (" << tag << "): " << err << "\n";
        return out;
    }
    deck.output_dir = tmp.string();
    deck.output_prefix = tag;

    RunControlOptions opts;
    opts.emit_telemetry = true;
    opts.telemetry_interval_ms = telemetry_interval_ms;
    opts.resume_checkpoint = resume_ckpt;
    opts.save_checkpoint = save_ckpt;
    out.ok = run_coollbm_case(deck, out.summary, opts);
    if (!out.ok) {
        std::cerr << "Deck run failed (" << tag << "): " << out.summary.error << "\n";
        return out;
    }

    const std::filesystem::path csv_path = tmp / "monitors" / (tag + "_monitors.csv");
    std::ifstream in(csv_path);
    std::string header, line;
    if (in.is_open() && std::getline(in, header)) {
        std::vector<std::string> hcols;
        {
            std::stringstream hs(header);
            std::string htok;
            while (std::getline(hs, htok, ',')) hcols.push_back(htok);
        }
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            std::vector<double> cols;
            std::stringstream ss(line);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                try { cols.push_back(std::stod(tok)); } catch (...) { cols.push_back(0.0); }
            }
            if (cols.size() >= 31u) {
                auto get_col = [&](const std::string& name, const std::size_t fallback) {
                    for (std::size_t i = 0u; i < hcols.size() && i < cols.size(); ++i) {
                        if (hcols[i] == name) return cols[i];
                    }
                    return fallback < cols.size() ? cols[fallback] : 0.0;
                };
                MonitorRow r;
                r.valid = true;
                r.step = get_col("step", 0u);
                r.mlups = get_col("mlups", 2u);
                r.max_u = get_col("max_u", 4u);
                r.mean_u = get_col("mean_u", 5u);
                r.max_mach = get_col("max_mach", 7u);
                r.ke = get_col("kinetic_energy", 12u);
                r.fluid_mass = get_col("fluid_mass", 14u);
                r.mean_rho = get_col("mean_rho", 15u);
                r.rho_dev_rms = get_col("rho_dev_rms", 16u);
                r.mean_temp = get_col("mean_temp", 17u);
                r.cd = get_col("cd", 28u);
                r.cl = get_col("cl", 29u);
                r.cs = get_col("cs", 30u);
                out.rows.push_back(r);
            }
        }
    }
    std::filesystem::remove_all(tmp, ec);
    return out;
}

} // namespace

int main() {
    const auto devs = coollbm::gpu::list_devices();
    if (devs.empty()) {
        std::cout << "[SKIP] No CUDA GPU detected.\n";
        return 77;
    }

    bool ok = true;

    // -----------------------------------------------------------------------
    // Test 1: Deck parsing, TOML roundtrip & validation of [[nesting.boxes]]
    // -----------------------------------------------------------------------
    std::cout << "=== Test 1: [[nesting.boxes]] Deck Parsing & Validation ===\n";
    {
        const std::string src = R"(
[case]
name = "box_roundtrip"
[units]
mode = "lattice"
lbm_reference_velocity = 0.05
[domain]
resolution = [48, 32, 32]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 10
[physics]
kinematic_viscosity = 0.01
[nesting]
enabled = true
[[nesting.boxes]]
name = "outer_box"
min = [10.0, 6.0, 0.0]
max = [38.0, 26.0, 22.0]
[[nesting.boxes]]
name = "inner_box"
min = [16.0, 10.0, 0.0]
max = [30.0, 22.0, 14.0]
[output]
vtk = false
)";
        CoolLBMDeck d1, d2;
        std::string err;
        ok &= check(parse_coollbm_deck_text(src, ".", d1, err), "Parse 2-box [[nesting.boxes]] deck");
        ok &= check(d1.nesting_enabled && d1.nesting_boxes.size() == 2u, "Parsed 2 nested 3D boxes");
        const std::string formatted = format_coollbm_deck_toml(d1);
        ok &= check(parse_coollbm_deck_text(formatted, ".", d2, err), "Roundtrip formatted [[nesting.boxes]] TOML");
        ok &= check(d2.nesting_boxes.size() == 2u && d2.nesting_boxes[1].name == "inner_box", "Preserved box names and count");

        // Reject simultaneous z_interfaces and boxes
        const std::string bad = src + "\n";
        CoolLBMDeck d_bad;
        std::string bad_toml = R"(
[case]
name = "bad_mix"
[units]
mode = "lattice"
lbm_reference_velocity = 0.05
[domain]
resolution = [32, 32, 32]
[time]
steps = 5
[physics]
kinematic_viscosity = 0.01
[nesting]
enabled = true
z_interfaces = [10.0]
[[nesting.boxes]]
min = [8.0, 8.0, 8.0]
max = [24.0, 24.0, 24.0]
)";
        ok &= check(!parse_coollbm_deck_text(bad_toml, ".", d_bad, err), "Reject mixing z_interfaces and [[nesting.boxes]]");
    }

    // -----------------------------------------------------------------------
    // Test 2: Oblique Uniform Flow Across 6-Face Floating Box & Ground-Touching 3-Level Box
    // -----------------------------------------------------------------------
    std::cout << "=== Test 2: Oblique Uniform Flow Across 2-Level Floating & 3-Level Ground-Touching Boxes ===\n";
    {
        // 2-level fully-floating 3D box (all 6 faces internal + 12 edges + 8 corners, periodic domain)
        const std::string deck_float = R"(
[case]
name = "box_uniform_float"
[units]
mode = "lattice"
lbm_reference_velocity = 0.06
[domain]
resolution = [40, 32, 32]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 120
[physics]
kinematic_viscosity = 0.01
[physics.sgs]
enabled = true
model = "wale"
[initial]
velocity = [0.05, 0.015, 0.01]
[nesting]
enabled = true
[[nesting.boxes]]
name = "floating_2x"
min = [12.0, 10.0, 10.0]
max = [28.0, 22.0, 22.0]
[output]
vtk = false
)";
        const RunOut rf = run_deck_text(deck_float, "uniform_float");
        ok &= check(rf.ok && rf.rows.size() >= 2u, "2-level floating 3D box with WALE completed");
        if (!rf.rows.empty()) {
            const auto& first = rf.rows.front();
            const auto& last = rf.rows.back();
            const double u_ref = std::sqrt(0.05 * 0.05 + 0.015 * 0.015 + 0.01 * 0.01);
            const double rel_mass = std::fabs(last.fluid_mass - first.fluid_mass) / std::max(1.0, first.fluid_mass);
            const double rel_u = std::fabs(last.mean_u - u_ref) / u_ref;
            const double rel_max_u = std::fabs(last.max_u - u_ref) / u_ref;
            std::cout << "  Floating 2-level oblique uniform: rel_mass=" << rel_mass
                      << ", mean_u=" << last.mean_u << " (ref=" << u_ref << "), max_u=" << last.max_u
                      << ", rho_dev_rms=" << last.rho_dev_rms << "\n";
            ok &= check(rel_mass < 1.0e-4, "Floating 2-level 3D box exact mass conservation (< 1e-4)");
            ok &= check(rel_u < 1.0e-3 && rel_max_u < 5.0e-3, "Floating 2-level 3D box zero velocity kink across 6 faces + 8 corners");
            ok &= check(last.rho_dev_rms < 1.0e-3, "Floating 2-level 3D box zero spurious pressure wave");
        }

        // 3-level ground-touching 3D box chain (L0 > L1 > L2) touching rolling-road/free-slip floor + inlet/outlet
        const std::string deck_3lvl = R"(
[case]
name = "box_uniform_3level_ground"
[units]
mode = "lattice"
lbm_reference_velocity = 0.05
[domain]
resolution = [48, 32, 24]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 80
[physics]
kinematic_viscosity = 0.01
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
type = "velocity"
velocity = [0.05, 0.0, 0.0]
[boundaries.top]
type = "free_slip"
[nesting]
enabled = true
[[nesting.boxes]]
name = "L1_2x"
min = [10.0, 6.0, 0.0]
max = [38.0, 26.0, 14.0]
[[nesting.boxes]]
name = "L2_4x"
min = [16.0, 10.0, 0.0]
max = [32.0, 22.0, 9.0]
[output]
vtk = false
)";
        const RunOut r3 = run_deck_text(deck_3lvl, "uniform_3level");
        ok &= check(r3.ok && !r3.rows.empty(), "3-level ground-touching rolling-road 3D box chain completed");
        if (!r3.rows.empty()) {
            const auto& last = r3.rows.back();
            std::cout << "  3-level ground-touching: mean_u=" << last.mean_u << ", max_u=" << last.max_u
                      << ", mean_rho=" << last.mean_rho << ", rho_dev_rms=" << last.rho_dev_rms << "\n";
            ok &= check(std::fabs(last.mean_u - 0.05) < 1.0e-3 && std::fabs(last.max_u - 0.05) < 5.0e-3,
                        "3-level coplanar rolling-road seam has zero velocity kink");
            ok &= check(std::fabs(last.mean_rho - 1.0) < 2.0e-3 && last.rho_dev_rms < 2.0e-3,
                        "3-level coplanar rolling-road seam preserves uniform density");
        }
    }

    // -----------------------------------------------------------------------
    // Test 3: Convecting 3D Vortex Crossing All Faces of a 2-Level Box (WALE SGS)
    // -----------------------------------------------------------------------
    std::cout << "=== Test 3: Convecting 3D Taylor-Green Vortex Crossing 3D Box Interface (WALE) ===\n";
    {
        set_momentum_lattice(Momentum_Lattice::Q27);
        set_collision_operator(Collision_Operator::MRT);
        set_ddf_storage(DDF_Storage::FP16C);
        Thermal_Lattice_Scope no_t(false);
        Free_Slip_Boundaries_Scope no_fs(false);
        Moving_Solid_Voxels_Scope no_mv(false);
        Curved_Walls_Scope no_cw(false);
        Subgrid_Configuration sgs;
        sgs.enabled = true;
        sgs.model = Subgrid_Model::WALE;
        sgs.wale_constant = 0.325f;
        set_subgrid_configuration(sgs);
        Wall_Model_Configuration wm;
        wm.enabled = false;
        set_wall_model_configuration(wm);

        BoxNestingPlan plan;
        std::string err;
        BoxRefinementRegion reg{"vortex_box", {14.0, 8.0, 8.0}, {34.0, 24.0, 24.0}};
        ok &= check(build_box_nesting_plan(
            {48u, 32u, 32u}, {0.0, 0.0, 0.0}, 1.0, 1.0, {true, true, true}, {reg}, plan, err),
            "Build periodic vortex 3D box plan");

        const float nu0 = 0.004f;
        solver::CaseCoefficients c0, c1;
        c0.viscosity(nu0);
        c1.viscosity(2.0f * nu0);
        solver::Solver s0(plan.levels[0].resolution[0], plan.levels[0].resolution[1], plan.levels[0].resolution[2], 1, 1, 1, c0);
        solver::Solver s1(plan.levels[1].resolution[0], plan.levels[1].resolution[1], plan.levels[1].resolution[2], 1, 1, 1, c1);

        auto init_convecting_tgv = [](const BoxLevelPlan& lp, solver::Solver& s) {
            const uint nx = lp.resolution[0], ny = lp.resolution[1], nz = lp.resolution[2];
            const double kx = 2.0 * 3.14159265358979323846 / 48.0;
            const double ky = 2.0 * 3.14159265358979323846 / 32.0;
            const double kz = 2.0 * 3.14159265358979323846 / 32.0;
            const double u0 = 0.035;
            const double U_adv = 0.04;
            for (uint z = 0u; z < nz; ++z) {
                const double gz = lp.origin_si[2] + (static_cast<double>(z) + 0.5) * lp.dx_si;
                for (uint y = 0u; y < ny; ++y) {
                    const double gy = lp.origin_si[1] + (static_cast<double>(y) + 0.5) * lp.dx_si;
                    for (uint x = 0u; x < nx; ++x) {
                        const double gx = lp.origin_si[0] + (static_cast<double>(x) + 0.5) * lp.dx_si;
                        const ulong i = x + (y + z * static_cast<ulong>(ny)) * static_cast<ulong>(nx);
                        const double ux = U_adv + u0 * std::sin(kx * gx) * std::cos(ky * gy) * std::cos(kz * gz);
                        const double uy = -u0 * std::cos(kx * gx) * std::sin(ky * gy) * std::cos(kz * gz);
                        const double uz = 0.0;
                        const double p = (u0 * u0 / 16.0) * (std::cos(2.0 * kx * gx) + std::cos(2.0 * ky * gy)) *
                                         (std::cos(2.0 * kz * gz) + 2.0);
                        s.density()[i] = static_cast<float>(1.0 + 3.0 * p);
                        s.velocity().x[i] = static_cast<float>(ux);
                        s.velocity().y[i] = static_cast<float>(uy);
                        s.velocity().z[i] = static_cast<float>(uz);
                    }
                }
            }
        };
        init_convecting_tgv(plan.levels[0], s0);
        init_convecting_tgv(plan.levels[1], s1);

        BoxNestedScheduler sched(plan, {&s0, &s1});
        ok &= check(sched.initialize(err), "Initialize convecting 3D TGV box scheduler");

        auto total_mass_ke = [&](double& mass_out, double& ke_out, double& max_mach_out) {
            const auto m0 = s0.live_field_metrics();
            const auto m1 = s1.live_field_metrics();
            mass_out = m0.sum_rho * 1.0 + m1.sum_rho * 0.125;
            ke_out = m0.sum_ke * 1.0 + m1.sum_ke * 0.125;
            max_mach_out = std::max(m0.max_u, m1.max_u) * std::sqrt(3.0);
        };
        double mass0 = 0.0, ke0 = 0.0, mach0 = 0.0;
        total_mass_ke(mass0, ke0, mach0);
        for (int step = 0; step < 250; ++step) {
            if (!sched.advance_one_coarse_step(err)) {
                ok &= check(false, "Convecting TGV step failed: " + err);
                break;
            }
        }
        ok &= check(sched.finish(err), "Convecting TGV box scheduler finished cleanly");
        double mass1 = 0.0, ke1 = 0.0, mach1 = 0.0;
        total_mass_ke(mass1, ke1, mach1);
        const double rel_mass = std::fabs(mass1 - mass0) / mass0;
        std::cout << "  Convecting 3D TGV across 6-face box (250 coarse = 500 fine steps): "
                  << "rel_mass=" << rel_mass << ", ke0=" << ke0 << " -> ke1=" << ke1
                  << ", max_mach=" << mach1 << "\n";
        ok &= check(rel_mass < 5.0e-4, "Convecting 3D vortex across 6 faces + 8 corners conserves mass (< 5e-4)");
        ok &= check(ke1 > 0.5 * ke0 && ke1 < ke0, "Convecting 3D vortex exhibits clean physical viscous/SGS decay");
        ok &= check(mach1 < 0.25, "Convecting 3D vortex stays Mach-stable across all interfaces");
    }

    // -----------------------------------------------------------------------
    // Test 4: High-Re Curved Sphere Inside 2-Level 3D Box vs Uniform Fine Grid
    // -----------------------------------------------------------------------
    std::cout << "=== Test 4: High-Re Curved Sphere (WALE + Reichardt WM) in 2-Level 3D Box vs Uniform Fine ===\n";
    {
        const std::string uniform_fine = R"(
[case]
name = "sphere_unif_fine"
[units]
mode = "si"
reference_velocity = 40.0
lbm_reference_velocity = 0.08
density = 1.225
[domain]
size = [2.4, 1.2, 1.2]
origin = [-0.6, -0.6, -0.6]
resolution = [96, 48, 48]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 1200
[physics]
kinematic_viscosity = 1.5e-5
[physics.sgs]
enabled = true
model = "wale"
cw = 0.325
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
type = "periodic"
[boundaries.north]
type = "periodic"
[boundaries.bottom]
type = "periodic"
[boundaries.top]
type = "periodic"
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
[output]
vtk = false
)";

        // Same physical domain & same dx=0.025m on sphere, using coarse dx=0.05m outer + local 2x box!
        const std::string box_nested = R"(
[case]
name = "sphere_box_nested"
[units]
mode = "si"
reference_velocity = 40.0
lbm_reference_velocity = 0.08
density = 1.225
[domain]
size = [2.4, 1.2, 1.2]
origin = [-0.6, -0.6, -0.6]
resolution = [48, 24, 24]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
[time]
steps = 600
[physics]
kinematic_viscosity = 1.5e-5
[physics.sgs]
enabled = true
model = "wale"
cw = 0.325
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
type = "periodic"
[boundaries.north]
type = "periodic"
[boundaries.bottom]
type = "periodic"
[boundaries.top]
type = "periodic"
[[geometry]]
type = "sphere"
name = "sphere"
center = [0.0, 0.0, 0.0]
radius = 0.20
tessellation = 64
[nesting]
enabled = true
[[nesting.boxes]]
name = "sphere_2x"
min = [-0.40, -0.40, -0.40]
max = [1.00, 0.40, 0.40]
[aerodynamics]
ref_area = 0.1256637
ref_length = 0.40
flow_dir = [1.0, 0.0, 0.0]
lift_dir = [0.0, 0.0, 1.0]
[output]
vtk = false
)";

        // At 20 ms the fine-grid tail can contain only five points, which
        // aliases the oscillatory drag. Both runs cover the same physical time.
        const RunOut ru = run_deck_text(uniform_fine, "sphere_unif", {}, {}, 1u);
        const RunOut rb = run_deck_text(box_nested, "sphere_box", {}, {}, 1u);
        ok &= check(ru.ok && !ru.rows.empty(), "Uniform fine sphere reference completed");
        ok &= check(rb.ok && !rb.rows.empty(), "2-level 3D box-nested sphere completed");
        auto covers_tail = [](const std::vector<MonitorRow>& rows) {
            return rows.size() >= 2 && rows.front().step <= rows.back().step * (2.0 / 3.0);
        };
        const bool covered = covers_tail(ru.rows) && covers_tail(rb.rows);
        ok &= check(covered, "Both sphere histories cover the final third of simulated time");
        if (covered) {
            // Wall-clock telemetry is irregular. Each grid has a fixed dt, so
            // integrate by step and interpolate at the exact start of the tail.
            auto avg_tail = [](const std::vector<MonitorRow>& rows, auto getter) {
                const double start = rows.back().step * (2.0 / 3.0);
                double integral = 0.0;
                for (std::size_t i = 1; i < rows.size(); ++i) {
                    const auto& a = rows[i - 1];
                    const auto& b = rows[i];
                    const double left = std::max(start, a.step);
                    if (b.step <= left) continue;
                    const double t = (left - a.step) / (b.step - a.step);
                    const double value = getter(a) + t * (getter(b) - getter(a));
                    integral += (b.step - left) * 0.5 * (value + getter(b));
                }
                return integral / (rows.back().step - start);
            };
            const double cd_u = avg_tail(ru.rows, [](const MonitorRow& r) { return r.cd; });
            const double cl_u = avg_tail(ru.rows, [](const MonitorRow& r) { return r.cl; });
            const double cs_u = avg_tail(ru.rows, [](const MonitorRow& r) { return r.cs; });
            const double cd_b = avg_tail(rb.rows, [](const MonitorRow& r) { return r.cd; });
            const double cl_b = avg_tail(rb.rows, [](const MonitorRow& r) { return r.cl; });
            const double cs_b = avg_tail(rb.rows, [](const MonitorRow& r) { return r.cs; });
            const double mach_u = ru.rows.back().max_mach;
            const double mach_b = rb.rows.back().max_mach;
            const double rel_cd = std::fabs(cd_b - cd_u) / std::max(0.05, std::fabs(cd_u));
            std::cout << "  Uniform fine (221k cells, tail mean): Cd=" << cd_u << ", Cl=" << cl_u << ", Cs=" << cs_u
                      << ", max_mach=" << mach_u << "\n";
            std::cout << "  Box-nested   ( 85k cells, tail mean): Cd=" << cd_b << ", Cl=" << cl_b << ", Cs=" << cs_b
                      << ", max_mach=" << mach_b << " (rel Cd diff=" << (100.0 * rel_cd) << "%)\n";
            ok &= check(cd_b > 0.08 && cd_b < 0.75, "Box-nested high-Re sphere Cd in physical supercritical range");
            ok &= check(rel_cd < 0.15, "Box-nested sphere mean Cd agrees with uniform fine grid (< 15%)");
            ok &= check(std::fabs(cl_b) < 0.05 && std::fabs(cs_b) < 0.05, "Box-nested sphere Cl/Cs symmetric (~0)");
            ok &= check(mach_b < 0.40, "Box-nested high-Re sphere Mach stable");
        }
    }

    // -----------------------------------------------------------------------
    // Test 5: 1-GPU vs 2-GPU Box-Nested WALE + CurvedWall-WM + Thermal Parity
    //         & Multi-Level Checkpoint Save/Resume Exactness
    // -----------------------------------------------------------------------
    if (devs.size() >= 2u) {
        std::cout << "=== Test 5: 1-GPU vs 2-GPU Box-Nested (WALE + CurvedWall-WM + Thermal) & Checkpoint Resume ===\n";
        auto make_mp_box_deck = [](const uint dx_split, const uint dy_split, const uint steps) {
            return std::string(R"(
[case]
name = "box_mp_parity"
[units]
mode = "si"
reference_velocity = 40.0
lbm_reference_velocity = 0.08
density = 1.225
reference_temperature = 300.0
temperature_scale = 20.0
[domain]
size = [2.4, 1.2, 1.2]
origin = [-1.2, -0.6, -0.6]
resolution = [48, 24, 24]
gpu_split = [)") + std::to_string(dx_split) + ", " + std::to_string(dy_split) + R"(, 1]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP16C"
thermal_enabled = true
thermal_lattice = "D3Q7"
[time]
steps = )" + std::to_string(steps) + R"(
[physics]
kinematic_viscosity = 1.5e-5
thermal_diffusivity = 2.1e-5
[physics.sgs]
enabled = true
model = "wale"
cw = 0.325
[physics.curved_wall]
enabled = true
mode = "wall_model"
exchange_distance_lu = 1.5
[initial]
velocity = [40.0, 0.0, 0.0]
temperature = 300.0
[boundaries.west]
type = "velocity"
velocity = [40.0, 0.0, 0.0]
temperature = 300.0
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
name = "heated_sphere"
center = [0.0, 0.0, 0.0]
radius = 0.20
tessellation = 48
temperature = 320.0
[nesting]
enabled = true
[[nesting.boxes]]
name = "sphere_2x"
min = [-0.40, -0.40, -0.40]
max = [0.80, 0.40, 0.40]
[aerodynamics]
ref_area = 0.1256637
ref_length = 0.40
flow_dir = [1.0, 0.0, 0.0]
lift_dir = [0.0, 0.0, 1.0]
[output]
vtk = false
)";
        };

        const RunOut r1 = run_deck_text(make_mp_box_deck(1u, 1u, 80u), "mp_box_1gpu");
        const RunOut r2 = run_deck_text(make_mp_box_deck(2u, 1u, 80u), "mp_box_2gpu_x");
        const RunOut r2y = run_deck_text(make_mp_box_deck(1u, 2u, 80u), "mp_box_2gpu_y");
        ok &= check(r1.ok && !r1.rows.empty(), "1-GPU box-nested WALE+CurvedWall+Thermal completed");
        ok &= check(r2.ok && !r2.rows.empty(), "2-GPU [2,1,1] box-nested WALE+CurvedWall+Thermal completed");
        ok &= check(r2y.ok && !r2y.rows.empty(), "2-GPU [1,2,1] free-slip Y-split box-nested completed");
        if (!r1.rows.empty() && !r2.rows.empty()) {
            const auto& m1 = r1.rows.back();
            const auto& m2 = r2.rows.back();
            const double rel_cd = std::fabs(m1.cd - m2.cd) / std::max(1.0e-5, std::fabs(m1.cd));
            const double rel_rho = std::fabs(m1.mean_rho - m2.mean_rho) / std::max(1.0e-6, std::fabs(m1.mean_rho));
            const double abs_temp = std::fabs(m1.mean_temp - m2.mean_temp);
            std::cout << "  1-GPU vs 2-GPU [2,1,1] Box-Nested (cut through L0+L1+Sphere): "
                      << "Cd=" << m1.cd << " vs " << m2.cd << " (rel=" << rel_cd << "), "
                      << "mean_rho=" << m1.mean_rho << " vs " << m2.mean_rho << " (rel=" << rel_rho << "), "
                      << "mean_temp=" << m1.mean_temp << " vs " << m2.mean_temp << " (abs=" << abs_temp << " K)\n";
            ok &= check(rel_cd < 1.0e-4, "2-GPU [2,1,1] box-nested WALE+CurvedWall Cd matches 1-GPU (< 1e-4)");
            ok &= check(rel_rho < 1.0e-5, "2-GPU [2,1,1] box-nested mean_rho matches 1-GPU (< 1e-5)");
            ok &= check(abs_temp < 1.0e-3 && m2.mean_temp > 300.0, "2-GPU [2,1,1] box-nested thermal mean_temp matches 1-GPU (< 1e-3 K)");
        }
        if (!r1.rows.empty() && !r2y.rows.empty()) {
            const auto& m1 = r1.rows.back();
            const auto& m2y = r2y.rows.back();
            const double rel_cd = std::fabs(m1.cd - m2y.cd) / std::max(1.0e-5, std::fabs(m1.cd));
            const double rel_rho = std::fabs(m1.mean_rho - m2y.mean_rho) / std::max(1.0e-6, std::fabs(m1.mean_rho));
            const double abs_temp = std::fabs(m1.mean_temp - m2y.mean_temp);
            std::cout << "  1-GPU vs 2-GPU [1,2,1] Box-Nested (FreeSlip Y-split): "
                      << "Cd=" << m1.cd << " vs " << m2y.cd << " (rel=" << rel_cd << "), "
                      << "mean_rho=" << m1.mean_rho << " vs " << m2y.mean_rho << " (rel=" << rel_rho << "), "
                      << "mean_temp=" << m1.mean_temp << " vs " << m2y.mean_temp << " (abs=" << abs_temp << " K)\n";
            ok &= check(rel_cd < 1.0e-4, "2-GPU [1,2,1] free-slip Y-split Cd matches 1-GPU (< 1e-4)");
            ok &= check(rel_rho < 1.0e-5, "2-GPU [1,2,1] free-slip Y-split mean_rho matches 1-GPU (< 1e-5)");
            ok &= check(abs_temp < 1.0e-3 && m2y.mean_temp > 300.0, "2-GPU [1,2,1] free-slip Y-split mean_temp matches 1-GPU (< 1e-3 K)");
        }

        // Checkpoint Save (40 steps) + Resume (to 80 steps) on 2-GPU vs continuous 80-step 2-GPU run
        const std::filesystem::path ckpt_dir = std::filesystem::temp_directory_path() / "coollbm_box_ckpt_test";
        std::error_code ec;
        std::filesystem::remove_all(ckpt_dir, ec);
        std::filesystem::create_directories(ckpt_dir, ec);
        const std::filesystem::path ckpt_file = ckpt_dir / "box_2gpu.ckpt";

        const RunOut r_part1 = run_deck_text(make_mp_box_deck(2u, 1u, 40u), "mp_box_ckpt1", {}, ckpt_file);
        const RunOut r_part2 = run_deck_text(make_mp_box_deck(2u, 1u, 80u), "mp_box_ckpt2", ckpt_file, {});
        ok &= check(r_part1.ok && r_part2.ok && !r_part2.rows.empty(), "2-GPU box-nested multi-level checkpoint save + resume completed");
        if (!r2.rows.empty() && !r_part2.rows.empty()) {
            const auto& m_cont = r2.rows.back();
            const auto& m_res = r_part2.rows.back();
            const double rel_cd = std::fabs(m_cont.cd - m_res.cd) / std::max(1.0e-5, std::fabs(m_cont.cd));
            const double abs_temp = std::fabs(m_cont.mean_temp - m_res.mean_temp);
            std::cout << "  2-GPU Checkpoint Resume vs Continuous (step 80): "
                      << "Cd=" << m_cont.cd << " vs " << m_res.cd << " (rel=" << rel_cd << "), "
                      << "mean_temp=" << m_cont.mean_temp << " vs " << m_res.mean_temp << " (abs=" << abs_temp << " K)\n";
            ok &= check(rel_cd < 1.0e-4 && abs_temp < 1.0e-3, "2-GPU box-nested checkpoint resume reproduces continuous run");
        }
        std::filesystem::remove_all(ckpt_dir, ec);
    }

    if (!ok) {
        std::cerr << "[FAIL] One or more 3D BoxNesting GPU tests failed.\n";
        return 1;
    }
    std::cout << "[PASS] All 3D BoxNesting (Rohde Volumetric + WALE + CurvedWall) GPU tests succeeded!\n";
    return 0;
}
