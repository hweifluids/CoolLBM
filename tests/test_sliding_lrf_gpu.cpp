#include "box_nesting.hpp"
#include "generic/deck.hpp"
#include "generic/runner.hpp"
#include "gpu/device.hpp"
#include "sliding_lrf.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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
    double max_u = 0.0;
    double mean_u = 0.0;
    double max_mach = 0.0;
    double fluid_mass = 0.0;
    double mean_rho = 0.0;
    double rho_dev_rms = 0.0;
    double force_x = 0.0;
    double force_y = 0.0;
    double force_z = 0.0;
    double torque_x = 0.0;
    double torque_y = 0.0;
    double torque_z = 0.0;
};

struct RunOut {
    bool ok = false;
    RunSummary summary;
    std::vector<MonitorRow> rows;
};

// Writes a watertight binary STL of a 2-bladed pitched rotor centered at (cx, cy, cz),
// spinning CCW (+z): leading edge rotated upward (+z) so CCW spin generates +z lift
// and negative aerodynamic drag torque (T_z < 0).
bool write_two_blade_rotor_stl(
    const std::filesystem::path& path,
    const double cx, const double cy, const double cz,
    const double r_inner, const double r_outer,
    const double half_chord, const double half_thick,
    const double pitch_deg) {
    struct Vec3 { float x, y, z; };
    struct Tri { Vec3 a, b, c; };
    std::vector<Tri> tris;

    const double pitch = pitch_deg * 3.14159265358979323846 / 180.0;
    const double cp = std::cos(pitch);
    const double sp = std::sin(pitch);

    auto add_box_blade = [&](const double yaw_rad) {
        const double cyaw = std::cos(yaw_rad);
        const double syaw = std::sin(yaw_rad);
        // Local frame: u along span [r_inner, r_outer], v along tangent (+v = leading edge for +z CCW),
        // w along +z. Positive pitch tilts leading edge (+v) upward (+w):
        //   v' = v*cos(p) - w*sin(p), w' = v*sin(p) + w*cos(p).
        auto pt = [&](const double u, const double v, const double w) -> Vec3 {
            const double vp = v * cp - w * sp;
            const double wp = v * sp + w * cp;
            const double lx = u;
            const double ly = vp;
            const double wx = cx + cyaw * lx - syaw * ly;
            const double wy = cy + syaw * lx + cyaw * ly;
            const double wz = cz + wp;
            return {static_cast<float>(wx), static_cast<float>(wy), static_cast<float>(wz)};
        };
        // 8 corners of the pitched blade slab
        const Vec3 p000 = pt(r_inner, -half_chord, -half_thick);
        const Vec3 p100 = pt(r_outer, -half_chord, -half_thick);
        const Vec3 p010 = pt(r_inner, +half_chord, -half_thick);
        const Vec3 p110 = pt(r_outer, +half_chord, -half_thick);
        const Vec3 p001 = pt(r_inner, -half_chord, +half_thick);
        const Vec3 p101 = pt(r_outer, -half_chord, +half_thick);
        const Vec3 p011 = pt(r_inner, +half_chord, +half_thick);
        const Vec3 p111 = pt(r_outer, +half_chord, +half_thick);

        auto quad = [&](const Vec3& q0, const Vec3& q1, const Vec3& q2, const Vec3& q3) {
            tris.push_back({q0, q1, q2});
            tris.push_back({q0, q2, q3});
        };
        // Outward-facing CCW winding on all 6 faces
        quad(p001, p101, p111, p011); // +w (top)
        quad(p000, p010, p110, p100); // -w (bottom)
        quad(p010, p011, p111, p110); // +v (leading edge)
        quad(p000, p100, p101, p001); // -v (trailing edge)
        quad(p100, p110, p111, p101); // +u (tip)
        quad(p000, p001, p011, p010); // -u (root)
    };
    add_box_blade(0.0);
    add_box_blade(3.14159265358979323846);

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;
    char header[80] = {};
    out.write(header, 80);
    const std::uint32_t ntri = static_cast<std::uint32_t>(tris.size());
    out.write(reinterpret_cast<const char*>(&ntri), 4);
    for (const auto& t : tris) {
        const float ux = t.b.x - t.a.x, uy = t.b.y - t.a.y, uz = t.b.z - t.a.z;
        const float vx = t.c.x - t.a.x, vy = t.c.y - t.a.y, vz = t.c.z - t.a.z;
        float nx = uy * vz - uz * vy;
        float ny = uz * vx - ux * vz;
        float nz = ux * vy - uy * vx;
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1.0e-12f) { nx /= len; ny /= len; nz /= len; }
        const float rec[12] = {
            nx, ny, nz,
            t.a.x, t.a.y, t.a.z,
            t.b.x, t.b.y, t.b.z,
            t.c.x, t.c.y, t.c.z
        };
        out.write(reinterpret_cast<const char*>(rec), 48);
        const std::uint16_t attr = 0u;
        out.write(reinterpret_cast<const char*>(&attr), 2);
    }
    return out.good();
}

RunOut run_deck_text(
    const std::string& toml_text,
    const std::filesystem::path& base_dir,
    const std::string& tag,
    const std::filesystem::path& resume_ckpt = {},
    const std::filesystem::path& save_ckpt = {}) {
    RunOut out;
    const std::filesystem::path out_dir = base_dir / ("run_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(out_dir, ec);
    std::filesystem::create_directories(out_dir, ec);

    CoolLBMDeck deck;
    std::string err;
    if (!parse_coollbm_deck_text(toml_text, base_dir, deck, err)) {
        std::cerr << "Deck parse failed (" << tag << "): " << err << "\n";
        return out;
    }
    deck.output_dir = out_dir.string();
    deck.output_prefix = tag;

    RunControlOptions opts;
    opts.emit_telemetry = true;
    opts.telemetry_interval_ms = 1u;
    opts.resume_checkpoint = resume_ckpt;
    opts.save_checkpoint = save_ckpt;
    out.ok = run_coollbm_case(deck, out.summary, opts);
    if (!out.ok) {
        std::cerr << "Deck run failed (" << tag << "): " << out.summary.error << "\n";
        return out;
    }

    const std::filesystem::path csv_path = out_dir / "monitors" / (tag + "_monitors.csv");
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
            if (cols.size() >= 25u) {
                auto get_col = [&](const std::string& name) {
                    for (std::size_t i = 0u; i < hcols.size() && i < cols.size(); ++i) {
                        if (hcols[i] == name) return cols[i];
                    }
                    return 0.0;
                };
                MonitorRow r;
                r.valid = true;
                r.step = get_col("step");
                r.max_u = get_col("max_u");
                r.mean_u = get_col("mean_u");
                r.max_mach = get_col("max_mach");
                r.fluid_mass = get_col("fluid_mass");
                r.mean_rho = get_col("mean_rho");
                r.rho_dev_rms = get_col("rho_dev_rms");
                r.force_x = get_col("force_x");
                r.force_y = get_col("force_y");
                r.force_z = get_col("force_z");
                r.torque_x = get_col("torque_x");
                r.torque_y = get_col("torque_y");
                r.torque_z = get_col("torque_z");
                out.rows.push_back(r);
            }
        }
    }
    return out;
}

} // namespace

int main() {
    // 0. CPU-only deck TOML round-trip verification for [[nesting.boxes]] LRF keys
    bool ok = true;
    {
        const std::string toml = R"(
[case]
name = "lrf_deck_roundtrip"
[units]
mode = "lattice"
[domain]
resolution = [48, 48, 48]
[time]
steps = 10
[physics]
kinematic_viscosity = 0.02
[nesting]
enabled = true
[[nesting.boxes]]
name = "L1_rot"
min = [8.0, 8.0, 8.0]
max = [40.0, 40.0, 40.0]
rotating_frame = true
rotation_center = [24.0, 24.0, 24.0]
rotation_axis = [0.0, 0.0, 1.0]
angular_velocity = [0.0, 0.0, 0.01]
initial_angle_deg = 15.0
ramp_duration = 5.0
sliding_radius = 13.5
sliding_z_min = 11.0
sliding_z_max = 37.0
[output]
vtk = false
)";
        CoolLBMDeck d1, d2;
        std::string err;
        const bool p1 = parse_coollbm_deck_text(toml, std::filesystem::temp_directory_path(), d1, err);
        ok &= check(p1 && d1.nesting_boxes.size() == 1u && d1.nesting_boxes[0].rotating_frame,
                    "Deck parse of [[nesting.boxes]] LRF keys");
        const std::string ser = format_coollbm_deck_toml(d1);
        const bool p2 = parse_coollbm_deck_text(ser, std::filesystem::temp_directory_path(), d2, err);
        ok &= check(p2 && d2.nesting_boxes.size() == 1u && d2.nesting_boxes[0].rotating_frame &&
                    std::fabs(d2.nesting_boxes[0].sliding_radius - 13.5) < 1.0e-9 &&
                    std::fabs(d2.nesting_boxes[0].initial_angle_deg - 15.0) < 1.0e-9 &&
                    d2.nesting_boxes[0].has_sliding_z,
                    "Deck TOML round-trip of [[nesting.boxes]] LRF keys");
    }

    const auto devs = coollbm::gpu::list_devices();
    if (devs.empty()) {
        std::cout << "[SKIP] No CUDA GPU detected (CPU deck checks " << (ok ? "PASSED" : "FAILED") << ").\n";
        return ok ? 77 : 1;
    }

    const std::filesystem::path work_dir = std::filesystem::temp_directory_path() / "coollbm_sliding_lrf_test";
    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
    std::filesystem::create_directories(work_dir, ec);

    // =========================================================================
    // Test 1: Quiescent air spinning > 360 deg + objective WALE SGS (nu_t == 0)
    // =========================================================================
    {
        // Parent: 48^3 periodic, dx=1, dt=1. Child: 32^3 parent box -> 66^3 fine,
        // dx=0.5, dt=0.5. R_c = 13.5 coarse = 27 fine cells.
        // omega_coarse = 0.016 rad/coarse_step => omega_fine = 0.008 rad/fine_step.
        // Tip speed at R_c: 0.008 * 27 = 0.216? Use omega_coarse = 0.008 (omega_fine = 0.004,
        // u_tip = 0.108 lu, Ma = 0.187). 800 coarse steps => theta = 6.4 rad = 366.7 deg!
        const std::string toml = R"(
[case]
name = "lrf_quiescent_360"
[units]
mode = "lattice"
[domain]
resolution = [48, 48, 48]
[lattice]
velocity_set = "D3Q19"
collision = "MRT"
ddf_storage = "FP32"
[time]
steps = 800
[physics]
kinematic_viscosity = 0.01
[physics.sgs]
enabled = true
model = "wale"
cw = 0.325
[initial]
velocity = [0.0, 0.0, 0.0]
[nesting]
enabled = true
[[nesting.boxes]]
name = "L1_spin"
min = [8.0, 8.0, 8.0]
max = [40.0, 40.0, 40.0]
rotating_frame = true
rotation_center = [24.0, 24.0, 24.0]
rotation_axis = [0.0, 0.0, 1.0]
angular_velocity = [0.0, 0.0, 0.008]
[output]
vtk = false
)";
        const RunOut r = run_deck_text(toml, work_dir, "quiescent360");
        ok &= check(r.ok && !r.rows.empty(), "Test 1: Quiescent air >360 deg spin completed");
        if (r.ok && !r.rows.empty()) {
            const double mass0 = r.rows.front().fluid_mass;
            const double mass1 = r.rows.back().fluid_mass;
            const double rel_mass = std::fabs(mass1 - mass0) / std::max(1.0, mass0);
            const double rho_rms = r.rows.back().rho_dev_rms;
            std::cout << "  Test 1 (>366 deg): rho_dev_rms=" << rho_rms
                      << ", rel_mass=" << rel_mass
                      << ", max_mach=" << r.rows.back().max_mach << "\n";
            ok &= check(rho_rms < 5.0e-4, "Test 1: Quiescent air rho_dev_rms < 5e-4 after >360 deg");
            ok &= check(rel_mass < 5.0e-4, "Test 1: Quiescent air mass conservation < 5e-4 after >360 deg");
        }
    }

    // =========================================================================
    // Test 2: Uniform crossflow convecting cleanly through spinning LRF cylinder
    // =========================================================================
    {
        const std::string toml = R"(
[case]
name = "lrf_uniform_crossflow"
[units]
mode = "lattice"
[domain]
resolution = [48, 48, 48]
[lattice]
velocity_set = "D3Q19"
collision = "MRT"
ddf_storage = "FP32"
[time]
steps = 150
[physics]
kinematic_viscosity = 0.01
[initial]
velocity = [0.04, 0.0, 0.0]
[nesting]
enabled = true
[[nesting.boxes]]
name = "L1_cross"
min = [8.0, 8.0, 8.0]
max = [40.0, 40.0, 40.0]
rotating_frame = true
rotation_center = [24.0, 24.0, 24.0]
rotation_axis = [0.0, 0.0, 1.0]
angular_velocity = [0.0, 0.0, 0.006]
[output]
vtk = false
)";
        const RunOut r = run_deck_text(toml, work_dir, "crossflow");
        ok &= check(r.ok && !r.rows.empty(), "Test 2: Uniform crossflow through spinning cylinder completed");
        if (r.ok && !r.rows.empty()) {
            const double rho_rms = r.rows.back().rho_dev_rms;
            const double rel_mass = std::fabs(r.rows.back().fluid_mass - r.rows.front().fluid_mass) /
                                    std::max(1.0, r.rows.front().fluid_mass);
            std::cout << "  Test 2 (crossflow): rho_dev_rms=" << rho_rms
                      << ", rel_mass=" << rel_mass
                      << ", max_mach=" << r.rows.back().max_mach << "\n";
            ok &= check(rho_rms < 2.0e-3, "Test 2: Crossflow rho_dev_rms < 2e-3");
            ok &= check(rel_mass < 1.0e-3, "Test 2: Crossflow mass conservation < 1e-3");
        }
    }

    // =========================================================================
    // Test 3: 3D Pitched 2-Bladed Rotor in Sliding LRF (CurvedWall Mode B + WALE)
    //         Verifies: positive lift, resisting torque, Checkpoint parity,
    //         and 1-GPU vs 2-GPU exact parity when >= 2 GPUs are available.
    // =========================================================================
    {
        const std::filesystem::path stl_path = work_dir / "test_rotor_2blade.stl";
        const bool stl_ok = write_two_blade_rotor_stl(
            stl_path, 24.0, 24.0, 24.0,
            2.0, 9.5, 1.5, 0.55, 14.0);
        ok &= check(stl_ok, "Test 3: Generated watertight 2-bladed pitched rotor STL");

        auto make_rotor_toml = [&](const int steps, const int sx) {
            std::ostringstream ss;
            ss << "[case]\nname = \"lrf_rotor_3d\"\n"
               << "[units]\nmode = \"lattice\"\n"
               << "[domain]\nresolution = [48, 48, 48]\ngpu_split = [" << sx << ", 1, 1]\n"
               << "[lattice]\nvelocity_set = \"D3Q19\"\ncollision = \"MRT\"\nddf_storage = \"FP32\"\n"
               << "[time]\nsteps = " << steps << "\n"
               << "[physics]\nkinematic_viscosity = 0.002\n"
               << "[physics.sgs]\nenabled = true\nmodel = \"wale\"\ncw = 0.325\n"
               << "[physics.wall_model]\nenabled = true\n"
               << "[physics.curved_wall]\nenabled = true\nmode = \"wall_model\"\n"
               << "[initial]\nvelocity = [0.0, 0.0, 0.0]\n"
               << "[aerodynamics]\nmoment_center = [24.0, 24.0, 24.0]\n"
               << "[[geometry]]\ntype = \"stl\"\nname = \"rotor\"\nfile = \"" << stl_path.filename().string() << "\"\n"
               << "rotation_center = [24.0, 24.0, 24.0]\nrotation_axis = [0.0, 0.0, 1.0]\n"
               << "angular_velocity = [0.0, 0.0, 0.006]\nramp_duration = 10.0\n"
               << "[nesting]\nenabled = true\n"
               << "[[nesting.boxes]]\nname = \"L1_rotor\"\nmin = [8.0, 8.0, 10.0]\nmax = [40.0, 40.0, 38.0]\n"
               << "rotating_frame = true\nrotation_center = [24.0, 24.0, 24.0]\nrotation_axis = [0.0, 0.0, 1.0]\n"
               << "angular_velocity = [0.0, 0.0, 0.006]\nramp_duration = 10.0\n"
               << "[output]\nvtk = false\n";
            return ss.str();
        };

        // 3a. Straight 60-step 1-GPU run
        const RunOut r_1gpu = run_deck_text(make_rotor_toml(60, 1), work_dir, "rotor_1gpu");
        ok &= check(r_1gpu.ok && !r_1gpu.rows.empty(), "Test 3a: 3D pitched rotor 1-GPU SlidingLrf run completed");
        if (r_1gpu.ok && !r_1gpu.rows.empty()) {
            const auto& last = r_1gpu.rows.back();
            std::cout << "  Test 3a (1-GPU step=" << last.step << "): Fz=" << last.force_z
                      << ", Tz=" << last.torque_z << ", max_mach=" << last.max_mach << "\n";
            ok &= check(last.force_z > 0.0 && std::isfinite(last.force_z),
                        "Test 3a: Positive rotor thrust Fz > 0");
            ok &= check(last.torque_z < 0.0 && std::isfinite(last.torque_z),
                        "Test 3a: Resisting aerodynamic rotor torque Tz < 0");

            // 3b. Checkpoint Save at step 30 + Resume to step 60
            const std::filesystem::path ckpt_path = work_dir / "rotor_step30.clbmchk";
            const RunOut r_part1 = run_deck_text(make_rotor_toml(30, 1), work_dir, "rotor_part1", {}, ckpt_path);
            const RunOut r_part2 = run_deck_text(make_rotor_toml(60, 1), work_dir, "rotor_part2", ckpt_path, {});
            ok &= check(r_part1.ok && r_part2.ok && !r_part2.rows.empty(),
                        "Test 3b: SlidingLrf checkpoint save/resume completed");
            if (r_part2.ok && !r_part2.rows.empty()) {
                const auto& rlast = r_part2.rows.back();
                const double rel_fz = std::fabs(rlast.force_z - last.force_z) / std::max(1.0e-12, std::fabs(last.force_z));
                const double rel_tz = std::fabs(rlast.torque_z - last.torque_z) / std::max(1.0e-12, std::fabs(last.torque_z));
                std::cout << "  Test 3b (ckpt parity): rel_Fz=" << rel_fz << ", rel_Tz=" << rel_tz << "\n";
                ok &= check(rel_fz < 1.0e-4 && rel_tz < 1.0e-4,
                            "Test 3b: Checkpoint save/resume Fz & Tz parity < 1e-4");
            }

            // 3c. Multi-GPU 1-GPU vs 2-GPU parity (when >= 2 GPUs visible)
            if (devs.size() >= 2u) {
                const RunOut r_2gpu = run_deck_text(make_rotor_toml(60, 2), work_dir, "rotor_2gpu");
                ok &= check(r_2gpu.ok && !r_2gpu.rows.empty(),
                            "Test 3c: 3D pitched rotor 2-GPU SlidingLrf run completed");
                if (r_2gpu.ok && !r_2gpu.rows.empty()) {
                    const auto& l2 = r_2gpu.rows.back();
                    const double rel_fz = std::fabs(l2.force_z - last.force_z) / std::max(1.0e-12, std::fabs(last.force_z));
                    const double rel_tz = std::fabs(l2.torque_z - last.torque_z) / std::max(1.0e-12, std::fabs(last.torque_z));
                    std::cout << "  Test 3c (2-GPU parity): Fz_1=" << last.force_z << ", Fz_2=" << l2.force_z
                              << " (rel=" << rel_fz << "), Tz_1=" << last.torque_z << ", Tz_2=" << l2.torque_z
                              << " (rel=" << rel_tz << ")\n";
                    ok &= check(rel_fz < 1.0e-4 && rel_tz < 1.0e-4,
                                "Test 3c: 1-GPU vs 2-GPU Fz & Tz parity < 1e-4");
                }
            } else {
                std::cout << "  [INFO] Only 1 GPU visible; skipping 2-GPU parity sub-check.\n";
            }
        }
    }

    // =========================================================================
    // Test 4: High-Re D3Q27 CM-MRT quiescent air spinning cylinder at |u'| = 0.155
    //         Regression guard for 6th-order product equilibrium consistency on
    //         curved 45-deg staircase interfaces at low viscosity (tau -> 0.5).
    // =========================================================================
    {
        const std::string toml = R"(
[case]
name = "lrf_d3q27_highre_quiescent"
[units]
mode = "lattice"
[domain]
resolution = [64, 64, 40]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
ddf_storage = "FP32"
[time]
steps = 400
[physics]
kinematic_viscosity = 1.0e-4
[physics.sgs]
enabled = true
model = "wale"
cw = 0.325
[initial]
velocity = [0.0, 0.0, 0.0]
[nesting]
enabled = true
[[nesting.boxes]]
name = "L1_spin_d3q27"
min = [8.0, 8.0, 6.0]
max = [56.0, 56.0, 34.0]
rotating_frame = true
rotation_center = [32.0, 32.0, 20.0]
rotation_axis = [0.0, 0.0, 1.0]
angular_velocity = [0.0, 0.0, 0.0072]
ramp_duration = 40.0
sliding_radius = 21.5
sliding_z_min = 9.0
sliding_z_max = 31.0
[output]
vtk = false
)";
        const RunOut r = run_deck_text(toml, work_dir, "d3q27_highre");
        ok &= check(r.ok && !r.rows.empty(), "Test 4: High-Re D3Q27 CM-MRT quiescent spin completed");
        if (r.ok && !r.rows.empty()) {
            const double mass0 = r.rows.front().fluid_mass;
            const double mass1 = r.rows.back().fluid_mass;
            const double rel_mass = std::fabs(mass1 - mass0) / std::max(1.0, mass0);
            const double rho_rms = r.rows.back().rho_dev_rms;
            const double max_u = r.rows.back().max_u;
            const double expected_tip_u = 0.0036 * 43.0; // omega_fine * R_c_fine = 0.1548
            const double excess_u = std::fabs(max_u - expected_tip_u);
            std::cout << "  Test 4 (D3Q27 high-Re |u'|=0.155): rho_dev_rms=" << rho_rms
                      << ", rel_mass=" << rel_mass
                      << ", max_u=" << max_u << " (excess=" << excess_u << ")\n";
            ok &= check(rho_rms < 2.0e-4, "Test 4: High-Re D3Q27 quiescent rho_dev_rms < 2e-4");
            ok &= check(rel_mass < 2.0e-4, "Test 4: High-Re D3Q27 quiescent mass conservation < 2e-4");
            ok &= check(excess_u < 5.0e-3, "Test 4: High-Re D3Q27 quiescent excess velocity < 5e-3");
        }
    }

    std::filesystem::remove_all(work_dir, ec);
    return ok ? 0 : 1;
}
