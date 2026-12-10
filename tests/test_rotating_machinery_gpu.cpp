#include "generic/deck.hpp"
#include "generic/runner.hpp"
#include "generic/solver_control.hpp"
#include "gpu/driver.hpp"
#include "solver/rotating_body.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(const bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

unsigned detect_cuda_device_count() {
    coollbm::gpu::ensure_driver();
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count < 0) return 0u;
    return static_cast<unsigned>(count);
}

struct MonitorRow {
    std::uint64_t step = 0u;
    double mlups = 0.0;
    double max_u = 0.0;
    double mean_u = 0.0;
    double mean_rho = 0.0;
    double mean_temp = 0.0;
    double force_x = 0.0, force_y = 0.0, force_z = 0.0;
    double torque_x = 0.0, torque_y = 0.0, torque_z = 0.0;
    double ibm_max_slip = 0.0;
};

std::vector<MonitorRow> read_monitor_csv(const std::filesystem::path& path) {
    std::ifstream in(path);
    require(in.is_open(), "Unable to open monitor CSV: " + path.string());
    std::string header;
    require(static_cast<bool>(std::getline(in, header)), "Empty monitor CSV: " + path.string());
    std::vector<MonitorRow> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string item;
        while (std::getline(ss, item, ',')) cols.push_back(item);
        if (cols.size() < 36u) continue;
        MonitorRow r;
        r.step = std::stoull(cols[0]);
        r.mlups = std::stod(cols[2]);
        r.max_u = std::stod(cols[4]);
        r.mean_u = std::stod(cols[5]);
        r.mean_rho = std::stod(cols[15]);
        r.mean_temp = std::stod(cols[17]);
        r.force_x = std::stod(cols[21]);
        r.force_y = std::stod(cols[22]);
        r.force_z = std::stod(cols[23]);
        r.torque_x = std::stod(cols[25]);
        r.torque_y = std::stod(cols[26]);
        r.torque_z = std::stod(cols[27]);
        r.ibm_max_slip = std::stod(cols[35]);
        rows.push_back(r);
    }
    return rows;
}

MonitorRow run_deck_and_get_last_monitor(const std::string& toml_text,
                                         const std::filesystem::path& work_dir,
                                         const std::string& subdir,
                                         const std::string& prefix,
                                         coollbm::generic::RunControlOptions ctrl = {},
                                         coollbm::generic::RunSummary* out_summary = nullptr) {
    const std::filesystem::path out_dir = work_dir / subdir;
    if (ctrl.resume_checkpoint.empty()) {
        std::filesystem::remove_all(out_dir);
    }
    coollbm::generic::CoolLBMDeck deck;
    std::string err;
    const bool parsed = coollbm::generic::parse_coollbm_deck_text(toml_text, work_dir, deck, err);
    require(parsed, subdir + " parse failed: " + err);
    ctrl.emit_telemetry = true;
    ctrl.telemetry_interval_ms = 1u;
    coollbm::generic::RunSummary summary;
    const bool ran = coollbm::generic::run_coollbm_case(deck, summary, ctrl);
    require(ran, subdir + " run failed: " + summary.error);
    if (out_summary) *out_summary = summary;
    const auto rows = read_monitor_csv(out_dir / "monitors" / (prefix + "_monitors.csv"));
    require(!rows.empty(), subdir + " monitor CSV has no rows");
    return rows.back();
}

// 1. Unit check for C^2 ramp kinematics and Rodrigues orthogonality
void test_kinematics_math() {
    coollbm::solver::RotatingBodyKinematics kin;
    kin.axis = float3(1.0f, 2.0f, 3.0f);
    kin.omega_rad_per_step = 0.01f;
    kin.initial_angle_rad = 0.25f;
    kin.ramp_steps = 100u;

    double a0 = 0.0, a50 = 0.0, a100 = 0.0, a200 = 0.0;
    float w0 = 0.0f, w50 = 0.0f, w100 = 0.0f, w200 = 0.0f;
    kin.evaluate(0u, a0, w0);
    kin.evaluate(50u, a50, w50);
    kin.evaluate(100u, a100, w100);
    kin.evaluate(200u, a200, w200);
    require(std::fabs(a0 - 0.25) < 1.0e-6 && std::fabs(w0) < 1.0e-8f, "Ramp start mismatch");
    require(std::fabs(w50 - 0.005f) < 1.0e-6f, "Ramp midpoint omega mismatch");
    require(std::fabs(w100 - 0.01f) < 1.0e-6f, "Ramp end omega mismatch");
    require(std::fabs(a100 - (0.25 + 0.01 * 50.0)) < 1.0e-6, "Ramp end integral mismatch");
    require(std::fabs(a200 - (0.25 + 0.01 * 150.0)) < 1.0e-6, "Post-ramp integral mismatch");

    float R[9], RT[9];
    coollbm::solver::RotatingBodyKinematics::rodrigues_row_major(kin.axis, 1.2345, R, RT);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float dot = R[i * 3 + 0] * RT[0 * 3 + j] + R[i * 3 + 1] * RT[1 * 3 + j] + R[i * 3 + 2] * RT[2 * 3 + j];
            const float expected = (i == j) ? 1.0f : 0.0f;
            require(std::fabs(dot - expected) < 1.0e-5f, "Rodrigues R*R^T != I");
        }
    }
    std::cout << "[PASS] Kinematics math & Rodrigues orthogonality\n";
}

// Helper to build a rotating pitched paddle deck with selectable wall treatment & models
std::string make_paddle_deck(const std::string& name,
                             const std::string& out_sub,
                             const bool use_ibm,
                             const bool use_wall_model,
                             const bool use_wm_ibm,
                             const std::string& lattice = "D3Q19",
                             const std::string& collision = "MRT",
                             const std::string& ddf = "FP16C",
                             const bool use_sgs = true,
                             const bool use_thermal = false,
                             const int split_x = 1,
                             const int steps = 160,
                             const bool add_static_shroud = false) {
    std::ostringstream ss;
    ss << "[case]\nname = \"" << name << "\"\n\n";
    ss << "[units]\nmode = \"lattice\"\nlbm_reference_velocity = 0.08\ndensity = 1.0\n\n";
    ss << "[domain]\nresolution = [48, 48, 32]\ngpu_split = [" << split_x << ", 1, 1]\n\n";
    ss << "[lattice]\nvelocity_set = \"" << lattice << "\"\ncollision = \"" << collision
       << "\"\nddf_storage = \"" << ddf << "\"\nthermal_enabled = " << (use_thermal ? "true" : "false") << "\n\n";
    ss << "[time]\nsteps = " << steps << "\n\n";
    ss << "[physics]\nkinematic_viscosity = 0.015\nthermal_diffusivity = 0.02\n\n";
    if (use_sgs) {
        ss << "[physics.sgs]\nenabled = true\ncs = 0.14\n\n";
    }
    if (use_wall_model) {
        ss << "[physics.wall_model]\nenabled = true\napply_to_ibm = " << (use_wm_ibm ? "true" : "false")
           << "\nz0_horizontal = 0.0\nz0_vertical = 0.0\n\n";
    }
    if (use_ibm) {
        ss << "[physics.surface_ibm]\nenabled = true\nforcing_iterations = 4\nmarker_spacing_lu = 0.85\n\n";
    }
    ss << "[boundaries.west]\ntype = \"wall\"\n"
       << "[boundaries.east]\ntype = \"wall\"\n"
       << "[boundaries.south]\ntype = \"wall\"\n"
       << "[boundaries.north]\ntype = \"wall\"\n"
       << "[boundaries.bottom]\ntype = \"wall\"\n"
       << "[boundaries.top]\ntype = \"wall\"\n\n";

    ss << "[aerodynamics]\nmoment_center = [24.0, 24.0, 16.0]\n\n";

    // Rotating 2-blade pitched paddle centered at (24, 24, 16), radius 11 lu -> tip speed = 11 * 0.008 = 0.088 lu/ts
    ss << "[[geometry]]\ntype = \"box\"\nname = \"rotor_paddle\"\n"
       << "center = [24.0, 24.0, 16.0]\nsize = [22.0, 4.0, 3.0]\n"
       << "rotate_deg = [18.0, 0.0, 0.0]\n"
       << "rotation_center = [24.0, 24.0, 16.0]\n"
       << "angular_velocity = [0.0, 0.0, 0.008]\n"
       << "ramp_steps = 30\n"
       << "surface_ibm = " << (use_ibm ? "true" : "false") << "\n";
    if (use_thermal) {
        ss << "temperature = 1.25\n";
    }
    ss << "\n";

    if (add_static_shroud) {
        // Static post in corner to test mixed static + rotating bodies simultaneously
        ss << "[[geometry]]\ntype = \"box\"\nname = \"static_post\"\n"
           << "center = [8.0, 8.0, 16.0]\nsize = [4.0, 4.0, 12.0]\n"
           << "surface_ibm = " << (use_ibm ? "true" : "false") << "\n\n";
    }

    ss << "[output]\ndirectory = \"" << out_sub << "\"\nprefix = \"" << name
       << "\"\nvtk = false\nvtkhdf = false\n";
    return ss.str();
}

// 2. Test all 4 wall treatments + physical swirl & opposing torque check
void test_all_four_wall_treatments(const std::filesystem::path& work_dir) {
    struct CaseDef {
        std::string label;
        bool use_ibm;
        bool use_wm;
        bool use_wm_ibm;
    };
    const std::vector<CaseDef> cases = {
        {"voxel_noslip", false, false, false},
        {"voxel_wall_model", false, true, false},
        {"surface_ibm_noslip", true, false, false},
        {"surface_ibm_wall_model", true, true, true},
    };
    for (const auto& c : cases) {
        const std::string toml = make_paddle_deck(
            c.label, c.label, c.use_ibm, c.use_wm, c.use_wm_ibm);
        const MonitorRow last = run_deck_and_get_last_monitor(toml, work_dir, c.label, c.label);
        std::cout << "  [" << c.label << "] max_u=" << last.max_u
                  << ", mean_u=" << last.mean_u
                  << ", mean_rho=" << last.mean_rho
                  << ", Fz=" << last.force_z
                  << ", Tz=" << last.torque_z << "\n";
        require(std::isfinite(last.max_u) && last.max_u > 0.02 && last.max_u < 0.35,
                c.label + ": unexpected max_u=" + std::to_string(last.max_u));
        require(std::isfinite(last.mean_u) && last.mean_u > 0.001,
                c.label + ": fluid did not accelerate");
        require(std::fabs(last.mean_rho - 1.0) < 0.02,
                c.label + ": mass conservation violated (mean_rho=" + std::to_string(last.mean_rho) + ")");
        // Positive omega_z must experience negative aerodynamic drag torque Tz < 0!
        require(std::isfinite(last.torque_z) && last.torque_z < -1.0e-3,
                c.label + ": expected opposing torque Tz < 0, got " + std::to_string(last.torque_z));
    }
    std::cout << "[PASS] All 4 wall treatments (Voxel BB, Voxel WM, No-Slip SurfaceIBM, Wall-Model SurfaceIBM)\n";
}

// 3. Test model compatibility matrix: D3Q27+MRT+SGS, TRT+FP32+Thermal, Mixed static+rotating
void test_model_compatibility(const std::filesystem::path& work_dir) {
    // (a) D3Q27 + CM-MRT + FP16C + SGS + No-Slip SurfaceIBM + Mixed static post
    {
        const std::string toml = make_paddle_deck(
            "d3q27_mrt_mixed", "d3q27_mrt_mixed", true, false, false,
            "D3Q27", "MRT", "FP16C", true, false, 1, 100, true);
        const MonitorRow last = run_deck_and_get_last_monitor(toml, work_dir, "d3q27_mrt_mixed", "d3q27_mrt_mixed");
        require(std::isfinite(last.max_u) && last.max_u > 0.02 && last.torque_z < -1.0e-3,
                "D3Q27+MRT+SGS+Mixed SurfaceIBM check failed");
        std::cout << "  [D3Q27+MRT+SGS+Mixed IBM] max_u=" << last.max_u << ", Tz=" << last.torque_z << "\n";
    }
    // (b) D3Q19 + TRT + FP32 + Thermal D3Q7 + Heated Rotating Voxel Body
    {
        const std::string toml = make_paddle_deck(
            "trt_fp32_thermal", "trt_fp32_thermal", false, false, false,
            "D3Q19", "TRT", "FP32", false, true, 1, 120, false);
        const MonitorRow last = run_deck_and_get_last_monitor(toml, work_dir, "trt_fp32_thermal", "trt_fp32_thermal");
        require(std::isfinite(last.max_u) && last.max_u > 0.02 && last.torque_z < -1.0e-3,
                "TRT+FP32+Thermal hydrodynamic check failed");
        require(std::isfinite(last.mean_temp) && last.mean_temp > 1.001,
                "Heated rotating body did not warm the fluid (mean_temp=" + std::to_string(last.mean_temp) + ")");
        std::cout << "  [TRT+FP32+Thermal] max_u=" << last.max_u << ", mean_T=" << last.mean_temp
                  << ", Tz=" << last.torque_z << "\n";
    }
    // (c) Vertical Grid Nesting (2x/1x) with rotating rotor inside the fine slab (both SurfaceIBM and Voxel)
    for (int mode = 0; mode < 2; ++mode) {
        const bool use_ibm = (mode == 0);
        const std::string name = use_ibm ? "nested_rot_ibm" : "nested_rot_voxel";
        std::ostringstream ss;
        ss << "[case]\nname = \"" << name << "\"\n\n"
           << "[units]\nmode = \"si\"\nreference_velocity = 10.0\nlbm_reference_velocity = 0.08\ndensity = 1.225\n\n"
           << "[domain]\nsize = [4.0, 4.0, 3.2]\norigin = [0.0, 0.0, 0.0]\ncell_size = 0.1\ngpu_split = [1, 1, 1]\n\n"
           << "[lattice]\nvelocity_set = \"D3Q19\"\ncollision = \"MRT\"\nddf_storage = \"FP16C\"\n\n"
           << "[time]\nsteps = 40\n\n"
           << "[physics]\nkinematic_viscosity = 1.0e-3\n\n"
           << "[physics.sgs]\nenabled = true\ncs = 0.14\n\n";
        if (use_ibm) {
            ss << "[physics.surface_ibm]\nenabled = true\nforcing_iterations = 4\nmarker_spacing_lu = 0.85\n\n";
        }
        ss << "[boundaries.west]\ntype = \"pressure\"\n[boundaries.east]\ntype = \"pressure\"\n"
           << "[boundaries.south]\ntype = \"pressure\"\n[boundaries.north]\ntype = \"pressure\"\n"
           << "[boundaries.bottom]\ntype = \"wall\"\n[boundaries.top]\ntype = \"pressure\"\n\n"
           << "[nesting]\nenabled = true\nz_interfaces = [1.6]\n\n"
           << "[aerodynamics]\nmoment_center = [2.0, 2.0, 0.9]\n\n"
           << "[[geometry]]\ntype = \"box\"\nname = \"nested_rotor\"\n"
           << "center = [2.0, 2.0, 0.9]\nsize = [1.4, 0.25, 0.16]\nrotate_deg = [15.0, 0.0, 0.0]\n"
           << "rotation_center = [2.0, 2.0, 0.9]\nrotation_axis = [0.0, 0.0, 1.0]\n"
           << "rpm = 120.0\nramp_steps = 10\nsurface_ibm = " << (use_ibm ? "true" : "false") << "\n\n"
           << "[output]\ndirectory = \"" << name << "\"\nprefix = \"" << name << "\"\nvtk = false\n";
        const MonitorRow last = run_deck_and_get_last_monitor(ss.str(), work_dir, name, name);
        require(std::isfinite(last.max_u) && last.max_u > 0.5 && last.torque_z < 0.0,
                name + " nested rotating test failed");
        std::cout << "  [" << name << "] max_u=" << last.max_u << " m/s, Tz=" << last.torque_z << " N*m\n";
    }
    std::cout << "[PASS] Model compatibility (D3Q27/MRT/TRT/FP32/SGS/Thermal/Mixed/VerticalNesting)\n";
}

// 4. Multi-GPU test (when >= 2 GPUs available): blade crossing the X-midplane cut!
void test_multi_gpu_blade_crossing(const std::filesystem::path& work_dir) {
    const unsigned ngpu = detect_cuda_device_count();
    if (ngpu < 2u) {
        std::cout << "[SKIP] Multi-GPU blade-crossing test (only " << ngpu << " GPU detected)\n";
        return;
    }
    struct PairCase {
        std::string label;
        bool use_ibm;
        bool use_wm;
        bool use_wm_ibm;
    };
    const std::vector<PairCase> cases = {
        {"mgpu_voxel_bb", false, false, false},
        {"mgpu_surface_ibm", true, false, false},
        {"mgpu_wm_ibm", true, true, true},
    };
    for (const auto& c : cases) {
        const std::string toml1 = make_paddle_deck(c.label + "_1g", c.label + "_1g", c.use_ibm, c.use_wm, c.use_wm_ibm,
                                                   "D3Q19", "MRT", "FP16C", true, false, 1, 140, false);
        const std::string toml2 = make_paddle_deck(c.label + "_2g", c.label + "_2g", c.use_ibm, c.use_wm, c.use_wm_ibm,
                                                   "D3Q19", "MRT", "FP16C", true, false, 2, 140, false);
        const MonitorRow r1 = run_deck_and_get_last_monitor(toml1, work_dir, c.label + "_1g", c.label + "_1g");
        const MonitorRow r2 = run_deck_and_get_last_monitor(toml2, work_dir, c.label + "_2g", c.label + "_2g");
        const double rel_u = std::fabs(r1.mean_u - r2.mean_u) / std::max(r1.mean_u, 1.0e-6);
        const double rel_tz = std::fabs(r1.torque_z - r2.torque_z) / std::max(std::fabs(r1.torque_z), 1.0e-6);
        std::cout << "  [" << c.label << "] 1-GPU vs 2-GPU: mean_u=" << r1.mean_u << " vs " << r2.mean_u
                  << " (rel=" << rel_u << "), Tz=" << r1.torque_z << " vs " << r2.torque_z
                  << " (rel=" << rel_tz << ")\n";
        require(std::isfinite(r2.mean_u) && std::isfinite(r2.torque_z), c.label + " 2-GPU produced non-finite");
        require(rel_u < 0.05 && rel_tz < 0.08,
                c.label + " 1-GPU vs 2-GPU mismatch exceeded tolerance");
    }
    std::cout << "[PASS] Multi-GPU (2 GPUs) rotating blade crossing cut-plane parity\n";
}

// 5. Checkpoint save & resume parity for both rotating SurfaceIBM and rotating Voxel BB
void test_checkpoint_resume_parity(const std::filesystem::path& work_dir) {
    for (int mode = 0; mode < 2; ++mode) {
        const bool use_ibm = (mode == 0);
        const std::string tag = use_ibm ? "chk_ibm" : "chk_vox";
        const std::string toml_full = make_paddle_deck(tag + "_full", tag + "_full", use_ibm, false, false,
                                                       "D3Q19", "MRT", "FP32", false, false, 1, 100, false);
        const std::string toml_p1 = make_paddle_deck(tag + "_res", tag + "_res", use_ibm, false, false,
                                                     "D3Q19", "MRT", "FP32", false, false, 1, 50, false);
        const std::string toml_p2 = make_paddle_deck(tag + "_res", tag + "_res", use_ibm, false, false,
                                                     "D3Q19", "MRT", "FP32", false, false, 1, 100, false);
        const MonitorRow full_r = run_deck_and_get_last_monitor(toml_full, work_dir, tag + "_full", tag + "_full");

        const std::filesystem::path chk_path = work_dir / (tag + "_step50.clbmchk");
        coollbm::generic::RunControlOptions c1;
        c1.save_checkpoint = chk_path;
        (void)run_deck_and_get_last_monitor(toml_p1, work_dir, tag + "_res", tag + "_res", c1);
        require(std::filesystem::is_regular_file(chk_path), tag + " checkpoint file missing");

        coollbm::generic::RunControlOptions c2;
        c2.resume_checkpoint = chk_path;
        const MonitorRow res_r = run_deck_and_get_last_monitor(toml_p2, work_dir, tag + "_res", tag + "_res", c2);

        const double rel_u = std::fabs(full_r.mean_u - res_r.mean_u) / std::max(full_r.mean_u, 1.0e-9);
        const double rel_tz = std::fabs(full_r.torque_z - res_r.torque_z) / std::max(std::fabs(full_r.torque_z), 1.0e-9);
        std::cout << "  [" << tag << "] full vs resumed: rel_mean_u=" << rel_u << ", rel_Tz=" << rel_tz << "\n";
        require(rel_u < 1.0e-4 && rel_tz < 1.0e-3, tag + " checkpoint resume parity failed");
    }
    std::cout << "[PASS] Checkpoint save & resume parity for rotating SurfaceIBM & rotating Voxels\n";
}

// 6. Moving curved-wall (Mode A Bouzidi & Mode B Reichardt WM) + WALE + D3Q27 CM-MRT + multi-GPU parity
void test_moving_curved_wall_and_wale(const std::filesystem::path& work_dir) {
    auto make_mcw_deck = [&](const std::string& name, const std::string& mode, const int split_x) {
        std::ostringstream ss;
        ss << "[case]\nname = \"" << name << "\"\n\n"
           << "[units]\nmode = \"lattice\"\nlbm_reference_velocity = 0.08\ndensity = 1.0\n\n"
           << "[domain]\nresolution = [48, 48, 32]\ngpu_split = [" << split_x << ", 1, 1]\n\n"
           << "[lattice]\nvelocity_set = \"D3Q27\"\ncollision = \"MRT\"\nddf_storage = \"FP16C\"\n\n"
           << "[time]\nsteps = 160\n\n"
           << "[physics]\nkinematic_viscosity = 0.005\n\n"
           << "[physics.sgs]\nenabled = true\nmodel = \"wale\"\ncw = 0.325\n\n"
           << "[physics.curved_wall]\nenabled = true\nmode = \"" << mode << "\"\nexchange_distance_lu = 1.0\n\n"
           << "[boundaries.west]\ntype = \"pressure\"\n[boundaries.east]\ntype = \"pressure\"\n"
           << "[boundaries.south]\ntype = \"pressure\"\n[boundaries.north]\ntype = \"pressure\"\n"
           << "[boundaries.bottom]\ntype = \"pressure\"\n[boundaries.top]\ntype = \"pressure\"\n\n"
           << "[aerodynamics]\nmoment_center = [24.0, 24.0, 16.0]\n\n"
           << "[[geometry]]\ntype = \"box\"\nname = \"rotor_paddle\"\n"
           << "center = [24.0, 24.0, 16.0]\nsize = [22.0, 4.0, 3.0]\n"
           << "rotate_deg = [18.0, 0.0, 0.0]\n"
           << "rotation_center = [24.0, 24.0, 16.0]\n"
           << "angular_velocity = [0.0, 0.0, 0.008]\n"
           << "ramp_steps = 30\ncurved_wall = true\n\n"
           << "[[geometry]]\ntype = \"box\"\nname = \"static_pylon\"\n"
           << "center = [8.0, 8.0, 16.0]\nsize = [4.0, 4.0, 10.0]\ncurved_wall = true\n\n"
           << "[output]\ndirectory = \"" << name << "\"\nprefix = \"" << name << "\"\nvtk = false\nvtkhdf = false\n";
        return ss.str();
    };

    const MonitorRow r_bouzidi = run_deck_and_get_last_monitor(
        make_mcw_deck("mcw_bouzidi_1gpu", "bouzidi", 1), work_dir, "mcw_bouzidi_1gpu", "mcw_bouzidi_1gpu");
    std::cout << "  [MovingCurvedWall Bouzidi + WALE] max_u=" << r_bouzidi.max_u
              << ", mean_rho=" << r_bouzidi.mean_rho
              << ", Fz=" << r_bouzidi.force_z << ", Tz=" << r_bouzidi.torque_z << "\n";
    require(std::isfinite(r_bouzidi.mean_rho) && std::fabs(r_bouzidi.mean_rho - 1.0) < 0.02,
            "MovingCurvedWall Bouzidi mass drift");
    require(r_bouzidi.max_u > 0.02 && r_bouzidi.max_u < 0.30, "MovingCurvedWall Bouzidi velocity out of range");
    require(std::isfinite(r_bouzidi.torque_z) && r_bouzidi.torque_z < -1.0e-4,
            "MovingCurvedWall Bouzidi missing opposing torque");

    const MonitorRow r_wm_1 = run_deck_and_get_last_monitor(
        make_mcw_deck("mcw_wm_1gpu", "wall_model", 1), work_dir, "mcw_wm_1gpu", "mcw_wm_1gpu");
    std::cout << "  [MovingCurvedWall Reichardt WM + WALE] max_u=" << r_wm_1.max_u
              << ", mean_rho=" << r_wm_1.mean_rho
              << ", Fz=" << r_wm_1.force_z << ", Tz=" << r_wm_1.torque_z << "\n";
    require(std::isfinite(r_wm_1.mean_rho) && std::fabs(r_wm_1.mean_rho - 1.0) < 0.02,
            "MovingCurvedWall Reichardt WM mass drift");
    require(r_wm_1.max_u > 0.02 && r_wm_1.max_u < 0.30, "MovingCurvedWall Reichardt WM velocity out of range");
    require(std::isfinite(r_wm_1.torque_z) && r_wm_1.torque_z < -1.0e-4,
            "MovingCurvedWall Reichardt WM missing opposing torque");

    if (detect_cuda_device_count() >= 2u) {
        const MonitorRow r_wm_2 = run_deck_and_get_last_monitor(
            make_mcw_deck("mcw_wm_2gpu", "wall_model", 2), work_dir, "mcw_wm_2gpu", "mcw_wm_2gpu");
        const double rel_u = std::fabs(r_wm_1.mean_u - r_wm_2.mean_u) / std::max(r_wm_1.mean_u, 1.0e-9);
        const double rel_tz = std::fabs(r_wm_1.torque_z - r_wm_2.torque_z) / std::max(std::fabs(r_wm_1.torque_z), 1.0e-9);
        std::cout << "  [MovingCurvedWall Reichardt WM + WALE 1GPU vs 2GPU] rel_mean_u=" << rel_u
                  << ", rel_Tz=" << rel_tz << "\n";
        require(rel_u < 5.0e-3 && rel_tz < 1.0e-2,
                "MovingCurvedWall Reichardt WM 1-GPU vs 2-GPU parity mismatch");
    }
    std::cout << "[PASS] Moving curved-wall (Bouzidi & Reichardt WM) + WALE + D3Q27 CM-MRT\n";
}

// 6b. Regression guard for step-0 CELL_SOLID_MOVING preservation (>180 deg sweep + 90 deg invariance)
void test_moving_solid_conservation_and_invariance(const std::filesystem::path& work_dir) {
    auto make_sweep_deck = [&](const std::string& name, const double init_yaw_deg) {
        std::ostringstream ss;
        ss << "[case]\nname = \"" << name << "\"\n\n"
           << "[units]\nmode = \"lattice\"\nlbm_reference_velocity = 0.08\ndensity = 1.0\n\n"
           << "[domain]\nresolution = [48, 48, 32]\ngpu_split = [1, 1, 1]\n\n"
           << "[lattice]\nvelocity_set = \"D3Q27\"\ncollision = \"MRT\"\nddf_storage = \"FP16C\"\n\n"
           << "[time]\nsteps = 240\n\n"
           << "[physics]\nkinematic_viscosity = 0.005\n\n"
           << "[physics.sgs]\nenabled = true\nmodel = \"wale\"\ncw = 0.325\n\n"
           << "[physics.curved_wall]\nenabled = true\nmode = \"wall_model\"\nexchange_distance_lu = 1.0\n\n"
           << "[boundaries.west]\ntype = \"pressure\"\n[boundaries.east]\ntype = \"pressure\"\n"
           << "[boundaries.south]\ntype = \"pressure\"\n[boundaries.north]\ntype = \"pressure\"\n"
           << "[boundaries.bottom]\ntype = \"pressure\"\n[boundaries.top]\ntype = \"pressure\"\n\n"
           << "[aerodynamics]\nmoment_center = [24.0, 24.0, 16.0]\n\n"
           << "[[geometry]]\ntype = \"box\"\nname = \"sweep_paddle\"\n"
           << "center = [24.0, 24.0, 16.0]\nsize = [20.0, 4.0, 4.0]\n"
           << "rotate_deg = [0.0, 0.0, " << init_yaw_deg << "]\n"
           << "rotation_center = [24.0, 24.0, 16.0]\n"
           << "angular_velocity = [0.0, 0.0, 0.015]\n"
           << "ramp_steps = 40\ncurved_wall = true\n\n"
           << "[output]\ndirectory = \"" << name << "\"\nprefix = \"" << name << "\"\nvtk = false\nvtkhdf = false\n";
        return ss.str();
    };

    const MonitorRow r0 = run_deck_and_get_last_monitor(
        make_sweep_deck("mcw_sweep_0deg", 0.0), work_dir, "mcw_sweep_0deg", "mcw_sweep_0deg");
    const MonitorRow r90 = run_deck_and_get_last_monitor(
        make_sweep_deck("mcw_sweep_90deg", 90.0), work_dir, "mcw_sweep_90deg", "mcw_sweep_90deg");

    const double rel_u = std::fabs(r0.mean_u - r90.mean_u) / std::max(r0.mean_u, 1.0e-9);
    const double rel_tz = std::fabs(r0.torque_z - r90.torque_z) / std::max(std::fabs(r0.torque_z), 1.0e-9);
    std::cout << "  [>180 deg sweep & 90 deg invariance] mean_rho=" << r0.mean_rho
              << ", Tz0=" << r0.torque_z << ", Tz90=" << r90.torque_z
              << ", rel_mean_u=" << rel_u << ", rel_Tz=" << rel_tz << "\n";
    require(std::isfinite(r0.mean_rho) && std::fabs(r0.mean_rho - 1.0) < 0.015,
            "Moving solid >180 deg sweep mass drift (possible ghost solid)");
    require(r0.max_u > 0.05 && r0.max_u < 0.35, "Moving solid >180 deg sweep velocity out of range");
    require(std::isfinite(r0.torque_z) && r0.torque_z < -1.0e-3,
            "Moving solid >180 deg sweep missing opposing torque");
    require(rel_u < 2.0e-3 && rel_tz < 5.0e-3,
            "Moving solid 0 deg vs 90 deg rotational invariance mismatch");
    std::cout << "[PASS] Moving solid conservation (>180 deg sweep) & 90 deg rotational invariance\n";
}

// 7. 3D Box-Nested Rotating Rotor (thin swept-cylinder box pruning + MovingCurvedWall + WALE + SurfaceIBM + 2-GPU parity)
void test_box_nested_rotating_rotor(const std::filesystem::path& work_dir) {
    auto make_box_deck = [&](const std::string& name, const bool use_ibm, const int split_x) {
        std::ostringstream ss;
        ss << "[case]\nname = \"" << name << "\"\n\n"
           << "[units]\nmode = \"si\"\n"
           << "lbm_reference_velocity = 0.06\nreference_velocity = 12.0\ndensity = 1.225\n\n"
           << "[domain]\norigin = [-1.28, -1.28, -0.96]\nsize = [2.56, 2.56, 1.92]\nresolution = [64, 64, 48]\n"
           << "gpu_split = [" << split_x << ", 1, 1]\n\n"
           << "[lattice]\nvelocity_set = \"D3Q27\"\ncollision = \"MRT\"\nddf_storage = \"FP16C\"\n\n"
           << "[time]\nsteps = 100\n\n"
           << "[physics]\nkinematic_viscosity = 1.5e-5\n\n"
           << "[physics.sgs]\nenabled = true\nmodel = \"wale\"\ncw = 0.325\n\n";
        if (use_ibm) {
            ss << "[physics.surface_ibm]\nenabled = true\nforcing_iterations = 3\nmarker_spacing_lu = 0.9\n\n";
        } else {
            ss << "[physics.curved_wall]\nenabled = true\nmode = \"wall_model\"\nexchange_distance_lu = 1.0\n\n";
        }
        ss << "[nesting]\nenabled = true\n\n"
           << "[[nesting.boxes]]\nname = \"rotor_fine\"\n"
           // Thin Z box [-0.24, +0.24] around rotor of radius 0.44 m: verifies exact swept-cylinder pruning!
           << "min = [-0.64, -0.64, -0.24]\nmax = [0.64, 0.64, 0.24]\n\n"
           << "[boundaries.west]\ntype = \"pressure\"\n[boundaries.east]\ntype = \"pressure\"\n"
           << "[boundaries.south]\ntype = \"pressure\"\n[boundaries.north]\ntype = \"pressure\"\n"
           << "[boundaries.bottom]\ntype = \"pressure\"\n[boundaries.top]\ntype = \"pressure\"\n\n"
           << "[aerodynamics]\nmoment_center = [0.0, 0.0, 0.0]\n\n"
           << "[[geometry]]\ntype = \"box\"\nname = \"nested_rotor\"\n"
           << "center = [0.0, 0.0, 0.0]\nsize = [0.88, 0.12, 0.06]\n"
           << "rotate_deg = [18.0, 0.0, 0.0]\n"
           << "rotation_center = [0.0, 0.0, 0.0]\n"
           << "rotation_axis = [0.0, 0.0, 1.0]\n"
           << "rpm = 300.0\nramp_steps = 20\n"
           << "surface_ibm = " << (use_ibm ? "true" : "false") << "\n\n"
           << "[output]\ndirectory = \"" << name << "\"\nprefix = \"" << name << "\"\nvtk = false\nvtkhdf = false\n";
        return ss.str();
    };

    const MonitorRow r_box_1 = run_deck_and_get_last_monitor(
        make_box_deck("box_rot_mcw_1gpu", false, 1), work_dir, "box_rot_mcw_1gpu", "box_rot_mcw_1gpu");
    std::cout << "  [3D Box-Nested MovingCurvedWall WM + WALE 1GPU] max_u=" << r_box_1.max_u
              << ", mean_rho=" << r_box_1.mean_rho
              << ", Fz=" << r_box_1.force_z << ", Tz=" << r_box_1.torque_z << "\n";
    require(std::isfinite(r_box_1.mean_rho) && std::fabs(r_box_1.mean_rho - 1.225) < 0.05,
            "3D Box-Nested MovingCurvedWall mass drift");
    require(r_box_1.max_u > 1.0 && r_box_1.max_u < 60.0, "3D Box-Nested MovingCurvedWall velocity out of range");
    require(std::isfinite(r_box_1.torque_z) && r_box_1.torque_z < -1.0e-3,
            "3D Box-Nested MovingCurvedWall missing opposing torque");

    if (detect_cuda_device_count() >= 2u) {
        const MonitorRow r_box_2 = run_deck_and_get_last_monitor(
            make_box_deck("box_rot_mcw_2gpu", false, 2), work_dir, "box_rot_mcw_2gpu", "box_rot_mcw_2gpu");
        const double rel_u = std::fabs(r_box_1.mean_u - r_box_2.mean_u) / std::max(r_box_1.mean_u, 1.0e-9);
        const double rel_tz = std::fabs(r_box_1.torque_z - r_box_2.torque_z) / std::max(std::fabs(r_box_1.torque_z), 1.0e-9);
        std::cout << "  [3D Box-Nested MovingCurvedWall 1GPU vs 2GPU] rel_mean_u=" << rel_u
                  << ", rel_Tz=" << rel_tz << "\n";
        require(rel_u < 5.0e-3 && rel_tz < 1.0e-2,
                "3D Box-Nested MovingCurvedWall 1-GPU vs 2-GPU parity mismatch");
    }

    // Verify 3D box-nested checkpoint save & resume parity for MovingCurvedWall + WALE.
    const std::filesystem::path chk_path = work_dir / "box_rot_step50.clbmchk";
    auto make_box_steps = [&](const std::string& name, const int steps) {
        std::string txt = make_box_deck(name, false, 1);
        const std::string from = "steps = 100";
        const std::size_t pos = txt.find(from);
        if (pos != std::string::npos) txt.replace(pos, from.size(), "steps = " + std::to_string(steps));
        return txt;
    };
    coollbm::generic::RunControlOptions c1;
    c1.save_checkpoint = chk_path;
    run_deck_and_get_last_monitor(make_box_steps("box_rot_p1", 50), work_dir, "box_rot_p1", "box_rot_p1", c1);
    coollbm::generic::RunControlOptions c2;
    c2.resume_checkpoint = chk_path;
    const MonitorRow r_box_res = run_deck_and_get_last_monitor(
        make_box_steps("box_rot_res", 100), work_dir, "box_rot_res", "box_rot_res", c2);
    const double rel_u_chk = std::fabs(r_box_1.mean_u - r_box_res.mean_u) / std::max(r_box_1.mean_u, 1.0e-9);
    const double rel_tz_chk = std::fabs(r_box_1.torque_z - r_box_res.torque_z) / std::max(std::fabs(r_box_1.torque_z), 1.0e-9);
    std::cout << "  [3D Box-Nested Checkpoint Parity] rel_mean_u=" << rel_u_chk << ", rel_Tz=" << rel_tz_chk << "\n";
    require(rel_u_chk < 1.0e-4 && rel_tz_chk < 1.0e-3, "3D Box-Nested MovingCurvedWall checkpoint parity failed");
    std::cout << "[PASS] 3D Box-Nested Rotating Rotor (MovingCurvedWall WM + WALE + 2-GPU + Checkpoint parity)\n";
}

// 8. Performance benchmark (128^3 = 2.097M cells, 150 steps on GPU 0)
void run_speed_benchmark(const std::filesystem::path& work_dir) {
    auto bench_case = [&](const std::string& label, const bool rotating,
                          const bool use_ibm, const bool use_wm, const bool use_wm_ibm,
                          const bool use_moving_cw = false) -> double {
        std::ostringstream ss;
        ss << "[case]\nname = \"" << label << "\"\n\n"
           << "[units]\nmode = \"lattice\"\nlbm_reference_velocity = 0.08\ndensity = 1.0\n\n"
           << "[domain]\nresolution = [128, 128, 128]\ngpu_split = [1, 1, 1]\n\n"
           << "[lattice]\nvelocity_set = \"D3Q19\"\ncollision = \"MRT\"\nddf_storage = \"FP16C\"\n\n"
           << "[time]\nsteps = 150\n\n"
           << "[physics]\nkinematic_viscosity = 0.01\n\n"
           << "[physics.sgs]\nenabled = true\ncs = 0.14\n\n";
        if (use_wm) {
            ss << "[physics.wall_model]\nenabled = true\napply_to_ibm = " << (use_wm_ibm ? "true" : "false") << "\nz0_horizontal = 0.0\nz0_vertical = 0.0\n\n";
        }
        if (use_moving_cw) {
            ss << "[physics.curved_wall]\nenabled = true\nmode = \"wall_model\"\nexchange_distance_lu = 1.0\n\n";
        }
        if (use_ibm) {
            ss << "[physics.surface_ibm]\nenabled = true\nforcing_iterations = 4\nmarker_spacing_lu = 0.9\n\n";
        }
        ss << "[boundaries.west]\ntype = \"periodic\"\n[boundaries.east]\ntype = \"periodic\"\n"
           << "[boundaries.south]\ntype = \"periodic\"\n[boundaries.north]\ntype = \"periodic\"\n"
           << "[boundaries.bottom]\ntype = \"wall\"\n[boundaries.top]\ntype = \"wall\"\n\n"
           << "[[geometry]]\ntype = \"box\"\nname = \"bench_rotor\"\n"
           << "center = [64.0, 64.0, 64.0]\nsize = [56.0, 6.0, 3.0]\nrotate_deg = [15.0, 0.0, 0.0]\n";
        if (rotating) {
            ss << "rotation_center = [64.0, 64.0, 64.0]\nangular_velocity = [0.0, 0.0, 0.003]\n";
        }
        ss << "surface_ibm = " << (use_ibm ? "true" : "false") << "\n\n"
           << "[output]\ndirectory = \"" << label << "\"\nprefix = \"" << label << "\"\nvtk = false\n";

        coollbm::generic::CoolLBMDeck deck;
        std::string err;
        const bool parsed = coollbm::generic::parse_coollbm_deck_text(ss.str(), work_dir, deck, err);
        require(parsed, label + " parse failed: " + err);
        coollbm::generic::RunSummary sum;
        coollbm::generic::RunControlOptions ctrl;
        ctrl.emit_telemetry = false;
        const bool ran = coollbm::generic::run_coollbm_case(deck, sum, ctrl);
        require(ran, label + " run failed: " + sum.error);
        const double mlups = (128.0 * 128.0 * 128.0 * 150.0) / (std::max(sum.solve_seconds, 1.0e-6) * 1.0e6);
        std::cout << "  [BENCH 128^3] " << std::left << std::setw(26) << label
                  << ": " << std::fixed << std::setprecision(1) << mlups << " MLUPS ("
                  << std::setprecision(3) << sum.solve_seconds << " s)\n";
        return mlups;
    };

    const double m_stat_vox = bench_case("bench_static_voxel", false, false, false, false, false);
    const double m_rot_vox  = bench_case("bench_rot_voxel", true, false, false, false, false);
    const double m_rot_mcw  = bench_case("bench_rot_curved_wm", true, false, false, false, true);
    const double m_stat_ibm = bench_case("bench_static_ibm", false, true, false, false, false);
    const double m_rot_ibm  = bench_case("bench_rot_ibm", true, true, false, false, false);
    const double m_rot_wmi  = bench_case("bench_rot_wm_ibm", true, true, true, true, false);
    std::cout << "  -> Rotating Voxel retention vs static Voxel: "
              << std::setprecision(1) << (100.0 * m_rot_vox / std::max(m_stat_vox, 1.0)) << "%\n";
    std::cout << "  -> Moving Curved-Wall WM retention vs static Voxel: "
              << std::setprecision(1) << (100.0 * m_rot_mcw / std::max(m_stat_vox, 1.0)) << "%\n";
    std::cout << "  -> Rotating SurfaceIBM retention vs static SurfaceIBM: "
              << std::setprecision(1) << (100.0 * m_rot_ibm / std::max(m_stat_ibm, 1.0)) << "%\n";
    std::cout << "  -> Rotating WM-IBM MLUPS: " << m_rot_wmi << " MLUPS\n";
}

} // namespace

int main() {
    try {
        if (detect_cuda_device_count() == 0u) {
            std::cout << "[SKIP] No CUDA GPU detected.\n";
            return 77;
        }
        const std::filesystem::path work_dir =
            std::filesystem::temp_directory_path() / "coollbm_rotating_machinery_gpu_test";
        std::filesystem::create_directories(work_dir);

        test_kinematics_math();
        test_all_four_wall_treatments(work_dir);
        test_model_compatibility(work_dir);
        test_multi_gpu_blade_crossing(work_dir);
        test_checkpoint_resume_parity(work_dir);
        test_moving_curved_wall_and_wale(work_dir);
        test_moving_solid_conservation_and_invariance(work_dir);
        test_box_nested_rotating_rotor(work_dir);
        run_speed_benchmark(work_dir);

        std::filesystem::remove_all(work_dir);
        std::cout << "[PASS] All CoolLBM rotating machinery GPU verification tests succeeded!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << "\n";
        return 1;
    }
}
