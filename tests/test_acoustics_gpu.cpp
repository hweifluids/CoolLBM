#include "acoustics.hpp"
#include "generic/deck.hpp"
#include "generic/runner.hpp"
#include "gpu/gpu.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

int fail(const std::string& msg) {
    std::cerr << "[FAIL] " << msg << '\n';
    return 1;
}

double pearson_corr(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double ma = 0.0, mb = 0.0;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        ma += a[i];
        mb += b[i];
    }
    ma /= static_cast<double>(a.size());
    mb /= static_cast<double>(b.size());
    double num = 0.0, da = 0.0, db = 0.0;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        const double xa = a[i] - ma;
        const double xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    const double den = std::sqrt(da * db);
    return (den > 1.0e-20) ? (num / den) : 0.0;
}

// Initializes a 3D Gaussian acoustic pressure pulse at (cx, cy, cz) in quiescent or uniform flow.
void init_gaussian_acoustic_pulse(coollbm::solver::Solver& solver,
                                  const double cx, const double cy, const double cz,
                                  const double amp_rho, const double sigma,
                                  const double ux0 = 0.0, const double uy0 = 0.0, const double uz0 = 0.0) {
    const auto& g = solver.grid();
    const std::uint32_t nx = g.size(0u), ny = g.size(1u), nz = g.size(2u);
    const double inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    for (std::uint32_t z = 0u; z < nz; ++z) {
        for (std::uint32_t y = 0u; y < ny; ++y) {
            for (std::uint32_t x = 0u; x < nx; ++x) {
                const coollbm::core::ulong idx =
                    static_cast<coollbm::core::ulong>(x) +
                    (static_cast<coollbm::core::ulong>(y) +
                     static_cast<coollbm::core::ulong>(z) * ny) * nx;
                const double dx = static_cast<double>(x) - cx;
                const double dy = static_cast<double>(y) - cy;
                const double dz = static_cast<double>(z) - cz;
                const double r2 = dx * dx + dy * dy + dz * dz;
                solver.density()[idx] = static_cast<float>(1.0 + amp_rho * std::exp(-r2 * inv_2s2));
                solver.velocity().x[idx] = static_cast<float>(ux0);
                solver.velocity().y[idx] = static_cast<float>(uy0);
                solver.velocity().z[idx] = static_cast<float>(uz0);
                solver.flags()[idx] = 0u;
            }
        }
    }
}

// Test 1 & 2: Exact Acoustic Equivalence between Direct Near-Field LBM and Permeable FWH
// for a 3D Gaussian acoustic pressure pulse (quiescent medium, single-GPU or dual-GPU).
int run_pulse_fwh_equivalence_test(const bool multi_gpu) {
    using namespace coollbm::acoustics;
    using namespace coollbm::solver;

    set_momentum_lattice(Momentum_Lattice::Q19);
    set_collision_operator(Collision_Operator::TRT);
    set_ddf_storage(DDF_Storage::FP32);
    set_thermal_lattice_enabled(false);
    set_curved_walls_enabled(false);
    set_moving_solid_voxels_enabled(false);
    Subgrid_Configuration sgs;
    sgs.enabled = false;
    set_subgrid_configuration(sgs);
    Wall_Model_Configuration wm;
    wm.enabled = false;
    set_wall_model_configuration(wm);

    const std::uint32_t N = 96u;
    const std::uint32_t dx_split = multi_gpu ? 2u : 1u;
    CaseCoefficients coeff;
    coeff.nu = 0.005f; // low viscosity so acoustic pulse propagates with minimal dissipation
    Solver solver(N, N, N, dx_split, 1u, 1u, coeff);

    const double c = 48.0;
    init_gaussian_acoustic_pulse(solver, c, c, c, 0.005, 3.0);
    solver.initialize();

    Config cfg;
    cfg.enabled = true;
    cfg.start_step = 1u;
    cfg.sample_stride = 1u;
    cfg.reference_pressure = 1.0e-5;
    cfg.compute_spectra = true;

    // Near-field direct microphone at R = 24 lu from center (x = 72, y = 48, z = 48)
    cfg.near_field.enabled = true;
    cfg.near_field.field_enabled = true;
    cfg.near_field.field_stride = 2u;
    cfg.near_field.roi_enabled = true;
    cfg.near_field.roi_min = {24.0, 24.0, 47.0};
    cfg.near_field.roi_max = {72.0, 72.0, 49.0};
    cfg.near_field.trilinear_interpolation = true;

    ReceiverSpec mic;
    mic.name = "direct_obs";
    mic.kind = ArrayKind::Point;
    mic.position = {c + 24.0, c, c};
    cfg.microphones.push_back(mic);

    // Permeable FWH Box enclosing the pulse: [c-12, c+12]^3 (radius 12 lu, strictly inside obs at 24 lu)
    cfg.fwh.enabled = true;
    cfg.fwh.surface_kind = FwhSurfaceKind::Box;
    cfg.fwh.surface_type = FwhSurfaceType::Permeable;
    cfg.fwh.min_corner = {c - 12.0, c - 12.0, c - 12.0};
    cfg.fwh.max_corner = {c + 12.0, c + 12.0, c + 12.0};
    cfg.fwh.panel_spacing_lu = 1.0;
    cfg.fwh.trilinear_interpolation = true;
    cfg.fwh.convective = false;

    ReceiverSpec obs;
    obs.name = "fwh_obs";
    obs.kind = ArrayKind::Point;
    obs.position = {c + 24.0, c, c};
    cfg.fwh.observers.push_back(obs);

    ScalingInfo sc;
    sc.si_mode = false;
    sc.dx_coarse = 1.0;
    sc.dt_coarse = 1.0;
    sc.rho_phys = 1.0;
    sc.rho0_lbm = 1.0;
    sc.p0_lbm = 1.0 / 3.0;
    sc.u_scale = 1.0;
    sc.p_scale = 1.0;
    sc.c0_lbm = 1.0 / std::sqrt(3.0);

    LevelBinding lb;
    lb.solver = &solver;
    lb.origin_phys = {0.0, 0.0, 0.0};
    lb.dx_phys = 1.0;
    lb.dt_phys = 1.0;

    const std::uint64_t steps = 70u; // wave arrives at R=24 around t = 24 / (1/sqrt(3)) = 41.6 steps
    const std::filesystem::path out_dir = std::filesystem::temp_directory_path() /
        (multi_gpu ? "coollbm_ac_pulse_mgpu" : "coollbm_ac_pulse_sgpu");
    AcousticsRuntime ac({lb}, cfg, sc, steps, {}, out_dir, "pulse");
    std::string err;
    if (!ac.initialize(err)) {
        return fail("AcousticsRuntime::initialize failed: " + err);
    }

    solver.set_step_write_macros_mode(0u);
    for (std::uint64_t s = 1u; s <= steps; ++s) {
        solver.step();
        ac.sample_step(s);
    }
    std::vector<AcousticArtifact> arts;
    ac.finalize(&arts);

    if (ac.microphone_results().size() != 1u || ac.fwh_results().size() != 1u) {
        return fail("Expected 1 mic result and 1 FWH observer result");
    }
    const auto& mr = ac.microphone_results()[0];
    const auto& fr = ac.fwh_results()[0];

    // Align FWH observer time grid with direct microphone samples on overlapping time window
    std::vector<double> direct_aligned, fwh_aligned;
    double max_direct = 0.0, max_fwh = 0.0;
    double t_peak_direct = 0.0, t_peak_fwh = 0.0;
    for (std::size_t i = 0u; i < mr.times.size(); ++i) {
        const double t = mr.times[i];
        if (mr.p_fluct[i] > max_direct) {
            max_direct = mr.p_fluct[i];
            t_peak_direct = t;
        }
        if (t < fr.t0 || fr.times.empty()) continue;
        const double fb = (t - fr.t0) / fr.dt;
        const long long b0 = static_cast<long long>(std::floor(fb));
        if (b0 < 0 || static_cast<std::size_t>(b0 + 1) >= fr.p_total.size()) continue;
        const double a = fb - static_cast<double>(b0);
        const double pf = (1.0 - a) * fr.p_total[b0] + a * fr.p_total[b0 + 1];
        if (pf > max_fwh) {
            max_fwh = pf;
            t_peak_fwh = t;
        }
        if (t >= 25.0 && t <= 62.0) {
            direct_aligned.push_back(mr.p_fluct[i]);
            fwh_aligned.push_back(pf);
        }
    }

    const double corr = pearson_corr(direct_aligned, fwh_aligned);
    const double rel_peak_err = (max_direct > 0.0) ? std::abs(max_fwh - max_direct) / max_direct : 1.0;
    const double expected_t_peak = 24.0 * std::sqrt(3.0) - 3.0; // N-wave leading crest arrives slightly ahead of R/c0
    std::cout << "[INFO] " << (multi_gpu ? "Multi-GPU" : "Single-GPU")
              << " 3D Pulse Equivalence: direct_peak=" << max_direct << " @ t=" << t_peak_direct
              << ", fwh_peak=" << max_fwh << " @ t=" << t_peak_fwh
              << ", corr=" << corr << ", rel_peak_err=" << (rel_peak_err * 100.0) << "%\n";

    if (max_direct <= 1.0e-5) {
        return fail("Direct near-field pulse amplitude too small");
    }
    if (std::abs(t_peak_direct - t_peak_fwh) > 2.5) {
        return fail("Peak arrival time mismatch between direct LBM and FWH");
    }
    if (corr < 0.94) {
        return fail("Direct vs FWH waveform correlation too low: " + std::to_string(corr));
    }
    if (rel_peak_err > 0.15) {
        return fail("Direct vs FWH peak amplitude error > 15%: " + std::to_string(rel_peak_err));
    }
    if (std::abs(t_peak_direct - expected_t_peak) > 6.0) {
        return fail("Acoustic wave speed mismatch");
    }
    return 0;
}

// Test 3: Convective FWH (Form 1C) upstream/downstream Doppler arrival asymmetry in uniform mean flow
int run_convective_fwh_test(const bool multi_gpu) {
    using namespace coollbm::acoustics;
    using namespace coollbm::solver;

    set_momentum_lattice(Momentum_Lattice::Q19);
    set_collision_operator(Collision_Operator::TRT);
    set_ddf_storage(DDF_Storage::FP32);
    set_thermal_lattice_enabled(false);

    const std::uint32_t N = 80u;
    const std::uint32_t dx_split = multi_gpu ? 2u : 1u;
    CaseCoefficients coeff;
    coeff.nu = 0.006f;
    Solver solver(N, N, N, dx_split, 1u, 1u, coeff);

    const double c = 40.0;
    const double u_inf = 0.10; // M_inf = 0.10 * sqrt(3) = 0.1732
    init_gaussian_acoustic_pulse(solver, c, c, c, 0.004, 3.0, u_inf, 0.0, 0.0);
    solver.initialize();

    Config cfg;
    cfg.enabled = true;
    cfg.start_step = 1u;
    cfg.sample_stride = 1u;
    cfg.freestream_velocity = {u_inf, 0.0, 0.0};
    cfg.fwh.enabled = true;
    cfg.fwh.surface_kind = FwhSurfaceKind::Sphere;
    cfg.fwh.surface_type = FwhSurfaceType::Permeable;
    cfg.fwh.center = {c, c, c};
    cfg.fwh.radius = 12.0;
    cfg.fwh.panel_spacing_lu = 1.5;
    cfg.fwh.convective = true;

    ReceiverSpec obs_down, obs_up;
    obs_down.name = "downstream";
    obs_down.kind = ArrayKind::Point;
    obs_down.position = {c + 30.0, c, c};
    obs_up.name = "upstream";
    obs_up.kind = ArrayKind::Point;
    obs_up.position = {c - 30.0, c, c};
    cfg.fwh.observers.push_back(obs_down);
    cfg.fwh.observers.push_back(obs_up);

    ScalingInfo sc;
    sc.si_mode = false;
    sc.c0_lbm = 1.0 / std::sqrt(3.0);

    LevelBinding lb;
    lb.solver = &solver;
    lb.origin_phys = {0.0, 0.0, 0.0};
    lb.dx_phys = 1.0;
    lb.dt_phys = 1.0;

    const std::uint64_t steps = 45u;
    const std::filesystem::path out_dir = std::filesystem::temp_directory_path() / "coollbm_ac_conv";
    AcousticsRuntime ac({lb}, cfg, sc, steps, {}, out_dir, "conv");
    std::string err;
    if (!ac.initialize(err)) {
        return fail("Convective FWH initialize failed: " + err);
    }
    solver.set_step_write_macros_mode(0u);
    for (std::uint64_t s = 1u; s <= steps; ++s) {
        solver.step();
        ac.sample_step(s);
    }
    ac.finalize();
    if (ac.fwh_results().size() != 2u) {
        return fail("Expected 2 convective observers");
    }
    const auto& down = ac.fwh_results()[0];
    const auto& up = ac.fwh_results()[1];
    auto peak_time = [](const FwhObserverResult& r) {
        double best_v = -1.0, best_t = 0.0;
        for (std::size_t i = 0u; i < r.p_total.size(); ++i) {
            if (r.p_total[i] > best_v) {
                best_v = r.p_total[i];
                best_t = r.times[i];
            }
        }
        return best_t;
    };
    const double t_down = peak_time(down);
    const double t_up = peak_time(up);
    std::cout << "[INFO] Convective Form 1C FWH (M=0.173): t_downstream=" << t_down
              << ", t_upstream=" << t_up << " (ratio=" << (t_up / std::max(1.0, t_down)) << ")\n";
    if (!(t_down > 10.0 && t_up > t_down + 10.0)) {
        return fail("Convective FWH failed to show expected upstream/downstream Doppler delay");
    }
    return 0;
}

// Test 4: Strict In-Situ GPU Performance Overhead Gate (< 20% slowdown with ALL acoustic models active!)
int run_overhead_benchmark(const bool multi_gpu) {
    using namespace coollbm::acoustics;
    using namespace coollbm::solver;

    set_momentum_lattice(Momentum_Lattice::Q19);
    set_collision_operator(Collision_Operator::SRT);
    set_ddf_storage(DDF_Storage::FP16C); // fastest/tightest LBM memory footprint -> strictest overhead test!
    set_thermal_lattice_enabled(false);
    set_curved_walls_enabled(false);
    set_moving_solid_voxels_enabled(false);
    Subgrid_Configuration sgs;
    sgs.enabled = false;
    set_subgrid_configuration(sgs);

    const std::uint32_t nx = multi_gpu ? 256u : 128u;
    const std::uint32_t ny = 128u;
    const std::uint32_t nz = 128u;
    const std::uint32_t dx_split = multi_gpu ? 2u : 1u;

    CaseCoefficients coeff;
    coeff.nu = 0.01f;
    Solver solver(nx, ny, nz, dx_split, 1u, 1u, coeff);
    init_gaussian_acoustic_pulse(solver, nx * 0.5, ny * 0.5, nz * 0.5, 0.002, 4.0);
    solver.initialize();

    const std::uint64_t warmup = 80u;
    const std::uint64_t bench_steps = 320u; // exact multiple of 16-step FWH batch & 4-step field stride

    // 4A. Baseline LBM (no acoustics)
    solver.set_step_write_macros_mode(0u);
    for (std::uint64_t s = 0u; s < warmup; ++s) solver.step();
    solver.synchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint64_t s = 0u; s < bench_steps; ++s) solver.step();
    solver.synchronize();
    const double base_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // 4B. LBM + ALL acoustics models active simultaneously in-situ on GPU:
    //     - Near-field 32-mic circular array (every step, trilinear)
    //     - Near-field direct acoustic field (full 3D domain, field_stride = 4, pressure-only mode)
    //     - Far-field permeable FWH Box (~9,600 panels) + 32 far-field observers (every step!)
    Config cfg;
    cfg.enabled = true;
    cfg.start_step = 1u;
    cfg.sample_stride = 1u;
    cfg.near_field.enabled = true;
    cfg.near_field.field_enabled = true;
    cfg.near_field.field_stride = 4u;
    cfg.near_field.roi_enabled = false; // full 3D domain!
    cfg.near_field.trilinear_interpolation = true;

    ReceiverSpec mic_ring;
    mic_ring.name = "near_ring";
    mic_ring.kind = ArrayKind::Circle;
    mic_ring.center = {nx * 0.5, ny * 0.5, nz * 0.5};
    mic_ring.axis = {0.0, 0.0, 1.0};
    mic_ring.radius = 30.0;
    mic_ring.count = 32u;
    cfg.microphones.push_back(mic_ring);

    cfg.fwh.enabled = true;
    cfg.fwh.surface_kind = FwhSurfaceKind::Box;
    cfg.fwh.surface_type = FwhSurfaceType::Permeable;
    cfg.fwh.min_corner = {nx * 0.5 - 20.0, ny * 0.5 - 20.0, nz * 0.5 - 20.0};
    cfg.fwh.max_corner = {nx * 0.5 + 20.0, ny * 0.5 + 20.0, nz * 0.5 + 20.0};
    cfg.fwh.panel_spacing_lu = 1.0; // 6 * 40 * 40 = 9,600 panels!
    cfg.fwh.trilinear_interpolation = true;
    cfg.fwh.convective = true;
    cfg.freestream_velocity = {0.05, 0.0, 0.0};

    ReceiverSpec obs_ring;
    obs_ring.name = "far_ring";
    obs_ring.kind = ArrayKind::Circle;
    obs_ring.center = {nx * 0.5, ny * 0.5, nz * 0.5};
    obs_ring.axis = {0.0, 0.0, 1.0};
    obs_ring.radius = 500.0;
    obs_ring.count = 32u;
    cfg.fwh.observers.push_back(obs_ring);

    ScalingInfo sc;
    sc.si_mode = false;
    sc.c0_lbm = 1.0 / std::sqrt(3.0);

    LevelBinding lb;
    lb.solver = &solver;
    lb.origin_phys = {0.0, 0.0, 0.0};
    lb.dx_phys = 1.0;
    lb.dt_phys = 1.0;

    const std::filesystem::path out_dir = std::filesystem::temp_directory_path() /
        (multi_gpu ? "coollbm_ac_bench_mgpu" : "coollbm_ac_bench_sgpu");
    AcousticsRuntime ac({lb}, cfg, sc, warmup + bench_steps, {}, out_dir, "bench");
    std::string err;
    if (!ac.initialize(err)) {
        return fail("Benchmark AcousticsRuntime::initialize failed: " + err);
    }

    for (std::uint64_t s = 1u; s <= warmup; ++s) {
        solver.set_step_write_macros_mode(ac.needs_full_domain_pressure_at_step(s) ? 2u : 0u);
        solver.step();
        ac.sample_step(s);
    }
    solver.synchronize();
    const auto t1 = std::chrono::steady_clock::now();
    for (std::uint64_t s = warmup + 1u; s <= warmup + bench_steps; ++s) {
        solver.set_step_write_macros_mode(ac.needs_full_domain_pressure_at_step(s) ? 2u : 0u);
        solver.step();
        ac.sample_step(s);
    }
    solver.synchronize();
    const double ac_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

    const double cells = static_cast<double>(nx) * ny * nz;
    const double base_mlups = (cells * bench_steps) / (base_s * 1.0e6);
    const double ac_mlups = (cells * bench_steps) / (ac_s * 1.0e6);
    const double overhead_pct = ((ac_s - base_s) / base_s) * 100.0;

    // Also measure near-field-only and FWH-only breakdowns for diagnostic clarity
    auto measure_cfg = [&](const Config& sub_cfg) -> double {
        AcousticsRuntime sub_ac({lb}, sub_cfg, sc, warmup + bench_steps, {}, out_dir, "sub");
        std::string serr;
        if (!sub_ac.initialize(serr)) return -1.0;
        for (std::uint64_t s = 1u; s <= warmup; ++s) {
            solver.set_step_write_macros_mode(sub_ac.needs_full_domain_pressure_at_step(s) ? 2u : 0u);
            solver.step();
            sub_ac.sample_step(s);
        }
        solver.synchronize();
        const auto ts = std::chrono::steady_clock::now();
        for (std::uint64_t s = warmup + 1u; s <= warmup + bench_steps; ++s) {
            solver.set_step_write_macros_mode(sub_ac.needs_full_domain_pressure_at_step(s) ? 2u : 0u);
            solver.step();
            sub_ac.sample_step(s);
        }
        solver.synchronize();
        const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        return ((dt_s - base_s) / base_s) * 100.0;
    };
    Config cfg_nf_mics = cfg; cfg_nf_mics.near_field.field_enabled = false; cfg_nf_mics.fwh.enabled = false;
    Config cfg_nf_full = cfg; cfg_nf_full.fwh.enabled = false;
    Config cfg_fwh_only = cfg; cfg_fwh_only.near_field.enabled = false;
    const double ov_mics = measure_cfg(cfg_nf_mics);
    const double ov_nf   = measure_cfg(cfg_nf_full);
    const double ov_fwh  = measure_cfg(cfg_fwh_only);

    std::cout << "[BENCH] " << (multi_gpu ? "Dual-GPU" : "Single-GPU")
              << " (" << nx << "x" << ny << "x" << nz << " FP16C D3Q19, "
              << ac.summary().fwh_panel_count << " FWH panels x 32 obs + 32 mics + full 3D OASPL field):\n"
              << "        Baseline:  " << base_mlups << " MLUPS (" << (base_s * 1000.0 / bench_steps) << " ms/step)\n"
              << "        Acoustics: " << ac_mlups << " MLUPS (" << (ac_s * 1000.0 / bench_steps) << " ms/step)\n"
              << "        Overhead:  " << overhead_pct << "% (limit <= 20.0%)\n"
              << "        Breakdown: mics_only=" << ov_mics << "%, nf_mics+3D_field=" << ov_nf
              << "%, fwh_only=" << ov_fwh << "%\n";

    if (overhead_pct > 20.0) {
        return fail("In-situ acoustics overhead exceeded 20% budget: " + std::to_string(overhead_pct) + "%");
    }
    return 0;
}

// Test 5: Compressible KBC D3Q27 + End-to-End CoolLBM Runner Deck Integration
int run_compressible_kbc_and_runner_test(const bool multi_gpu) {
    using namespace coollbm::generic;

    const std::filesystem::path out_dir = std::filesystem::temp_directory_path() /
        (multi_gpu ? "coollbm_ac_runner_mgpu" : "coollbm_ac_runner_sgpu");
    std::error_code ec;
    std::filesystem::remove_all(out_dir, ec);

    const std::string split_str = multi_gpu ? "[2, 1, 1]" : "[1, 1, 1]";
    const std::string toml =
        "[case]\n"
        "name = \"ac_kbc_runner\"\n"
        "output_dir = \"" + out_dir.generic_string() + "\"\n\n"
        "[units]\n"
        "mode = \"lattice\"\n\n"
        "[domain]\n"
        "resolution = [48, 48, 48]\n"
        "gpu_split = " + split_str + "\n\n"
        "[lattice]\n"
        "velocity_set = \"D3Q27\"\n"
        "collision = \"KBC\"\n"
        "kbc_compressible = true\n"
        "ddf_storage = \"FP32\"\n\n"
        "[time]\n"
        "steps = 40\n\n"
        "[physics]\n"
        "kinematic_viscosity = 0.01\n\n"
        "[acoustics]\n"
        "enabled = true\n"
        "start_step = 2\n"
        "sample_stride = 1\n"
        "reference_pressure = 1.0e-5\n"
        "compute_spectra = true\n\n"
        "[acoustics.near_field]\n"
        "enabled = true\n"
        "field_enabled = true\n"
        "field_stride = 4\n"
        "roi_enabled = true\n"
        "roi_min = [12.0, 12.0, 23.0]\n"
        "roi_max = [36.0, 36.0, 25.0]\n\n"
        "[[acoustics.microphones]]\n"
        "name = \"nf_pt\"\n"
        "kind = \"point\"\n"
        "position = [32.0, 24.0, 24.0]\n\n"
        "[acoustics.fwh]\n"
        "enabled = true\n"
        "surface_kind = \"box\"\n"
        "surface_type = \"permeable\"\n"
        "min = [16.0, 16.0, 16.0]\n"
        "max = [32.0, 32.0, 32.0]\n"
        "panel_spacing_lu = 2.0\n\n"
        "[[acoustics.fwh.observers]]\n"
        "name = \"ff_arc\"\n"
        "kind = \"circle\"\n"
        "center = [24.0, 24.0, 24.0]\n"
        "radius = 60.0\n"
        "count = 6\n\n"
        "[output]\n"
        "directory = \"" + out_dir.generic_string() + "\"\n"
        "vtk = false\n";

    CoolLBMDeck deck;
    std::string err;
    if (!parse_coollbm_deck_text(toml, {}, deck, err)) {
        return fail("Runner deck parse failed: " + err);
    }
    RunSummary summary;
    if (!run_coollbm_case(deck, summary)) {
        return fail("run_coollbm_case failed: " + summary.error);
    }
    if (summary.acoustics_samples == 0u || summary.acoustics_fwh_panels == 0u) {
        return fail("Runner acoustics summary recorded 0 samples or 0 FWH panels");
    }
    const std::filesystem::path ac_dir = out_dir / "acoustics";
    const std::vector<std::string> expected_files = {
        "ac_kbc_runner_acoustics_summary.csv",
        "ac_kbc_runner_mic_nf_pt.csv",
        "ac_kbc_runner_fwh_ff_arc.csv",
        "ac_kbc_runner_fwh_surface.vtk",
        "ac_kbc_runner_acoustics_field.vtk"
    };
    for (const auto& fn : expected_files) {
        if (!std::filesystem::exists(ac_dir / fn)) {
            return fail("Expected runner acoustics artifact missing: " + (ac_dir / fn).string());
        }
    }
    std::cout << "[INFO] Compressible KBC D3Q27 + Runner End-to-End: samples="
              << summary.acoustics_samples << ", fwh_panels=" << summary.acoustics_fwh_panels
              << ", all 5 acoustics artifacts verified.\n";
    return 0;
}

// Test 6: Exact Moving-Surface Farassat Form 1A Validation (Spinning Permeable FWH Sphere at M_tip ~ 0.194)
// Physically, a rotating permeable control surface enclosing a 3D acoustic pulse in quiescent fluid MUST
// reconstruct the exact same far-field pressure waveform as the stationary direct LBM microphone.
int run_rotating_fwh_pulse_equivalence(const bool multi_gpu) {
    using namespace coollbm::acoustics;
    using namespace coollbm::solver;

    set_momentum_lattice(Momentum_Lattice::Q19);
    set_collision_operator(Collision_Operator::TRT);
    set_ddf_storage(DDF_Storage::FP32);
    set_thermal_lattice_enabled(false);
    set_curved_walls_enabled(false);
    set_moving_solid_voxels_enabled(false);
    Subgrid_Configuration sgs;
    sgs.enabled = false;
    set_subgrid_configuration(sgs);

    const std::uint32_t n = 96u;
    const std::uint32_t dx_split = multi_gpu ? 2u : 1u;
    CaseCoefficients coeff;
    coeff.nu = 0.004f;
    Solver solver(n, n, n, dx_split, 1u, 1u, coeff);

    const double cx = 48.0, cy = 48.0, cz = 48.0;
    init_gaussian_acoustic_pulse(solver, cx, cy, cz, 0.005, 4.0);
    solver.initialize();

    Config cfg;
    cfg.enabled = true;
    cfg.start_step = 1u;
    cfg.sample_stride = 1u;
    cfg.reference_pressure = 1.0e-5;
    cfg.compute_spectra = false;

    cfg.near_field.enabled = true;
    cfg.near_field.field_enabled = false;
    cfg.near_field.trilinear_interpolation = true;

    ReceiverSpec mic;
    mic.name = "direct_obs";
    mic.kind = ArrayKind::Point;
    mic.position = {cx + 24.0, cy, cz};
    cfg.microphones.push_back(mic);

    cfg.fwh.enabled = true;
    cfg.fwh.surface_kind = FwhSurfaceKind::Sphere;
    cfg.fwh.surface_type = FwhSurfaceType::Permeable;
    cfg.fwh.center = {cx, cy, cz};
    cfg.fwh.radius = 12.0;
    cfg.fwh.panel_spacing_lu = 1.0;
    cfg.fwh.tessellation = 48u;
    cfg.fwh.trilinear_interpolation = true;
    cfg.fwh.convective = false;
    cfg.fwh.rotating = true;
    cfg.fwh.rotation_center = {cx, cy, cz};
    cfg.fwh.rotation_axis = {0.0, 0.0, 1.0};
    // Tip Mach = 0.008 * 12 / 0.57735 = 0.166 (non-trivial Doppler & centripetal acceleration!)
    cfg.fwh.angular_velocity = {0.0, 0.0, 0.008};
    cfg.fwh.observers.push_back(mic);

    ScalingInfo sc;
    sc.si_mode = false;
    sc.c0_lbm = 1.0 / std::sqrt(3.0);

    LevelBinding lb;
    lb.solver = &solver;
    lb.origin_phys = {0.0, 0.0, 0.0};
    lb.dx_phys = 1.0;
    lb.dt_phys = 1.0;

    const std::filesystem::path out_dir = std::filesystem::temp_directory_path() /
        (multi_gpu ? "coollbm_ac_rot_pulse_mgpu" : "coollbm_ac_rot_pulse_sgpu");
    std::error_code ec;
    std::filesystem::remove_all(out_dir, ec);

    const std::uint64_t steps = 74u;
    // Compare exact static sphere (rotating=false) vs spinning sphere (M_tip=0.166) vs Direct LBM!
    Config cfg_st = cfg;
    cfg_st.fwh.rotating = false;
    AcousticsRuntime ac_st({lb}, cfg_st, sc, steps, {}, out_dir, "rot_pulse_st");
    AcousticsRuntime ac({lb}, cfg, sc, steps, {}, out_dir, "rot_pulse");
    std::string err;
    if (!ac_st.initialize(err) || !ac.initialize(err)) {
        return fail("Rotating FWH AcousticsRuntime::initialize failed: " + err);
    }

    solver.set_step_write_macros_mode(0u);
    for (std::uint64_t s = 1u; s <= steps; ++s) {
        solver.step();
        ac_st.sample_step(s);
        ac.sample_step(s);
    }
    if (!ac_st.finalize() || !ac.finalize()) {
        return fail("Rotating FWH AcousticsRuntime::finalize failed");
    }

    if (ac.microphone_results().size() != 1u || ac.fwh_results().size() != 1u) {
        return fail("Rotating FWH expected 1 mic and 1 observer result");
    }
    const auto& mr = ac.microphone_results()[0];
    const auto& fr = ac.fwh_results()[0];
    const auto& fst = ac_st.fwh_results()[0];

    std::vector<double> d_sig, f_sig, st_sig;
    double d_peak = 0.0, f_peak = 0.0, fst_peak = 0.0;
    double f_pT_peak = 0.0, fst_pT_peak = 0.0, f_pL_peak = 0.0, fst_pL_peak = 0.0;
    for (std::size_t i = 0u; i < mr.times.size(); ++i) {
        const double t = mr.times[i];
        if (mr.p_fluct[i] > d_peak) d_peak = mr.p_fluct[i];
        if (t < fr.t0 || fr.times.empty() || t < fst.t0 || fst.times.empty()) continue;
        const double fb = (t - fr.t0) / fr.dt;
        const long long b0 = static_cast<long long>(std::floor(fb));
        const double fb_st = (t - fst.t0) / fst.dt;
        const long long b0_st = static_cast<long long>(std::floor(fb_st));
        if (b0 < 0 || static_cast<std::size_t>(b0 + 1) >= fr.p_total.size()) continue;
        if (b0_st < 0 || static_cast<std::size_t>(b0_st + 1) >= fst.p_total.size()) continue;
        const double a = fb - static_cast<double>(b0);
        const double pf = (1.0 - a) * fr.p_total[b0] + a * fr.p_total[b0 + 1];
        const double pTf = (1.0 - a) * fr.p_thickness[b0] + a * fr.p_thickness[b0 + 1];
        const double pLf = (1.0 - a) * fr.p_loading[b0] + a * fr.p_loading[b0 + 1];
        const double a_st = fb_st - static_cast<double>(b0_st);
        const double pf_st = (1.0 - a_st) * fst.p_total[b0_st] + a_st * fst.p_total[b0_st + 1];
        const double pT_st = (1.0 - a_st) * fst.p_thickness[b0_st] + a_st * fst.p_thickness[b0_st + 1];
        const double pL_st = (1.0 - a_st) * fst.p_loading[b0_st] + a_st * fst.p_loading[b0_st + 1];
        if (pf > f_peak) f_peak = pf;
        if (pf_st > fst_peak) fst_peak = pf_st;
        if (pTf > f_pT_peak) f_pT_peak = pTf;
        if (pT_st > fst_pT_peak) fst_pT_peak = pT_st;
        if (pLf > f_pL_peak) f_pL_peak = pLf;
        if (pL_st > fst_pL_peak) fst_pL_peak = pL_st;
        if (t >= 25.0 && t <= 62.0) {
            d_sig.push_back(mr.p_fluct[i]);
            f_sig.push_back(pf);
            st_sig.push_back(pf_st);
        }
    }
    const double corr = pearson_corr(d_sig, f_sig);
    const double corr_vs_static = pearson_corr(st_sig, f_sig);
    const double rel_peak_err = std::abs(f_peak - d_peak) / std::max(1.0e-12, d_peak);
    const double rel_vs_static = std::abs(f_peak - fst_peak) / std::max(1.0e-12, fst_peak);
    std::cout << "[INFO] " << (multi_gpu ? "Multi-GPU" : "Single-GPU")
              << " Rotating Permeable FWH (M_tip=0.166) vs Direct LBM: direct_peak=" << d_peak
              << ", static_fwh_peak=" << fst_peak << " (pT=" << fst_pT_peak << ", pL=" << fst_pL_peak << ")"
              << ", rot_fwh_peak=" << f_peak << " (pT=" << f_pT_peak << ", pL=" << f_pL_peak << ")"
              << ", corr_direct=" << corr << ", corr_static=" << corr_vs_static
              << ", err_vs_direct=" << (rel_peak_err * 100.0)
              << "%, err_vs_static=" << (rel_vs_static * 100.0) << "%\n";
    if (!(d_peak > 1.0e-5 && f_peak > 1.0e-5 && corr >= 0.995 && corr_vs_static >= 0.999 &&
          rel_peak_err <= 0.05 && rel_vs_static <= 0.02)) {
        return fail("Rotating permeable FWH failed equivalence gate (corr=" + std::to_string(corr) +
                    ", corr_static=" + std::to_string(corr_vs_static) +
                    ", err_vs_direct=" + std::to_string(rel_peak_err) +
                    ", err_vs_static=" + std::to_string(rel_vs_static) + ")");
    }
    return 0;
}

// Test 7: Spinning SurfaceIBM Rotor Blade + Moving Impermeable Farassat 1A End-to-End
int run_rotating_rotor_blade_fwh_test(const bool multi_gpu) {
    using namespace coollbm::generic;

    const std::filesystem::path out_dir = std::filesystem::temp_directory_path() /
        (multi_gpu ? "coollbm_ac_rotor_ibm_mgpu" : "coollbm_ac_rotor_ibm_sgpu");
    std::error_code ec;
    std::filesystem::remove_all(out_dir, ec);

    const std::string split_str = multi_gpu ? "[2, 1, 1]" : "[1, 1, 1]";
    const std::string toml =
        "[case]\n"
        "name = \"rotor_blade_fwh\"\n"
        "output_dir = \"" + out_dir.generic_string() + "\"\n\n"
        "[units]\n"
        "mode = \"lattice\"\n\n"
        "[domain]\n"
        "resolution = [48, 48, 40]\n"
        "gpu_split = " + split_str + "\n\n"
        "[lattice]\n"
        "velocity_set = \"D3Q19\"\n"
        "collision = \"SRT\"\n"
        "ddf_storage = \"FP32\"\n\n"
        "[time]\n"
        "steps = 48\n\n"
        "[physics]\n"
        "kinematic_viscosity = 0.02\n\n"
        "[physics.surface_ibm]\n"
        "enabled = true\n"
        "forcing_iterations = 4\n"
        "marker_spacing_lu = 1.0\n\n"
        "[[geometry]]\n"
        "name = \"rotor_blade\"\n"
        "type = \"box\"\n"
        "center = [24.0, 24.0, 20.0]\n"
        "size = [16.0, 3.0, 2.0]\n"
        "rotation_center = [24.0, 24.0, 20.0]\n"
        "rotation_axis = [0.0, 0.0, 1.0]\n"
        "angular_velocity = [0.0, 0.0, 0.012]\n"
        "ramp_duration = 8.0\n"
        "surface_ibm = true\n\n"
        "[acoustics]\n"
        "enabled = true\n"
        "start_step = 4\n"
        "sample_stride = 1\n"
        "reference_pressure = 1.0e-5\n"
        "compute_spectra = true\n\n"
        "[acoustics.near_field]\n"
        "enabled = true\n"
        "field_enabled = false\n\n"
        "[[acoustics.microphones]]\n"
        "name = \"rotor_near\"\n"
        "kind = \"point\"\n"
        "position = [38.0, 24.0, 20.0]\n\n"
        "[acoustics.fwh]\n"
        "enabled = true\n"
        "surface_kind = \"box\"\n"
        "surface_type = \"impermeable\"\n"
        "min = [16.0, 22.5, 19.0]\n"
        "max = [32.0, 25.5, 21.0]\n"
        "panel_spacing_lu = 1.5\n"
        "sample_offset_lu = 1.0\n"
        "lrf_zone = \"rotor_blade\"\n\n"
        "[[acoustics.fwh.observers]]\n"
        "name = \"far_ring\"\n"
        "kind = \"circle\"\n"
        "center = [24.0, 24.0, 20.0]\n"
        "radius = 80.0\n"
        "count = 8\n\n"
        "[output]\n"
        "directory = \"" + out_dir.generic_string() + "\"\n"
        "vtk = false\n";

    CoolLBMDeck deck;
    std::string err;
    if (!parse_coollbm_deck_text(toml, {}, deck, err)) {
        return fail("Rotor IBM+FWH deck parse failed: " + err);
    }
    RunSummary summary;
    if (!run_coollbm_case(deck, summary)) {
        return fail("Rotor IBM+FWH run_coollbm_case failed: " + summary.error);
    }
    if (summary.acoustics_samples == 0u || summary.acoustics_fwh_panels == 0u ||
        !std::isfinite(summary.acoustics_max_fwh_oaspl_db) ||
        summary.acoustics_max_fwh_oaspl_db <= -100.0) {
        return fail("Rotor IBM+FWH produced invalid or silent FWH OASPL: " +
                    std::to_string(summary.acoustics_max_fwh_oaspl_db));
    }
    std::cout << "[INFO] " << (multi_gpu ? "Multi-GPU" : "Single-GPU")
              << " Rotating SurfaceIBM Blade + Moving Impermeable Farassat 1A: panels="
              << summary.acoustics_fwh_panels << ", max_fwh_oaspl="
              << summary.acoustics_max_fwh_oaspl_db << " dB.\n";
    return 0;
}

// Test 8: 2-Level Cylindrical Sliding-Mesh LRF + Aeroacoustics Full Coupling
// Verifies:
//   (A) Stationary outer permeable FWH box (skips LRF level cleanly) + Lab-in-LRF dynamic mic + Co-rotating blade mic
//   (B) Co-rotating permeable FWH cylinder inside the Sliding-Mesh LRF level (lrf_zone = "L1_rotor")
int run_sliding_lrf_acoustics_coupling_test(const bool multi_gpu) {
    using namespace coollbm::generic;

    auto run_lrf_case = [&](const bool co_rotating_fwh, const std::string& tag) -> int {
        const std::filesystem::path out_dir = std::filesystem::temp_directory_path() /
            ((multi_gpu ? "coollbm_ac_lrf_mgpu_" : "coollbm_ac_lrf_sgpu_") + tag);
        std::error_code ec;
        std::filesystem::remove_all(out_dir, ec);

        const std::string split_str = multi_gpu ? "[2, 1, 1]" : "[1, 1, 1]";
        const std::string fwh_block = co_rotating_fwh
            ? (
                "[acoustics.fwh]\n"
                "enabled = true\n"
                "surface_kind = \"cylinder\"\n"
                "surface_type = \"permeable\"\n"
                "center = [24.0, 24.0, 24.0]\n"
                "radius = 9.0\n"
                "height = 12.0\n"
                "axis = \"z\"\n"
                "panel_spacing_lu = 2.0\n"
                "lrf_zone = \"L1_rotor\"\n\n")
            : (
                "[acoustics.fwh]\n"
                "enabled = true\n"
                "surface_kind = \"box\"\n"
                "surface_type = \"permeable\"\n"
                "min = [6.0, 6.0, 8.0]\n"
                "max = [42.0, 42.0, 40.0]\n"
                "panel_spacing_lu = 2.5\n\n");

        const std::string toml =
            "[case]\n"
            "name = \"lrf_acoustics_" + tag + "\"\n"
            "output_dir = \"" + out_dir.generic_string() + "\"\n\n"
            "[units]\n"
            "mode = \"lattice\"\n\n"
            "[domain]\n"
            "resolution = [48, 48, 48]\n"
            "gpu_split = " + split_str + "\n\n"
            "[lattice]\n"
            "velocity_set = \"D3Q19\"\n"
            "collision = \"SRT\"\n"
            "ddf_storage = \"FP32\"\n\n"
            "[time]\n"
            "steps = 36\n\n"
            "[physics]\n"
            "kinematic_viscosity = 0.02\n\n"
            "[[geometry]]\n"
            "name = \"rotor_blade\"\n"
            "type = \"box\"\n"
            "center = [24.0, 24.0, 24.0]\n"
            "size = [10.0, 2.0, 2.0]\n"
            "rotate_deg = [15.0, 0.0, 0.0]\n"
            "rotation_center = [24.0, 24.0, 24.0]\n"
            "rotation_axis = [0.0, 0.0, 1.0]\n"
            "angular_velocity = [0.0, 0.0, 0.006]\n"
            "ramp_duration = 6.0\n\n"
            "[nesting]\n"
            "enabled = true\n"
            "[[nesting.boxes]]\n"
            "name = \"L1_rotor\"\n"
            "min = [8.0, 8.0, 10.0]\n"
            "max = [40.0, 40.0, 38.0]\n"
            "rotating_frame = true\n"
            "rotation_center = [24.0, 24.0, 24.0]\n"
            "rotation_axis = [0.0, 0.0, 1.0]\n"
            "angular_velocity = [0.0, 0.0, 0.006]\n"
            "ramp_duration = 6.0\n\n"
            "[acoustics]\n"
            "enabled = true\n"
            "start_step = 2\n"
            "sample_stride = 1\n"
            "reference_pressure = 1.0e-5\n"
            "compute_spectra = true\n\n"
            "[acoustics.near_field]\n"
            "enabled = true\n"
            "field_enabled = false\n\n"
            "[[acoustics.microphones]]\n"
            "name = \"lab_in_lrf_mic\"\n"
            "kind = \"point\"\n"
            "position = [31.0, 24.0, 24.0]\n"
            "co_rotating = false\n\n"
            "[[acoustics.microphones]]\n"
            "name = \"blade_corot_mic\"\n"
            "kind = \"point\"\n"
            "position = [31.0, 24.0, 24.0]\n"
            "co_rotating = true\n\n"
            + fwh_block +
            "[[acoustics.fwh.observers]]\n"
            "name = \"far_obs\"\n"
            "kind = \"circle\"\n"
            "center = [24.0, 24.0, 24.0]\n"
            "radius = 90.0\n"
            "count = 6\n\n"
            "[output]\n"
            "directory = \"" + out_dir.generic_string() + "\"\n"
            "vtk = false\n";

        CoolLBMDeck deck;
        std::string err;
        if (!parse_coollbm_deck_text(toml, {}, deck, err)) {
            return fail("Sliding-LRF acoustics deck parse failed (" + tag + "): " + err);
        }
        RunSummary summary;
        if (!run_coollbm_case(deck, summary)) {
            return fail("Sliding-LRF acoustics run_coollbm_case failed (" + tag + "): " + summary.error);
        }
        if (summary.acoustics_samples == 0u || summary.acoustics_fwh_panels == 0u ||
            !std::isfinite(summary.acoustics_max_mic_oaspl_db) ||
            !std::isfinite(summary.acoustics_max_fwh_oaspl_db)) {
            return fail("Sliding-LRF acoustics (" + tag + ") recorded invalid summary");
        }
        const std::filesystem::path ac_dir = out_dir / "acoustics";
        if (!std::filesystem::exists(ac_dir / ("lrf_acoustics_" + tag + "_mic_lab_in_lrf_mic.csv")) ||
            !std::filesystem::exists(ac_dir / ("lrf_acoustics_" + tag + "_mic_blade_corot_mic.csv")) ||
            !std::filesystem::exists(ac_dir / ("lrf_acoustics_" + tag + "_fwh_far_obs.csv"))) {
            return fail("Sliding-LRF acoustics (" + tag + ") missing expected CSV artifacts");
        }
        std::cout << "[INFO] " << (multi_gpu ? "Multi-GPU" : "Single-GPU")
                  << " Sliding-Mesh LRF + Acoustics (" << tag << "): samples=" << summary.acoustics_samples
                  << ", fwh_panels=" << summary.acoustics_fwh_panels
                  << ", max_mic_oaspl=" << summary.acoustics_max_mic_oaspl_db
                  << " dB, max_fwh_oaspl=" << summary.acoustics_max_fwh_oaspl_db << " dB.\n";
        return 0;
    };

    if (int rc = run_lrf_case(false, "outer_static_fwh"); rc != 0) return rc;
    if (int rc = run_lrf_case(true, "inner_corot_fwh"); rc != 0) return rc;
    return 0;
}

} // namespace

int query_cuda_device_count() {
    if (cuInit(0u) != CUDA_SUCCESS) return 0;
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count < 0) return 0;
    return count;
}

int main(int argc, char** argv) {
    bool multi_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--multi-gpu") multi_gpu = true;
    }

    const int dev_count = query_cuda_device_count();
    if (dev_count < 1 || (multi_gpu && dev_count < 2)) {
        std::cout << "[SKIP] Required GPU count not available (found " << dev_count << ")\n";
        return 77;
    }

    if (int rc = run_pulse_fwh_equivalence_test(multi_gpu); rc != 0) return rc;
    if (int rc = run_convective_fwh_test(multi_gpu); rc != 0) return rc;
    if (int rc = run_overhead_benchmark(multi_gpu); rc != 0) return rc;
    if (int rc = run_compressible_kbc_and_runner_test(multi_gpu); rc != 0) return rc;
    if (int rc = run_rotating_fwh_pulse_equivalence(multi_gpu); rc != 0) return rc;
    if (int rc = run_rotating_rotor_blade_fwh_test(multi_gpu); rc != 0) return rc;
    if (int rc = run_sliding_lrf_acoustics_coupling_test(multi_gpu); rc != 0) return rc;

    std::cout << "[PASS] CoolLBM." << (multi_gpu ? "AcousticsMultiGPU" : "AcousticsGPU")
              << " all static, convective, rotating-machinery, Sliding-Mesh LRF, compressible KBC, and <20% performance checks passed!\n";
    return 0;
}
