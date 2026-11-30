// GPU and host verification suite for runtime-selectable SRT, TRT, and MRT
// collision operators (D3Q19 and D3Q27, Guo body forcing, Smagorinsky SGS,
// SelectionLock contract, deck round-trip, Navier-Stokes viscosity accuracy,
// and bandwidth-bound MLUPS throughput).

#include "generic/deck.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct TestState {
    int failures = 0;
    void expect(const bool cond, const std::string& msg) {
        if (cond) return;
        std::cerr << "FAIL: " << msg << "\n";
        ++failures;
    }
    void expect_close(const double actual, const double expected, const double tol, const std::string& msg) {
        if (std::isfinite(actual) && std::fabs(actual - expected) <= tol) return;
        std::cerr << "FAIL: " << msg << " (actual=" << actual << ", expected=" << expected
                  << ", tol=" << tol << ")\n";
        ++failures;
    }
};

struct FieldSnapshot {
    std::vector<float> rho;
    std::vector<float> ux;
    std::vector<float> uy;
    std::vector<float> uz;
};

FieldSnapshot run_equivalence_case(const Momentum_Lattice lattice,
                                   const Collision_Operator op,
                                   const float nu,
                                   const MRT_Relaxation_Rates& mrt_rates,
                                   const float trt_lambda) {
    set_momentum_lattice(lattice);
    set_ddf_storage(DDF_Storage::FP32);
    set_thermal_lattice_enabled(false);
    set_collision_operator(op);
    set_trt_magic_parameter(trt_lambda);
    set_mrt_relaxation_rates(mrt_rates);
    Subgrid_Configuration sgs;
    sgs.enabled = false;
    set_subgrid_configuration(sgs);
    Wall_Model_Configuration wm;
    wm.enabled = false;
    set_wall_model_configuration(wm);

    const uint Nx = 16u, Ny = 16u, Nz = 16u;
    const float fx = 3.5e-5f, fy = -2.2e-5f, fz = 1.7e-5f;
    coollbm::solver::Solver solver(
        Nx, Ny, Nz, 1u, 1u, 1u,
        coollbm::solver::CaseCoefficients().viscosity(nu).volume_force(fx, fy, fz));
    const ulong ncells = solver.grid().cells();
    for (uint z = 0u; z < Nz; ++z) {
        for (uint y = 0u; y < Ny; ++y) {
            for (uint x = 0u; x < Nx; ++x) {
                const ulong n = (ulong)x + ((ulong)y + (ulong)z * (ulong)Ny) * (ulong)Nx;
                const double px = 2.0 * kPi * (double)x / (double)Nx;
                const double py = 2.0 * kPi * (double)y / (double)Ny;
                const double pz = 2.0 * kPi * (double)z / (double)Nz;
                solver.density()[n] = 1.0f + 0.004f * (float)(std::sin(px) * std::cos(py) + 0.5 * std::sin(pz));
                solver.velocity().x[n] = 0.03f * (float)(std::sin(py) * std::cos(pz) + 0.4 * std::cos(px));
                solver.velocity().y[n] = 0.025f * (float)(std::sin(pz) * std::cos(px) - 0.3 * std::sin(py));
                solver.velocity().z[n] = -0.02f * (float)(std::sin(px) * std::cos(py) + 0.35 * std::cos(pz));
                solver.flags()[n] = 0u;
            }
        }
    }
    solver.initialize();
    solver.run(24u);
    solver.density().download();
    solver.velocity().download();

    FieldSnapshot snap;
    snap.rho.resize((std::size_t)ncells);
    snap.ux.resize((std::size_t)ncells);
    snap.uy.resize((std::size_t)ncells);
    snap.uz.resize((std::size_t)ncells);
    for (ulong n = 0ull; n < ncells; ++n) {
        snap.rho[(std::size_t)n] = solver.density()[n];
        snap.ux[(std::size_t)n] = solver.velocity().x[n];
        snap.uy[(std::size_t)n] = solver.velocity().y[n];
        snap.uz[(std::size_t)n] = solver.velocity().z[n];
    }
    return snap;
}

double max_diff(const FieldSnapshot& a, const FieldSnapshot& b) {
    double m = 0.0;
    for (std::size_t i = 0u; i < a.rho.size(); ++i) {
        m = std::max(m, std::fabs((double)a.rho[i] - (double)b.rho[i]));
        m = std::max(m, std::fabs((double)a.ux[i] - (double)b.ux[i]));
        m = std::max(m, std::fabs((double)a.uy[i] - (double)b.uy[i]));
        m = std::max(m, std::fabs((double)a.uz[i] - (double)b.uz[i]));
    }
    return m;
}

void test_runtime_api_and_deck(TestState& test) {
    set_collision_operator(Collision_Operator::SRT);
    test.expect(get_collision_operator() == Collision_Operator::SRT, "SRT selection retained");
    test.expect(std::string(get_collision_operator_name()) == "SRT", "SRT name");
    test.expect(set_collision_operator(Collision_Operator::TRT), "switch to TRT");
    test.expect(std::string(get_collision_operator_name()) == "TRT", "TRT name");
    test.expect(set_collision_operator(Collision_Operator::MRT), "switch to MRT");
    test.expect(std::string(get_collision_operator_name()) == "MRT", "MRT name");
    test.expect(!set_collision_operator(static_cast<Collision_Operator>(99u)), "reject invalid enum");
    test.expect(get_collision_operator() == Collision_Operator::MRT, "state unchanged on invalid enum");

    test.expect(!set_trt_magic_parameter(0.0f) && !set_trt_magic_parameter(-0.25f), "reject non-positive trt_magic");
    test.expect(set_trt_magic_parameter(0.25f) && std::fabs(get_trt_magic_parameter() - 0.25f) < 1e-7f, "set trt_magic=0.25");
    set_trt_magic_parameter(trt_magic_parameter);

    MRT_Relaxation_Rates bad{};
    bad.s_e = 2.0f;
    test.expect(!set_mrt_relaxation_rates(bad), "reject MRT rate >= 2");
    bad.s_e = 0.0f;
    test.expect(!set_mrt_relaxation_rates(bad), "reject MRT rate <= 0");
    MRT_Relaxation_Rates def{};
    test.expect(set_mrt_relaxation_rates(def), "restore default MRT rates");

    // Verify deck TOML parsing and round-trip formatting for SRT / TRT / MRT.
    const std::string deck_toml = R"(
[case]
name = "collision_test"
[units]
mode = "lattice"
[domain]
resolution = [16, 16, 16]
[lattice]
velocity_set = "D3Q27"
collision = "MRT"
mrt_s_e = 1.25
mrt_s_q = 1.35
ddf_storage = "FP16C"
[time]
steps = 10
[physics]
kinematic_viscosity = 0.05
)";
    coollbm::generic::CoolLBMDeck deck;
    std::string err;
    test.expect(coollbm::generic::parse_coollbm_deck_text(deck_toml, {}, deck, err),
                "parse MRT deck: " + err);
    test.expect(deck.collision == Collision_Operator::MRT, "deck parsed MRT");
    test.expect_close(deck.mrt_rates.s_e, 1.25, 1e-6, "deck parsed mrt_s_e");
    test.expect_close(deck.mrt_rates.s_q, 1.35, 1e-6, "deck parsed mrt_s_q");
    const std::string formatted = coollbm::generic::format_coollbm_deck_toml(deck);
    coollbm::generic::CoolLBMDeck reparsed;
    test.expect(coollbm::generic::parse_coollbm_deck_text(formatted, {}, reparsed, err),
                "reparse formatted MRT deck: " + err);
    test.expect(reparsed.collision == Collision_Operator::MRT, "round-trip MRT collision");
    test.expect_close(reparsed.mrt_rates.s_e, 1.25, 1e-6, "round-trip mrt_s_e");
    test.expect_close(reparsed.mrt_rates.s_q, 1.35, 1e-6, "round-trip mrt_s_q");

    // Verify SelectionLock rejects collision change while a Solver exists.
    set_momentum_lattice(Momentum_Lattice::Q19);
    set_ddf_storage(DDF_Storage::FP32);
    set_thermal_lattice_enabled(false);
    set_collision_operator(Collision_Operator::SRT);
    {
        coollbm::solver::Solver lock_solver(
            8u, 8u, 8u, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(0.1f));
        test.expect(!set_collision_operator(Collision_Operator::MRT),
                    "SelectionLock blocks collision change while solver is alive");
        test.expect(lock_solver.features().collision == Collision_Operator::SRT,
                    "FeatureSet captured SRT");
    }
    test.expect(set_collision_operator(Collision_Operator::MRT),
                "collision unlocks after solver destruction");
}

void test_algebraic_equivalences(TestState& test) {
    const float nu = 0.08f;
    const float tau = 3.0f * nu + 0.5f;
    const float wp = 1.0f / tau;
    const float lambda = 3.0f / 16.0f;
    const float wm = 1.0f / (lambda / (tau - 0.5f) + 0.5f);

    // Central-Moment MRT uses higher-order Galilean-invariant central-moment
    // equilibria (O(Ma^3) improvement over 2nd-order BGK), so at u ~ 0.03
    // CM-MRT(all=w) agrees with SRT/TRT to O(Ma^3) (~1e-5).
    for (const Momentum_Lattice lat : {Momentum_Lattice::Q19, Momentum_Lattice::Q27}) {
        const std::string lname = (lat == Momentum_Lattice::Q27) ? "D3Q27" : "D3Q19";

        MRT_Relaxation_Rates all_w{wp, wp, wp, wp, wp};
        const FieldSnapshot srt = run_equivalence_case(lat, Collision_Operator::SRT, nu, all_w, lambda);
        const FieldSnapshot mrt_as_srt = run_equivalence_case(lat, Collision_Operator::MRT, nu, all_w, lambda);
        const double diff_srt = max_diff(srt, mrt_as_srt);
        std::cout << "[CONSISTENCY] " << lname << " CM-MRT(all=w) vs SRT max_diff = " << diff_srt << "\n";
        test.expect(diff_srt < 5.0e-5, lname + " CM-MRT(all=w) agrees with SRT within O(Ma^3)");

        MRT_Relaxation_Rates trt_rates{wp, wp, wm, wp, wm};
        const FieldSnapshot trt = run_equivalence_case(lat, Collision_Operator::TRT, nu, trt_rates, lambda);
        const FieldSnapshot mrt_as_trt = run_equivalence_case(lat, Collision_Operator::MRT, nu, trt_rates, lambda);
        const double diff_trt = max_diff(trt, mrt_as_trt);
        std::cout << "[CONSISTENCY] " << lname << " CM-MRT(even=wp,odd=wm) vs TRT max_diff = " << diff_trt << "\n";
        test.expect(diff_trt < 1.5e-4, lname + " CM-MRT(even=wp,odd=wm) agrees with TRT within O(Ma^3)");
    }
}

void test_high_re_fp16c_stability(TestState& test) {
    const uint N = 32u;
    const float u0 = 0.08f, nu = 1.5e-6f;
    for (const Momentum_Lattice lat : {Momentum_Lattice::Q19, Momentum_Lattice::Q27}) {
        set_momentum_lattice(lat);
        set_ddf_storage(DDF_Storage::FP16C);
        set_thermal_lattice_enabled(false);
        set_collision_operator(Collision_Operator::MRT);
        set_mrt_relaxation_rates(MRT_Relaxation_Rates{});
        Subgrid_Configuration sgs;
        sgs.enabled = true;
        set_subgrid_configuration(sgs);
        Wall_Model_Configuration wm;
        wm.enabled = false;
        set_wall_model_configuration(wm);

        coollbm::solver::Solver solver(N, N, N, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
        for (uint z = 0u; z < N; ++z)
        for (uint y = 0u; y < N; ++y)
        for (uint x = 0u; x < N; ++x) {
            const ulong n = (ulong)x + ((ulong)y + (ulong)z * N) * N;
            const double p = 2.0 * kPi * (double)x / N;
            const double q = 2.0 * kPi * (double)y / N;
            const double w = 2.0 * kPi * (double)z / N;
            solver.density()[n] = 1.0f + 1.0e-4f * (float)(std::sin(3.0 * p) * std::cos(5.0 * q) * std::sin(7.0 * w));
            solver.velocity().x[n] = u0 + 1.0e-4f * (float)std::cos(5.0 * p + 3.0 * q);
            solver.velocity().y[n] = 1.0e-4f * (float)std::sin(7.0 * q + 5.0 * w);
            solver.velocity().z[n] = 1.0e-4f * (float)std::cos(3.0 * w + 7.0 * p);
            solver.flags()[n] = 0u;
        }
        solver.initialize();
        solver.run(1500u);
        solver.velocity().download();
        double sum2 = 0.0;
        const ulong ncells = solver.grid().cells();
        for (ulong n = 0ull; n < ncells; ++n) {
            const double dx = (double)solver.velocity().x[n] - u0;
            const double dy = (double)solver.velocity().y[n];
            const double dz = (double)solver.velocity().z[n];
            sum2 += dx * dx + dy * dy + dz * dz;
        }
        const double rms = std::sqrt(sum2 / (double)ncells);
        const std::string tag = std::string(get_momentum_lattice_name()) + " CM-MRT FP16C";
        std::cout << "[STABILITY] " << tag << " nu=1.5e-6 u=0.08 t=1500 rms_du=" << rms << "\n";
        test.expect(std::isfinite(rms) && rms < 5.0e-5, tag + " stays linearly stable and damps below 5e-5");
    }

    // Wall-bounded duct short-wave stability regression: verifies default CM-MRT
    // suppresses the lambda ~ 2.6 dx boundary wave at both wall-modelled bottom
    // and top faces for D3Q19 and D3Q27 under FP16C at nu = 1.5e-6, u = 0.08.
    const uint nx = 128u, ny = 16u, nz = 32u;
    for (const Momentum_Lattice lat : {Momentum_Lattice::Q19, Momentum_Lattice::Q27}) {
        set_momentum_lattice(lat);
        set_ddf_storage(DDF_Storage::FP16C);
        set_thermal_lattice_enabled(false);
        set_collision_operator(Collision_Operator::MRT);
        set_mrt_relaxation_rates(MRT_Relaxation_Rates{});
        Subgrid_Configuration sgs;
        sgs.enabled = true;
        set_subgrid_configuration(sgs);
        Wall_Model_Configuration wm;
        wm.enabled = true;
        set_wall_model_configuration(wm);

        coollbm::solver::Solver solver(nx, ny, nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
        for (uint z = 0u; z < nz; ++z)
        for (uint y = 0u; y < ny; ++y)
        for (uint x = 0u; x < nx; ++x) {
            const ulong n = (ulong)x + ((ulong)y + (ulong)z * ny) * nx;
            solver.density()[n] = 1.0f;
            solver.velocity().x[n] = u0;
            solver.velocity().y[n] = 0.0f;
            solver.velocity().z[n] = (x == 20u && z > 0u && z + 1u < nz) ? (1.0e-4f * std::sin(0.5f * (float)z)) : 0.0f;
            uchar fl = 0u;
            if (x == 0u || x + 1u == nx || z + 1u == nz) fl = CELL_EQUILIBRIUM;
            else if (z == 0u) fl = CELL_SOLID;
            solver.flags()[n] = fl;
        }
        solver.initialize();
        solver.run(1500u);
        solver.velocity().download();
        auto line_rms = [&](uint z_idx) {
            double mean = 0.0, s2 = 0.0;
            int cnt = 0;
            const uint y = ny / 2u;
            for (uint x = 30u; x < nx - 20u; ++x) {
                mean += solver.velocity().z[(ulong)x + ((ulong)y + (ulong)z_idx * ny) * nx];
                ++cnt;
            }
            mean /= cnt;
            for (uint x = 30u; x < nx - 20u; ++x) {
                const double d = solver.velocity().z[(ulong)x + ((ulong)y + (ulong)z_idx * ny) * nx] - mean;
                s2 += d * d;
            }
            return std::sqrt(s2 / cnt) / (double)u0;
        };
        const double bot_rms = line_rms(1u);
        const double top_rms = line_rms(nz - 2u);
        const std::string tag = std::string(get_momentum_lattice_name()) + " CM-MRT boundary-wave";
        std::cout << "[BOUNDARY-STAB] " << tag << " bot1=" << bot_rms << " top=" << top_rms << "\n";
        test.expect(std::isfinite(bot_rms) && bot_rms < 1.5e-3, tag + " bottom wall oscillation < 1.5e-3");
        test.expect(std::isfinite(top_rms) && top_rms < 1.5e-3, tag + " top boundary oscillation < 1.5e-3");
    }
}

void test_shear_wave_viscosity(TestState& test) {
    const float nu = 0.05f;
    const uint Nx = 8u, Ny = 32u, Nz = 8u;
    const double k = 2.0 * kPi / (double)Ny;
    const double u0 = 0.02;
    const uint t1 = 20u, t2 = 120u;

    for (const Momentum_Lattice lat : {Momentum_Lattice::Q19, Momentum_Lattice::Q27}) {
        for (const Collision_Operator op : {Collision_Operator::SRT, Collision_Operator::TRT, Collision_Operator::MRT}) {
            set_momentum_lattice(lat);
            set_ddf_storage(DDF_Storage::FP32);
            set_thermal_lattice_enabled(false);
            set_collision_operator(op);
            set_trt_magic_parameter(trt_magic_parameter);
            set_mrt_relaxation_rates(MRT_Relaxation_Rates{});
            Subgrid_Configuration sgs;
            sgs.enabled = false;
            set_subgrid_configuration(sgs);
            Wall_Model_Configuration wm;
            wm.enabled = false;
            set_wall_model_configuration(wm);

            coollbm::solver::Solver solver(
                Nx, Ny, Nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
            for (uint z = 0u; z < Nz; ++z) {
                for (uint y = 0u; y < Ny; ++y) {
                    const float ux = (float)(u0 * std::sin(k * ((double)y + 0.5)));
                    for (uint x = 0u; x < Nx; ++x) {
                        const ulong n = (ulong)x + ((ulong)y + (ulong)z * (ulong)Ny) * (ulong)Nx;
                        solver.density()[n] = 1.0f;
                        solver.velocity().x[n] = ux;
                        solver.velocity().y[n] = 0.0f;
                        solver.velocity().z[n] = 0.0f;
                        solver.flags()[n] = 0u;
                    }
                }
            }
            auto measure_mode = [&]() -> double {
                solver.velocity().download();
                double s = 0.0;
                for (uint y = 0u; y < Ny; ++y) {
                    const ulong n = 0ull + ((ulong)y + 0ull * (ulong)Ny) * (ulong)Nx;
                    s += (double)solver.velocity().x[n] * std::sin(k * ((double)y + 0.5));
                }
                return 2.0 * s / (double)Ny;
            };

            solver.initialize();
            solver.run(t1);
            const double a1 = measure_mode();
            solver.run(t2 - t1);
            const double a2 = measure_mode();
            const double nu_meas = -std::log(a2 / a1) / (k * k * (double)(t2 - t1));
            const double rel_err = std::fabs(nu_meas - (double)nu) / (double)nu;
            const std::string tag = std::string(get_momentum_lattice_name()) + " " + get_collision_operator_name();
            std::cout << "[VISCOSITY] " << tag << " nu_meas=" << std::setprecision(6) << nu_meas
                      << " exact=" << nu << " rel_err=" << (rel_err * 100.0) << "%\n";
            test.expect(rel_err < 0.015, tag + " shear-wave kinematic viscosity matches exact nu within 1.5%");
        }
    }
}

void test_poiseuille_guo_forcing(TestState& test) {
    const float nu = 0.06f;
    const uint Nx = 8u, Ny = 8u, Nz = 26u; // z=0 and z=25 are solid walls -> H = 24 fluid cells
    const double H = (double)(Nz - 2u);
    const double u_center_target = 0.04;
    const float gx = (float)(8.0 * (double)nu * u_center_target / (H * H));

    for (const Momentum_Lattice lat : {Momentum_Lattice::Q19, Momentum_Lattice::Q27}) {
        for (const Collision_Operator op : {Collision_Operator::SRT, Collision_Operator::TRT, Collision_Operator::MRT}) {
            set_momentum_lattice(lat);
            set_ddf_storage(DDF_Storage::FP32);
            set_thermal_lattice_enabled(false);
            set_collision_operator(op);
            set_trt_magic_parameter(trt_magic_parameter);
            set_mrt_relaxation_rates(MRT_Relaxation_Rates{});
            Subgrid_Configuration sgs;
            sgs.enabled = false;
            set_subgrid_configuration(sgs);
            Wall_Model_Configuration wm;
            wm.enabled = false;
            set_wall_model_configuration(wm);

            coollbm::solver::Solver solver(
                Nx, Ny, Nz, 1u, 1u, 1u,
                coollbm::solver::CaseCoefficients().viscosity(nu).volume_force(gx, 0.0f, 0.0f));
            for (uint z = 0u; z < Nz; ++z) {
                const uchar fl = (z == 0u || z + 1u == Nz) ? CELL_SOLID : (uchar)0u;
                for (uint y = 0u; y < Ny; ++y) {
                    for (uint x = 0u; x < Nx; ++x) {
                        const ulong n = (ulong)x + ((ulong)y + (ulong)z * (ulong)Ny) * (ulong)Nx;
                        solver.density()[n] = 1.0f;
                        solver.velocity().x[n] = 0.0f;
                        solver.velocity().y[n] = 0.0f;
                        solver.velocity().z[n] = 0.0f;
                        solver.flags()[n] = fl;
                    }
                }
            }
            solver.initialize();
            solver.run(8500u);
            solver.velocity().download();

            double err2 = 0.0, ref2 = 0.0;
            for (uint z = 1u; z + 1u < Nz; ++z) {
                const double zw = (double)z - 0.5; // halfway bounce-back places wall at z=0.5
                const double u_exact = (double)gx / (2.0 * (double)nu) * zw * (H - zw);
                const ulong n = 0ull + (0ull + (ulong)z * (ulong)Ny) * (ulong)Nx;
                const double u_num = (double)solver.velocity().x[n];
                err2 += (u_num - u_exact) * (u_num - u_exact);
                ref2 += u_exact * u_exact;
            }
            const double l2_rel = std::sqrt(err2 / ref2);
            const std::string tag = std::string(get_momentum_lattice_name()) + " " + get_collision_operator_name();
            std::cout << "[POISEUILLE] " << tag << " L2_rel_err=" << (l2_rel * 100.0) << "%\n";
            test.expect(l2_rel < 0.015, tag + " Poiseuille Guo forcing L2 error < 1.5%");
        }
    }
}

void benchmark_mlups(TestState& test) {
    const uint Nx = 192u, Ny = 128u, Nz = 128u;
    const uint warmup = 20u, timed = 120u;
    const double cells = (double)Nx * (double)Ny * (double)Nz;

    std::cout << "\n=== GPU THROUGHPUT BENCHMARK (" << Nx << "x" << Ny << "x" << Nz
              << ", FP16C, SGS=on, " << timed << " steps) ===\n";
    for (const Momentum_Lattice lat : {Momentum_Lattice::Q19, Momentum_Lattice::Q27}) {
        double srt_mlups = 0.0;
        for (const Collision_Operator op : {Collision_Operator::SRT, Collision_Operator::TRT, Collision_Operator::MRT}) {
            set_momentum_lattice(lat);
            set_ddf_storage(DDF_Storage::FP16C);
            set_thermal_lattice_enabled(false);
            set_collision_operator(op);
            set_trt_magic_parameter(trt_magic_parameter);
            set_mrt_relaxation_rates(MRT_Relaxation_Rates{});
            Subgrid_Configuration sgs;
            sgs.enabled = true;
            set_subgrid_configuration(sgs);
            Wall_Model_Configuration wm;
            wm.enabled = false;
            set_wall_model_configuration(wm);

            coollbm::solver::Solver solver(
                Nx, Ny, Nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(1.0e-5f));
            for (ulong n = 0ull; n < solver.grid().cells(); ++n) {
                solver.density()[n] = 1.0f;
                solver.velocity().x[n] = 0.05f;
                solver.velocity().y[n] = 0.0f;
                solver.velocity().z[n] = 0.0f;
                solver.flags()[n] = 0u;
            }
            solver.initialize();
            solver.run(warmup);
            solver.synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            solver.run(timed);
            solver.synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double mlups = (cells * (double)timed) / (sec * 1.0e6);
            if (op == Collision_Operator::SRT) srt_mlups = mlups;
            const double ratio = (srt_mlups > 0.0) ? (mlups / srt_mlups * 100.0) : 100.0;
            std::cout << "[BENCH] " << get_momentum_lattice_name() << " " << get_collision_operator_name()
                      << " : " << std::fixed << std::setprecision(1) << mlups << " MLUPS ("
                      << std::setprecision(1) << ratio << "% of SRT)\n";
            test.expect(mlups > 100.0, std::string(get_momentum_lattice_name()) + " " + get_collision_operator_name() + " valid throughput");
        }
    }
}

} // namespace

int main() {
    TestState test;
    test_runtime_api_and_deck(test);
    test_algebraic_equivalences(test);
    test_shear_wave_viscosity(test);
    test_poiseuille_guo_forcing(test);
    test_high_re_fp16c_stability(test);
    benchmark_mlups(test);

    if (test.failures == 0) {
        std::cout << "\nALL COLLISION OPERATOR TESTS PASSED.\n";
        return 0;
    }
    std::cerr << "\nFAILED " << test.failures << " CHECK(S).\n";
    return 1;
}
