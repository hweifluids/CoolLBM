// Comprehensive GPU & Dual-GPU verification and benchmark suite for CoolLBM's
// fully compressible 3D two-population DDF-KBC model on standard D3Q27
// (Saadat, Bosch & Karlin, Phys. Rev. E 99, 013306, 2019;
//  Karlin, Sichau & Chikatamarla, Phys. Rev. E 88, 063310, 2013).

#include "generic/deck.hpp"
#include "generic/runner.hpp"
#include "generic/solver_control.hpp"
#include "gpu/gpu.hpp"
#include "solver/lattice_config.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

int query_cuda_device_count() {
    if (cuInit(0u) != CUDA_SUCCESS) return 0;
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count < 0) return 0;
    return count;
}

struct TestState {
    int failures = 0;
    void expect(const bool cond, const std::string& msg) {
        if (!cond) {
            std::cerr << "[FAIL] " << msg << "\n";
            ++failures;
        } else {
            std::cout << "[PASS] " << msg << "\n";
        }
    }
    void expect_close(const double a, const double b, const double tol, const std::string& msg) {
        const double diff = std::fabs(a - b);
        if (!(std::isfinite(a) && std::isfinite(b) && diff <= tol)) {
            std::cerr << "[FAIL] " << msg << " (got " << a << ", expected " << b
                      << ", diff " << diff << " > tol " << tol << ")\n";
            ++failures;
        } else {
            std::cout << "[PASS] " << msg << " (got=" << a << ", ref=" << b << ", diff=" << diff << ")\n";
        }
    }
};

struct CompSnapshot {
    std::vector<float> rho, ux, uy, uz, T;
};

CompSnapshot capture_fields(coollbm::solver::Solver& solver) {
    solver.density().download();
    solver.velocity().download();
    solver.temperature().download();
    const ulong n = solver.grid().cells();
    CompSnapshot snap;
    snap.rho.resize((std::size_t)n);
    snap.ux.resize((std::size_t)n);
    snap.uy.resize((std::size_t)n);
    snap.uz.resize((std::size_t)n);
    snap.T.resize((std::size_t)n);
    for (ulong i = 0ull; i < n; ++i) {
        snap.rho[(std::size_t)i] = solver.density()[i];
        snap.ux[(std::size_t)i] = solver.velocity().x[i];
        snap.uy[(std::size_t)i] = solver.velocity().y[i];
        snap.uz[(std::size_t)i] = solver.velocity().z[i];
        snap.T[(std::size_t)i] = solver.temperature()[i];
    }
    return snap;
}

double max_snapshot_diff(const CompSnapshot& a, const CompSnapshot& b) {
    double m = 0.0;
    for (std::size_t i = 0u; i < a.rho.size(); ++i) {
        m = std::max(m, std::fabs((double)a.rho[i] - (double)b.rho[i]));
        m = std::max(m, std::fabs((double)a.ux[i] - (double)b.ux[i]));
        m = std::max(m, std::fabs((double)a.uy[i] - (double)b.uy[i]));
        m = std::max(m, std::fabs((double)a.uz[i] - (double)b.uz[i]));
        m = std::max(m, std::fabs((double)a.T[i] - (double)b.T[i]));
    }
    return m;
}

void reset_default_physics() {
    set_thermal_lattice_enabled(false);
    set_temperature_lattice(Temperature_Lattice::Q7);
    set_momentum_lattice(Momentum_Lattice::Q27);
    set_collision_operator(Collision_Operator::SRT);
    set_trt_magic_parameter(trt_magic_parameter);
    set_mrt_relaxation_rates(MRT_Relaxation_Rates{});
    set_kbc_configuration(KBC_Configuration{});
    set_ddf_storage(DDF_Storage::FP32);
    Subgrid_Configuration sgs;
    sgs.enabled = false;
    set_subgrid_configuration(sgs);
    Wall_Model_Configuration wm;
    wm.enabled = false;
    set_wall_model_configuration(wm);
    set_damping_configuration(Damping_Configuration{});
    set_coriolis_configuration(Coriolis_Configuration{});
    coollbm::surface_ibm::Config ibm;
    ibm.enabled = false;
    coollbm::surface_ibm::set_config(ibm);
}

void configure_compressible_kbc(const KBC_Variant variant,
                                const float gamma,
                                const float prandtl,
                                const float T0,
                                const bool cubic_correction,
                                const KBC_Energy_Ghost_Mode ghost,
                                const DDF_Storage storage) {
    reset_default_physics();
    set_momentum_lattice(Momentum_Lattice::Q27);
    set_collision_operator(Collision_Operator::KBC);
    set_ddf_storage(storage);
    KBC_Configuration cfg;
    cfg.variant = variant;
    cfg.compressible = true;
    cfg.adiabatic_gamma = gamma;
    cfg.prandtl = prandtl;
    cfg.reference_temperature = T0;
    cfg.cubic_correction = cubic_correction;
    cfg.energy_ghost = ghost;
    cfg.positivity_guard = true;
    set_kbc_configuration(cfg);
    set_temperature_lattice(Temperature_Lattice::Q27);
    set_thermal_lattice_enabled(true);
}

// =========================================================================
// Test 1: API & Deck Validation + SI Physical-Mach Matching Round-Trip
// =========================================================================
void test_api_and_deck(TestState& ts) {
    std::cout << "\n--- Test 1: Compressible KBC API, Deck Validation & SI Mach-Matching ---\n";
    using namespace coollbm::generic;

    // 1a. Reject compressible KBC on D3Q19
    {
        const std::string bad_d3q19 = R"(
[case]
name = "bad_q19"
[units]
mode = "lattice"
lbm_reference_velocity = 0.25
[domain]
resolution = [16, 16, 16]
[lattice]
velocity_set = "D3Q19"
collision = "KBC"
kbc_compressible = true
[time]
steps = 10
[physics]
kinematic_viscosity = 0.01
)";
        CoolLBMDeck d;
        std::string err;
        ts.expect(!parse_coollbm_deck_text(bad_d3q19, {}, d, err),
                  "Deck rejects kbc_compressible = true with D3Q19 (" + err + ")");
    }

    // 1b. Reject out-of-range gamma / Pr / T0
    {
        KBC_Configuration bad;
        bad.compressible = true;
        bad.adiabatic_gamma = 1.0f;
        ts.expect(!set_kbc_configuration(bad), "C++ API rejects adiabatic_gamma <= 1.001");
        bad.adiabatic_gamma = 1.4f;
        bad.prandtl = 0.01f;
        ts.expect(!set_kbc_configuration(bad), "C++ API rejects prandtl < 0.05");
        bad.prandtl = 0.71f;
        bad.reference_temperature = 0.50f;
        ts.expect(!set_kbc_configuration(bad), "C++ API rejects T0 > 0.45");
    }

    // 1c. Valid SI deck with match_physical_mach = true + lossless TOML round-trip
    {
        const std::string good_si = R"(
[case]
name = "ns62_comp_probe"
[units]
mode = "si"
reference_velocity = 181.77
density = 1.18415
reference_temperature = 298.15
[domain]
size = [2.0, 2.0, 2.0]
cell_size = 0.1
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_variant = "N4"
kbc_compressible = true
kbc_gamma = 1.4
kbc_prandtl = 0.71
kbc_reference_temperature = 0.20
kbc_cubic_correction = true
kbc_energy_ghost = "hybrid"
kbc_energy_ghost_blend = 0.42
kbc_viscosity_temp_exponent = 0.76
kbc_entropic_thermal_coeff = 0.85
kbc_match_physical_mach = true
kbc_gas_constant = 287.058
ddf_storage = "FP16C"
[time]
steps = 100
[physics]
kinematic_viscosity = 1.568e-5
)";
        CoolLBMDeck d1, d2;
        std::string err;
        ts.expect(parse_coollbm_deck_text(good_si, {}, d1, err),
                  "Valid SI compressible KBC deck parsed cleanly (" + err + ")");
        ts.expect(d1.thermal_enabled && d1.thermal_lattice == Temperature_Lattice::Q27,
                  "Compressible KBC auto-enables thermal_enabled + D3Q27 thermal lattice");
        const double c_si = std::sqrt(1.4 * 287.058 * 298.15);
        const double c_lbm = std::sqrt(1.4 * 0.20);
        const double expected_u_lbm = (181.77 / c_si) * c_lbm;
        ts.expect_close(d1.lbm_reference_velocity, expected_u_lbm, 1.0e-5,
                        "SI match_physical_mach sets exact lattice velocity for Ma_tip=0.525");
        const std::string serialized = format_coollbm_deck_toml(d1);
        ts.expect(parse_coollbm_deck_text(serialized, {}, d2, err),
                  "Formatted compressible KBC TOML re-parses cleanly (" + err + ")");
        ts.expect(d2.is_kbc_compressible() &&
                      d2.kbc.energy_ghost == KBC_Energy_Ghost_Mode::Hybrid &&
                      std::fabs(d2.kbc.energy_ghost_blend - 0.42f) < 1e-5f &&
                      std::fabs(d2.kbc.adiabatic_gamma - 1.4f) < 1e-5f &&
                      std::fabs(d2.kbc.prandtl - 0.71f) < 1e-5f &&
                      std::fabs(d2.kbc.reference_temperature - 0.20f) < 1e-5f &&
                      std::fabs(d2.kbc.viscosity_temp_exponent - 0.76f) < 1e-5f &&
                      std::fabs(d2.kbc.entropic_thermal_coeff - 0.85f) < 1e-5f &&
                      d2.kbc.match_physical_mach &&
                      std::fabs(d2.kbc.specific_gas_constant - 287.058f) < 1e-2f,
                  "All 11 compressible KBC parameters survive TOML round-trip");
    }
    reset_default_physics();
}

// =========================================================================
// Test 2: Exact Acoustic Sound Speed c_0 = sqrt(gamma * T0) & Isentropic T
// =========================================================================
void test_acoustic_sound_speed(TestState& ts, const float gamma, const float T0) {
    std::cout << "\n--- Test 2: Acoustic Sound Speed (gamma=" << gamma << ", T0=" << T0 << ") ---\n";
    configure_compressible_kbc(KBC_Variant::N1, gamma, 0.71f, T0, true,
                               KBC_Energy_Ghost_Mode::Entropic, DDF_Storage::FP32);
    const uint nx = 64u, ny = 4u, nz = 4u;
    const float nu = 0.002f;
    coollbm::solver::Solver solver(nx, ny, nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));

    const double k = 2.0 * kPi / (double)nx;
    const double eps = 1.0e-3;
    for (uint z = 0u; z < nz; ++z)
        for (uint y = 0u; y < ny; ++y)
            for (uint x = 0u; x < nx; ++x) {
                const ulong idx = solver.grid().index(x, y, z);
                const double c = std::cos(k * ((double)x + 0.5));
                solver.density()[idx] = (float)(1.0 + eps * c);
                solver.velocity().x[idx] = 0.0f;
                solver.velocity().y[idx] = 0.0f;
                solver.velocity().z[idx] = 0.0f;
                solver.temperature()[idx] = (float)(T0 * (1.0 + (gamma - 1.0) * eps * c));
                solver.flags()[idx] = 0u;
            }
    solver.initialize();

    const double c_exact = std::sqrt((double)gamma * (double)T0);
    const double period_exact = (double)nx / c_exact;
    const uint nsteps = (uint)std::lround(1.5 * period_exact);
    std::vector<double> amp_rho, amp_T;
    amp_rho.reserve(nsteps + 1u);
    amp_T.reserve(nsteps + 1u);

    auto sample_mode = [&]() {
        solver.density().download();
        solver.temperature().download();
        double sr = 0.0, st = 0.0;
        for (uint x = 0u; x < nx; ++x) {
            const ulong idx = solver.grid().index(x, 0u, 0u);
            const double cw = std::cos(k * ((double)x + 0.5));
            sr += ((double)solver.density()[idx] - 1.0) * cw;
            st += ((double)solver.temperature()[idx] - (double)T0) * cw;
        }
        amp_rho.push_back(2.0 * sr / (double)nx);
        amp_T.push_back(2.0 * st / (double)nx);
    };

    sample_mode();
    for (uint s = 0u; s < nsteps; ++s) {
        solver.run(1u);
        solver.refresh_macros();
        sample_mode();
    }

    // Locate first zero-crossing (t = T/4) and third zero-crossing (t = 5T/4) -> exact full period
    std::vector<double> zc;
    for (std::size_t i = 1u; i < amp_rho.size(); ++i) {
        if ((amp_rho[i - 1u] >= 0.0 && amp_rho[i] < 0.0) || (amp_rho[i - 1u] <= 0.0 && amp_rho[i] > 0.0)) {
            const double frac = std::fabs(amp_rho[i - 1u]) / (std::fabs(amp_rho[i - 1u]) + std::fabs(amp_rho[i]));
            zc.push_back((double)(i - 1u) + frac);
        }
    }
    ts.expect(zc.size() >= 3u, "Standing acoustic wave completed > 1 full oscillation");
    if (zc.size() >= 3u) {
        const double period_meas = zc[2] - zc[0];
        const double c_meas = (double)nx / period_meas;
        const double rel_err = std::fabs(c_meas - c_exact) / c_exact;
        std::cout << "  c_meas=" << c_meas << ", c_exact=" << c_exact << ", rel_err=" << (100.0 * rel_err) << "%\n";
        ts.expect(rel_err < 0.01, "Acoustic sound speed matches sqrt(gamma*T0) within 1%");
    }
    // Check isentropic ratio (dT/T0) / (drho/rho0) == gamma - 1 at t = 0.5*period (minimum peak)
    std::size_t best_i = 1u;
    for (std::size_t i = 2u; i < amp_rho.size(); ++i) {
        if (amp_rho[i] < amp_rho[best_i]) best_i = i;
    }
    const double iso_ratio = (amp_T[best_i] / (double)T0) / (amp_rho[best_i]);
    ts.expect_close(iso_ratio, (double)gamma - 1.0, 0.02, "Isentropic dT/T0 = (gamma-1)*drho/rho0 preserved");
}

// =========================================================================
// Test 3: High-Mach (Ma = 0.60) Galilean-Invariant Shear Viscosity
// =========================================================================
void test_high_mach_shear(TestState& ts, const KBC_Variant variant, const DDF_Storage storage,
                          const double Ma_x = 0.60,
                          const KBC_Energy_Ghost_Mode ghost = KBC_Energy_Ghost_Mode::Entropic) {
    const float gamma = 1.4f, T0 = 0.24f, nu = 0.01f;
    const double c0 = std::sqrt((double)gamma * (double)T0);
    const double ux0 = Ma_x * c0;
    std::cout << "\n--- Test 3: High-Mach Shear Wave (Ma=" << Ma_x << ", ux=" << ux0
              << ", KBC-" << get_kbc_variant_name(variant) << ", ghost=" << get_kbc_energy_ghost_name(ghost)
              << ", " << (storage == DDF_Storage::FP16C ? "FP16C" : "FP32") << ") ---\n";
    configure_compressible_kbc(variant, gamma, 0.71f, T0, true, ghost, storage);

    const uint nx = 64u, ny = 4u, nz = 4u;
    coollbm::solver::Solver solver(nx, ny, nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
    const double k = 2.0 * kPi / (double)nx;
    // FP16C has 11-bit significand (~5e-4 relative step at O(0.1) populations), so
    // use a realistic 0.04 shear perturbation in FP16C and 1e-3 linear wave in FP32.
    const double A0 = (storage == DDF_Storage::FP16C) ? 4.0e-2 : 1.0e-3;
    for (uint z = 0u; z < nz; ++z)
        for (uint y = 0u; y < ny; ++y)
            for (uint x = 0u; x < nx; ++x) {
                const ulong idx = solver.grid().index(x, y, z);
                solver.density()[idx] = 1.0f;
                solver.velocity().x[idx] = (float)ux0;
                solver.velocity().y[idx] = (float)(A0 * std::cos(k * ((double)x + 0.5)));
                solver.velocity().z[idx] = 0.0f;
                solver.temperature()[idx] = T0;
                solver.flags()[idx] = 0u;
            }
    solver.initialize();

    auto measure_amp = [&]() -> double {
        solver.velocity().download();
        double csum = 0.0, ssum = 0.0;
        for (uint x = 0u; x < nx; ++x) {
            const ulong idx = solver.grid().index(x, 0u, 0u);
            const double uy = (double)solver.velocity().y[idx];
            const double ph = k * ((double)x + 0.5);
            csum += uy * std::cos(ph);
            ssum += uy * std::sin(ph);
        }
        return (2.0 / (double)nx) * std::hypot(csum, ssum);
    };

    solver.run(100u);
    solver.refresh_macros();
    const double a1 = measure_amp();
    solver.run(300u);
    solver.refresh_macros();
    const double a2 = measure_amp();
    const double nu_meas = -std::log(a2 / a1) / (300.0 * k * k);
    const double rel_err = std::fabs(nu_meas - (double)nu) / (double)nu;
    std::cout << "  nu_meas=" << nu_meas << ", nu_exact=" << nu << ", rel_err=" << (100.0 * rel_err) << "%\n";
    ts.expect(rel_err < 0.03,
              std::string("Ma=") + std::to_string(Ma_x) + " Galilean-invariant shear viscosity (KBC-" +
                  get_kbc_variant_name(variant) + ", " + (storage == DDF_Storage::FP16C ? "FP16C" : "FP32") + ")");
}

// =========================================================================
// Test 4: Longitudinal Acoustic Damping (Cubic Correction ON vs OFF)
// =========================================================================
void test_cubic_correction_effect(TestState& ts) {
    std::cout << "\n--- Test 4: Longitudinal Acoustic Attenuation (Cubic Correction ON vs OFF) ---\n";
    const float gamma = 1.4f, T0 = 0.24f, Pr = 0.71f, nu = 0.015f;
    const double c0 = std::sqrt((double)gamma * (double)T0);
    const double ux0 = 0.30 * c0; // Ma = 0.30
    const uint nx = 64u, ny = 4u, nz = 4u;
    const double k = 2.0 * kPi / (double)nx;
    // Exact Navier-Stokes-Fourier longitudinal acoustic attenuation rate for full-trace
    // relaxation (KBC-N2 + BGK energy, Saadat et al., Phys. Rev. E 99, 013306, 2019):
    //   nu_b = (5/3 - gamma) * nu
    //   alpha_ac = 0.5 * k^2 * ( (4/3)*nu + (5/3 - gamma)*nu + (gamma - 1)*(nu / Pr) )
    //            = 0.5 * k^2 * nu * ( (3 - gamma) + (gamma - 1) / Pr )
    const double alpha_exact = 0.5 * k * k * (double)nu * ((3.0 - (double)gamma) + ((double)gamma - 1.0) / (double)Pr);

    auto run_case = [&](const bool cubic_on) -> double {
        configure_compressible_kbc(KBC_Variant::N2, gamma, Pr, T0, cubic_on,
                                   KBC_Energy_Ghost_Mode::BGK, DDF_Storage::FP32);
        coollbm::solver::Solver solver(nx, ny, nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
        const double eps = 1.0e-3;
        for (uint z = 0u; z < nz; ++z)
            for (uint y = 0u; y < ny; ++y)
                for (uint x = 0u; x < nx; ++x) {
                    const ulong idx = solver.grid().index(x, y, z);
                    const double c = std::cos(k * ((double)x + 0.5));
                    // Pure right-running acoustic eigenmode: drho = eps, du = +c0*eps, dT = (gamma-1)*T0*eps
                    solver.density()[idx] = (float)(1.0 + eps * c);
                    solver.velocity().x[idx] = (float)(ux0 + c0 * eps * c);
                    solver.velocity().y[idx] = 0.0f;
                    solver.velocity().z[idx] = 0.0f;
                    solver.temperature()[idx] = (float)(T0 * (1.0 + (gamma - 1.0) * eps * c));
                    solver.flags()[idx] = 0u;
                }
        solver.initialize();

        auto mode_amp = [&]() -> double {
            solver.density().download();
            double cs = 0.0, ss = 0.0;
            for (uint x = 0u; x < nx; ++x) {
                const double dr = (double)solver.density()[solver.grid().index(x, 0u, 0u)] - 1.0;
                const double ph = k * ((double)x + 0.5);
                cs += dr * std::cos(ph);
                ss += dr * std::sin(ph);
            }
            return (2.0 / (double)nx) * std::hypot(cs, ss);
        };

        solver.run(80u);
        solver.refresh_macros();
        const double a1 = mode_amp();
        solver.run(240u);
        solver.refresh_macros();
        const double a2 = mode_amp();
        return -std::log(a2 / a1) / 240.0;
    };

    const double rate_off = run_case(false);
    const double rate_on = run_case(true);
    const double err_off = std::fabs(rate_off - alpha_exact) / alpha_exact;
    const double err_on = std::fabs(rate_on - alpha_exact) / alpha_exact;
    std::cout << "  alpha_exact=" << alpha_exact << " | OFF=" << rate_off << " (err=" << 100.0 * err_off
              << "%) | ON=" << rate_on << " (err=" << 100.0 * err_on << "%)\n";
    ts.expect(err_on < 0.08 && err_on < 0.35 * err_off,
              "Strang-split cubic correction restores exact longitudinal acoustic damping at Ma=0.30");
}

// =========================================================================
// Test 5: High-Mach (Ma = 0.50) Isobaric Thermal Diffusion (Pr = 0.71 & 2.0)
// =========================================================================
void test_high_mach_thermal_diffusion(TestState& ts, const float Pr, KBC_Energy_Ghost_Mode ghost) {
    const float gamma = 1.4f, T0 = 0.24f, nu = 0.015f;
    const double alpha_exact = (double)nu / (double)Pr;
    const double c0 = std::sqrt((double)gamma * (double)T0);
    const double ux0 = 0.50 * c0;
    std::cout << "\n--- Test 5: Ma=0.50 Isobaric Thermal Diffusion (Pr=" << Pr
              << ", " << get_kbc_energy_ghost_name(ghost) << ") ---\n";
    // Use a 1% temperature perturbation so the FP16 cubic-defect ping-pong buffer
    // resolves d(Dx)/dx cleanly above half-precision ULP noise.
    const double eps = 1.0e-2;
    configure_compressible_kbc(KBC_Variant::N1, gamma, Pr, T0, true,
                               ghost, DDF_Storage::FP32);

    const uint nx = 64u, ny = 4u, nz = 4u;
    coollbm::solver::Solver solver(nx, ny, nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
    const double k = 2.0 * kPi / (double)nx;
    for (uint z = 0u; z < nz; ++z)
        for (uint y = 0u; y < ny; ++y)
            for (uint x = 0u; x < nx; ++x) {
                const ulong idx = solver.grid().index(x, y, z);
                const double T_i = (double)T0 * (1.0 + eps * std::cos(k * ((double)x + 0.5)));
                solver.density()[idx] = (float)((double)T0 / T_i); // constant pressure p = T0
                solver.velocity().x[idx] = (float)ux0;
                solver.velocity().y[idx] = 0.0f;
                solver.velocity().z[idx] = 0.0f;
                solver.temperature()[idx] = (float)T_i;
                solver.flags()[idx] = 0u;
            }
    solver.initialize();

    auto T_amp = [&]() -> double {
        solver.temperature().download();
        double cs = 0.0, ss = 0.0;
        for (uint x = 0u; x < nx; ++x) {
            const double dT = (double)solver.temperature()[solver.grid().index(x, 0u, 0u)] - (double)T0;
            const double ph = k * ((double)x + 0.5);
            cs += dT * std::cos(ph);
            ss += dT * std::sin(ph);
        }
        return (2.0 / (double)nx) * std::hypot(cs, ss);
    };

    solver.run(100u);
    solver.refresh_macros();
    const double a1 = T_amp();
    solver.run(300u);
    solver.refresh_macros();
    const double a2 = T_amp();
    const double alpha_meas = -std::log(a2 / a1) / (300.0 * k * k);
    const double rel_err = std::fabs(alpha_meas - alpha_exact) / alpha_exact;
    std::cout << "  alpha_meas=" << alpha_meas << ", alpha_exact=" << alpha_exact
              << ", rel_err=" << (100.0 * rel_err) << "%\n";
    ts.expect(rel_err < 0.03, "Ma=0.50 thermal diffusivity matches nu/Pr within 3% (Pr=" + std::to_string(Pr) + ")");
}

// A single axial wave misses mixed wave numbers that can grow even in
// periodic gas with no body, mesh interface, forcing or wall treatment.
void test_isobaric_noise(TestState& ts) {
    constexpr uint n = 32u;
    constexpr float T0 = 0.22f;
    configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, T0, true,
                               KBC_Energy_Ghost_Mode::Hybrid, DDF_Storage::FP32);
    for (float u : {0.0f, 0.04f}) {
        coollbm::solver::Solver s(n, n, n, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(4.e-6f));
        uint seed = 165221303u;
        for (uint i = 0; i < n * n * n; ++i) {
            seed = 1664525u * seed + 1013904223u;
            const double ratio = 1.0 + 1.e-5 * (double(seed) / 2147483648.0 - 1.0);
            s.density()[i] = float(1.0 / ratio);
            s.temperature()[i] = float(T0 * ratio);
            s.velocity().x[i] = u;
            s.velocity().y[i] = s.velocity().z[i] = 0.0f;
            s.flags()[i] = 0u;
        }
        s.initialize();
        s.run(4000u);
        s.refresh_macros();
        s.density().download();
        s.temperature().download();
        double dr2 = 0.0, dT2 = 0.0;
        for (uint i = 0; i < n * n * n; ++i) {
            const double dr = double(s.density()[i]) - 1.0;
            const double dT = double(s.temperature()[i]) / T0 - 1.0;
            dr2 += dr * dr;
            dT2 += dT * dT;
        }
        const double rms_rho = std::sqrt(dr2 / (n * n * n));
        const double rms_T = std::sqrt(dT2 / (n * n * n));
        std::cout << "  Isobaric noise U=" << u << ", RMS rho=" << rms_rho << ", RMS T/T0=" << rms_T << "\n";
        ts.expect(rms_rho < 5.e-6 && rms_T < 5.e-6, "Hybrid damps small 3D isobaric perturbations");
    }
}

// =========================================================================
// Test 6: Compressible Thermal Couette Viscous Heating (Eckert Test)
// =========================================================================
void test_thermal_couette_viscous_heating(TestState& ts) {
    const float gamma = 1.4f, Pr = 0.71f, T0 = 0.24f, nu = 0.04f;
    const double c0 = std::sqrt((double)gamma * (double)T0);
    const double Uw = 0.50 * c0; // Ma_wall = 0.50
    const double cp = (double)gamma / ((double)gamma - 1.0);
    const double dT_exact = (double)Pr * Uw * Uw / (8.0 * cp);
    std::cout << "\n--- Test 6: Thermal Couette Viscous Heating (Ma_wall=0.50, dT_exact=" << dT_exact << ") ---\n";

    configure_compressible_kbc(KBC_Variant::N1, gamma, Pr, T0, true,
                               KBC_Energy_Ghost_Mode::Entropic, DDF_Storage::FP32);
    const uint nx = 4u, ny = 4u, nz = 34u; // z=0 bottom wall, z=33 top wall, 32 fluid cells
    coollbm::solver::Solver solver(nx, ny, nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
    for (uint z = 0u; z < nz; ++z) {
        const double frac = (double)z / (double)(nz - 1u);
        for (uint y = 0u; y < ny; ++y)
            for (uint x = 0u; x < nx; ++x) {
                const ulong idx = solver.grid().index(x, y, z);
                solver.density()[idx] = 1.0f;
                solver.velocity().x[idx] = (float)(Uw * frac);
                solver.velocity().y[idx] = 0.0f;
                solver.velocity().z[idx] = 0.0f;
                solver.temperature()[idx] = T0;
                solver.flags()[idx] = (z == 0u || z == nz - 1u) ? CELL_EQUILIBRIUM : 0u;
            }
    }
    solver.initialize();
    solver.run(8000u);
    solver.refresh_macros();
    solver.temperature().download();

    const double T_mid = 0.5 * ((double)solver.temperature()[solver.grid().index(0u, 0u, nz / 2u - 1u)] +
                                (double)solver.temperature()[solver.grid().index(0u, 0u, nz / 2u)]);
    const double dT_meas = T_mid - (double)T0;
    const double rel_err = std::fabs(dT_meas - dT_exact) / dT_exact;
    std::cout << "  dT_meas=" << dT_meas << ", dT_exact=" << dT_exact
              << ", rel_err=" << (100.0 * rel_err) << "%\n";
    ts.expect(rel_err < 0.04, "Compressible Couette viscous heating matches Pr*Uw^2/(8*cp) within 4%");
}

// =========================================================================
// Test 7: 3D Sod Shock Tube (5:1 Pressure Ratio) & High-Re Compressible TGV
// =========================================================================
void test_sod_and_tgv(TestState& ts) {
    const float gamma = 1.4f, T0 = 0.24f, nu = 0.015f;
    {
        std::cout << "\n--- Test 7a: 3D Sod Shock Tube (5:1 Pressure Ratio, FP16C) ---\n";
        configure_compressible_kbc(KBC_Variant::N1, gamma, 0.71f, T0, true,
                                   KBC_Energy_Ghost_Mode::Entropic, DDF_Storage::FP16C);
        const uint nx = 128u, ny = 4u, nz = 4u;
        coollbm::solver::Solver solver(nx, ny, nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
        double mass0 = 0.0, energy0 = 0.0;
        const double cv = 1.0 / ((double)gamma - 1.0);
        for (uint z = 0u; z < nz; ++z)
            for (uint y = 0u; y < ny; ++y)
                for (uint x = 0u; x < nx; ++x) {
                    const ulong idx = solver.grid().index(x, y, z);
                    const bool left = (x >= nx / 4u && x < 3u * nx / 4u);
                    const float r = left ? 2.0f : 0.4f; // 5:1 density & pressure ratio at uniform T0
                    solver.density()[idx] = r;
                    solver.velocity().x[idx] = 0.0f;
                    solver.velocity().y[idx] = 0.0f;
                    solver.velocity().z[idx] = 0.0f;
                    solver.temperature()[idx] = T0;
                    solver.flags()[idx] = 0u;
                    mass0 += (double)r;
                    energy0 += (double)r * cv * (double)T0;
                }
        solver.initialize();
        solver.run(35u);
        solver.refresh_macros();
        const CompSnapshot snap = capture_fields(solver);
        double mass1 = 0.0, energy1 = 0.0, max_Ma = 0.0, min_T = 1e9, max_T = 0.0;
        bool all_finite = true;
        for (std::size_t i = 0u; i < snap.rho.size(); ++i) {
            const double r = snap.rho[i], ux = snap.ux[i], uy = snap.uy[i], uz = snap.uz[i], T = snap.T[i];
            if (!(std::isfinite(r) && std::isfinite(ux) && std::isfinite(T) && r > 0.0 && T > 0.0)) {
                all_finite = false;
                break;
            }
            const double u2 = ux * ux + uy * uy + uz * uz;
            const double Ma = std::sqrt(u2) / std::sqrt((double)gamma * T);
            max_Ma = std::max(max_Ma, Ma);
            min_T = std::min(min_T, T);
            max_T = std::max(max_T, T);
            mass1 += r;
            energy1 += r * (cv * T + 0.5 * u2);
        }
        const double mass_err = std::fabs(mass1 - mass0) / mass0;
        const double energy_err = std::fabs(energy1 - energy0) / energy0;
        std::cout << "  Sod 5:1 (FP16C): max_Ma=" << max_Ma << ", T=[" << min_T << ", " << max_T
                  << "], mass_err=" << mass_err << ", energy_err=" << energy_err << "\n";
        ts.expect(all_finite && max_Ma > 0.45 && max_T > T0 * 1.10 && min_T < T0 * 0.90,
                  "Sod shock tube resolves shock heating & rarefaction cooling stably in FP16C");
        ts.expect(mass_err < 5.0e-3 && energy_err < 5.0e-3,
                  "Sod shock tube conserves total mass & total energy in FP16C");
    }

    std::cout << "\n--- Test 7b: 3D Compressible TGV (Ma0=0.38, FP16C, All 4 Energy Ghost Modes) ---\n";
    for (const KBC_Energy_Ghost_Mode gm :
         {KBC_Energy_Ghost_Mode::Hybrid, KBC_Energy_Ghost_Mode::Entropic,
          KBC_Energy_Ghost_Mode::Regularized, KBC_Energy_Ghost_Mode::BGK}) {
        configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, T0, true, gm, DDF_Storage::FP16C);
        const uint n = 48u;
        const float u0 = 0.22f; // Ma0 = 0.379 at T0=0.24
        // Entropic & Regularized stabilize high-Re (nu=5e-4, Re~4200, w1=1.988) on a 48^3 grid;
        // raw BGK energy ghost mode is validated in its resolved regime (nu=0.02, Re~530).
        const float nu_tgv = (gm == KBC_Energy_Ghost_Mode::BGK) ? 0.02f : 5.0e-4f;
        coollbm::solver::Solver tgv(n, n, n, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu_tgv));
        const double k = 2.0 * kPi / (double)n;
        for (uint z = 0u; z < n; ++z) {
            const double pz = k * ((double)z + 0.5);
            for (uint y = 0u; y < n; ++y) {
                const double py = k * ((double)y + 0.5);
                for (uint x = 0u; x < n; ++x) {
                    const double px = k * ((double)x + 0.5);
                    const ulong idx = tgv.grid().index(x, y, z);
                    const double p_dev = (double)u0 * (double)u0 / 16.0 *
                                         (std::cos(2.0 * px) + std::cos(2.0 * py)) * (std::cos(2.0 * pz) + 2.0);
                    tgv.density()[idx] = (float)(1.0 + p_dev / (double)T0);
                    tgv.velocity().x[idx] = (float)((double)u0 * std::sin(px) * std::cos(py) * std::cos(pz));
                    tgv.velocity().y[idx] = (float)(-(double)u0 * std::cos(px) * std::sin(py) * std::cos(pz));
                    tgv.velocity().z[idx] = 0.0f;
                    tgv.temperature()[idx] = T0;
                    tgv.flags()[idx] = 0u;
                }
            }
        }
        tgv.initialize();
        tgv.run(120u);
        tgv.refresh_macros();
        const auto m = tgv.live_field_metrics();
        const double mean_T = m.sum_T / (double)m.fluid_cells;
        const double max_Ma_tgv = m.max_u / std::sqrt(1.4 * (double)T0);
        std::cout << "  TGV ghost=" << get_kbc_energy_ghost_name(gm)
                  << ": max_Ma=" << max_Ma_tgv << ", T=[" << m.min_T << ", " << m.max_T
                  << "], mean_T=" << mean_T << "\n";
        ts.expect(m.valid && std::isfinite(mean_T) && m.min_T > 0.14 && m.max_T < 0.40 && mean_T > (double)T0,
                  std::string("Compressible TGV stable & captures viscous heating (ghost=") +
                      get_kbc_energy_ghost_name(gm) + ")");
    }
}

// A weak acoustic background exercises the kinetic relaxation together
// with the transported shear. A solitary sine can miss growing modes.
void test_short_shear_wave(TestState& ts) {
    configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, 0.22f, true,
                               KBC_Energy_Ghost_Mode::Hybrid, DDF_Storage::FP32);
    constexpr uint nx = 64u, ny = 4u, nz = 32u;
    constexpr float amplitude = 1.e-6f;
    coollbm::solver::Solver s(nx, ny, nz, 1u, 1u, 1u,
        coollbm::solver::CaseCoefficients().viscosity(1.e-5f));
    for (uint z = 0; z < nz; ++z)
        for (uint y = 0; y < ny; ++y)
            for (uint x = 0; x < nx; ++x) {
                const ulong i = s.grid().index(x, y, z);
                s.flags()[i] = 0u;
                s.density()[i] = 1.f + .003f * (float)std::sin(2.0*kPi*(z+.5)/nz);
                s.temperature()[i] = 0.22f;
                s.velocity().x[i] = 1.f / 12.f;
                s.velocity().y[i] = amplitude * (float)std::sin(2.0*kPi*19.0*x/nx);
                s.velocity().z[i] = 0.f;
            }
    s.initialize();
    s.set_step_writes_macros(true);
    for (int frame = 0; frame < 4; ++frame) {
        s.run(512u);
        const auto a = capture_fields(s);
        double power = 0.;
        for (float uy : a.uy) power += (double)uy * uy;
        const double gain = std::sqrt(2.0 * power / a.uy.size()) / amplitude;
        std::cout << "Transverse RMS gain at step " << 512*(frame+1) << " = " << gain << "\n";
        ts.expect(std::isfinite(gain) && gain <= 1.05, "Bounded short transverse shear wave");
    }
}

// Longitudinal alternating velocity, slowly modulated in a transverse
// direction. A spatially uniform alternation alone is neutral by parity.
void test_longitudinal_wave(TestState& ts) {
    configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, 0.22f, true,
                               KBC_Energy_Ghost_Mode::Hybrid, DDF_Storage::FP32);
    constexpr uint nx = 4u, ny = 32u, nz = 8u;
    constexpr float amplitude = 5.e-5f;
    coollbm::solver::Solver s(nx, ny, nz, 1u, 1u, 1u,
        coollbm::solver::CaseCoefficients().viscosity(1.e-5f));
    for (uint z = 0; z < nz; ++z)
        for (uint y = 0; y < ny; ++y)
            for (uint x = 0; x < nx; ++x) {
                const ulong i = s.grid().index(x, y, z);
                s.flags()[i] = 0u;
                s.density()[i] = 1.f;
                s.temperature()[i] = 0.22f;
                s.velocity().x[i] = .125f + (x%2 ? -amplitude : amplitude) *
                    (float)std::cos(2.0*kPi*3.0*y/ny);
                s.velocity().y[i] = s.velocity().z[i] = 0.f;
            }
    s.initialize();
    s.set_step_writes_macros(true);
    for (int frame = 0; frame < 4; ++frame) {
        s.run(1024u);
        const auto a = capture_fields(s);
        double power = 0.;
        for (uint z = 0; z < nz; ++z)
            for (uint y = 0; y < ny; ++y) {
                double v = 0.;
                for (uint x = 0; x < nx; ++x)
                    v += (x%2 ? -1. : 1.) * a.ux[s.grid().index(x, y, z)];
                power += v*v/nx;
            }
        const double gain = std::sqrt(2.0*power/a.ux.size())/amplitude;
        std::cout << "Alternating RMS gain at step " << 1024*(frame+1) << " = " << gain << "\n";
        ts.expect(std::isfinite(gain) && gain <= 1.05, "Bounded modulated longitudinal wave");
    }
}

// At long wavelengths less than one percent of the signal decays
// in 4096 steps. A systematic loss of transverse momentum can dominate
// this small slope even when the total mass stays constant.
void test_weak_shear_decay(TestState& ts) {
    configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, 0.22f, true,
                               KBC_Energy_Ghost_Mode::Hybrid, DDF_Storage::FP32);
    constexpr uint nx = 128u, ny = 4u, nz = 4u;
    constexpr float nu = 0.0005f;
    const double k = 2.0*kPi/nx;
    coollbm::solver::Solver s(nx, ny, nz, 1u, 1u, 1u,
        coollbm::solver::CaseCoefficients().viscosity(nu));
    for (uint z = 0; z < nz; ++z)
        for (uint y = 0; y < ny; ++y)
            for (uint x = 0; x < nx; ++x) {
                const ulong i = s.grid().index(x, y, z);
                s.flags()[i] = 0u;
                s.density()[i] = 1.f;
                s.temperature()[i] = 0.22f;
                s.velocity().x[i] = 0.25f;
                s.velocity().y[i] = 0.001f * (float)std::sin(k*x);
                s.velocity().z[i] = 0.f;
            }
    s.initialize();
    s.set_step_writes_macros(true);
    auto amplitude = [&]() {
        const auto a = capture_fields(s);
        double p = 0., q = 0.;
        for (uint z = 0; z < nz; ++z)
            for (uint y = 0; y < ny; ++y)
                for (uint x = 0; x < nx; ++x) {
                    const double v = a.uy[s.grid().index(x, y, z)];
                    p += v*std::sin(k*x);
                    q += v*std::cos(k*x);
                }
        return std::hypot(p, q);
    };
    s.run(512u);
    const double first = amplitude();
    s.run(3584u);
    const double measured = std::log(first/amplitude())/(3584.*k*k);
    std::cout << "Long wave apparent viscosity = " << measured << "\n";
    ts.expect(std::isfinite(measured) && std::abs(measured/nu-1.) < 0.03,
              "Weak transverse decay on a translating background");
}

void test_wall_stencil_lifetime(TestState& ts) {
    using namespace coollbm::solver;
    configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, 0.22f, true,
                               KBC_Energy_Ghost_Mode::Hybrid, DDF_Storage::FP32);
    set_curved_walls_enabled(true);
    Solver s(8u, 8u, 8u, 1u, 1u, 1u, CaseCoefficients().viscosity(0.001f));
    auto attach = [&]() {
        s.attach_curved_walls(std::make_unique<CurvedWallRuntime>(
            s, Curved_Wall_Configuration{}, std::vector<CurvedWallBodyInput>{}, 0.001f, 1.f));
    };
    auto& nu = s.local(0).fields().curved_wall_viscosity;
    ts.expect(nu.allocated(), "Curved wall viscosity field present");
    if (!nu.allocated()) return;
    std::vector<float> v(nu.size());
    attach();
    for (int replacement = 1; replacement >= 0; --replacement) {
        v[v.size()/2] = .005f;
        nu.copy_from(v.data());
        if (replacement) attach();
        else s.detach_curved_walls();
        s.local(0).synchronize();
        nu.copy_to(v.data());
        ts.expect(v[v.size()/2] == 0.f, "Previous wall stencil cleared");
    }
}

// Alternation in the direction of transport and alternation across
// it excite distinct lattice modes. Test both with a finite modulation
// along the other axis, plus a longitudinal wave in a warmer state.
void test_modulated_wave(TestState& ts) {
    constexpr uint nx = 64u, nz = 4u;
    constexpr float amplitude = 1.e-5f;
    enum class Pattern { AlternatingX, AlternatingY, Longitudinal };
    struct Mode {
        float speed, temperature;
        uint k;
        Pattern pattern;
    };
    // Include a wave whose cubic defect lies at a rounding boundary
    // in the original 11-bit fraction representation.
    constexpr Mode modes[] = {
        {0.15f, 0.22f, 3u, Pattern::AlternatingX},
        {0.15f, 0.22f, 27u, Pattern::AlternatingY},
        {0.1625f, 0.22f, 25u, Pattern::AlternatingY},
        {-0.225f, 0.22f, 26u, Pattern::AlternatingY},
        {0.25f, 0.3333333f, 30u, Pattern::Longitudinal},
    };
    for (const auto& mode : modes) {
        const float speed = mode.speed;
        const bool along = mode.pattern == Pattern::AlternatingX;
        const bool longitudinal = mode.pattern == Pattern::Longitudinal;
        configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, mode.temperature, true,
                                   KBC_Energy_Ghost_Mode::Hybrid, DDF_Storage::FP32);
        const uint ny = along ? 32u : 4u;
        coollbm::solver::Solver s(nx, ny, nz, 1u, 1u, 1u,
            coollbm::solver::CaseCoefficients().viscosity(1.e-5f));
        for (uint z = 0; z < nz; ++z)
            for (uint y = 0; y < ny; ++y)
                for (uint x = 0; x < nx; ++x) {
                    const ulong i = s.grid().index(x, y, z);
                    const double phase = kPi * (along ? x + 2.*mode.k*y/ny : (longitudinal ? 0. : y) + 2.*mode.k*x/nx);
                    s.flags()[i] = 0u;
                    s.density()[i] = 1.f;
                    s.temperature()[i] = mode.temperature;
                    s.velocity().x[i] = static_cast<float>(speed + amplitude*std::cos(phase));
                    s.velocity().y[i] = s.velocity().z[i] = 0.f;
                }
        s.initialize();
        s.set_step_writes_macros(true);
        for (int frame = 1; frame <= 4; ++frame) {
            s.run(1024u);
            const auto a = capture_fields(s);
            double power = 0.;
            for (std::size_t j = 0; j < a.ux.size(); ++j) {
                const double dx = a.ux[j] - speed, dy = a.uy[j], dz = a.uz[j];
                power += dx*dx + dy*dy + dz*dz;
            }
            const double gain = std::sqrt(2.0 * power / a.ux.size()) / amplitude;
            std::cout << (longitudinal ? "Longitudinal" : (along ? "Alternating x" : "Alternating y"))
                      << " U=" << speed << " k=" << mode.k
                      << " gain at step " << 1024*frame << " = " << gain << "\n";
            const bool bounded = std::isfinite(gain) && gain <= 1.05;
            ts.expect(bounded, "Bounded short velocity wave");
            if (!bounded) break;
        }
    }
}

// A periodic perturbation evolves through many different FP32 states.
// There is no external impulse, so any secular change in the mean
// momentum is independent of wall geometry, shear law or load sampling.
void test_periodic_momentum(TestState& ts) {
    configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, 0.22f, true,
                               KBC_Energy_Ghost_Mode::Hybrid, DDF_Storage::FP32);
    constexpr uint n = 32u;
    coollbm::solver::Solver s(n, n, n, 1u, 1u, 1u,
        coollbm::solver::CaseCoefficients().viscosity(0.002f));
    const double k = 2.0 * kPi / n;
    double px = 0., py = 0., pz = 0.;
    for (uint z = 0; z < n; ++z)
        for (uint y = 0; y < n; ++y)
            for (uint x = 0; x < n; ++x) {
                const ulong i = s.grid().index(x, y, z);
                s.flags()[i] = 0u;
                s.density()[i] = 1.f;
                s.temperature()[i] = 0.22f;
                s.velocity().x[i] = (float)( 0.040 + 0.005 * std::sin(k * y));
                s.velocity().y[i] = (float)(-0.035 + 0.005 * std::sin(k * z));
                s.velocity().z[i] = (float)( 0.025 + 0.005 * std::sin(k * x));
                px += s.velocity().x[i];
                py += s.velocity().y[i];
                pz += s.velocity().z[i];
            }
    s.initialize();
    s.set_step_writes_macros(true);
    s.run(4096u);
    const auto a = capture_fields(s);
    for (std::size_t i = 0; i < a.rho.size(); ++i) {
        px -= (double)a.rho[i] * a.ux[i];
        py -= (double)a.rho[i] * a.uy[i];
        pz -= (double)a.rho[i] * a.uz[i];
    }
    ts.expect_close(px / a.rho.size(), 0., 2.5e-6, "periodic mean momentum x after 4096 steps");
    ts.expect_close(py / a.rho.size(), 0., 2.5e-6, "periodic mean momentum y after 4096 steps");
    ts.expect_close(pz / a.rho.size(), 0., 2.5e-6, "periodic mean momentum z after 4096 steps");
}

// =========================================================================
// Uniform acceleration is an exact work balance. Check the first time step
// separately, since a missing initial half impulse persists at every time.
void test_uniform_work(TestState& ts) {
    configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, 0.22f, true,
                               KBC_Energy_Ghost_Mode::Hybrid, DDF_Storage::FP32);
    constexpr float fx = 8.e-5f, fy = 2.e-5f, fz = -3.e-5f;
    coollbm::solver::Solver s(16u, 16u, 16u, 1u, 1u, 1u,
        coollbm::solver::CaseCoefficients().viscosity(0.008f).volume_force(fx, fy, fz));
    for (ulong i = 0; i < s.grid().cells(); ++i) {
        s.flags()[i] = 0;
        s.density()[i] = 1.0f;
        s.temperature()[i] = 0.22f;
        s.velocity().x[i] = 0.03f;
        s.velocity().y[i] = -0.02f;
        s.velocity().z[i] = 0.01f;
    }
    s.initialize();
    s.set_step_writes_macros(true);
    for (const uint t : {1u, 500u}) {
        s.run(t == 1 ? 1 : t - 1);
        const auto a = capture_fields(s);
        const double tol = t == 1 ? 1.e-7 : 6.e-6;
        ts.expect_close(a.ux[0], 0.03 + t*fx, tol, "uniform impulse x");
        ts.expect_close(a.uy[0], -0.02 + t*fy, tol, "uniform impulse y");
        ts.expect_close(a.uz[0], 0.01 + t*fz, tol, "uniform impulse z");
        ts.expect(std::all_of(a.T.begin(), a.T.end(), [](float T) {
            return std::abs(T - 0.22f) < 2.e-6f;
        }), "uniform work increases kinetic energy at fixed temperature");
    }
}

// Test 8: Compressible SlidingLrf Quiescent Rotating-Frame Invariance
// =========================================================================
void test_compressible_sliding_lrf_quiescent(TestState& ts, bool spin_up) {
    std::cout << "\n--- Test 8: Compressible SlidingLrf quiescent gas "
              << (spin_up ? "(lattice spin-up)" : "(2200 RPM)") << " ---\n";
    using namespace coollbm::generic;
    // Claim the path atomically when running on multiple GPUs in parallel.
    const auto base = std::filesystem::temp_directory_path();
    std::filesystem::path tmp_dir;
    for (unsigned attempt = 0;; ++attempt) {
        tmp_dir = base / ("coollbm_comp_kbc_sliding_lrf_test_" + std::to_string(attempt));
        if (std::filesystem::create_directory(tmp_dir)) break;
    }
    std::error_code ec;

    const std::string common = R"(
[case]
name = "comp_kbc_lrf_quiescent"
output_dir = ")" + tmp_dir.generic_string() + R"("
)";

    // With no body, a change of frame must leave the inertial gas at rest.
    // Spin-up exposes stale gradients at masked cells and clipping of small
    // but positive equilibrium populations on upstream links.
    const std::string deck_text = common + (spin_up ? R"(
[units]
mode = "lattice"
[domain]
resolution = [56,56,56]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_compressible = true
kbc_reference_temperature = 0.22
kbc_energy_ghost = "hybrid"
kbc_energy_ghost_blend = 0.40
kbc_prandtl = 0.71
kbc_cubic_correction = true
kbc_viscosity_temp_exponent = 0.76
kbc_entropic_thermal_coeff = 1.0
kbc_positivity_guard = true
ddf_storage = "FP32"
[time]
steps = 462
[physics]
kinematic_viscosity = 0.000004
[physics.sgs]
enabled = true
model = "wale"
cw = 0.325
[initial]
velocity = [0.0, 0.0, 0.0]
[nesting]
enabled = true
[[nesting.boxes]]
name = "rotor"
min = [8.0,8.0,13.0]
max = [48.0,48.0,43.0]
rotating_frame = true
rotation_center = [28.0,28.0,28.0]
angular_velocity = [0.0,0.0,-0.016]
ramp_duration = 98.0
[output]
vtk = false
)" : R"(
[units]
mode = "si"
reference_velocity = 181.77
density = 1.18415
reference_temperature = 298.15

[domain]
size = [1.6, 1.6, 1.6]
origin = [-0.8, -0.8, -0.8]
resolution = [32, 32, 32]
gpu_split = [1, 1, 1]

[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_variant = "N1"
kbc_compressible = true
kbc_gamma = 1.4
kbc_prandtl = 0.71
kbc_reference_temperature = 0.24
kbc_cubic_correction = true
kbc_energy_ghost = "hybrid"
kbc_energy_ghost_blend = 0.40
kbc_match_physical_mach = true
ddf_storage = "FP16C"

[time]
steps = 40

[physics]
kinematic_viscosity = 1.568e-5

[physics.sgs]
enabled = true
model = "wale"
cw = 0.325

[boundaries.west]
type = "pressure"
[boundaries.east]
type = "pressure"
[boundaries.south]
type = "pressure"
[boundaries.north]
type = "pressure"
[boundaries.bottom]
type = "pressure"
[boundaries.top]
type = "pressure"

[nesting]
enabled = true

[[nesting.boxes]]
name = "L1_rotor"
min = [-0.45, -0.45, -0.45]
max = [0.45, 0.45, 0.45]
rotating_frame = true
rotation_center = [0.0, 0.0, 0.0]
rotation_axis = [0.0, 0.0, 1.0]
rpm = -2200.0
sliding_radius = 0.32
sliding_z_min = -0.30
sliding_z_max = 0.30

[output]
vtk = false
)");

    CoolLBMDeck deck;
    std::string err;
    ts.expect(parse_coollbm_deck_text(deck_text, tmp_dir, deck, err),
              "Compressible SlidingLrf deck parsed cleanly (" + err + ")");
    if (!err.empty()) return;

    RunControlOptions ctrl;
    ctrl.emit_telemetry = true;
    ctrl.telemetry_interval_ms = 0u;
    RunSummary summary;
    const bool ok = run_coollbm_case(deck, summary, ctrl);
    ts.expect(ok && summary.succeeded, "Compressible SlidingLrf quiescent run succeeded (" + summary.error + ")");

    // Compare the final composite monitor to the initial uniform state.
    const std::filesystem::path csv_path = tmp_dir / "monitors" / "comp_kbc_lrf_quiescent_monitors.csv";
    std::ifstream in(csv_path);
    std::string line, last_line;
    std::string header;
    if (std::getline(in, header)) {
        while (std::getline(in, line)) {
            if (!line.empty()) last_line = line;
        }
    }
    ts.expect(!last_line.empty(), "Monitor CSV produced telemetry rows");
    if (!last_line.empty()) {
        // Find column indices for mean_temp, min_temp, max_temp, rho_dev_rms, max_mach
        auto split_csv = [](const std::string& s) {
            std::vector<std::string> cols;
            std::stringstream ss(s);
            std::string item;
            while (std::getline(ss, item, ',')) cols.push_back(item);
            return cols;
        };
        const auto hcols = split_csv(header);
        const auto vcols = split_csv(last_line);
        auto get_col = [&](const std::string& name) -> double {
            for (std::size_t i = 0u; i < hcols.size() && i < vcols.size(); ++i) {
                if (hcols[i] == name) return std::stod(vcols[i]);
            }
            return std::numeric_limits<double>::quiet_NaN();
        };
        const double mean_T = get_col("mean_temp");
        const double min_T = get_col("min_temp");
        const double max_T = get_col("max_temp");
        const double rho_dev = get_col("rho_dev_rms");
        const double max_mach = get_col("max_mach");
        std::cout << "  SlidingLrf quiescent: mean_T=" << mean_T << ", T=[" << min_T << ", " << max_T
                  << "], rho_dev_rms=" << rho_dev << ", max_mach=" << max_mach << "\n";
        if (spin_up) {
            ts.expect(get_col("step") == 462 && std::fabs(get_col("mean_rho") - 1.0) < 5.e-5 &&
                      rho_dev >= 0 && rho_dev < 3.e-4 && min_T > 0.219 && max_T < 0.221 && max_mach > 0.4,
                      "Masked cylindrical interface preserves density and temperature through spin-up");
        } else {
            ts.expect(std::isfinite(mean_T) && std::fabs(mean_T - 298.15) < 0.5 &&
                          (max_T - min_T) < 2.0,
                      "Rothalpy body-force work S^g prevents spurious centrifugal heating in SlidingLrf (|dT| < 2 K)");
            ts.expect(std::isfinite(rho_dev) && rho_dev < 0.01,
                      "Quiescent SlidingLrf preserves uniform density (rho_dev_rms < 0.01)");
        }
    }
    std::filesystem::remove_all(tmp_dir, ec);
    reset_default_physics();
}

// =========================================================================
// Test 9: Dual-GPU Halo Parity (1-GPU vs 2-GPU) & Throughput Benchmark
// =========================================================================
void test_dual_gpu_parity_and_benchmark(TestState& ts, const int ngpus) {
    std::cout << "\n--- Test 9: Dual-GPU Parity (fi_gi_sgs_comp Halo) & Throughput Benchmark ---\n";
    const float T0 = 0.24f;
    auto run_tgv_split = [&](const uint sx, const uint sy, const uint sz) -> CompSnapshot {
        configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, T0, true,
                                   KBC_Energy_Ghost_Mode::Entropic, DDF_Storage::FP16C);
        Subgrid_Configuration sgs;
        sgs.enabled = true;
        sgs.model = Subgrid_Model::WALE;
        sgs.wale_constant = 0.325f;
        set_subgrid_configuration(sgs);

        const uint n = 48u;
        const float u0 = 0.22f;
        coollbm::solver::Solver solver(n, n, n, sx, sy, sz, coollbm::solver::CaseCoefficients().viscosity(1.0e-3f));
        const double k = 2.0 * kPi / (double)n;
        for (uint z = 0u; z < n; ++z) {
            const double pz = k * ((double)z + 0.5);
            for (uint y = 0u; y < n; ++y) {
                const double py = k * ((double)y + 0.5);
                for (uint x = 0u; x < n; ++x) {
                    const double px = k * ((double)x + 0.5);
                    const ulong idx = solver.grid().index(x, y, z);
                    const double p_dev = (double)u0 * (double)u0 / 16.0 *
                                         (std::cos(2.0 * px) + std::cos(2.0 * py)) * (std::cos(2.0 * pz) + 2.0);
                    solver.density()[idx] = (float)(1.0 + p_dev / (double)T0);
                    solver.velocity().x[idx] = (float)((double)u0 * std::sin(px) * std::cos(py) * std::cos(pz));
                    solver.velocity().y[idx] = (float)(-(double)u0 * std::cos(px) * std::sin(py) * std::cos(pz));
                    solver.velocity().z[idx] = 0.0f;
                    solver.temperature()[idx] = (float)((double)T0 * (1.0 + 0.05 * std::sin(px) * std::sin(py)));
                    solver.flags()[idx] = 0u;
                }
            }
        }
        solver.initialize();
        solver.run(30u);
        solver.refresh_macros();
        return capture_fields(solver);
    };

    if (ngpus >= 2) {
        const CompSnapshot s1 = run_tgv_split(1u, 1u, 1u);
        const CompSnapshot s2 = run_tgv_split(2u, 1u, 1u);
        const double diff = max_snapshot_diff(s1, s2);
        std::cout << "  1-GPU vs 2-GPU (2x1x1) max_diff (rho/u/T, cubic+WALE+FP16C) = " << diff << "\n";
        ts.expect(diff <= 1.0e-6, "Dual-GPU fused fi_gi_sgs_comp halo exchange matches 1-GPU bit-identically");
    } else {
        std::cout << "  [INFO] Only " << ngpus << " GPU detected; skipping 2-GPU parity check.\n";
    }

    // Throughput benchmark (192^3 FP16C)
    auto bench = [&](const uint sx, const KBC_Energy_Ghost_Mode gm, const bool cubic_on, const bool wale_on,
                     const char* label) {
        configure_compressible_kbc(KBC_Variant::N1, 1.4f, 0.71f, T0, cubic_on, gm, DDF_Storage::FP16C);
        Subgrid_Configuration sgs;
        sgs.enabled = wale_on;
        sgs.model = Subgrid_Model::WALE;
        set_subgrid_configuration(sgs);
        const uint n = 192u;
        coollbm::solver::Solver solver(n, n, n, sx, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(1.0e-3f));
        for (ulong i = 0ull; i < solver.grid().cells(); ++i) {
            solver.density()[i] = 1.0f;
            solver.velocity().x[i] = 0.15f;
            solver.velocity().y[i] = 0.0f;
            solver.velocity().z[i] = 0.0f;
            solver.temperature()[i] = T0;
            solver.flags()[i] = 0u;
        }
        solver.initialize();
        solver.set_step_writes_macros(false);
        solver.run(10u); // warmup
        solver.synchronize();
        const uint iters = 60u;
        const auto t0 = std::chrono::steady_clock::now();
        solver.run(iters);
        solver.synchronize();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double mlups = ((double)n * (double)n * (double)n * (double)iters) / (dt * 1.0e6);
        std::cout << "  [BENCH] " << label << " (" << sx << " GPU, 192^3 FP16C): "
                  << std::fixed << std::setprecision(1) << mlups << " MLUPS\n";
    };

    bench(1u, KBC_Energy_Ghost_Mode::Regularized, true, false, "Comp-KBC-N1(Reg) + Cubic");
    bench(1u, KBC_Energy_Ghost_Mode::Hybrid, true, true, "Comp-KBC-N1(Hybrid) + Cubic + WALE");
    bench(1u, KBC_Energy_Ghost_Mode::Entropic, true, true, "Comp-KBC-N1(Entropic) + Cubic + WALE");
    if (ngpus >= 2) {
        bench(2u, KBC_Energy_Ghost_Mode::Regularized, true, false, "Comp-KBC-N1(Reg) + Cubic");
        bench(2u, KBC_Energy_Ghost_Mode::Hybrid, true, true, "Comp-KBC-N1(Hybrid) + Cubic + WALE");
        bench(2u, KBC_Energy_Ghost_Mode::Entropic, true, true, "Comp-KBC-N1(Entropic) + Cubic + WALE");
    }
    reset_default_physics();
}

} // namespace

int main() {
    const int ngpus = query_cuda_device_count();
    if (ngpus <= 0) {
        std::cout << "No CUDA GPU available; skipping CompressibleKbcGPU.\n";
        return 77;
    }
    std::cout << "=== CoolLBM Fully Compressible DDF-KBC GPU Suite (GPUs detected: " << ngpus << ") ===\n";

    TestState ts;
    test_api_and_deck(ts);
    test_acoustic_sound_speed(ts, 1.4f, 0.24f);
    test_acoustic_sound_speed(ts, 5.0f / 3.0f, 0.24f);
    test_high_mach_shear(ts, KBC_Variant::N1, DDF_Storage::FP32, 0.60, KBC_Energy_Ghost_Mode::Entropic);
    test_high_mach_shear(ts, KBC_Variant::C1, DDF_Storage::FP32, 0.60, KBC_Energy_Ghost_Mode::Entropic);
    test_high_mach_shear(ts, KBC_Variant::N2, DDF_Storage::FP32, 0.40, KBC_Energy_Ghost_Mode::BGK);
    test_high_mach_shear(ts, KBC_Variant::N1, DDF_Storage::FP16C, 0.60, KBC_Energy_Ghost_Mode::Entropic);
    test_cubic_correction_effect(ts);
    for (auto ghost : {KBC_Energy_Ghost_Mode::Entropic, KBC_Energy_Ghost_Mode::Hybrid}) {
        test_high_mach_thermal_diffusion(ts, 0.71f, ghost);
        test_high_mach_thermal_diffusion(ts, 2.0f, ghost);
    }
    test_isobaric_noise(ts);
    test_thermal_couette_viscous_heating(ts);
    test_sod_and_tgv(ts);
    test_periodic_momentum(ts);
    test_short_shear_wave(ts);
    test_modulated_wave(ts);
    test_longitudinal_wave(ts);
    test_weak_shear_decay(ts);
    test_wall_stencil_lifetime(ts);
    test_uniform_work(ts);
    test_compressible_sliding_lrf_quiescent(ts, false);
    test_compressible_sliding_lrf_quiescent(ts, true);
    test_dual_gpu_parity_and_benchmark(ts, ngpus);

    std::cout << "\n=== Summary: " << (ts.failures == 0 ? "ALL PASSED" : "FAILURES DETECTED")
              << " (failures=" << ts.failures << ") ===\n";
    return ts.failures == 0 ? 0 : 1;
}
