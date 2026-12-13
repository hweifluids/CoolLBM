// Comprehensive GPU & Multi-GPU verification and benchmark suite for CoolLBM's
// 3D weakly compressible KBC (Karlin-Bosch-Chikatamarla) entropic multi-relaxation-time
// collision operator (N1-N4, C1-C4; Product/Entropic/Polynomial equilibria; D3Q19 & D3Q27).

#include "generic/deck.hpp"
#include "generic/runner.hpp"
#include "gpu/gpu.hpp"
#include "solver/lattice_config.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

int query_cuda_device_count() {
    if (cuInit(0u) != CUDA_SUCCESS) return 0;
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count < 0) return 0;
    return count;
}

constexpr double kPi = 3.14159265358979323846;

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
            std::cout << "[PASS] " << msg << " (diff=" << diff << ")\n";
        }
    }
};

struct FieldSnapshot {
    std::vector<float> rho, ux, uy, uz;
};

FieldSnapshot capture_fields(coollbm::solver::Solver& solver) {
    solver.density().download();
    solver.velocity().download();
    const ulong n = solver.grid().cells();
    FieldSnapshot snap;
    snap.rho.resize((std::size_t)n);
    snap.ux.resize((std::size_t)n);
    snap.uy.resize((std::size_t)n);
    snap.uz.resize((std::size_t)n);
    for (ulong i = 0ull; i < n; ++i) {
        snap.rho[(std::size_t)i] = solver.density()[i];
        snap.ux[(std::size_t)i] = solver.velocity().x[i];
        snap.uy[(std::size_t)i] = solver.velocity().y[i];
        snap.uz[(std::size_t)i] = solver.velocity().z[i];
    }
    return snap;
}

double max_field_diff(const FieldSnapshot& a, const FieldSnapshot& b) {
    double m = 0.0;
    for (std::size_t i = 0u; i < a.rho.size(); ++i) {
        m = std::max(m, std::fabs((double)a.rho[i] - (double)b.rho[i]));
        m = std::max(m, std::fabs((double)a.ux[i] - (double)b.ux[i]));
        m = std::max(m, std::fabs((double)a.uy[i] - (double)b.uy[i]));
        m = std::max(m, std::fabs((double)a.uz[i] - (double)b.uz[i]));
    }
    return m;
}

void init_tgv_3d(coollbm::solver::Solver& solver, const uint nx, const uint ny, const uint nz, const float u0) {
    const double kx = 2.0 * kPi / (double)nx;
    const double ky = 2.0 * kPi / (double)ny;
    const double kz = 2.0 * kPi / (double)nz;
    for (uint z = 0u; z < nz; ++z) {
        const double pz = kz * ((double)z + 0.5);
        for (uint y = 0u; y < ny; ++y) {
            const double py = ky * ((double)y + 0.5);
            for (uint x = 0u; x < nx; ++x) {
                const double px = kx * ((double)x + 0.5);
                const ulong idx = (ulong)x + ((ulong)y + (ulong)z * ny) * nx;
                const double ux = (double)u0 * std::sin(px) * std::cos(py) * std::cos(pz);
                const double uy = -(double)u0 * std::cos(px) * std::sin(py) * std::cos(pz);
                const double uz = 0.0;
                const double p_dev = (double)u0 * (double)u0 / 16.0 *
                                     (std::cos(2.0 * px) + std::cos(2.0 * py)) * (std::cos(2.0 * pz) + 2.0);
                solver.density()[idx] = (float)(1.0 + 3.0 * p_dev);
                solver.velocity().x[idx] = (float)ux;
                solver.velocity().y[idx] = (float)uy;
                solver.velocity().z[idx] = (float)uz;
                solver.flags()[idx] = 0u;
            }
        }
    }
}

void reset_default_physics() {
    set_thermal_lattice_enabled(false);
    set_trt_magic_parameter(trt_magic_parameter);
    set_mrt_relaxation_rates(MRT_Relaxation_Rates{});
    set_kbc_configuration(KBC_Configuration{});
    Subgrid_Configuration sgs;
    sgs.enabled = false;
    set_subgrid_configuration(sgs);
    Wall_Model_Configuration wm;
    wm.enabled = false;
    set_wall_model_configuration(wm);
    set_curved_walls_enabled(false);
    set_moving_solid_voxels_enabled(false);
    set_free_slip_boundaries_enabled(false);
    set_local_rotating_frame_configuration(Local_Rotating_Frame_Configuration{});
}

// ---------------------------------------------------------------------------
// Test 1: Runtime API, Validation, SelectionLock, and TOML Deck Round-Trip
// ---------------------------------------------------------------------------
void test_api_and_deck(TestState& test) {
    std::cout << "\n=== Test 1: KBC Runtime API, Validation & Deck Round-Trip ===\n";
    reset_default_physics();
    test.expect(set_collision_operator(Collision_Operator::KBC), "select Collision_Operator::KBC");
    test.expect(std::string(get_collision_operator_name()) == "KBC", "collision operator name == KBC");

    // Validation checks
    KBC_Configuration bad{};
    bad.omega_h_min = 1.5f;
    bad.omega_h_max = 1.0f;
    test.expect(!set_kbc_configuration(bad), "reject omega_h_min > omega_h_max");
    bad = KBC_Configuration{};
    bad.omega_h_min = -0.1f;
    test.expect(!set_kbc_configuration(bad), "reject omega_h_min < 0");
    bad = KBC_Configuration{};
    bad.omega_h_max = 2.05f;
    test.expect(!set_kbc_configuration(bad), "reject omega_h_max > 2");
    bad = KBC_Configuration{};
    bad.denom_eps = 0.0f;
    test.expect(!set_kbc_configuration(bad), "reject denom_eps <= 0");
    bad = KBC_Configuration{};
    bad.newton_iters = 20u;
    test.expect(!set_kbc_configuration(bad), "reject newton_iters > 16");

    KBC_Configuration custom{};
    custom.variant = KBC_Variant::C3;
    custom.equilibrium = KBC_Equilibrium::Entropic;
    custom.fallback = KBC_Fallback_Mode::BGK;
    custom.omega_h_min = 0.25f;
    custom.omega_h_max = 1.85f;
    custom.denom_eps = 1.0e-10f;
    custom.newton_iters = 3u;
    custom.positivity_guard = true;
    test.expect(set_kbc_configuration(custom), "accept valid custom KBC_Configuration");

    // Verify SelectionLock rejects KBC config changes while Solver is alive
    set_momentum_lattice(Momentum_Lattice::Q27);
    set_ddf_storage(DDF_Storage::FP32);
    {
        coollbm::solver::Solver lock_solver(
            8u, 8u, 8u, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(0.05f));
        KBC_Configuration other = custom;
        other.variant = KBC_Variant::N1;
        test.expect(!set_kbc_configuration(other), "SelectionLock blocks KBC config change while solver alive");
        test.expect(lock_solver.features().collision == Collision_Operator::KBC &&
                        lock_solver.features().kbc.variant == KBC_Variant::C3 &&
                        lock_solver.features().kbc.equilibrium == KBC_Equilibrium::Entropic &&
                        lock_solver.features().kbc.newton_iters == 3u &&
                        lock_solver.features().kbc.positivity_guard,
                    "FeatureSet captured full KBC configuration");
    }
    test.expect(set_kbc_configuration(KBC_Configuration{}), "KBC config unlocks after solver destruction");

    // TOML deck parse + format round-trip for ALL 8 KBC parameters
    const std::string deck_toml = R"(
[case]
name = "kbc_roundtrip"
[units]
mode = "lattice"
[domain]
resolution = [16, 16, 16]
[lattice]
velocity_set = "D3Q27"
collision = "KBC"
kbc_variant = "C2"
kbc_equilibrium = "entropic"
kbc_fallback = "bgk"
kbc_omega_h_min = 0.1
kbc_omega_h_max = 1.95
kbc_denom_eps = 1e-11
kbc_newton_iters = 2
kbc_positivity_guard = true
ddf_storage = "FP16C"
[time]
steps = 10
[physics]
kinematic_viscosity = 0.01
)";
    coollbm::generic::CoolLBMDeck deck;
    std::string err;
    test.expect(coollbm::generic::parse_coollbm_deck_text(deck_toml, {}, deck, err), "parse KBC TOML deck: " + err);
    test.expect(deck.collision == Collision_Operator::KBC &&
                    deck.kbc.variant == KBC_Variant::C2 &&
                    deck.kbc.equilibrium == KBC_Equilibrium::Entropic &&
                    deck.kbc.fallback == KBC_Fallback_Mode::BGK &&
                    deck.kbc.newton_iters == 2u &&
                    deck.kbc.positivity_guard,
                "deck parsed all KBC options");
    test.expect_close(deck.kbc.omega_h_min, 0.1, 1e-6, "deck parsed kbc_omega_h_min");
    test.expect_close(deck.kbc.omega_h_max, 1.95, 1e-6, "deck parsed kbc_omega_h_max");
    test.expect_close(deck.kbc.denom_eps, 1e-11, 1e-15, "deck parsed kbc_denom_eps");

    const std::string formatted = coollbm::generic::format_coollbm_deck_toml(deck);
    coollbm::generic::CoolLBMDeck reparsed;
    test.expect(coollbm::generic::parse_coollbm_deck_text(formatted, {}, reparsed, err),
                "reparse formatted KBC deck: " + err);
    test.expect(reparsed.collision == Collision_Operator::KBC &&
                    reparsed.kbc.variant == KBC_Variant::C2 &&
                    reparsed.kbc.equilibrium == KBC_Equilibrium::Entropic &&
                    reparsed.kbc.fallback == KBC_Fallback_Mode::BGK &&
                    reparsed.kbc.newton_iters == 2u &&
                    reparsed.kbc.positivity_guard &&
                    std::fabs(reparsed.kbc.omega_h_min - 0.1f) < 1e-6f &&
                    std::fabs(reparsed.kbc.omega_h_max - 1.95f) < 1e-6f &&
                    std::fabs(reparsed.kbc.denom_eps - 1e-11f) < 1e-15f,
                "TOML round-trip preserved all 8 KBC parameters");
}

// ---------------------------------------------------------------------------
// Test 2: Exact Algebraic BGK Equivalence (KBC with Polynomial & omega_h == omega)
// ---------------------------------------------------------------------------
void test_bgk_equivalence(TestState& test) {
    std::cout << "\n=== Test 2: Exact Algebraic Equivalence KBC(Polynomial, omega_h=omega) == SRT ===\n";
    reset_default_physics();
    const uint N = 16u;
    const float nu = 0.08f;
    const float omega = 1.0f / (3.0f * nu + 0.5f);

    for (const Momentum_Lattice lat : {Momentum_Lattice::Q19, Momentum_Lattice::Q27}) {
        const std::string lname = (lat == Momentum_Lattice::Q27) ? "D3Q27" : "D3Q19";
        set_momentum_lattice(lat);
        set_ddf_storage(DDF_Storage::FP32);

        set_collision_operator(Collision_Operator::SRT);
        coollbm::solver::Solver srt_solver(
            N, N, N, 1u, 1u, 1u,
            coollbm::solver::CaseCoefficients().viscosity(nu).volume_force(2.0e-5f, -1.5e-5f, 1.0e-5f));
        init_tgv_3d(srt_solver, N, N, N, 0.05f);
        srt_solver.initialize();
        srt_solver.run(25u);
        const FieldSnapshot srt_snap = capture_fields(srt_solver);

        for (const KBC_Variant var : {KBC_Variant::N1, KBC_Variant::N4, KBC_Variant::C1, KBC_Variant::C4}) {
            KBC_Configuration cfg{};
            cfg.variant = var;
            cfg.equilibrium = KBC_Equilibrium::Polynomial;
            cfg.fallback = KBC_Fallback_Mode::BGK;
            cfg.omega_h_min = omega;
            cfg.omega_h_max = omega;
            set_collision_operator(Collision_Operator::KBC);
            set_kbc_configuration(cfg);

            coollbm::solver::Solver kbc_solver(
                N, N, N, 1u, 1u, 1u,
                coollbm::solver::CaseCoefficients().viscosity(nu).volume_force(2.0e-5f, -1.5e-5f, 1.0e-5f));
            init_tgv_3d(kbc_solver, N, N, N, 0.05f);
            kbc_solver.initialize();
            kbc_solver.run(25u);
            const FieldSnapshot kbc_snap = capture_fields(kbc_solver);
            const double diff = max_field_diff(srt_snap, kbc_snap);
            test.expect(diff < 2.0e-6,
                        lname + " KBC-" + get_kbc_variant_name(var) +
                            "(Polynomial, omega_h=omega) == SRT-Guo (max_diff=" + std::to_string(diff) + ")");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 3: Shear-Wave Kinematic Viscosity Accuracy (All 8 Variants + Equilibria)
// ---------------------------------------------------------------------------
void test_shear_wave_viscosity(TestState& test) {
    std::cout << "\n=== Test 3: Shear-Wave Kinematic Viscosity Across Variants & Equilibria ===\n";
    reset_default_physics();
    const float nu = 0.05f;
    const uint Nx = 8u, Ny = 32u, Nz = 8u;
    const double k = 2.0 * kPi / (double)Ny;
    const double u0 = 0.02;
    const uint t1 = 20u, t2 = 120u;

    struct CaseSpec {
        Momentum_Lattice lat;
        KBC_Variant var;
        KBC_Equilibrium eq;
        uint newton_iters;
    };
    const std::vector<CaseSpec> cases = {
        {Momentum_Lattice::Q27, KBC_Variant::N1, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q27, KBC_Variant::N2, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q27, KBC_Variant::N3, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q27, KBC_Variant::N4, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q27, KBC_Variant::C1, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q27, KBC_Variant::C2, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q27, KBC_Variant::C3, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q27, KBC_Variant::C4, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q27, KBC_Variant::N4, KBC_Equilibrium::Entropic, 0u},
        {Momentum_Lattice::Q27, KBC_Variant::N4, KBC_Equilibrium::Polynomial, 0u},
        {Momentum_Lattice::Q27, KBC_Variant::N4, KBC_Equilibrium::Entropic, 2u},
        {Momentum_Lattice::Q19, KBC_Variant::N1, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q19, KBC_Variant::N4, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q19, KBC_Variant::C4, KBC_Equilibrium::Product, 0u},
        {Momentum_Lattice::Q19, KBC_Variant::N4, KBC_Equilibrium::Entropic, 0u},
    };

    for (const CaseSpec& cs : cases) {
        set_momentum_lattice(cs.lat);
        set_ddf_storage(DDF_Storage::FP32);
        set_collision_operator(Collision_Operator::KBC);
        KBC_Configuration cfg{};
        cfg.variant = cs.var;
        cfg.equilibrium = cs.eq;
        cfg.newton_iters = cs.newton_iters;
        set_kbc_configuration(cfg);

        coollbm::solver::Solver solver(Nx, Ny, Nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
        for (uint z = 0u; z < Nz; ++z)
        for (uint y = 0u; y < Ny; ++y) {
            const float ux = (float)(u0 * std::sin(k * ((double)y + 0.5)));
            for (uint x = 0u; x < Nx; ++x) {
                const ulong idx = (ulong)x + ((ulong)y + (ulong)z * Ny) * Nx;
                solver.density()[idx] = 1.0f;
                solver.velocity().x[idx] = ux;
                solver.velocity().y[idx] = 0.0f;
                solver.velocity().z[idx] = 0.0f;
                solver.flags()[idx] = 0u;
            }
        }
        auto measure = [&]() {
            solver.velocity().download();
            double s = 0.0;
            for (uint y = 0u; y < Ny; ++y) {
                const ulong idx = (ulong)y * Nx;
                s += (double)solver.velocity().x[idx] * std::sin(k * ((double)y + 0.5));
            }
            return 2.0 * s / (double)Ny;
        };
        solver.initialize();
        solver.run(t1);
        const double a1 = measure();
        solver.run(t2 - t1);
        const double a2 = measure();
        const double nu_meas = -std::log(a2 / a1) / (k * k * (double)(t2 - t1));
        const double rel_err = std::fabs(nu_meas - (double)nu) / (double)nu;
        const std::string tag = std::string(get_momentum_lattice_name()) + " KBC-" +
                                get_kbc_variant_name(cs.var) + "/" + get_kbc_equilibrium_name(cs.eq) +
                                (cs.newton_iters > 0u ? "/N2" : "");
        test.expect(rel_err < 0.015,
                    tag + " shear-wave nu_meas=" + std::to_string(nu_meas) +
                        " rel_err=" + std::to_string(rel_err * 100.0) + "%");
    }
}

// ---------------------------------------------------------------------------
// Test 4: Poiseuille Channel with Exact Strang-Guo Forcing
// ---------------------------------------------------------------------------
void test_poiseuille_forcing(TestState& test) {
    std::cout << "\n=== Test 4: Poiseuille Channel with Strang-Guo Forcing ===\n";
    reset_default_physics();
    const float nu = 0.06f;
    const uint Nx = 8u, Ny = 8u, Nz = 26u;
    const double H = (double)(Nz - 2u);
    const float gx = (float)(8.0 * (double)nu * 0.04 / (H * H));

    for (const Momentum_Lattice lat : {Momentum_Lattice::Q19, Momentum_Lattice::Q27}) {
        for (const KBC_Equilibrium eq : {KBC_Equilibrium::Product, KBC_Equilibrium::Entropic}) {
            set_momentum_lattice(lat);
            set_ddf_storage(DDF_Storage::FP32);
            set_collision_operator(Collision_Operator::KBC);
            KBC_Configuration cfg{};
            cfg.variant = KBC_Variant::N4;
            cfg.equilibrium = eq;
            set_kbc_configuration(cfg);

            coollbm::solver::Solver solver(
                Nx, Ny, Nz, 1u, 1u, 1u,
                coollbm::solver::CaseCoefficients().viscosity(nu).volume_force(gx, 0.0f, 0.0f));
            for (uint z = 0u; z < Nz; ++z) {
                const uchar fl = (z == 0u || z + 1u == Nz) ? CELL_SOLID : (uchar)0u;
                for (uint y = 0u; y < Ny; ++y)
                for (uint x = 0u; x < Nx; ++x) {
                    const ulong idx = (ulong)x + ((ulong)y + (ulong)z * Ny) * Nx;
                    solver.density()[idx] = 1.0f;
                    solver.velocity().x[idx] = 0.0f;
                    solver.velocity().y[idx] = 0.0f;
                    solver.velocity().z[idx] = 0.0f;
                    solver.flags()[idx] = fl;
                }
            }
            solver.initialize();
            solver.run(8500u);
            solver.velocity().download();

            double err2 = 0.0, ref2 = 0.0;
            for (uint z = 1u; z + 1u < Nz; ++z) {
                const double zw = (double)z - 0.5;
                const double u_exact = (double)gx / (2.0 * (double)nu) * zw * (H - zw);
                const double u_num = (double)solver.velocity().x[(ulong)z * Ny * Nx];
                err2 += (u_num - u_exact) * (u_num - u_exact);
                ref2 += u_exact * u_exact;
            }
            const double l2_rel = std::sqrt(err2 / ref2);
            const std::string tag = std::string(get_momentum_lattice_name()) + " KBC-N4/" + get_kbc_equilibrium_name(eq);
            test.expect(l2_rel < 0.015, tag + " Poiseuille L2_rel=" + std::to_string(l2_rel * 100.0) + "%");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 5: High-Re Under-Resolved 3D Taylor-Green ILES Stability (SGS = OFF, FP16C)
// ---------------------------------------------------------------------------
void test_high_re_iles_stability(TestState& test) {
    std::cout << "\n=== Test 5: High-Re 3D Taylor-Green Under-Resolved ILES (SGS=OFF, nu=1e-5, FP16C) ===\n";
    reset_default_physics();
    const uint N = 32u;
    const float u0 = 0.08f;
    const float nu = 1.0e-5f; // Re ~ u0 * N / (2*pi*nu) ~ 4e4, tau = 0.50003!

    struct IlesCase {
        Momentum_Lattice lat;
        KBC_Variant var;
        KBC_Equilibrium eq;
        uint newton_iters;
        bool pos_guard;
        bool hybrid_wale;
    };
    const std::vector<IlesCase> cases = {
        {Momentum_Lattice::Q27, KBC_Variant::N1, KBC_Equilibrium::Product, 0u, false, false},
        {Momentum_Lattice::Q27, KBC_Variant::N2, KBC_Equilibrium::Product, 0u, false, false},
        {Momentum_Lattice::Q27, KBC_Variant::N4, KBC_Equilibrium::Product, 0u, false, false},
        {Momentum_Lattice::Q27, KBC_Variant::N4, KBC_Equilibrium::Entropic, 0u, false, false},
        {Momentum_Lattice::Q27, KBC_Variant::C4, KBC_Equilibrium::Product, 0u, false, false},
        {Momentum_Lattice::Q27, KBC_Variant::N4, KBC_Equilibrium::Entropic, 2u, true, false},
        {Momentum_Lattice::Q27, KBC_Variant::N4, KBC_Equilibrium::Product, 0u, false, true},
        {Momentum_Lattice::Q19, KBC_Variant::N4, KBC_Equilibrium::Product, 0u, false, false},
        {Momentum_Lattice::Q19, KBC_Variant::C4, KBC_Equilibrium::Product, 0u, false, false},
    };

    for (const IlesCase& ic : cases) {
        reset_default_physics();
        set_momentum_lattice(ic.lat);
        set_ddf_storage(DDF_Storage::FP16C);
        set_collision_operator(Collision_Operator::KBC);
        KBC_Configuration cfg{};
        cfg.variant = ic.var;
        cfg.equilibrium = ic.eq;
        cfg.newton_iters = ic.newton_iters;
        cfg.positivity_guard = ic.pos_guard;
        set_kbc_configuration(cfg);
        if (ic.hybrid_wale) {
            Subgrid_Configuration sgs;
            sgs.enabled = true;
            sgs.model = Subgrid_Model::WALE;
            set_subgrid_configuration(sgs);
        }

        coollbm::solver::Solver solver(N, N, N, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
        init_tgv_3d(solver, N, N, N, u0);
        const ulong ncells = solver.grid().cells();
        double ke0 = 0.0, mass0 = 0.0;
        for (ulong i = 0ull; i < ncells; ++i) {
            mass0 += (double)solver.density()[i];
            const double ux = solver.velocity().x[i], uy = solver.velocity().y[i], uz = solver.velocity().z[i];
            ke0 += 0.5 * (double)solver.density()[i] * (ux * ux + uy * uy + uz * uz);
        }

        solver.initialize();
        solver.run(600u);
        solver.density().download();
        solver.velocity().download();

        bool all_finite = true;
        double ke1 = 0.0, mass1 = 0.0, max_u = 0.0;
        for (ulong i = 0ull; i < ncells; ++i) {
            const float r = solver.density()[i];
            const float ux = solver.velocity().x[i], uy = solver.velocity().y[i], uz = solver.velocity().z[i];
            if (!std::isfinite(r) || !std::isfinite(ux) || !std::isfinite(uy) || !std::isfinite(uz) || r <= 0.0f) {
                all_finite = false;
                break;
            }
            mass1 += (double)r;
            const double u2 = (double)ux * ux + (double)uy * uy + (double)uz * uz;
            ke1 += 0.5 * (double)r * u2;
            max_u = std::max(max_u, std::sqrt(u2));
        }
        const double rel_mass = std::fabs(mass1 - mass0) / mass0;
        const std::string tag = std::string(get_momentum_lattice_name()) + " KBC-" +
                                get_kbc_variant_name(ic.var) + "/" + get_kbc_equilibrium_name(ic.eq) +
                                (ic.newton_iters > 0u ? "/Newton2+Guard" : "") +
                                (ic.hybrid_wale ? "+WALE" : " (Pure ILES)");
        std::cout << "  [ILES] " << tag << " ke0=" << ke0 << " -> ke1=" << ke1
                  << " max_u=" << max_u << " rel_mass=" << rel_mass << "\n";
        test.expect(all_finite && rel_mass < 2.0e-4 && ke1 > 0.0 && ke1 <= ke0 * 1.05 && max_u < 0.25,
                    tag + " stable, mass-conserving & bounded at nu=1e-5 FP16C");
    }
}

// ---------------------------------------------------------------------------
// Test 6: Dual-GPU Halo Parity (1x1x1 vs 2x1x1 and 1x2x1)
// ---------------------------------------------------------------------------
void test_dual_gpu_parity(TestState& test) {
    const int dev_count = query_cuda_device_count();
    if (dev_count < 2) {
        std::cout << "\n=== Test 6: Dual-GPU Parity SKIPPED (< 2 GPUs visible) ===\n";
        return;
    }
    std::cout << "\n=== Test 6: Dual-GPU Halo Parity (1 GPU vs 2 GPUs on " << dev_count << " GPUs) ===\n";
    reset_default_physics();
    const uint Nx = 32u, Ny = 32u, Nz = 24u;
    const float nu = 0.005f;
    const uint steps = 80u;

    struct DualSpec {
        Momentum_Lattice lat;
        KBC_Variant var;
        KBC_Equilibrium eq;
        uint sx, sy;
    };
    const std::vector<DualSpec> specs = {
        {Momentum_Lattice::Q27, KBC_Variant::N4, KBC_Equilibrium::Product, 2u, 1u},
        {Momentum_Lattice::Q27, KBC_Variant::N4, KBC_Equilibrium::Entropic, 1u, 2u},
        {Momentum_Lattice::Q27, KBC_Variant::C4, KBC_Equilibrium::Product, 2u, 1u},
        {Momentum_Lattice::Q19, KBC_Variant::N4, KBC_Equilibrium::Product, 2u, 1u},
    };

    for (const DualSpec& sp : specs) {
        set_momentum_lattice(sp.lat);
        set_ddf_storage(DDF_Storage::FP32);
        set_collision_operator(Collision_Operator::KBC);
        KBC_Configuration cfg{};
        cfg.variant = sp.var;
        cfg.equilibrium = sp.eq;
        set_kbc_configuration(cfg);

        coollbm::solver::Solver s1(Nx, Ny, Nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
        init_tgv_3d(s1, Nx, Ny, Nz, 0.06f);
        s1.initialize();
        s1.run(steps);
        const FieldSnapshot ref = capture_fields(s1);

        coollbm::solver::Solver s2(Nx, Ny, Nz, sp.sx, sp.sy, 1u, coollbm::solver::CaseCoefficients().viscosity(nu));
        init_tgv_3d(s2, Nx, Ny, Nz, 0.06f);
        s2.initialize();
        s2.run(steps);
        const FieldSnapshot dual = capture_fields(s2);

        const double diff = max_field_diff(ref, dual);
        const std::string tag = std::string(get_momentum_lattice_name()) + " KBC-" +
                                get_kbc_variant_name(sp.var) + "/" + get_kbc_equilibrium_name(sp.eq) +
                                " split=[" + std::to_string(sp.sx) + "," + std::to_string(sp.sy) + ",1]";
        test.expect(diff < 2.0e-6, tag + " 1-GPU vs 2-GPU parity (max_diff=" + std::to_string(diff) + ")");
    }
}

// ---------------------------------------------------------------------------
// Test 7: Generic Deck Runner End-to-End (3D Cavity + Dual-GPU Split)
// ---------------------------------------------------------------------------
void test_generic_deck_runner(TestState& test) {
    std::cout << "\n=== Test 7: Generic Deck Runner End-to-End with KBC ===\n";
    const int dev_count = query_cuda_device_count();
    const uint split_x = (dev_count >= 2) ? 2u : 1u;
    const std::filesystem::path out_dir = std::filesystem::temp_directory_path() / "coollbm_kbc_e2e_test";
    std::error_code ec;
    std::filesystem::remove_all(out_dir, ec);
    const std::string deck_text =
        "[case]\nname = \"kbc_cavity_e2e\"\n"
        "[units]\nmode = \"lattice\"\n"
        "[domain]\nresolution = [32, 32, 32]\ngpu_split = [" + std::to_string(split_x) + ", 1, 1]\n"
        "[lattice]\nvelocity_set = \"D3Q27\"\ncollision = \"KBC\"\nkbc_variant = \"N4\"\n"
        "kbc_equilibrium = \"product\"\nddf_storage = \"FP16C\"\n"
        "[time]\nsteps = 120\n"
        "[physics]\nkinematic_viscosity = 0.001\n"
        "[boundaries.west]\ntype = \"wall\"\n"
        "[boundaries.east]\ntype = \"wall\"\n"
        "[boundaries.south]\ntype = \"wall\"\n"
        "[boundaries.north]\ntype = \"wall\"\n"
        "[boundaries.bottom]\ntype = \"wall\"\n"
        "[boundaries.top]\ntype = \"velocity\"\nvelocity = [0.08, 0.0, 0.0]\n"
        "[output]\ndirectory = \"" + out_dir.generic_string() + "\"\nvtk = false\n";
    coollbm::generic::CoolLBMDeck deck;
    std::string err;
    test.expect(coollbm::generic::parse_coollbm_deck_text(deck_text, {}, deck, err), "parse E2E KBC deck: " + err);
    test.expect(coollbm::generic::resolve_coollbm_deck(deck, err), "resolve E2E KBC deck: " + err);
    coollbm::generic::RunSummary summary;
    bool ok = false;
    try {
        ok = coollbm::generic::run_coollbm_case(deck, summary) && summary.succeeded && summary.steps_completed == 120u;
    } catch (const std::exception& ex) {
        std::cerr << "E2E exception: " << ex.what() << "\n";
        ok = false;
    }
    std::filesystem::remove_all(out_dir, ec);
    test.expect(ok, "Generic runner completed 3D lid-driven cavity with KBC-N4 on " + std::to_string(split_x) + " GPU(s)");
}

// ---------------------------------------------------------------------------
// Test 8: High-Performance 1-GPU & Dual-GPU Throughput Benchmark (FP16C)
// ---------------------------------------------------------------------------
void benchmark_kbc_performance(TestState& test) {
    reset_default_physics();
    const int dev_count = query_cuda_device_count();
    const uint Nx = 192u, Ny = 128u, Nz = 128u;
    const uint warmup = 30u, timed = 150u;
    const double cells = (double)Nx * (double)Ny * (double)Nz;

    std::cout << "\n=== Test 8: 1-GPU Throughput Benchmark (" << Nx << "x" << Ny << "x" << Nz
              << ", FP16C, SGS=OFF, " << timed << " steps) ===\n";

    struct BenchSpec {
        std::string label;
        Collision_Operator op;
        KBC_Configuration kbc;
    };
    const std::vector<BenchSpec> specs = {
        {"SRT",                Collision_Operator::SRT, KBC_Configuration{}},
        {"MRT (CM-MRT)",       Collision_Operator::MRT, KBC_Configuration{}},
        {"KBC-N1 (Product)",   Collision_Operator::KBC, KBC_Configuration{KBC_Variant::N1, KBC_Equilibrium::Product}},
        {"KBC-N2 (Product)",   Collision_Operator::KBC, KBC_Configuration{KBC_Variant::N2, KBC_Equilibrium::Product}},
        {"KBC-N4 (Product)",   Collision_Operator::KBC, KBC_Configuration{KBC_Variant::N4, KBC_Equilibrium::Product}},
        {"KBC-N4 (Entropic)",  Collision_Operator::KBC, KBC_Configuration{KBC_Variant::N4, KBC_Equilibrium::Entropic}},
        {"KBC-N4 (Newton=2)",  Collision_Operator::KBC, KBC_Configuration{KBC_Variant::N4, KBC_Equilibrium::Entropic, KBC_Fallback_Mode::Regularized, 0.0f, 2.0f, 1.0e-12f, 2u, false}},
        {"KBC-C4 (Product)",   Collision_Operator::KBC, KBC_Configuration{KBC_Variant::C4, KBC_Equilibrium::Product}},
    };

    for (const Momentum_Lattice lat : {Momentum_Lattice::Q19, Momentum_Lattice::Q27}) {
        double srt_mlups = 0.0;
        for (const BenchSpec& bs : specs) {
            reset_default_physics();
            set_momentum_lattice(lat);
            set_ddf_storage(DDF_Storage::FP16C);
            set_collision_operator(bs.op);
            set_kbc_configuration(bs.kbc);

            coollbm::solver::Solver solver(Nx, Ny, Nz, 1u, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(1.0e-5f));
            init_tgv_3d(solver, Nx, Ny, Nz, 0.05f);
            solver.initialize();
            solver.run(warmup);
            solver.synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            solver.run(timed);
            solver.synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double mlups = (cells * (double)timed) / (sec * 1.0e6);
            if (bs.op == Collision_Operator::SRT) srt_mlups = mlups;
            const double pct = (srt_mlups > 0.0) ? (mlups / srt_mlups * 100.0) : 100.0;
            std::cout << "  [1-GPU] " << get_momentum_lattice_name() << " " << std::left << std::setw(18) << bs.label
                      << " : " << std::right << std::setw(7) << std::fixed << std::setprecision(1) << mlups
                      << " MLUPS (" << std::setw(5) << std::setprecision(1) << pct << "% of SRT)\n";
            test.expect(mlups > 200.0, std::string(get_momentum_lattice_name()) + " " + bs.label + " throughput > 200 MLUPS");
        }
    }

    if (dev_count >= 2) {
        const uint Nx2 = 384u, Ny2 = 192u, Nz2 = 192u;
        const double cells2 = (double)Nx2 * (double)Ny2 * (double)Nz2;
        std::cout << "\n=== Dual-GPU Scaling Benchmark (" << Nx2 << "x" << Ny2 << "x" << Nz2
                  << " = 14.16M cells, D3Q27 FP16C, KBC-N4 Product, " << timed << " steps) ===\n";
        double mlups_1gpu = 0.0, mlups_2gpu = 0.0;
        for (const uint sx : {1u, 2u}) {
            reset_default_physics();
            set_momentum_lattice(Momentum_Lattice::Q27);
            set_ddf_storage(DDF_Storage::FP16C);
            set_collision_operator(Collision_Operator::KBC);
            KBC_Configuration cfg{};
            cfg.variant = KBC_Variant::N4;
            cfg.equilibrium = KBC_Equilibrium::Product;
            set_kbc_configuration(cfg);

            coollbm::solver::Solver solver(Nx2, Ny2, Nz2, sx, 1u, 1u, coollbm::solver::CaseCoefficients().viscosity(1.0e-5f));
            init_tgv_3d(solver, Nx2, Ny2, Nz2, 0.05f);
            solver.initialize();
            solver.run(warmup);
            solver.synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            solver.run(timed);
            solver.synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double mlups = (cells2 * (double)timed) / (sec * 1.0e6);
            if (sx == 1u) mlups_1gpu = mlups;
            else mlups_2gpu = mlups;
            std::cout << "  [" << sx << "-GPU] D3Q27 KBC-N4 (Product): "
                      << std::fixed << std::setprecision(1) << mlups << " MLUPS\n";
        }
        const double speedup = (mlups_1gpu > 0.0) ? (mlups_2gpu / mlups_1gpu) : 0.0;
        std::cout << "  [SCALING] 2-GPU / 1-GPU Speedup = " << std::fixed << std::setprecision(2) << speedup << "x\n";
        test.expect(speedup > 1.35, "Dual-GPU KBC-N4 achieves > 1.35x speedup over single GPU (PCIe/WDDM)");
    }
}

} // namespace

int main() {
    if (query_cuda_device_count() <= 0) {
        std::cout << "SKIP: no CUDA GPU available.\n";
        return 77;
    }
    TestState test;
    test_api_and_deck(test);
    test_bgk_equivalence(test);
    test_shear_wave_viscosity(test);
    test_poiseuille_forcing(test);
    test_high_re_iles_stability(test);
    test_dual_gpu_parity(test);
    test_generic_deck_runner(test);
    benchmark_kbc_performance(test);

    if (test.failures == 0) {
        std::cout << "\nALL KBC GPU & DUAL-GPU TESTS PASSED.\n";
        return 0;
    }
    std::cerr << "\nFAILED " << test.failures << " KBC CHECK(S).\n";
    return 1;
}
