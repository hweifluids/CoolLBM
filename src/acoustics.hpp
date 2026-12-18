#pragma once

#include "acoustics_config.hpp"
#include "box_nesting_plan.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace coollbm::solver {
class Solver;
}

namespace coollbm::acoustics {

struct LevelBinding {
    coollbm::solver::Solver* solver = nullptr;
    std::array<double, 3> origin_phys = {0.0, 0.0, 0.0}; // physical coord of lattice cell (0,0,0)
    double dx_phys = 1.0;                                // cell spacing in output/physical units
    double dt_phys = 1.0;                                // level time step in output/physical units
    std::uint32_t ratio_to_coarse = 1u;
    std::string label;
    coollbm::SlidingLrfSpec lrf; // populated for Sliding-Mesh LRF levels (enabled == false for inertial levels)
};

struct ScalingInfo {
    bool si_mode = true;
    double dx_coarse = 1.0;           // physical/output cell spacing on level 0
    double dt_coarse = 1.0;           // physical/output time step on level 0
    double rho_phys = 1.225;          // ambient density [kg/m^3] (1.0 in lattice mode)
    double rho0_lbm = 1.0;            // ambient lattice density
    double p0_lbm = 1.0 / 3.0;        // ambient lattice pressure (rho0*cs^2 or rho0*T0)
    double u_scale = 1.0;             // u_phys / u_lbm (= dx / dt)
    double p_scale = 1.0;             // p_phys / p_lbm (= rho_phys * (dx/dt)^2)
    double c0_lbm = 0.57735026918963; // lattice sound speed (1/sqrt(3) or sqrt(gamma*T0))
    bool compressible_kbc = false;
};

struct AcousticArtifact {
    std::string category; // "acoustics_summary_csv", "acoustics_mic_csv", "acoustics_fwh_csv",
                          // "acoustics_spectrum_csv", "acoustics_surface_vtk", "acoustics_field_vtk"
    std::string format;   // "csv", "vtk"
    std::string path;
    std::uint64_t step = 0u;
    double time_s = 0.0;
    std::array<std::uint32_t, 3> dimensions = {0u, 0u, 0u};
    std::array<double, 3> origin = {0.0, 0.0, 0.0};
    double spacing = 0.0;
};

struct MicrophoneResult {
    ExpandedReceiver info;
    std::vector<double> times;
    std::vector<double> p_fluct;
    std::vector<double> ux;
    std::vector<double> uy;
    std::vector<double> uz;
    double mean_p = 0.0;
    double rms_p = 0.0;
    double oaspl_db = -120.0;
    AcousticSpectrum spectrum;
};

struct FwhObserverResult {
    ExpandedReceiver info;
    double t0 = 0.0;
    double dt = 0.0;
    double valid_t_start = 0.0;
    double valid_t_end = 0.0;
    std::vector<double> times;
    std::vector<double> p_total;
    std::vector<double> p_thickness;
    std::vector<double> p_loading;
    std::vector<std::uint8_t> valid_coverage;
    double mean_p = 0.0;
    double rms_p = 0.0;
    double oaspl_db = -120.0;
    AcousticSpectrum spectrum;
};

struct RuntimeSummary {
    std::uint64_t microphone_count = 0u;
    std::uint64_t fwh_panel_count = 0u;
    std::uint64_t fwh_observer_count = 0u;
    std::uint64_t samples_recorded = 0u;
    std::uint64_t field_samples_recorded = 0u;
    double effective_sound_speed = 0.0;
    double total_fwh_area = 0.0;
    double max_mic_oaspl_db = -120.0;
    double max_fwh_oaspl_db = -120.0;
};

class AcousticsRuntime {
public:
    AcousticsRuntime(std::vector<LevelBinding> levels,
                     Config config,
                     ScalingInfo scaling,
                     std::uint64_t total_coarse_steps,
                     std::filesystem::path case_dir,
                     std::filesystem::path output_dir,
                     std::string output_prefix);
    ~AcousticsRuntime();

    AcousticsRuntime(const AcousticsRuntime&) = delete;
    AcousticsRuntime& operator=(const AcousticsRuntime&) = delete;

    // Must be called AFTER all Solvers are initialized (flags uploaded & halo-exchanged).
    bool initialize(std::string& error);

    // Returns true if the next coarse step needs pressure-only macro writes (write_macros=2)
    // on level 0 for full-domain near-field acoustic field accumulation.
    bool needs_full_domain_pressure_at_step(std::uint64_t next_coarse_step) const noexcept;

    // Runs in-situ GPU acoustic sampling and FWH integration after a completed coarse step.
    void sample_step(std::uint64_t completed_coarse_step);

    // Downloads GPU-resident buffers, merges across GPUs / MPI ranks, computes C++ spectra,
    // and writes all CSV and VTK artifacts under <output_dir>/acoustics/.
    bool finalize(std::vector<AcousticArtifact>* artifacts = nullptr);

    RuntimeSummary summary() const;
    const std::vector<MicrophoneResult>& microphone_results() const;
    const std::vector<FwhObserverResult>& fwh_results() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace coollbm::acoustics
