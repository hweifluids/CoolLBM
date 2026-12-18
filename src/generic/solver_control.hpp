#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace coollbm::generic {

struct RunControlOptions {
    std::filesystem::path control_dir;
    std::uint64_t telemetry_interval_ms = 500u;
    std::uint64_t telemetry_steps = 0u; // nonzero selects solver steps instead of wall-clock time
    bool emit_telemetry = false;
    std::uint64_t live_field_interval_ms = 0u; // 0 = disabled (pull-on-demand only)
    std::uint32_t live_field_stride = 0u;      // 0 = auto stride by cell count
    std::filesystem::path resume_checkpoint;   // optional checkpoint file to resume from
    std::filesystem::path save_checkpoint;     // optional checkpoint file written on stop/finish/request
    std::filesystem::path preview_grid_output; // non-empty = preprocess + voxelize + write preview VTK & exit
};

struct LiveProbeTelemetry {
    std::string name;
    double ux = 0.0;
    double uy = 0.0;
    double uz = 0.0;
    double magnitude = 0.0;
};

struct LiveTelemetrySample {
    std::uint64_t step = 0u;
    std::uint64_t total_steps = 0u;
    double time_s = 0.0;
    double elapsed_s = 0.0;
    double steps_per_second = 0.0;
    double mlups = 0.0;
    double bandwidth_gbs = 0.0;
    double eta_s = -1.0;

    // Velocity, continuity, energy & thermal field monitors (SI or Lattice units)
    double max_u = 0.0;
    double mean_u = 0.0;
    double rms_u = 0.0;
    double max_mach = 0.0;
    double residual_u = 0.0;
    double residual_rho = 0.0;
    double residual_ke = 0.0;
    double residual_temp = 0.0;
    double kinetic_energy = 0.0;
    double mean_kinetic_energy = 0.0;
    double fluid_mass = 0.0;
    double mean_rho = 0.0;
    double rho_dev_rms = 0.0;
    bool has_temperature = false;
    double mean_temp = 0.0;
    double min_temp = 0.0;
    double max_temp = 0.0;
    double thermal_energy = 0.0;

    // Aerodynamic forces / moments (SurfaceIBM reaction force & torque)
    bool has_forces = false;
    double force_x = 0.0;
    double force_y = 0.0;
    double force_z = 0.0;
    double force_mag = 0.0;
    double torque_x = 0.0;
    double torque_y = 0.0;
    double torque_z = 0.0;
    double cd = 0.0;
    double cl = 0.0;
    double cs = 0.0;
    double cm_x = 0.0;
    double cm_y = 0.0;
    double cm_z = 0.0;
    double ibm_rms_slip = 0.0;
    double ibm_max_slip = 0.0;

    // Curved-wall aerodynamic force/torque breakdown (pressure vs skin-friction vs viscous-sublayer MEM)
    bool has_force_breakdown = false;
    double force_pressure_x = 0.0, force_pressure_y = 0.0, force_pressure_z = 0.0;
    double torque_pressure_x = 0.0, torque_pressure_y = 0.0, torque_pressure_z = 0.0;
    double force_friction_x = 0.0, force_friction_y = 0.0, force_friction_z = 0.0;
    double torque_friction_x = 0.0, torque_friction_y = 0.0, torque_friction_z = 0.0;
    double force_mem_x = 0.0, force_mem_y = 0.0, force_mem_z = 0.0;
    double torque_mem_x = 0.0, torque_mem_y = 0.0, torque_mem_z = 0.0;
    double wm_mean_alpha = 0.0;
    double wm_mean_yplus = 0.0;
    double wm_area_si = 0.0;
    double wm_cell_count = 0.0;
    bool has_raw_friction = false;
    double raw_friction[6] = {}; // force and torque before transition correction
    double wall_gap[6] = {}; // kinetic reaction minus the curved-wall stress estimate
    bool has_wall_gap_terms = false;
    double wall_gap_terms[4][6] = {}; // same origin, frame and units as wall_gap
    double wall_midpoint_pressure[6] = {};
    double wall_control_volume[4][6] = {};

    // SGS eddy viscosity diagnostics
    bool has_sgs = false;
    double mean_nu_t_ratio = 0.0;
    double max_nu_t_ratio = 0.0;

    std::uint64_t active_particles = 0u;
    std::uint32_t levels = 1u;
    std::vector<LiveProbeTelemetry> probes;
};

struct CooperativePollResult {
    bool stop_and_save = false;
    bool snapshot_requested = false;
    bool pull_field_requested = false;
    std::uint32_t pull_field_stride_override = 0u;
    bool checkpoint_requested = false;
    bool just_paused = false;
};

class CooperativeController {
public:
    explicit CooperativeController(const RunControlOptions& options);

    bool enabled() const noexcept {
        return has_control_dir_ || options_.emit_telemetry ||
               live_field_interval_ms_.load(std::memory_order_relaxed) > 0u ||
               !options_.resume_checkpoint.empty() || !options_.save_checkpoint.empty();
    }
    bool telemetry_enabled() const noexcept { return options_.emit_telemetry; }
    std::uint64_t live_field_interval_ms() const noexcept {
        return live_field_interval_ms_.load(std::memory_order_relaxed);
    }
    std::uint32_t live_field_stride() const noexcept { return options_.live_field_stride; }
    const std::filesystem::path& resume_checkpoint() const noexcept { return options_.resume_checkpoint; }
    const std::filesystem::path& save_checkpoint() const noexcept { return options_.save_checkpoint; }
    const std::filesystem::path& preview_grid_output() const noexcept { return options_.preview_grid_output; }

    // Polls control_dir for pause / resume / stop_save / snapshot / pull_field / checkpoint / live_field.
    // Blocks cleanly while paused until resume or stop_save arrives, invoking on_paused_action
    // immediately if snapshot / pull_field / checkpoint requests arrive while paused.
    CooperativePollResult poll_between_steps(
        std::uint64_t completed_step,
        const std::function<void(const CooperativePollResult&)>& on_paused_action = {});

    // Returns true if enough wall-clock time has elapsed since the previous telemetry line.
    bool telemetry_step_due(std::uint64_t step) const;
    bool telemetry_due(std::uint64_t step, bool force) const;

    // Returns true if in-situ live field streaming is enabled and due.
    bool live_field_due(bool force = false) const;
    void mark_live_field_emitted();

    void emit_stage(const std::string& stage, const std::string& state) const;
    void emit_event(const std::string& event_name, std::uint64_t step,
                    const std::string& detail = {}, const std::string& path = {}) const;
    void emit_telemetry(const LiveTelemetrySample& sample);

private:
    RunControlOptions options_;
    std::atomic<std::uint64_t> live_field_interval_ms_{0u};
    bool has_control_dir_ = false;
    bool paused_ = false;
    double last_telemetry_clock_s_ = -1.0e9;
    double last_live_field_clock_s_ = -1.0e9;
    double last_poll_clock_s_ = -1.0e9;

    static double steady_seconds();
    bool consume_command_file(const char* filename) const;
    bool consume_command_payload(const char* filename, std::string& payload_out) const;
    bool command_file_exists(const char* filename) const;
};

std::string json_escape(const std::string& text);

} // namespace coollbm::generic
