#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace coollbm::generic {

struct RunControlOptions {
    std::filesystem::path control_dir;
    std::uint64_t telemetry_interval_ms = 500u;
    bool emit_telemetry = false;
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
    double max_u = 0.0;
    double mean_u = 0.0;
    double max_mach = 0.0;
    double residual_u = 0.0;
    std::uint64_t active_particles = 0u;
    std::uint32_t levels = 1u;
    std::vector<LiveProbeTelemetry> probes;
};

struct CooperativePollResult {
    bool stop_and_save = false;
    bool snapshot_requested = false;
};

class CooperativeController {
public:
    explicit CooperativeController(const RunControlOptions& options);

    bool enabled() const noexcept { return has_control_dir_ || options_.emit_telemetry; }
    bool telemetry_enabled() const noexcept { return options_.emit_telemetry; }

    // Polls control_dir for pause / resume / stop_save / snapshot command files.
    // Blocks cleanly while paused until resume or stop_save arrives.
    CooperativePollResult poll_between_steps(std::uint64_t completed_step);

    // Returns true if enough wall-clock time has elapsed since the previous telemetry line.
    bool telemetry_due(bool force = false) const;

    void emit_stage(const std::string& stage, const std::string& state) const;
    void emit_event(const std::string& event_name, std::uint64_t step,
                    const std::string& detail = {}) const;
    void emit_telemetry(const LiveTelemetrySample& sample);

private:
    RunControlOptions options_;
    bool has_control_dir_ = false;
    bool paused_ = false;
    double last_telemetry_clock_s_ = -1.0e9;

    static double steady_seconds();
    bool consume_command_file(const char* filename) const;
    bool command_file_exists(const char* filename) const;
};

std::string json_escape(const std::string& text);

} // namespace coollbm::generic
