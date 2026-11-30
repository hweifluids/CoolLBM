#include "solver_control.hpp"

#include "coollbm_mpi.hpp"
#include "core/core.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>

namespace coollbm::generic {

std::string json_escape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8u);
    for (const unsigned char ch : text) {
        switch (ch) {
        case '\\': out += "\\\\"; break;
        case '"': out += "\\\""; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (ch < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                out += buf;
            } else {
                out.push_back(static_cast<char>(ch));
            }
            break;
        }
    }
    return out;
}

namespace {

std::string json_num(const double value, const int precision = 6) {
    if (!std::isfinite(value)) return "null";
    std::ostringstream ss;
    ss << std::setprecision(precision) << value;
    return ss.str();
}

} // namespace

double CooperativeController::steady_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

CooperativeController::CooperativeController(const RunControlOptions& options)
    : options_(options), has_control_dir_(!options.control_dir.empty()) {
    if (options_.telemetry_interval_ms == 0u) {
        options_.telemetry_interval_ms = 500u;
    }
    if (has_control_dir_ && coollbm::mpi_is_root()) {
        std::error_code ec;
        std::filesystem::create_directories(options_.control_dir, ec);
    }
}

bool CooperativeController::command_file_exists(const char* filename) const {
    if (!has_control_dir_) return false;
    std::error_code ec;
    return std::filesystem::is_regular_file(options_.control_dir / filename, ec) && !ec;
}

bool CooperativeController::consume_command_file(const char* filename) const {
    if (!has_control_dir_) return false;
    const std::filesystem::path p = options_.control_dir / filename;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec) || ec) return false;
    std::filesystem::remove(p, ec);
    return true;
}

CooperativePollResult CooperativeController::poll_between_steps(const std::uint64_t completed_step) {
    CooperativePollResult result;
    if (!has_control_dir_) return result;

    auto poll_flags = [&]() -> int {
        int mask = 0;
        if (coollbm::mpi_is_root()) {
            if (consume_command_file("stop_save") || consume_command_file("stop")) mask |= 1;
            if (consume_command_file("snapshot")) mask |= 2;
            if (consume_command_file("pause")) mask |= 4;
            if (consume_command_file("resume")) mask |= 8;
        }
        if (coollbm::mpi_is_distributed()) {
            coollbm::mpi_broadcast_simulation_bytes(&mask, sizeof(mask), 0);
        }
        return mask;
    };

    const int initial = poll_flags();
    if (initial & 2) result.snapshot_requested = true;
    if (initial & 1) {
        result.stop_and_save = true;
        emit_event("stopped_clean", completed_step, "stop_save requested");
        return result;
    }
    if (initial & 4) {
        paused_ = true;
        emit_event("paused", completed_step, "paused between LBM steps");
    }
    if (initial & 8) {
        if (paused_) {
            paused_ = false;
            emit_event("resumed", completed_step, "resumed by controller");
        }
    }

    while (paused_) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const int next = poll_flags();
        if (next & 2) result.snapshot_requested = true;
        if (next & 1) {
            paused_ = false;
            result.stop_and_save = true;
            emit_event("stopped_clean", completed_step, "stop_save requested while paused");
            return result;
        }
        if (next & 8) {
            paused_ = false;
            emit_event("resumed", completed_step, "resumed by controller");
        }
    }
    return result;
}

bool CooperativeController::telemetry_due(const bool force) const {
    if (!options_.emit_telemetry) return false;
    if (force) return true;
    const double now = steady_seconds();
    return (now - last_telemetry_clock_s_) * 1000.0 >= static_cast<double>(options_.telemetry_interval_ms);
}

void CooperativeController::emit_stage(const std::string& stage, const std::string& state) const {
    if (!coollbm::mpi_is_root()) return;
    std::cout << "[Stage] " << stage << " " << state << "\n";
    std::cout.flush();
}

void CooperativeController::emit_event(const std::string& event_name,
                                       const std::uint64_t step,
                                       const std::string& detail) const {
    if (!coollbm::mpi_is_root()) return;
    std::cout << "[[COOLLBM_EVENT]]{\"event\":\"" << json_escape(event_name)
              << "\",\"step\":" << step
              << ",\"detail\":\"" << json_escape(detail) << "\"}\n";
    std::cout.flush();
}

void CooperativeController::emit_telemetry(const LiveTelemetrySample& sample) {
    if (!options_.emit_telemetry || !coollbm::mpi_is_root()) return;
    last_telemetry_clock_s_ = steady_seconds();
    std::ostringstream out;
    out << "[[COOLLBM_TELEMETRY]]{"
        << "\"step\":" << sample.step
        << ",\"total_steps\":" << sample.total_steps
        << ",\"time_s\":" << json_num(sample.time_s, 9)
        << ",\"elapsed_s\":" << json_num(sample.elapsed_s, 4)
        << ",\"steps_per_second\":" << json_num(sample.steps_per_second, 4)
        << ",\"mlups\":" << json_num(sample.mlups, 3)
        << ",\"bandwidth_gbs\":" << json_num(sample.bandwidth_gbs, 3)
        << ",\"eta_s\":" << (sample.eta_s >= 0.0 ? json_num(sample.eta_s, 2) : "null")
        << ",\"max_u\":" << json_num(sample.max_u, 6)
        << ",\"mean_u\":" << json_num(sample.mean_u, 6)
        << ",\"max_mach\":" << json_num(sample.max_mach, 6)
        << ",\"residual_u\":" << json_num(sample.residual_u, 6)
        << ",\"active_particles\":" << sample.active_particles
        << ",\"levels\":" << sample.levels
        << ",\"probes\":[";
    for (std::size_t i = 0u; i < sample.probes.size(); ++i) {
        if (i > 0u) out << ',';
        const auto& p = sample.probes[i];
        out << "{\"name\":\"" << json_escape(p.name)
            << "\",\"ux\":" << json_num(p.ux, 6)
            << ",\"uy\":" << json_num(p.uy, 6)
            << ",\"uz\":" << json_num(p.uz, 6)
            << ",\"mag\":" << json_num(p.magnitude, 6) << '}';
    }
    out << "]}\n";
    std::cout << out.str();
    std::cout.flush();
}

} // namespace coollbm::generic
