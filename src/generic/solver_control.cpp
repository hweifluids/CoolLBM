#include "solver_control.hpp"

#include "coollbm_mpi.hpp"
#include "core/core.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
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
    : options_(options),
      live_field_interval_ms_(options.live_field_interval_ms),
      has_control_dir_(!options.control_dir.empty()) {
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

bool CooperativeController::consume_command_payload(const char* filename, std::string& payload_out) const {
    payload_out.clear();
    if (!has_control_dir_) return false;
    const std::filesystem::path p = options_.control_dir / filename;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec) || ec) return false;
    {
        std::ifstream in(p, std::ios::in);
        if (in.is_open()) {
            std::ostringstream ss;
            ss << in.rdbuf();
            payload_out = ss.str();
        }
    }
    std::filesystem::remove(p, ec);
    return true;
}

CooperativePollResult CooperativeController::poll_between_steps(
    const std::uint64_t completed_step,
    const std::function<void(const CooperativePollResult&)>& on_paused_action) {
    CooperativePollResult result;
    if (!has_control_dir_) return result;
    double poll_now = -1.0e9;
    if (!paused_) {
        if (coollbm::mpi_is_distributed()) {
            // Deterministic stride across ranks so all ranks enter the collective together.
            if (completed_step > 1u && (completed_step & 7u) != 0u) return result;
        } else {
            poll_now = steady_seconds();
            if (poll_now - last_poll_clock_s_ < 0.05) return result;
        }
    }

    struct PollPacket {
        int mask = 0;
        std::int64_t live_interval_update = -1;
        std::uint32_t pull_stride = 0u;
    };

    auto poll_flags = [&]() -> PollPacket {
        PollPacket pkt;
        if (coollbm::mpi_is_root()) {
            if (consume_command_file("stop_save") || consume_command_file("stop")) pkt.mask |= 1;
            if (consume_command_file("snapshot")) pkt.mask |= 2;
            if (consume_command_file("pause")) pkt.mask |= 4;
            if (consume_command_file("resume")) pkt.mask |= 8;
            std::string live_payload;
            if (consume_command_payload("live_field", live_payload)) {
                try {
                    const long long ms = std::stoll(live_payload);
                    pkt.live_interval_update = (ms <= 0) ? 0 : ms;
                    pkt.mask |= 16;
                } catch (...) {}
            }
            std::string pull_payload;
            if (consume_command_payload("pull_field", pull_payload)) {
                pkt.mask |= 32;
                try {
                    if (!pull_payload.empty()) {
                        const unsigned long st = std::stoul(pull_payload);
                        pkt.pull_stride = static_cast<std::uint32_t>(st);
                    }
                } catch (...) {}
            }
            if (consume_command_file("checkpoint")) pkt.mask |= 64;
        }
        if (coollbm::mpi_is_distributed()) {
            coollbm::mpi_broadcast_simulation_bytes(&pkt, sizeof(pkt), 0);
        }
        if ((pkt.mask & 16) != 0 && pkt.live_interval_update >= 0) {
            const std::uint64_t new_ms = static_cast<std::uint64_t>(pkt.live_interval_update);
            options_.live_field_interval_ms = new_ms;
            live_field_interval_ms_.store(new_ms, std::memory_order_relaxed);
            if (new_ms > 0u) {
                last_live_field_clock_s_ = -1.0e9;
            }
        }
        return pkt;
    };

    const PollPacket initial = poll_flags();
    if (!coollbm::mpi_is_distributed()) {
        // Throttle only after an idle poll; if a command was consumed, allow
        // the next step to poll immediately without waiting 50 ms.
        last_poll_clock_s_ = (initial.mask == 0) ? poll_now : -1.0e9;
    }
    if (initial.mask & 2) result.snapshot_requested = true;
    if (initial.mask & 32) {
        result.pull_field_requested = true;
        result.pull_field_stride_override = initial.pull_stride;
    }
    if (initial.mask & 64) result.checkpoint_requested = true;
    if (initial.mask & 1) {
        result.stop_and_save = true;
        emit_event("stopped_clean", completed_step, "stop_save requested");
        return result;
    }
    if (initial.mask & 4) {
        paused_ = true;
        emit_event("paused", completed_step, "paused between LBM steps");
        if (on_paused_action) {
            CooperativePollResult pause_act = result;
            pause_act.just_paused = true;
            on_paused_action(pause_act);
            result.snapshot_requested = false;
            result.pull_field_requested = false;
            result.checkpoint_requested = false;
        }
    }
    if (initial.mask & 8) {
        if (paused_) {
            paused_ = false;
            emit_event("resumed", completed_step, "resumed by controller");
        }
    }

    while (paused_) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const PollPacket next = poll_flags();
        CooperativePollResult paused_act;
        if (next.mask & 2) paused_act.snapshot_requested = true;
        if (next.mask & 32) {
            paused_act.pull_field_requested = true;
            paused_act.pull_field_stride_override = next.pull_stride;
        }
        if (next.mask & 64) paused_act.checkpoint_requested = true;
        if ((paused_act.snapshot_requested || paused_act.pull_field_requested || paused_act.checkpoint_requested) &&
            on_paused_action) {
            on_paused_action(paused_act);
        } else {
            if (paused_act.snapshot_requested) result.snapshot_requested = true;
            if (paused_act.pull_field_requested) {
                result.pull_field_requested = true;
                result.pull_field_stride_override = paused_act.pull_field_stride_override;
            }
            if (paused_act.checkpoint_requested) result.checkpoint_requested = true;
        }
        if (next.mask & 1) {
            paused_ = false;
            result.stop_and_save = true;
            emit_event("stopped_clean", completed_step, "stop_save requested while paused");
            return result;
        }
        if (next.mask & 8) {
            paused_ = false;
            emit_event("resumed", completed_step, "resumed by controller");
        }
    }
    return result;
}

bool CooperativeController::telemetry_step_due(const std::uint64_t step) const {
    return options_.emit_telemetry && options_.telemetry_steps != 0u && step % options_.telemetry_steps == 0u;
}

bool CooperativeController::telemetry_due(const std::uint64_t step, const bool force) const {
    if (!options_.emit_telemetry) return false;
    if (force) return true;
    if (options_.telemetry_steps != 0u) return telemetry_step_due(step);
    const double now = steady_seconds();
    return (now - last_telemetry_clock_s_) * 1000.0 >= static_cast<double>(options_.telemetry_interval_ms);
}

bool CooperativeController::live_field_due(const bool force) const {
    const std::uint64_t interval_ms = live_field_interval_ms_.load(std::memory_order_relaxed);
    if (interval_ms == 0u) return false;
    if (force) return true;
    const double now = steady_seconds();
    return (now - last_live_field_clock_s_) * 1000.0 >= static_cast<double>(interval_ms);
}

void CooperativeController::mark_live_field_emitted() {
    last_live_field_clock_s_ = steady_seconds();
}

void CooperativeController::emit_stage(const std::string& stage, const std::string& state) const {
    if (!coollbm::mpi_is_root()) return;
    std::ostringstream out;
    out << "[Stage] " << stage << ": " << state << "\n";
    const std::string line = out.str();
    std::lock_guard<std::mutex> lock(coollbm::core::console_io_mutex());
    std::cout << line;
    std::cout.flush();
}

void CooperativeController::emit_event(const std::string& event_name,
                                       const std::uint64_t step,
                                       const std::string& detail,
                                       const std::string& path) const {
    if (!coollbm::mpi_is_root()) return;
    std::ostringstream out;
    out << "[[COOLLBM_EVENT]]{\"event\":\"" << json_escape(event_name)
        << "\",\"step\":" << step
        << ",\"detail\":\"" << json_escape(detail) << "\"";
    if (!path.empty()) {
        out << ",\"path\":\"" << json_escape(path) << "\"";
    }
    out << "}\n";
    const std::string line = out.str();
    std::lock_guard<std::mutex> lock(coollbm::core::console_io_mutex());
    std::cout << line;
    std::cout.flush();
}

void CooperativeController::emit_telemetry(const LiveTelemetrySample& sample) {
    if (!options_.emit_telemetry) return;
    last_telemetry_clock_s_ = steady_seconds();
    if (!coollbm::mpi_is_root()) return;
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
        << ",\"rms_u\":" << json_num(sample.rms_u, 6)
        << ",\"max_mach\":" << json_num(sample.max_mach, 6)
        << ",\"residual_u\":" << json_num(sample.residual_u, 6)
        << ",\"residual_rho\":" << json_num(sample.residual_rho, 6)
        << ",\"residual_ke\":" << json_num(sample.residual_ke, 6)
        << ",\"residual_temp\":" << json_num(sample.residual_temp, 6)
        << ",\"kinetic_energy\":" << json_num(sample.kinetic_energy, 7)
        << ",\"mean_kinetic_energy\":" << json_num(sample.mean_kinetic_energy, 7)
        << ",\"fluid_mass\":" << json_num(sample.fluid_mass, 7)
        << ",\"mean_rho\":" << json_num(sample.mean_rho, 7)
        << ",\"rho_dev_rms\":" << json_num(sample.rho_dev_rms, 6)
        << ",\"has_temperature\":" << (sample.has_temperature ? "true" : "false")
        << ",\"mean_temp\":" << json_num(sample.mean_temp, 6)
        << ",\"min_temp\":" << json_num(sample.min_temp, 6)
        << ",\"max_temp\":" << json_num(sample.max_temp, 6)
        << ",\"thermal_energy\":" << json_num(sample.thermal_energy, 7)
        << ",\"has_forces\":" << (sample.has_forces ? "true" : "false")
        << ",\"force_x\":" << json_num(sample.force_x, 6)
        << ",\"force_y\":" << json_num(sample.force_y, 6)
        << ",\"force_z\":" << json_num(sample.force_z, 6)
        << ",\"force_mag\":" << json_num(sample.force_mag, 6)
        << ",\"torque_x\":" << json_num(sample.torque_x, 6)
        << ",\"torque_y\":" << json_num(sample.torque_y, 6)
        << ",\"torque_z\":" << json_num(sample.torque_z, 6)
        << ",\"cd\":" << json_num(sample.cd, 6)
        << ",\"cl\":" << json_num(sample.cl, 6)
        << ",\"cs\":" << json_num(sample.cs, 6)
        << ",\"cm_x\":" << json_num(sample.cm_x, 6)
        << ",\"cm_y\":" << json_num(sample.cm_y, 6)
        << ",\"cm_z\":" << json_num(sample.cm_z, 6)
        << ",\"ibm_rms_slip\":" << json_num(sample.ibm_rms_slip, 6)
        << ",\"ibm_max_slip\":" << json_num(sample.ibm_max_slip, 6)
        << ",\"has_sgs\":" << (sample.has_sgs ? "true" : "false")
        << ",\"mean_nu_t_ratio\":" << json_num(sample.mean_nu_t_ratio, 6)
        << ",\"max_nu_t_ratio\":" << json_num(sample.max_nu_t_ratio, 6)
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
    const std::string line = out.str();
    std::lock_guard<std::mutex> lock(coollbm::core::console_io_mutex());
    std::cout << line;
    std::cout.flush();
}

} // namespace coollbm::generic
