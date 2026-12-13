#include "deck.hpp"
#include "runner.hpp"

#include "app/progress.hpp"
#include "app/run_report.hpp"
#include "coollbm_mpi.hpp"
#include "core/core.hpp"

#include <charconv>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

volatile std::sig_atomic_t g_pending_signal = 0;

void handle_signal(const int sig) {
    g_pending_signal = sig;
    std::signal(sig, SIG_DFL);
}

void print_banner() {
    if (!coollbm::mpi_is_root()) return;
    coollbm::app::print_banner();
}

std::string solver_info_text() {
    std::string info;
    info += "coollbm_solver_identity=1\n";
    info += "streamcenterplus_solver_identity=1\n";
    info += "product=CoolLBM\n";
    info += "type=structuredmesh\n";
    info += "solver=CoolLBM\n";
    info += "version=4.0.0\n";
    info += "date=2026-11-30\n";
    info += "cpu=0\n";
    info += "cuda=1\n";
    info += std::string("mpi=") + (coollbm::mpi_is_compiled() ? "1\n" : "0\n");
#if COOLLBM_HAS_VTKHDF
    info += "vtkhdf=1\n";
#else
    info += "vtkhdf=0\n";
#endif
    info += "deck_format=toml(.coollbm)\n";
    info += "mesh_features=d3q19,d3q27,kbc,kbc_compressible,thermal_d3q7,thermal_d3q19,thermal_d3q27,fp16c,fp16s,fp32,sgs_les,wale_sgs,vreman_sgs,wall_model,curved_wall,surface_ibm,vertical_nesting,box_nesting,gpu_particles,ipc_control,checkpoint_resume,pull_insitu,manifest_v2,rotating_machinery\n";
    return info;
}

std::string usage_text() {
    return
        "|----------------------------------------------------------------------------|\n"
        "|                   ____            _ _     ____  __  __                     |\n"
        "|                  / ___|___   ___ | | |   | __ )|  \\/  |                    |\n"
        "|                 | |   / _ \\ / _ \\| | |   |  _ \\| |\\/| |                    |\n"
        "|                 | |__| (_) | (_) | | |___| |_) | |  | |                    |\n"
        "|                  \\____\\___/ \\___/|_|_____|____/|_|  |_|                    |\n"
        "|                                                                            |\n"
        "|                     CoolLBM Version 4.0.0 - General LBM                    |\n"
        "|----------------------------------------------------------------------------|\n"
        "Usage: CoolLBM [options] <case.coollbm>\n"
        "  --validate, --parse-only    parse and validate the .coollbm deck without running the GPU\n"
        "  --dump-config <file>        write resolved configuration summary to <file> and exit\n"
        "  --progress=line|json|off    console progress mode (default: line; also COOLLBM_PROGRESS)\n"
        "  --progress-json             same as --progress=json\n"
        "  --control-dir <dir>         cooperative IPC control directory (pause/resume/snapshot/pull_field/checkpoint/stop_save)\n"
        "  --telemetry                 emit live [[COOLLBM_TELEMETRY]] JSON monitor records\n"
        "  --telemetry-interval <ms>   telemetry emit interval in milliseconds (default: 500)\n"
        "  --telemetry-steps <n>       sample loads every n solver steps and at the final step\n"
        "  --live-field-interval <ms>  async in-situ live field preview interval in ms (0 = off / pull-only)\n"
        "  --live-field-stride <n>     live preview downsampling stride (0 = auto)\n"
        "  --resume <checkpoint>       resume simulation bit-for-bit from a saved .clbmchk checkpoint\n"
        "  --save-checkpoint <file>    save a bit-for-bit .clbmchk checkpoint on finish/stop/request\n"
        "  --preview-grid <vtk_file>   initialize & voxelize geometry, write preview VTK, and exit\n"
        "  --solver-info               print machine-readable solver identity and capabilities\n"
        "  --version                   print CoolLBM version and exit\n"
        "  --help, -h                  show this help text\n";
}

struct CliOptions {
    bool help = false;
    bool version = false;
    bool solver_info = false;
    bool validate_only = false;
    std::string dump_config;
    coollbm::generic::RunControlOptions control;
    coollbm::app::ProgressOutput progress = coollbm::app::ProgressOutput::automatic;
    std::string deck_path;
    std::string error;
};

CliOptions parse_cli(int argc, char* argv[]) {
    CliOptions opt;
    const std::string prog_prefix = "--progress=";
    const std::string dump_prefix = "--dump-config=";
    const std::string ctrl_prefix = "--control-dir=";
    const std::string tel_prefix = "--telemetry-interval=";
    const std::string tel_steps_prefix = "--telemetry-steps=";
    bool telemetry_ms_given = false;
    const std::string live_prefix = "--live-field-interval=";
    const std::string live_stride_prefix = "--live-field-stride=";
    const std::string resume_prefix = "--resume=";
    const std::string save_chk_prefix = "--save-checkpoint=";
    const std::string preview_grid_prefix = "--preview-grid=";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            opt.help = true;
        } else if (arg == "--version") {
            opt.version = true;
        } else if (arg == "--solver-info") {
            opt.solver_info = true;
        } else if (arg == "--validate" || arg == "--parse-only") {
            opt.validate_only = true;
        } else if (arg == "--progress-json") {
            opt.progress = coollbm::app::ProgressOutput::json;
        } else if (arg == "--telemetry") {
            opt.control.emit_telemetry = true;
        } else if (arg.compare(0u, prog_prefix.size(), prog_prefix) == 0) {
            const std::string val = arg.substr(prog_prefix.size());
            if (!coollbm::app::parse_progress_output(val, opt.progress)) {
                opt.error = "unknown --progress value '" + val + "'";
                return opt;
            }
        } else if (arg.compare(0u, dump_prefix.size(), dump_prefix) == 0) {
            opt.dump_config = arg.substr(dump_prefix.size());
            if (opt.dump_config.empty()) {
                opt.error = "--dump-config requires a file path";
                return opt;
            }
        } else if (arg == "--dump-config") {
            if (i + 1 >= argc) {
                opt.error = "--dump-config requires a file path";
                return opt;
            }
            opt.dump_config = argv[++i];
        } else if (arg.compare(0u, ctrl_prefix.size(), ctrl_prefix) == 0) {
            opt.control.control_dir = arg.substr(ctrl_prefix.size());
            if (opt.control.control_dir.empty()) {
                opt.error = "--control-dir requires a directory path";
                return opt;
            }
        } else if (arg == "--control-dir") {
            if (i + 1 >= argc) {
                opt.error = "--control-dir requires a directory path";
                return opt;
            }
            opt.control.control_dir = argv[++i];
        } else if (arg == "--telemetry-steps" || arg.compare(0u, tel_steps_prefix.size(), tel_steps_prefix) == 0) {
            if (arg == "--telemetry-steps" && i + 1 >= argc) {
                opt.error = "--telemetry-steps requires a positive integer";
                return opt;
            }
            const std::string value = arg == "--telemetry-steps" ? argv[++i] : arg.substr(tel_steps_prefix.size());
            const char* end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, opt.control.telemetry_steps);
            if (parsed.ec != std::errc{} || parsed.ptr != end || opt.control.telemetry_steps == 0u) {
                opt.error = "--telemetry-steps requires a positive integer";
                return opt;
            }
            opt.control.emit_telemetry = true;
        } else if (arg.compare(0u, tel_prefix.size(), tel_prefix) == 0) {
            telemetry_ms_given = true;
            try {
                opt.control.telemetry_interval_ms = std::stoull(arg.substr(tel_prefix.size()));
                opt.control.emit_telemetry = true;
            } catch (...) {
                opt.error = "invalid --telemetry-interval value";
                return opt;
            }
        } else if (arg == "--telemetry-interval") {
            telemetry_ms_given = true;
            if (i + 1 >= argc) {
                opt.error = "--telemetry-interval requires milliseconds";
                return opt;
            }
            try {
                opt.control.telemetry_interval_ms = std::stoull(argv[++i]);
                opt.control.emit_telemetry = true;
            } catch (...) {
                opt.error = "invalid --telemetry-interval value";
                return opt;
            }
        } else if (arg.compare(0u, live_prefix.size(), live_prefix) == 0) {
            try {
                opt.control.live_field_interval_ms = std::stoull(arg.substr(live_prefix.size()));
            } catch (...) {
                opt.error = "invalid --live-field-interval value";
                return opt;
            }
        } else if (arg == "--live-field-interval") {
            if (i + 1 >= argc) {
                opt.error = "--live-field-interval requires milliseconds";
                return opt;
            }
            try {
                opt.control.live_field_interval_ms = std::stoull(argv[++i]);
            } catch (...) {
                opt.error = "invalid --live-field-interval value";
                return opt;
            }
        } else if (arg.compare(0u, live_stride_prefix.size(), live_stride_prefix) == 0) {
            try {
                opt.control.live_field_stride = static_cast<std::uint32_t>(std::stoul(arg.substr(live_stride_prefix.size())));
            } catch (...) {
                opt.error = "invalid --live-field-stride value";
                return opt;
            }
        } else if (arg == "--live-field-stride") {
            if (i + 1 >= argc) {
                opt.error = "--live-field-stride requires an integer >= 0";
                return opt;
            }
            try {
                opt.control.live_field_stride = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            } catch (...) {
                opt.error = "invalid --live-field-stride value";
                return opt;
            }
        } else if (arg.compare(0u, resume_prefix.size(), resume_prefix) == 0) {
            opt.control.resume_checkpoint = arg.substr(resume_prefix.size());
            if (opt.control.resume_checkpoint.empty()) {
                opt.error = "--resume requires a checkpoint file path";
                return opt;
            }
        } else if (arg == "--resume") {
            if (i + 1 >= argc) {
                opt.error = "--resume requires a checkpoint file path";
                return opt;
            }
            opt.control.resume_checkpoint = argv[++i];
        } else if (arg.compare(0u, save_chk_prefix.size(), save_chk_prefix) == 0) {
            opt.control.save_checkpoint = arg.substr(save_chk_prefix.size());
            if (opt.control.save_checkpoint.empty()) {
                opt.error = "--save-checkpoint requires a checkpoint file path";
                return opt;
            }
        } else if (arg == "--save-checkpoint") {
            if (i + 1 >= argc) {
                opt.error = "--save-checkpoint requires a checkpoint file path";
                return opt;
            }
            opt.control.save_checkpoint = argv[++i];
        } else if (arg.compare(0u, preview_grid_prefix.size(), preview_grid_prefix) == 0) {
            opt.control.preview_grid_output = arg.substr(preview_grid_prefix.size());
            if (opt.control.preview_grid_output.empty()) {
                opt.error = "--preview-grid requires an output VTK file path";
                return opt;
            }
        } else if (arg == "--preview-grid") {
            if (i + 1 >= argc) {
                opt.error = "--preview-grid requires an output VTK file path";
                return opt;
            }
            opt.control.preview_grid_output = argv[++i];
        } else if (!arg.empty() && arg[0] == '-') {
            opt.error = "unknown option '" + arg + "'";
            return opt;
        } else if (opt.deck_path.empty()) {
            opt.deck_path = arg;
        } else {
            opt.error = "unexpected positional argument '" + arg + "'";
            return opt;
        }
    }
    if (telemetry_ms_given && opt.control.telemetry_steps != 0u) {
        opt.error = "--telemetry-interval and --telemetry-steps are mutually exclusive";
    }
    return opt;
}

} // namespace

int main(int argc, char* argv[]) {
    coollbm::mpi_initialize(&argc, &argv);

    const CliOptions opt = parse_cli(argc, argv);
    if (!opt.error.empty()) {
        if (coollbm::mpi_is_root()) {
            std::cerr << "CoolLBM: " << opt.error << "\n" << usage_text();
        }
        return 2;
    }
    if (opt.help) {
        if (coollbm::mpi_is_root()) std::cout << usage_text();
        return 0;
    }
    if (opt.version) {
        if (coollbm::mpi_is_root()) std::cout << "CoolLBM 4.0.0\n";
        return 0;
    }
    if (opt.solver_info) {
        if (coollbm::mpi_is_root()) std::cout << solver_info_text();
        return 0;
    }
    if (opt.deck_path.empty()) {
        if (coollbm::mpi_is_root()) {
            std::cerr << "CoolLBM: missing <case.coollbm> deck path\n" << usage_text();
        }
        return 2;
    }

    if (opt.progress != coollbm::app::ProgressOutput::automatic) {
        coollbm::app::run_progress().select_output(opt.progress);
    } else if (const char* env_prog = coollbm_getenv("COOLLBM_PROGRESS", "CULBM_PROGRESS")) {
        coollbm::app::ProgressOutput p = coollbm::app::ProgressOutput::automatic;
        if (coollbm::app::parse_progress_output(env_prog, p)) {
            coollbm::app::run_progress().select_output(p);
        }
    }

    print_banner();

    coollbm::generic::CoolLBMDeck deck;
    std::string parse_err;
    if (!coollbm::generic::parse_coollbm_deck(std::filesystem::path(opt.deck_path), deck, parse_err)) {
        if (coollbm::mpi_is_root()) {
            std::cerr << "CoolLBM ERROR: failed to parse deck '" << opt.deck_path << "': " << parse_err << "\n";
        }
        return 2;
    }

    if (coollbm::mpi_is_root()) {
        log_info("Case: " + deck.case_name +
                 " | Units: " + std::string(coollbm::generic::unit_mode_name(deck.unit_mode)) +
                 " | Grid: " + std::to_string(deck.resolved_grid[0]) + "x" +
                 std::to_string(deck.resolved_grid[1]) + "x" + std::to_string(deck.resolved_grid[2]) +
                 " | Steps: " + std::to_string(deck.resolved_steps) +
                 " | Nesting: " + (deck.nesting_enabled ? "on" : "off") +
                 " | Particles: " + (deck.particles.enabled ? "on" : "off"));
    }

    if (!opt.dump_config.empty()) {
        std::string dump_err;
        if (coollbm::mpi_is_root() && !coollbm::generic::write_coollbm_deck_dump(deck, opt.dump_config, dump_err)) {
            std::cerr << "CoolLBM ERROR: " << dump_err << "\n";
            return 1;
        }
        if (coollbm::mpi_is_root()) log_info("Wrote resolved config dump to " + opt.dump_config);
        return 0;
    }

    if (opt.validate_only) {
        if (coollbm::mpi_is_root()) {
            std::cout << coollbm::generic::format_coollbm_deck_dump(deck);
            log_info("Deck validation passed (--validate).");
        }
        return 0;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
#ifdef SIGBREAK
    std::signal(SIGBREAK, handle_signal);
#endif

    std::mutex mu;
    std::condition_variable cv;
    bool finished = false;
    coollbm::generic::RunSummary summary;
    bool ok = false;

    std::thread worker([&]() {
        ok = coollbm::generic::run_coollbm_case(deck, summary, opt.control);
        if (coollbm::mpi_is_distributed()) coollbm::mpi_barrier();
        {
            std::lock_guard<std::mutex> lock(mu);
            finished = true;
        }
        cv.notify_one();
    });

    std::unique_lock<std::mutex> lock(mu);
    while (!finished) {
        lock.unlock();
        coollbm::app::run_progress().poll();
        if (g_pending_signal != 0) {
            coollbm::app::run_progress().abandon("interrupted by signal");
            if (coollbm::mpi_is_distributed()) coollbm::mpi_abort("interrupted by signal");
            std::_Exit(128 + static_cast<int>(g_pending_signal));
        }
        lock.lock();
        cv.wait_for(lock, std::chrono::milliseconds(50), [&]() { return finished; });
    }
    lock.unlock();
    worker.join();

    if (!ok) {
        if (coollbm::mpi_is_root()) {
            std::cerr << "CoolLBM ERROR: " << summary.error << "\n";
        }
        return 1;
    }

    if (coollbm::mpi_is_root()) {
        log_info("CoolLBM completed " + std::to_string(summary.steps_completed) +
                 " step(s) in " + to_string(summary.total_seconds, 3u) + " s (preprocess " +
                 to_string(summary.preprocess_seconds, 3u) + " s, solve " +
                 to_string(summary.solve_seconds, 3u) + " s).");
    }
    return 0;
}
