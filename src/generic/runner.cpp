#include "runner.hpp"
#include "boundary_builder.hpp"
#include "geometry_builder.hpp"
#include "manifest_writer.hpp"
#include "solver_control.hpp"

#include "acoustics.hpp"
#include "app/progress.hpp"
#include "app/run_report.hpp"
#include "box_nesting.hpp"
#include "coollbm_mpi.hpp"
#include "core/core.hpp"
#include "nested_grid_plan.hpp"
#include "nested_runtime.hpp"
#include "nested_solver.hpp"
#include "particle_advection.hpp"
#include "physical_output.hpp"
#include "solver/solver.hpp"
#include "surface_ibm.hpp"
#include "surface_ibm_geometry.hpp"
#include "vk_inlet.hpp"
#include "vtk_output.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>
#include <vector>

namespace coollbm::generic {

namespace {

struct ResolvedGenericProbe {
    std::string name;
    std::uint64_t interval = 1u;
    std::vector<std::array<double, 3>> coords;
    std::vector<ulong> uniform_cells;
    // For nested runs: (level_index, local_cell_index)
    std::vector<std::pair<std::size_t, ulong>> nested_bindings;
    std::vector<double> times;
    std::vector<float> velocities; // interleaved (ux, uy, uz) per point per time
};

std::filesystem::path resolve_output_dir(const CoolLBMDeck& deck) {
    std::filesystem::path out(deck.output_dir);
    if (out.is_relative() && !deck.base_dir.empty()) {
        out = deck.base_dir / out;
    }
    return out;
}

coollbm::acoustics::ScalingInfo build_acoustics_scaling(const CoolLBMDeck& deck) {
    coollbm::acoustics::ScalingInfo sc;
    sc.si_mode = (deck.unit_mode == UnitMode::SI);
    sc.dx_coarse = deck.resolved_dx;
    sc.dt_coarse = deck.resolved_dt;
    sc.rho_phys = sc.si_mode ? deck.density : 1.0;
    sc.rho0_lbm = 1.0;
    sc.compressible_kbc = deck.is_kbc_compressible();
    sc.p0_lbm = sc.compressible_kbc
        ? static_cast<double>(deck.kbc.reference_temperature)
        : (1.0 / 3.0);
    sc.c0_lbm = deck.sound_speed_lbm();
    sc.u_scale = (deck.resolved_dt > 0.0) ? (deck.resolved_dx / deck.resolved_dt) : 1.0;
    sc.p_scale = sc.rho_phys * sc.u_scale * sc.u_scale;
    return sc;
}

void finalize_acoustics_and_record(coollbm::acoustics::AcousticsRuntime* acoustics,
                                   OutputManifestBuilder& manifest,
                                   RunSummary& summary) {
    if (!acoustics) return;
    std::vector<coollbm::acoustics::AcousticArtifact> arts;
    acoustics->finalize(&arts);
    const auto ac_sum = acoustics->summary();
    summary.acoustics_samples = ac_sum.samples_recorded;
    summary.acoustics_fwh_panels = ac_sum.fwh_panel_count;
    summary.acoustics_max_mic_oaspl_db = ac_sum.max_mic_oaspl_db;
    summary.acoustics_max_fwh_oaspl_db = ac_sum.max_fwh_oaspl_db;
    if (coollbm::mpi_is_root()) {
        for (const auto& a : arts) {
            ManifestArtifact ma;
            ma.category = a.category;
            ma.format = a.format;
            ma.relative_path = a.path;
            ma.step = a.step;
            ma.time_s = a.time_s;
            ma.dimensions = a.dimensions;
            ma.origin = a.origin;
            ma.spacing = a.spacing;
            if (a.category == "acoustics_field_vtk") {
                const std::string p_unit = "Pa";
                ma.quantities = {
                    {"p_fluct", "point", 1u, p_unit},
                    {"p_mean", "point", 1u, p_unit},
                    {"p_rms", "point", 1u, p_unit},
                    {"OASPL_dB", "point", 1u, "dB"}
                };
            }
            manifest.record(std::move(ma));
        }
        log_info("Acoustics finalized: samples=" + std::to_string(ac_sum.samples_recorded) +
                 ", mics=" + std::to_string(ac_sum.microphone_count) +
                 ", fwh_panels=" + std::to_string(ac_sum.fwh_panel_count) +
                 ", fwh_observers=" + std::to_string(ac_sum.fwh_observer_count) +
                 ", c0=" + std::to_string(ac_sum.effective_sound_speed));
    }
}

std::string format_step_suffix(const std::uint64_t step) {
    std::ostringstream ss;
    ss << std::setw(9) << std::setfill('0') << step;
    return ss.str();
}

std::vector<ManifestQuantity> field_manifest_quantities(const CoolLBMDeck& deck) {
    const bool si = (deck.unit_mode == UnitMode::SI);
    std::vector<ManifestQuantity> qtys = {
        {"velocity", "point", 3u, si ? "m/s" : "lu/ts"},
        {"rho", "point", 1u, si ? "kg/m^3" : "lbm"},
        {"flags", "point", 1u, ""}
    };
    if (deck.thermal_enabled) {
        qtys.push_back({"temperature", "point", 1u, si ? "K" : "lbm"});
    }
    return qtys;
}

std::vector<ManifestQuantity> avg_manifest_quantities(const CoolLBMDeck& deck) {
    const bool si = (deck.unit_mode == UnitMode::SI);
    std::vector<ManifestQuantity> qtys = {
        {"u_avg", "point", 3u, si ? "m/s" : "lu/ts"},
        {"rho_avg", "point", 1u, si ? "kg/m^3" : "lbm"},
        {"fluid", "point", 1u, ""}
    };
    if (deck.thermal_enabled) qtys.push_back({"T_avg", "point", 1u, si ? "K" : "lbm"});
    if (deck.statistics_turbulence.tke) qtys.push_back({"tke", "point", 1u, si ? "m^2/s^2" : "lbm"});
    if (deck.statistics_turbulence.ti) qtys.push_back({"TI", "point", 1u, ""});
    if (deck.statistics_turbulence.tls) qtys.push_back({"TLS", "point", 1u, si ? "m" : "lu"});
    return qtys;
}

void write_probe_csvs(const std::filesystem::path& output_dir,
                      const std::string& prefix,
                      const std::vector<ResolvedGenericProbe>& probes,
                      OutputManifestBuilder* manifest = nullptr,
                      const std::uint64_t step = 0u,
                      const double time_s = 0.0) {
    if (!coollbm::mpi_is_root() || probes.empty()) return;
    const std::filesystem::path probe_dir = output_dir / "probes";
    std::filesystem::create_directories(probe_dir);
    for (const ResolvedGenericProbe& p : probes) {
        const std::filesystem::path file = probe_dir / (prefix + "_" + p.name + ".csv");
        std::ofstream out(file, std::ios::out | std::ios::trunc);
        if (!out.is_open()) continue;
        out << std::setprecision(10);
        out << "time,point_index,x,y,z,ux,uy,uz\n";
        const std::size_t npts = p.coords.size();
        for (std::size_t ti = 0u; ti < p.times.size(); ++ti) {
            for (std::size_t pi = 0u; pi < npts; ++pi) {
                const std::size_t base = (ti * npts + pi) * 3u;
                out << p.times[ti] << ',' << pi << ','
                    << p.coords[pi][0] << ',' << p.coords[pi][1] << ',' << p.coords[pi][2] << ','
                    << p.velocities[base] << ',' << p.velocities[base + 1u] << ',' << p.velocities[base + 2u] << '\n';
            }
        }
        if (manifest) {
            ManifestArtifact art;
            art.category = "probe_csv";
            art.format = "csv";
            art.relative_path = file.string();
            art.step = step;
            art.time_s = time_s;
            manifest->record(std::move(art));
        }
    }
}

std::string write_physical_field_products(const CoolLBMDeck& deck,
                                          const coollbm::PhysicalGridView& full_view,
                                          const std::filesystem::path& output_dir,
                                          const std::uint64_t step,
                                          std::vector<ManifestArtifact>* recorded_artifacts = nullptr,
                                          const std::string& category = "instantaneous") {
    if (!coollbm::mpi_is_root()) return {};
    coollbm::OwnedPhysicalGrid cropped_storage;
    const coollbm::PhysicalGridView* active_view = &full_view;
    if (deck.output_clip_enabled || deck.output_stride > 1u) {
        coollbm::PhysicalGridCrop crop;
        crop.enabled = deck.output_clip_enabled;
        crop.min_corner = deck.output_clip_min;
        crop.max_corner = deck.output_clip_max;
        crop.stride = std::max<std::uint32_t>(1u, deck.output_stride);
        std::string crop_err;
        if (coollbm::extract_physical_grid_roi(full_view, crop, cropped_storage, crop_err)) {
            active_view = &cropped_storage.view;
        } else {
            log_warning("3D ROI crop skipped (" + crop_err + "); exporting full domain.");
        }
    }
    const coollbm::PhysicalGridView& view = *active_view;
    const std::string suffix = format_step_suffix(step);
    const double time_s = static_cast<double>(step) * deck.resolved_dt;
    const auto qtys = field_manifest_quantities(deck);
    std::string io_err;
    std::string primary_path;
    auto record_art = [&](const std::string& fmt, const std::string& path) {
        if (primary_path.empty() && (fmt == "vtkhdf" || fmt == "vtk")) {
            primary_path = path;
        }
        if (!recorded_artifacts) return;
        ManifestArtifact art;
        art.category = category;
        art.format = fmt;
        art.relative_path = path;
        art.step = step;
        art.time_s = time_s;
        art.dimensions = {view.nx, view.ny, view.output_nz()};
        art.origin = {view.origin_x, view.origin_y, view.origin_z};
        art.spacing = view.spacing_x;
        art.quantities = qtys;
        recorded_artifacts->push_back(std::move(art));
    };
    if (deck.output_vtk) {
        const std::filesystem::path dir = output_dir / "vtk";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::string path = (dir / (deck.output_prefix + "_" + suffix + ".vtk")).string();
        if (!ec && coollbm::write_global_structured_vtk(path, view, io_err)) {
            log_info("Saved VTK field: " + path);
            record_art("vtk", path);
        } else {
            log_warning("Failed to write VTK field: " + (ec ? ec.message() : io_err));
        }
    }
    if (deck.output_vtkhdf) {
        const std::filesystem::path dir = output_dir / "vtk";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::string path = (dir / (deck.output_prefix + "_" + suffix + ".vtkhdf")).string();
        if (!ec && coollbm::write_global_structured_vtkhdf(path, view, io_err)) {
            log_info("Saved VTKHDF field: " + path);
            record_art("vtkhdf", path);
        } else {
            log_warning("Failed to write VTKHDF field: " + (ec ? ec.message() : io_err));
        }
    }
    if (deck.output_netcdf) {
        const std::filesystem::path dir = output_dir / "netcdf";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::string path = (dir / (deck.output_prefix + "_" + suffix + ".nc")).string();
        if (!ec && coollbm::write_global_structured_netcdf(path, view, io_err)) {
            log_info("Saved NetCDF field: " + path);
            record_art("netcdf", path);
        } else {
            log_warning("Failed to write NetCDF field: " + (ec ? ec.message() : io_err));
        }
    }
    return primary_path;
}

std::uint32_t resolve_live_preview_stride(const std::uint64_t cell_count,
                                          const std::uint32_t requested_stride) {
    if (requested_stride >= 1u) return std::min<std::uint32_t>(requested_stride, 16u);
    if (cell_count > 48000000ull) return 4u;
    if (cell_count > 6000000ull) return 2u;
    return 1u;
}

std::string write_atomic_live_preview_vtk(const coollbm::PhysicalGridView& full_view,
                                          const std::filesystem::path& output_dir,
                                          const int slot_index,
                                          const std::uint32_t stride) {
    if (!coollbm::mpi_is_root()) return {};
    const std::filesystem::path live_dir = output_dir / ".live";
    std::error_code ec;
    std::filesystem::create_directories(live_dir, ec);
    const std::filesystem::path final_path =
        live_dir / ("live_slot_" + std::to_string(slot_index & 1) + ".vtk");
    const std::filesystem::path tmp_path =
        live_dir / ("live_slot_" + std::to_string(slot_index & 1) + ".vtk.tmp");

    coollbm::OwnedPhysicalGrid strided_storage;
    const coollbm::PhysicalGridView* view_to_write = &full_view;
    std::string io_err;
    if (stride > 1u) {
        coollbm::PhysicalGridCrop crop;
        crop.enabled = false;
        crop.stride = stride;
        if (coollbm::extract_physical_grid_roi(full_view, crop, strided_storage, io_err)) {
            view_to_write = &strided_storage.view;
        }
    }
    if (!coollbm::write_global_structured_vtk(tmp_path.string(), *view_to_write, io_err)) {
        std::filesystem::remove(tmp_path, ec);
        return {};
    }
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(final_path, ec);
        ec.clear();
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return {};
        }
    }
    return final_path.string();
}

struct CheckpointFileHeader {
    char magic[8] = {'C', 'L', 'B', 'M', 'C', 'H', 'K', '1'};
    std::uint32_t version = 1u;
    std::uint32_t num_levels = 1u;
    std::uint64_t step = 0u;
    double time_s = 0.0;
    std::uint32_t base_nx = 0u;
    std::uint32_t base_ny = 0u;
    std::uint32_t base_nz = 0u;
    std::uint32_t mpi_rank = 0u;
    std::uint32_t mpi_size = 1u;
    std::uint32_t reserved = 0u;
    std::uint64_t reserved2 = 0u;
};

std::filesystem::path resolve_rank_checkpoint_path(const std::filesystem::path& base_path) {
    if (!coollbm::mpi_is_distributed()) return base_path;
    const std::string ext = base_path.extension().string();
    const std::string stem = base_path.stem().string();
    return base_path.parent_path() / (stem + ".r" + std::to_string(coollbm::mpi_rank()) + ext);
}

bool write_checkpoint_file(const std::filesystem::path& base_path,
                           const std::vector<coollbm::solver::Solver*>& solvers,
                           const std::uint64_t step,
                           const double time_s,
                           const std::uint32_t base_nx,
                           const std::uint32_t base_ny,
                           const std::uint32_t base_nz,
                           std::string& error) {
    if (base_path.empty() || solvers.empty()) return false;
    const std::filesystem::path final_path = resolve_rank_checkpoint_path(base_path);
    std::error_code ec;
    if (final_path.has_parent_path()) {
        std::filesystem::create_directories(final_path.parent_path(), ec);
    }
    const std::filesystem::path tmp_path = final_path.string() + ".tmp";
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::out | std::ios::trunc);
        if (!out.is_open()) {
            error = "Unable to open checkpoint file for writing: " + tmp_path.string();
            return false;
        }
        CheckpointFileHeader hdr;
        hdr.num_levels = static_cast<std::uint32_t>(solvers.size());
        hdr.step = step;
        hdr.time_s = time_s;
        hdr.base_nx = base_nx;
        hdr.base_ny = base_ny;
        hdr.base_nz = base_nz;
        hdr.mpi_rank = static_cast<std::uint32_t>(coollbm::mpi_rank());
        hdr.mpi_size = static_cast<std::uint32_t>(coollbm::mpi_size());
        out.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
        if (!out.good()) {
            error = "Failed to write checkpoint file header.";
            return false;
        }
        for (coollbm::solver::Solver* s : solvers) {
            if (!s || !s->write_checkpoint_block(out, error)) {
                out.close();
                std::filesystem::remove(tmp_path, ec);
                return false;
            }
        }
        out.flush();
        if (!out.good()) {
            error = "Failed to flush checkpoint file.";
            out.close();
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(final_path, ec);
        ec.clear();
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            error = "Failed to atomically commit checkpoint file: " + final_path.string();
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    return true;
}

bool copy_checkpoint_file_atomic(const std::filesystem::path& src_base,
                                 const std::filesystem::path& dst_base,
                                 std::string& error) {
    const std::filesystem::path src = resolve_rank_checkpoint_path(src_base);
    const std::filesystem::path dst = resolve_rank_checkpoint_path(dst_base);
    std::error_code ec;
    if (std::filesystem::equivalent(src, dst, ec) && !ec) {
        return true;
    }
    ec.clear();
    if (dst.has_parent_path()) {
        std::filesystem::create_directories(dst.parent_path(), ec);
    }
    const std::filesystem::path tmp = dst.string() + ".tmp";
    std::filesystem::copy_file(src, tmp, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        error = "Failed to copy checkpoint file: " + ec.message();
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::filesystem::remove(dst, ec);
        ec.clear();
        std::filesystem::rename(tmp, dst, ec);
        if (ec) {
            error = "Failed to commit copied checkpoint file: " + ec.message();
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    return true;
}

std::uint32_t select_initial_auto_chk_slot(const std::filesystem::path& output_dir,
                                           const std::uint32_t keep,
                                           const std::filesystem::path& resume_checkpoint) {
    if (keep <= 1u) return 0u;
    std::uint32_t chosen = 0u;
    bool have_oldest = false;
    std::filesystem::file_time_type oldest_time{};
    for (std::uint32_t i = 0u; i < keep; ++i) {
        const std::filesystem::path candidate =
            output_dir / "checkpoints" / ("auto_" + std::to_string(i) + ".clbmchk");
        std::error_code ec;
        if (!resume_checkpoint.empty() && std::filesystem::equivalent(candidate, resume_checkpoint, ec) && !ec) {
            continue;
        }
        ec.clear();
        if (!std::filesystem::is_regular_file(candidate, ec) || ec) {
            return i;
        }
        const auto mtime = std::filesystem::last_write_time(candidate, ec);
        if (!ec && (!have_oldest || mtime < oldest_time)) {
            have_oldest = true;
            oldest_time = mtime;
            chosen = i;
        }
    }
    return chosen;
}

bool read_checkpoint_file(const std::filesystem::path& base_path,
                          const std::vector<coollbm::solver::Solver*>& solvers,
                          std::uint64_t& restored_step_out,
                          std::string& error) {
    const std::filesystem::path path = resolve_rank_checkpoint_path(base_path);
    std::ifstream in(path, std::ios::binary | std::ios::in);
    if (!in.is_open()) {
        error = "Checkpoint file not found: " + path.string();
        return false;
    }
    CheckpointFileHeader hdr;
    in.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    if (!in.good() || std::memcmp(hdr.magic, "CLBMCHK1", 8) != 0 || hdr.version != 1u) {
        error = "Unrecognized or corrupted CoolLBM checkpoint file: " + path.string();
        return false;
    }
    if (hdr.num_levels != static_cast<std::uint32_t>(solvers.size())) {
        error = "Checkpoint nesting level count does not match current case.";
        return false;
    }
    if (hdr.mpi_rank != static_cast<std::uint32_t>(coollbm::mpi_rank()) ||
        hdr.mpi_size != static_cast<std::uint32_t>(coollbm::mpi_size())) {
        error = "Checkpoint MPI rank layout does not match current execution.";
        return false;
    }
    for (std::size_t idx = 0u; idx < solvers.size(); ++idx) {
        coollbm::solver::Solver* s = solvers[idx];
        ulong level_step = 0u;
        if (!s || !s->read_checkpoint_block(in, level_step, error)) {
            return false;
        }
        const std::uint64_t expected_step = hdr.step * (1ull << idx);
        if (static_cast<std::uint64_t>(level_step) != expected_step) {
            error = "Checkpoint level " + std::to_string(idx) + " step mismatch (" +
                    std::to_string(level_step) + " vs expected " + std::to_string(expected_step) + ").";
            return false;
        }
    }
    restored_step_out = hdr.step;
    return true;
}

struct LiveMonitorHistoryState {
    static constexpr const char* kCsvHeader =
        "step,time_s,mlups,bandwidth_gbs,max_u,mean_u,rms_u,max_mach,"
        "residual_u,residual_rho,residual_ke,residual_temp,"
        "kinetic_energy,mean_kinetic_energy,fluid_mass,mean_rho,rho_dev_rms,"
        "mean_temp,min_temp,max_temp,thermal_energy,"
        "force_x,force_y,force_z,force_mag,torque_x,torque_y,torque_z,"
        "cd,cl,cs,cm_x,cm_y,cm_z,"
        "ibm_rms_slip,ibm_max_slip,mean_nu_t_ratio,max_nu_t_ratio";

    static constexpr const char* kBreakdownCsvHeader =
        "step,time_s,force_x,force_y,force_z,torque_x,torque_y,torque_z,"
        "force_p_x,force_p_y,force_p_z,torque_p_x,torque_p_y,torque_p_z,"
        "force_f_x,force_f_y,force_f_z,torque_f_x,torque_f_y,torque_f_z,"
        "force_m_x,force_m_y,force_m_z,torque_m_x,torque_m_y,torque_m_z,"
        "wm_mean_alpha,wm_mean_yplus,wm_area_si,wm_cell_count,"
        "force_gap_x,force_gap_y,force_gap_z,torque_gap_x,torque_gap_y,torque_gap_z";

    double prev_mean_u = -1.0;
    double prev_mean_rho = -1.0;
    double prev_ke = -1.0;
    double prev_mean_temp = 0.0;
    bool has_prev_temp = false;
    std::ofstream csv;
    std::filesystem::path csv_path;
    std::ofstream breakdown_csv;
    std::filesystem::path breakdown_path;

    void open(const std::filesystem::path& output_dir,
              const std::string& prefix,
              const bool append_existing = false,
              const std::uint64_t resume_step = 0u) {
        if (!coollbm::mpi_is_root()) return;
        const std::filesystem::path mdir = output_dir / "monitors";
        std::error_code ec;
        std::filesystem::create_directories(mdir, ec);
        csv_path = mdir / (prefix + "_monitors.csv");
        breakdown_path = mdir / (prefix + "_force_breakdown.csv");
        const bool existing_nonempty =
            append_existing && std::filesystem::is_regular_file(csv_path, ec) && !ec &&
            std::filesystem::file_size(csv_path, ec) > 0u && !ec;
        if (existing_nonempty) {
            std::ifstream in(csv_path, std::ios::in);
            std::string first_line;
            bool header_matches = false;
            std::vector<std::string> kept_lines;
            if (in.is_open() && std::getline(in, first_line)) {
                while (!first_line.empty() && (first_line.back() == '\r' || first_line.back() == '\n')) {
                    first_line.pop_back();
                }
                if (first_line == kCsvHeader) {
                    header_matches = true;
                    kept_lines.push_back(first_line);
                    std::string row;
                    while (std::getline(in, row)) {
                        while (!row.empty() && (row.back() == '\r' || row.back() == '\n')) {
                            row.pop_back();
                        }
                        if (row.empty()) continue;
                        const std::size_t comma = row.find(',');
                        if (comma == std::string::npos) continue;
                        try {
                            const std::uint64_t row_step = std::stoull(row.substr(0u, comma));
                            if (resume_step == 0u || row_step <= resume_step) {
                                kept_lines.push_back(std::move(row));
                            }
                        } catch (...) {
                            continue;
                        }
                    }
                }
            }
            in.close();
            if (header_matches) {
                std::ofstream rewrite(csv_path, std::ios::out | std::ios::trunc);
                if (rewrite.is_open()) {
                    for (const auto& ln : kept_lines) rewrite << ln << '\n';
                    rewrite.close();
                }
                csv.open(csv_path, std::ios::out | std::ios::app);
                if (csv.is_open()) {
                    csv << std::setprecision(10);
                }
                return;
            }
            // Legacy/incompatible header: archive old file and start cleanly with current schema.
            std::filesystem::path backup = csv_path;
            backup += ".legacy";
            std::filesystem::rename(csv_path, backup, ec);
        }
        csv.open(csv_path, std::ios::out | std::ios::trunc);
        if (csv.is_open()) {
            csv << std::setprecision(10);
            csv << kCsvHeader << '\n';
        }
    }

    void append(const LiveTelemetrySample& s) {
        if (!csv.is_open()) return;
        csv << s.step << ',' << s.time_s << ',' << s.mlups << ',' << s.bandwidth_gbs << ','
            << s.max_u << ',' << s.mean_u << ',' << s.rms_u << ',' << s.max_mach << ','
            << s.residual_u << ',' << s.residual_rho << ',' << s.residual_ke << ',' << s.residual_temp << ','
            << s.kinetic_energy << ',' << s.mean_kinetic_energy << ',' << s.fluid_mass << ','
            << s.mean_rho << ',' << s.rho_dev_rms << ','
            << s.mean_temp << ',' << s.min_temp << ',' << s.max_temp << ',' << s.thermal_energy << ','
            << s.force_x << ',' << s.force_y << ',' << s.force_z << ',' << s.force_mag << ','
            << s.torque_x << ',' << s.torque_y << ',' << s.torque_z << ','
            << s.cd << ',' << s.cl << ',' << s.cs << ',' << s.cm_x << ',' << s.cm_y << ',' << s.cm_z << ','
            << s.ibm_rms_slip << ',' << s.ibm_max_slip << ','
            << s.mean_nu_t_ratio << ',' << s.max_nu_t_ratio << '\n';
        csv.flush();
        if (s.has_force_breakdown && coollbm::mpi_is_root() && !breakdown_path.empty()) {
            if (!breakdown_csv.is_open()) {
                breakdown_csv.open(breakdown_path, std::ios::out | std::ios::trunc);
                if (breakdown_csv.is_open()) {
                    breakdown_csv << std::setprecision(10);
                    breakdown_csv << kBreakdownCsvHeader;
                    if (s.has_raw_friction)
                        breakdown_csv << ",force_f_raw_x,force_f_raw_y,force_f_raw_z,torque_f_raw_x,torque_f_raw_y,torque_f_raw_z";
                    if (s.has_wall_gap_terms) {
                        for (const char* term : {"weight", "tangent", "normal", "neq"})
                            for (const char* load : {"force", "torque"})
                                for (char axis : {'x', 'y', 'z'})
                                    breakdown_csv << ',' << load << "_gap_" << term << '_' << axis;
                        breakdown_csv << ",force_p_mid_x,force_p_mid_y,force_p_mid_z,torque_p_mid_x,torque_p_mid_y,torque_p_mid_z";
                        for (const char* term : {"p", "adv", "flux"})
                            for (const char* load : {"force", "torque"})
                                for (char axis : {'x', 'y', 'z'})
                                    breakdown_csv << ',' << load << "_cv_" << term << '_' << axis;
                        breakdown_csv << ",momentum_cv_x,momentum_cv_y,momentum_cv_z"
                                      << ",angular_momentum_cv_x,angular_momentum_cv_y,angular_momentum_cv_z";
                    }
                    breakdown_csv << '\n';
                }
            }
            if (breakdown_csv.is_open()) {
                breakdown_csv << s.step << ',' << s.time_s << ','
                              << s.force_x << ',' << s.force_y << ',' << s.force_z << ','
                              << s.torque_x << ',' << s.torque_y << ',' << s.torque_z << ','
                              << s.force_pressure_x << ',' << s.force_pressure_y << ',' << s.force_pressure_z << ','
                              << s.torque_pressure_x << ',' << s.torque_pressure_y << ',' << s.torque_pressure_z << ','
                              << s.force_friction_x << ',' << s.force_friction_y << ',' << s.force_friction_z << ','
                              << s.torque_friction_x << ',' << s.torque_friction_y << ',' << s.torque_friction_z << ','
                              << s.force_mem_x << ',' << s.force_mem_y << ',' << s.force_mem_z << ','
                              << s.torque_mem_x << ',' << s.torque_mem_y << ',' << s.torque_mem_z << ','
                              << s.wm_mean_alpha << ',' << s.wm_mean_yplus << ','
                              << s.wm_area_si << ',' << s.wm_cell_count;
                for (double value : s.wall_gap) breakdown_csv << ',' << value;
                if (s.has_raw_friction) for (double value : s.raw_friction) breakdown_csv << ',' << value;
                if (s.has_wall_gap_terms) {
                    for (const auto& term : s.wall_gap_terms)
                        for (double value : term) breakdown_csv << ',' << value;
                    for (double value : s.wall_midpoint_pressure) breakdown_csv << ',' << value;
                    for (const auto& term : s.wall_control_volume)
                        for (double value : term) breakdown_csv << ',' << value;
                }
                breakdown_csv << '\n';
                breakdown_csv.flush();
            }
        }
    }

    void finalize(OutputManifestBuilder& manifest, const std::uint64_t step, const double time_s) {
        if (breakdown_csv.is_open()) {
            breakdown_csv.close();
        }
        if (!csv.is_open()) return;
        csv.close();
        if (!coollbm::mpi_is_root() || csv_path.empty()) return;
        ManifestArtifact art;
        art.category = "monitors_csv";
        art.format = "csv";
        art.relative_path = csv_path.string();
        art.step = step;
        art.time_s = time_s;
        manifest.record(std::move(art));
    }
};

struct AeroReferenceBasis {
    double q_inf_area = 1.0;
    double q_inf_area_len = 1.0;
    std::array<double, 3> drag_dir = {1.0, 0.0, 0.0};
    std::array<double, 3> lift_dir = {0.0, 0.0, 1.0};
    std::array<double, 3> side_dir = {0.0, 1.0, 0.0};
    std::array<double, 3> moment_center = {0.0, 0.0, 0.0};
};

AeroReferenceBasis build_aero_reference(const CoolLBMDeck& deck, const BuiltGeometrySet& geometries) {
    AeroReferenceBasis b;
    auto normalize = [](std::array<double, 3> v, const std::array<double, 3>& fallback) {
        const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (n > 1.0e-12) return std::array<double, 3>{v[0] / n, v[1] / n, v[2] / n};
        return fallback;
    };
    b.drag_dir = normalize(deck.aero_flow_dir, {1.0, 0.0, 0.0});
    // Gram-Schmidt orthogonalize lift_dir against drag_dir so Cl and side_dir remain well-defined
    // even for pitched inflow or nearly-collinear user inputs.
    const std::array<double, 3> lift_raw = deck.aero_lift_dir;
    const double dot_ld = lift_raw[0] * b.drag_dir[0] + lift_raw[1] * b.drag_dir[1] + lift_raw[2] * b.drag_dir[2];
    const std::array<double, 3> lift_perp = {
        lift_raw[0] - dot_ld * b.drag_dir[0],
        lift_raw[1] - dot_ld * b.drag_dir[1],
        lift_raw[2] - dot_ld * b.drag_dir[2]
    };
    const double lift_norm = std::sqrt(lift_perp[0] * lift_perp[0] +
                                       lift_perp[1] * lift_perp[1] +
                                       lift_perp[2] * lift_perp[2]);
    if (lift_norm > 1.0e-9) {
        b.lift_dir = {lift_perp[0] / lift_norm, lift_perp[1] / lift_norm, lift_perp[2] / lift_norm};
    } else {
        const std::array<double, 3> fb = (std::fabs(b.drag_dir[2]) < 0.9)
            ? std::array<double, 3>{0.0, 0.0, 1.0}
            : std::array<double, 3>{0.0, 1.0, 0.0};
        const double df = fb[0] * b.drag_dir[0] + fb[1] * b.drag_dir[1] + fb[2] * b.drag_dir[2];
        b.lift_dir = normalize({
            fb[0] - df * b.drag_dir[0],
            fb[1] - df * b.drag_dir[1],
            fb[2] - df * b.drag_dir[2]
        }, {0.0, 0.0, 1.0});
    }
    // side = lift x drag (right-handed orthonormal triad)
    b.side_dir = normalize({
        b.lift_dir[1] * b.drag_dir[2] - b.lift_dir[2] * b.drag_dir[1],
        b.lift_dir[2] * b.drag_dir[0] - b.lift_dir[0] * b.drag_dir[2],
        b.lift_dir[0] * b.drag_dir[1] - b.lift_dir[1] * b.drag_dir[0]
    }, {0.0, 1.0, 0.0});
    b.moment_center = deck.aero_moment_center;

    double ref_area = deck.aero_ref_area;
    if (!(ref_area > 0.0)) {
        const Mesh* ref_mesh = geometries.combined_ibm_mesh_lu ? geometries.combined_ibm_mesh_lu.get()
                                                               : geometries.combined_solid_mesh_lu.get();
        if (ref_mesh) {
            const double dx = (deck.unit_mode == UnitMode::SI) ? deck.resolved_dx : 1.0;
            const double lx = std::max(dx, static_cast<double>(ref_mesh->pmax.x - ref_mesh->pmin.x) * dx);
            const double ly = std::max(dx, static_cast<double>(ref_mesh->pmax.y - ref_mesh->pmin.y) * dx);
            const double lz = std::max(dx, static_cast<double>(ref_mesh->pmax.z - ref_mesh->pmin.z) * dx);
            // Projected frontal bounding area along drag direction
            ref_area = std::fabs(b.drag_dir[0]) * (ly * lz) +
                       std::fabs(b.drag_dir[1]) * (lx * lz) +
                       std::fabs(b.drag_dir[2]) * (lx * ly);
        }
        if (!(ref_area > 0.0)) ref_area = 1.0;
    }
    const double u_ref = (deck.unit_mode == UnitMode::SI)
        ? std::max(1.0e-6, deck.reference_velocity)
        : std::max(1.0e-6, deck.lbm_reference_velocity);
    const double q_inf = 0.5 * std::max(1.0e-9, deck.density) * u_ref * u_ref;
    const double ref_len = (deck.aero_ref_length > 1.0e-9) ? deck.aero_ref_length : 1.0;
    b.q_inf_area = std::max(1.0e-12, q_inf * ref_area);
    b.q_inf_area_len = std::max(1.0e-12, b.q_inf_area * ref_len);
    return b;
}

// Single-threaded bounded-depth background I/O worker. HDF5 is not compiled
// with H5_HAVE_THREADSAFE, so all snapshot file writes run serially on this
// one dedicated thread while the GPU advances subsequent steps concurrently.
class SnapshotIoWorker {
public:
    SnapshotIoWorker() = default;
    SnapshotIoWorker(const SnapshotIoWorker&) = delete;
    SnapshotIoWorker& operator=(const SnapshotIoWorker&) = delete;
    ~SnapshotIoWorker() { stop(); }

    bool is_busy() {
        std::lock_guard<std::mutex> lock(mutex_);
        return busy_ || static_cast<bool>(pending_job_);
    }

    void submit(std::function<void(std::vector<ManifestArtifact>&)> job) {
        ensure_started();
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&]() { return !pending_job_ && !busy_; });
        pending_job_ = std::move(job);
        cv_.notify_all();
    }

    void drain(OutputManifestBuilder& manifest) {
        std::vector<ManifestArtifact> completed;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&]() { return !pending_job_ && !busy_; });
            completed.swap(artifacts_);
        }
        for (auto& art : completed) {
            manifest.record(std::move(art));
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!started_) return;
            stopping_ = true;
            cv_.notify_all();
        }
        if (worker_.joinable()) worker_.join();
        started_ = false;
        stopping_ = false;
    }

private:
    void ensure_started() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (started_) return;
        started_ = true;
        stopping_ = false;
        worker_ = std::thread([this]() { run_loop(); });
    }

    void run_loop() {
        for (;;) {
            std::function<void(std::vector<ManifestArtifact>&)> job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [&]() { return stopping_ || static_cast<bool>(pending_job_); });
                if (!pending_job_ && stopping_) break;
                job = std::move(pending_job_);
                pending_job_ = nullptr;
                busy_ = true;
            }
            std::vector<ManifestArtifact> local_arts;
            if (job) {
                try {
                    job(local_arts);
                } catch (const std::exception& ex) {
                    log_warning(std::string("Background snapshot I/O failed: ") + ex.what());
                } catch (...) {
                    log_warning("Background snapshot I/O failed with unknown error.");
                }
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (auto& a : local_arts) artifacts_.push_back(std::move(a));
                busy_ = false;
                cv_.notify_all();
            }
        }
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread worker_;
    bool started_ = false;
    bool stopping_ = false;
    bool busy_ = false;
    std::function<void(std::vector<ManifestArtifact>&)> pending_job_;
    std::vector<ManifestArtifact> artifacts_;
};

void compute_statistics_window(const CoolLBMDeck& deck,
                               std::uint64_t& start_step,
                               std::uint64_t& window_steps) {
    start_step = 0u;
    window_steps = 0u;
    if (!deck.statistics_enabled || deck.resolved_steps == 0u) return;
    if (deck.has_statistics_start_step) {
        start_step = std::clamp<std::uint64_t>(deck.statistics_start_step, 1u, deck.resolved_steps);
        window_steps = deck.resolved_steps - start_step + 1u;
        if (deck.statistics_window_steps > 0u) {
            window_steps = std::min(window_steps, deck.statistics_window_steps);
        }
    } else if (deck.statistics_window_steps > 0u) {
        window_steps = std::min(deck.statistics_window_steps, deck.resolved_steps);
        start_step = deck.resolved_steps - window_steps + 1u;
    } else {
        // Default: average over second half of run
        start_step = deck.resolved_steps / 2u + 1u;
        window_steps = deck.resolved_steps - start_step + 1u;
    }
}

struct StepSyncDecision {
    std::uint8_t telemetry_now = 0u;
    std::uint8_t eval_monitor_now = 0u;
    std::uint8_t live_preview_now = 0u;
};

StepSyncDecision broadcast_step_decision(const StepSyncDecision& root_decision) {
    StepSyncDecision out = root_decision;
    if (coollbm::mpi_is_distributed()) {
        coollbm::mpi_broadcast_simulation_bytes(&out, sizeof(out), 0);
    }
    return out;
}

std::uint64_t mpi_decision_stride() {
    if (!coollbm::mpi_is_distributed()) return 1u;
    const char* env = std::getenv("COOLLBM_MPI_DECISION_STRIDE");
    if (env != nullptr && *env != '\0') {
        try {
            const long long v = std::stoll(env);
            if (v >= 1) return static_cast<std::uint64_t>(v);
        } catch (...) {}
    }
    return 32u;
}

bool broadcast_root_bool(const bool root_val) {
    std::uint8_t v = root_val ? 1u : 0u;
    if (coollbm::mpi_is_distributed()) {
        coollbm::mpi_broadcast_simulation_bytes(&v, sizeof(v), 0);
    }
    return v != 0u;
}

void apply_global_solver_features(const CoolLBMDeck& deck) {
    vtk_origin_shift = float3(0.0f);
    const bool comp_kbc = deck.is_kbc_compressible();
    if (deck.unit_mode == UnitMode::SI) {
        if (comp_kbc) {
            units.set_m_kg_s_K(
                static_cast<float>(deck.resolved_grid[1]),
                static_cast<float>(deck.lbm_reference_velocity),
                1.0f,
                static_cast<float>(deck.kbc.reference_temperature),
                static_cast<float>(deck.resolved_grid[1] * deck.resolved_dx),
                static_cast<float>(deck.reference_velocity),
                static_cast<float>(deck.density),
                static_cast<float>(deck.reference_temperature));
            units.set_temperature_reference(
                static_cast<float>(deck.kbc.reference_temperature),
                static_cast<float>(deck.reference_temperature));
        } else {
            units.set_m_kg_s_K(
                static_cast<float>(deck.resolved_grid[1]),
                static_cast<float>(deck.lbm_reference_velocity),
                1.0f, 1.0f,
                static_cast<float>(deck.resolved_grid[1] * deck.resolved_dx),
                static_cast<float>(deck.reference_velocity),
                static_cast<float>(deck.density),
                static_cast<float>(deck.temperature_scale));
            units.set_temperature_reference(1.0f, static_cast<float>(deck.reference_temperature));
        }
    } else {
        units.set_m_kg_s_K(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        const float amb_T = static_cast<float>(deck.ambient_temperature_lbm());
        units.set_temperature_reference(amb_T, amb_T);
    }

    if (!set_momentum_lattice(deck.velocity_set)) {
        throw std::runtime_error("failed to select momentum velocity set");
    }
    if (!set_collision_operator(deck.collision)) {
        throw std::runtime_error("failed to select collision operator");
    }
    if (!set_trt_magic_parameter(static_cast<float>(deck.trt_magic))) {
        throw std::runtime_error("invalid TRT magic parameter");
    }
    if (!set_mrt_relaxation_rates(deck.mrt_rates)) {
        throw std::runtime_error("invalid MRT relaxation rates");
    }
    if (!set_kbc_configuration(deck.kbc)) {
        throw std::runtime_error("invalid KBC configuration");
    }
    if (!set_ddf_storage(deck.ddf_storage)) {
        throw std::runtime_error("failed to select DDF storage format");
    }
    if (!set_temperature_lattice(deck.thermal_lattice)) {
        throw std::runtime_error("failed to select thermal lattice");
    }
    if (!set_thermal_lattice_enabled(deck.thermal_enabled)) {
        throw std::runtime_error("failed to configure thermal lattice state");
    }
    if (!set_subgrid_configuration(deck.sgs)) {
        throw std::runtime_error("invalid Smagorinsky SGS configuration");
    }
    Wall_Model_Configuration wm = deck.wall_model;
    wm.molecular_nu_m2_s = static_cast<float>(deck.kinematic_viscosity);
    if (!set_wall_model_configuration(wm)) {
        throw std::runtime_error("invalid wall model configuration");
    }
    coollbm::surface_ibm::set_config(deck.surface_ibm);
}

std::vector<ResolvedGenericProbe> resolve_uniform_probes(const CoolLBMDeck& deck,
                                                         const coollbm::solver::Solver& solver) {
    std::vector<ResolvedGenericProbe> result;
    const uint nx = solver.grid().size(0u);
    const uint ny = solver.grid().size(1u);
    const uint nz = solver.grid().size(2u);

    auto snap = [](double coord, double origin, double dx, uint n) -> uint {
        const long long idx = std::llround((coord - origin) / dx - 0.5);
        return static_cast<uint>(std::clamp<long long>(idx, 0ll, static_cast<long long>(n - 1u)));
    };

    for (const ProbeSpec& spec : deck.probes) {
        ResolvedGenericProbe p;
        p.name = spec.name;
        p.interval = spec.interval;
        const std::uint32_t count = spec.is_line ? spec.count : 1u;
        p.coords.reserve(count);
        p.uniform_cells.reserve(count);
        for (std::uint32_t i = 0u; i < count; ++i) {
            const double t = (count > 1u) ? static_cast<double>(i) / static_cast<double>(count - 1u) : 0.0;
            const std::array<double, 3> pos = spec.is_line
                ? std::array<double, 3>{
                    spec.start[0] + t * (spec.end[0] - spec.start[0]),
                    spec.start[1] + t * (spec.end[1] - spec.start[1]),
                    spec.start[2] + t * (spec.end[2] - spec.start[2])}
                : spec.position;
            const uint ix = snap(pos[0], deck.origin[0], deck.resolved_dx, nx);
            const uint iy = snap(pos[1], deck.origin[1], deck.resolved_dx, ny);
            const uint iz = snap(pos[2], deck.origin[2], deck.resolved_dx, nz);
            p.coords.push_back({
                deck.origin[0] + (static_cast<double>(ix) + 0.5) * deck.resolved_dx,
                deck.origin[1] + (static_cast<double>(iy) + 0.5) * deck.resolved_dx,
                deck.origin[2] + (static_cast<double>(iz) + 0.5) * deck.resolved_dx});
            p.uniform_cells.push_back(solver.grid().index(ix, iy, iz));
        }
        result.push_back(std::move(p));
    }
    return result;
}

bool run_uniform_case(const CoolLBMDeck& deck,
                      const BuiltGeometrySet& geometries,
                      const BoundarySetupSummary& bsummary_in,
                      const std::filesystem::path& output_dir,
                      const double preprocess_before_solver,
                      CooperativeController& controller,
                      OutputManifestBuilder& manifest,
                      RunSummary& summary) {
    Clock prep_clock;
    BoundarySetupSummary bsummary = bsummary_in;

    const float nu_lbm = static_cast<float>(deck.resolved_nu_lbm);
    const float alpha_lbm = static_cast<float>(deck.resolved_alpha_lbm);
    const bool buoyancy_req = deck.thermal_enabled && deck.buoyancy;
    const float beta_lbm = buoyancy_req
        ? (deck.unit_mode == UnitMode::SI ? units.beta(static_cast<float>(deck.thermal_expansion))
                                          : static_cast<float>(deck.thermal_expansion))
        : 0.0f;
    const float accel_scale = static_cast<float>((deck.resolved_dt * deck.resolved_dt) / deck.resolved_dx);
    const float fx_lbm = static_cast<float>(deck.body_force[0]) * accel_scale;
    const float fy_lbm = static_cast<float>(deck.body_force[1]) * accel_scale;
    const float fz_lbm = static_cast<float>(deck.body_force[2]) * accel_scale;

    coollbm::solver::CaseCoefficients coeffs;
    coeffs.viscosity(nu_lbm).thermal(alpha_lbm, beta_lbm).volume_force(fx_lbm, fy_lbm, fz_lbm);

    bool has_free_slip = false;
    for (const FaceBoundarySpec& fb : deck.faces) {
        if (fb.type == BoundaryType::FreeSlip) { has_free_slip = true; break; }
    }
    const Free_Slip_Boundaries_Scope free_slip_scope(has_free_slip);
    const Moving_Solid_Voxels_Scope moving_vox_scope(geometries.needs_moving_solid_voxels);
    const Curved_Walls_Scope curved_walls_scope(
        deck.curved_wall.enabled || geometries.has_curved_wall_geometries || geometries.has_moving_curved_wall_geometries);
    coollbm::solver::Solver solver(
        deck.resolved_grid[0], deck.resolved_grid[1], deck.resolved_grid[2],
        deck.gpu_split[0], deck.gpu_split[1], deck.gpu_split[2],
        coeffs);

    const Coriolis_Configuration cor = get_coriolis_configuration();
    solver.set_rotation(cor.omega_x_lbm, cor.omega_y_lbm, cor.omega_z_lbm);
    if (buoyancy_req) {
        solver.set_gravity(
            static_cast<float>(deck.gravity[0]) * accel_scale,
            static_cast<float>(deck.gravity[1]) * accel_scale,
            static_cast<float>(deck.gravity[2]) * accel_scale);
    } else {
        solver.set_gravity(0.0f, 0.0f, 0.0f);
    }
    if (deck.thermal_enabled && bsummary.temperature_outlet_face > 0) {
        solver.set_temperature_outlet_face(bsummary.temperature_outlet_face);
    }
    if (bsummary.pressure_face_mask != 0u) {
        solver.set_pressure_face_mask(bsummary.pressure_face_mask);
    }

    voxelize_geometries(solver, deck, geometries);
    std::string bc_err;
    if (!apply_initial_and_boundaries(solver, deck, bsummary, bc_err)) {
        summary.error = bc_err;
        return false;
    }

    auto make_body_kinematics = [&](const BuiltGeometryItem& item) {
        coollbm::solver::RotatingBodyKinematics kin;
        kin.pivot_lu = item.rotation_center_lu;
        kin.axis = item.rotation_axis;
        kin.omega_rad_per_step = item.omega_lu;
        kin.initial_angle_rad = static_cast<float>(item.initial_angle_rad);
        kin.ramp_steps = item.ramp_steps;
        kin.linear_velocity_lu = item.velocity_lu;
        if (deck.thermal_enabled && item.spec && item.spec->temperature.has_value()) {
            kin.has_temperature = true;
            kin.temperature_lbm = (deck.unit_mode == UnitMode::SI)
                ? units.T(static_cast<float>(*item.spec->temperature))
                : static_cast<float>(*item.spec->temperature);
        }
        return kin;
    };

    // Moving solid-voxel attachment (voxel bounce-back, 2nd-order moving curved wall / Reichardt WM, and wall-modelled IBM solid core)
    if (geometries.needs_moving_solid_voxels) {
        std::vector<coollbm::solver::RotatingVoxelBodyInput> voxel_inputs;
        bool any_moving_cw = false;
        for (const BuiltGeometryItem& item : geometries.items) {
            if (!item.is_rotating || !item.needs_moving_voxels || !item.mesh_lu) continue;
            if (item.use_moving_curved_wall) any_moving_cw = true;
            voxel_inputs.push_back(coollbm::solver::RotatingVoxelBodyInput{
                make_body_kinematics(item), item.mesh_lu.get()});
        }
        if (!voxel_inputs.empty()) {
            coollbm::solver::RotatingCurvedWallConfig mcw;
            if (any_moving_cw) {
                mcw.enabled = true;
                mcw.wall_model = (deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::WallModel) ||
                    (deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::Auto && deck.wall_model.enabled);
                mcw.exchange_distance_lu = deck.curved_wall.exchange_distance_lu;
                mcw.kappa = deck.curved_wall.kappa;
                mcw.smooth_wall_B = deck.curved_wall.smooth_wall_B;
                mcw.z0_lu = (deck.curved_wall.z0_m > 0.0f && deck.resolved_dx > 0.0)
                    ? static_cast<float>(static_cast<double>(deck.curved_wall.z0_m) / deck.resolved_dx) : 0.0f;
                mcw.nu_lbm = nu_lbm;
            }
            auto rv = std::make_unique<coollbm::solver::RotatingVoxelRuntime>(solver, voxel_inputs, mcw);
            rv->apply_state_at_step(0ull, /*update_host_flags=*/true);
            solver.attach_rotating_voxels(std::move(rv));
        }
    }

    // SurfaceIBM attachment (static zero-overhead path or dynamic rotating path)
    if (deck.surface_ibm.enabled && geometries.combined_ibm_mesh_lu) {
        std::vector<coollbm::surface_ibm::Marker> markers;
        std::vector<coollbm::solver::RotatingBodyKinematics> ibm_rot_kin;
        std::string ibm_err;
        if (!geometries.has_rotating_geometries) {
            coollbm::surface_ibm::GeometryReport report;
            if (!coollbm::surface_ibm::build_surface_ibm_geometry(
                    *geometries.combined_ibm_mesh_lu, deck.surface_ibm, markers, report, ibm_err)) {
                summary.error = "SurfaceIBM geometry failed: " + ibm_err;
                return false;
            }
        } else {
            if (geometries.combined_static_ibm_mesh_lu) {
                coollbm::surface_ibm::GeometryReport report;
                if (!coollbm::surface_ibm::build_surface_ibm_geometry(
                        *geometries.combined_static_ibm_mesh_lu, deck.surface_ibm, markers, report, ibm_err)) {
                    summary.error = "SurfaceIBM static geometry failed: " + ibm_err;
                    return false;
                }
            }
            for (const BuiltGeometryItem& item : geometries.items) {
                if (!item.is_rotating || !item.use_surface_ibm || !item.mesh_lu) continue;
                std::vector<coollbm::surface_ibm::Marker> body_markers;
                coollbm::surface_ibm::GeometryReport report;
                if (!coollbm::surface_ibm::build_surface_ibm_geometry(
                        *item.mesh_lu, deck.surface_ibm, body_markers, report, ibm_err)) {
                    summary.error = "SurfaceIBM rotating geometry failed: " + ibm_err;
                    return false;
                }
                const std::uint32_t bid = static_cast<std::uint32_t>(ibm_rot_kin.size() + 1u);
                for (auto& mk : body_markers) mk.body_id = bid;
                markers.insert(markers.end(), body_markers.begin(), body_markers.end());
                ibm_rot_kin.push_back(make_body_kinematics(item));
            }
            for (std::size_t mi = 0u; mi < markers.size(); ++mi) {
                markers[mi].global_id = static_cast<std::uint64_t>(mi);
            }
        }
        if (!markers.empty()) {
            coollbm::surface_ibm::attach(solver, markers, ibm_rot_kin);
            const auto stats = coollbm::surface_ibm::statistics(solver);
            log_info("SurfaceIBM attached: markers=" + std::to_string(stats.markers) +
                     ", active_cells=" + std::to_string(stats.active_cells) +
                     (ibm_rot_kin.empty() ? "" : (", rotating_bodies=" + std::to_string(ibm_rot_kin.size()))));
        }
    }

    // Sub-cell curved-wall boundary attachment (Bouzidi 2nd-order / Reichardt WM + tangential rotating walls)
    if (deck.curved_wall.enabled || geometries.has_curved_wall_geometries) {
        std::vector<coollbm::solver::CurvedWallBodyInput> cw_inputs;
        for (const BuiltGeometryItem& item : geometries.items) {
            if (!item.use_curved_wall || !item.mesh_lu) continue;
            coollbm::solver::CurvedWallBodyInput bi;
            bi.mesh_lu = item.mesh_lu.get();
            bi.kinematics = make_body_kinematics(item);
            bi.has_motion = item.is_rotating ||
                (item.velocity_lu.x != 0.0f || item.velocity_lu.y != 0.0f || item.velocity_lu.z != 0.0f);
            cw_inputs.push_back(bi);
        }
        if (!cw_inputs.empty()) {
            coollbm::solver::Curved_Wall_Configuration cw_cfg = deck.curved_wall;
            cw_cfg.enabled = true;
            for (int axis = 0; axis < 3; ++axis) {
                cw_cfg.periodic_axes[axis] = deck.faces[2*axis].type == BoundaryType::Periodic &&
                                             deck.faces[2*axis+1].type == BoundaryType::Periodic;
            }
            auto cw = std::make_unique<coollbm::solver::CurvedWallRuntime>(
                solver, cw_cfg, cw_inputs, nu_lbm, static_cast<float>(deck.resolved_dx));
            solver.attach_curved_walls(std::move(cw));
        }
    }

    // Optional VK synthetic turbulence inlet
    std::unique_ptr<coollbm::bc::VonKarmanInletUpdater> vk_updater;
    if (deck.vk_inlet.enable) {
        coollbm::bc::VkInletRuntimeConfig vk_cfg =
            coollbm::bc::make_vk_runtime_config(deck.vk_inlet, bsummary.downstream_bc_token);
        vk_updater = std::make_unique<coollbm::bc::VonKarmanInletUpdater>(vk_cfg);
        if (!vk_updater->initialize(solver)) {
            vk_updater.reset();
            log_warning("VK turbulence inlet enabled but no eligible inflow faces were found.");
        }
    }

    // Initialize solver fields on devices
    solver.initialize();
    if (bsummary.free_slip_face_mask != 0u) {
        solver.free_slip(bsummary.free_slip_face_mask);
    }

    // Optional preprocess-only grid & voxelization preview mode (--preview-grid)
    if (!controller.preview_grid_output().empty()) {
        solver.synchronize();
        solver.velocity().download_to_root();
        solver.density().download_to_root();
        if (deck.thermal_enabled) solver.temperature().download_to_root();
        solver.flags().download_to_root();
        bool preview_ok = true;
        if (coollbm::mpi_is_root()) {
            const uint nx_s = solver.grid().size(0u);
            const uint ny_s = solver.grid().size(1u);
            const uint nz_s = solver.grid().size(2u);
            const std::size_t cells_s = static_cast<std::size_t>(solver.grid().cells());
            std::vector<float> ux(cells_s), uy(cells_s), uz(cells_s), rho(cells_s), temp;
            std::vector<uchar> fl(cells_s);
            solver.velocity().copy_contiguous_component(0u, ux.data(), 0u, nz_s);
            solver.velocity().copy_contiguous_component(1u, uy.data(), 0u, nz_s);
            solver.velocity().copy_contiguous_component(2u, uz.data(), 0u, nz_s);
            solver.density().copy_contiguous_component(0u, rho.data(), 0u, nz_s);
            if (deck.thermal_enabled) {
                temp.resize(cells_s);
                solver.temperature().copy_contiguous_component(0u, temp.data(), 0u, nz_s);
            }
            solver.flags().copy_contiguous_component(0u, fl.data(), 0u, nz_s);

            coollbm::PhysicalGridView pview;
            pview.nx = nx_s;
            pview.ny = ny_s;
            pview.nz = nz_s;
            pview.origin_x = deck.origin[0] + 0.5 * deck.resolved_dx;
            pview.origin_y = deck.origin[1] + 0.5 * deck.resolved_dx;
            pview.origin_z = deck.origin[2] + 0.5 * deck.resolved_dx;
            pview.spacing_x = deck.resolved_dx;
            pview.spacing_y = deck.resolved_dx;
            pview.spacing_z = deck.resolved_dx;
            pview.velocity_x = ux.data();
            pview.velocity_y = uy.data();
            pview.velocity_z = uz.data();
            pview.density = rho.data();
            pview.flags = fl.data();
            pview.velocity_scale = 1.0 / deck.resolved_u_scale;
            pview.density_scale = deck.density;
            if (deck.thermal_enabled && !temp.empty()) {
                pview.temperature = temp.data();
                pview.temperature_scale = deck.resolved_temp_scale();
                pview.temperature_offset = deck.resolved_temp_offset();
            }

            std::error_code ec;
            if (controller.preview_grid_output().has_parent_path()) {
                std::filesystem::create_directories(controller.preview_grid_output().parent_path(), ec);
            }
            std::string perr;
            if (!coollbm::write_global_structured_vtk(controller.preview_grid_output().string(), pview, perr)) {
                summary.error = "Grid preview export failed: " + perr;
                preview_ok = false;
            } else {
                controller.emit_event("preview_grid_ready", 0u, "initialized grid and voxel preview ready",
                                      controller.preview_grid_output().string());
            }
        }
        preview_ok = broadcast_root_bool(preview_ok);
        summary.preprocess_seconds = preprocess_before_solver + prep_clock.stop();
        controller.emit_stage("preprocess", "finished");
        summary.succeeded = preview_ok;
        return preview_ok;
    }

    // Optional bit-for-bit checkpoint resume
    std::uint64_t start_step = 0u;
    const bool resumed_from_checkpoint = !controller.resume_checkpoint().empty();
    if (resumed_from_checkpoint) {
        std::string chk_err;
        if (!read_checkpoint_file(controller.resume_checkpoint(), {&solver}, start_step, chk_err)) {
            summary.error = "Checkpoint resume failed: " + chk_err;
            return false;
        }
        log_info("Resumed uniform solver from checkpoint at step " + std::to_string(start_step) +
                 " (target " + std::to_string(deck.resolved_steps) + ").");
        controller.emit_event("resumed_checkpoint", start_step, "loaded bit-for-bit checkpoint",
                              controller.resume_checkpoint().string());
    }

    // Statistics
    std::uint64_t avg_start = 0u, avg_window = 0u;
    compute_statistics_window(deck, avg_start, avg_window);
    const bool stats_need_m2 = deck.statistics_turbulence.tke || deck.statistics_turbulence.ti || deck.statistics_turbulence.tls;
    const bool use_device_stats = avg_window > 0u && solver.enable_statistics(deck.thermal_enabled, 0u, stats_need_m2);
    if (use_device_stats) solver.reset_statistics();

    // Probes
    std::vector<ResolvedGenericProbe> probes = resolve_uniform_probes(deck, solver);
    std::vector<ulong> all_probe_cells;
    for (const auto& p : probes) {
        all_probe_cells.insert(all_probe_cells.end(), p.uniform_cells.begin(), p.uniform_cells.end());
    }
    const bool device_probes = !all_probe_cells.empty() && solver.configure_probes(all_probe_cells, 0u);
    std::vector<float> probe_scratch;

    // Lagrangian particle advection
    std::unique_ptr<coollbm::ParticleAdvection> particles;
    if (deck.particles.enabled) {
        coollbm::ParticleAdvectionGeometry pgeom;
        pgeom.lattice_origin_m = {
            deck.origin[0] + 0.5 * deck.resolved_dx,
            deck.origin[1] + 0.5 * deck.resolved_dx,
            deck.origin[2] + 0.5 * deck.resolved_dx};
        pgeom.spacing_m = deck.resolved_dx;
        particles = std::make_unique<coollbm::ParticleAdvection>(
            solver, deck.particles, pgeom, deck.resolved_steps,
            deck.base_dir, output_dir / "particles", deck.output_prefix);
        particles->initialize();
        if (!resumed_from_checkpoint) {
            particles->write_snapshot_if_due(0u, true);
        }
        summary.particles_total = particles->particle_count();
        log_info("Particle advection initialized: count=" + std::to_string(summary.particles_total));
    }

    // GPU-resident Aeroacoustics (near-field direct + far-field FWH)
    std::unique_ptr<coollbm::acoustics::AcousticsRuntime> acoustics;
    if (deck.acoustics.any_active()) {
        coollbm::acoustics::LevelBinding lb;
        lb.solver = &solver;
        lb.origin_phys = {
            deck.origin[0] + 0.5 * deck.resolved_dx,
            deck.origin[1] + 0.5 * deck.resolved_dx,
            deck.origin[2] + 0.5 * deck.resolved_dx};
        lb.dx_phys = deck.resolved_dx;
        lb.dt_phys = deck.resolved_dt;
        lb.ratio_to_coarse = 1u;
        lb.label = "L0";
        acoustics = std::make_unique<coollbm::acoustics::AcousticsRuntime>(
            std::vector<coollbm::acoustics::LevelBinding>{lb},
            deck.acoustics,
            build_acoustics_scaling(deck),
            deck.resolved_steps,
            deck.base_dir,
            output_dir,
            deck.output_prefix);
        std::string ac_err;
        if (!acoustics->initialize(ac_err)) {
            summary.error = "Acoustics initialization failed: " + ac_err;
            return false;
        }
        const auto ac_sum = acoustics->summary();
        log_info("Acoustics initialized: mics=" + std::to_string(ac_sum.microphone_count) +
                 ", fwh_panels=" + std::to_string(ac_sum.fwh_panel_count) +
                 ", fwh_observers=" + std::to_string(ac_sum.fwh_observer_count) +
                 ", c0=" + std::to_string(ac_sum.effective_sound_speed));
    }

    // Diagnostics CSVs
    std::ofstream sgs_csv;
    if (deck.sgs.enabled && deck.sgs_diagnostics_interval > 0u && coollbm::mpi_is_root()) {
        std::filesystem::create_directories(output_dir);
        sgs_csv.open(output_dir / (deck.output_prefix + "_sgs_diagnostics.csv"));
        sgs_csv << "step,time,mean_nu_t_lbm,max_nu_t_lbm,count\n";
    }
    std::ofstream ibm_csv;
    if (solver.has_immersed_forcing() && deck.surface_ibm.diagnostics_interval > 0u && coollbm::mpi_is_root()) {
        std::filesystem::create_directories(output_dir);
        ibm_csv.open(output_dir / (deck.output_prefix + "_surface_ibm_diagnostics.csv"));
        ibm_csv << "step,time,iterations,converged,max_slip_lu,rms_slip_lu,fx_lu,fy_lu,fz_lu\n";
    }

    summary.preprocess_seconds = preprocess_before_solver + prep_clock.stop();
    controller.emit_stage("preprocess", "finished");
    controller.emit_stage("solve", "started");

    // Main time loop
    Clock solve_clock;
    coollbm::app::print_run_report(solver, deck.resolved_steps);
    coollbm::app::run_progress().begin(
        &solver, coollbm::app::workload_of(solver), start_step, start_step, deck.resolved_steps);
    const double u_si_factor = 1.0 / deck.resolved_u_scale;
    const double rho_si_factor = deck.density;
    const double cell_vol_scale = (deck.unit_mode == UnitMode::SI)
        ? (deck.resolved_dx * deck.resolved_dx * deck.resolved_dx) : 1.0;
    const double mass_scale = rho_si_factor * cell_vol_scale;
    const double energy_scale = mass_scale * u_si_factor * u_si_factor;
    const double force_scale = (deck.unit_mode == UnitMode::SI)
        ? (rho_si_factor * deck.resolved_dx * deck.resolved_dx * u_si_factor * u_si_factor) : 1.0;
    const double torque_scale = force_scale * ((deck.unit_mode == UnitMode::SI) ? deck.resolved_dx : 1.0);
    const double temp_scale = deck.resolved_temp_scale();
    const double temp_offset = deck.resolved_temp_offset();
    const double inv_sound_speed = 1.0 / deck.sound_speed_lbm();
    const double ambient_T_lu = deck.ambient_temperature_lbm();
    std::uint64_t avg_count = 0u;
    std::uint64_t completed_steps = start_step;
    LiveMonitorHistoryState mon_state;
    if (controller.telemetry_enabled()) {
        mon_state.open(output_dir, deck.output_prefix, resumed_from_checkpoint, start_step);
    }
    const bool need_macros_every_step =
        (particles != nullptr) || (deck.thermal_enabled && bsummary.free_slip_face_mask != 0u);
    const bool any_field_output = deck.output_vtk || deck.output_vtkhdf || deck.output_netcdf;
    int live_preview_slot = 0;

    struct UniformSnapshotBuffers {
        std::vector<float> ux, uy, uz, rho, temp;
    };
    SnapshotIoWorker io_worker;
    auto snapshot_buffers = std::make_shared<UniformSnapshotBuffers>();
    std::shared_ptr<const std::vector<uchar>> cached_flags;
    bool flags_dirty = true;
    auto ensure_cached_flags = [&]() -> std::shared_ptr<const std::vector<uchar>> {
        if (!cached_flags || flags_dirty) {
            solver.flags().download_to_root();
            if (coollbm::mpi_is_root()) {
                const uint nz_s = solver.grid().size(2u);
                auto next_flags = std::make_shared<std::vector<uchar>>(static_cast<std::size_t>(solver.grid().cells()));
                solver.flags().copy_contiguous_component(0u, next_flags->data(), 0u, nz_s);
                cached_flags = std::move(next_flags);
            }
            flags_dirty = false;
        }
        return cached_flags;
    };

    auto stage_uniform_view = [&](std::shared_ptr<const std::vector<uchar>>& flags_ptr_out) -> coollbm::PhysicalGridView {
        solver.velocity().download_to_root();
        solver.density().download_to_root();
        if (deck.thermal_enabled) solver.temperature().download_to_root();
        flags_ptr_out = ensure_cached_flags();
        coollbm::PhysicalGridView view;
        if (!coollbm::mpi_is_root()) return view;
        const uint nx_s = solver.grid().size(0u);
        const uint ny_s = solver.grid().size(1u);
        const uint nz_s = solver.grid().size(2u);
        const std::size_t cells_s = static_cast<std::size_t>(solver.grid().cells());
        snapshot_buffers->ux.resize(cells_s);
        snapshot_buffers->uy.resize(cells_s);
        snapshot_buffers->uz.resize(cells_s);
        snapshot_buffers->rho.resize(cells_s);
        solver.velocity().copy_contiguous_component(0u, snapshot_buffers->ux.data(), 0u, nz_s);
        solver.velocity().copy_contiguous_component(1u, snapshot_buffers->uy.data(), 0u, nz_s);
        solver.velocity().copy_contiguous_component(2u, snapshot_buffers->uz.data(), 0u, nz_s);
        solver.density().copy_contiguous_component(0u, snapshot_buffers->rho.data(), 0u, nz_s);
        if (deck.thermal_enabled) {
            snapshot_buffers->temp.resize(cells_s);
            solver.temperature().copy_contiguous_component(0u, snapshot_buffers->temp.data(), 0u, nz_s);
        }
        view.nx = nx_s;
        view.ny = ny_s;
        view.nz = nz_s;
        view.origin_x = deck.origin[0] + 0.5 * deck.resolved_dx;
        view.origin_y = deck.origin[1] + 0.5 * deck.resolved_dx;
        view.origin_z = deck.origin[2] + 0.5 * deck.resolved_dx;
        view.spacing_x = deck.resolved_dx;
        view.spacing_y = deck.resolved_dx;
        view.spacing_z = deck.resolved_dx;
        view.velocity_x = snapshot_buffers->ux.data();
        view.velocity_y = snapshot_buffers->uy.data();
        view.velocity_z = snapshot_buffers->uz.data();
        view.density = snapshot_buffers->rho.data();
        view.flags = flags_ptr_out->data();
        view.velocity_scale = u_si_factor;
        view.density_scale = rho_si_factor;
        if (deck.thermal_enabled) {
            view.temperature = snapshot_buffers->temp.data();
            view.temperature_scale = temp_scale;
            view.temperature_offset = temp_offset;
        }
        return view;
    };

    std::optional<std::uint64_t> last_instantaneous_step;
    auto write_uniform_snapshot = [&](const std::uint64_t snap_step, const std::string& category, const bool async) -> std::string {
        if (!any_field_output) return {};
        // Wait for any previous background write before reusing staging vectors.
        io_worker.drain(manifest);
        std::shared_ptr<const std::vector<uchar>> flags_ptr;
        const coollbm::PhysicalGridView view = stage_uniform_view(flags_ptr);
        if (!coollbm::mpi_is_root()) {
            if (category == "instantaneous") last_instantaneous_step = snap_step;
            return {};
        }
        if (category == "instantaneous") last_instantaneous_step = snap_step;
        if (async) {
            auto bufs = snapshot_buffers;
            const bool ctl_enabled = controller.enabled();
            io_worker.submit([&deck, &controller, ctl_enabled, view, output_dir, snap_step, category, bufs, flags_ptr](std::vector<ManifestArtifact>& arts) {
                const std::string primary = write_physical_field_products(deck, view, output_dir, snap_step, &arts, category);
                if (!primary.empty() && ctl_enabled) {
                    controller.emit_event("live_field", snap_step, "unsteady frame ready", primary);
                }
            });
            return {};
        } else {
            std::vector<ManifestArtifact> arts;
            const std::string primary = write_physical_field_products(deck, view, output_dir, snap_step, &arts, category);
            for (auto& a : arts) manifest.record(std::move(a));
            return primary;
        }
    };

    auto emit_uniform_live_preview = [&](const std::uint64_t snap_step,
                                         const std::uint32_t stride_override = 0u,
                                         const bool force_sync = false) {
        if (!force_sync && io_worker.is_busy()) return; // Never stall GPU for periodic preview
        io_worker.drain(manifest);
        std::shared_ptr<const std::vector<uchar>> flags_ptr;
        const coollbm::PhysicalGridView view = stage_uniform_view(flags_ptr);
        controller.mark_live_field_emitted();
        if (!coollbm::mpi_is_root()) return;
        const int slot = (live_preview_slot++) & 1;
        const std::uint32_t req_stride = stride_override > 0u ? stride_override : controller.live_field_stride();
        const std::uint32_t stride = resolve_live_preview_stride(solver.grid().cells(), req_stride);
        if (force_sync) {
            const std::string path = write_atomic_live_preview_vtk(view, output_dir, slot, stride);
            if (!path.empty()) {
                controller.emit_event("live_field", snap_step, "in-situ field ready", path);
            }
            return;
        }
        auto bufs = snapshot_buffers;
        io_worker.submit([&controller, view, output_dir, snap_step, slot, stride, bufs, flags_ptr](std::vector<ManifestArtifact>&) {
            const std::string path = write_atomic_live_preview_vtk(view, output_dir, slot, stride);
            if (!path.empty()) {
                controller.emit_event("live_field", snap_step, "in-situ field ready", path);
            }
        });
    };

    const AeroReferenceBasis aero_basis = build_aero_reference(deck, geometries);
    std::uint32_t converged_streak = 0u;
    bool divergence_guarded = false;
    const std::uint32_t keep_chk = std::max<std::uint32_t>(1u, deck.checkpoint_keep_count);
    std::uint32_t auto_chk_slot = select_initial_auto_chk_slot(output_dir, keep_chk, controller.resume_checkpoint());
    auto last_auto_chk_clock = std::chrono::steady_clock::now();
    std::optional<std::uint64_t> last_saved_checkpoint_step;

    auto default_uniform_chk_target = [&]() -> std::filesystem::path {
        return !controller.save_checkpoint().empty()
            ? controller.save_checkpoint()
            : (output_dir / "checkpoints" / "latest.clbmchk");
    };

    auto record_uniform_chk_manifest = [&](const std::filesystem::path& target, const std::uint64_t chk_step) {
        if (!coollbm::mpi_is_root()) return;
        ManifestArtifact art;
        art.category = "checkpoint";
        art.format = "clbmchk";
        art.relative_path = target.string();
        art.step = chk_step;
        art.time_s = static_cast<double>(chk_step) * deck.resolved_dt;
        art.dimensions = {solver.grid().size(0u), solver.grid().size(1u), solver.grid().size(2u)};
        manifest.record(std::move(art));
    };

    auto save_uniform_checkpoint = [&](const std::uint64_t chk_step, const bool record_manifest,
                                       const std::filesystem::path& explicit_target = {}) -> bool {
        const std::filesystem::path target = !explicit_target.empty()
            ? explicit_target
            : default_uniform_chk_target();
        std::string chk_err;
        if (write_checkpoint_file(target, {&solver}, chk_step,
                                  static_cast<double>(chk_step) * deck.resolved_dt,
                                  solver.grid().size(0u), solver.grid().size(1u), solver.grid().size(2u),
                                  chk_err)) {
            if (explicit_target.empty()) {
                last_saved_checkpoint_step = chk_step;
            }
            if (coollbm::mpi_is_root()) {
                if (record_manifest) {
                    record_uniform_chk_manifest(target, chk_step);
                }
                controller.emit_event("checkpoint_saved", chk_step, "checkpoint saved", target.string());
            }
            return true;
        } else {
            log_warning("Checkpoint write failed: " + chk_err);
            return false;
        }
    };

    const bool has_stopping_rules = deck.stop_residual_u.has_value() || deck.stop_max_mach_guard > 0.0;
    const std::uint64_t stopping_stride = std::max<std::uint64_t>(
        1u, std::min<std::uint64_t>(100u, std::max<std::uint64_t>(1u, deck.resolved_steps / 20u)));

    const std::uint64_t decision_stride = mpi_decision_stride();
    bool pending_snapshot = false;
    bool pending_live_preview = false;
    std::uint32_t pending_live_stride = 0u;
    bool last_step_wrote_macros = false;
    if (start_step >= deck.resolved_steps) {
        log_info("Checkpoint already at step " + std::to_string(start_step) +
                 " >= target " + std::to_string(deck.resolved_steps) + "; skipping time loop.");
    }
    for (std::uint64_t step = start_step; step < deck.resolved_steps; ++step) {
        if (vk_updater) {
            const bool vk_changed = vk_updater->update(solver, static_cast<ulong>(step));
            if (vk_changed && particles) particles->refresh_velocity_before_lbm_step();
        }
        const std::uint64_t next_step = step + 1u;
        const bool need_stats = use_device_stats && next_step >= avg_start &&
            next_step < avg_start + avg_window && ((next_step - avg_start) % deck.statistics_stride) == 0u;
        bool need_probe = false;
        for (const auto& p : probes) {
            if (next_step % p.interval == 0u) { need_probe = true; break; }
        }
        const bool need_unsteady = deck.unsteady_interval > 0u &&
            next_step >= deck.unsteady_start_step && (next_step % deck.unsteady_interval) == 0u;
        const bool stop_due = has_stopping_rules &&
            (next_step == deck.resolved_steps || (next_step % stopping_stride) == 0u);
        const bool sync_decision_now = (decision_stride <= 1u) ||
            (next_step == 1u) || (next_step == deck.resolved_steps) ||
            ((next_step % decision_stride) == 0u) || stop_due || controller.telemetry_step_due(next_step) ||
            pending_snapshot || pending_live_preview;
        StepSyncDecision step_dec;
        if (sync_decision_now) {
            if (coollbm::mpi_is_root()) {
                const bool t_due = controller.telemetry_due(next_step, next_step == deck.resolved_steps);
                const bool lp_due = !need_unsteady && !pending_snapshot &&
                    (pending_live_preview || (controller.live_field_due(false) && !io_worker.is_busy()));
                step_dec.telemetry_now = t_due ? 1u : 0u;
                step_dec.eval_monitor_now = (t_due || stop_due) ? 1u : 0u;
                step_dec.live_preview_now = lp_due ? 1u : 0u;
            }
            step_dec = broadcast_step_decision(step_dec);
        }
        const bool telemetry_now = (step_dec.telemetry_now != 0u);
        const bool eval_monitor_now = (step_dec.eval_monitor_now != 0u);
        const bool live_preview_now = (step_dec.live_preview_now != 0u);
        const bool write_macros_this_step =
            need_macros_every_step || need_stats || need_probe || need_unsteady || pending_snapshot ||
            eval_monitor_now || live_preview_now || next_step == deck.resolved_steps;
        const bool need_ac_p_only = !write_macros_this_step && acoustics &&
            acoustics->needs_full_domain_pressure_at_step(next_step);
        solver.set_step_write_macros_mode(write_macros_this_step ? 1u : (need_ac_p_only ? 2u : 0u));
        if (auto* wall = solver.curved_walls()) wall->set_collect_reaction(eval_monitor_now);
        last_step_wrote_macros = write_macros_this_step;

        solver.step();
        if (acoustics) {
            acoustics->sample_step(next_step);
        }
        if (solver.has_rotating_voxels() || (deck.thermal_enabled && next_step == 1u)) flags_dirty = true;
        if (deck.thermal_enabled && bsummary.free_slip_face_mask != 0u) {
            solver.free_slip(bsummary.free_slip_face_mask);
        }
        if (particles) {
            particles->advance_after_lbm_step(step);
            particles->write_snapshot_if_due(next_step, false);
        }
        if (need_stats) {
            ++avg_count;
            solver.sample_statistics(static_cast<ulong>(avg_count));
        }
        if (need_probe) {
            const double t_now = static_cast<double>(next_step) * deck.resolved_dt;
            if (device_probes) {
                solver.sample_probes(probe_scratch);
                std::size_t cursor = 0u;
                for (auto& p : probes) {
                    const std::size_t npts = p.coords.size();
                    if (next_step % p.interval == 0u) {
                        p.times.push_back(t_now);
                        for (std::size_t i = 0u; i < npts; ++i) {
                            const std::size_t b = (cursor + i) * 3u;
                            p.velocities.push_back(static_cast<float>(probe_scratch[b] * u_si_factor));
                            p.velocities.push_back(static_cast<float>(probe_scratch[b + 1u] * u_si_factor));
                            p.velocities.push_back(static_cast<float>(probe_scratch[b + 2u] * u_si_factor));
                        }
                    }
                    cursor += npts;
                }
            } else {
                solver.velocity().download_to_root();
                if (coollbm::mpi_is_root()) {
                    for (auto& p : probes) {
                        if (next_step % p.interval != 0u) continue;
                        p.times.push_back(t_now);
                        for (const ulong cell : p.uniform_cells) {
                            p.velocities.push_back(static_cast<float>(solver.velocity().x[cell] * u_si_factor));
                            p.velocities.push_back(static_cast<float>(solver.velocity().y[cell] * u_si_factor));
                            p.velocities.push_back(static_cast<float>(solver.velocity().z[cell] * u_si_factor));
                        }
                    }
                }
            }
        }
        if (sgs_csv.is_open() && (next_step % deck.sgs_diagnostics_interval) == 0u) {
            const Subgrid_Statistics st = solver.subgrid_statistics();
            if (st.valid) {
                sgs_csv << next_step << ',' << (static_cast<double>(next_step) * deck.resolved_dt)
                        << ',' << st.mean_nu_t << ',' << st.max_nu_t << ',' << st.count << '\n';
            }
        }
        if (ibm_csv.is_open() && (next_step % deck.surface_ibm.diagnostics_interval) == 0u) {
            const auto st = coollbm::surface_ibm::statistics(solver);
            if (st.valid) {
                ibm_csv << next_step << ',' << (static_cast<double>(next_step) * deck.resolved_dt)
                        << ',' << st.iterations << ',' << (st.converged ? 1 : 0)
                        << ',' << st.max_slip_lu << ',' << st.rms_slip_lu
                        << ',' << st.reaction_force_lu.x << ',' << st.reaction_force_lu.y
                        << ',' << st.reaction_force_lu.z << '\n';
            }
        }
        if (need_unsteady) {
            write_uniform_snapshot(next_step, "instantaneous", /*async=*/true);
            controller.mark_live_field_emitted();
        } else if (live_preview_now) {
            const std::uint32_t req_stride = pending_live_preview ? pending_live_stride : 0u;
            pending_live_preview = false;
            pending_live_stride = 0u;
            emit_uniform_live_preview(next_step, req_stride, false);
        }
        if (pending_snapshot) {
            pending_snapshot = false;
            const std::string snap_path = write_uniform_snapshot(next_step, "snapshot", /*async=*/false);
            std::string merr;
            if (coollbm::mpi_is_root()) manifest.write(merr);
            controller.emit_event("snapshot", next_step, "on-demand snapshot written", snap_path);
        }
        completed_steps = next_step;
        coollbm::app::run_progress().advance(next_step);

        if (eval_monitor_now) {
            const auto snap = coollbm::app::run_progress().snapshot();
            LiveTelemetrySample sample;
            sample.step = next_step;
            sample.total_steps = deck.resolved_steps;
            sample.time_s = static_cast<double>(next_step) * deck.resolved_dt;
            sample.elapsed_s = snap.elapsed;
            sample.steps_per_second = snap.steps_per_second;
            sample.mlups = snap.mlups();
            sample.bandwidth_gbs = snap.bandwidth_gbs();
            sample.eta_s = snap.eta;
            if (sample.steps_per_second <= 0.0 && snap.elapsed > 1.0e-4 && next_step > start_step) {
                sample.steps_per_second = static_cast<double>(next_step - start_step) / snap.elapsed;
                sample.mlups = static_cast<double>(snap.work.cell_updates) * sample.steps_per_second * 1.0e-6;
                sample.bandwidth_gbs = static_cast<double>(snap.work.bytes) * sample.steps_per_second * 1.0e-9;
                if (sample.total_steps > next_step && sample.steps_per_second > 0.0) {
                    sample.eta_s = static_cast<double>(sample.total_steps - next_step) / sample.steps_per_second;
                }
            }
            sample.active_particles = particles ? particles->particle_count() : 0u;
            sample.levels = 1u;

            // GPU-reduced live field metrics (sub-ms at any grid size, multi-GPU & MPI safe)
            const coollbm::solver::LiveFieldMetrics lm = solver.live_field_metrics();
            bool have_prev_u = false;
            if (lm.valid) {
                const double inv_n = 1.0 / static_cast<double>(lm.fluid_cells);
                const double mean_u_lu = lm.sum_u_mag * inv_n;
                const double rms_u_lu = std::sqrt(std::max(0.0, lm.sum_u_sq * inv_n));
                const double mean_rho_lu = lm.sum_rho * inv_n;
                const double rho_dev_rms_lu = std::sqrt(std::max(0.0, lm.sum_rho_dev_sq * inv_n));
                const double ke_phys = lm.sum_ke * energy_scale;
                const double mass_phys = lm.sum_rho * mass_scale;
                sample.max_u = lm.max_u * u_si_factor;
                sample.mean_u = mean_u_lu * u_si_factor;
                sample.rms_u = rms_u_lu * u_si_factor;
                sample.max_mach = lm.max_u * inv_sound_speed;
                sample.kinetic_energy = ke_phys;
                sample.mean_kinetic_energy = (mass_phys > 0.0) ? (ke_phys / mass_phys) : 0.0;
                sample.fluid_mass = mass_phys;
                sample.mean_rho = mean_rho_lu * rho_si_factor;
                sample.rho_dev_rms = rho_dev_rms_lu * rho_si_factor;
                have_prev_u = (mon_state.prev_mean_u >= 0.0);
                if (have_prev_u) {
                    sample.residual_u = std::fabs(mean_u_lu - mon_state.prev_mean_u) / std::max(mean_u_lu, 1.0e-12);
                }
                if (mon_state.prev_mean_rho >= 0.0) {
                    sample.residual_rho = std::fabs(mean_rho_lu - mon_state.prev_mean_rho) / std::max(mean_rho_lu, 1.0e-12);
                }
                if (mon_state.prev_ke >= 0.0) {
                    sample.residual_ke = std::fabs(ke_phys - mon_state.prev_ke) / std::max(ke_phys, 1.0e-12);
                }
                mon_state.prev_mean_u = mean_u_lu;
                mon_state.prev_mean_rho = mean_rho_lu;
                mon_state.prev_ke = ke_phys;

                if (lm.has_temperature) {
                    sample.has_temperature = true;
                    const double mean_T_lu = lm.sum_T * inv_n;
                    sample.mean_temp = mean_T_lu * temp_scale + temp_offset;
                    sample.min_temp = lm.min_T * temp_scale + temp_offset;
                    sample.max_temp = lm.max_T * temp_scale + temp_offset;
                    // Normalized thermal energy integral: sum(rho * (T - T_ref)) * dV
                    sample.thermal_energy = (lm.sum_rho_T - ambient_T_lu * lm.sum_rho) * temp_scale * mass_scale;
                    if (mon_state.has_prev_temp) {
                        sample.residual_temp = std::fabs(sample.mean_temp - mon_state.prev_mean_temp) /
                                               std::max(std::fabs(sample.mean_temp), 1.0e-12);
                    }
                    mon_state.prev_mean_temp = sample.mean_temp;
                    mon_state.has_prev_temp = true;
                }
            }

            if (telemetry_now) {
                // Live aerodynamic force / torque monitor from SurfaceIBM and/or moving solid voxels
                {
                    bool any_reaction = false;
                    double sum_fx_lu = 0.0, sum_fy_lu = 0.0, sum_fz_lu = 0.0;
                    double sum_tx_lu = 0.0, sum_ty_lu = 0.0, sum_tz_lu = 0.0;
                    if (solver.has_immersed_forcing()) {
                        const auto ist = coollbm::surface_ibm::statistics(solver);
                        if (ist.valid) {
                            any_reaction = true;
                            sum_fx_lu += static_cast<double>(ist.reaction_force_lu.x);
                            sum_fy_lu += static_cast<double>(ist.reaction_force_lu.y);
                            sum_fz_lu += static_cast<double>(ist.reaction_force_lu.z);
                            sum_tx_lu += static_cast<double>(ist.reaction_torque_lu.x);
                            sum_ty_lu += static_cast<double>(ist.reaction_torque_lu.y);
                            sum_tz_lu += static_cast<double>(ist.reaction_torque_lu.z);
                            sample.ibm_rms_slip = static_cast<double>(ist.rms_slip_lu) * u_si_factor;
                            sample.ibm_max_slip = static_cast<double>(ist.max_slip_lu) * u_si_factor;
                        }
                    }
                    if (solver.has_rotating_voxels()) {
                        const auto rv = solver.rotating_voxels()->reaction();
                        if (rv.valid) {
                            any_reaction = true;
                            sum_fx_lu += static_cast<double>(rv.force_lu.x);
                            sum_fy_lu += static_cast<double>(rv.force_lu.y);
                            sum_fz_lu += static_cast<double>(rv.force_lu.z);
                            sum_tx_lu += static_cast<double>(rv.torque_lu.x);
                            sum_ty_lu += static_cast<double>(rv.torque_lu.y);
                            sum_tz_lu += static_cast<double>(rv.torque_lu.z);
                        }
                    }
                    if (solver.has_curved_walls()) {
                        const auto cw = solver.curved_walls()->reaction();
                        if (cw.valid) {
                            any_reaction = true;
                            sum_fx_lu += static_cast<double>(cw.force_lu.x);
                            sum_fy_lu += static_cast<double>(cw.force_lu.y);
                            sum_fz_lu += static_cast<double>(cw.force_lu.z);
                            sum_tx_lu += static_cast<double>(cw.torque_lu.x);
                            sum_ty_lu += static_cast<double>(cw.torque_lu.y);
                            sum_tz_lu += static_cast<double>(cw.torque_lu.z);
                            if (cw.has_breakdown) {
                                const double rx = aero_basis.moment_center[0] - (deck.origin[0] + 0.5 * deck.resolved_dx);
                                const double ry = aero_basis.moment_center[1] - (deck.origin[1] + 0.5 * deck.resolved_dx);
                                const double rz = aero_basis.moment_center[2] - (deck.origin[2] + 0.5 * deck.resolved_dx);
                                auto cvt = [&](const auto& f_lu, const auto& t_lu,
                                               double& fx, double& fy, double& fz,
                                               double& mx, double& my, double& mz) {
                                    fx = static_cast<double>(f_lu.x) * force_scale;
                                    fy = static_cast<double>(f_lu.y) * force_scale;
                                    fz = static_cast<double>(f_lu.z) * force_scale;
                                    mx = static_cast<double>(t_lu.x) * torque_scale - (ry * fz - rz * fy);
                                    my = static_cast<double>(t_lu.y) * torque_scale - (rz * fx - rx * fz);
                                    mz = static_cast<double>(t_lu.z) * torque_scale - (rx * fy - ry * fx);
                                };
                                sample.has_force_breakdown = true;
                                cvt(cw.force_pressure_lu, cw.torque_pressure_lu,
                                    sample.force_pressure_x, sample.force_pressure_y, sample.force_pressure_z,
                                    sample.torque_pressure_x, sample.torque_pressure_y, sample.torque_pressure_z);
                                cvt(cw.force_friction_lu, cw.torque_friction_lu,
                                    sample.force_friction_x, sample.force_friction_y, sample.force_friction_z,
                                    sample.torque_friction_x, sample.torque_friction_y, sample.torque_friction_z);
                                if (deck.curved_wall.friction_length_m > 0.0f) {
                                    sample.has_raw_friction = true;
                                    auto& raw = sample.raw_friction;
                                    cvt(cw.force_friction_raw_lu, cw.torque_friction_raw_lu,
                                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5]);
                                }
                                cvt(cw.force_mem_lu, cw.torque_mem_lu,
                                    sample.force_mem_x, sample.force_mem_y, sample.force_mem_z,
                                    sample.torque_mem_x, sample.torque_mem_y, sample.torque_mem_z);
                                auto& gap = sample.wall_gap;
                                cvt(cw.force_gap_lu, cw.torque_gap_lu,
                                    gap[0], gap[1], gap[2], gap[3], gap[4], gap[5]);
                                sample.has_wall_gap_terms = cw.has_gap_terms;
                                if (cw.has_gap_terms) {
                                    for (int j = 0; j < 4; ++j) {
                                        auto& v = sample.wall_gap_terms[j];
                                        const auto& term = cw.gap_terms_lu[j];
                                        cvt(term.force, term.torque, v[0], v[1], v[2], v[3], v[4], v[5]);
                                    }
                                    const auto& mid = cw.midpoint_pressure_lu;
                                    auto& p = sample.wall_midpoint_pressure;
                                    cvt(mid.force, mid.torque, p[0], p[1], p[2], p[3], p[4], p[5]);
                                    for (int j = 0; j < 4; ++j) {
                                        const auto& term = cw.control_volume_lu[j];
                                        auto& v = sample.wall_control_volume[j];
                                        cvt(term.force, term.torque, v[0], v[1], v[2], v[3], v[4], v[5]);
                                    }
                                    for (double& v : sample.wall_control_volume[3]) v *= deck.resolved_dt;
                                }
                                sample.wm_cell_count = cw.wm_cell_count;
                                sample.wm_mean_alpha = (cw.wm_cell_count > 0.0) ? (cw.wm_alpha_sum / cw.wm_cell_count) : 0.0;
                                sample.wm_mean_yplus = (cw.wm_cell_count > 0.0) ? (cw.wm_yplus_sum / cw.wm_cell_count) : 0.0;
                                sample.wm_area_si = cw.wm_area_lu * (deck.resolved_dx * deck.resolved_dx);
                            }
                        }
                    }
                    if (any_reaction) {
                        sample.has_forces = true;
                        sample.force_x = sum_fx_lu * force_scale;
                        sample.force_y = sum_fy_lu * force_scale;
                        sample.force_z = sum_fz_lu * force_scale;
                        sample.force_mag = std::sqrt(sample.force_x * sample.force_x +
                                                     sample.force_y * sample.force_y +
                                                     sample.force_z * sample.force_z);
                        const double raw_tx = sum_tx_lu * torque_scale;
                        const double raw_ty = sum_ty_lu * torque_scale;
                        const double raw_tz = sum_tz_lu * torque_scale;
                        const double f_drag = sample.force_x * aero_basis.drag_dir[0] +
                                              sample.force_y * aero_basis.drag_dir[1] +
                                              sample.force_z * aero_basis.drag_dir[2];
                        const double f_lift = sample.force_x * aero_basis.lift_dir[0] +
                                              sample.force_y * aero_basis.lift_dir[1] +
                                              sample.force_z * aero_basis.lift_dir[2];
                        const double f_side = sample.force_x * aero_basis.side_dir[0] +
                                              sample.force_y * aero_basis.side_dir[1] +
                                              sample.force_z * aero_basis.side_dir[2];
                        sample.cd = f_drag / aero_basis.q_inf_area;
                        sample.cl = f_lift / aero_basis.q_inf_area;
                        sample.cs = f_side / aero_basis.q_inf_area;
                        // Both SurfaceIBM and MEM accumulate torque about lattice (0,0,0) = deck.origin + 0.5*dx.
                        const double rx = aero_basis.moment_center[0] - (deck.origin[0] + 0.5 * deck.resolved_dx);
                        const double ry = aero_basis.moment_center[1] - (deck.origin[1] + 0.5 * deck.resolved_dx);
                        const double rz = aero_basis.moment_center[2] - (deck.origin[2] + 0.5 * deck.resolved_dx);
                        const double mx = raw_tx - (ry * sample.force_z - rz * sample.force_y);
                        const double my = raw_ty - (rz * sample.force_x - rx * sample.force_z);
                        const double mz = raw_tz - (rx * sample.force_y - ry * sample.force_x);
                        sample.torque_x = mx;
                        sample.torque_y = my;
                        sample.torque_z = mz;
                        sample.cm_x = mx / aero_basis.q_inf_area_len;
                        sample.cm_y = my / aero_basis.q_inf_area_len;
                        sample.cm_z = mz / aero_basis.q_inf_area_len;
                    }
                }

                // Live SGS eddy viscosity monitor when LES is active
                if (deck.sgs.enabled) {
                    const Subgrid_Statistics sst = solver.subgrid_statistics();
                    if (sst.valid) {
                        sample.has_sgs = true;
                        const double nu_inv = (deck.resolved_nu_lbm > 1.0e-12) ? (1.0 / deck.resolved_nu_lbm) : 1.0;
                        sample.mean_nu_t_ratio = sst.mean_nu_t * nu_inv;
                        sample.max_nu_t_ratio = static_cast<double>(sst.max_nu_t) * nu_inv;
                    }
                }

                for (const auto& p : probes) {
                    if (p.velocities.size() >= 3u) {
                        const std::size_t n = p.velocities.size();
                        const double ux = p.velocities[n - 3u];
                        const double uy = p.velocities[n - 2u];
                        const double uz = p.velocities[n - 1u];
                        sample.probes.push_back({p.name, ux, uy, uz, std::sqrt(ux * ux + uy * uy + uz * uz)});
                    }
                }
                mon_state.append(sample);
                controller.emit_telemetry(sample);
            }

            // Divergence guard & convergence stopping criteria
            if (deck.stop_max_mach_guard > 0.0 &&
                (!std::isfinite(sample.max_mach) || !std::isfinite(sample.mean_u) ||
                 sample.max_mach > deck.stop_max_mach_guard)) {
                divergence_guarded = true;
                summary.stopped_clean = false;
                summary.succeeded = false;
                summary.error = "Divergence guard triggered at step " + std::to_string(next_step) +
                                " (max_mach=" + std::to_string(sample.max_mach) +
                                " > limit " + std::to_string(deck.stop_max_mach_guard) + ").";
                log_warning(summary.error + " Stopping safely and preserving prior healthy checkpoints.");
                controller.emit_event("divergence_guard", next_step,
                                      "max_mach exceeded guard limit; stopped preserving prior healthy checkpoint");
                break;
            }
            if (deck.stop_residual_u.has_value() && have_prev_u && std::isfinite(sample.residual_u)) {
                if (sample.residual_u <= *deck.stop_residual_u) {
                    ++converged_streak;
                    if (converged_streak >= deck.stop_residual_patience) {
                        summary.stopped_clean = true;
                        log_info("Convergence criterion satisfied at step " + std::to_string(next_step) +
                                 " (residual_u=" + std::to_string(sample.residual_u) + ").");
                        controller.emit_event("converged", next_step, "residual convergence criterion satisfied");
                        break;
                    }
                } else {
                    converged_streak = 0u;
                }
            }
        }

        // Periodic rolling auto-checkpoint (by step interval or wall-clock minutes)
        if (!divergence_guarded && (deck.checkpoint_interval_steps > 0u || deck.checkpoint_interval_minutes > 0.0)) {
            bool due_chk = false;
            if (coollbm::mpi_is_root()) {
                if (deck.checkpoint_interval_steps > 0u && (next_step % deck.checkpoint_interval_steps) == 0u) {
                    due_chk = true;
                }
                if (!due_chk && deck.checkpoint_interval_minutes > 0.0) {
                    const double mins = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_auto_chk_clock).count() / 60.0;
                    if (mins >= deck.checkpoint_interval_minutes) due_chk = true;
                }
            }
            due_chk = broadcast_root_bool(due_chk);
            if (due_chk) {
                if (keep_chk <= 1u) {
                    save_uniform_checkpoint(next_step, false);
                } else {
                    std::uint32_t slot = auto_chk_slot % keep_chk;
                    std::filesystem::path roll_path =
                        output_dir / "checkpoints" / ("auto_" + std::to_string(slot) + ".clbmchk");
                    std::error_code eq_ec;
                    if (!controller.resume_checkpoint().empty() &&
                        std::filesystem::equivalent(roll_path, controller.resume_checkpoint(), eq_ec) && !eq_ec) {
                        ++auto_chk_slot;
                        slot = auto_chk_slot % keep_chk;
                        roll_path = output_dir / "checkpoints" / ("auto_" + std::to_string(slot) + ".clbmchk");
                    }
                    ++auto_chk_slot;
                    if (save_uniform_checkpoint(next_step, false, roll_path)) {
                        std::string cp_err;
                        const std::filesystem::path latest_target = default_uniform_chk_target();
                        if (copy_checkpoint_file_atomic(roll_path, latest_target, cp_err)) {
                            last_saved_checkpoint_step = next_step;
                        } else {
                            log_warning("Failed to update latest checkpoint mirror: " + cp_err);
                        }
                    }
                }
                last_auto_chk_clock = std::chrono::steady_clock::now();
            }
        }

        auto handle_uniform_paused_action = [&](const CooperativePollResult& act) {
            if (act.pull_field_requested) {
                if (!last_step_wrote_macros) solver.refresh_macros();
                emit_uniform_live_preview(next_step, act.pull_field_stride_override, /*force_sync=*/true);
            }
            if (act.snapshot_requested) {
                if (!last_step_wrote_macros) solver.refresh_macros();
                const std::string snap_path = write_uniform_snapshot(next_step, "snapshot", /*async=*/false);
                std::string merr;
                if (coollbm::mpi_is_root()) manifest.write(merr);
                controller.emit_event("snapshot", next_step, "on-demand snapshot written", snap_path);
            }
            if (act.checkpoint_requested) {
                save_uniform_checkpoint(next_step, false);
            }
        };

        const CooperativePollResult ctl = controller.poll_between_steps(next_step, handle_uniform_paused_action);
        if (ctl.pull_field_requested) {
            if (!last_step_wrote_macros && solver.has_immersed_forcing() && !ctl.stop_and_save && next_step < deck.resolved_steps) {
                pending_live_preview = true;
                pending_live_stride = ctl.pull_field_stride_override;
            } else {
                if (!last_step_wrote_macros) solver.refresh_macros();
                emit_uniform_live_preview(next_step, ctl.pull_field_stride_override, false);
            }
        }
        if (ctl.snapshot_requested) {
            if (!last_step_wrote_macros && solver.has_immersed_forcing() && !ctl.stop_and_save && next_step < deck.resolved_steps) {
                // Defer by one step so stream_collide writes exact post-forcing macros
                // without calling refresh_macros() against previous-step F_ibm.
                pending_snapshot = true;
            } else {
                if (!last_step_wrote_macros) solver.refresh_macros();
                const std::string snap_path = write_uniform_snapshot(next_step, "snapshot", /*async=*/false);
                std::string merr;
                if (coollbm::mpi_is_root()) manifest.write(merr);
                controller.emit_event("snapshot", next_step, "on-demand snapshot written", snap_path);
            }
        }
        if (ctl.checkpoint_requested) {
            save_uniform_checkpoint(next_step, false);
        }
        if (ctl.stop_and_save) {
            summary.stopped_clean = true;
            break;
        }
    }
    solver.synchronize();
    coollbm::app::run_progress().end(&solver);
    controller.emit_stage("solve", "finished");
    controller.emit_stage("output", "started");
    summary.solve_seconds = solve_clock.stop();
    summary.steps_completed = completed_steps;
    summary.avg_samples = avg_count;
    mon_state.finalize(manifest, completed_steps, static_cast<double>(completed_steps) * deck.resolved_dt);

    if (!controller.save_checkpoint().empty() && !divergence_guarded) {
        const std::filesystem::path final_chk = default_uniform_chk_target();
        std::error_code chk_ec;
        if (last_saved_checkpoint_step.has_value() && *last_saved_checkpoint_step == completed_steps &&
            std::filesystem::is_regular_file(resolve_rank_checkpoint_path(final_chk), chk_ec) && !chk_ec) {
            record_uniform_chk_manifest(final_chk, completed_steps);
        } else {
            save_uniform_checkpoint(completed_steps, true);
        }
    }

    if (divergence_guarded) {
        io_worker.drain(manifest);
        finalize_acoustics_and_record(acoustics.get(), manifest, summary);
        write_probe_csvs(output_dir, deck.output_prefix, probes, &manifest, completed_steps,
                         static_cast<double>(completed_steps) * deck.resolved_dt);
        if (coollbm::mpi_is_root()) {
            std::error_code ec;
            std::filesystem::remove_all(output_dir / ".live", ec);
        }
        controller.emit_stage("output", "finished");
        summary.succeeded = false;
        return false;
    }

    // Final particle snapshot
    if (particles) {
        particles->write_snapshot_if_due(completed_steps, true);
        summary.particles_migrated = particles->migrated_particles();
        log_info("Particle migrations: " + std::to_string(summary.particles_migrated));
    }

    // Final field outputs (skip redundant rewrite if unsteady loop already wrote this exact step)
    const bool already_wrote_final =
        last_instantaneous_step.has_value() && *last_instantaneous_step == completed_steps;
    if (!already_wrote_final && any_field_output) {
        if (!last_step_wrote_macros) solver.refresh_macros();
        write_uniform_snapshot(completed_steps, "instantaneous", /*async=*/false);
    } else if (deck.output_raw_vtk) {
        if (!last_step_wrote_macros) solver.refresh_macros();
        solver.velocity().download_to_root();
        solver.density().download_to_root();
        if (deck.thermal_enabled) solver.temperature().download_to_root();
    }
    io_worker.drain(manifest);

    if (deck.output_raw_vtk && coollbm::mpi_is_root()) {
        const std::string raw_dir = (output_dir / "vtk").string() + "/";
        std::filesystem::create_directories(output_dir / "vtk");
        solver.velocity().write_host_to_vtk(raw_dir + deck.output_prefix + "_raw_", deck.unit_mode == UnitMode::SI);
        solver.density().write_host_to_vtk(raw_dir + deck.output_prefix + "_raw_", deck.unit_mode == UnitMode::SI);
        if (deck.thermal_enabled) {
            solver.temperature().write_host_to_vtk(raw_dir + deck.output_prefix + "_raw_", deck.unit_mode == UnitMode::SI);
        }
    }

    if (avg_count > 0u && use_device_stats) {
        std::vector<float> mu, mrho, mT, m2u, m2v, m2w;
        solver.read_statistics(mu, mrho, mT, m2u, m2v, m2w);
        auto flags_ptr = ensure_cached_flags();
        if (coollbm::mpi_is_root()) {
            const uint nx_s = solver.grid().size(0u);
            const uint ny_s = solver.grid().size(1u);
            const uint nz_s = solver.grid().size(2u);
            const std::filesystem::path vtk_dir = output_dir / "vtk";
            std::filesystem::create_directories(vtk_dir);
            const std::string avg_path =
                (vtk_dir / (deck.output_prefix + "_avg_" + format_step_suffix(completed_steps) + ".vtk")).string();
            const float3 origin_f(
                static_cast<float>(deck.origin[0] + 0.5 * deck.resolved_dx),
                static_cast<float>(deck.origin[1] + 0.5 * deck.resolved_dx),
                static_cast<float>(deck.origin[2] + 0.5 * deck.resolved_dx));
            coollbm::run::write_avg_vtk(
                avg_path, nx_s, ny_s, nz_s,
                mu.data(), mrho.data(), mT.empty() ? nullptr : mT.data(), flags_ptr->data(),
                m2u.data(), m2v.data(), m2w.data(), static_cast<ulong>(avg_count),
                deck.unit_mode == UnitMode::SI, deck.statistics_turbulence, true, 0u,
                static_cast<float>(deck.resolved_dx), &origin_f);
            ManifestArtifact avg_art;
            avg_art.category = "time_average";
            avg_art.format = "vtk";
            avg_art.relative_path = avg_path;
            avg_art.step = completed_steps;
            avg_art.time_s = static_cast<double>(completed_steps) * deck.resolved_dt;
            avg_art.dimensions = {nx_s, ny_s, nz_s};
            avg_art.origin = {origin_f.x, origin_f.y, origin_f.z};
            avg_art.spacing = deck.resolved_dx;
            avg_art.quantities = avg_manifest_quantities(deck);
            manifest.record(std::move(avg_art));
        }
    }

    finalize_acoustics_and_record(acoustics.get(), manifest, summary);
    write_probe_csvs(output_dir, deck.output_prefix, probes, &manifest, completed_steps,
                     static_cast<double>(completed_steps) * deck.resolved_dt);
    if (coollbm::mpi_is_root()) {
        std::error_code ec;
        std::filesystem::remove_all(output_dir / ".live", ec);
    }
    controller.emit_stage("output", "finished");
    summary.succeeded = true;
    return true;
}

bool run_nested_case(const CoolLBMDeck& deck,
                     const BuiltGeometrySet& geometries,
                     const BoundarySetupSummary& bsummary_in,
                     const std::filesystem::path& output_dir,
                     const double preprocess_before_solver,
                     CooperativeController& controller,
                     OutputManifestBuilder& manifest,
                     RunSummary& summary) {
    Clock prep_clock;
    BoundarySetupSummary bsummary = bsummary_in;

    const double coarse_dx = deck.resolved_dx;
    const double physical_air_height = static_cast<double>(deck.resolved_grid[2] - 1u) * coarse_dx;
    const double ground_top_z = deck.origin[2] + coarse_dx;

    const coollbm::VerticalNestingPlan plan = coollbm::make_vertical_nesting_plan(
        deck.nesting_z_interfaces, coarse_dx, physical_air_height,
        deck.resolved_grid[0], deck.resolved_grid[1],
        deck.gpu_split[0], deck.gpu_split[1], deck.gpu_split[2], ground_top_z);
    if (!plan.valid) {
        summary.error = "invalid vertical nesting plan: " + plan.error;
        return false;
    }

    const float nu_lbm = static_cast<float>(deck.resolved_nu_lbm);
    const float alpha_lbm = static_cast<float>(deck.resolved_alpha_lbm);
    const bool buoyancy_req = deck.thermal_enabled && deck.buoyancy;
    const float beta_lbm = buoyancy_req
        ? (deck.unit_mode == UnitMode::SI ? units.beta(static_cast<float>(deck.thermal_expansion))
                                          : static_cast<float>(deck.thermal_expansion))
        : 0.0f;
    const float accel_scale = static_cast<float>((deck.resolved_dt * deck.resolved_dt) / deck.resolved_dx);

    bool has_free_slip = false;
    for (const FaceBoundarySpec& fb : deck.faces) {
        if (fb.type == BoundaryType::FreeSlip) { has_free_slip = true; break; }
    }
    const Free_Slip_Boundaries_Scope free_slip_scope(has_free_slip);

    // 1. Capture coarse seed state (without IBM buffers on the temporary seed solver)
    coollbm::NestedSeedState seed;
    {
        const coollbm::surface_ibm::ScopedConfig no_ibm_seed{coollbm::surface_ibm::Config{}};
        coollbm::solver::CaseCoefficients coeffs;
        coeffs.viscosity(nu_lbm).thermal(alpha_lbm, beta_lbm);
        coollbm::solver::Solver seed_solver(
            deck.resolved_grid[0], deck.resolved_grid[1], deck.resolved_grid[2],
            deck.gpu_split[0], deck.gpu_split[1], deck.gpu_split[2], coeffs);
        voxelize_geometries(seed_solver, deck, geometries);
        std::string bc_err;
        if (!apply_initial_and_boundaries(seed_solver, deck, bsummary, bc_err)) {
            summary.error = bc_err;
            return false;
        }
        seed = coollbm::capture_nested_seed_state(seed_solver);
    }

    // 2. Build nested hierarchy
    coollbm::NestedLbmPhysics nphys;
    nphys.coarse_nu = nu_lbm;
    nphys.coarse_alpha = alpha_lbm;
    nphys.beta = beta_lbm;
    nphys.coarse_body_fx = static_cast<float>(deck.body_force[0]) * accel_scale;
    nphys.coarse_body_fy = static_cast<float>(deck.body_force[1]) * accel_scale;
    nphys.coarse_body_fz = static_cast<float>(deck.body_force[2]) * accel_scale;
    if (buoyancy_req) {
        nphys.coarse_buoyancy_gx = static_cast<float>(deck.gravity[0]) * accel_scale;
        nphys.coarse_buoyancy_gy = static_cast<float>(deck.gravity[1]) * accel_scale;
        nphys.coarse_buoyancy_gz = static_cast<float>(deck.gravity[2]) * accel_scale;
    }
    const Coriolis_Configuration cor = get_coriolis_configuration();
    nphys.coarse_omega_x = cor.omega_x_lbm;
    nphys.coarse_omega_y = cor.omega_y_lbm;
    nphys.coarse_omega_z = cor.omega_z_lbm;
    nphys.temperature_outlet_face = deck.thermal_enabled ? bsummary.temperature_outlet_face : 0;
    nphys.pressure_face_mask = bsummary.pressure_face_mask;
    nphys.coarse_dt_si = deck.resolved_dt;

    // Provide a valid watertight mesh to build_nested_vertical_lbm; if no solid
    // geometry was configured, place a closed submerged tetrahedron far below
    // z = 0 so both common-finest rasterization and SurfaceIBM exterior_union
    // produce empty static interior masks cleanly.
    Mesh submerged_dummy(4u, float3(-9.75f, -9.75f, -9.75f));
    const float3 dv0(-10.0f, -10.0f, -10.0f);
    const float3 dv1(-9.0f, -10.0f, -10.0f);
    const float3 dv2(-10.0f, -9.0f, -10.0f);
    const float3 dv3(-10.0f, -10.0f, -9.0f);
    submerged_dummy.p0[0] = dv0; submerged_dummy.p1[0] = dv2; submerged_dummy.p2[0] = dv1;
    submerged_dummy.p0[1] = dv0; submerged_dummy.p1[1] = dv1; submerged_dummy.p2[1] = dv3;
    submerged_dummy.p0[2] = dv0; submerged_dummy.p1[2] = dv3; submerged_dummy.p2[2] = dv2;
    submerged_dummy.p0[3] = dv1; submerged_dummy.p1[3] = dv2; submerged_dummy.p2[3] = dv3;
    submerged_dummy.find_bounds();
    const Mesh& nested_mesh = geometries.combined_static_solid_mesh_lu
        ? *geometries.combined_static_solid_mesh_lu : submerged_dummy;

    std::vector<coollbm::NestedRotatingBodySpec> nested_rot_bodies;
    if (geometries.has_rotating_geometries) {
        for (const BuiltGeometryItem& item : geometries.items) {
            if (!item.is_rotating || !item.mesh_lu) continue;
            coollbm::NestedRotatingBodySpec spec;
            spec.mesh_coarse_lu = item.mesh_lu.get();
            spec.pivot_coarse_lu = {item.rotation_center_lu.x, item.rotation_center_lu.y, item.rotation_center_lu.z};
            spec.axis = {item.rotation_axis.x, item.rotation_axis.y, item.rotation_axis.z};
            spec.omega_rad_per_coarse_step = item.omega_lu;
            spec.initial_angle_rad = static_cast<float>(item.initial_angle_rad);
            spec.ramp_coarse_steps = item.ramp_steps;
            spec.linear_velocity_lu = {item.velocity_lu.x, item.velocity_lu.y, item.velocity_lu.z};
            if (deck.thermal_enabled && item.spec && item.spec->temperature.has_value()) {
                spec.has_temperature = true;
                spec.temperature_lbm = (deck.unit_mode == UnitMode::SI)
                    ? units.T(static_cast<float>(*item.spec->temperature))
                    : static_cast<float>(*item.spec->temperature);
            }
            spec.use_surface_ibm = item.use_surface_ibm;
            spec.use_moving_voxels = item.needs_moving_voxels;
            nested_rot_bodies.push_back(spec);
        }
    }

    coollbm::NestedVerticalLbm nested;
    std::string nested_err;
    if (!coollbm::build_nested_vertical_lbm(
            plan, seed, nested_mesh,
            deck.gpu_split[0], deck.gpu_split[1], deck.gpu_split[2],
            nphys, nested, nested_err, nullptr,
            std::numeric_limits<float>::quiet_NaN(),
            nested_rot_bodies.empty() ? nullptr : &nested_rot_bodies)) {
        summary.error = "nested hierarchy build failed: " + nested_err;
        return false;
    }

    auto scheduler = std::make_unique<coollbm::NestedLbmScheduler>(nested.make_scheduler_levels());
    scheduler->set_interface_hook(
        [](coollbm::NestedLbmLevel& upper,
           coollbm::NestedLbmLevel& lower,
           const coollbm::NestedExchangePhase phase) {
            if (coollbm::NestedVolumetricBridge::supported(upper, lower))
                coollbm::NestedVolumetricBridge::exchange(upper, lower, phase);
            else if (phase != coollbm::NestedExchangePhase::BeforeFinerStep ||
                     lower.solver->time() == 2ull * upper.solver->time())
                coollbm::NestedMacroPlaneBridge::exchange(upper, lower);
        });

    // Optional nested VK turbulence inlet
    std::vector<std::unique_ptr<coollbm::bc::VonKarmanInletUpdater>> vk_updaters;
    if (deck.vk_inlet.enable) {
        vk_updaters.resize(nested.levels.size());
        uint active_vk = 0u;
        for (std::size_t li = 0u; li < nested.levels.size(); ++li) {
            const auto& owned = nested.levels[li];
            const float ratio = static_cast<float>(owned.plan.ratio_to_coarse);
            coollbm::bc::VkInletRuntimeConfig vk_cfg =
                coollbm::bc::make_vk_runtime_config(deck.vk_inlet, bsummary.downstream_bc_token);
            vk_cfg.coordinate_scale = 1.0f / ratio;
            vk_cfg.coordinate_offset = float3(
                0.5f * vk_cfg.coordinate_scale - 0.5f,
                0.5f * vk_cfg.coordinate_scale - 0.5f,
                static_cast<float>(owned.plan.z_begin_agl_si / coarse_dx + 1.0) -
                    static_cast<float>(owned.plan.physical_first_z()) * vk_cfg.coordinate_scale);
            vk_cfg.allow_top_face = (li == 0u);
            vk_cfg.has_top_coordinate_z = vk_cfg.allow_top_face;
            vk_cfg.top_coordinate_z = static_cast<float>(seed.nz - 1u);
            auto upd = std::make_unique<coollbm::bc::VonKarmanInletUpdater>(vk_cfg);
            if (upd->initialize(*owned.solver)) {
                vk_updaters[li] = std::move(upd);
                ++active_vk;
            }
        }
        if (active_vk > 0u) {
            scheduler->set_level_before_step_hook(
                [&](coollbm::NestedLbmLevel& lvl, const double time_si, const std::uint64_t) {
                    const double coarse_t = time_si / deck.resolved_dt;
                    for (std::size_t i = 0u; i < nested.levels.size(); ++i) {
                        if (nested.levels[i].solver.get() == lvl.solver && vk_updaters[i]) {
                            vk_updaters[i]->update_at_lattice_time(*lvl.solver, coarse_t);
                            break;
                        }
                    }
                });
        }
    }

    scheduler->initialize();

    // Preprocess-only grid/voxelization preview mode for nested hierarchy
    if (!controller.preview_grid_output().empty()) {
        coollbm::NestedStitchedFields stitched_preview;
        std::string stitch_err;
        if (!coollbm::stitch_nested_physical_fields(nested, stitched_preview, stitch_err)) {
            summary.error = "nested grid preview stitching failed: " + stitch_err;
            return false;
        }
        bool preview_ok = true;
        if (coollbm::mpi_is_root()) {
            const std::filesystem::path out_vtk = controller.preview_grid_output();
            std::error_code ec;
            if (out_vtk.has_parent_path()) std::filesystem::create_directories(out_vtk.parent_path(), ec);
            coollbm::PhysicalGridView view;
            view.nx = stitched_preview.nx;
            view.ny = stitched_preview.ny;
            view.nz = stitched_preview.nz;
            view.origin_x = deck.origin[0] + 0.5 * static_cast<double>(stitched_preview.dx_si);
            view.origin_y = deck.origin[1] + 0.5 * static_cast<double>(stitched_preview.dx_si);
            view.origin_z = ground_top_z + 0.5 * static_cast<double>(stitched_preview.dx_si);
            view.spacing_x = static_cast<double>(stitched_preview.dx_si);
            view.spacing_y = static_cast<double>(stitched_preview.dx_si);
            view.spacing_z = static_cast<double>(stitched_preview.dx_si);
            view.velocity_xyz = stitched_preview.u.data();
            view.density = stitched_preview.rho.data();
            view.flags = stitched_preview.flags.data();
            view.velocity_scale = 1.0 / deck.resolved_u_scale;
            view.density_scale = deck.density;
            if (deck.thermal_enabled && !stitched_preview.temperature.empty()) {
                view.temperature = stitched_preview.temperature.data();
                view.temperature_scale = deck.resolved_temp_scale();
                view.temperature_offset = deck.resolved_temp_offset();
            }
            std::string perr;
            if (!coollbm::write_global_structured_vtk(out_vtk.string(), view, perr)) {
                summary.error = "nested grid preview VTK write failed: " + perr;
                preview_ok = false;
            } else {
                controller.emit_event("preview_grid_ready", 0u, "nested grid voxelization preview ready", out_vtk.string());
            }
        }
        preview_ok = broadcast_root_bool(preview_ok);
        summary.preprocess_seconds = preprocess_before_solver + prep_clock.stop();
        controller.emit_stage("preprocess", "finished");
        summary.succeeded = preview_ok;
        return preview_ok;
    }

    const bool resumed_from_checkpoint = !controller.resume_checkpoint().empty();

    // Statistics
    std::uint64_t avg_start = 0u, avg_window = 0u;
    compute_statistics_window(deck, avg_start, avg_window);
    const bool stats_need_m2 = deck.statistics_turbulence.tke || deck.statistics_turbulence.ti || deck.statistics_turbulence.tls;
    bool nested_stats_active = false;
    if (avg_window > 0u) {
        nested_stats_active = true;
        for (auto& owned : nested.levels) {
            if (!owned.solver->enable_statistics(deck.thermal_enabled, 0u, stats_need_m2)) {
                nested_stats_active = false;
                break;
            }
        }
        if (!nested_stats_active) {
            for (auto& owned : nested.levels) owned.solver->disable_statistics();
        } else {
            for (auto& owned : nested.levels) owned.solver->reset_statistics();
        }
    }

    // Simultaneous nested Lagrangian particle advection
    std::unique_ptr<coollbm::NestedParticleAdvection> particles;
    if (deck.particles.enabled) {
        std::vector<coollbm::NestedParticleAdvectionLevel> plevels;
        plevels.reserve(nested.levels.size());
        for (const auto& owned : nested.levels) {
            coollbm::NestedParticleAdvectionLevel pl;
            pl.solver = owned.solver.get();
            pl.ratio_to_coarse = owned.plan.ratio_to_coarse;
            pl.physical_first_z = owned.plan.physical_first_z();
            pl.physical_end_z = owned.plan.physical_end_z();
            pl.lower_ghost_z = owned.plan.lower_ghost_z();
            pl.upper_ghost_z = owned.plan.upper_ghost_z();
            pl.spacing_m = owned.plan.dx_si;
            pl.z_begin_agl_m = owned.plan.z_begin_agl_si;
            pl.z_end_agl_m = owned.plan.z_end_agl_si;
            pl.lattice_origin_m = {
                deck.origin[0] + 0.5 * owned.plan.dx_si,
                deck.origin[1] + 0.5 * owned.plan.dx_si,
                ground_top_z + owned.plan.z_begin_agl_si +
                    (0.5 - static_cast<double>(owned.plan.physical_first_z())) * owned.plan.dx_si
            };
            pl.label = owned.plan.label;
            plevels.push_back(std::move(pl));
        }
        particles = std::make_unique<coollbm::NestedParticleAdvection>(
            std::move(plevels), deck.particles, deck.resolved_dt, deck.resolved_steps,
            deck.base_dir, output_dir / "particles", deck.output_prefix);
        particles->initialize();
        if (!resumed_from_checkpoint) {
            particles->write_snapshot_if_due(0u, true);
        }
        summary.particles_total = particles->particle_count();
        log_info("Nested particle advection initialized: count=" + std::to_string(summary.particles_total) +
                 ", substeps=" + std::to_string(particles->substeps_per_coarse_step()) + "/coarse");
    }

    // GPU-resident Aeroacoustics (vertical nested hierarchy)
    std::unique_ptr<coollbm::acoustics::AcousticsRuntime> acoustics;
    if (deck.acoustics.any_active()) {
        std::vector<coollbm::acoustics::LevelBinding> ac_levels;
        ac_levels.reserve(nested.levels.size());
        for (auto& owned : nested.levels) {
            coollbm::acoustics::LevelBinding lb;
            lb.solver = owned.solver.get();
            lb.dx_phys = owned.plan.dx_si;
            lb.dt_phys = deck.resolved_dt / static_cast<double>(std::max<std::uint32_t>(1u, owned.plan.ratio_to_coarse));
            lb.ratio_to_coarse = owned.plan.ratio_to_coarse;
            lb.label = owned.plan.label;
            lb.origin_phys = {
                deck.origin[0] + 0.5 * owned.plan.dx_si,
                deck.origin[1] + 0.5 * owned.plan.dx_si,
                ground_top_z + owned.plan.z_begin_agl_si +
                    (0.5 - static_cast<double>(owned.plan.physical_first_z())) * owned.plan.dx_si
            };
            ac_levels.push_back(std::move(lb));
        }
        acoustics = std::make_unique<coollbm::acoustics::AcousticsRuntime>(
            std::move(ac_levels),
            deck.acoustics,
            build_acoustics_scaling(deck),
            deck.resolved_steps,
            deck.base_dir,
            output_dir,
            deck.output_prefix);
        std::string ac_err;
        if (!acoustics->initialize(ac_err)) {
            summary.error = "Nested acoustics initialization failed: " + ac_err;
            return false;
        }
    }

    // Resolve Cartesian probes onto owning nested levels
    std::vector<ResolvedGenericProbe> probes;
    for (const ProbeSpec& spec : deck.probes) {
        ResolvedGenericProbe p;
        p.name = spec.name;
        p.interval = spec.interval;
        const std::uint32_t count = spec.is_line ? spec.count : 1u;
        for (std::uint32_t i = 0u; i < count; ++i) {
            const double t = (count > 1u) ? static_cast<double>(i) / static_cast<double>(count - 1u) : 0.0;
            const std::array<double, 3> pos = spec.is_line
                ? std::array<double, 3>{
                    spec.start[0] + t * (spec.end[0] - spec.start[0]),
                    spec.start[1] + t * (spec.end[1] - spec.start[1]),
                    spec.start[2] + t * (spec.end[2] - spec.start[2])}
                : spec.position;
            const double z_rel = std::clamp(pos[2] - ground_top_z, 0.0, physical_air_height - 1.0e-9);
            std::size_t owner = nested.levels.size() - 1u;
            for (std::size_t li = 0u; li < nested.levels.size(); ++li) {
                const auto& lp = nested.levels[li].plan;
                if (z_rel >= lp.z_begin_agl_si && z_rel < lp.z_end_agl_si) {
                    owner = li;
                    break;
                }
            }
            const auto& owned = nested.levels[owner];
            const double ldx = owned.plan.dx_si;
            const long long ix = std::clamp<long long>(
                std::llround((pos[0] - deck.origin[0]) / ldx - 0.5), 0ll, static_cast<long long>(owned.plan.nx - 1u));
            const long long iy = std::clamp<long long>(
                std::llround((pos[1] - deck.origin[1]) / ldx - 0.5), 0ll, static_cast<long long>(owned.plan.ny - 1u));
            const long long iz_phys = std::clamp<long long>(
                std::llround((z_rel - owned.plan.z_begin_agl_si) / ldx - 0.5),
                0ll, static_cast<long long>(owned.plan.physical_nz - 1u));
            const uint iz = owned.plan.physical_first_z() + static_cast<uint>(iz_phys);
            p.coords.push_back({
                deck.origin[0] + (static_cast<double>(ix) + 0.5) * ldx,
                deck.origin[1] + (static_cast<double>(iy) + 0.5) * ldx,
                ground_top_z + owned.plan.z_begin_agl_si + (static_cast<double>(iz_phys) + 0.5) * ldx});
            p.nested_bindings.push_back({owner, owned.solver->grid().index(static_cast<uint>(ix), static_cast<uint>(iy), iz)});
        }
        probes.push_back(std::move(p));
    }

    // Configure GPU device probe gatherers per nested level so probe steps
    // transfer only a few dozen bytes instead of downloading full 3D grids.
    std::vector<std::vector<ulong>> level_probe_cells(nested.levels.size());
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> probe_device_slots(probes.size());
    for (std::size_t pi = 0u; pi < probes.size(); ++pi) {
        probe_device_slots[pi].reserve(probes[pi].nested_bindings.size());
        for (const auto& binding : probes[pi].nested_bindings) {
            const std::size_t slot = level_probe_cells[binding.first].size();
            level_probe_cells[binding.first].push_back(binding.second);
            probe_device_slots[pi].push_back({binding.first, slot});
        }
    }
    bool nested_device_probes = !probes.empty();
    for (std::size_t li = 0u; li < nested.levels.size(); ++li) {
        if (level_probe_cells[li].empty()) continue;
        if (!nested.levels[li].solver->configure_probes(level_probe_cells[li], 0u)) {
            nested_device_probes = false;
            break;
        }
    }
    if (!nested_device_probes) {
        for (auto& owned : nested.levels) owned.solver->disable_probes();
    }
    std::vector<std::vector<float>> nested_probe_scratch(nested.levels.size());

    std::vector<coollbm::solver::Solver*> nested_solvers;
    nested_solvers.reserve(nested.levels.size());
    for (auto& owned : nested.levels) nested_solvers.push_back(owned.solver.get());

    std::uint64_t start_step = 0u;
    if (resumed_from_checkpoint) {
        std::string chk_err;
        if (!read_checkpoint_file(controller.resume_checkpoint(), nested_solvers, start_step, chk_err)) {
            summary.error = "Nested checkpoint resume failed: " + chk_err;
            return false;
        }
        scheduler->restore_clock(start_step);
        log_info("Resumed nested solver (" + std::to_string(nested_solvers.size()) +
                 " levels) from checkpoint at coarse step " + std::to_string(start_step) +
                 " (target " + std::to_string(deck.resolved_steps) + ").");
        controller.emit_event("resumed_checkpoint", start_step, "loaded nested checkpoint",
                              controller.resume_checkpoint().string());
    }

    summary.preprocess_seconds = preprocess_before_solver + prep_clock.stop();
    controller.emit_stage("preprocess", "finished");
    controller.emit_stage("solve", "started");

    Clock solve_clock;
    coollbm::app::begin_nested_progress(
        scheduler.get(), scheduler->levels(), start_step, deck.resolved_steps);
    const double u_si_factor = 1.0 / deck.resolved_u_scale;
    const double rho_si_factor = deck.density;
    const double temp_scale = deck.resolved_temp_scale();
    const double temp_offset = deck.resolved_temp_offset();
    const double inv_sound_speed = 1.0 / deck.sound_speed_lbm();
    const double ambient_T_lu = deck.ambient_temperature_lbm();
    std::uint64_t avg_count = 0u;
    std::uint64_t completed_steps = start_step;
    LiveMonitorHistoryState mon_state;
    if (controller.telemetry_enabled()) {
        mon_state.open(output_dir, deck.output_prefix, resumed_from_checkpoint, start_step);
    }
    int live_preview_slot = 0;

    const bool any_field_output = deck.output_vtk || deck.output_vtkhdf || deck.output_netcdf;
    SnapshotIoWorker io_worker;
    auto stitched_slot = std::make_shared<coollbm::NestedStitchedFields>();
    std::optional<std::uint64_t> last_instantaneous_step;

    auto make_nested_view = [&]() -> coollbm::PhysicalGridView {
        coollbm::PhysicalGridView view;
        view.nx = stitched_slot->nx;
        view.ny = stitched_slot->ny;
        view.nz = stitched_slot->nz;
        view.origin_x = deck.origin[0] + 0.5 * static_cast<double>(stitched_slot->dx_si);
        view.origin_y = deck.origin[1] + 0.5 * static_cast<double>(stitched_slot->dx_si);
        view.origin_z = ground_top_z + 0.5 * static_cast<double>(stitched_slot->dx_si);
        view.spacing_x = static_cast<double>(stitched_slot->dx_si);
        view.spacing_y = static_cast<double>(stitched_slot->dx_si);
        view.spacing_z = static_cast<double>(stitched_slot->dx_si);
        view.velocity_xyz = stitched_slot->u.data();
        view.density = stitched_slot->rho.data();
        view.flags = stitched_slot->flags.data();
        view.velocity_scale = u_si_factor;
        view.density_scale = rho_si_factor;
        if (deck.thermal_enabled && !stitched_slot->temperature.empty()) {
            view.temperature = stitched_slot->temperature.data();
            view.temperature_scale = temp_scale;
            view.temperature_offset = temp_offset;
        }
        return view;
    };

    auto write_nested_snapshot = [&](const std::uint64_t snap_step, const std::string& category,
                                     const bool async, std::string* primary_out = nullptr) -> bool {
        io_worker.drain(manifest);
        std::string stitch_err;
        if (!coollbm::stitch_nested_physical_fields(nested, *stitched_slot, stitch_err)) {
            summary.error = "nested field stitching failed: " + stitch_err;
            return false;
        }
        if (category == "instantaneous") last_instantaneous_step = snap_step;
        if (!any_field_output || !coollbm::mpi_is_root()) {
            return true;
        }
        const coollbm::PhysicalGridView view = make_nested_view();
        if (async) {
            auto slot_ref = stitched_slot;
            const bool ctl_enabled = controller.enabled();
            io_worker.submit([&deck, &controller, ctl_enabled, view, output_dir, snap_step, category, slot_ref](std::vector<ManifestArtifact>& arts) {
                const std::string primary = write_physical_field_products(deck, view, output_dir, snap_step, &arts, category);
                if (!primary.empty() && ctl_enabled) {
                    controller.emit_event("live_field", snap_step, "nested unsteady frame ready", primary);
                }
            });
        } else {
            std::vector<ManifestArtifact> arts;
            const std::string primary = write_physical_field_products(deck, view, output_dir, snap_step, &arts, category);
            for (auto& a : arts) manifest.record(std::move(a));
            if (primary_out) *primary_out = primary;
        }
        return true;
    };

    auto emit_nested_live_preview = [&](const std::uint64_t snap_step,
                                        const std::uint32_t stride_override = 0u,
                                        const bool force_sync = false) {
        if (!force_sync && io_worker.is_busy()) return;
        io_worker.drain(manifest);
        std::string stitch_err;
        if (!coollbm::stitch_nested_physical_fields(nested, *stitched_slot, stitch_err)) return;
        controller.mark_live_field_emitted();
        if (!coollbm::mpi_is_root()) return;
        const coollbm::PhysicalGridView view = make_nested_view();
        const int slot = (live_preview_slot++) & 1;
        const std::uint32_t req_stride = stride_override > 0u ? stride_override : controller.live_field_stride();
        const std::uint32_t stride = resolve_live_preview_stride(stitched_slot->cell_count(), req_stride);
        if (force_sync) {
            const std::string path = write_atomic_live_preview_vtk(view, output_dir, slot, stride);
            if (!path.empty()) {
                controller.emit_event("live_field", snap_step, "in-situ nested field ready", path);
            }
            return;
        }
        auto slot_ref = stitched_slot;
        io_worker.submit([&controller, view, output_dir, snap_step, slot, stride, slot_ref](std::vector<ManifestArtifact>&) {
            const std::string path = write_atomic_live_preview_vtk(view, output_dir, slot, stride);
            if (!path.empty()) {
                controller.emit_event("live_field", snap_step, "in-situ nested field ready", path);
            }
        });
    };

    const std::uint32_t keep_chk = std::max<std::uint32_t>(1u, deck.checkpoint_keep_count);
    std::uint32_t auto_chk_slot = select_initial_auto_chk_slot(output_dir, keep_chk, controller.resume_checkpoint());
    auto last_auto_chk_clock = std::chrono::steady_clock::now();
    std::optional<std::uint64_t> last_saved_checkpoint_step;

    auto default_nested_chk_target = [&]() -> std::filesystem::path {
        return !controller.save_checkpoint().empty()
            ? controller.save_checkpoint()
            : (output_dir / "checkpoints" / "latest.clbmchk");
    };

    auto record_nested_chk_manifest = [&](const std::filesystem::path& target, const std::uint64_t chk_step) {
        if (!coollbm::mpi_is_root()) return;
        const auto& base_grid = nested.levels.front().solver->grid();
        ManifestArtifact art;
        art.category = "checkpoint";
        art.format = "clbmchk";
        art.relative_path = target.string();
        art.step = chk_step;
        art.time_s = static_cast<double>(chk_step) * deck.resolved_dt;
        art.dimensions = {base_grid.size(0u), base_grid.size(1u), base_grid.size(2u)};
        manifest.record(std::move(art));
    };

    auto save_nested_checkpoint = [&](const std::uint64_t chk_step, const bool record_manifest,
                                      const std::filesystem::path& target_override = {}) -> bool {
        const std::filesystem::path target = !target_override.empty()
            ? target_override
            : default_nested_chk_target();
        std::string chk_err;
        const auto& base_grid = nested.levels.front().solver->grid();
        if (write_checkpoint_file(target, nested_solvers, chk_step,
                                  static_cast<double>(chk_step) * deck.resolved_dt,
                                  base_grid.size(0u), base_grid.size(1u), base_grid.size(2u),
                                  chk_err)) {
            if (target_override.empty()) {
                last_saved_checkpoint_step = chk_step;
            }
            if (coollbm::mpi_is_root()) {
                if (record_manifest) {
                    record_nested_chk_manifest(target, chk_step);
                }
                controller.emit_event("checkpoint_saved", chk_step, "nested checkpoint saved", target.string());
            }
            return true;
        } else {
            log_warning("Nested checkpoint write failed: " + chk_err);
            return false;
        }
    };

    const AeroReferenceBasis nested_aero_basis = build_aero_reference(deck, geometries);
    const bool use_macro_bridge_macros = [&]() {
        for (std::size_t i = 0u; i + 1u < scheduler->levels().size(); ++i) {
            if (!coollbm::NestedVolumetricBridge::supported(scheduler->levels()[i], scheduler->levels()[i + 1u])) {
                return true;
            }
        }
        return false;
    }();
    const bool has_stopping_rules = deck.stop_residual_u.has_value() || deck.stop_max_mach_guard > 0.0;
    const std::uint64_t stopping_stride = std::max<std::uint64_t>(
        1u, std::min<std::uint64_t>(100u, std::max<std::uint64_t>(1u, deck.resolved_steps / 20u)));

    const std::uint64_t decision_stride = mpi_decision_stride();
    bool pending_snapshot = false;
    bool pending_live_preview = false;
    std::uint32_t pending_live_stride = 0u;
    std::uint32_t converged_streak = 0u;
    bool divergence_guarded = false;

    for (std::uint64_t step = start_step; step < deck.resolved_steps; ++step) {
        const std::uint64_t next_step = step + 1u;
        const bool need_stats = nested_stats_active && next_step >= avg_start &&
            next_step < avg_start + avg_window && ((next_step - avg_start) % deck.statistics_stride) == 0u;
        bool need_probe = false;
        for (const auto& p : probes) {
            if (next_step % p.interval == 0u) { need_probe = true; break; }
        }
        const bool need_unsteady = deck.unsteady_interval > 0u &&
            next_step >= deck.unsteady_start_step && (next_step % deck.unsteady_interval) == 0u;
        const bool stop_due = has_stopping_rules &&
            (next_step == deck.resolved_steps || (next_step % stopping_stride) == 0u);
        const bool sync_decision_now = (decision_stride <= 1u) ||
            (next_step == 1u) || (next_step == deck.resolved_steps) ||
            ((next_step % decision_stride) == 0u) || stop_due || controller.telemetry_step_due(next_step) ||
            pending_snapshot || pending_live_preview;
        StepSyncDecision step_dec;
        if (sync_decision_now) {
            if (coollbm::mpi_is_root()) {
                const bool t_due = controller.telemetry_due(next_step, next_step == deck.resolved_steps);
                const bool lp_due = !need_unsteady && !pending_snapshot &&
                    (pending_live_preview || (controller.live_field_due(false) && !io_worker.is_busy()));
                step_dec.telemetry_now = t_due ? 1u : 0u;
                step_dec.eval_monitor_now = (t_due || stop_due) ? 1u : 0u;
                step_dec.live_preview_now = lp_due ? 1u : 0u;
            }
            step_dec = broadcast_step_decision(step_dec);
        }
        const bool telemetry_now = (step_dec.telemetry_now != 0u);
        const bool eval_monitor_now = (step_dec.eval_monitor_now != 0u);
        const bool live_preview_now = (step_dec.live_preview_now != 0u);
        const bool need_macros = (particles != nullptr) || use_macro_bridge_macros ||
            need_stats || need_probe || need_unsteady || pending_snapshot ||
            eval_monitor_now || live_preview_now || next_step == deck.resolved_steps;
        const bool need_ac_p_only = !need_macros && acoustics &&
            acoustics->needs_full_domain_pressure_at_step(next_step);
        for (std::size_t li = 0u; li < nested.levels.size(); ++li) {
            nested.levels[li].solver->set_step_write_macros_mode(
                need_macros ? 1u : ((li == 0u && need_ac_p_only) ? 2u : 0u));
        }
        scheduler->advance_one_coarse_step();
        if (acoustics) {
            acoustics->sample_step(next_step);
        }
        if (particles) {
            particles->advance_after_coarse_step(step);
            particles->write_snapshot_if_due(next_step, false);
        }
        if (need_stats) {
            ++avg_count;
            for (auto& owned : nested.levels) owned.solver->sample_statistics(static_cast<ulong>(avg_count));
        }
        if (need_probe) {
            const double t_now = static_cast<double>(next_step) * deck.resolved_dt;
            if (nested_device_probes) {
                for (std::size_t li = 0u; li < nested.levels.size(); ++li) {
                    if (!level_probe_cells[li].empty()) {
                        nested.levels[li].solver->sample_probes(nested_probe_scratch[li]);
                    }
                }
                for (std::size_t pi = 0u; pi < probes.size(); ++pi) {
                    auto& p = probes[pi];
                    if (next_step % p.interval != 0u) continue;
                    p.times.push_back(t_now);
                    for (const auto& slot_ref : probe_device_slots[pi]) {
                        const auto& buf = nested_probe_scratch[slot_ref.first];
                        const std::size_t b = slot_ref.second * 3u;
                        p.velocities.push_back(static_cast<float>(buf[b] * u_si_factor));
                        p.velocities.push_back(static_cast<float>(buf[b + 1u] * u_si_factor));
                        p.velocities.push_back(static_cast<float>(buf[b + 2u] * u_si_factor));
                    }
                }
            } else {
                for (auto& owned : nested.levels) owned.solver->velocity().download_to_root();
                if (coollbm::mpi_is_root()) {
                    for (auto& p : probes) {
                        if (next_step % p.interval != 0u) continue;
                        p.times.push_back(t_now);
                        for (const auto& binding : p.nested_bindings) {
                            const auto& vel = nested.levels[binding.first].solver->velocity();
                            p.velocities.push_back(static_cast<float>(vel.x[binding.second] * u_si_factor));
                            p.velocities.push_back(static_cast<float>(vel.y[binding.second] * u_si_factor));
                            p.velocities.push_back(static_cast<float>(vel.z[binding.second] * u_si_factor));
                        }
                    }
                }
            }
        }
        if (need_unsteady) {
            if (!write_nested_snapshot(next_step, "instantaneous", /*async=*/true)) return false;
            controller.mark_live_field_emitted();
        } else if (live_preview_now) {
            const std::uint32_t req_stride = pending_live_preview ? pending_live_stride : 0u;
            pending_live_preview = false;
            pending_live_stride = 0u;
            emit_nested_live_preview(next_step, req_stride, false);
        }
        if (pending_snapshot) {
            pending_snapshot = false;
            std::string snap_path;
            if (!write_nested_snapshot(next_step, "snapshot", /*async=*/false, &snap_path)) return false;
            std::string merr;
            if (coollbm::mpi_is_root()) manifest.write(merr);
            controller.emit_event("snapshot", next_step, "on-demand nested snapshot written", snap_path);
        }
        completed_steps = next_step;
        coollbm::app::run_progress().advance(next_step);

        if (eval_monitor_now) {
            const auto snap = coollbm::app::run_progress().snapshot();
            LiveTelemetrySample sample;
            sample.step = next_step;
            sample.total_steps = deck.resolved_steps;
            sample.time_s = static_cast<double>(next_step) * deck.resolved_dt;
            sample.elapsed_s = snap.elapsed;
            sample.steps_per_second = snap.steps_per_second;
            sample.mlups = snap.mlups();
            sample.bandwidth_gbs = snap.bandwidth_gbs();
            sample.eta_s = snap.eta;
            if (sample.steps_per_second <= 0.0 && snap.elapsed > 1.0e-4 && next_step > start_step) {
                sample.steps_per_second = static_cast<double>(next_step - start_step) / snap.elapsed;
                sample.mlups = static_cast<double>(snap.work.cell_updates) * sample.steps_per_second * 1.0e-6;
                sample.bandwidth_gbs = static_cast<double>(snap.work.bytes) * sample.steps_per_second * 1.0e-9;
                if (sample.total_steps > next_step && sample.steps_per_second > 0.0) {
                    sample.eta_s = static_cast<double>(sample.total_steps - next_step) / sample.steps_per_second;
                }
            }
            sample.active_particles = particles ? particles->particle_count() : 0u;
            sample.levels = static_cast<std::uint32_t>(nested.levels.size());

            // Volume-weighted GPU live field reduction across all nested levels
            double vol_total = 0.0, sum_mass = 0.0, sum_ke = 0.0;
            double vol_u_mag = 0.0, vol_u_sq = 0.0, vol_rdev2 = 0.0;
            double max_u_lu = 0.0;
            double vol_T = 0.0, sum_rho_T_vol = 0.0;
            double min_T_lu = 1.0e30, max_T_lu = -1.0e30;
            bool any_temp = false;
            for (auto& owned : nested.levels) {
                const coollbm::solver::LiveFieldMetrics lm = owned.solver->live_field_metrics();
                if (!lm.valid) continue;
                const double dx_l = (deck.unit_mode == UnitMode::SI) ? owned.plan.dx_si : (1.0 / static_cast<double>(owned.plan.ratio_to_coarse));
                const double dV = dx_l * dx_l * dx_l;
                vol_total += static_cast<double>(lm.fluid_cells) * dV;
                sum_mass += lm.sum_rho * rho_si_factor * dV;
                sum_ke += lm.sum_ke * rho_si_factor * dV * u_si_factor * u_si_factor;
                vol_u_mag += lm.sum_u_mag * dV;
                vol_u_sq += lm.sum_u_sq * dV;
                vol_rdev2 += lm.sum_rho_dev_sq * dV;
                if (lm.max_u > max_u_lu) max_u_lu = lm.max_u;
                if (lm.has_temperature) {
                    any_temp = true;
                    vol_T += lm.sum_T * dV;
                    sum_rho_T_vol += (lm.sum_rho_T - ambient_T_lu * lm.sum_rho) * temp_scale * rho_si_factor * dV;
                    if (lm.min_T < min_T_lu) min_T_lu = lm.min_T;
                    if (lm.max_T > max_T_lu) max_T_lu = lm.max_T;
                }
            }
            bool have_prev_u = false;
            if (vol_total > 0.0) {
                const double mean_u_lu = vol_u_mag / vol_total;
                const double rms_u_lu = std::sqrt(std::max(0.0, vol_u_sq / vol_total));
                const double mean_rho_lu = (sum_mass / std::max(rho_si_factor, 1.0e-12)) / vol_total;
                const double rho_dev_rms_lu = std::sqrt(std::max(0.0, vol_rdev2 / vol_total));
                sample.max_u = max_u_lu * u_si_factor;
                sample.mean_u = mean_u_lu * u_si_factor;
                sample.rms_u = rms_u_lu * u_si_factor;
                sample.max_mach = max_u_lu * inv_sound_speed;
                sample.kinetic_energy = sum_ke;
                sample.mean_kinetic_energy = (sum_mass > 0.0) ? (sum_ke / sum_mass) : 0.0;
                sample.fluid_mass = sum_mass;
                sample.mean_rho = mean_rho_lu * rho_si_factor;
                sample.rho_dev_rms = rho_dev_rms_lu * rho_si_factor;
                have_prev_u = (mon_state.prev_mean_u >= 0.0);
                if (have_prev_u) {
                    sample.residual_u = std::fabs(mean_u_lu - mon_state.prev_mean_u) / std::max(mean_u_lu, 1.0e-12);
                }
                if (mon_state.prev_mean_rho >= 0.0) {
                    sample.residual_rho = std::fabs(mean_rho_lu - mon_state.prev_mean_rho) / std::max(mean_rho_lu, 1.0e-12);
                }
                if (mon_state.prev_ke >= 0.0) {
                    sample.residual_ke = std::fabs(sum_ke - mon_state.prev_ke) / std::max(sum_ke, 1.0e-12);
                }
                mon_state.prev_mean_u = mean_u_lu;
                mon_state.prev_mean_rho = mean_rho_lu;
                mon_state.prev_ke = sum_ke;
                if (any_temp) {
                    sample.has_temperature = true;
                    const double mean_T_lu = vol_T / vol_total;
                    sample.mean_temp = mean_T_lu * temp_scale + temp_offset;
                    sample.min_temp = min_T_lu * temp_scale + temp_offset;
                    sample.max_temp = max_T_lu * temp_scale + temp_offset;
                    sample.thermal_energy = sum_rho_T_vol;
                    if (mon_state.has_prev_temp) {
                        sample.residual_temp = std::fabs(sample.mean_temp - mon_state.prev_mean_temp) /
                                               std::max(std::fabs(sample.mean_temp), 1.0e-12);
                    }
                    mon_state.prev_mean_temp = sample.mean_temp;
                    mon_state.has_prev_temp = true;
                }
            }
            if (telemetry_now) {
                {
                    bool any_reaction = false;
                    double tot_fx = 0.0, tot_fy = 0.0, tot_fz = 0.0;
                    double tot_mx = 0.0, tot_my = 0.0, tot_mz = 0.0;
                    for (auto& owned : nested.levels) {
                        double lfx = 0.0, lfy = 0.0, lfz = 0.0, ltx = 0.0, lty = 0.0, ltz = 0.0;
                        bool lvl_has = false;
                        if (owned.solver->has_immersed_forcing()) {
                            const auto ist = coollbm::surface_ibm::statistics(*owned.solver);
                            if (ist.valid) {
                                lvl_has = true;
                                lfx += (double)ist.reaction_force_lu.x;
                                lfy += (double)ist.reaction_force_lu.y;
                                lfz += (double)ist.reaction_force_lu.z;
                                ltx += (double)ist.reaction_torque_lu.x;
                                lty += (double)ist.reaction_torque_lu.y;
                                ltz += (double)ist.reaction_torque_lu.z;
                            }
                        }
                        if (owned.solver->has_rotating_voxels()) {
                            const auto rv = owned.solver->rotating_voxels()->reaction();
                            if (rv.valid) {
                                lvl_has = true;
                                lfx += (double)rv.force_lu.x;
                                lfy += (double)rv.force_lu.y;
                                lfz += (double)rv.force_lu.z;
                                ltx += (double)rv.torque_lu.x;
                                lty += (double)rv.torque_lu.y;
                                ltz += (double)rv.torque_lu.z;
                            }
                        }
                        if (!lvl_has) continue;
                        any_reaction = true;
                        const double ldx = (deck.unit_mode == UnitMode::SI)
                            ? owned.plan.dx_si : (1.0 / static_cast<double>(owned.plan.ratio_to_coarse));
                        const double lf_scale = (deck.unit_mode == UnitMode::SI)
                            ? (rho_si_factor * ldx * ldx * u_si_factor * u_si_factor) : (ldx * ldx);
                        const double lt_scale = lf_scale * ldx;
                        const double fx_p = lfx * lf_scale, fy_p = lfy * lf_scale, fz_p = lfz * lf_scale;
                        const double tx_p = ltx * lt_scale, ty_p = lty * lt_scale, tz_p = ltz * lt_scale;
                        const double ox = deck.origin[0] + 0.5 * ldx;
                        const double oy = deck.origin[1] + 0.5 * ldx;
                        const double oz = ground_top_z + owned.plan.z_begin_agl_si +
                            (0.5 - static_cast<double>(owned.plan.physical_first_z())) * ldx;
                        const double rx = nested_aero_basis.moment_center[0] - ox;
                        const double ry = nested_aero_basis.moment_center[1] - oy;
                        const double rz = nested_aero_basis.moment_center[2] - oz;
                        tot_fx += fx_p; tot_fy += fy_p; tot_fz += fz_p;
                        tot_mx += tx_p - (ry * fz_p - rz * fy_p);
                        tot_my += ty_p - (rz * fx_p - rx * fz_p);
                        tot_mz += tz_p - (rx * fy_p - ry * fx_p);
                    }
                    if (any_reaction) {
                        sample.has_forces = true;
                        sample.force_x = tot_fx; sample.force_y = tot_fy; sample.force_z = tot_fz;
                        sample.force_mag = std::sqrt(tot_fx * tot_fx + tot_fy * tot_fy + tot_fz * tot_fz);
                        sample.torque_x = tot_mx; sample.torque_y = tot_my; sample.torque_z = tot_mz;
                        const double f_drag = tot_fx * nested_aero_basis.drag_dir[0] + tot_fy * nested_aero_basis.drag_dir[1] + tot_fz * nested_aero_basis.drag_dir[2];
                        const double f_lift = tot_fx * nested_aero_basis.lift_dir[0] + tot_fy * nested_aero_basis.lift_dir[1] + tot_fz * nested_aero_basis.lift_dir[2];
                        const double f_side = tot_fx * nested_aero_basis.side_dir[0] + tot_fy * nested_aero_basis.side_dir[1] + tot_fz * nested_aero_basis.side_dir[2];
                        sample.cd = f_drag / nested_aero_basis.q_inf_area;
                        sample.cl = f_lift / nested_aero_basis.q_inf_area;
                        sample.cs = f_side / nested_aero_basis.q_inf_area;
                        sample.cm_x = tot_mx / nested_aero_basis.q_inf_area_len;
                        sample.cm_y = tot_my / nested_aero_basis.q_inf_area_len;
                        sample.cm_z = tot_mz / nested_aero_basis.q_inf_area_len;
                    }
                }
                for (const auto& p : probes) {
                    if (p.velocities.size() >= 3u) {
                        const std::size_t n = p.velocities.size();
                        const double ux = p.velocities[n - 3u];
                        const double uy = p.velocities[n - 2u];
                        const double uz = p.velocities[n - 1u];
                        sample.probes.push_back({p.name, ux, uy, uz, std::sqrt(ux * ux + uy * uy + uz * uz)});
                    }
                }
                mon_state.append(sample);
                controller.emit_telemetry(sample);
            }

            if (deck.stop_max_mach_guard > 0.0 &&
                (!std::isfinite(sample.max_mach) || !std::isfinite(sample.mean_u) ||
                 sample.max_mach > deck.stop_max_mach_guard)) {
                divergence_guarded = true;
                summary.stopped_clean = false;
                summary.succeeded = false;
                summary.error = "Nested divergence guard triggered at coarse step " + std::to_string(next_step) +
                                " (max_mach=" + std::to_string(sample.max_mach) +
                                " > limit " + std::to_string(deck.stop_max_mach_guard) + ").";
                log_warning(summary.error + " Stopping safely and preserving prior healthy checkpoints.");
                controller.emit_event("divergence_guard", next_step,
                                      "max_mach exceeded guard limit; stopped preserving prior healthy checkpoint");
                break;
            }
            if (deck.stop_residual_u.has_value() && have_prev_u && std::isfinite(sample.residual_u)) {
                if (sample.residual_u <= *deck.stop_residual_u) {
                    ++converged_streak;
                    if (converged_streak >= deck.stop_residual_patience) {
                        summary.stopped_clean = true;
                        log_info("Nested convergence criterion satisfied at coarse step " + std::to_string(next_step) +
                                 " (residual_u=" + std::to_string(sample.residual_u) + ").");
                        controller.emit_event("converged", next_step, "residual convergence criterion satisfied");
                        break;
                    }
                } else {
                    converged_streak = 0u;
                }
            }
        }

        if (!divergence_guarded && (deck.checkpoint_interval_steps > 0u || deck.checkpoint_interval_minutes > 0.0)) {
            bool due_chk = false;
            if (coollbm::mpi_is_root()) {
                if (deck.checkpoint_interval_steps > 0u && (next_step % deck.checkpoint_interval_steps) == 0u) {
                    due_chk = true;
                }
                if (!due_chk && deck.checkpoint_interval_minutes > 0.0) {
                    const double mins = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_auto_chk_clock).count() / 60.0;
                    if (mins >= deck.checkpoint_interval_minutes) due_chk = true;
                }
            }
            due_chk = broadcast_root_bool(due_chk);
            if (due_chk) {
                if (keep_chk <= 1u) {
                    save_nested_checkpoint(next_step, false);
                } else {
                    std::uint32_t slot = auto_chk_slot % keep_chk;
                    std::filesystem::path roll_path =
                        output_dir / "checkpoints" / ("auto_" + std::to_string(slot) + ".clbmchk");
                    std::error_code eq_ec;
                    if (!controller.resume_checkpoint().empty() &&
                        std::filesystem::equivalent(roll_path, controller.resume_checkpoint(), eq_ec) && !eq_ec) {
                        ++auto_chk_slot;
                        slot = auto_chk_slot % keep_chk;
                        roll_path = output_dir / "checkpoints" / ("auto_" + std::to_string(slot) + ".clbmchk");
                    }
                    ++auto_chk_slot;
                    if (save_nested_checkpoint(next_step, false, roll_path)) {
                        std::string cp_err;
                        const std::filesystem::path latest_target = default_nested_chk_target();
                        if (copy_checkpoint_file_atomic(roll_path, latest_target, cp_err)) {
                            last_saved_checkpoint_step = next_step;
                        } else {
                            log_warning("Failed to update latest nested checkpoint mirror: " + cp_err);
                        }
                    }
                }
                last_auto_chk_clock = std::chrono::steady_clock::now();
            }
        }

        auto handle_nested_paused_action = [&](const CooperativePollResult& act) {
            if (act.pull_field_requested) {
                emit_nested_live_preview(next_step, act.pull_field_stride_override, /*force_sync=*/true);
            }
            if (act.snapshot_requested) {
                std::string snap_path;
                if (write_nested_snapshot(next_step, "snapshot", /*async=*/false, &snap_path)) {
                    std::string merr;
                    if (coollbm::mpi_is_root()) manifest.write(merr);
                    controller.emit_event("snapshot", next_step, "on-demand nested snapshot written", snap_path);
                }
            }
            if (act.checkpoint_requested) {
                save_nested_checkpoint(next_step, false);
            }
        };

        const CooperativePollResult ctl = controller.poll_between_steps(next_step, handle_nested_paused_action);
        if (ctl.pull_field_requested) {
            if (!need_macros && !ctl.stop_and_save && next_step < deck.resolved_steps) {
                pending_live_preview = true;
                pending_live_stride = ctl.pull_field_stride_override;
            } else {
                emit_nested_live_preview(next_step, ctl.pull_field_stride_override, false);
            }
        }
        if (ctl.snapshot_requested) {
            if (!need_macros && !ctl.stop_and_save && next_step < deck.resolved_steps) {
                pending_snapshot = true;
            } else {
                std::string snap_path;
                if (!write_nested_snapshot(next_step, "snapshot", /*async=*/false, &snap_path)) return false;
                std::string merr;
                if (coollbm::mpi_is_root()) manifest.write(merr);
                controller.emit_event("snapshot", next_step, "on-demand nested snapshot written", snap_path);
            }
        }
        if (ctl.checkpoint_requested) {
            save_nested_checkpoint(next_step, false);
        }
        if (ctl.stop_and_save) {
            summary.stopped_clean = true;
            break;
        }
    }

    coollbm::app::run_progress().end(scheduler.get());
    controller.emit_stage("solve", "finished");
    controller.emit_stage("output", "started");
    summary.solve_seconds = solve_clock.stop();
    summary.steps_completed = completed_steps;
    summary.avg_samples = avg_count;
    mon_state.finalize(manifest, completed_steps, static_cast<double>(completed_steps) * deck.resolved_dt);

    if (!controller.save_checkpoint().empty() && !divergence_guarded) {
        const std::filesystem::path final_chk = default_nested_chk_target();
        std::error_code chk_ec;
        if (last_saved_checkpoint_step.has_value() && *last_saved_checkpoint_step == completed_steps &&
            std::filesystem::is_regular_file(resolve_rank_checkpoint_path(final_chk), chk_ec) && !chk_ec) {
            record_nested_chk_manifest(final_chk, completed_steps);
        } else {
            save_nested_checkpoint(completed_steps, true);
        }
    }

    if (divergence_guarded) {
        io_worker.drain(manifest);
        finalize_acoustics_and_record(acoustics.get(), manifest, summary);
        write_probe_csvs(output_dir, deck.output_prefix, probes, &manifest, completed_steps,
                         static_cast<double>(completed_steps) * deck.resolved_dt);
        if (coollbm::mpi_is_root()) {
            std::error_code ec;
            std::filesystem::remove_all(output_dir / ".live", ec);
        }
        scheduler->finish();
        controller.emit_stage("output", "finished");
        summary.succeeded = false;
        return false;
    }

    if (particles) {
        particles->write_snapshot_if_due(completed_steps, true);
        summary.particles_migrated = particles->migrated_particles();
        summary.particles_cross_level = particles->level_migrated_particles();
        log_info("Nested particle migrations: " + std::to_string(summary.particles_migrated) +
                 " (" + std::to_string(summary.particles_cross_level) + " cross-level)");
    }

    // Stitch physical fields across nested levels and write requested outputs
    // (skip redundant rewrite if unsteady loop already wrote this exact step).
    const bool already_wrote_final =
        last_instantaneous_step.has_value() && *last_instantaneous_step == completed_steps;
    if (!already_wrote_final) {
        if (!write_nested_snapshot(completed_steps, "instantaneous", /*async=*/false)) {
            return false;
        }
    }
    io_worker.drain(manifest);
    const coollbm::NestedStitchedFields& stitched = *stitched_slot;

    // Stitched mean-field VTK if statistics were enabled
    if (avg_count > 0u && nested_stats_active) {
        const bool is_root = coollbm::mpi_is_root();
        const ulong cells = is_root ? stitched.cell_count() : 0ull;
        std::vector<float> avg_u, avg_rho, avg_T, m2u, m2v, m2w;
        if (is_root) {
            avg_u.assign(static_cast<std::size_t>(3ull * cells), 0.0f);
            avg_rho.assign(static_cast<std::size_t>(cells), 1.0f);
            if (deck.thermal_enabled) avg_T.assign(static_cast<std::size_t>(cells), static_cast<float>(deck.ambient_temperature_lbm()));
            m2u.assign(static_cast<std::size_t>(cells), 0.0f);
            m2v.assign(static_cast<std::size_t>(cells), 0.0f);
            m2w.assign(static_cast<std::size_t>(cells), 0.0f);
        }

        const std::uint32_t finest_ratio = nested.geometry.common_finest_ratio;
        std::vector<float> lu, lrho, lt, lm2u, lm2v, lm2w;
        for (auto& owned : nested.levels) {
            const auto& lp = owned.plan;
            const std::uint32_t q = finest_ratio / lp.ratio_to_coarse;
            const std::uint64_t begin_fine = static_cast<std::uint64_t>(std::llround(lp.z_begin_agl_si / static_cast<double>(stitched.dx_si)));
            // Collective across MPI ranks: must run outside mpi_is_root().
            owned.solver->read_statistics(lu, lrho, lt, lm2u, lm2v, lm2w);
            owned.solver->disable_statistics();
            if (!is_root) continue;
            const std::uint32_t snx = owned.solver->grid().size(0u);
            const std::uint32_t sny = owned.solver->grid().size(1u);
            const bool has_t = !avg_T.empty() && !lt.empty();
            parallel_for(static_cast<ulong>(lp.physical_nz), [&](const ulong z_idx) {
                const std::uint32_t z = static_cast<std::uint32_t>(z_idx);
                const std::uint64_t oz0 = begin_fine + static_cast<std::uint64_t>(z) * q;
                const std::uint32_t sz = lp.physical_first_z() + z;
                for (std::uint32_t y = 0u; y < lp.ny; ++y) {
                    const std::uint64_t src_row = (y + static_cast<std::uint64_t>(sz) * sny) * snx;
                    for (std::uint32_t x = 0u; x < lp.nx; ++x) {
                        const std::uint64_t src = src_row + x;
                        const float u0 = lu[3ull * src];
                        const float u1 = lu[3ull * src + 1ull];
                        const float u2 = lu[3ull * src + 2ull];
                        const float r0 = lrho[src];
                        const float v0 = lm2u[src];
                        const float v1 = lm2v[src];
                        const float v2 = lm2w[src];
                        const float t0 = has_t ? lt[src] : 0.0f;
                        for (std::uint32_t qz = 0u; qz < q && oz0 + qz < stitched.nz; ++qz) {
                            const std::uint64_t z_dst = (oz0 + qz) * stitched.ny;
                            for (std::uint32_t qy = 0u; qy < q; ++qy) {
                                const std::uint64_t row_dst = (static_cast<std::uint64_t>(y) * q + qy + z_dst) * stitched.nx + static_cast<std::uint64_t>(x) * q;
                                for (std::uint32_t qx = 0u; qx < q; ++qx) {
                                    const std::uint64_t dst = row_dst + qx;
                                    avg_u[3ull * dst] = u0;
                                    avg_u[3ull * dst + 1ull] = u1;
                                    avg_u[3ull * dst + 2ull] = u2;
                                    avg_rho[dst] = r0;
                                    m2u[dst] = v0;
                                    m2v[dst] = v1;
                                    m2w[dst] = v2;
                                    if (has_t) avg_T[dst] = t0;
                                }
                            }
                        }
                    }
                }
            });
        }
        if (is_root) {
            const std::filesystem::path vtk_dir = output_dir / "vtk";
            std::filesystem::create_directories(vtk_dir);
            const std::string avg_path =
                (vtk_dir / (deck.output_prefix + "_avg_" + format_step_suffix(completed_steps) + ".vtk")).string();
            const float3 origin_f(
                static_cast<float>(deck.origin[0] + 0.5 * static_cast<double>(stitched.dx_si)),
                static_cast<float>(deck.origin[1] + 0.5 * static_cast<double>(stitched.dx_si)),
                static_cast<float>(ground_top_z + 0.5 * static_cast<double>(stitched.dx_si)));
            coollbm::run::write_avg_vtk(
                avg_path, stitched.nx, stitched.ny, stitched.nz,
                avg_u.data(), avg_rho.data(), avg_T.empty() ? nullptr : avg_T.data(), stitched.flags.data(),
                m2u.data(), m2v.data(), m2w.data(), static_cast<ulong>(avg_count),
                deck.unit_mode == UnitMode::SI, deck.statistics_turbulence, true, 0u,
                stitched.dx_si, &origin_f);
            ManifestArtifact avg_art;
            avg_art.category = "time_average";
            avg_art.format = "vtk";
            avg_art.relative_path = avg_path;
            avg_art.step = completed_steps;
            avg_art.time_s = static_cast<double>(completed_steps) * deck.resolved_dt;
            avg_art.dimensions = {stitched.nx, stitched.ny, stitched.nz};
            avg_art.origin = {origin_f.x, origin_f.y, origin_f.z};
            avg_art.spacing = stitched.dx_si;
            avg_art.quantities = avg_manifest_quantities(deck);
            manifest.record(std::move(avg_art));
        }
    }

    finalize_acoustics_and_record(acoustics.get(), manifest, summary);
    write_probe_csvs(output_dir, deck.output_prefix, probes, &manifest, completed_steps,
                     static_cast<double>(completed_steps) * deck.resolved_dt);
    if (coollbm::mpi_is_root()) {
        std::error_code ec;
        std::filesystem::remove_all(output_dir / ".live", ec);
    }
    scheduler->finish();
    controller.emit_stage("output", "finished");
    summary.succeeded = true;
    return true;
}

bool run_box_nested_case(const CoolLBMDeck& deck,
                         const BuiltGeometrySet& root_geometries,
                         const BoundarySetupSummary& root_bsummary,
                         const std::filesystem::path& output_dir,
                         const double preprocess_before_solver,
                         CooperativeController& controller,
                         OutputManifestBuilder& manifest,
                         RunSummary& summary) {
    Clock prep_clock;
    const std::array<bool, 3> periodic_axes = {
        deck.faces[0].type == BoundaryType::Periodic && deck.faces[1].type == BoundaryType::Periodic,
        deck.faces[2].type == BoundaryType::Periodic && deck.faces[3].type == BoundaryType::Periodic,
        deck.faces[4].type == BoundaryType::Periodic && deck.faces[5].type == BoundaryType::Periodic
    };

    std::vector<coollbm::BoxRefinementRegion> regions;
    regions.reserve(deck.nesting_boxes.size());
    for (const auto& bx : deck.nesting_boxes) {
        coollbm::BoxRefinementRegion r;
        r.name = bx.name;
        r.min_si = bx.min_corner;
        r.max_si = bx.max_corner;
        if (bx.rotating_frame) {
            r.lrf.enabled = true;
            if (bx.has_rotation_center) {
                r.lrf.center_si = bx.rotation_center;
            } else {
                for (int a = 0; a < 3; ++a) {
                    r.lrf.center_si[a] = 0.5 * (bx.min_corner[a] + bx.max_corner[a]);
                }
            }
            constexpr double kPi = 3.14159265358979323846;
            const double ang_mag = std::sqrt(
                bx.angular_velocity[0] * bx.angular_velocity[0] +
                bx.angular_velocity[1] * bx.angular_velocity[1] +
                bx.angular_velocity[2] * bx.angular_velocity[2]);
            if (bx.rpm != 0.0) {
                const double ax_n = std::sqrt(
                    bx.rotation_axis[0] * bx.rotation_axis[0] +
                    bx.rotation_axis[1] * bx.rotation_axis[1] +
                    bx.rotation_axis[2] * bx.rotation_axis[2]);
                if (ax_n > 1.0e-12) {
                    r.lrf.axis = {bx.rotation_axis[0] / ax_n, bx.rotation_axis[1] / ax_n, bx.rotation_axis[2] / ax_n};
                } else {
                    r.lrf.axis = {0.0, 0.0, 1.0};
                }
                r.lrf.omega_rad_s = bx.rpm * (2.0 * kPi / 60.0);
            } else if (ang_mag > 1.0e-12) {
                r.lrf.axis = {
                    bx.angular_velocity[0] / ang_mag,
                    bx.angular_velocity[1] / ang_mag,
                    bx.angular_velocity[2] / ang_mag};
                r.lrf.omega_rad_s = ang_mag;
            } else {
                const double ax_n = std::sqrt(
                    bx.rotation_axis[0] * bx.rotation_axis[0] +
                    bx.rotation_axis[1] * bx.rotation_axis[1] +
                    bx.rotation_axis[2] * bx.rotation_axis[2]);
                r.lrf.axis = ax_n > 1.0e-12
                    ? std::array<double, 3>{bx.rotation_axis[0] / ax_n, bx.rotation_axis[1] / ax_n, bx.rotation_axis[2] / ax_n}
                    : std::array<double, 3>{0.0, 0.0, 1.0};
                r.lrf.omega_rad_s = 0.0;
            }
            r.lrf.initial_angle_rad = bx.initial_angle_deg * (kPi / 180.0);
            r.lrf.ramp_duration_s = bx.ramp_duration;
            r.lrf.cylinder_radius_si = bx.sliding_radius;
            if (bx.has_sliding_axial) {
                r.lrf.has_axial_bounds = true;
                r.lrf.cylinder_s_min_si = std::min(bx.sliding_s_min, bx.sliding_s_max);
                r.lrf.cylinder_s_max_si = std::max(bx.sliding_s_min, bx.sliding_s_max);
            } else if (bx.has_sliding_z) {
                if (std::fabs(r.lrf.axis[2]) < 0.999) {
                    summary.error = "[[nesting.boxes]] '" + bx.name +
                                    "': sliding_z_min/max requires rotation_axis aligned with +/-z (use sliding_s_min/max for tilted axes)";
                    return false;
                }
                const double s0 = (bx.sliding_z_min - r.lrf.center_si[2]) * r.lrf.axis[2];
                const double s1 = (bx.sliding_z_max - r.lrf.center_si[2]) * r.lrf.axis[2];
                r.lrf.has_axial_bounds = true;
                r.lrf.cylinder_s_min_si = std::min(s0, s1);
                r.lrf.cylinder_s_max_si = std::max(s0, s1);
            }
        }
        regions.push_back(std::move(r));
    }

    coollbm::BoxNestingPlan plan;
    std::string plan_err;
    if (!coollbm::build_box_nesting_plan(
            deck.resolved_grid, deck.origin, deck.resolved_dx, deck.resolved_dt,
            periodic_axes, regions, plan, plan_err, deck.gpu_split)) {
        summary.error = "invalid 3D box nesting plan: " + plan_err;
        return false;
    }

    const std::size_t n_levels = plan.levels.size();
    struct OwnedBoxLevel {
        coollbm::BoxLevelPlan plan{};
        CoolLBMDeck level_deck{};
        BuiltGeometrySet geoms{};
        BoundarySetupSummary bsummary{};
        std::unique_ptr<coollbm::solver::Solver> solver;
    };
    std::vector<OwnedBoxLevel> levels(n_levels);

    const bool buoyancy_req = deck.thermal_enabled && deck.buoyancy;
    const float beta_lbm = buoyancy_req
        ? (deck.unit_mode == UnitMode::SI ? units.beta(static_cast<float>(deck.thermal_expansion))
                                          : static_cast<float>(deck.thermal_expansion))
        : 0.0f;
    const Coriolis_Configuration cor = get_coriolis_configuration();
    const Damping_Configuration root_damping = get_damping_configuration();

    std::uint64_t total_updates_per_coarse = 0u;
    std::uint64_t total_traffic_per_coarse = 0u;
    const std::uint64_t bytes_per_cell = coollbm::solver::cell_cost(lattice_storage()).traffic;

    for (std::size_t li = 0u; li < n_levels; ++li) {
        OwnedBoxLevel& lv = levels[li];
        lv.plan = plan.levels[li];
        const double ratio = static_cast<double>(lv.plan.ratio_to_coarse);

        // Clone deck tailored to this level's exact coordinate system and dx/dt.
        lv.level_deck = deck;
        lv.level_deck.origin = lv.plan.origin_si;
        lv.level_deck.resolved_grid = lv.plan.resolution;
        lv.level_deck.resolution = lv.plan.resolution;
        lv.level_deck.has_resolution = true;
        lv.level_deck.resolved_dx = lv.plan.dx_si;
        lv.level_deck.resolved_dt = lv.plan.dt_si;
        lv.level_deck.size = {
            static_cast<double>(lv.plan.resolution[0]) * lv.plan.dx_si,
            static_cast<double>(lv.plan.resolution[1]) * lv.plan.dx_si,
            static_cast<double>(lv.plan.resolution[2]) * lv.plan.dx_si
        };
        lv.level_deck.resolved_nu_lbm = deck.resolved_nu_lbm * ratio;
        lv.level_deck.resolved_alpha_lbm = deck.resolved_alpha_lbm * ratio;
        lv.level_deck.nesting_enabled = false;
        lv.level_deck.nesting_boxes.clear();
        lv.level_deck.nesting_z_interfaces.clear();
        for (auto& g : lv.level_deck.geometries) {
            if (g.ramp_steps > 0u) g.ramp_steps *= lv.plan.ratio_to_coarse;
        }
        for (int f = 0; f < 6; ++f) {
            if (!lv.plan.is_physical_face[f]) {
                lv.level_deck.faces[f].type = BoundaryType::Periodic;
            }
        }

        // Scale/gate outer damping layers per level: only apply top_sponge on
        // levels touching the physical sky face, and buffer_nudging only on levels
        // touching the configured downstream physical lateral boundary.
        Damping_Configuration lv_damp = root_damping;
        if (li > 0u) {
            if (lv_damp.top_sponge_active) {
                if (lv.plan.is_physical_face[5]) {
                    const int max_ns = lv.plan.resolution[2] > 2u ? static_cast<int>(lv.plan.resolution[2] - 2u) : 1;
                    lv_damp.sponge_n_cells = std::clamp(
                        static_cast<int>(std::lround(static_cast<double>(root_damping.sponge_n_cells) * ratio)), 1, max_ns);
                    lv_damp.sponge_inv_tau_lbmu = root_damping.sponge_inv_tau_lbmu / static_cast<float>(ratio);
                } else {
                    lv_damp.top_sponge_active = false;
                }
            }
            if (lv_damp.buffer_nudging_active) {
                const int df = lv_damp.buffer_downstream_face_id;
                const bool touches_df = (df >= 1 && df <= 4) && lv.plan.is_physical_face[df - 1];
                if (touches_df) {
                    const uint min_dim = std::min({lv.plan.resolution[0], lv.plan.resolution[1], lv.plan.resolution[2]});
                    const int max_nbuf = std::max(1, static_cast<int>(min_dim / 4u));
                    lv_damp.buffer_n_cells = std::clamp(
                        static_cast<int>(std::lround(static_cast<double>(root_damping.buffer_n_cells) * ratio)), 1, max_nbuf);
                    lv_damp.buffer_inv_tau_lbmu = root_damping.buffer_inv_tau_lbmu / static_cast<float>(ratio);
                } else {
                    lv_damp.buffer_nudging_active = false;
                }
            }
        }
        set_damping_configuration(lv_damp);

        // Build geometry scaled to this level's native lattice coordinates.
        std::string gerr;
        if (!build_geometries(lv.level_deck, lv.geoms, gerr)) {
            set_damping_configuration(root_damping);
            summary.error = "3D box level '" + lv.plan.label + "' geometry build failed: " + gerr;
            return false;
        }

        // Inside a Cylindrical Sliding-Mesh LRF level, any rotating geometry
        // co-rotating with the LRF frame becomes a 100% stationary exact-STL
        // body (reusing static CurvedWallRuntime Bouzidi / Reichardt WMLES with
        // zero fresh-cell sweeps and zero moving-voxel SDF discretization error).
        if (lv.plan.lrf.enabled) {
            const auto& lrf = lv.plan.lrf;
            const double om_lrf_x = lrf.omega_rad_s * lrf.axis[0];
            const double om_lrf_y = lrf.omega_rad_s * lrf.axis[1];
            const double om_lrf_z = lrf.omega_rad_s * lrf.axis[2];
            const double om_lrf_mag = std::fabs(lrf.omega_rad_s);
            for (BuiltGeometryItem& item : lv.geoms.items) {
                if (!item.is_rotating || !item.mesh_lu) continue;
                const double icx = lv.plan.origin_si[0] + (static_cast<double>(item.rotation_center_lu.x) + 0.5) * lv.plan.dx_si;
                const double icy = lv.plan.origin_si[1] + (static_cast<double>(item.rotation_center_lu.y) + 0.5) * lv.plan.dx_si;
                const double icz = lv.plan.origin_si[2] + (static_cast<double>(item.rotation_center_lu.z) + 0.5) * lv.plan.dx_si;
                const double dc = std::sqrt(
                    (icx - lrf.center_si[0]) * (icx - lrf.center_si[0]) +
                    (icy - lrf.center_si[1]) * (icy - lrf.center_si[1]) +
                    (icz - lrf.center_si[2]) * (icz - lrf.center_si[2]));
                const double ax_n = std::sqrt(
                    static_cast<double>(item.rotation_axis.x) * item.rotation_axis.x +
                    static_cast<double>(item.rotation_axis.y) * item.rotation_axis.y +
                    static_cast<double>(item.rotation_axis.z) * item.rotation_axis.z);
                const double iax = ax_n > 1.0e-12 ? (item.rotation_axis.x / ax_n) : 0.0;
                const double iay = ax_n > 1.0e-12 ? (item.rotation_axis.y / ax_n) : 0.0;
                const double iaz = ax_n > 1.0e-12 ? (item.rotation_axis.z / ax_n) : 1.0;
                const double om_item_si = static_cast<double>(item.omega_lu) / lv.plan.dt_si;
                const double dom = std::sqrt(
                    (om_item_si * iax - om_lrf_x) * (om_item_si * iax - om_lrf_x) +
                    (om_item_si * iay - om_lrf_y) * (om_item_si * iay - om_lrf_y) +
                    (om_item_si * iaz - om_lrf_z) * (om_item_si * iaz - om_lrf_z));
                const bool center_ok = (dc <= std::max(2.0 * lv.plan.dx_si, 1.0e-4));
                const bool omega_ok = (dom <= 1.0e-2 * std::max(1.0, om_lrf_mag));
                if (center_ok && omega_ok) {
                    const double dtheta = item.initial_angle_rad - lrf.initial_angle_rad;
                    if (std::fabs(dtheta) > 1.0e-7) {
                        const auto dR = coollbm::sliding_lrf_rotation_matrix(lrf.axis, dtheta);
                        const float3 piv = item.rotation_center_lu;
                        auto rot_pt = [&](float3& p) {
                            const double rx = p.x - piv.x, ry = p.y - piv.y, rz = p.z - piv.z;
                            p.x = static_cast<float>(piv.x + dR[0] * rx + dR[1] * ry + dR[2] * rz);
                            p.y = static_cast<float>(piv.y + dR[3] * rx + dR[4] * ry + dR[5] * rz);
                            p.z = static_cast<float>(piv.z + dR[6] * rx + dR[7] * ry + dR[8] * rz);
                        };
                        for (uint ti = 0u; ti < item.mesh_lu->triangle_number; ++ti) {
                            rot_pt(item.mesh_lu->p0[ti]);
                            rot_pt(item.mesh_lu->p1[ti]);
                            rot_pt(item.mesh_lu->p2[ti]);
                        }
                        item.mesh_lu->find_bounds();
                    }
                    item.is_rotating = false;
                    item.needs_moving_voxels = false;
                    item.use_moving_curved_wall = false;
                    item.omega_lu = 0.0f;
                    item.angular_velocity_lu = float3(0.0f);
                    item.velocity_lu = float3(0.0f);
                    const bool cw_req = (item.spec && item.spec->curved_wall.has_value())
                        ? *item.spec->curved_wall : deck.curved_wall.enabled;
                    item.use_curved_wall = cw_req && !item.use_surface_ibm;
                    if (coollbm::mpi_is_root()) {
                        log_info("3D Box Level " + lv.plan.label + " (Sliding LRF): mounted co-rotating geometry '" +
                                 (item.spec ? item.spec->name : std::string("unnamed")) + "' as stationary exact-STL body (curved_wall=" +
                                 std::string(item.use_curved_wall ? "true" : "false") + ").");
                    }
                }
            }
        }

        // Determine whether a geometry item on parent level `li` lies strictly inside
        // the next finer child box's covered C_in region (with safety margin).
        auto item_strictly_covered_by_child = [&](const BuiltGeometryItem& item) -> bool {
            if (li + 1u >= n_levels || !item.mesh_lu) return false;
            const auto& cp = plan.levels[li + 1u];
            if (cp.lrf.enabled) {
                // Check exact cylindrical containment inside the parent inner hole H
                // (with >= 1.5 coarse cells safety clearance from the hole boundary).
                const double R_allow = cp.lrf.cylinder_radius_si - 4.0 * lv.plan.dx_si;
                const double s_lo_allow = cp.lrf.cylinder_s_min_si + 4.0 * lv.plan.dx_si;
                const double s_hi_allow = cp.lrf.cylinder_s_max_si - 4.0 * lv.plan.dx_si;
                if (!(R_allow > 0.0 && s_hi_allow > s_lo_allow)) return false;
                const auto& ax = cp.lrf.axis;
                const auto& cc = cp.lrf.center_si;
                auto vert_ok = [&](const float3& v) -> bool {
                    const double px = lv.plan.origin_si[0] + (static_cast<double>(v.x) + 0.5) * lv.plan.dx_si - cc[0];
                    const double py = lv.plan.origin_si[1] + (static_cast<double>(v.y) + 0.5) * lv.plan.dx_si - cc[1];
                    const double pz = lv.plan.origin_si[2] + (static_cast<double>(v.z) + 0.5) * lv.plan.dx_si - cc[2];
                    const double s = px * ax[0] + py * ax[1] + pz * ax[2];
                    const double rx = px - s * ax[0], ry = py - s * ax[1], rz = pz - s * ax[2];
                    const double r = std::sqrt(std::max(0.0, rx * rx + ry * ry + rz * rz));
                    return (r <= R_allow) && (s >= s_lo_allow) && (s <= s_hi_allow);
                };
                for (uint ti = 0u; ti < item.mesh_lu->triangle_number; ++ti) {
                    if (!vert_ok(item.mesh_lu->p0[ti]) ||
                        !vert_ok(item.mesh_lu->p1[ti]) ||
                        !vert_ok(item.mesh_lu->p2[ti])) {
                        return false;
                    }
                }
                return true;
            }
            float pmin[3] = {item.mesh_lu->pmin.x, item.mesh_lu->pmin.y, item.mesh_lu->pmin.z};
            float pmax[3] = {item.mesh_lu->pmax.x, item.mesh_lu->pmax.y, item.mesh_lu->pmax.z};
            if (item.is_rotating && (item.needs_moving_voxels || item.use_surface_ibm)) {
                // Exact analytical AABB of the swept cylinder around (rotation_center_lu, rotation_axis).
                const float ax_len = std::sqrt(
                    item.rotation_axis.x * item.rotation_axis.x +
                    item.rotation_axis.y * item.rotation_axis.y +
                    item.rotation_axis.z * item.rotation_axis.z);
                const float3 ax = ax_len > 1.0e-12f
                    ? float3(item.rotation_axis.x / ax_len, item.rotation_axis.y / ax_len, item.rotation_axis.z / ax_len)
                    : float3(0.0f, 0.0f, 1.0f);
                const float3 c = item.rotation_center_lu;
                float s_min = std::numeric_limits<float>::infinity();
                float s_max = -std::numeric_limits<float>::infinity();
                float r_max_sq = 0.0f;
                const auto accum_vert = [&](const float3& v) {
                    const float rx = v.x - c.x, ry = v.y - c.y, rz = v.z - c.z;
                    const float s = rx * ax.x + ry * ax.y + rz * ax.z;
                    if (s < s_min) s_min = s;
                    if (s > s_max) s_max = s;
                    const float px = rx - s * ax.x, py = ry - s * ax.y, pz = rz - s * ax.z;
                    const float rsq = px * px + py * py + pz * pz;
                    if (rsq > r_max_sq) r_max_sq = rsq;
                };
                for (uint ti = 0u; ti < item.mesh_lu->triangle_number; ++ti) {
                    accum_vert(item.mesh_lu->p0[ti]);
                    accum_vert(item.mesh_lu->p1[ti]);
                    accum_vert(item.mesh_lu->p2[ti]);
                }
                if (std::isfinite(s_min) && std::isfinite(s_max)) {
                    const float r_max = std::sqrt(r_max_sq);
                    const float ac[3] = {ax.x, ax.y, ax.z};
                    const float cc[3] = {c.x, c.y, c.z};
                    for (int k = 0; k < 3; ++k) {
                        const float a0 = s_min * ac[k];
                        const float a1 = s_max * ac[k];
                        const float perp = r_max * std::sqrt(std::max(0.0f, 1.0f - ac[k] * ac[k]));
                        pmin[k] = cc[k] + std::min(a0, a1) - perp;
                        pmax[k] = cc[k] + std::max(a0, a1) + perp;
                    }
                }
            }
            for (int a = 0; a < 3; ++a) {
                if (!cp.is_physical_face[2 * a]) {
                    const float lo_req = static_cast<float>(cp.parent_min[a]) + 2.5f;
                    if (pmin[a] <= lo_req) return false;
                }
                if (!cp.is_physical_face[2 * a + 1]) {
                    const float hi_req = static_cast<float>(cp.parent_max[a] - 1u) - 2.5f;
                    if (pmax[a] >= hi_req) return false;
                }
            }
            return true;
        };

        bool level_has_moving_voxels = false;
        bool level_has_moving_curved_walls = false;
        bool level_has_curved_walls = false;
        bool level_has_surface_ibm = false;
        for (const BuiltGeometryItem& item : lv.geoms.items) {
            if (item_strictly_covered_by_child(item)) continue;
            if (item.is_rotating && item.needs_moving_voxels && item.mesh_lu) {
                level_has_moving_voxels = true;
                if (item.use_moving_curved_wall) level_has_moving_curved_walls = true;
            }
            if (item.use_curved_wall && item.mesh_lu) level_has_curved_walls = true;
            if (item.use_surface_ibm && item.mesh_lu) level_has_surface_ibm = true;
        }
        const bool level_compile_curved_walls = level_has_curved_walls || level_has_moving_curved_walls;

        bool level_free_slip = false;
        std::uint32_t level_pressure_mask = 0u;
        int level_temp_outlet_face = 0;
        for (int f = 0; f < 6; ++f) {
            if (!lv.plan.is_physical_face[f]) continue;
            if (lv.level_deck.faces[f].type == BoundaryType::FreeSlip) level_free_slip = true;
            if (lv.level_deck.faces[f].type == BoundaryType::Pressure) level_pressure_mask |= (1u << f);
            if (f < 4 && level_temp_outlet_face == 0 && !deck.is_kbc_compressible() &&
                (lv.level_deck.faces[f].type == BoundaryType::Open ||
                 lv.level_deck.faces[f].type == BoundaryType::Pressure)) {
                level_temp_outlet_face = f + 1;
            }
        }

        const float nu_lbm = static_cast<float>(lv.level_deck.resolved_nu_lbm);
        const float alpha_lbm = static_cast<float>(lv.level_deck.resolved_alpha_lbm);
        const float accel_scale = static_cast<float>((lv.plan.dt_si * lv.plan.dt_si) / lv.plan.dx_si);
        const float fx_lbm = static_cast<float>(deck.body_force[0]) * accel_scale;
        const float fy_lbm = static_cast<float>(deck.body_force[1]) * accel_scale;
        const float fz_lbm = static_cast<float>(deck.body_force[2]) * accel_scale;

        coollbm::solver::CaseCoefficients coeffs;
        coeffs.viscosity(nu_lbm).thermal(alpha_lbm, beta_lbm).volume_force(fx_lbm, fy_lbm, fz_lbm);

        coollbm::surface_ibm::Config lv_ibm_cfg = deck.surface_ibm;
        lv_ibm_cfg.enabled = level_has_surface_ibm;
        const coollbm::surface_ibm::ScopedConfig ibm_scope(lv_ibm_cfg);
        const Wall_Model_Level_Scope wm_scope(static_cast<float>(ratio), lv.plan.is_physical_face[4]);
        const Free_Slip_Boundaries_Scope fs_scope(level_free_slip);
        const Moving_Solid_Voxels_Scope mv_scope(level_has_moving_voxels);
        const Curved_Walls_Scope cw_scope(level_compile_curved_walls);
        Local_Rotating_Frame_Configuration lrf_cfg{};
        if (lv.plan.lrf.enabled) {
            lrf_cfg.enabled = true;
            lrf_cfg.pivot_x_lu = static_cast<float>((lv.plan.lrf.center_si[0] - lv.plan.origin_si[0]) / lv.plan.dx_si - 0.5);
            lrf_cfg.pivot_y_lu = static_cast<float>((lv.plan.lrf.center_si[1] - lv.plan.origin_si[1]) / lv.plan.dx_si - 0.5);
            lrf_cfg.pivot_z_lu = static_cast<float>((lv.plan.lrf.center_si[2] - lv.plan.origin_si[2]) / lv.plan.dx_si - 0.5);
        }
        const Local_Rotating_Frame_Scope lrf_scope(lrf_cfg);
        lv.solver = std::make_unique<coollbm::solver::Solver>(
            lv.plan.resolution[0], lv.plan.resolution[1], lv.plan.resolution[2],
            deck.gpu_split[0], deck.gpu_split[1], deck.gpu_split[2], coeffs);
        if (lv.plan.lrf.enabled) {
            const auto kin0 = coollbm::evaluate_sliding_lrf_kinematics(lv.plan.lrf, 0.0);
            const double om0_lu = kin0.omega_rad_s * lv.plan.dt_si;
            const double al0_lu = kin0.alpha_rad_s2 * lv.plan.dt_si * lv.plan.dt_si;
            lv.solver->set_rotation(
                static_cast<float>(om0_lu * lv.plan.lrf.axis[0]),
                static_cast<float>(om0_lu * lv.plan.lrf.axis[1]),
                static_cast<float>(om0_lu * lv.plan.lrf.axis[2]));
            lv.solver->set_angular_acceleration(
                static_cast<float>(al0_lu * lv.plan.lrf.axis[0]),
                static_cast<float>(al0_lu * lv.plan.lrf.axis[1]),
                static_cast<float>(al0_lu * lv.plan.lrf.axis[2]));
        } else {
            lv.solver->set_rotation(
                cor.omega_x_lbm / static_cast<float>(ratio),
                cor.omega_y_lbm / static_cast<float>(ratio),
                cor.omega_z_lbm / static_cast<float>(ratio));
        }
        if (buoyancy_req) {
            lv.solver->set_gravity(
                static_cast<float>(deck.gravity[0]) * accel_scale,
                static_cast<float>(deck.gravity[1]) * accel_scale,
                static_cast<float>(deck.gravity[2]) * accel_scale);
        } else {
            lv.solver->set_gravity(0.0f, 0.0f, 0.0f);
        }
        if (deck.thermal_enabled && level_temp_outlet_face != 0) {
            lv.solver->set_temperature_outlet_face(level_temp_outlet_face);
        }
        if (level_pressure_mask != 0u) {
            lv.solver->set_pressure_face_mask(level_pressure_mask);
        }

        // Voxelize only geometries not completely covered by a finer child box.
        voxelize_geometries(*lv.solver, lv.level_deck, lv.geoms, item_strictly_covered_by_child);
        std::string bc_err;
        if (!apply_initial_and_boundaries(*lv.solver, lv.level_deck, lv.bsummary, bc_err)) {
            set_damping_configuration(root_damping);
            summary.error = "3D box level '" + lv.plan.label + "' boundary setup failed: " + bc_err;
            return false;
        }
        // Transform initial lab-frame fluid velocity u_lab0 into LRF relative
        // velocity u'_0(g) = R(theta_0)^T * u_lab0 - Omega(0) x (g - pivot_lu).
        if (lv.plan.lrf.enabled) {
            const auto kin0 = coollbm::evaluate_sliding_lrf_kinematics(lv.plan.lrf, 0.0);
            const auto R0 = coollbm::sliding_lrf_rotation_matrix(lv.plan.lrf.axis, kin0.theta_rad);
            const double om0_lu = kin0.omega_rad_s * lv.plan.dt_si;
            const double ox0 = om0_lu * lv.plan.lrf.axis[0];
            const double oy0 = om0_lu * lv.plan.lrf.axis[1];
            const double oz0 = om0_lu * lv.plan.lrf.axis[2];
            const double px0 = (lv.plan.lrf.center_si[0] - lv.plan.origin_si[0]) / lv.plan.dx_si - 0.5;
            const double py0 = (lv.plan.lrf.center_si[1] - lv.plan.origin_si[1]) / lv.plan.dx_si - 0.5;
            const double pz0 = (lv.plan.lrf.center_si[2] - lv.plan.origin_si[2]) / lv.plan.dx_si - 0.5;
            for (uint d = 0u; d < lv.solver->local_count(); ++d) {
                auto& sub = lv.solver->local(d);
                const uchar* fl = sub.fields().flags.data();
                float* vel = sub.fields().velocity.data();
                const uint ex = sub.extent(0u), ey = sub.extent(1u), ez = sub.extent(2u);
                const int ox = sub.origin(0u), oy = sub.origin(1u), oz = sub.origin(2u);
                const ulong cells = sub.cells();
                const ulong plane = static_cast<ulong>(ex) * static_cast<ulong>(ey);
                for (uint lz = 0u; lz < ez; ++lz) {
                    const double rz = static_cast<double>(static_cast<int>(lz) + oz) - pz0;
                    for (uint ly = 0u; ly < ey; ++ly) {
                        const double ry = static_cast<double>(static_cast<int>(ly) + oy) - py0;
                        const ulong row = static_cast<ulong>(lz) * plane + static_cast<ulong>(ly) * ex;
                        for (uint lx = 0u; lx < ex; ++lx) {
                            const ulong idx = row + lx;
                            if ((fl[idx] & CELL_BOUNDARY_MASK) == CELL_SOLID) continue;
                            const double rx = static_cast<double>(static_cast<int>(lx) + ox) - px0;
                            const double ulx = static_cast<double>(vel[idx]);
                            const double uly = static_cast<double>(vel[cells + idx]);
                            const double ulz = static_cast<double>(vel[2ull * cells + idx]);
                            const double rux = R0[0] * ulx + R0[3] * uly + R0[6] * ulz;
                            const double ruy = R0[1] * ulx + R0[4] * uly + R0[7] * ulz;
                            const double ruz = R0[2] * ulx + R0[5] * uly + R0[8] * ulz;
                            vel[idx] = static_cast<float>(rux - (oy0 * rz - oz0 * ry));
                            vel[cells + idx] = static_cast<float>(ruy - (oz0 * rx - ox0 * rz));
                            vel[2ull * cells + idx] = static_cast<float>(ruz - (ox0 * ry - oy0 * rx));
                        }
                    }
                }
            }
        }
        lv.bsummary.temperature_outlet_face = level_temp_outlet_face;

        auto make_kin = [&](const BuiltGeometryItem& item) {
            coollbm::solver::RotatingBodyKinematics kin;
            kin.pivot_lu = item.rotation_center_lu;
            kin.axis = item.rotation_axis;
            kin.omega_rad_per_step = item.omega_lu;
            kin.initial_angle_rad = static_cast<float>(item.initial_angle_rad);
            kin.ramp_steps = item.ramp_steps;
            kin.linear_velocity_lu = item.velocity_lu;
            if (deck.thermal_enabled && item.spec && item.spec->temperature.has_value()) {
                kin.has_temperature = true;
                kin.temperature_lbm = (deck.unit_mode == UnitMode::SI)
                    ? units.T(static_cast<float>(*item.spec->temperature))
                    : static_cast<float>(*item.spec->temperature);
            }
            return kin;
        };

        if (level_has_moving_voxels) {
            std::vector<coollbm::solver::RotatingVoxelBodyInput> voxel_inputs;
            for (const BuiltGeometryItem& item : lv.geoms.items) {
                if (item_strictly_covered_by_child(item)) continue;
                if (!item.is_rotating || !item.needs_moving_voxels || !item.mesh_lu) continue;
                voxel_inputs.push_back(coollbm::solver::RotatingVoxelBodyInput{make_kin(item), item.mesh_lu.get()});
            }
            if (!voxel_inputs.empty()) {
                coollbm::solver::RotatingCurvedWallConfig mcw;
                if (level_has_moving_curved_walls) {
                    mcw.enabled = true;
                    mcw.wall_model = (deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::WallModel) ||
                        (deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::Auto && deck.wall_model.enabled);
                    mcw.exchange_distance_lu = deck.curved_wall.exchange_distance_lu;
                    mcw.kappa = deck.curved_wall.kappa;
                    mcw.smooth_wall_B = deck.curved_wall.smooth_wall_B;
                    mcw.z0_lu = (deck.curved_wall.z0_m > 0.0f && lv.plan.dx_si > 0.0)
                        ? static_cast<float>(static_cast<double>(deck.curved_wall.z0_m) / lv.plan.dx_si) : 0.0f;
                    mcw.nu_lbm = nu_lbm;
                }
                auto rv = std::make_unique<coollbm::solver::RotatingVoxelRuntime>(*lv.solver, voxel_inputs, mcw);
                rv->apply_state_at_step(0ull, /*update_host_flags=*/true);
                lv.solver->attach_rotating_voxels(std::move(rv));
            }
        }

        if (level_has_surface_ibm) {
            std::vector<coollbm::surface_ibm::Marker> markers;
            std::vector<coollbm::solver::RotatingBodyKinematics> ibm_rot_kin;
            std::string ibm_err;
            for (const BuiltGeometryItem& item : lv.geoms.items) {
                if (item_strictly_covered_by_child(item)) continue;
                if (!item.use_surface_ibm || !item.mesh_lu) continue;
                std::vector<coollbm::surface_ibm::Marker> body_markers;
                coollbm::surface_ibm::GeometryReport report;
                if (!coollbm::surface_ibm::build_surface_ibm_geometry(
                        *item.mesh_lu, lv_ibm_cfg, body_markers, report, ibm_err)) {
                    set_damping_configuration(root_damping);
                    summary.error = "3D box level '" + lv.plan.label + "' SurfaceIBM geometry failed: " + ibm_err;
                    return false;
                }
                if (item.is_rotating) {
                    const std::uint32_t bid = static_cast<std::uint32_t>(ibm_rot_kin.size() + 1u);
                    for (auto& mk : body_markers) mk.body_id = bid;
                    ibm_rot_kin.push_back(make_kin(item));
                }
                markers.insert(markers.end(), body_markers.begin(), body_markers.end());
            }
            for (std::size_t mi = 0u; mi < markers.size(); ++mi) {
                markers[mi].global_id = static_cast<std::uint64_t>(mi);
            }
            if (!markers.empty()) {
                coollbm::surface_ibm::attach(*lv.solver, markers, ibm_rot_kin);
                if (coollbm::mpi_is_root()) {
                    const auto stats = coollbm::surface_ibm::statistics(*lv.solver);
                    log_info("3D Box Level " + lv.plan.label + " SurfaceIBM attached: markers=" +
                             std::to_string(stats.markers) + ", active_cells=" + std::to_string(stats.active_cells) +
                             (ibm_rot_kin.empty() ? "" : (", rotating_bodies=" + std::to_string(ibm_rot_kin.size()))));
                }
            }
        }

        if (level_has_curved_walls) {
            std::vector<coollbm::solver::CurvedWallBodyInput> cw_inputs;
            for (const BuiltGeometryItem& item : lv.geoms.items) {
                if (item_strictly_covered_by_child(item)) continue;
                if (!item.use_curved_wall || !item.mesh_lu) continue;
                coollbm::solver::CurvedWallBodyInput bi;
                bi.mesh_lu = item.mesh_lu.get();
                bi.kinematics = make_kin(item);
                bi.has_motion = item.is_rotating ||
                    (item.velocity_lu.x != 0.0f || item.velocity_lu.y != 0.0f || item.velocity_lu.z != 0.0f);
                cw_inputs.push_back(bi);
            }
            if (!cw_inputs.empty()) {
                coollbm::solver::Curved_Wall_Configuration cw_cfg = deck.curved_wall;
                cw_cfg.enabled = true;
                cw_cfg.periodic_axes = lv.plan.is_periodic_axis;
                auto cw = std::make_unique<coollbm::solver::CurvedWallRuntime>(
                    *lv.solver, cw_cfg, cw_inputs, nu_lbm, static_cast<float>(lv.plan.dx_si));
                lv.solver->attach_curved_walls(std::move(cw));
            }
        }

        const std::uint64_t lv_updates = lv.plan.cell_count() * static_cast<std::uint64_t>(lv.plan.ratio_to_coarse);
        total_updates_per_coarse += lv_updates;
        total_traffic_per_coarse += lv_updates * bytes_per_cell;
        if (coollbm::mpi_is_root()) {
            log_info("3D Box Level " + lv.plan.label + " (ratio " + std::to_string(lv.plan.ratio_to_coarse) + "x): " +
                     std::to_string(lv.plan.resolution[0]) + "x" + std::to_string(lv.plan.resolution[1]) + "x" +
                     std::to_string(lv.plan.resolution[2]) + " = " + std::to_string(lv.plan.cell_count()) +
                     " cells, split=[" + std::to_string(deck.gpu_split[0]) + "," +
                     std::to_string(deck.gpu_split[1]) + "," + std::to_string(deck.gpu_split[2]) +
                     "], dx=" + std::to_string(lv.plan.dx_si) + ", nu_lbm=" + std::to_string(nu_lbm));
        }
    }
    set_damping_configuration(root_damping);

    std::vector<coollbm::solver::Solver*> raw_solvers;
    raw_solvers.reserve(n_levels);
    for (auto& lv : levels) raw_solvers.push_back(lv.solver.get());

    coollbm::BoxNestedScheduler scheduler(plan, raw_solvers);

    // Optional von Karman synthetic turbulence inlet on every level owning a physical inflow face.
    std::vector<std::unique_ptr<coollbm::bc::VonKarmanInletUpdater>> vk_updaters(n_levels);
    if (deck.vk_inlet.enable) {
        std::uint32_t active_vk = 0u;
        for (std::size_t li = 0u; li < n_levels; ++li) {
            auto& lv = levels[li];
            const float ratio = static_cast<float>(lv.plan.ratio_to_coarse);
            coollbm::bc::VkInletRuntimeConfig vk_cfg =
                coollbm::bc::make_vk_runtime_config(deck.vk_inlet, root_bsummary.downstream_bc_token);
            vk_cfg.coordinate_scale = 1.0f / ratio;
            vk_cfg.coordinate_offset = float3(
                static_cast<float>((lv.plan.origin_si[0] - deck.origin[0]) / deck.resolved_dx + 0.5 * vk_cfg.coordinate_scale - 0.5),
                static_cast<float>((lv.plan.origin_si[1] - deck.origin[1]) / deck.resolved_dx + 0.5 * vk_cfg.coordinate_scale - 0.5),
                static_cast<float>((lv.plan.origin_si[2] - deck.origin[2]) / deck.resolved_dx + 0.5 * vk_cfg.coordinate_scale - 0.5));
            vk_cfg.allow_top_face = lv.plan.is_physical_face[5];
            vk_cfg.has_top_coordinate_z = lv.plan.is_physical_face[5];
            vk_cfg.top_coordinate_z = static_cast<float>(deck.resolved_grid[2] - 1u);
            auto upd = std::make_unique<coollbm::bc::VonKarmanInletUpdater>(vk_cfg);
            if (upd->initialize(*lv.solver)) {
                vk_updaters[li] = std::move(upd);
                ++active_vk;
            }
        }
        if (active_vk > 0u) {
            scheduler.set_level_before_step_hook(
                [&](const std::size_t li, coollbm::solver::Solver& solver, const double time_si) {
                    if (li < vk_updaters.size() && vk_updaters[li]) {
                        vk_updaters[li]->update_at_lattice_time(solver, time_si / deck.resolved_dt);
                    }
                });
        }
    }

    std::string init_err;
    if (!scheduler.initialize(init_err)) {
        summary.error = "3D box scheduler initialization failed: " + init_err;
        return false;
    }

    const double u_si_factor = 1.0 / deck.resolved_u_scale;
    const double rho_si_factor = deck.density;
    const double temp_scale = deck.resolved_temp_scale();
    const double temp_offset = deck.resolved_temp_offset();
    const double inv_sound_speed = 1.0 / deck.sound_speed_lbm();
    const double ambient_T_lu = deck.ambient_temperature_lbm();

    // Preprocess-only grid/voxelization preview mode (--preview-grid)
    if (!controller.preview_grid_output().empty()) {
        auto& lv0 = levels.front();
        lv0.solver->flags().download_to_root();
        lv0.solver->velocity().download_to_root();
        lv0.solver->density().download_to_root();
        if (deck.thermal_enabled) lv0.solver->temperature().download_to_root();
        bool preview_ok = true;
        if (coollbm::mpi_is_root()) {
            const uint nx0 = lv0.plan.resolution[0], ny0 = lv0.plan.resolution[1], nz0 = lv0.plan.resolution[2];
            const std::size_t n0 = static_cast<std::size_t>(lv0.plan.cell_count());
            std::vector<uchar> fl(n0);
            std::vector<float> ux(n0), uy(n0), uz(n0), rho(n0), temp;
            lv0.solver->flags().copy_contiguous_component(0u, fl.data(), 0u, nz0);
            lv0.solver->velocity().copy_contiguous_component(0u, ux.data(), 0u, nz0);
            lv0.solver->velocity().copy_contiguous_component(1u, uy.data(), 0u, nz0);
            lv0.solver->velocity().copy_contiguous_component(2u, uz.data(), 0u, nz0);
            lv0.solver->density().copy_contiguous_component(0u, rho.data(), 0u, nz0);
            if (deck.thermal_enabled) {
                temp.resize(n0);
                lv0.solver->temperature().copy_contiguous_component(0u, temp.data(), 0u, nz0);
            }
            coollbm::PhysicalGridView view;
            view.nx = nx0; view.ny = ny0; view.nz = nz0;
            view.origin_x = lv0.plan.origin_si[0] + 0.5 * lv0.plan.dx_si;
            view.origin_y = lv0.plan.origin_si[1] + 0.5 * lv0.plan.dx_si;
            view.origin_z = lv0.plan.origin_si[2] + 0.5 * lv0.plan.dx_si;
            view.spacing_x = lv0.plan.dx_si; view.spacing_y = lv0.plan.dx_si; view.spacing_z = lv0.plan.dx_si;
            view.velocity_x = ux.data(); view.velocity_y = uy.data(); view.velocity_z = uz.data();
            view.density = rho.data(); view.flags = fl.data();
            view.temperature = temp.empty() ? nullptr : temp.data();
            view.velocity_scale = u_si_factor; view.density_scale = rho_si_factor;
            view.temperature_scale = temp_scale; view.temperature_offset = temp_offset;
            const std::filesystem::path out_vtk = controller.preview_grid_output();
            std::error_code ec;
            if (out_vtk.has_parent_path()) std::filesystem::create_directories(out_vtk.parent_path(), ec);
            std::string io_err;
            preview_ok = coollbm::write_global_structured_vtk(out_vtk.string(), view, io_err);
            if (!preview_ok) {
                summary.error = "3D box preview VTK write failed: " + io_err;
            } else {
                controller.emit_event("preview_grid", 0u, "3D box-nested grid preview written", out_vtk.string());
            }
        }
        summary.preprocess_seconds = preprocess_before_solver + prep_clock.stop();
        controller.emit_stage("preprocess", "finished");
        summary.succeeded = broadcast_root_bool(preview_ok);
        return summary.succeeded;
    }

    // Optional bit-for-bit multi-level checkpoint resume (--resume)
    std::uint64_t start_step = 0u;
    bool resumed_from_checkpoint = false;
    if (!controller.resume_checkpoint().empty()) {
        std::string chk_err;
        if (!read_checkpoint_file(controller.resume_checkpoint(), raw_solvers, start_step, chk_err)) {
            summary.error = "3D box checkpoint resume failed: " + chk_err;
            return false;
        }
        scheduler.restore_clock(start_step);
        resumed_from_checkpoint = true;
        if (coollbm::mpi_is_root()) {
            log_info("Resumed 3D box-nested run from checkpoint '" + controller.resume_checkpoint().string() +
                     "' at coarse step " + std::to_string(start_step) + ".");
            controller.emit_event("resumed", start_step, "resumed 3D box-nested simulation from checkpoint",
                                  controller.resume_checkpoint().string());
        }
    }

    // Statistics
    std::uint64_t avg_start = 0u, avg_window = 0u;
    compute_statistics_window(deck, avg_start, avg_window);
    const bool stats_need_m2 = deck.statistics_turbulence.tke || deck.statistics_turbulence.ti || deck.statistics_turbulence.tls;
    bool box_stats_active = false;
    if (avg_window > 0u) {
        box_stats_active = true;
        for (auto& lv : levels) {
            if (!lv.solver->enable_statistics(deck.thermal_enabled, 0u, stats_need_m2)) {
                box_stats_active = false;
                break;
            }
        }
        if (!box_stats_active) {
            for (auto& lv : levels) lv.solver->disable_statistics();
        } else {
            for (auto& lv : levels) lv.solver->reset_statistics();
        }
    }

    // Resolve Cartesian probes onto the finest containing 3D box level
    std::vector<ResolvedGenericProbe> probes;
    for (const ProbeSpec& spec : deck.probes) {
        ResolvedGenericProbe p;
        p.name = spec.name;
        p.interval = spec.interval;
        const std::uint32_t count = spec.is_line ? spec.count : 1u;
        for (std::uint32_t i = 0u; i < count; ++i) {
            const double t = (count > 1u) ? static_cast<double>(i) / static_cast<double>(count - 1u) : 0.0;
            const std::array<double, 3> pos = spec.is_line
                ? std::array<double, 3>{
                    spec.start[0] + t * (spec.end[0] - spec.start[0]),
                    spec.start[1] + t * (spec.end[1] - spec.start[1]),
                    spec.start[2] + t * (spec.end[2] - spec.start[2])}
                : spec.position;
            std::size_t owner = 0u;
            for (std::size_t li = n_levels; li-- > 0u;) {
                const auto& lp = levels[li].plan;
                const double bx0 = lp.origin_si[0] + static_cast<double>(lp.phys_lo[0]) * lp.dx_si;
                const double by0 = lp.origin_si[1] + static_cast<double>(lp.phys_lo[1]) * lp.dx_si;
                const double bz0 = lp.origin_si[2] + static_cast<double>(lp.phys_lo[2]) * lp.dx_si;
                const double bx1 = lp.origin_si[0] + static_cast<double>(lp.phys_hi[0]) * lp.dx_si;
                const double by1 = lp.origin_si[1] + static_cast<double>(lp.phys_hi[1]) * lp.dx_si;
                const double bz1 = lp.origin_si[2] + static_cast<double>(lp.phys_hi[2]) * lp.dx_si;
                if (pos[0] >= bx0 && pos[0] <= bx1 && pos[1] >= by0 && pos[1] <= by1 && pos[2] >= bz0 && pos[2] <= bz1) {
                    owner = li;
                    break;
                }
            }
            const auto& lp = levels[owner].plan;
            const long long ix = std::clamp<long long>(
                std::llround((pos[0] - lp.origin_si[0]) / lp.dx_si - 0.5),
                static_cast<long long>(lp.phys_lo[0]), static_cast<long long>(lp.phys_hi[0] - 1u));
            const long long iy = std::clamp<long long>(
                std::llround((pos[1] - lp.origin_si[1]) / lp.dx_si - 0.5),
                static_cast<long long>(lp.phys_lo[1]), static_cast<long long>(lp.phys_hi[1] - 1u));
            const long long iz = std::clamp<long long>(
                std::llround((pos[2] - lp.origin_si[2]) / lp.dx_si - 0.5),
                static_cast<long long>(lp.phys_lo[2]), static_cast<long long>(lp.phys_hi[2] - 1u));
            p.coords.push_back({
                lp.origin_si[0] + (static_cast<double>(ix) + 0.5) * lp.dx_si,
                lp.origin_si[1] + (static_cast<double>(iy) + 0.5) * lp.dx_si,
                lp.origin_si[2] + (static_cast<double>(iz) + 0.5) * lp.dx_si});
            p.nested_bindings.push_back({owner, levels[owner].solver->grid().index(
                static_cast<uint>(ix), static_cast<uint>(iy), static_cast<uint>(iz))});
        }
        probes.push_back(std::move(p));
    }

    std::vector<std::vector<ulong>> level_probe_cells(n_levels);
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> probe_device_slots(probes.size());
    for (std::size_t pi = 0u; pi < probes.size(); ++pi) {
        for (const auto& b : probes[pi].nested_bindings) {
            const std::size_t slot = level_probe_cells[b.first].size();
            level_probe_cells[b.first].push_back(b.second);
            probe_device_slots[pi].push_back({b.first, slot});
        }
    }
    bool box_device_probes = !probes.empty();
    for (std::size_t li = 0u; li < n_levels; ++li) {
        if (!level_probe_cells[li].empty() && !levels[li].solver->configure_probes(level_probe_cells[li], 0u)) {
            box_device_probes = false;
            break;
        }
    }
    std::vector<std::vector<float>> box_probe_scratch(n_levels);

    // Optional SGS diagnostics CSV
    std::ofstream sgs_csv;
    if (coollbm::mpi_is_root() && deck.sgs.enabled && deck.sgs_diagnostics_interval > 0u) {
        const std::filesystem::path ddir = output_dir / "diagnostics";
        std::error_code ec;
        std::filesystem::create_directories(ddir, ec);
        sgs_csv.open(ddir / (deck.output_prefix + "_sgs.csv"),
                     resumed_from_checkpoint ? (std::ios::out | std::ios::app) : (std::ios::out | std::ios::trunc));
        if (sgs_csv.is_open() && !resumed_from_checkpoint) {
            sgs_csv << "step,time_s,mean_nu_t_lbm,max_nu_t_lbm,cells\n";
        }
    }

    // MPI-safe per-level snapshot and live-preview helpers (collective download_to_root across all ranks)
    const bool any_field_output = deck.output_vtk || deck.output_vtkhdf || deck.output_netcdf;
    SnapshotIoWorker io_worker;
    int live_preview_slot = 0;
    std::uint64_t last_instantaneous_step = std::numeric_limits<std::uint64_t>::max();

    auto write_box_snapshot = [&](const std::uint64_t snap_step,
                                  const std::string& category,
                                  const bool async,
                                  std::string* primary_out = nullptr) -> bool {
        if (!any_field_output) return true;
        io_worker.drain(manifest);
        struct LevelSnapBuf {
            CoolLBMDeck out_deck{};
            uint nx = 0u, ny = 0u, nz = 0u;
            double ox = 0.0, oy = 0.0, oz = 0.0, dx = 1.0;
            std::vector<uchar> fl;
            std::vector<float> ux, uy, uz, rho, temp;
        };
        auto batch = std::make_shared<std::vector<LevelSnapBuf>>();
        if (coollbm::mpi_is_root()) batch->resize(n_levels);
        for (std::size_t li = 0u; li < n_levels; ++li) {
            auto& lv = levels[li];
            lv.solver->refresh_macros();
            lv.solver->flags().download_to_root();
            lv.solver->velocity().download_to_root();
            lv.solver->density().download_to_root();
            if (deck.thermal_enabled) lv.solver->temperature().download_to_root();
            if (coollbm::mpi_is_root()) {
                auto& sb = (*batch)[li];
                sb.out_deck = lv.level_deck;
                sb.out_deck.output_prefix = deck.output_prefix + "_" + lv.plan.label;
                sb.nx = lv.plan.resolution[0];
                sb.ny = lv.plan.resolution[1];
                sb.nz = lv.plan.resolution[2];
                sb.dx = lv.plan.dx_si;
                sb.ox = lv.plan.origin_si[0] + 0.5 * lv.plan.dx_si;
                sb.oy = lv.plan.origin_si[1] + 0.5 * lv.plan.dx_si;
                sb.oz = lv.plan.origin_si[2] + 0.5 * lv.plan.dx_si;
                const std::size_t n_l = static_cast<std::size_t>(lv.plan.cell_count());
                sb.fl.resize(n_l);
                sb.ux.resize(n_l); sb.uy.resize(n_l); sb.uz.resize(n_l); sb.rho.resize(n_l);
                lv.solver->flags().copy_contiguous_component(0u, sb.fl.data(), 0u, sb.nz);
                lv.solver->velocity().copy_contiguous_component(0u, sb.ux.data(), 0u, sb.nz);
                lv.solver->velocity().copy_contiguous_component(1u, sb.uy.data(), 0u, sb.nz);
                lv.solver->velocity().copy_contiguous_component(2u, sb.uz.data(), 0u, sb.nz);
                lv.solver->density().copy_contiguous_component(0u, sb.rho.data(), 0u, sb.nz);
                if (deck.thermal_enabled) {
                    sb.temp.resize(n_l);
                    lv.solver->temperature().copy_contiguous_component(0u, sb.temp.data(), 0u, sb.nz);
                }
            }
        }
        if (category == "instantaneous") last_instantaneous_step = snap_step;
        if (!coollbm::mpi_is_root()) return true;

        auto do_write = [batch, output_dir, snap_step, category, u_si_factor, rho_si_factor, temp_scale, temp_offset](
                            std::vector<ManifestArtifact>& arts) -> std::string {
            std::string first_primary;
            for (const auto& sb : *batch) {
                coollbm::PhysicalGridView view;
                view.nx = sb.nx; view.ny = sb.ny; view.nz = sb.nz;
                view.origin_x = sb.ox; view.origin_y = sb.oy; view.origin_z = sb.oz;
                view.spacing_x = sb.dx; view.spacing_y = sb.dx; view.spacing_z = sb.dx;
                view.velocity_x = sb.ux.data(); view.velocity_y = sb.uy.data(); view.velocity_z = sb.uz.data();
                view.density = sb.rho.data(); view.flags = sb.fl.data();
                view.temperature = sb.temp.empty() ? nullptr : sb.temp.data();
                view.velocity_scale = u_si_factor; view.density_scale = rho_si_factor;
                view.temperature_scale = temp_scale; view.temperature_offset = temp_offset;
                const std::string p = write_physical_field_products(sb.out_deck, view, output_dir, snap_step, &arts, category);
                if (first_primary.empty()) first_primary = p;
            }
            return first_primary;
        };
        if (async) {
            const bool ctl_enabled = controller.enabled();
            io_worker.submit([&controller, ctl_enabled, snap_step, do_write](std::vector<ManifestArtifact>& arts) {
                const std::string primary = do_write(arts);
                if (!primary.empty() && ctl_enabled) {
                    controller.emit_event("live_field", snap_step, "3D box unsteady frame ready", primary);
                }
            });
        } else {
            std::vector<ManifestArtifact> arts;
            const std::string primary = do_write(arts);
            for (auto& a : arts) manifest.record(std::move(a));
            if (primary_out) *primary_out = primary;
        }
        return true;
    };

    auto emit_box_live_preview = [&](const std::uint64_t snap_step,
                                     const std::uint32_t stride_override = 0u,
                                     const bool force_sync = false) {
        if (!force_sync && io_worker.is_busy()) return;
        io_worker.drain(manifest);
        // Live preview shows the finest box level (where the primary body/wake lives).
        auto& lv = levels.back();
        lv.solver->refresh_macros();
        lv.solver->flags().download_to_root();
        lv.solver->velocity().download_to_root();
        lv.solver->density().download_to_root();
        if (deck.thermal_enabled) lv.solver->temperature().download_to_root();
        controller.mark_live_field_emitted();
        if (!coollbm::mpi_is_root()) return;
        const uint nx = lv.plan.resolution[0], ny = lv.plan.resolution[1], nz = lv.plan.resolution[2];
        const std::size_t n_l = static_cast<std::size_t>(lv.plan.cell_count());
        auto fl = std::make_shared<std::vector<uchar>>(n_l);
        auto ux = std::make_shared<std::vector<float>>(n_l);
        auto uy = std::make_shared<std::vector<float>>(n_l);
        auto uz = std::make_shared<std::vector<float>>(n_l);
        auto rho = std::make_shared<std::vector<float>>(n_l);
        auto temp = std::make_shared<std::vector<float>>(deck.thermal_enabled ? n_l : 0u);
        lv.solver->flags().copy_contiguous_component(0u, fl->data(), 0u, nz);
        lv.solver->velocity().copy_contiguous_component(0u, ux->data(), 0u, nz);
        lv.solver->velocity().copy_contiguous_component(1u, uy->data(), 0u, nz);
        lv.solver->velocity().copy_contiguous_component(2u, uz->data(), 0u, nz);
        lv.solver->density().copy_contiguous_component(0u, rho->data(), 0u, nz);
        if (deck.thermal_enabled) lv.solver->temperature().copy_contiguous_component(0u, temp->data(), 0u, nz);

        coollbm::PhysicalGridView view;
        view.nx = nx; view.ny = ny; view.nz = nz;
        view.origin_x = lv.plan.origin_si[0] + 0.5 * lv.plan.dx_si;
        view.origin_y = lv.plan.origin_si[1] + 0.5 * lv.plan.dx_si;
        view.origin_z = lv.plan.origin_si[2] + 0.5 * lv.plan.dx_si;
        view.spacing_x = lv.plan.dx_si; view.spacing_y = lv.plan.dx_si; view.spacing_z = lv.plan.dx_si;
        view.velocity_x = ux->data(); view.velocity_y = uy->data(); view.velocity_z = uz->data();
        view.density = rho->data(); view.flags = fl->data();
        view.temperature = temp->empty() ? nullptr : temp->data();
        view.velocity_scale = u_si_factor; view.density_scale = rho_si_factor;
        view.temperature_scale = temp_scale; view.temperature_offset = temp_offset;

        const int slot = (live_preview_slot++) & 1;
        const std::uint32_t req_stride = stride_override > 0u ? stride_override : controller.live_field_stride();
        const std::uint32_t stride = resolve_live_preview_stride(lv.plan.cell_count(), req_stride);
        if (force_sync) {
            const std::string path = write_atomic_live_preview_vtk(view, output_dir, slot, stride);
            if (!path.empty()) controller.emit_event("live_field", snap_step, "in-situ 3D box field ready", path);
            return;
        }
        io_worker.submit([&controller, view, output_dir, snap_step, slot, stride, fl, ux, uy, uz, rho, temp](
                             std::vector<ManifestArtifact>&) {
            const std::string path = write_atomic_live_preview_vtk(view, output_dir, slot, stride);
            if (!path.empty()) controller.emit_event("live_field", snap_step, "in-situ 3D box field ready", path);
        });
    };

    const std::uint32_t keep_chk = std::max<std::uint32_t>(1u, deck.checkpoint_keep_count);
    std::uint32_t auto_chk_slot = select_initial_auto_chk_slot(output_dir, keep_chk, controller.resume_checkpoint());
    auto last_auto_chk_clock = std::chrono::steady_clock::now();
    std::optional<std::uint64_t> last_saved_checkpoint_step;

    auto default_box_chk_target = [&]() -> std::filesystem::path {
        return !controller.save_checkpoint().empty()
            ? controller.save_checkpoint()
            : (output_dir / "checkpoints" / "latest.clbmchk");
    };
    auto record_box_chk_manifest = [&](const std::filesystem::path& target, const std::uint64_t chk_step) {
        if (!coollbm::mpi_is_root()) return;
        ManifestArtifact art;
        art.category = "checkpoint";
        art.format = "clbmchk";
        art.relative_path = target.string();
        art.step = chk_step;
        art.time_s = static_cast<double>(chk_step) * deck.resolved_dt;
        art.dimensions = deck.resolved_grid;
        manifest.record(std::move(art));
    };
    auto save_box_checkpoint = [&](const std::uint64_t chk_step, const bool record_manifest,
                                   const std::filesystem::path& target_override = {}) -> bool {
        const std::filesystem::path target = !target_override.empty() ? target_override : default_box_chk_target();
        std::string chk_err;
        if (write_checkpoint_file(target, raw_solvers, chk_step,
                                  static_cast<double>(chk_step) * deck.resolved_dt,
                                  deck.resolved_grid[0], deck.resolved_grid[1], deck.resolved_grid[2],
                                  chk_err)) {
            if (target_override.empty()) last_saved_checkpoint_step = chk_step;
            if (coollbm::mpi_is_root()) {
                if (record_manifest) record_box_chk_manifest(target, chk_step);
                controller.emit_event("checkpoint_saved", chk_step, "3D box checkpoint saved", target.string());
            }
            return true;
        }
        log_warning("3D box checkpoint write failed: " + chk_err);
        return false;
    };

    const AeroReferenceBasis aero_basis = build_aero_reference(deck, root_geometries);
    const bool has_stopping_rules = deck.stop_residual_u.has_value() || deck.stop_max_mach_guard > 0.0;
    const std::uint64_t stopping_stride = std::max<std::uint64_t>(
        1u, std::min<std::uint64_t>(100u, std::max<std::uint64_t>(1u, deck.resolved_steps / 20u)));
    const std::uint64_t decision_stride = mpi_decision_stride();

    summary.preprocess_seconds = preprocess_before_solver + prep_clock.stop();
    controller.emit_stage("preprocess", "finished");
    controller.emit_stage("solve", "started");

    coollbm::app::Workload box_work{total_updates_per_coarse, total_traffic_per_coarse, static_cast<unsigned>(n_levels)};
    coollbm::app::run_progress().begin(&scheduler, box_work, start_step, start_step, deck.resolved_steps);

    Clock solve_clock;
    LiveMonitorHistoryState mon_state;
    if (controller.telemetry_enabled()) {
        mon_state.open(output_dir, deck.output_prefix, resumed_from_checkpoint, start_step);
    }

    std::uint64_t avg_count = 0u;
    std::uint64_t completed_steps = start_step;

    // GPU-resident Aeroacoustics (3D box-nested hierarchy)
    std::unique_ptr<coollbm::acoustics::AcousticsRuntime> acoustics;
    if (deck.acoustics.any_active()) {
        std::vector<coollbm::acoustics::LevelBinding> ac_levels;
        ac_levels.reserve(n_levels);
        for (std::size_t li = 0u; li < n_levels; ++li) {
            const auto& lp = levels[li].plan;
            coollbm::acoustics::LevelBinding lb;
            lb.solver = levels[li].solver.get();
            lb.dx_phys = lp.dx_si;
            lb.dt_phys = deck.resolved_dt / static_cast<double>(std::max<std::uint32_t>(1u, lp.ratio_to_coarse));
            lb.ratio_to_coarse = lp.ratio_to_coarse;
            lb.label = lp.label;
            lb.lrf = lp.lrf;
            lb.origin_phys = {
                lp.origin_si[0] + 0.5 * lp.dx_si,
                lp.origin_si[1] + 0.5 * lp.dx_si,
                lp.origin_si[2] + 0.5 * lp.dx_si
            };
            ac_levels.push_back(std::move(lb));
        }
        acoustics = std::make_unique<coollbm::acoustics::AcousticsRuntime>(
            std::move(ac_levels),
            deck.acoustics,
            build_acoustics_scaling(deck),
            deck.resolved_steps,
            deck.base_dir,
            output_dir,
            deck.output_prefix);
        std::string ac_err;
        if (!acoustics->initialize(ac_err)) {
            summary.error = "Box-nested acoustics initialization failed: " + ac_err;
            return false;
        }
    }
    bool pending_snapshot = false;
    bool pending_live_preview = false;
    std::uint32_t pending_live_stride = 0u;
    std::uint32_t converged_streak = 0u;
    bool divergence_guarded = false;
    std::string step_err;

    for (std::uint64_t step = start_step; step < deck.resolved_steps; ++step) {
        const std::uint64_t next_step = step + 1u;
        const bool need_stats = box_stats_active && next_step >= avg_start &&
            next_step < avg_start + avg_window && ((next_step - avg_start) % deck.statistics_stride) == 0u;
        bool need_probe = false;
        for (const auto& p : probes) {
            if (next_step % p.interval == 0u) { need_probe = true; break; }
        }
        const bool need_unsteady = deck.unsteady_interval > 0u &&
            next_step >= deck.unsteady_start_step && (next_step % deck.unsteady_interval) == 0u;
        const bool stop_due = has_stopping_rules &&
            (next_step == deck.resolved_steps || (next_step % stopping_stride) == 0u);
        const bool sync_decision_now = (decision_stride <= 1u) ||
            (next_step == 1u) || (next_step == deck.resolved_steps) ||
            ((next_step % decision_stride) == 0u) || stop_due || controller.telemetry_step_due(next_step) ||
            pending_snapshot || pending_live_preview;
        StepSyncDecision step_dec;
        if (sync_decision_now) {
            if (coollbm::mpi_is_root()) {
                const bool t_due = controller.telemetry_due(next_step, next_step == deck.resolved_steps);
                const bool lp_due = !need_unsteady && !pending_snapshot &&
                    (pending_live_preview || (controller.live_field_due(false) && !io_worker.is_busy()));
                step_dec.telemetry_now = t_due ? 1u : 0u;
                step_dec.eval_monitor_now = (t_due || stop_due) ? 1u : 0u;
                step_dec.live_preview_now = lp_due ? 1u : 0u;
            }
            step_dec = broadcast_step_decision(step_dec);
        }
        const bool telemetry_now = (step_dec.telemetry_now != 0u);
        const bool eval_monitor_now = (step_dec.eval_monitor_now != 0u);
        const bool live_preview_now = (step_dec.live_preview_now != 0u);
        const bool need_macros = need_stats || need_probe || need_unsteady || pending_snapshot ||
            eval_monitor_now || live_preview_now || (next_step == deck.resolved_steps);
        const bool need_ac_p_only = !need_macros && acoustics &&
            acoustics->needs_full_domain_pressure_at_step(next_step);
        for (std::size_t li = 0u; li < n_levels; ++li) {
            levels[li].solver->set_step_write_macros_mode(
                need_macros ? 1u : ((li == 0u && need_ac_p_only) ? 2u : 0u));
            if (auto* wall = levels[li].solver->curved_walls()) wall->set_collect_reaction(eval_monitor_now);
        }

        if (!scheduler.advance_one_coarse_step(step_err)) {
            coollbm::app::run_progress().end(&scheduler);
            summary.error = step_err;
            return false;
        }
        if (acoustics) {
            acoustics->sample_step(next_step);
        }
        if (deck.thermal_enabled) {
            for (auto& lv : levels) {
                if (lv.bsummary.free_slip_face_mask != 0u) {
                    lv.solver->free_slip(lv.bsummary.free_slip_face_mask);
                }
            }
        }
        completed_steps = next_step;
        coollbm::app::run_progress().advance(completed_steps);

        if (need_stats) {
            ++avg_count;
            for (auto& lv : levels) lv.solver->sample_statistics(static_cast<ulong>(avg_count));
        }

        if (need_probe) {
            const double t_now = static_cast<double>(next_step) * deck.resolved_dt;
            if (box_device_probes) {
                for (std::size_t li = 0u; li < n_levels; ++li) {
                    if (!level_probe_cells[li].empty()) levels[li].solver->sample_probes(box_probe_scratch[li]);
                }
                for (std::size_t pi = 0u; pi < probes.size(); ++pi) {
                    auto& p = probes[pi];
                    if (next_step % p.interval != 0u) continue;
                    p.times.push_back(t_now);
                    for (const auto& sref : probe_device_slots[pi]) {
                        const auto& buf = box_probe_scratch[sref.first];
                        const std::size_t b = sref.second * 3u;
                        p.velocities.push_back(static_cast<float>(buf[b] * u_si_factor));
                        p.velocities.push_back(static_cast<float>(buf[b + 1u] * u_si_factor));
                        p.velocities.push_back(static_cast<float>(buf[b + 2u] * u_si_factor));
                    }
                }
            } else {
                for (auto& lv : levels) lv.solver->velocity().download_to_root();
                if (coollbm::mpi_is_root()) {
                    for (auto& p : probes) {
                        if (next_step % p.interval != 0u) continue;
                        p.times.push_back(t_now);
                        for (const auto& b : p.nested_bindings) {
                            const auto& vel = levels[b.first].solver->velocity();
                            p.velocities.push_back(static_cast<float>(vel.x[b.second] * u_si_factor));
                            p.velocities.push_back(static_cast<float>(vel.y[b.second] * u_si_factor));
                            p.velocities.push_back(static_cast<float>(vel.z[b.second] * u_si_factor));
                        }
                    }
                }
            }
        }

        if (deck.sgs.enabled && deck.sgs_diagnostics_interval > 0u && (next_step % deck.sgs_diagnostics_interval) == 0u) {
            const Subgrid_Statistics st = levels.back().solver->subgrid_statistics();
            if (sgs_csv.is_open() && st.valid) {
                sgs_csv << next_step << ',' << (static_cast<double>(next_step) * deck.resolved_dt)
                        << ',' << st.mean_nu_t << ',' << st.max_nu_t << ',' << st.count << '\n';
            }
        }

        if (need_unsteady) {
            write_box_snapshot(next_step, "instantaneous", /*async=*/true);
            controller.mark_live_field_emitted();
        } else if (live_preview_now) {
            emit_box_live_preview(next_step, pending_live_stride, /*force_sync=*/false);
            pending_live_preview = false;
            pending_live_stride = 0u;
        }
        if (pending_snapshot) {
            std::string snap_path;
            write_box_snapshot(next_step, "snapshot", /*async=*/false, &snap_path);
            if (coollbm::mpi_is_root()) {
                std::string merr;
                manifest.write(merr);
                controller.emit_event("snapshot", next_step, "on-demand 3D box snapshot written", snap_path);
            }
            pending_snapshot = false;
        }

        if (eval_monitor_now) {
            LiveTelemetrySample sample;
            sample.step = next_step;
            sample.total_steps = deck.resolved_steps;
            sample.time_s = static_cast<double>(next_step) * deck.resolved_dt;
            sample.elapsed_s = solve_clock.stop();
            sample.steps_per_second = (sample.elapsed_s > 1.0e-9)
                ? (static_cast<double>(next_step - start_step) / sample.elapsed_s) : 0.0;
            sample.mlups = sample.steps_per_second * static_cast<double>(total_updates_per_coarse) * 1.0e-6;
            sample.bandwidth_gbs = sample.steps_per_second * static_cast<double>(total_traffic_per_coarse) * 1.0e-9;
            sample.levels = static_cast<std::uint32_t>(n_levels);

            double vol_sum = 0.0, mass_sum = 0.0, ke_sum = 0.0;
            double sum_u_vol = 0.0, sum_u2_vol = 0.0, sum_rho_dev2_vol = 0.0;
            double max_u_lu = 0.0;
            bool any_temp = false;
            double sum_T_vol = 0.0, sum_rho_T_vol = 0.0;
            double min_T_lu = std::numeric_limits<double>::infinity();
            double max_T_lu = -std::numeric_limits<double>::infinity();
            bool any_reaction = false;
            double fx_si = 0.0, fy_si = 0.0, fz_si = 0.0;
            double mx_si = 0.0, my_si = 0.0, mz_si = 0.0;
            bool any_breakdown = false;
            double fx_p = 0.0, fy_p = 0.0, fz_p = 0.0, mx_p = 0.0, my_p = 0.0, mz_p = 0.0;
            double fx_f = 0.0, fy_f = 0.0, fz_f = 0.0, mx_f = 0.0, my_f = 0.0, mz_f = 0.0;
            double raw[6] = {};
            double gap[6] = {};
            double fx_m = 0.0, fy_m = 0.0, fz_m = 0.0, mx_m = 0.0, my_m = 0.0, mz_m = 0.0;
            double wm_alpha_sum = 0.0, wm_cell_count = 0.0, wm_yplus_sum = 0.0, wm_area_si = 0.0;

            for (std::size_t li = 0u; li < levels.size(); ++li) {
                auto& lv = levels[li];
                const auto lm = lv.solver->live_field_metrics();
                const double dx_l = lv.plan.dx_si;
                const double dv = dx_l * dx_l * dx_l;
                if (lm.valid) {
                    const double lv_vol = static_cast<double>(lm.fluid_cells) * dv;
                    vol_sum += lv_vol;
                    mass_sum += lm.sum_rho * rho_si_factor * dv;
                    ke_sum += lm.sum_ke * rho_si_factor * dv * u_si_factor * u_si_factor;
                    sum_u_vol += lm.sum_u_mag * dv;
                    sum_u2_vol += lm.sum_u_sq * dv;
                    sum_rho_dev2_vol += lm.sum_rho_dev_sq * dv;
                    max_u_lu = std::max(max_u_lu, lm.max_u);
                    if (lm.has_temperature) {
                        any_temp = true;
                        sum_T_vol += lm.sum_T * dv;
                        sum_rho_T_vol += (lm.sum_rho_T - ambient_T_lu * lm.sum_rho) * temp_scale * rho_si_factor * dv;
                        if (lm.min_T < min_T_lu) min_T_lu = lm.min_T;
                        if (lm.max_T > max_T_lu) max_T_lu = lm.max_T;
                    }
                }
                if (telemetry_now) {
                    const double force_scale_l = rho_si_factor * (dx_l * dx_l) / (deck.resolved_u_scale * deck.resolved_u_scale);
                    const double torque_scale_l = force_scale_l * dx_l;
                    const coollbm::SlidingLrfBridge* sbr = (lv.plan.lrf.enabled && li > 0u)
                        ? scheduler.sliding_bridge(li - 1u) : nullptr;
                    auto add_reaction_to = [&](const auto& f_lu, const auto& t_lu,
                                               double& out_fx, double& out_fy, double& out_fz,
                                               double& out_mx, double& out_my, double& out_mz) {
                        const double lf_x = static_cast<double>(f_lu.x) * force_scale_l;
                        const double lf_y = static_cast<double>(f_lu.y) * force_scale_l;
                        const double lf_z = static_cast<double>(f_lu.z) * force_scale_l;
                        const double lt_x = static_cast<double>(t_lu.x) * torque_scale_l;
                        const double lt_y = static_cast<double>(t_lu.y) * torque_scale_l;
                        const double lt_z = static_cast<double>(t_lu.z) * torque_scale_l;
                        const double ox_l = lv.plan.origin_si[0] + 0.5 * dx_l;
                        const double oy_l = lv.plan.origin_si[1] + 0.5 * dx_l;
                        const double oz_l = lv.plan.origin_si[2] + 0.5 * dx_l;
                        if (sbr != nullptr) {
                            // Shift LRF torque to LRF rotation center C, rotate (F', T'_C)
                            // back to lab frame via R(theta(t)), then shift to moment_center.
                            const double cx = lv.plan.lrf.center_si[0], cy = lv.plan.lrf.center_si[1], cz = lv.plan.lrf.center_si[2];
                            const double dcx = cx - ox_l, dcy = cy - oy_l, dcz = cz - oz_l;
                            const double tcx = lt_x - (dcy * lf_z - dcz * lf_y);
                            const double tcy = lt_y - (dcz * lf_x - dcx * lf_z);
                            const double tcz = lt_z - (dcx * lf_y - dcy * lf_x);
                            const auto R = sbr->rotation_matrix_at(sample.time_s);
                            const double flx = R[0] * lf_x + R[1] * lf_y + R[2] * lf_z;
                            const double fly = R[3] * lf_x + R[4] * lf_y + R[5] * lf_z;
                            const double flz = R[6] * lf_x + R[7] * lf_y + R[8] * lf_z;
                            const double tlx = R[0] * tcx + R[1] * tcy + R[2] * tcz;
                            const double tly = R[3] * tcx + R[4] * tcy + R[5] * tcz;
                            const double tlz = R[6] * tcx + R[7] * tcy + R[8] * tcz;
                            const double rx = aero_basis.moment_center[0] - cx;
                            const double ry = aero_basis.moment_center[1] - cy;
                            const double rz = aero_basis.moment_center[2] - cz;
                            out_fx += flx; out_fy += fly; out_fz += flz;
                            out_mx += tlx - (ry * flz - rz * fly);
                            out_my += tly - (rz * flx - rx * flz);
                            out_mz += tlz - (rx * fly - ry * flx);
                        } else {
                            const double rx = aero_basis.moment_center[0] - ox_l;
                            const double ry = aero_basis.moment_center[1] - oy_l;
                            const double rz = aero_basis.moment_center[2] - oz_l;
                            out_fx += lf_x; out_fy += lf_y; out_fz += lf_z;
                            out_mx += lt_x - (ry * lf_z - rz * lf_y);
                            out_my += lt_y - (rz * lf_x - rx * lf_z);
                            out_mz += lt_z - (rx * lf_y - ry * lf_x);
                        }
                    };
                    auto add_reaction = [&](const auto& f_lu, const auto& t_lu) {
                        any_reaction = true;
                        add_reaction_to(f_lu, t_lu, fx_si, fy_si, fz_si, mx_si, my_si, mz_si);
                    };
                    if (lv.solver->has_curved_walls()) {
                        const auto cw = lv.solver->curved_walls()->reaction();
                        if (cw.valid) {
                            add_reaction(cw.force_lu, cw.torque_lu);
                            if (cw.has_breakdown) {
                                any_breakdown = true;
                                add_reaction_to(cw.force_pressure_lu, cw.torque_pressure_lu,
                                                fx_p, fy_p, fz_p, mx_p, my_p, mz_p);
                                add_reaction_to(cw.force_friction_lu, cw.torque_friction_lu,
                                                fx_f, fy_f, fz_f, mx_f, my_f, mz_f);
                                if (deck.curved_wall.friction_length_m > 0.0f)
                                    add_reaction_to(cw.force_friction_raw_lu, cw.torque_friction_raw_lu,
                                                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5]);
                                add_reaction_to(cw.force_mem_lu, cw.torque_mem_lu,
                                                fx_m, fy_m, fz_m, mx_m, my_m, mz_m);
                                add_reaction_to(cw.force_gap_lu, cw.torque_gap_lu,
                                                gap[0], gap[1], gap[2], gap[3], gap[4], gap[5]);
                                if (cw.has_gap_terms) {
                                    sample.has_wall_gap_terms = true;
                                    for (int j = 0; j < 4; ++j) {
                                        auto& v = sample.wall_gap_terms[j];
                                        const auto& term = cw.gap_terms_lu[j];
                                        add_reaction_to(term.force, term.torque, v[0], v[1], v[2], v[3], v[4], v[5]);
                                    }
                                    const auto& mid = cw.midpoint_pressure_lu;
                                    auto& p = sample.wall_midpoint_pressure;
                                    add_reaction_to(mid.force, mid.torque, p[0], p[1], p[2], p[3], p[4], p[5]);
                                    for (int j = 0; j < 4; ++j) {
                                        const auto& term = cw.control_volume_lu[j];
                                        auto& v = sample.wall_control_volume[j];
                                        double w[6] = {};
                                        add_reaction_to(term.force, term.torque, w[0], w[1], w[2], w[3], w[4], w[5]);
                                        for (int k = 0; k < 6; ++k)
                                            v[k] += w[k] * (j == 3 ? lv.plan.dt_si : 1.);
                                    }
                                }
                                wm_alpha_sum += cw.wm_alpha_sum;
                                wm_cell_count += cw.wm_cell_count;
                                wm_yplus_sum += cw.wm_yplus_sum;
                                wm_area_si += cw.wm_area_lu * (dx_l * dx_l);
                            }
                        }
                    }
                    if (lv.solver->has_rotating_voxels()) {
                        const auto rv = lv.solver->rotating_voxels()->reaction();
                        if (rv.valid) add_reaction(rv.force_lu, rv.torque_lu);
                    }
                    if (lv.solver->has_immersed_forcing()) {
                        const auto ist = coollbm::surface_ibm::statistics(*lv.solver);
                        if (ist.valid) add_reaction(ist.reaction_force_lu, ist.reaction_torque_lu);
                    }
                }
            }
            bool have_prev_u = false;
            if (vol_sum > 0.0) {
                const double mean_u_lu = sum_u_vol / vol_sum;
                const double mean_rho_lu = (mass_sum / std::max(rho_si_factor, 1.0e-12)) / vol_sum;
                sample.max_u = max_u_lu * u_si_factor;
                sample.mean_u = mean_u_lu * u_si_factor;
                sample.rms_u = std::sqrt(std::max(0.0, sum_u2_vol / vol_sum)) * u_si_factor;
                sample.max_mach = max_u_lu * inv_sound_speed;
                sample.fluid_mass = mass_sum;
                sample.mean_rho = mass_sum / vol_sum;
                sample.rho_dev_rms = std::sqrt(std::max(0.0, sum_rho_dev2_vol / vol_sum)) * rho_si_factor;
                sample.kinetic_energy = ke_sum;
                sample.mean_kinetic_energy = (mass_sum > 0.0) ? (ke_sum / mass_sum) : 0.0;
                have_prev_u = (mon_state.prev_mean_u >= 0.0);
                if (have_prev_u) {
                    sample.residual_u = std::fabs(mean_u_lu - mon_state.prev_mean_u) / std::max(mean_u_lu, 1.0e-12);
                }
                if (mon_state.prev_mean_rho >= 0.0) {
                    sample.residual_rho = std::fabs(mean_rho_lu - mon_state.prev_mean_rho) / std::max(mean_rho_lu, 1.0e-12);
                }
                if (mon_state.prev_ke >= 0.0) {
                    sample.residual_ke = std::fabs(ke_sum - mon_state.prev_ke) / std::max(ke_sum, 1.0e-12);
                }
                mon_state.prev_mean_u = mean_u_lu;
                mon_state.prev_mean_rho = mean_rho_lu;
                mon_state.prev_ke = ke_sum;
                if (any_temp) {
                    sample.has_temperature = true;
                    const double mean_T_lu = sum_T_vol / vol_sum;
                    sample.mean_temp = mean_T_lu * temp_scale + temp_offset;
                    sample.min_temp = min_T_lu * temp_scale + temp_offset;
                    sample.max_temp = max_T_lu * temp_scale + temp_offset;
                    sample.thermal_energy = sum_rho_T_vol;
                    if (mon_state.has_prev_temp) {
                        sample.residual_temp = std::fabs(sample.mean_temp - mon_state.prev_mean_temp) /
                                               std::max(std::fabs(sample.mean_temp), 1.0e-12);
                    }
                    mon_state.prev_mean_temp = sample.mean_temp;
                    mon_state.has_prev_temp = true;
                }
            }
            if (telemetry_now) {
                if (any_reaction) {
                    sample.has_forces = true;
                    sample.force_x = fx_si; sample.force_y = fy_si; sample.force_z = fz_si;
                    sample.force_mag = std::sqrt(fx_si * fx_si + fy_si * fy_si + fz_si * fz_si);
                    sample.torque_x = mx_si; sample.torque_y = my_si; sample.torque_z = mz_si;
                    const double f_drag = fx_si * aero_basis.drag_dir[0] + fy_si * aero_basis.drag_dir[1] + fz_si * aero_basis.drag_dir[2];
                    const double f_lift = fx_si * aero_basis.lift_dir[0] + fy_si * aero_basis.lift_dir[1] + fz_si * aero_basis.lift_dir[2];
                    const double f_side = fx_si * aero_basis.side_dir[0] + fy_si * aero_basis.side_dir[1] + fz_si * aero_basis.side_dir[2];
                    sample.cd = f_drag / aero_basis.q_inf_area;
                    sample.cl = f_lift / aero_basis.q_inf_area;
                    sample.cs = f_side / aero_basis.q_inf_area;
                    sample.cm_x = mx_si / aero_basis.q_inf_area_len;
                    sample.cm_y = my_si / aero_basis.q_inf_area_len;
                    sample.cm_z = mz_si / aero_basis.q_inf_area_len;
                    if (any_breakdown) {
                        sample.has_force_breakdown = true;
                        sample.force_pressure_x = fx_p; sample.force_pressure_y = fy_p; sample.force_pressure_z = fz_p;
                        sample.torque_pressure_x = mx_p; sample.torque_pressure_y = my_p; sample.torque_pressure_z = mz_p;
                        sample.force_friction_x = fx_f; sample.force_friction_y = fy_f; sample.force_friction_z = fz_f;
                        sample.torque_friction_x = mx_f; sample.torque_friction_y = my_f; sample.torque_friction_z = mz_f;
                        sample.has_raw_friction = deck.curved_wall.friction_length_m > 0.0f;
                        if (sample.has_raw_friction) std::copy_n(raw, 6, sample.raw_friction);
                        std::copy_n(gap, 6, sample.wall_gap);
                        sample.force_mem_x = fx_m; sample.force_mem_y = fy_m; sample.force_mem_z = fz_m;
                        sample.torque_mem_x = mx_m; sample.torque_mem_y = my_m; sample.torque_mem_z = mz_m;
                        sample.wm_cell_count = wm_cell_count;
                        sample.wm_mean_alpha = (wm_cell_count > 0.0) ? (wm_alpha_sum / wm_cell_count) : 0.0;
                        sample.wm_mean_yplus = (wm_cell_count > 0.0) ? (wm_yplus_sum / wm_cell_count) : 0.0;
                        sample.wm_area_si = wm_area_si;
                    }
                }
                for (const auto& p : probes) {
                    if (p.velocities.size() >= 3u) {
                        const std::size_t n = p.velocities.size();
                        const double ux_p = p.velocities[n - 3u];
                        const double uy_p = p.velocities[n - 2u];
                        const double uz_p = p.velocities[n - 1u];
                        sample.probes.push_back({p.name, ux_p, uy_p, uz_p, std::sqrt(ux_p * ux_p + uy_p * uy_p + uz_p * uz_p)});
                    }
                }
                controller.emit_telemetry(sample);
                mon_state.append(sample);
            }

            bool div_stop = false;
            bool conv_stop = false;
            if (coollbm::mpi_is_root()) {
                if (deck.stop_max_mach_guard > 0.0 &&
                    (!std::isfinite(sample.max_mach) || !std::isfinite(sample.mean_u) ||
                     sample.max_mach > deck.stop_max_mach_guard)) {
                    div_stop = true;
                } else if (deck.stop_residual_u.has_value() && have_prev_u && std::isfinite(sample.residual_u)) {
                    if (sample.residual_u <= *deck.stop_residual_u) {
                        ++converged_streak;
                        if (converged_streak >= deck.stop_residual_patience) conv_stop = true;
                    } else {
                        converged_streak = 0u;
                    }
                }
            }
            if (broadcast_root_bool(div_stop)) {
                divergence_guarded = true;
                summary.stopped_clean = false;
                summary.succeeded = false;
                summary.error = "3D box divergence guard triggered at coarse step " + std::to_string(next_step) +
                                " (max_mach=" + std::to_string(sample.max_mach) +
                                " > limit " + std::to_string(deck.stop_max_mach_guard) + ").";
                if (coollbm::mpi_is_root()) {
                    log_warning(summary.error + " Stopping safely and preserving prior healthy checkpoints.");
                    controller.emit_event("divergence_guard", next_step,
                                          "max_mach exceeded guard limit; stopped preserving prior healthy checkpoint");
                }
                break;
            }
            if (broadcast_root_bool(conv_stop)) {
                summary.stopped_clean = true;
                if (coollbm::mpi_is_root()) {
                    log_info("3D box convergence criterion satisfied at coarse step " + std::to_string(next_step) +
                             " (residual_u=" + std::to_string(sample.residual_u) + ").");
                    controller.emit_event("converged", next_step, "residual convergence criterion satisfied");
                }
                break;
            }
        }

        if (!divergence_guarded && (deck.checkpoint_interval_steps > 0u || deck.checkpoint_interval_minutes > 0.0)) {
            bool due_chk = false;
            if (coollbm::mpi_is_root()) {
                if (deck.checkpoint_interval_steps > 0u && (next_step % deck.checkpoint_interval_steps) == 0u) {
                    due_chk = true;
                }
                if (!due_chk && deck.checkpoint_interval_minutes > 0.0) {
                    const double mins = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_auto_chk_clock).count() / 60.0;
                    if (mins >= deck.checkpoint_interval_minutes) due_chk = true;
                }
            }
            if (broadcast_root_bool(due_chk)) {
                if (keep_chk <= 1u) {
                    save_box_checkpoint(next_step, false);
                } else {
                    std::uint32_t slot = auto_chk_slot % keep_chk;
                    std::filesystem::path roll_path = output_dir / "checkpoints" / ("auto_" + std::to_string(slot) + ".clbmchk");
                    std::error_code eq_ec;
                    if (!controller.resume_checkpoint().empty() &&
                        std::filesystem::equivalent(roll_path, controller.resume_checkpoint(), eq_ec) && !eq_ec) {
                        ++auto_chk_slot;
                        slot = auto_chk_slot % keep_chk;
                        roll_path = output_dir / "checkpoints" / ("auto_" + std::to_string(slot) + ".clbmchk");
                    }
                    ++auto_chk_slot;
                    if (save_box_checkpoint(next_step, false, roll_path)) {
                        std::string cp_err;
                        if (copy_checkpoint_file_atomic(roll_path, default_box_chk_target(), cp_err)) {
                            last_saved_checkpoint_step = next_step;
                        } else {
                            log_warning("Failed to update latest 3D box checkpoint mirror: " + cp_err);
                        }
                    }
                }
                last_auto_chk_clock = std::chrono::steady_clock::now();
            }
        }

        auto handle_box_paused_action = [&](const CooperativePollResult& act) {
            if (act.pull_field_requested) {
                emit_box_live_preview(next_step, act.pull_field_stride_override, /*force_sync=*/true);
            }
            if (act.snapshot_requested) {
                std::string snap_path;
                write_box_snapshot(next_step, "snapshot", /*async=*/false, &snap_path);
                if (coollbm::mpi_is_root()) {
                    std::string merr;
                    manifest.write(merr);
                    controller.emit_event("snapshot", next_step, "on-demand 3D box snapshot written", snap_path);
                }
            }
            if (act.checkpoint_requested) {
                save_box_checkpoint(next_step, false);
            }
        };

        const CooperativePollResult ctl = controller.poll_between_steps(next_step, handle_box_paused_action);
        if (ctl.pull_field_requested) {
            if (!need_macros && !ctl.stop_and_save && next_step < deck.resolved_steps) {
                pending_live_preview = true;
                pending_live_stride = ctl.pull_field_stride_override;
            } else {
                emit_box_live_preview(next_step, ctl.pull_field_stride_override, false);
            }
        }
        if (ctl.snapshot_requested) {
            if (!need_macros && !ctl.stop_and_save && next_step < deck.resolved_steps) {
                pending_snapshot = true;
            } else {
                std::string snap_path;
                write_box_snapshot(next_step, "snapshot", /*async=*/false, &snap_path);
                if (coollbm::mpi_is_root()) {
                    std::string merr;
                    manifest.write(merr);
                    controller.emit_event("snapshot", next_step, "on-demand 3D box snapshot written", snap_path);
                }
            }
        }
        if (ctl.checkpoint_requested) {
            save_box_checkpoint(next_step, false);
        }
        if (ctl.stop_and_save) {
            summary.stopped_clean = true;
            break;
        }
    }

    coollbm::app::run_progress().end(&scheduler);
    if (!scheduler.finish(step_err)) {
        summary.error = step_err;
        return false;
    }
    summary.solve_seconds = solve_clock.stop();
    summary.steps_completed = completed_steps;
    summary.avg_samples = avg_count;
    const double avg_mlups = (summary.solve_seconds > 1.0e-9)
        ? (static_cast<double>(completed_steps - start_step) * static_cast<double>(total_updates_per_coarse) * 1.0e-6 / summary.solve_seconds)
        : 0.0;
    if (coollbm::mpi_is_root()) {
        log_info("3D box-nested solve finished: " + std::to_string(completed_steps) +
                 " coarse steps in " + std::to_string(summary.solve_seconds) +
                 " s (" + std::to_string(avg_mlups) + " effective MLUPS).");
    }
    controller.emit_stage("solve", "finished");
    controller.emit_stage("output", "started");
    mon_state.finalize(manifest, completed_steps, static_cast<double>(completed_steps) * deck.resolved_dt);

    if (!controller.save_checkpoint().empty() && !divergence_guarded) {
        const std::filesystem::path final_chk = default_box_chk_target();
        std::error_code chk_ec;
        if (last_saved_checkpoint_step.has_value() && *last_saved_checkpoint_step == completed_steps &&
            std::filesystem::is_regular_file(resolve_rank_checkpoint_path(final_chk), chk_ec) && !chk_ec) {
            record_box_chk_manifest(final_chk, completed_steps);
        } else {
            save_box_checkpoint(completed_steps, true);
        }
    }

    if (divergence_guarded) {
        io_worker.drain(manifest);
        finalize_acoustics_and_record(acoustics.get(), manifest, summary);
        write_probe_csvs(output_dir, deck.output_prefix, probes, &manifest, completed_steps,
                         static_cast<double>(completed_steps) * deck.resolved_dt);
        if (coollbm::mpi_is_root()) {
            std::error_code ec;
            std::filesystem::remove_all(output_dir / ".live", ec);
        }
        controller.emit_stage("output", "finished");
        summary.succeeded = false;
        return false;
    }

    // Export final per-level instantaneous fields (skip if already written on this exact step)
    if (any_field_output && last_instantaneous_step != completed_steps) {
        write_box_snapshot(completed_steps, "instantaneous", /*async=*/false);
    }
    io_worker.drain(manifest);

    // Export per-level Welford time-averaged VTKs (MPI-collective read_statistics + download_to_root!)
    const bool write_box_avg = (avg_count > 0u && box_stats_active);
    if (write_box_avg) {
        for (std::size_t li = 0u; li < n_levels; ++li) {
            auto& lv = levels[li];
            lv.solver->flags().download_to_root();
            std::vector<float> au, arho, aT, m2u, m2v, m2w;
            lv.solver->read_statistics(au, arho, aT, m2u, m2v, m2w);
            lv.solver->disable_statistics();
            if (!coollbm::mpi_is_root()) continue;
            const uint nx_l = lv.plan.resolution[0], ny_l = lv.plan.resolution[1], nz_l = lv.plan.resolution[2];
            const std::size_t n_l = static_cast<std::size_t>(lv.plan.cell_count());
            std::vector<uchar> fl(n_l);
            lv.solver->flags().copy_contiguous_component(0u, fl.data(), 0u, nz_l);
            const double orig_x = lv.plan.origin_si[0] + 0.5 * lv.plan.dx_si;
            const double orig_y = lv.plan.origin_si[1] + 0.5 * lv.plan.dx_si;
            const double orig_z = lv.plan.origin_si[2] + 0.5 * lv.plan.dx_si;
            const std::filesystem::path vtk_dir = output_dir / "vtk";
            std::filesystem::create_directories(vtk_dir);
            const std::string avg_path =
                (vtk_dir / (deck.output_prefix + "_" + lv.plan.label + "_avg_" + format_step_suffix(completed_steps) + ".vtk")).string();
            const float3 origin_f(static_cast<float>(orig_x), static_cast<float>(orig_y), static_cast<float>(orig_z));
            coollbm::run::write_avg_vtk(
                avg_path, nx_l, ny_l, nz_l,
                au.data(), arho.data(), aT.empty() ? nullptr : aT.data(), fl.data(),
                m2u.data(), m2v.data(), m2w.data(), static_cast<ulong>(avg_count),
                deck.unit_mode == UnitMode::SI, deck.statistics_turbulence, true, 0u,
                static_cast<float>(lv.plan.dx_si), &origin_f);
            ManifestArtifact avg_art;
            avg_art.category = "time_average";
            avg_art.format = "vtk";
            avg_art.relative_path = avg_path;
            avg_art.step = completed_steps;
            avg_art.time_s = static_cast<double>(completed_steps) * deck.resolved_dt;
            avg_art.dimensions = {nx_l, ny_l, nz_l};
            avg_art.origin = {orig_x, orig_y, orig_z};
            avg_art.spacing = lv.plan.dx_si;
            avg_art.quantities = avg_manifest_quantities(deck);
            manifest.record(std::move(avg_art));
        }
    }

    finalize_acoustics_and_record(acoustics.get(), manifest, summary);
    write_probe_csvs(output_dir, deck.output_prefix, probes, &manifest, completed_steps,
                     static_cast<double>(completed_steps) * deck.resolved_dt);
    if (coollbm::mpi_is_root()) {
        std::error_code ec;
        std::filesystem::remove_all(output_dir / ".live", ec);
    }
    controller.emit_stage("output", "finished");
    summary.succeeded = true;
    return true;
}

} // namespace

bool run_coollbm_case(const CoolLBMDeck& deck,
                      RunSummary& summary,
                      const RunControlOptions& control) {
    summary = RunSummary();
    Clock total_clock;
    CooperativeController controller(control);
    try {
        controller.emit_stage("preprocess", "started");
        reset_runtime_field_controls();
        apply_global_solver_features(deck);

        BoundarySetupSummary bsummary;
        std::string err;
        if (!configure_damping_and_coriolis(deck, bsummary, err)) {
            summary.error = err;
            return false;
        }

        BuiltGeometrySet geometries;
        if (!build_geometries(deck, geometries, err)) {
            summary.error = err;
            return false;
        }

        const bool preview_only = !control.preview_grid_output.empty();
        const std::filesystem::path output_dir = resolve_output_dir(deck);
        if (!preview_only && coollbm::mpi_is_root()) {
            std::filesystem::create_directories(output_dir);
        }

        OutputManifestBuilder manifest(deck, output_dir);
        const double prep_early = total_clock.stop();
        const bool ok = deck.nesting_enabled
            ? (!deck.nesting_boxes.empty()
                ? run_box_nested_case(deck, geometries, bsummary, output_dir, prep_early, controller, manifest, summary)
                : run_nested_case(deck, geometries, bsummary, output_dir, prep_early, controller, manifest, summary))
            : run_uniform_case(deck, geometries, bsummary, output_dir, prep_early, controller, manifest, summary);
        if (ok && !preview_only && coollbm::mpi_is_root()) {
            // Also index any generated particle snapshots in output_dir/particles
            const std::filesystem::path pdir = output_dir / "particles";
            std::error_code ec;
            if (std::filesystem::is_directory(pdir, ec) && !ec) {
                for (const auto& entry : std::filesystem::directory_iterator(pdir, ec)) {
                    if (!entry.is_regular_file()) continue;
                    const std::string ext = entry.path().extension().string();
                    if (ext == ".vtp" || ext == ".vtk" || ext == ".csv") {
                        ManifestArtifact pa;
                        pa.category = "particles";
                        pa.format = ext.substr(1u);
                        pa.relative_path = entry.path().string();
                        pa.step = summary.steps_completed;
                        pa.time_s = static_cast<double>(summary.steps_completed) * deck.resolved_dt;
                        manifest.record(std::move(pa));
                    }
                }
            }
            std::string merr;
            if (manifest.write(merr)) {
                summary.manifest_path = (output_dir / "output_manifest.json").string();
            } else {
                log_warning("Failed to write output_manifest.json: " + merr);
            }
        }
        summary.total_seconds = total_clock.stop();
        return ok;
    } catch (const std::exception& ex) {
        summary.error = ex.what();
        summary.total_seconds = total_clock.stop();
        return false;
    }
}

} // namespace coollbm::generic
