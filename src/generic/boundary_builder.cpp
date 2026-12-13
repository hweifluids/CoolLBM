#include "boundary_builder.hpp"
#include "coollbm_mpi.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>

namespace coollbm::generic {

namespace {

struct ProfileRow {
    double z = 0.0;
    double ux = 0.0;
    double uy = 0.0;
    double uz = 0.0;
    bool has_temp = false;
    double temp = 0.0;
};

std::string to_lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

int face_id_from_name(const std::string& name) {
    const std::string s = to_lower_copy(name);
    if (s == "west" || s == "-x" || s == "xmin") return 1;
    if (s == "east" || s == "+x" || s == "x" || s == "xmax") return 2;
    if (s == "south" || s == "-y" || s == "ymin") return 3;
    if (s == "north" || s == "+y" || s == "y" || s == "ymax") return 4;
    return 0;
}

std::string downstream_token_from_face_id(const int id) {
    switch (id) {
    case 1: return "-x";
    case 2: return "+x";
    case 3: return "-y";
    case 4: return "+y";
    default: return "";
    }
}

bool load_profile_table(const std::filesystem::path& file_path,
                        std::vector<ProfileRow>& rows,
                        std::string& error) {
    rows.clear();
    std::ifstream in(file_path);
    if (!in.is_open()) {
        error = "could not open profile file '" + file_path.string() + "'";
        return false;
    }
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        const std::size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        // Replace commas with spaces so both CSV and whitespace tables work
        for (char& ch : line) {
            if (ch == ',') ch = ' ';
        }
        std::istringstream ss(line);
        std::string first;
        if (!(ss >> first)) continue;
        // Skip optional header row if first token is non-numeric
        char* endp = nullptr;
        const double z = std::strtod(first.c_str(), &endp);
        if (endp != first.c_str() + first.size()) {
            if (rows.empty()) continue;
            error = file_path.string() + ":" + std::to_string(line_no) + ": invalid numeric entry";
            return false;
        }
        ProfileRow r;
        r.z = z;
        if (!(ss >> r.ux >> r.uy >> r.uz)) {
            error = file_path.string() + ":" + std::to_string(line_no) +
                    ": expected at least 4 columns (z, ux, uy, uz[, T])";
            return false;
        }
        if (ss >> r.temp) r.has_temp = true;
        rows.push_back(r);
    }
    if (rows.empty()) {
        error = "profile file '" + file_path.string() + "' contains no data rows";
        return false;
    }
    std::sort(rows.begin(), rows.end(), [](const ProfileRow& a, const ProfileRow& b) {
        return a.z < b.z;
    });
    return true;
}

ProfileRow interpolate_profile(const std::vector<ProfileRow>& rows, const double z) {
    if (rows.size() == 1u || z <= rows.front().z) return rows.front();
    if (z >= rows.back().z) return rows.back();
    const auto upper = std::lower_bound(
        rows.begin(), rows.end(), z,
        [](const ProfileRow& r, const double val) { return r.z < val; });
    const ProfileRow& hi = *upper;
    const ProfileRow& lo = *(upper - 1);
    const double span = hi.z - lo.z;
    const double t = span > 1.0e-12 ? (z - lo.z) / span : 0.0;
    ProfileRow out;
    out.z = z;
    out.ux = lo.ux + t * (hi.ux - lo.ux);
    out.uy = lo.uy + t * (hi.uy - lo.uy);
    out.uz = lo.uz + t * (hi.uz - lo.uz);
    out.has_temp = lo.has_temp && hi.has_temp;
    out.temp = out.has_temp ? (lo.temp + t * (hi.temp - lo.temp)) : 0.0;
    return out;
}

float to_lbm_temp(const CoolLBMDeck& deck, const double t_phys) {
    return (deck.unit_mode == UnitMode::SI)
        ? units.T(static_cast<float>(t_phys))
        : static_cast<float>(t_phys);
}

} // namespace

bool configure_damping_and_coriolis(const CoolLBMDeck& deck,
                                    BoundarySetupSummary& summary,
                                    std::string& error) {
    (void)error;
    summary = BoundarySetupSummary();

    // Detect open/pressure outlet face for downstream damping and scalar outlet
    int inferred_downstream = 0;
    for (int f = 0; f < 4; ++f) {
        if (deck.faces[f].type == BoundaryType::Open ||
            deck.faces[f].type == BoundaryType::Pressure) {
            inferred_downstream = f + 1;
            break;
        }
    }

    Damping_Configuration damping;
    if (deck.buffer_nudging.enabled) {
        int df = face_id_from_name(deck.buffer_nudging.downstream_face);
        if (df == 0) df = inferred_downstream;
        damping.buffer_downstream_face_id = df;
        const uint min_dim = std::min({deck.resolved_grid[0], deck.resolved_grid[1], deck.resolved_grid[2]});
        const uint max_nbuf = std::max(1u, min_dim / 4u);
        int nbuf = deck.buffer_nudging.cells > 0
            ? deck.buffer_nudging.cells
            : static_cast<int>(std::lround(deck.buffer_nudging.thickness / deck.resolved_dx));
        nbuf = std::clamp(nbuf, 1, static_cast<int>(max_nbuf));
        damping.buffer_n_cells = nbuf;
        damping.buffer_inv_tau_lbmu = deck.buffer_nudging.tau > 0.0
            ? static_cast<float>(deck.resolved_dt / deck.buffer_nudging.tau)
            : 0.0f;
        damping.buffer_nudge_vertical = deck.buffer_nudging.nudge_vertical ? 1 : 0;
        damping.buffer_nudging_active = damping.buffer_inv_tau_lbmu > 0.0f;
    }

    if (deck.top_sponge.enabled) {
        int ns = deck.top_sponge.cells > 0
            ? deck.top_sponge.cells
            : static_cast<int>(std::lround(deck.top_sponge.thickness / deck.resolved_dx));
        const int max_ns = deck.resolved_grid[2] > 2u ? static_cast<int>(deck.resolved_grid[2] - 2u) : 1;
        ns = std::clamp(ns, 1, max_ns);
        damping.sponge_n_cells = ns;
        damping.sponge_inv_tau_lbmu = deck.top_sponge.tau > 0.0
            ? static_cast<float>(deck.resolved_dt / deck.top_sponge.tau)
            : 0.0f;
        damping.sponge_ref_mode = 0;
        damping.top_sponge_active = damping.sponge_inv_tau_lbmu > 0.0f && deck.resolved_grid[2] > 2u;
    }
    set_damping_configuration(damping);

    Coriolis_Configuration coriolis;
    coriolis.omega_x_lbm = static_cast<float>(deck.rotation[0] * deck.resolved_dt);
    coriolis.omega_y_lbm = static_cast<float>(deck.rotation[1] * deck.resolved_dt);
    coriolis.omega_z_lbm = static_cast<float>(deck.rotation[2] * deck.resolved_dt);
    coriolis.f_lbm = 2.0f * coriolis.omega_z_lbm;
    set_coriolis_configuration(coriolis);

    summary.temperature_outlet_face = deck.is_kbc_compressible() ? 0 : inferred_downstream;
    summary.downstream_bc_token = downstream_token_from_face_id(
        damping.buffer_downstream_face_id != 0 ? damping.buffer_downstream_face_id : inferred_downstream);

    summary.free_slip_face_mask = 0u;
    summary.pressure_face_mask = 0u;
    for (int f = 0; f < 6; ++f) {
        if (deck.faces[f].type == BoundaryType::FreeSlip) {
            summary.free_slip_face_mask |= (1u << f);
        } else if (deck.faces[f].type == BoundaryType::Pressure) {
            summary.pressure_face_mask |= (1u << f);
        }
    }
    return true;
}

bool apply_initial_and_boundaries(coollbm::solver::Solver& solver,
                                  const CoolLBMDeck& deck,
                                  BoundarySetupSummary& summary,
                                  std::string& error) {
    const uint nx = solver.grid().size(0u);
    const uint ny = solver.grid().size(1u);
    const uint nz = solver.grid().size(2u);
    const bool thermal = solver.features().temperature_enabled;

    // 1. Optional 1D initial profile
    std::vector<ProfileRow> init_profile;
    if (!deck.initial_profile_file.empty()) {
        std::filesystem::path p(deck.initial_profile_file);
        if (p.is_relative() && !deck.base_dir.empty()) p = deck.base_dir / p;
        if (!load_profile_table(p, init_profile, error)) return false;
    }

    const float init_rho_lbm = deck.initial_density.has_value()
        ? static_cast<float>(*deck.initial_density / deck.density)
        : 1.0f;
    const float init_ux_lbm = static_cast<float>(deck.initial_velocity[0] * deck.resolved_u_scale);
    const float init_uy_lbm = static_cast<float>(deck.initial_velocity[1] * deck.resolved_u_scale);
    const float init_uz_lbm = static_cast<float>(deck.initial_velocity[2] * deck.resolved_u_scale);
    const float init_T_lbm = deck.initial_temperature.has_value()
        ? to_lbm_temp(deck, *deck.initial_temperature)
        : static_cast<float>(deck.ambient_temperature_lbm());

    // Initialize fluid cells directly on owned local subdomains (strictly O(N_local) RAM, zero MPI replica).
    for (uint d = 0u; d < solver.local_count(); ++d) {
        auto& sub = solver.local(d);
        const auto& p = sub.placement();
        const uint ex = p.extent[0], ey = p.extent[1], ez = p.extent[2];
        const uint hx = p.halo[0], hy = p.halo[1], hz = p.halo[2];
        const uint ix = ex - 2u * hx, iy = ey - 2u * hy, iz = ez - 2u * hz;
        const int oz = p.origin[2];
        const ulong local_cells = p.cells();
        const uchar* const fl = sub.fields().flags.data();
        float* const rho = sub.fields().density.data();
        float* const ux = sub.fields().velocity.data();
        float* const uy = ux + local_cells;
        float* const uz = ux + 2u * local_cells;
        float* const temp = thermal ? sub.fields().temperature.data() : nullptr;

        parallel_for((ulong)iz, [&](const ulong lz_off) {
            const uint lz = hz + static_cast<uint>(lz_off);
            const uint z = static_cast<uint>(oz + static_cast<int>(lz));
            const double z_phys = deck.origin[2] + (static_cast<double>(z) + 0.5) * deck.resolved_dx;
            float row_ux = init_ux_lbm;
            float row_uy = init_uy_lbm;
            float row_uz = init_uz_lbm;
            float row_T = init_T_lbm;
            if (!init_profile.empty()) {
                const ProfileRow pr = interpolate_profile(init_profile, z_phys);
                row_ux = static_cast<float>(pr.ux * deck.resolved_u_scale);
                row_uy = static_cast<float>(pr.uy * deck.resolved_u_scale);
                row_uz = static_cast<float>(pr.uz * deck.resolved_u_scale);
                if (pr.has_temp) row_T = to_lbm_temp(deck, pr.temp);
            }
            const ulong z_plane = static_cast<ulong>(lz) * ey;
            for (uint ly = hy; ly < hy + iy; ++ly) {
                const ulong row = (z_plane + ly) * ex;
                for (uint lx = hx; lx < hx + ix; ++lx) {
                    const ulong idx = row + lx;
                    const uchar f = fl[idx];
                    rho[idx] = init_rho_lbm;
                    if ((f & CELL_BOUNDARY_MASK) == 0u) {
                        ux[idx] = row_ux;
                        uy[idx] = row_uy;
                        uz[idx] = row_uz;
                    }
                    if (thermal && (f & CELL_THERMAL) == 0u) {
                        temp[idx] = row_T;
                    }
                }
            }
        });
    }

    // 2. Load any per-face profile tables upfront
    std::array<std::vector<ProfileRow>, 6> face_profiles;
    for (int f = 0; f < 6; ++f) {
        if (deck.faces[f].type == BoundaryType::Velocity &&
            deck.faces[f].profile == VelocityProfileKind::Table) {
            std::filesystem::path p(deck.faces[f].profile_file);
            if (p.is_relative() && !deck.base_dir.empty()) p = deck.base_dir / p;
            if (!load_profile_table(p, face_profiles[f], error)) return false;
        }
    }

    // 3. Apply the six outer faces directly on each owned local subdomain (zero MPI replica).
    // Order: Pressure first, then Velocity/moving Wall, then FreeSlip, then static Wall last.
    const auto apply_face = [&](const int f) {
        const FaceBoundarySpec& spec = deck.faces[f];
        if (spec.type == BoundaryType::Periodic || spec.type == BoundaryType::Open) {
            return;
        }
        const uint gx0 = (f == 1) ? (nx - 1u) : 0u;
        const uint gx1 = (f == 0) ? 1u : nx;
        const uint gy0 = (f == 3) ? (ny - 1u) : 0u;
        const uint gy1 = (f == 2) ? 1u : ny;
        const uint gz0 = (f == 5) ? (nz - 1u) : 0u;
        const uint gz1 = (f == 4) ? 1u : nz;

        for (uint d = 0u; d < solver.local_count(); ++d) {
            auto& sub = solver.local(d);
            const auto& p = sub.placement();
            const uint ex = p.extent[0], ey = p.extent[1], ez = p.extent[2];
            const uint hx = p.halo[0], hy = p.halo[1], hz = p.halo[2];
            const int ox = p.origin[0], oy = p.origin[1], oz = p.origin[2];
            const uint sx0 = static_cast<uint>(ox + static_cast<int>(hx));
            const uint sx1 = sx0 + (ex - 2u * hx);
            const uint sy0 = static_cast<uint>(oy + static_cast<int>(hy));
            const uint sy1 = sy0 + (ey - 2u * hy);
            const uint sz0 = static_cast<uint>(oz + static_cast<int>(hz));
            const uint sz1 = sz0 + (ez - 2u * hz);

            const uint x0 = std::max(gx0, sx0), x1 = std::min(gx1, sx1);
            const uint y0 = std::max(gy0, sy0), y1 = std::min(gy1, sy1);
            const uint z0 = std::max(gz0, sz0), z1 = std::min(gz1, sz1);
            if (x0 >= x1 || y0 >= y1 || z0 >= z1) continue;

            const ulong local_cells = p.cells();
            uchar* const fl = sub.fields().flags.data();
            float* const rho = sub.fields().density.data();
            float* const ux_arr = sub.fields().velocity.data();
            float* const uy_arr = ux_arr + local_cells;
            float* const uz_arr = ux_arr + 2u * local_cells;
            float* const temp = thermal ? sub.fields().temperature.data() : nullptr;

            for (uint z = z0; z < z1; ++z) {
                const uint lz = static_cast<uint>(static_cast<int>(z) - oz);
                const double z_phys = deck.origin[2] + (static_cast<double>(z) + 0.5) * deck.resolved_dx;
                const ulong z_plane = static_cast<ulong>(lz) * ey;
                for (uint y = y0; y < y1; ++y) {
                    const uint ly = static_cast<uint>(static_cast<int>(y) - oy);
                    const ulong row = (z_plane + ly) * ex;
                    for (uint x = x0; x < x1; ++x) {
                        const uint lx = static_cast<uint>(static_cast<int>(x) - ox);
                        const ulong idx = row + lx;
                        uchar flag = fl[idx];

                        const bool moving_wall =
                            (spec.type == BoundaryType::Wall) &&
                            (spec.velocity[0] != 0.0 || spec.velocity[1] != 0.0 || spec.velocity[2] != 0.0);

                        if (spec.type == BoundaryType::Wall && !moving_wall) {
                            flag = static_cast<uchar>((flag & ~(CELL_BOUNDARY_MASK | CELL_BOUNDARY_SPEC)) | CELL_SOLID);
                            ux_arr[idx] = 0.0f;
                            uy_arr[idx] = 0.0f;
                            uz_arr[idx] = 0.0f;
                        } else if (moving_wall) {
                            if ((flag & CELL_SOLID) != 0u) continue;
                            flag = static_cast<uchar>((flag & ~(CELL_BOUNDARY_MASK | CELL_BOUNDARY_SPEC)) | CELL_EQUILIBRIUM);
                            ux_arr[idx] = static_cast<float>(spec.velocity[0] * deck.resolved_u_scale);
                            uy_arr[idx] = static_cast<float>(spec.velocity[1] * deck.resolved_u_scale);
                            uz_arr[idx] = static_cast<float>(spec.velocity[2] * deck.resolved_u_scale);
                        } else if (spec.type == BoundaryType::FreeSlip) {
                            if ((flag & CELL_SOLID) != 0u) continue;
                            flag = static_cast<uchar>((flag & ~CELL_BOUNDARY_MASK) | CELL_SOLID | CELL_BOUNDARY_SPEC);
                            ux_arr[idx] = (f == 0 || f == 1) ? 0.0f : init_ux_lbm;
                            uy_arr[idx] = (f == 2 || f == 3) ? 0.0f : init_uy_lbm;
                            uz_arr[idx] = (f == 4 || f == 5) ? 0.0f : init_uz_lbm;
                        } else if (spec.type == BoundaryType::Velocity) {
                            if ((flag & CELL_SOLID) != 0u) continue;
                            flag = static_cast<uchar>((flag & ~(CELL_BOUNDARY_MASK | CELL_BOUNDARY_SPEC)) | CELL_EQUILIBRIUM);
                            double ux = spec.velocity[0];
                            double uy = spec.velocity[1];
                            double uz = spec.velocity[2];
                            if (spec.profile == VelocityProfileKind::Parabolic) {
                                auto factor1d = [](uint i, uint n) -> double {
                                    if (n <= 2u) return 1.0;
                                    const double s = (static_cast<double>(i) - 0.5) / static_cast<double>(n - 2u);
                                    return std::max(0.0, 4.0 * s * (1.0 - s));
                                };
                                double scale = 1.0;
                                if (f == 0 || f == 1) {
                                    if (deck.faces[2].type == BoundaryType::Wall && deck.faces[3].type == BoundaryType::Wall)
                                        scale *= factor1d(y, ny);
                                    if (deck.faces[4].type == BoundaryType::Wall && deck.faces[5].type == BoundaryType::Wall)
                                        scale *= factor1d(z, nz);
                                } else if (f == 2 || f == 3) {
                                    if (deck.faces[0].type == BoundaryType::Wall && deck.faces[1].type == BoundaryType::Wall)
                                        scale *= factor1d(x, nx);
                                    if (deck.faces[4].type == BoundaryType::Wall && deck.faces[5].type == BoundaryType::Wall)
                                        scale *= factor1d(z, nz);
                                } else {
                                    if (deck.faces[0].type == BoundaryType::Wall && deck.faces[1].type == BoundaryType::Wall)
                                        scale *= factor1d(x, nx);
                                    if (deck.faces[2].type == BoundaryType::Wall && deck.faces[3].type == BoundaryType::Wall)
                                        scale *= factor1d(y, ny);
                                }
                                ux *= scale;
                                uy *= scale;
                                uz *= scale;
                            } else if (spec.profile == VelocityProfileKind::Table) {
                                const ProfileRow pr = interpolate_profile(face_profiles[f], z_phys);
                                ux = pr.ux;
                                uy = pr.uy;
                                uz = pr.uz;
                                if (thermal && pr.has_temp) {
                                    flag = static_cast<uchar>(flag | CELL_THERMAL);
                                    temp[idx] = to_lbm_temp(deck, pr.temp);
                                    summary.has_prescribed_temperature_bc = true;
                                }
                            }
                            ux_arr[idx] = static_cast<float>(ux * deck.resolved_u_scale);
                            uy_arr[idx] = static_cast<float>(uy * deck.resolved_u_scale);
                            uz_arr[idx] = static_cast<float>(uz * deck.resolved_u_scale);
                            if (spec.density.has_value()) {
                                rho[idx] = static_cast<float>(*spec.density / deck.density);
                            }
                        } else if (spec.type == BoundaryType::Pressure) {
                            if ((flag & CELL_SOLID) != 0u) continue;
                            flag = static_cast<uchar>((flag & ~CELL_BOUNDARY_MASK) | CELL_EQUILIBRIUM | CELL_BOUNDARY_SPEC);
                            rho[idx] = spec.density.has_value()
                                ? static_cast<float>(*spec.density / deck.density)
                                : 1.0f;
                        }

                        if (thermal && spec.temperature.has_value()) {
                            flag = static_cast<uchar>(flag | CELL_THERMAL);
                            temp[idx] = to_lbm_temp(deck, *spec.temperature);
                            summary.has_prescribed_temperature_bc = true;
                        }
                        fl[idx] = flag;
                    }
                }
            }
        }
    };

    for (int pass = 0; pass < 4; ++pass) {
        for (int f = 0; f < 6; ++f) {
            const FaceBoundarySpec& spec = deck.faces[f];
            const BoundaryType t = spec.type;
            const bool moving_wall = (t == BoundaryType::Wall) &&
                (spec.velocity[0] != 0.0 || spec.velocity[1] != 0.0 || spec.velocity[2] != 0.0);
            if (pass == 0 && t == BoundaryType::Pressure) apply_face(f);
            else if (pass == 1 && (t == BoundaryType::Velocity || moving_wall)) apply_face(f);
            else if (pass == 2 && t == BoundaryType::FreeSlip) apply_face(f);
            else if (pass == 3 && t == BoundaryType::Wall && !moving_wall) apply_face(f);
        }
    }

    // Also check if any voxelized interior geometry set CELL_THERMAL (strictly local + 1-word MPI reduce).
    if (thermal) {
        std::uint64_t has_t = summary.has_prescribed_temperature_bc ? 1ull : 0ull;
        if (has_t == 0ull) {
            for (uint d = 0u; d < solver.local_count() && has_t == 0ull; ++d) {
                const auto& sub = solver.local(d);
                const auto& p = sub.placement();
                const uint ex = p.extent[0], ey = p.extent[1], ez = p.extent[2];
                const uint hx = p.halo[0], hy = p.halo[1], hz = p.halo[2];
                const uchar* const fl = sub.fields().flags.data();
                for (uint lz = hz; lz < ez - hz && has_t == 0ull; ++lz) {
                    const ulong zp = static_cast<ulong>(lz) * ey;
                    for (uint ly = hy; ly < ey - hy && has_t == 0ull; ++ly) {
                        const ulong row = (zp + ly) * ex;
                        for (uint lx = hx; lx < ex - hx; ++lx) {
                            if ((fl[row + lx] & CELL_THERMAL) != 0u) {
                                has_t = 1ull;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (solver.distributed()) {
            coollbm::mpi_allreduce_sum_uint64(&has_t, 1u);
        }
        summary.has_prescribed_temperature_bc = (has_t != 0ull);
    }
    return true;
}

} // namespace coollbm::generic
