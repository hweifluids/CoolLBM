#include "vtk_output.hpp"
#include "core/build_features.hpp"
#include "core/lattice_units.hpp"
#include "solver/field_view.hpp"

#include <cstdint>
#include <cstring>
#if defined(_MSC_VER)
#include <cstdlib>
#endif

namespace coollbm::run {

namespace {

inline std::uint32_t bswap_f32(const float v) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
#if defined(_MSC_VER)
    return static_cast<std::uint32_t>(_byteswap_ulong(static_cast<unsigned long>(bits)));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(bits);
#else
    return ((bits & 0x000000FFu) << 24) | ((bits & 0x0000FF00u) << 8) |
           ((bits & 0x00FF0000u) >> 8) | ((bits & 0xFF000000u) >> 24);
#endif
}

string vtk_triple(const uint a, const uint b, const uint c) {
    return to_string(a) + " " + to_string(b) + " " + to_string(c);
}

string vtk_triple(const float a, const float b, const float c) {
    return to_string(a) + " " + to_string(b) + " " + to_string(c);
}

// Header of a legacy binary structured-points file with nx x ny x nz points.
string structured_points_header(const string& title, const uint nx, const uint ny, const uint nz,
                                const float3& origin, const float spacing) {
    const ulong points = (ulong)nx * (ulong)ny * (ulong)nz;
    return "# vtk DataFile Version 3.0\n" + title + "\nBINARY\nDATASET STRUCTURED_POINTS\n"
        "DIMENSIONS " + vtk_triple(nx, ny, nz) + "\n"
        "ORIGIN " + vtk_triple(origin.x, origin.y, origin.z) + "\n"
        "SPACING " + vtk_triple(spacing, spacing, spacing) + "\n"
        "POINT_DATA " + to_string(points) + "\n";
}

// Name of the file without its directory.
string file_base_name(const string& filename) {
    const size_t separator = filename.find_last_of("/\\");
    return separator == string::npos ? filename : filename.substr(separator + 1u);
}

// Creates the folder of `filename` and opens it for binary output; reports
// a failure on the console.
bool open_binary_output(std::ofstream& file, const string& filename) {
    create_folder(filename);
    file.open(filename, std::ios::binary | std::ios::out);
    if (file.is_open()) return true;
    println("ERROR: could not open " + filename + " for writing.");
    return false;
}

} // namespace

void write_avg_vtk(const string& filename, const uint Nx, const uint Ny, const uint Nz,
                   const float* u_avg, const float* rho_avg, const float* T_avg, const uchar* flags,
                   const float* M2_u, const float* M2_v, const float* M2_w,
                   const ulong avg_count, const bool convert_to_si_units, const AvgTurbulenceOutput& turbulence,
                   const bool print_saved_message, const uint Nz_write,
                   const float spacing_override, const float3* origin_override) {
    if (!coollbm::mpi_is_root() || !u_avg || !rho_avg) return;
    // Lattice units, or the SI value of one lattice unit of each quantity.
    float spacing = convert_to_si_units ? units.si_x(1.0f) : 1.0f;
    const float u_factor = convert_to_si_units ? units.si_u(1.0f) : 1.0f;
    const float rho_factor = convert_to_si_units ? units.si_rho(1.0f) : 1.0f;
    const float T_factor = convert_to_si_units ? units.si_dT(1.0f) : 1.0f;
    const float T_offset = convert_to_si_units ? units.si_T(0.0f) : 0.0f;
    if (spacing_override > 0.0f) spacing = spacing_override;
    float3 origin = spacing * float3(0.5f - 0.5f * (float)Nx, 0.5f - 0.5f * (float)Ny, 0.5f - 0.5f * (float)Nz);
    if (origin_override) origin = *origin_override;
    else if (convert_to_si_units) origin += vtk_origin_shift;
    const uint Nz_out = (Nz_write > 0u && Nz_write < Nz) ? Nz_write : Nz;
    const ulong points = (ulong)Nx * (ulong)Ny * (ulong)Nz_out;

    {
    std::ofstream file;
    if (!open_binary_output(file, filename)) return;
    const string header = structured_points_header("CoolLBM " + file_base_name(filename), Nx, Ny, Nz_out, origin, spacing);
    file.write(header.c_str(), header.length());

    const uint threads = std::max(1u, (uint)std::thread::hardware_concurrency());
    const ulong chunk_bytes_target = (ulong)1048576ull * (ulong)(4u * threads);
    std::vector<std::uint32_t> chunk_buf;

    auto stream_field = [&](const string& name, const uint components, auto&& fill_chunk) {
        const string field_header =
            "SCALARS " + name + " float " + to_string(components) + "\nLOOKUP_TABLE default\n";
        file.write(field_header.c_str(), field_header.length());
        const ulong chunk_elements = std::max<ulong>(1ull, chunk_bytes_target / ((ulong)components * sizeof(std::uint32_t)));
        const ulong buf_words = std::min(points, chunk_elements) * (ulong)components;
        if (chunk_buf.size() < (size_t)buf_words) chunk_buf.resize((size_t)buf_words);
        for (ulong first = 0ull; first < points; first += chunk_elements) {
            const ulong count = std::min(chunk_elements, points - first);
            fill_chunk(first, count, chunk_buf.data());
            file.write(reinterpret_cast<const char*>(chunk_buf.data()),
                       (std::streamsize)(count * (ulong)components * sizeof(std::uint32_t)));
        }
    };

    auto write_field = [&](const string& name, const float* data, const uint components, const float factor, const float offset = 0.0f) {
        stream_field(name, components, [&](const ulong first, const ulong count, std::uint32_t* out) {
            const ulong total_vals = count * (ulong)components;
            const float* src = data + first * (ulong)components;
            parallel_for(total_vals, [&](const ulong i) {
                out[i] = bswap_f32(src[i] * factor + offset);
            });
        });
    };

    write_field("u_avg", u_avg, 3u, u_factor);
    write_field("rho_avg", rho_avg, 1u, rho_factor);
    if (T_avg) {
        write_field("T_avg", T_avg, 1u, T_factor, T_offset);
    }

    const std::uint32_t be_zero = bswap_f32(0.0f);
    const std::uint32_t be_one = bswap_f32(1.0f);
    stream_field("fluid", 1u, [&](const ulong first, const ulong count, std::uint32_t* out) {
        if (!flags) {
            std::fill(out, out + count, be_one);
            return;
        }
        const uchar* fptr = flags + first;
        parallel_for(count, [&](const ulong i) {
            out[i] = ((fptr[i] & CELL_SOLID) != 0u) ? be_zero : be_one;
        });
    });

    const bool write_tke = turbulence.tke;
    const bool write_ti = turbulence.ti;
    const bool write_tls = turbulence.tls;
    const bool has_m2 = (avg_count > 1ull && M2_u && M2_v && M2_w);
    const float inv_n = has_m2 ? (1.0f / (float)avg_count) : 0.0f;
    const float u_factor_sq = u_factor * u_factor;

    if (write_tke) {
        const float tke_scale = 0.5f * u_factor_sq;
        stream_field("tke", 1u, [&](const ulong first, const ulong count, std::uint32_t* out) {
            if (!has_m2) {
                std::fill(out, out + count, be_zero);
                return;
            }
            parallel_for(count, [&](const ulong i) {
                const ulong n = first + i;
                if (flags && ((flags[n] & CELL_SOLID) != 0u)) {
                    out[i] = be_zero;
                    return;
                }
                const float var_sum = fmaxf(M2_u[n] * inv_n, 0.0f) +
                                      fmaxf(M2_v[n] * inv_n, 0.0f) +
                                      fmaxf(M2_w[n] * inv_n, 0.0f);
                out[i] = bswap_f32(tke_scale * var_sum);
            });
        });
    }

    if (write_ti) {
        stream_field("TI", 1u, [&](const ulong first, const ulong count, std::uint32_t* out) {
            if (!has_m2) {
                std::fill(out, out + count, be_zero);
                return;
            }
            parallel_for(count, [&](const ulong i) {
                const ulong n = first + i;
                if (flags && ((flags[n] & CELL_SOLID) != 0u)) {
                    out[i] = be_zero;
                    return;
                }
                const float var_sum = fmaxf(M2_u[n] * inv_n, 0.0f) +
                                      fmaxf(M2_v[n] * inv_n, 0.0f) +
                                      fmaxf(M2_w[n] * inv_n, 0.0f);
                const ulong i3 = 3ull * n;
                const float umag = sqrtf(sq(u_avg[i3]) + sq(u_avg[i3 + 1ull]) + sq(u_avg[i3 + 2ull]));
                if (umag > 1.0e-9f && var_sum > 0.0f) {
                    out[i] = bswap_f32(sqrtf(var_sum * (1.0f / 3.0f)) / umag);
                } else {
                    out[i] = be_zero;
                }
            });
        });
    }

    if (write_tls) {
        const string field_header = "SCALARS TLS float 1\nLOOKUP_TABLE default\n";
        file.write(field_header.c_str(), field_header.length());
        const float grid_dx = fmaxf(spacing, 1.0e-12f);
        const ulong Nxul = (ulong)Nx;
        const ulong Nyul = (ulong)Ny;
        const ulong Nzul = (ulong)Nz_out;
        const ulong plane = Nxul * Nyul;
        const float tls_cap = (float)std::max(std::max(Nx, Ny), Nz_out) * grid_dx;
        const float inv_1dx_u = u_factor / grid_dx;
        const float inv_2dx_u = 0.5f * inv_1dx_u;
        const ulong chunk_planes = std::max<ulong>(
            1ull, std::min<ulong>(Nzul, chunk_bytes_target / std::max<ulong>(plane * sizeof(std::uint32_t), 1ull)));
        const ulong needed_words = chunk_planes * plane;
        if (chunk_buf.size() < (size_t)needed_words) chunk_buf.resize((size_t)needed_words);

        for (ulong z0 = 0ull; z0 < Nzul; z0 += chunk_planes) {
            const ulong z_count = std::min(chunk_planes, Nzul - z0);
            const ulong slab_cells = z_count * plane;
            if (!has_m2) {
                std::fill(chunk_buf.data(), chunk_buf.data() + slab_cells, be_zero);
            } else {
                const ulong total_rows = z_count * Nyul;
                parallel_for(total_rows, [&](const ulong row_id) {
                    const ulong dz = row_id / Nyul;
                    const ulong y = row_id - dz * Nyul;
                    const ulong z = z0 + dz;
                    const ulong ym = (y > 0ull) ? (y - 1ull) : y;
                    const ulong yp = (y + 1ull < Nyul) ? (y + 1ull) : y;
                    const ulong zm = (z > 0ull) ? (z - 1ull) : z;
                    const ulong zp = (z + 1ull < Nzul) ? (z + 1ull) : z;
                    const float inv_dy_u = (yp > ym) ? ((yp - ym == 2ull) ? inv_2dx_u : inv_1dx_u) : 0.0f;
                    const float inv_dz_u = (zp > zm) ? ((zp - zm == 2ull) ? inv_2dx_u : inv_1dx_u) : 0.0f;
                    const ulong row_base = (y + z * Nyul) * Nxul;
                    const ulong row_ym = (ym + z * Nyul) * Nxul;
                    const ulong row_yp = (yp + z * Nyul) * Nxul;
                    const ulong row_zm = (y + zm * Nyul) * Nxul;
                    const ulong row_zp = (y + zp * Nyul) * Nxul;
                    std::uint32_t* out_row = chunk_buf.data() + (dz * Nyul + y) * Nxul;
                    for (ulong x = 0ull; x < Nxul; ++x) {
                        const ulong n = row_base + x;
                        if (flags && ((flags[n] & CELL_SOLID) != 0u)) {
                            out_row[x] = be_zero;
                            continue;
                        }
                        const float var_sum = fmaxf(M2_u[n] * inv_n, 0.0f) +
                                              fmaxf(M2_v[n] * inv_n, 0.0f) +
                                              fmaxf(M2_w[n] * inv_n, 0.0f);
                        const float k_local = 0.5f * var_sum * u_factor_sq;
                        if (!(k_local > 0.0f)) {
                            out_row[x] = be_zero;
                            continue;
                        }
                        const ulong xm = (x > 0ull) ? (x - 1ull) : x;
                        const ulong xp = (x + 1ull < Nxul) ? (x + 1ull) : x;
                        const float inv_dx_u = (xp > xm) ? ((xp - xm == 2ull) ? inv_2dx_u : inv_1dx_u) : 0.0f;
                        const float* ux_m = u_avg + 3ull * (row_base + xm);
                        const float* ux_p = u_avg + 3ull * (row_base + xp);
                        const float* uy_m = u_avg + 3ull * (row_ym + x);
                        const float* uy_p = u_avg + 3ull * (row_yp + x);
                        const float* uz_m = u_avg + 3ull * (row_zm + x);
                        const float* uz_p = u_avg + 3ull * (row_zp + x);
                        const float duxdx = (ux_p[0] - ux_m[0]) * inv_dx_u;
                        const float duydx = (ux_p[1] - ux_m[1]) * inv_dx_u;
                        const float duzdx = (ux_p[2] - ux_m[2]) * inv_dx_u;
                        const float duxdy = (uy_p[0] - uy_m[0]) * inv_dy_u;
                        const float duydy = (uy_p[1] - uy_m[1]) * inv_dy_u;
                        const float duzdy = (uy_p[2] - uy_m[2]) * inv_dy_u;
                        const float duxdz = (uz_p[0] - uz_m[0]) * inv_dz_u;
                        const float duydz = (uz_p[1] - uz_m[1]) * inv_dz_u;
                        const float duzdz = (uz_p[2] - uz_m[2]) * inv_dz_u;
                        const float Sxy = 0.5f * (duxdy + duydx);
                        const float Sxz = 0.5f * (duxdz + duzdx);
                        const float Syz = 0.5f * (duydz + duzdy);
                        const float S_mag = sqrtf(fmaxf(0.0f, 2.0f * (sq(duxdx) + sq(duydy) + sq(duzdz) +
                                                                       2.0f * (sq(Sxy) + sq(Sxz) + sq(Syz)))));
                        const float tls_local = (S_mag > 1.0e-10f) ? (sqrtf(k_local) / S_mag) : 0.0f;
                        out_row[x] = bswap_f32(fminf(fmaxf(tls_local, 0.0f), tls_cap));
                    }
                });
            }
            file.write(reinterpret_cast<const char*>(chunk_buf.data()),
                       (std::streamsize)(slab_cells * sizeof(std::uint32_t)));
        }
    }
    }
    if (print_saved_message) {
        const StatusPause pause;
        log_info("File \"" + filename + "\" saved.");
    }
}

void write_nested_raw_vtk(const string& filename, const uint Nx, const uint Ny, const uint Nz,
                          const float* data, const uint components,
                          const float spacing_si, const float3& origin_si,
                          const float factor, const float offset) {
    if (!coollbm::mpi_is_root() || !data || Nx == 0u || Ny == 0u || Nz == 0u ||
        components == 0u || !(spacing_si > 0.0f)) return;
    const ulong points = (ulong)Nx * (ulong)Ny * (ulong)Nz;
    std::ofstream file;
    if (!open_binary_output(file, filename)) return;
    const string header = structured_points_header("CoolLBM nested " + file_base_name(filename), Nx, Ny, Nz, origin_si, spacing_si) +
        "SCALARS data float " + to_string(components) + "\nLOOKUP_TABLE default\n";
    file.write(header.c_str(), header.length());

    const uint threads = std::max(1u, (uint)std::thread::hardware_concurrency());
    const ulong chunk_elements = std::max(
        (ulong)1u,
        ((ulong)1048576u * (ulong)(4u * threads)) /
        ((ulong)components * (ulong)sizeof(std::uint32_t)));
    std::vector<std::uint32_t> buffer(std::min(points, chunk_elements) * (ulong)components);
    for (ulong offset_cells = 0u; offset_cells < points; offset_cells += chunk_elements) {
        const ulong count = std::min(chunk_elements, points - offset_cells);
        const ulong total_vals = count * (ulong)components;
        const float* src = data + offset_cells * (ulong)components;
        parallel_for(total_vals, [&](const ulong i) {
            buffer[i] = bswap_f32(src[i] * factor + offset);
        });
        file.write(reinterpret_cast<const char*>(buffer.data()),
                   (std::streamsize)(total_vals * sizeof(std::uint32_t)));
    }
}

} // namespace coollbm::run
