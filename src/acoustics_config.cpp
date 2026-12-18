#include "acoustics_config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <sstream>

namespace coollbm::acoustics {

namespace {

constexpr double kPi = 3.14159265358979323846;

std::string to_lower_copy(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::array<double, 3> normalize_vec3(const std::array<double, 3>& v,
                                     const std::array<double, 3>& fallback) {
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n <= 1.0e-12 || !std::isfinite(n)) return fallback;
    return {v[0] / n, v[1] / n, v[2] / n};
}

std::array<double, 3> cross_vec3(const std::array<double, 3>& a,
                                 const std::array<double, 3>& b) {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

void fft_radix2_inplace(std::vector<std::complex<double>>& a) {
    const std::size_t n = a.size();
    if (n <= 1u) return;
    for (std::size_t i = 1u, j = 0u; i < n; ++i) {
        std::size_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (std::size_t len = 2u; len <= n; len <<= 1u) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (std::size_t i = 0u; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            const std::size_t half = len >> 1u;
            for (std::size_t j = 0u; j < half; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
}

} // namespace

const char* array_kind_name(const ArrayKind kind) noexcept {
    switch (kind) {
    case ArrayKind::Point: return "point";
    case ArrayKind::Line: return "line";
    case ArrayKind::Circle: return "circle";
    }
    return "point";
}

const char* fwh_surface_kind_name(const FwhSurfaceKind kind) noexcept {
    switch (kind) {
    case FwhSurfaceKind::Box: return "box";
    case FwhSurfaceKind::Sphere: return "sphere";
    case FwhSurfaceKind::Cylinder: return "cylinder";
    case FwhSurfaceKind::Stl: return "stl";
    }
    return "box";
}

const char* fwh_surface_type_name(const FwhSurfaceType type) noexcept {
    switch (type) {
    case FwhSurfaceType::Permeable: return "permeable";
    case FwhSurfaceType::Impermeable: return "impermeable";
    }
    return "permeable";
}

bool parse_array_kind(const std::string& raw, ArrayKind& out) {
    const std::string v = to_lower_copy(raw);
    if (v == "point" || v == "single") {
        out = ArrayKind::Point;
        return true;
    }
    if (v == "line" || v == "linear" || v == "line_array") {
        out = ArrayKind::Line;
        return true;
    }
    if (v == "circle" || v == "arc" || v == "ring" || v == "polar") {
        out = ArrayKind::Circle;
        return true;
    }
    return false;
}

bool parse_fwh_surface_kind(const std::string& raw, FwhSurfaceKind& out) {
    const std::string v = to_lower_copy(raw);
    if (v == "box" || v == "cuboid") {
        out = FwhSurfaceKind::Box;
        return true;
    }
    if (v == "sphere") {
        out = FwhSurfaceKind::Sphere;
        return true;
    }
    if (v == "cylinder") {
        out = FwhSurfaceKind::Cylinder;
        return true;
    }
    if (v == "stl" || v == "mesh") {
        out = FwhSurfaceKind::Stl;
        return true;
    }
    return false;
}

bool parse_fwh_surface_type(const std::string& raw, FwhSurfaceType& out) {
    const std::string v = to_lower_copy(raw);
    if (v == "permeable" || v == "porous" || v == "open_surface" || v == "control_surface") {
        out = FwhSurfaceType::Permeable;
        return true;
    }
    if (v == "impermeable" || v == "solid" || v == "wall" || v == "curle") {
        out = FwhSurfaceType::Impermeable;
        return true;
    }
    return false;
}

bool parse_open_face_name(const std::string& raw, std::uint32_t& bit) {
    const std::string v = to_lower_copy(raw);
    if (v == "west" || v == "-x" || v == "xmin") { bit = FWH_OPEN_WEST; return true; }
    if (v == "east" || v == "+x" || v == "xmax") { bit = FWH_OPEN_EAST; return true; }
    if (v == "south" || v == "-y" || v == "ymin") { bit = FWH_OPEN_SOUTH; return true; }
    if (v == "north" || v == "+y" || v == "ymax") { bit = FWH_OPEN_NORTH; return true; }
    if (v == "bottom" || v == "-z" || v == "zmin") { bit = FWH_OPEN_BOTTOM; return true; }
    if (v == "top" || v == "+z" || v == "zmax") { bit = FWH_OPEN_TOP; return true; }
    return false;
}

std::vector<std::string> open_face_names(const std::uint32_t mask) {
    std::vector<std::string> out;
    if (mask & FWH_OPEN_WEST) out.emplace_back("west");
    if (mask & FWH_OPEN_EAST) out.emplace_back("east");
    if (mask & FWH_OPEN_SOUTH) out.emplace_back("south");
    if (mask & FWH_OPEN_NORTH) out.emplace_back("north");
    if (mask & FWH_OPEN_BOTTOM) out.emplace_back("bottom");
    if (mask & FWH_OPEN_TOP) out.emplace_back("top");
    return out;
}

std::vector<ExpandedReceiver> expand_receivers(const std::vector<ReceiverSpec>& specs,
                                               const std::string& default_prefix) {
    std::vector<ExpandedReceiver> out;
    for (std::size_t gi = 0u; gi < specs.size(); ++gi) {
        const ReceiverSpec& s = specs[gi];
        const std::string gname = s.name.empty() ? (default_prefix + "_" + std::to_string(gi + 1u)) : s.name;
        if (s.kind == ArrayKind::Point) {
            ExpandedReceiver r;
            r.group_name = gname;
            r.label = gname;
            r.index_in_group = 0u;
            r.position = s.position;
            r.co_rotating = s.co_rotating;
            out.push_back(std::move(r));
        } else if (s.kind == ArrayKind::Line) {
            const std::uint32_t n = std::max<std::uint32_t>(1u, s.count);
            for (std::uint32_t i = 0u; i < n; ++i) {
                const double t = (n > 1u) ? (static_cast<double>(i) / static_cast<double>(n - 1u)) : 0.0;
                ExpandedReceiver r;
                r.group_name = gname;
                r.label = (n == 1u) ? gname : (gname + "_" + std::to_string(i));
                r.index_in_group = i;
                r.co_rotating = s.co_rotating;
                for (int c = 0; c < 3; ++c) {
                    r.position[c] = s.start[c] + t * (s.end[c] - s.start[c]);
                }
                out.push_back(std::move(r));
            }
        } else { // ArrayKind::Circle
            const std::uint32_t n = std::max<std::uint32_t>(1u, s.count);
            const std::array<double, 3> ax = normalize_vec3(s.axis, {0.0, 0.0, 1.0});
            // Build deterministic orthonormal basis (e1, e2) in the circle plane.
            const std::array<double, 3> ref = (std::abs(ax[0]) < 0.9)
                ? std::array<double, 3>{1.0, 0.0, 0.0}
                : std::array<double, 3>{0.0, 1.0, 0.0};
            const std::array<double, 3> e2 = normalize_vec3(cross_vec3(ax, ref), {0.0, 1.0, 0.0});
            const std::array<double, 3> e1 = normalize_vec3(cross_vec3(e2, ax), {1.0, 0.0, 0.0});
            const double span = s.end_angle_deg - s.start_angle_deg;
            const bool full_circle = std::abs(std::abs(span) - 360.0) < 1.0e-6;
            for (std::uint32_t i = 0u; i < n; ++i) {
                const double frac = (n == 1u)
                    ? 0.0
                    : (full_circle ? (static_cast<double>(i) / static_cast<double>(n))
                                   : (static_cast<double>(i) / static_cast<double>(n - 1u)));
                const double ang_deg = s.start_angle_deg + frac * span;
                const double ang_rad = ang_deg * (kPi / 180.0);
                const double ca = std::cos(ang_rad);
                const double sa = std::sin(ang_rad);
                ExpandedReceiver r;
                r.group_name = gname;
                r.label = (n == 1u) ? gname : (gname + "_" + std::to_string(i));
                r.index_in_group = i;
                r.angle_deg = ang_deg;
                r.has_angle = true;
                r.co_rotating = s.co_rotating;
                for (int c = 0; c < 3; ++c) {
                    r.position[c] = s.center[c] + s.radius * (ca * e1[c] + sa * e2[c]);
                }
                out.push_back(std::move(r));
            }
        }
    }
    return out;
}

bool validate_config(const Config& config,
                     const bool /*si_mode*/,
                     std::string& error) {
    if (!config.enabled) return true;
    if (config.sample_stride == 0u) {
        error = "[acoustics].sample_stride must be >= 1.";
        return false;
    }
    if (!(config.reference_pressure > 0.0) || !std::isfinite(config.reference_pressure)) {
        error = "[acoustics].reference_pressure must be positive and finite.";
        return false;
    }
    if (config.speed_of_sound < 0.0 || !std::isfinite(config.speed_of_sound)) {
        error = "[acoustics].speed_of_sound must be >= 0 and finite.";
        return false;
    }
    if (config.ambient_pressure < 0.0 || !std::isfinite(config.ambient_pressure)) {
        error = "[acoustics].ambient_pressure must be >= 0 and finite.";
        return false;
    }
    if (config.near_field.enabled) {
        if (config.near_field.field_enabled && config.near_field.field_stride == 0u) {
            error = "[acoustics.near_field].field_stride must be >= 1.";
            return false;
        }
        if (config.near_field.roi_enabled) {
            for (int c = 0; c < 3; ++c) {
                if (config.near_field.roi_max[c] < config.near_field.roi_min[c]) {
                    error = "[acoustics.near_field] roi_max must be >= roi_min on all axes.";
                    return false;
                }
            }
        }
        for (const ReceiverSpec& m : config.microphones) {
            if (m.count == 0u) {
                error = "[[acoustics.microphones]].count must be >= 1.";
                return false;
            }
            if (m.kind == ArrayKind::Circle && !(m.radius > 0.0)) {
                error = "[[acoustics.microphones]] circle array requires radius > 0.";
                return false;
            }
        }
    }
    if (config.fwh.enabled) {
        if (!(config.fwh.panel_spacing_lu >= 0.25) || !std::isfinite(config.fwh.panel_spacing_lu)) {
            error = "[acoustics.fwh].panel_spacing_lu must be >= 0.25.";
            return false;
        }
        if (config.fwh.sample_offset_lu < 0.0 || !std::isfinite(config.fwh.sample_offset_lu)) {
            error = "[acoustics.fwh].sample_offset_lu must be >= 0.";
            return false;
        }
        if (config.fwh.rotating) {
            const double ax_n = std::sqrt(
                config.fwh.rotation_axis[0] * config.fwh.rotation_axis[0] +
                config.fwh.rotation_axis[1] * config.fwh.rotation_axis[1] +
                config.fwh.rotation_axis[2] * config.fwh.rotation_axis[2]);
            const double ang_n = std::sqrt(
                config.fwh.angular_velocity[0] * config.fwh.angular_velocity[0] +
                config.fwh.angular_velocity[1] * config.fwh.angular_velocity[1] +
                config.fwh.angular_velocity[2] * config.fwh.angular_velocity[2]);
            if (ax_n <= 1.0e-12 && ang_n <= 1.0e-12) {
                error = "[acoustics.fwh]: rotating surface requires non-zero rotation_axis or angular_velocity.";
                return false;
            }
            if (!std::isfinite(config.fwh.rpm) || !std::isfinite(config.fwh.initial_angle_deg) ||
                !std::isfinite(config.fwh.ramp_duration) || config.fwh.ramp_duration < 0.0) {
                error = "[acoustics.fwh]: invalid rotation parameters (rpm, initial_angle_deg, or ramp_duration).";
                return false;
            }
        }
        switch (config.fwh.surface_kind) {
        case FwhSurfaceKind::Box:
            for (int c = 0; c < 3; ++c) {
                if (!(config.fwh.max_corner[c] > config.fwh.min_corner[c])) {
                    error = "[acoustics.fwh] box surface requires max > min on all axes.";
                    return false;
                }
            }
            if ((config.fwh.open_face_mask & 0x3Fu) == 0x3Fu) {
                error = "[acoustics.fwh] cannot exclude all six faces of a box surface.";
                return false;
            }
            break;
        case FwhSurfaceKind::Sphere:
            if (!(config.fwh.radius > 0.0)) {
                error = "[acoustics.fwh] sphere surface requires radius > 0.";
                return false;
            }
            break;
        case FwhSurfaceKind::Cylinder:
            if (!(config.fwh.radius > 0.0) || !(config.fwh.height > 0.0)) {
                error = "[acoustics.fwh] cylinder surface requires radius > 0 and height > 0.";
                return false;
            }
            break;
        case FwhSurfaceKind::Stl:
            if (config.fwh.stl_file.empty()) {
                error = "[acoustics.fwh] stl surface requires file = \"...\".";
                return false;
            }
            break;
        }
        for (const ReceiverSpec& o : config.fwh.observers) {
            if (o.count == 0u) {
                error = "[[acoustics.fwh.observers]].count must be >= 1.";
                return false;
            }
            if (o.kind == ArrayKind::Circle && !(o.radius > 0.0)) {
                error = "[[acoustics.fwh.observers]] circle array requires radius > 0.";
                return false;
            }
        }
    }
    return true;
}

double compute_oaspl_db(const double p_rms, const double p_ref) noexcept {
    if (!(p_ref > 0.0) || !std::isfinite(p_rms) || p_rms <= 0.0) {
        return -120.0;
    }
    const double ratio = std::max(p_rms / p_ref, 1.0e-12);
    return 20.0 * std::log10(ratio);
}

AcousticSpectrum compute_acoustic_spectrum(const std::vector<double>& signal,
                                           const double dt_s,
                                           const double p_ref,
                                           const std::uint32_t welch_segments) {
    AcousticSpectrum res;
    if (signal.empty() || !(dt_s > 0.0) || !std::isfinite(dt_s)) {
        return res;
    }
    res.samples_used = static_cast<std::uint64_t>(signal.size());
    res.dt_s = dt_s;
    res.sample_rate_hz = 1.0 / dt_s;

    double sum = 0.0;
    for (double v : signal) sum += v;
    const double mean = sum / static_cast<double>(signal.size());
    double sum_sq = 0.0;
    for (double v : signal) {
        const double d = v - mean;
        sum_sq += d * d;
    }
    res.mean_p = mean;
    res.rms_p = std::sqrt(sum_sq / static_cast<double>(signal.size()));
    res.oaspl_db = compute_oaspl_db(res.rms_p, p_ref);

    if (signal.size() < 8u) {
        res.valid = true;
        return res;
    }

    // Choose largest power-of-two segment length fitting the Welch segment request (50% overlap).
    const std::uint32_t req_segs = std::max<std::uint32_t>(1u, welch_segments);
    std::size_t target_n = (req_segs <= 1u)
        ? signal.size()
        : std::max<std::size_t>(8u, (2u * signal.size()) / (req_segs + 1u));
    std::size_t nfft = 8u;
    while ((nfft << 1u) <= target_n) nfft <<= 1u;
    while (nfft > signal.size() && nfft > 8u) nfft >>= 1u;

    const std::size_t hop = std::max<std::size_t>(1u, nfft / 2u);
    std::vector<double> win(nfft, 1.0);
    double win_pow = 0.0;
    for (std::size_t i = 0u; i < nfft; ++i) {
        win[i] = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(nfft - 1u)));
        win_pow += win[i] * win[i];
    }

    const std::size_t bins = nfft / 2u + 1u;
    std::vector<double> psd_acc(bins, 0.0);
    std::vector<std::complex<double>> buf(nfft);
    std::size_t seg_count = 0u;

    for (std::size_t offset = 0u; offset + nfft <= signal.size(); offset += hop) {
        double seg_mean = 0.0;
        for (std::size_t i = 0u; i < nfft; ++i) seg_mean += signal[offset + i];
        seg_mean /= static_cast<double>(nfft);
        for (std::size_t i = 0u; i < nfft; ++i) {
            buf[i] = std::complex<double>((signal[offset + i] - seg_mean) * win[i], 0.0);
        }
        fft_radix2_inplace(buf);
        for (std::size_t k = 0u; k < bins; ++k) {
            const double mag2 = std::norm(buf[k]);
            const double side = (k == 0u || k == nfft / 2u) ? 1.0 : 2.0;
            psd_acc[k] += side * mag2 / (res.sample_rate_hz * win_pow);
        }
        ++seg_count;
    }

    if (seg_count == 0u) {
        res.valid = true;
        return res;
    }

    res.fft_size = static_cast<std::uint32_t>(nfft);
    const double df = res.sample_rate_hz / static_cast<double>(nfft);
    const double p_ref_sq = std::max(p_ref * p_ref, 1.0e-30);
    res.freq_hz.resize(bins);
    res.psd.resize(bins);
    res.spl_db.resize(bins);

    double best_psd = -1.0;
    std::size_t best_k = 1u;
    for (std::size_t k = 0u; k < bins; ++k) {
        const double f = static_cast<double>(k) * df;
        const double pxx = psd_acc[k] / static_cast<double>(seg_count);
        const double band_p2 = pxx * df;
        res.freq_hz[k] = f;
        res.psd[k] = pxx;
        res.spl_db[k] = 10.0 * std::log10(std::max(band_p2 / p_ref_sq, 1.0e-24));
        if (k >= 1u && pxx > best_psd) {
            best_psd = pxx;
            best_k = k;
        }
    }
    if (bins > 1u) {
        res.peak_freq_hz = res.freq_hz[best_k];
        res.peak_spl_db = res.spl_db[best_k];
    }

    // ISO 266 preferred 1/3-octave center frequencies (from f_min up to Nyquist).
    const double f_nyq = 0.5 * res.sample_rate_hz;
    const double f_min = std::max(df, 1.0e-3);
    const int n_lo = static_cast<int>(std::floor(10.0 * std::log10(f_min / 1000.0)));
    const int n_hi = static_cast<int>(std::ceil(10.0 * std::log10(f_nyq / 1000.0)));
    const double band_ratio = std::pow(2.0, 1.0 / 6.0); // 2^(1/6) half-band factor
    for (int n = n_lo; n <= n_hi; ++n) {
        const double fc = 1000.0 * std::pow(10.0, static_cast<double>(n) / 10.0);
        const double fl = fc / band_ratio;
        const double fh = fc * band_ratio;
        if (fh < df || fl > f_nyq) continue;
        double band_p2 = 0.0;
        bool any_bin = false;
        for (std::size_t k = 1u; k < bins; ++k) {
            const double f = res.freq_hz[k];
            if (f >= fl && f < fh) {
                band_p2 += res.psd[k] * df;
                any_bin = true;
            }
        }
        if (any_bin) {
            res.oct3_freq_hz.push_back(fc);
            res.oct3_spl_db.push_back(10.0 * std::log10(std::max(band_p2 / p_ref_sq, 1.0e-24)));
        }
    }

    res.valid = true;
    return res;
}

} // namespace coollbm::acoustics
