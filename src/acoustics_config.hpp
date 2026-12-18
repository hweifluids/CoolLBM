#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace coollbm::acoustics {

enum class ArrayKind : std::uint32_t {
    Point = 0u,
    Line = 1u,
    Circle = 2u
};

enum class FwhSurfaceKind : std::uint32_t {
    Box = 0u,
    Sphere = 1u,
    Cylinder = 2u,
    Stl = 3u
};

enum class FwhSurfaceType : std::uint32_t {
    Permeable = 0u,
    Impermeable = 1u
};

// Bitmask of box faces to omit from a permeable FWH box (e.g. downstream wake face).
enum FwhOpenFaceMask : std::uint32_t {
    FWH_OPEN_NONE   = 0u,
    FWH_OPEN_WEST   = 1u << 0u,
    FWH_OPEN_EAST   = 1u << 1u,
    FWH_OPEN_SOUTH  = 1u << 2u,
    FWH_OPEN_NORTH  = 1u << 3u,
    FWH_OPEN_BOTTOM = 1u << 4u,
    FWH_OPEN_TOP    = 1u << 5u
};

struct ReceiverSpec {
    std::string name;
    ArrayKind kind = ArrayKind::Point;
    std::array<double, 3> position = {0.0, 0.0, 0.0}; // Point
    std::array<double, 3> start = {0.0, 0.0, 0.0};    // Line
    std::array<double, 3> end = {0.0, 0.0, 0.0};      // Line
    std::array<double, 3> center = {0.0, 0.0, 0.0};   // Circle / polar arc
    std::array<double, 3> axis = {0.0, 0.0, 1.0};     // Circle normal axis
    double radius = 1.0;                              // Circle radius
    double start_angle_deg = 0.0;                     // Circle arc start angle
    double end_angle_deg = 360.0;                     // Circle arc end angle
    std::uint32_t count = 1u;                         // Number of receivers in Line or Circle
    bool co_rotating = false;                         // true = sample in local rotating LRF frame (blade-mounted sensor)
};

struct ExpandedReceiver {
    std::string group_name;
    std::string label;
    std::uint32_t index_in_group = 0u;
    std::array<double, 3> position = {0.0, 0.0, 0.0};
    double angle_deg = 0.0;
    bool has_angle = false;
    bool co_rotating = false;
};

struct NearFieldConfig {
    bool enabled = false;
    bool field_enabled = false;
    std::uint64_t field_stride = 4u;
    bool roi_enabled = false;
    std::array<double, 3> roi_min = {0.0, 0.0, 0.0};
    std::array<double, 3> roi_max = {0.0, 0.0, 0.0};
    bool trilinear_interpolation = true;
};

struct FwhConfig {
    bool enabled = false;
    FwhSurfaceKind surface_kind = FwhSurfaceKind::Box;
    FwhSurfaceType surface_type = FwhSurfaceType::Permeable;

    // Box bounds (SI m or LBM lu)
    std::array<double, 3> min_corner = {0.0, 0.0, 0.0};
    std::array<double, 3> max_corner = {0.0, 0.0, 0.0};
    std::uint32_t open_face_mask = FWH_OPEN_NONE;

    // Sphere / Cylinder
    std::array<double, 3> center = {0.0, 0.0, 0.0};
    double radius = 0.0;
    double height = 0.0;
    char axis = 'z';
    std::uint32_t tessellation = 48u;
    bool include_caps = true;

    // STL
    std::string stl_file;
    std::array<double, 3> translate = {0.0, 0.0, 0.0};
    std::array<double, 3> rotate_deg = {0.0, 0.0, 0.0};
    double scale = 1.0;

    // Surface sampling & physics
    double panel_spacing_lu = 1.5;      // target spacing for Box/Cylinder/Sphere panels in lu
    double sample_offset_lu = 0.0;      // outward normal offset in lu (0 = auto 0.75 for impermeable, 0 for permeable)
    bool trilinear_interpolation = true;
    bool convective = true;             // use Form 1C convective FWH when |freestream_velocity| > 0

    // Rotating-machinery moving FWH surface (Farassat Form 1A moving-panel & Sliding-Mesh LRF)
    bool rotating = false;
    std::string lrf_zone;                              // optional [[nesting.boxes]] LRF or [[geometry]] body name
    std::array<double, 3> rotation_center = {0.0, 0.0, 0.0};
    std::array<double, 3> rotation_axis = {0.0, 0.0, 1.0};
    double rpm = 0.0;                                  // target angular speed in RPM (takes precedence when != 0)
    std::array<double, 3> angular_velocity = {0.0, 0.0, 0.0}; // rad/s (SI) or rad/step (lattice)
    double initial_angle_deg = 0.0;
    double ramp_duration = 0.0;                        // C^2 spin-up duration (s in SI, steps in lattice)
    bool use_quintic_ramp = false;                     // true when linked to Sliding-Mesh LRF C^2 quintic ramp

    std::vector<ReceiverSpec> observers;
};

struct Config {
    bool enabled = false;
    std::uint64_t start_step = 0u;
    std::uint64_t sample_stride = 1u;
    double reference_pressure = 20.0e-6;            // SPL p_ref (20 uPa in SI)
    double ambient_pressure = 0.0;                  // 0 = auto from LBM ambient rho0 * cs^2 or rho0 * T0
    double speed_of_sound = 0.0;                    // 0 = exact LBM c_s * dx / dt; >0 = explicit SI c0 [m/s]
    std::array<double, 3> freestream_velocity = {0.0, 0.0, 0.0};
    bool compute_spectra = true;
    std::uint32_t welch_segments = 4u;
    std::uint32_t flush_interval_steps = 0u;        // 0 = GPU-resident until finalization

    NearFieldConfig near_field;
    std::vector<ReceiverSpec> microphones;
    FwhConfig fwh;

    bool has_near_field_mics() const noexcept {
        return enabled && near_field.enabled && !microphones.empty();
    }
    bool has_near_field_volume() const noexcept {
        return enabled && near_field.enabled && near_field.field_enabled;
    }
    bool has_fwh() const noexcept {
        return enabled && fwh.enabled && !fwh.observers.empty();
    }
    bool any_active() const noexcept {
        return has_near_field_mics() || has_near_field_volume() || has_fwh();
    }
};

// Pure-C++ acoustic spectral analysis result (Welch PSD + SPL dB + 1/3-octave bands).
struct AcousticSpectrum {
    bool valid = false;
    std::uint64_t samples_used = 0u;
    std::uint32_t fft_size = 0u;
    double dt_s = 0.0;
    double sample_rate_hz = 0.0;
    double mean_p = 0.0;
    double rms_p = 0.0;
    double oaspl_db = 0.0;
    double peak_freq_hz = 0.0;
    double peak_spl_db = 0.0;
    std::vector<double> freq_hz;
    std::vector<double> psd;        // Pa^2 / Hz (or lbm^2 / (1/ts))
    std::vector<double> spl_db;     // narrowband SPL [dB re p_ref]
    std::vector<double> oct3_freq_hz;
    std::vector<double> oct3_spl_db;
};

const char* array_kind_name(ArrayKind kind) noexcept;
const char* fwh_surface_kind_name(FwhSurfaceKind kind) noexcept;
const char* fwh_surface_type_name(FwhSurfaceType type) noexcept;

bool parse_array_kind(const std::string& raw, ArrayKind& out);
bool parse_fwh_surface_kind(const std::string& raw, FwhSurfaceKind& out);
bool parse_fwh_surface_type(const std::string& raw, FwhSurfaceType& out);
bool parse_open_face_name(const std::string& raw, std::uint32_t& bit);
std::vector<std::string> open_face_names(std::uint32_t mask);

// Expands Point / Line / Circle receiver groups into individual 3D receiver points.
std::vector<ExpandedReceiver> expand_receivers(const std::vector<ReceiverSpec>& specs,
                                               const std::string& default_prefix);

// Validates acoustic configuration against domain / unit settings.
bool validate_config(const Config& config,
                     bool si_mode,
                     std::string& error);

// Computes OASPL [dB] from RMS pressure and reference pressure.
double compute_oaspl_db(double p_rms, double p_ref) noexcept;

// Pure-C++ Welch overlapping Hann-windowed FFT acoustic spectrum and ISO 1/3-octave bands.
AcousticSpectrum compute_acoustic_spectrum(const std::vector<double>& signal,
                                           double dt_s,
                                           double p_ref,
                                           std::uint32_t welch_segments = 4u);

} // namespace coollbm::acoustics
