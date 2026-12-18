#pragma once

#include "acoustics_config.hpp"
#include "particle_advection_config.hpp"
#include "solver/curved_wall.hpp"
#include "solver/lattice_config.hpp"
#include "surface_ibm_config.hpp"
#include "vk_inlet_settings.hpp"
#include "vtk_output.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace coollbm::generic {

enum class UnitMode {
    SI,
    Lattice
};

enum class FaceId : int {
    West = 0,   // -x
    East = 1,   // +x
    South = 2,  // -y
    North = 3,  // +y
    Bottom = 4, // -z
    Top = 5     // +z
};

enum class BoundaryType {
    Periodic,
    Wall,
    FreeSlip,
    Velocity,
    Pressure,
    Open
};

enum class VelocityProfileKind {
    Uniform,
    Parabolic,
    Table
};

struct FaceBoundarySpec {
    BoundaryType type = BoundaryType::Periodic;
    std::array<double, 3> velocity = {0.0, 0.0, 0.0}; // SI m/s or LBM lu/ts
    std::optional<double> density;                    // SI kg/m^3 or LBM rho
    VelocityProfileKind profile = VelocityProfileKind::Uniform;
    std::string profile_file;
    std::optional<double> temperature;                // SI K or LBM T
};

struct BufferNudgingSpec {
    bool enabled = false;
    double thickness = 0.0;        // SI m (si mode) or cells (lattice mode)
    int cells = 0;                 // optional explicit cell override
    double tau = 0.0;              // SI s (si mode) or steps (lattice mode)
    bool nudge_vertical = false;
    std::string downstream_face = "none"; // "none", "west", "east", "south", "north"
};

struct TopSpongeSpec {
    bool enabled = false;
    double thickness = 0.0;
    int cells = 0;
    double tau = 0.0;
};

enum class GeometryKind {
    Box,
    Sphere,
    Cylinder,
    Stl
};

enum class GeometryFlag {
    Solid,
    Equilibrium
};

struct GeometrySpec {
    GeometryKind kind = GeometryKind::Box;
    std::string name;
    // Box: either min/max OR center/size
    bool has_min_max = false;
    std::array<double, 3> min_corner = {0.0, 0.0, 0.0};
    std::array<double, 3> max_corner = {0.0, 0.0, 0.0};
    std::array<double, 3> center = {0.0, 0.0, 0.0};
    std::array<double, 3> size = {0.0, 0.0, 0.0};
    // Sphere / Cylinder
    double radius = 0.0;
    double height = 0.0;
    char axis = 'z'; // 'x', 'y', 'z'
    int tessellation = 48; // cylinder/sphere mesh resolution for SurfaceIBM
    // STL
    std::string file;
    std::array<double, 3> translate = {0.0, 0.0, 0.0};
    std::array<double, 3> rotate_deg = {0.0, 0.0, 0.0}; // Euler ZYX degrees [roll_x, pitch_y, yaw_z]
    double scale = 1.0;
    // Common
    std::array<double, 3> velocity = {0.0, 0.0, 0.0};
    std::array<double, 3> angular_velocity = {0.0, 0.0, 0.0};
    bool has_rotation_center = false;
    std::array<double, 3> rotation_center = {0.0, 0.0, 0.0};
    bool has_rotation_axis = false;
    std::array<double, 3> rotation_axis = {0.0, 0.0, 1.0};
    double rpm = 0.0;
    double initial_angle_deg = 0.0;
    double ramp_duration = 0.0;
    std::uint64_t ramp_steps = 0u;
    bool surface_ibm = false;
    std::optional<bool> curved_wall; // optional per-geometry curved-wall override
    bool moving_voxels = true;       // rotating geometry: true=moving voxel SDF, false=static voxel + tangential rotating wall velocity
    GeometryFlag flag = GeometryFlag::Solid;
    std::optional<double> temperature;

    bool is_rotating() const noexcept {
        return (rpm != 0.0) ||
               (angular_velocity[0] != 0.0 || angular_velocity[1] != 0.0 || angular_velocity[2] != 0.0);
    }
};

struct ProbeSpec {
    std::string name;
    bool is_line = false;
    std::array<double, 3> position = {0.0, 0.0, 0.0};
    std::array<double, 3> start = {0.0, 0.0, 0.0};
    std::array<double, 3> end = {0.0, 0.0, 0.0};
    std::uint32_t count = 1u;
    std::uint64_t interval = 1u;
};

struct BoxRefinementSpec {
    std::string name;
    std::array<double, 3> min_corner = {0.0, 0.0, 0.0};
    std::array<double, 3> max_corner = {0.0, 0.0, 0.0};

    // Optional Cylindrical Sliding-Mesh Local Rotating Reference Frame (LRF) settings.
    bool rotating_frame = false;
    bool has_rotation_center = false;
    std::array<double, 3> rotation_center = {0.0, 0.0, 0.0};
    bool has_rotation_axis = false;
    std::array<double, 3> rotation_axis = {0.0, 0.0, 1.0};
    double rpm = 0.0;
    std::array<double, 3> angular_velocity = {0.0, 0.0, 0.0};
    double initial_angle_deg = 0.0;
    double ramp_duration = 0.0;
    double sliding_radius = 0.0;
    bool has_sliding_axial = false;
    double sliding_s_min = 0.0;
    double sliding_s_max = 0.0;
    bool has_sliding_z = false;
    double sliding_z_min = 0.0;
    double sliding_z_max = 0.0;
};

struct CoolLBMDeck {
    // [case]
    std::string case_name = "coollbm_case";
    std::filesystem::path deck_path;
    std::filesystem::path base_dir;

    // [units]
    UnitMode unit_mode = UnitMode::SI;
    double reference_velocity = 1.0;     // SI m/s (ignored in Lattice mode)
    double lbm_reference_velocity = 0.08;
    double density = 1.225;              // SI kg/m^3 (1.0 in Lattice mode)
    double reference_temperature = 293.15;
    double temperature_scale = 1.0;

    // [domain]
    bool has_size = false;
    std::array<double, 3> size = {0.0, 0.0, 0.0};
    std::array<double, 3> origin = {0.0, 0.0, 0.0};
    double cell_size = 0.0;
    bool has_resolution = false;
    std::array<std::uint32_t, 3> resolution = {0u, 0u, 0u};
    std::array<std::uint32_t, 3> gpu_split = {1u, 1u, 1u};

    // [lattice]
    Momentum_Lattice velocity_set = Momentum_Lattice::Q19;
    Collision_Operator collision = Collision_Operator::SRT;
    double trt_magic = 3.0 / 16.0;
    MRT_Relaxation_Rates mrt_rates;
    KBC_Configuration kbc;
    DDF_Storage ddf_storage = DDF_Storage::FP16C;
    bool thermal_enabled = false;
    Temperature_Lattice thermal_lattice = Temperature_Lattice::Q7;

    // [time]
    bool has_steps = false;
    std::uint64_t steps = 0u;
    bool has_duration = false;
    double duration = 0.0;

    // [physics]
    double kinematic_viscosity = 1.48e-5; // SI m^2/s or LBM nu
    double thermal_diffusivity = 2.1e-5;  // SI m^2/s or LBM alpha
    std::array<double, 3> body_force = {0.0, 0.0, 0.0};
    std::array<double, 3> rotation = {0.0, 0.0, 0.0};
    std::array<double, 3> gravity = {0.0, 0.0, -9.81};
    bool buoyancy = false;
    double thermal_expansion = 3.4e-3;

    // [physics.sgs]
    Subgrid_Configuration sgs;
    std::uint64_t sgs_diagnostics_interval = 0u;

    // [physics.wall_model]
    Wall_Model_Configuration wall_model;

    // [physics.surface_ibm]
    coollbm::surface_ibm::Config surface_ibm;

    // [physics.curved_wall]
    coollbm::solver::Curved_Wall_Configuration curved_wall;

    // [initial]
    std::array<double, 3> initial_velocity = {0.0, 0.0, 0.0};
    std::optional<double> initial_density;
    std::optional<double> initial_temperature;
    std::string initial_profile_file;

    // [boundaries.*]
    std::array<FaceBoundarySpec, 6> faces;
    BufferNudgingSpec buffer_nudging;
    TopSpongeSpec top_sponge;
    coollbm::bc::VkInletSettings vk_inlet;

    // [[geometry]]
    std::vector<GeometrySpec> geometries;

    // [nesting]
    bool nesting_enabled = false;
    std::vector<double> nesting_z_interfaces;
    std::vector<BoxRefinementSpec> nesting_boxes;

    // [particles]
    coollbm::particle_advection::Config particles;

    // [acoustics]
    coollbm::acoustics::Config acoustics;

    // [[probes]]
    std::vector<ProbeSpec> probes;

    // [statistics]
    bool statistics_enabled = false;
    bool has_statistics_start_step = false;
    std::uint64_t statistics_start_step = 0u;
    std::uint64_t statistics_window_steps = 0u;
    std::uint64_t statistics_stride = 1u;
    coollbm::run::AvgTurbulenceOutput statistics_turbulence;

    // [output]
    std::string output_dir = "results";
    std::string output_prefix;
    bool output_vtk = true;
    bool output_vtkhdf = false;
    bool output_netcdf = false;
    bool output_raw_vtk = false;
    std::uint64_t unsteady_interval = 0u;
    std::uint64_t unsteady_start_step = 0u;
    bool output_clip_enabled = false;
    std::array<double, 3> output_clip_min = {0.0, 0.0, 0.0};
    std::array<double, 3> output_clip_max = {0.0, 0.0, 0.0};
    std::uint32_t output_stride = 1u;
    std::uint64_t checkpoint_interval_steps = 0u;
    double checkpoint_interval_minutes = 0.0;
    std::uint32_t checkpoint_keep_count = 2u;

    // [aerodynamics]
    double aero_ref_area = 0.0;   // <= 0 -> auto from geometry bounds or 1.0
    double aero_ref_length = 1.0; // characteristic length for torque coefficients / Strouhal
    std::array<double, 3> aero_flow_dir = {1.0, 0.0, 0.0};
    std::array<double, 3> aero_lift_dir = {0.0, 0.0, 1.0};
    std::array<double, 3> aero_moment_center = {0.0, 0.0, 0.0};

    // [stopping]
    std::optional<double> stop_residual_u;
    std::uint32_t stop_residual_patience = 5u;
    bool has_stop_max_mach_guard = false;
    double stop_max_mach_guard = 0.65; // <= 0 disables divergence guard

    // Resolved grid & unit conversions (populated by parse_coollbm_deck)
    std::array<std::uint32_t, 3> resolved_grid = {0u, 0u, 0u};
    double resolved_dx = 1.0;
    double resolved_dt = 1.0;
    std::uint64_t resolved_steps = 0u;
    double resolved_nu_lbm = 1.0 / 6.0;
    double resolved_alpha_lbm = 1.0 / 6.0;
    double resolved_u_scale = 1.0; // u_lbm / u_phys

    bool is_kbc_compressible() const noexcept {
        return collision == Collision_Operator::KBC && kbc.compressible;
    }
    double ambient_temperature_lbm() const noexcept {
        return is_kbc_compressible() ? static_cast<double>(kbc.reference_temperature) : 1.0;
    }
    double sound_speed_lbm() const noexcept {
        return is_kbc_compressible()
            ? std::sqrt(static_cast<double>(kbc.adiabatic_gamma) * static_cast<double>(kbc.reference_temperature))
            : (1.0 / std::sqrt(3.0));
    }
    double resolved_temp_scale() const noexcept {
        if (unit_mode != UnitMode::SI) return 1.0;
        return is_kbc_compressible()
            ? (reference_temperature / static_cast<double>(kbc.reference_temperature))
            : temperature_scale;
    }
    double resolved_temp_offset() const noexcept {
        if (unit_mode != UnitMode::SI) return 0.0;
        return is_kbc_compressible() ? 0.0 : (reference_temperature - temperature_scale);
    }

    CoolLBMDeck();
};

const char* unit_mode_name(UnitMode mode) noexcept;
const char* face_name(FaceId face) noexcept;
const char* boundary_type_name(BoundaryType type) noexcept;

bool parse_coollbm_deck_text(const std::string& text,
                             const std::filesystem::path& base_dir,
                             CoolLBMDeck& deck,
                             std::string& error);
bool parse_coollbm_deck(const std::filesystem::path& deck_path,
                        CoolLBMDeck& deck,
                        std::string& error);

bool resolve_coollbm_deck(CoolLBMDeck& deck, std::string& error);

std::string format_coollbm_deck_toml(const CoolLBMDeck& deck);
bool write_coollbm_deck_toml(const CoolLBMDeck& deck,
                             const std::filesystem::path& path,
                             std::string& error);

std::string format_coollbm_deck_dump(const CoolLBMDeck& deck);
bool write_coollbm_deck_dump(const CoolLBMDeck& deck,
                             const std::filesystem::path& path,
                             std::string& error);

} // namespace coollbm::generic
