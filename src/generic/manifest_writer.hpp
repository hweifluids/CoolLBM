#pragma once

#include "deck.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace coollbm::generic {

struct ManifestQuantity {
    std::string name;
    std::string association = "point"; // "point" or "cell"
    std::uint32_t components = 1u;
    std::string unit;
};

struct ManifestArtifact {
    std::string category;      // "instantaneous", "snapshot", "time_average", "particles", "probe_csv", "diagnostics_csv"
    std::string format;        // "vtk", "vtkhdf", "netcdf", "vtp", "csv"
    std::string relative_path; // forward-slash relative path from output_dir
    std::uint64_t step = 0u;
    double time_s = 0.0;
    std::array<std::uint32_t, 3> dimensions = {0u, 0u, 0u};
    std::array<double, 3> origin = {0.0, 0.0, 0.0};
    double spacing = 0.0;
    std::vector<ManifestQuantity> quantities;
};

class OutputManifestBuilder {
public:
    OutputManifestBuilder(const CoolLBMDeck& deck, const std::filesystem::path& output_dir);

    void record(ManifestArtifact artifact);

    // Atomically writes <output_dir>/output_manifest.json (schema v2, compatible
    // with CoolLBM GUI and StreamCenter+ Result Catalog v2).
    bool write(std::string& error) const;

private:
    std::string case_name_;
    std::string unit_mode_;
    std::filesystem::path output_dir_;
    std::array<std::uint32_t, 3> base_grid_ = {0u, 0u, 0u};
    double base_dx_ = 1.0;
    double base_dt_ = 1.0;
    bool nested_ = false;
    bool thermal_ = false;
    std::vector<ManifestArtifact> artifacts_;
};

} // namespace coollbm::generic
