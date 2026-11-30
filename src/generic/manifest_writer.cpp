#include "manifest_writer.hpp"
#include "solver_control.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace coollbm::generic {

namespace {

std::string normalize_rel_path(const std::filesystem::path& base,
                               const std::filesystem::path& target) {
    std::error_code ec;
    std::filesystem::path rel = std::filesystem::relative(target, base, ec);
    if (ec || rel.empty()) rel = target;
    return rel.generic_string();
}

} // namespace

OutputManifestBuilder::OutputManifestBuilder(const CoolLBMDeck& deck,
                                             const std::filesystem::path& output_dir)
    : case_name_(deck.case_name),
      unit_mode_(unit_mode_name(deck.unit_mode)),
      output_dir_(output_dir),
      base_grid_(deck.resolved_grid),
      base_dx_(deck.resolved_dx),
      base_dt_(deck.resolved_dt),
      nested_(deck.nesting_enabled),
      thermal_(deck.thermal_enabled) {}

void OutputManifestBuilder::record(ManifestArtifact artifact) {
    artifact.relative_path = normalize_rel_path(output_dir_, artifact.relative_path);
    for (auto& existing : artifacts_) {
        if (existing.relative_path == artifact.relative_path &&
            existing.category == artifact.category &&
            existing.step == artifact.step) {
            existing = std::move(artifact);
            return;
        }
    }
    artifacts_.push_back(std::move(artifact));
}

bool OutputManifestBuilder::write(std::string& error) const {
    std::error_code ec;
    std::filesystem::create_directories(output_dir_, ec);
    if (ec) {
        error = "failed to create manifest directory: " + ec.message();
        return false;
    }

    const std::filesystem::path final_path = output_dir_ / "output_manifest.json";
    const std::filesystem::path tmp_path = output_dir_ / "output_manifest.json.tmp";

    std::ostringstream out;
    out << std::setprecision(10);
    out << "{\n";
    out << "  \"schema\": \"coollbm.output_manifest.v2\",\n";
    out << "  \"compatible_schemas\": [\"streamcenterplus.output_manifest.v2\"],\n";
    out << "  \"solver\": \"CoolLBM\",\n";
    out << "  \"solver_version\": \"4.0.0\",\n";
    out << "  \"case_name\": \"" << json_escape(case_name_) << "\",\n";
    out << "  \"unit_mode\": \"" << json_escape(unit_mode_) << "\",\n";
    out << "  \"nested\": " << (nested_ ? "true" : "false") << ",\n";
    out << "  \"thermal\": " << (thermal_ ? "true" : "false") << ",\n";
    out << "  \"base_grid\": [" << base_grid_[0] << ", " << base_grid_[1] << ", " << base_grid_[2] << "],\n";
    out << "  \"base_dx\": " << base_dx_ << ",\n";
    out << "  \"base_dt\": " << base_dt_ << ",\n";
    out << "  \"variants\": [\n";
    for (std::size_t i = 0u; i < artifacts_.size(); ++i) {
        const auto& a = artifacts_[i];
        out << "    {\n";
        out << "      \"category\": \"" << json_escape(a.category) << "\",\n";
        out << "      \"format\": \"" << json_escape(a.format) << "\",\n";
        out << "      \"path\": \"" << json_escape(a.relative_path) << "\",\n";
        out << "      \"step\": " << a.step << ",\n";
        out << "      \"time_s\": " << a.time_s << ",\n";
        out << "      \"dimensions\": [" << a.dimensions[0] << ", " << a.dimensions[1] << ", " << a.dimensions[2] << "],\n";
        out << "      \"origin\": [" << a.origin[0] << ", " << a.origin[1] << ", " << a.origin[2] << "],\n";
        out << "      \"spacing\": " << a.spacing << ",\n";
        out << "      \"quantities\": [";
        for (std::size_t q = 0u; q < a.quantities.size(); ++q) {
            if (q > 0u) out << ", ";
            const auto& qty = a.quantities[q];
            out << "{\"name\": \"" << json_escape(qty.name)
                << "\", \"association\": \"" << json_escape(qty.association)
                << "\", \"components\": " << qty.components
                << ", \"unit\": \"" << json_escape(qty.unit) << "\"}";
        }
        out << "]\n";
        out << "    }" << (i + 1u < artifacts_.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";

    std::ofstream file(tmp_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        error = "failed to open temporary manifest file: " + tmp_path.string();
        return false;
    }
    const std::string payload = out.str();
    file.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    file.close();
    if (!file) {
        error = "failed writing manifest payload";
        return false;
    }

    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(final_path, ec);
        ec.clear();
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            error = "failed to commit output_manifest.json: " + ec.message();
            return false;
        }
    }
    return true;
}

} // namespace coollbm::generic
