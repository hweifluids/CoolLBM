#pragma once

#include "deck.hpp"
#include "solver_control.hpp"

#include <string>

namespace coollbm::generic {

struct RunSummary {
    bool succeeded = false;
    bool stopped_clean = false;
    std::uint64_t steps_completed = 0u;
    double preprocess_seconds = 0.0;
    double solve_seconds = 0.0;
    double total_seconds = 0.0;
    std::uint64_t avg_samples = 0u;
    std::uint64_t particles_total = 0u;
    std::uint64_t particles_migrated = 0u;
    std::uint64_t particles_cross_level = 0u;
    std::string manifest_path;
    std::string error;
};

// Runs a validated CoolLBMDeck on GPU (single-level or vertically nested,
// single-GPU, multi-GPU, or MPI), writing all configured field, statistics,
// probe, diagnostics, Lagrangian particle outputs, and output_manifest.json.
bool run_coollbm_case(const CoolLBMDeck& deck,
                      RunSummary& summary,
                      const RunControlOptions& control = RunControlOptions{});

} // namespace coollbm::generic
