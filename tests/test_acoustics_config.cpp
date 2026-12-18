#include "acoustics_config.hpp"
#include "generic/deck.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int fail(const std::string& msg) {
    std::cerr << "[FAIL] " << msg << '\n';
    return 1;
}

} // namespace

int main() {
    using namespace coollbm::acoustics;
    using namespace coollbm::generic;

    // 1. TOML deck roundtrip test for full [acoustics] hierarchy
    const std::string toml = R"(
[case]
name = "acoustics_roundtrip"
output_dir = "results_ac"

[units]
mode = "si"
reference_velocity = 20.0
lbm_reference_velocity = 0.08
density = 1.225

[domain]
size = [2.0, 2.0, 2.0]
origin = [-1.0, -1.0, -1.0]
resolution = [64, 64, 64]

[time]
steps = 500

[acoustics]
enabled = true
start_step = 100
sample_stride = 2
reference_pressure = 2.0e-5
speed_of_sound = 343.0
freestream_velocity = [20.0, 0.0, 0.0]
compute_spectra = true
welch_segments = 4

[acoustics.near_field]
enabled = true
field_enabled = true
field_stride = 4
roi_enabled = true
roi_min = [-0.5, -0.5, -0.1]
roi_max = [0.5, 0.5, 0.1]
trilinear_interpolation = true

[[acoustics.microphones]]
name = "mic_pt"
kind = "point"
position = [0.3, 0.0, 0.0]

[[acoustics.microphones]]
name = "mic_arc"
kind = "circle"
center = [0.0, 0.0, 0.0]
axis = [0.0, 0.0, 1.0]
radius = 0.6
start_angle_deg = 0.0
end_angle_deg = 180.0
count = 7

[acoustics.fwh]
enabled = true
surface_kind = "box"
surface_type = "permeable"
min = [-0.4, -0.4, -0.4]
max = [0.4, 0.4, 0.4]
open_faces = ["east"]
panel_spacing_lu = 1.5
trilinear_interpolation = true
convective = true

[[acoustics.fwh.observers]]
name = "far_ring"
kind = "circle"
center = [0.0, 0.0, 0.0]
axis = [0.0, 0.0, 1.0]
radius = 10.0
start_angle_deg = 0.0
end_angle_deg = 360.0
count = 12
)";

    CoolLBMDeck deck;
    std::string err;
    if (!parse_coollbm_deck_text(toml, {}, deck, err)) {
        return fail("parse_coollbm_deck_text failed: " + err);
    }
    if (!deck.acoustics.enabled || !deck.acoustics.near_field.enabled || !deck.acoustics.fwh.enabled) {
        return fail("acoustics flags not parsed");
    }
    if (deck.acoustics.start_step != 100u || deck.acoustics.sample_stride != 2u) {
        return fail("start_step/sample_stride mismatch");
    }
    if ((deck.acoustics.fwh.open_face_mask & FWH_OPEN_EAST) == 0u) {
        return fail("open_faces mask missing east");
    }
    if (deck.acoustics.microphones.size() != 2u || deck.acoustics.fwh.observers.size() != 1u) {
        return fail("receiver counts mismatch");
    }

    // Format back to TOML and re-parse to verify lossless roundtrip
    const std::string formatted = format_coollbm_deck_toml(deck);
    CoolLBMDeck deck2;
    if (!parse_coollbm_deck_text(formatted, {}, deck2, err)) {
        return fail("roundtrip re-parse failed: " + err + "\nTOML:\n" + formatted);
    }
    if (deck2.acoustics.microphones.size() != 2u || deck2.acoustics.fwh.observers.size() != 1u ||
        deck2.acoustics.fwh.open_face_mask != FWH_OPEN_EAST ||
        !deck2.acoustics.near_field.roi_enabled ||
        std::abs(deck2.acoustics.speed_of_sound - 343.0) > 1.0e-9) {
        return fail("roundtrip field mismatch");
    }

    // 2. Receiver expansion test (Point + Line + Circle)
    const auto mics = expand_receivers(deck2.acoustics.microphones, "mic");
    if (mics.size() != 8u) {
        return fail("expected 8 expanded mics, got " + std::to_string(mics.size()));
    }
    const auto obs = expand_receivers(deck2.acoustics.fwh.observers, "obs");
    if (obs.size() != 12u) {
        return fail("expected 12 expanded observers, got " + std::to_string(obs.size()));
    }
    for (const auto& o : obs) {
        const double r = std::sqrt(o.position[0] * o.position[0] +
                                   o.position[1] * o.position[1] +
                                   o.position[2] * o.position[2]);
        if (std::abs(r - 10.0) > 1.0e-6) {
            return fail("observer ring radius mismatch: " + std::to_string(r));
        }
    }

    // 3. Pure-C++ Welch FFT / OASPL / 1/3-octave accuracy on analytical sine wave
    // p(t) = A * sin(2*pi*f0*t), A = sqrt(2) * 2.0 Pa -> p_rms = 2.0 Pa -> OASPL = 100.0 dB re 20 uPa
    constexpr double f0 = 250.0;
    constexpr double fs = 4096.0;
    constexpr double dt = 1.0 / fs;
    constexpr double amp = 2.0 * 1.4142135623730951;
    constexpr std::size_t N = 4096u;
    std::vector<double> sig(N);
    for (std::size_t i = 0u; i < N; ++i) {
        sig[i] = amp * std::sin(2.0 * 3.14159265358979323846 * f0 * static_cast<double>(i) * dt);
    }
    const AcousticSpectrum sp = compute_acoustic_spectrum(sig, dt, 20.0e-6, 4u);
    if (!sp.valid) {
        return fail("spectrum computation returned invalid");
    }
    if (std::abs(sp.rms_p - 2.0) > 0.01) {
        return fail("RMS mismatch: expected 2.0, got " + std::to_string(sp.rms_p));
    }
    if (std::abs(sp.oaspl_db - 100.0) > 0.05) {
        return fail("OASPL mismatch: expected 100.0 dB, got " + std::to_string(sp.oaspl_db));
    }
    if (std::abs(sp.peak_freq_hz - f0) > 8.0) {
        return fail("Peak frequency mismatch: expected 250 Hz, got " + std::to_string(sp.peak_freq_hz));
    }
    if (sp.oct3_freq_hz.empty() || sp.oct3_freq_hz.size() != sp.oct3_spl_db.size()) {
        return fail("1/3-octave band output invalid");
    }

    std::cout << "[PASS] CoolLBM.AcousticsConfig: roundtrip, expansion, Welch FFT/OASPL ("
              << sp.oaspl_db << " dB @ " << sp.peak_freq_hz << " Hz) verified.\n";
    return 0;
}
