#pragma once

#include <string>

namespace coollbm::acoustics {

// Native CUDA source embedded from src/device/acoustics_kernels.cu.
std::string acoustics_cuda_source();

} // namespace coollbm::acoustics
