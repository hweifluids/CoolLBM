#include "acoustics_kernels.hpp"

namespace coollbm::acoustics {

std::string acoustics_cuda_source() {
    std::string source;
    source.reserve(16384u);
    source += '\n';
#include "coollbm_acoustics_kernels.inc"
    return source;
}

} // namespace coollbm::acoustics
