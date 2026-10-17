#include <uinfer/safetensors.h>

#include <bit>
#include <cstdint>

namespace uinfer {

void bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    dst[i] = std::bit_cast<float>(static_cast<uint32_t>(src[i]) << 16);
  }
}

}  // namespace uinfer
