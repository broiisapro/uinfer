#pragma once

#include <arm_neon.h>

namespace uinfer {

// Sixteen int8 weights as four f32 vectors. Internal to src/kernels/neon.
inline float32x4x4_t WidenInt8(int8x16_t bytes) {
  const int16x8_t low = vmovl_s8(vget_low_s8(bytes));
  const int16x8_t high = vmovl_high_s8(bytes);
  return {{vcvtq_f32_s32(vmovl_s16(vget_low_s16(low))), vcvtq_f32_s32(vmovl_high_s16(low)),
           vcvtq_f32_s32(vmovl_s16(vget_low_s16(high))), vcvtq_f32_s32(vmovl_high_s16(high))}};
}

}  // namespace uinfer
