#include "neon_kernels.h"
#include "neon_widen.h"

#include <cstdint>
#include <string>

#include <arm_neon.h>

#include <uinfer/error.h>
#include <uinfer/tensor.h>

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;

void CheckGroups(const QMatrix4& w, const char* kernel) {
  if ((w.group != 32 && w.group != 64 && w.group != 128) || w.cols % w.group != 0) {
    throw Error(std::string(kernel) + ": group must be 32, 64 or 128 and divide cols, got group " +
                std::to_string(w.group) + " and cols " + std::to_string(w.cols));
  }
}

// The 32 codes (-8 to 7) of 16 bytes, in column order: the low half of a byte
// is the even column.
inline int8x16x2_t UnpackCodes(const uint8_t* q) {
  const uint8x16_t bytes = vld1q_u8(q);
  const int8x16_t eight = vdupq_n_s8(8);
  const int8x16_t even = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, vdupq_n_u8(15))), eight);
  const int8x16_t odd = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4)), eight);
  return {{vzip1q_s8(even, odd), vzip2q_s8(even, odd)}};
}

}  // namespace

// y[r] = sum_j code[r,j] * scale[r, j / group] * x[j] + bias[r]. x stays f32,
// so nothing is lost beyond f32 rounding. Eight accumulators sum one group, and
// the group's scale is applied when they join the row's totals. The order is
// fixed; rows are partitioned with grain 16.
void NeonGemvQ4(const QMatrix4& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  CheckGroups(w, "gemv_q4");
  const int groups = w.cols / w.group;
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const uint8_t* q = w.q + r * (w.cols / 2);
      const uint16_t* scales = w.scale_f16 + r * groups;
      const float* xg = x;
      float32x4_t total[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                              vdupq_n_f32(0.0f)};
      for (int g = 0; g < groups; ++g) {
        float32x4_t acc[8] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                              vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                              vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
        for (int j = 0; j < w.group; j += 32) {
          const int8x16x2_t codes = UnpackCodes(q + j / 2);
          const float32x4x4_t first = WidenInt8(codes.val[0]);
          const float32x4x4_t second = WidenInt8(codes.val[1]);
          for (int v = 0; v < 4; ++v) {
            acc[v] = vfmaq_f32(acc[v], first.val[v], vld1q_f32(xg + j + v * 4));
            acc[v + 4] = vfmaq_f32(acc[v + 4], second.val[v], vld1q_f32(xg + j + 16 + v * 4));
          }
        }
        const float scale = f16_to_f32(scales[g]);
        for (int v = 0; v < 4; ++v) {
          total[v] = vfmaq_n_f32(total[v], vaddq_f32(acc[v], acc[v + 4]), scale);
        }
        q += w.group / 2;
        xg += w.group;
      }
      const float sum =
          vaddvq_f32(vaddq_f32(vaddq_f32(total[0], total[1]), vaddq_f32(total[2], total[3])));
      y[r] = (bias != nullptr) ? sum + bias[r] : sum;
    }
  });
}

// The same product for `n` tokens, through the tiled f32 GEMM.
void NeonGemmQ4(const float* x, const QMatrix4& w, const float* bias, float* y, int n,
                ThreadPool& pool) {
  CheckGroups(w, "gemm_q4");
  const int groups = w.cols / w.group;
  NeonGemmWidened(
      x, bias, y, n, w.rows, w.cols,
      [&](int64_t row, int col, int count, float* out) {
        const uint8_t* q = w.q + row * (w.cols / 2) + col / 2;
        const uint16_t* scales = w.scale_f16 + row * groups + col / w.group;
        for (int j = 0; j < count; j += 32) {
          const int8x16x2_t codes = UnpackCodes(q + j / 2);
          const float scale = f16_to_f32(scales[j / w.group]);
          for (int half = 0; half < 2; ++half) {
            const float32x4x4_t wide = WidenInt8(codes.val[half]);
            for (int v = 0; v < 4; ++v) {
              vst1q_f32(out + j + half * 16 + v * 4, vmulq_n_f32(wide.val[v], scale));
            }
          }
        }
      },
      pool);
}

}  // namespace uinfer
