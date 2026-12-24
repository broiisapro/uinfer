#include "neon_kernels.h"

#include <cstdint>
#include <string>

#include <arm_neon.h>

#include <uinfer/error.h>

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;

void CheckGroups(const QMatrix8& w, const char* kernel) {
  if ((w.group != 32 && w.group != 64 && w.group != 128) || w.cols % w.group != 0) {
    throw Error(std::string(kernel) + ": group must be 32, 64 or 128 and divide cols, got group " +
                std::to_string(w.group) + " and cols " + std::to_string(w.cols));
  }
}

// Sixteen int8 weights as four f32 vectors.
inline float32x4x4_t Widen(const int8_t* q) {
  const int8x16_t bytes = vld1q_s8(q);
  const int16x8_t low = vmovl_s8(vget_low_s8(bytes));
  const int16x8_t high = vmovl_high_s8(bytes);
  return {{vcvtq_f32_s32(vmovl_s16(vget_low_s16(low))), vcvtq_f32_s32(vmovl_high_s16(low)),
           vcvtq_f32_s32(vmovl_s16(vget_low_s16(high))), vcvtq_f32_s32(vmovl_high_s16(high))}};
}

}  // namespace

// y[r] = sum_j q[r,j] * scale[r, j / group] * x[j] + bias[r]. Four accumulators
// sum one group, and the group's scale is applied when they join the row's four
// totals. The order is fixed; rows are partitioned with grain 16.
void NeonGemvQ8g(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  CheckGroups(w, "gemv_q8g");
  const int groups = w.cols / w.group;
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int8_t* q = w.q + r * w.cols;
      const float* scales = w.scale + r * groups;
      const float* xg = x;
      float32x4_t total[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                              vdupq_n_f32(0.0f)};
      for (int g = 0; g < groups; ++g) {
        float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                              vdupq_n_f32(0.0f)};
        for (int j = 0; j < w.group; j += 16) {
          const float32x4x4_t wide = Widen(q + j);
          for (int v = 0; v < 4; ++v) {
            acc[v] = vfmaq_f32(acc[v], wide.val[v], vld1q_f32(xg + j + v * 4));
          }
        }
        for (int v = 0; v < 4; ++v) {
          total[v] = vfmaq_n_f32(total[v], acc[v], scales[g]);
        }
        q += w.group;
        xg += w.group;
      }
      const float sum =
          vaddvq_f32(vaddq_f32(vaddq_f32(total[0], total[1]), vaddq_f32(total[2], total[3])));
      y[r] = (bias != nullptr) ? sum + bias[r] : sum;
    }
  });
}

// The same product for `n` tokens, through the tiled f32 GEMM.
void NeonGemmQ8g(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                 ThreadPool& pool) {
  CheckGroups(w, "gemm_q8g");
  const int groups = w.cols / w.group;
  NeonGemmWidened(
      x, bias, y, n, w.rows, w.cols,
      [&](int64_t row, int col, int count, float* out) {
        const int8_t* q = w.q + row * w.cols + col;
        const float* scales = w.scale + row * groups + col / w.group;
        for (int j = 0; j < count; j += 16) {
          const float32x4x4_t wide = Widen(q + j);
          const float scale = scales[j / w.group];
          for (int v = 0; v < 4; ++v) {
            vst1q_f32(out + j + v * 4, vmulq_n_f32(wide.val[v], scale));
          }
        }
      },
      pool);
}

}  // namespace uinfer
