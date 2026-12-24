#include <cstdint>

#include <immintrin.h>

#include "avx2_grouped.h"
#include "avx2_quant.h"

namespace uinfer {
namespace {

struct RowQ8G {
  const int8_t* q;
  const float* scale;

  __m256 Codes8(int j) const {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + j));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
  }
  float Scale(int g) const { return scale[g]; }
};

auto RowsOf(const QMatrix8& w) {
  return [&w, groups = w.cols / w.group](int64_t r) {
    return RowQ8G{w.q + r * w.cols, w.scale + r * groups};
  };
}

}  // namespace

void Avx2GemvQ8G(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  avx2::CheckGroup("gemv_q8g", w.cols, w.group);
  avx2::GroupedGemv(RowsOf(w), w.rows, w.cols, w.group, x, bias, y, pool);
}

void Avx2GemmQ8G(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                 ThreadPool& pool) {
  avx2::CheckGroup("gemm_q8g", w.cols, w.group);
  avx2::GroupedGemm(RowsOf(w), w.rows, w.cols, w.group, x, bias, y, n, pool);
}

}  // namespace uinfer
