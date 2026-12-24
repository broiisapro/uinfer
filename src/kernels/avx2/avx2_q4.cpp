#include <uinfer/tensor.h>

#include <cstdint>
#include <cstring>

#include <immintrin.h>

#include "avx2_grouped.h"
#include "avx2_quant.h"

namespace uinfer {
namespace {

struct RowQ4 {
  const uint8_t* q;
  const uint16_t* scale;

  // Eight columns are four bytes. Read as one little-endian 32-bit word, the
  // stored half of column j + k is bits 4k to 4k + 3, because the low half of a
  // byte is the even column. So every element gets a copy of the word, shifts
  // its own half down and masks it; subtracting 8 gives the code.
  __m256 Codes8(int j) const {
    int32_t word;
    std::memcpy(&word, q + (j >> 1), sizeof(word));
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i halves =
        _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(word), shifts), _mm256_set1_epi32(15));
    return _mm256_cvtepi32_ps(_mm256_sub_epi32(halves, _mm256_set1_epi32(8)));
  }
  // Integer code, one call per group: this backend is built without F16C.
  float Scale(int g) const { return f16_to_f32(scale[g]); }
};

auto RowsOf(const QMatrix4& w) {
  return [&w, bytes = w.cols / 2, groups = w.cols / w.group](int64_t r) {
    return RowQ4{w.q + r * bytes, w.scale_f16 + r * groups};
  };
}

}  // namespace

void Avx2GemvQ4(const QMatrix4& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  avx2::CheckGroup("gemv_q4", w.cols, w.group);
  avx2::GroupedGemv(RowsOf(w), w.rows, w.cols, w.group, x, bias, y, pool);
}

void Avx2GemmQ4(const float* x, const QMatrix4& w, const float* bias, float* y, int n,
                ThreadPool& pool) {
  avx2::CheckGroup("gemm_q4", w.cols, w.group);
  avx2::GroupedGemm(RowsOf(w), w.rows, w.cols, w.group, x, bias, y, n, pool);
}

}  // namespace uinfer
