#pragma once

#include <cstdint>

#include <uinfer/kernels.h>

namespace uinfer {

// Entry points for the weight and activation formats other than f32. The
// contract of each one is the comment on the matching KernelTable entry.
// avx2_kernels.cpp fills the table; nothing outside src/kernels/avx2 includes
// this header.

void Avx2QuantizeActQ8(const float* x, int n, int8_t* q, float* scale);
void Avx2RmsNormQuantQ8(const float* x, const float* w, float eps, int n, int8_t* q, float* scale);

}  // namespace uinfer
