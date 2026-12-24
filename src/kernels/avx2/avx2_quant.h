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

void Avx2GemvQ8Dot(const QMatrix8& w, const int8_t* xq, float x_scale, const float* bias, float* y,
                   ThreadPool& pool);
void Avx2GemmQ8Dot(const int8_t* xq, const float* x_scales, const QMatrix8& w, const float* bias,
                   float* y, int n, ThreadPool& pool);

void Avx2GemvQ8G(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool);
void Avx2GemmQ8G(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                 ThreadPool& pool);

void Avx2GemvBF16(const QMatrixBF16& w, const float* x, const float* bias, float* y,
                  ThreadPool& pool);
void Avx2GemmBF16(const float* x, const QMatrixBF16& w, const float* bias, float* y, int n,
                  ThreadPool& pool);

void Avx2GemvQ4(const QMatrix4& w, const float* x, const float* bias, float* y, ThreadPool& pool);
void Avx2GemmQ4(const float* x, const QMatrix4& w, const float* bias, float* y, int n,
                ThreadPool& pool);

}  // namespace uinfer
