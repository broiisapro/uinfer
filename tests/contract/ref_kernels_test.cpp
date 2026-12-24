#include <uinfer/kernels.h>

#include <gtest/gtest.h>

#include <uinfer/threadpool.h>

TEST(Contract, RefKernelsTableComplete) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  EXPECT_STREQ(ref->name, "ref");
  EXPECT_NE(ref->gemv_f32, nullptr);
  EXPECT_NE(ref->gemm_f32, nullptr);
  EXPECT_NE(ref->gemv_q8, nullptr);
  EXPECT_NE(ref->gemm_q8, nullptr);
  EXPECT_NE(ref->rmsnorm, nullptr);
  EXPECT_NE(ref->rope, nullptr);
  EXPECT_NE(ref->softmax, nullptr);
  EXPECT_NE(ref->silu_mul, nullptr);
  EXPECT_NE(ref->dot, nullptr);
  EXPECT_NE(ref->axpy, nullptr);
  EXPECT_NE(ref->quantize_act_q8, nullptr);
  EXPECT_NE(ref->gemv_q8_dot, nullptr);
  EXPECT_NE(ref->gemm_q8_dot, nullptr);
  EXPECT_NE(ref->gemv_q8g, nullptr);
  EXPECT_NE(ref->gemm_q8g, nullptr);
  EXPECT_NE(ref->gemv_bf16, nullptr);
  EXPECT_NE(ref->gemm_bf16, nullptr);
  EXPECT_NE(ref->gemv_q4, nullptr);
  EXPECT_NE(ref->gemm_q4, nullptr);
  EXPECT_NE(ref->rmsnorm_quant_q8, nullptr);

  // Hand-computed 3x2 GEMV: W = [[1, 2], [3, 4], [5, 6]], x = [7, 8],
  // bias = [1, 0, -1]; y = [1*7 + 2*8 + 1, 3*7 + 4*8 + 0, 5*7 + 6*8 - 1]
  // = [24, 53, 82].
  uinfer::ThreadPool pool(1);
  const float w[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const float x[] = {7.0f, 8.0f};
  const float bias[] = {1.0f, 0.0f, -1.0f};
  float y[3] = {0.0f, 0.0f, 0.0f};
  ref->gemv_f32(w, x, bias, y, 3, 2, pool);
  EXPECT_FLOAT_EQ(y[0], 24.0f);
  EXPECT_FLOAT_EQ(y[1], 53.0f);
  EXPECT_FLOAT_EQ(y[2], 82.0f);
}
