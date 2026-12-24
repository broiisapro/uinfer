// The int4 and bf16 functions are declared before they are written. Until then
// each one must say so, instead of returning an empty matrix.

#include <uinfer/quant.h>

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include <uinfer/error.h>

namespace {

template <typename Function>
void ExpectNotImplemented(const Function& function, const std::string& name) {
  try {
    function();
    FAIL() << "expected uinfer::Error from " << name;
  } catch (const uinfer::Error& error) {
    EXPECT_EQ(std::string(error.what()), "not implemented: uinfer::" + name);
  }
}

}  // namespace

TEST(WeightFormatStubs, SayTheyAreNotImplemented) {
  const std::vector<float> w(32, 1.0f);
  std::vector<float> out(32);
  ExpectNotImplemented([&] { uinfer::quantize_rows_q4_rtn(w.data(), 1, 32, 32); },
                       "quantize_rows_q4_rtn");
  ExpectNotImplemented([&] { uinfer::dequantize_row_q4(uinfer::QMatrix4{}, 0, out.data()); },
                       "dequantize_row_q4");
  ExpectNotImplemented([&] { uinfer::to_bf16_matrix(w.data(), 1, 32); }, "to_bf16_matrix");
}

TEST(WeightFormatStubs, ViewsPointAtTheirMatrix) {
  uinfer::Q4Matrix int4;
  int4.q = {0x88, 0x88};
  int4.scale_f16 = {0};
  int4.rows = 1;
  int4.cols = 4;
  int4.group = 32;
  EXPECT_EQ(int4.view().q, int4.q.data());
  EXPECT_EQ(int4.view().scale_f16, int4.scale_f16.data());
  EXPECT_EQ(int4.view().rows, 1);
  EXPECT_EQ(int4.view().cols, 4);
  EXPECT_EQ(int4.view().group, 32);

  uinfer::BF16Matrix bf16;
  bf16.w = {0x3F80, 0x0000};
  bf16.rows = 2;
  bf16.cols = 1;
  EXPECT_EQ(bf16.view().w, bf16.w.data());
  EXPECT_EQ(bf16.view().rows, 2);
  EXPECT_EQ(bf16.view().cols, 1);
}
