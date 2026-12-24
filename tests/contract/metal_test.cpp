#include <uinfer/metal.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include <uinfer/error.h>

using uinfer::MetalForward;

static_assert(std::is_same_v<decltype(&MetalForward::create),
                             std::unique_ptr<MetalForward> (*)(const uinfer::Weights&, int)>);
static_assert(
    std::is_same_v<decltype(&MetalForward::forward),
                   void (MetalForward::*)(std::span<const int32_t>, int, std::span<float>, bool)>);
static_assert(std::is_same_v<decltype(&MetalForward::truncate), void (MetalForward::*)(int)>);
static_assert(std::is_same_v<decltype(&MetalForward::size), int (MetalForward::*)() const>);
static_assert(!std::is_copy_constructible_v<MetalForward>);

#if !UINFER_HAVE_METAL
TEST(Contract, MetalIsUnavailableInThisBuild) {
  EXPECT_FALSE(uinfer::metal_available());

  const uinfer::Weights weights;
  try {
    MetalForward::create(weights, 16);
    FAIL() << "create() must throw without the Metal backend";
  } catch (const uinfer::Error& error) {
    EXPECT_EQ(std::string(error.what()).rfind("metal backend unavailable: ", 0), 0u)
        << error.what();
  }

  float value = 1.0f;
  EXPECT_THROW(uinfer::metal_gemv_f32(&value, &value, nullptr, &value, 1, 1), uinfer::Error);
  EXPECT_THROW(uinfer::metal_gemv_q8({}, &value, nullptr, &value), uinfer::Error);
  EXPECT_THROW(uinfer::metal_rmsnorm(&value, &value, &value, 1, 1e-6f), uinfer::Error);
  EXPECT_THROW(uinfer::metal_rope(&value, 1, 2, &value, &value), uinfer::Error);
  EXPECT_THROW(uinfer::metal_silu_mul(&value, &value, &value, 1), uinfer::Error);
  EXPECT_THROW(uinfer::metal_attention(&value, &value, &value, 1, 1, 1, 1, &value), uinfer::Error);
}
#endif
