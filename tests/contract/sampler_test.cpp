#include <uinfer/sampler.h>

#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

static_assert(std::is_same_v<decltype(std::declval<uinfer::Sampler&>().sample(
                                 std::declval<std::span<const float>>())),
                             int32_t>);

TEST(Contract, Sampler) {
  const uinfer::SamplerConfig defaults;
  EXPECT_EQ(defaults.temperature, 0.0f);
  EXPECT_EQ(defaults.top_p, 1.0f);
  EXPECT_EQ(defaults.seed, 0u);

  // Constructing a sampler is supported (it stores its config and Rng);
  // sampling lands with the runtime workstream and is covered by
  // Contract.StubsThrowNotImplemented until then.
  uinfer::Sampler sampler(uinfer::SamplerConfig{.temperature = 0.5f, .top_p = 0.9f, .seed = 5});
  (void)sampler;
}
