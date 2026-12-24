#include <uinfer/speculative.h>

#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

static_assert(std::is_same_v<
              decltype(&uinfer::speculative_generate),
              std::vector<int32_t> (*)(uinfer::Qwen2Model&, uinfer::Qwen2Model&,
                                       std::span<const int32_t>, int, const uinfer::SamplerConfig&,
                                       const uinfer::SpecOptions&, uinfer::SpecStats*)>);

TEST(Contract, SpeculativeDefaults) {
  const uinfer::SpecOptions options;
  EXPECT_EQ(options.k, 4);
  EXPECT_TRUE(options.stop_ids.empty());
  EXPECT_FALSE(options.on_token);

  const uinfer::SpecStats stats;
  EXPECT_EQ(stats.proposed, 0);
  EXPECT_EQ(stats.accepted, 0);
  EXPECT_EQ(stats.target_steps, 0);
}
