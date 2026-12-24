#include <uinfer/scheduler.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

using uinfer::GenRequest;
using uinfer::Scheduler;

static_assert(std::is_constructible_v<Scheduler, uinfer::Qwen2Model&, uinfer::PagedKVPool&, int>);
static_assert(!std::is_copy_constructible_v<Scheduler>);
static_assert(std::is_same_v<decltype(&Scheduler::submit),
                             std::optional<uint64_t> (Scheduler::*)(GenRequest)>);
static_assert(std::is_same_v<decltype(&Scheduler::step), int (Scheduler::*)()>);
static_assert(std::is_same_v<decltype(&Scheduler::idle), bool (Scheduler::*)() const>);
static_assert(std::is_same_v<decltype(&Scheduler::finished), bool (Scheduler::*)(uint64_t) const>);
static_assert(std::is_same_v<decltype(&Scheduler::take_output),
                             std::vector<int32_t> (Scheduler::*)(uint64_t)>);
static_assert(std::is_same_v<decltype(&Scheduler::cancel), void (Scheduler::*)(uint64_t)>);
static_assert(std::is_same_v<decltype(&Scheduler::on_token),
                             void (Scheduler::*)(std::function<void(uint64_t, int32_t)>)>);

TEST(Contract, GenRequestDefaults) {
  const GenRequest request;
  EXPECT_TRUE(request.prompt.empty());
  EXPECT_EQ(request.max_new_tokens, 1);
  EXPECT_EQ(request.sampler.temperature, 0.0f);
  EXPECT_EQ(request.sampler.seed, 0u);
  EXPECT_TRUE(request.stop_ids.empty());
}
