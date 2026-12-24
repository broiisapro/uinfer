#include <uinfer/scheduler.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/paged_kv.h>

#include "../../src/runtime/generate_internal.h"
#include "../model/fixture.h"

namespace {

// Allocations of this thread that still succeed; negative when all of them do.
thread_local int64_t g_allocations_left = -1;

void* Allocate(std::size_t size) {
  if (g_allocations_left == 0) {
    g_allocations_left = -1;  // Only this one fails.
    throw std::bad_alloc();
  }
  if (g_allocations_left > 0) {
    --g_allocations_left;
  }
  void* pointer = std::malloc(size == 0 ? 1 : size);
  if (pointer == nullptr) {
    throw std::bad_alloc();
  }
  return pointer;
}

}  // namespace

void* operator new(std::size_t size) { return Allocate(size); }
void* operator new[](std::size_t size) { return Allocate(size); }
// The default ones need not call the two above, and what they return comes back
// to the operator delete below.
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  try {
    return Allocate(size);
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, const std::nothrow_t& tag) noexcept {
  return ::operator new(size, tag);
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

using uinfer::GenRequest;

GenRequest Request(std::vector<int32_t> prompt, int max_new_tokens, float temperature) {
  GenRequest request;
  request.prompt = std::move(prompt);
  request.max_new_tokens = max_new_tokens;
  request.sampler = {.temperature = temperature, .top_p = 0.9f, .seed = 7};
  return request;
}

// Each allocation of submit() and step() fails once, in turn. After trying the
// call again, every request must have the tokens it gets on its own.
TEST(Scheduler, SurvivesEveryFailedAllocation) {
  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.threads = 1;
  const std::unique_ptr<uinfer::Qwen2Model> model =
      uinfer::Qwen2Model::from_weights(uinfer::test::LoadTinyFixture().weights, options);
  const std::vector<GenRequest> requests = {Request({3, 1, 4}, 2, 0.0f),
                                            Request({2, 7, 1, 8}, 9, 0.9f),
                                            Request({9, 9}, 7, 0.0f), Request({1, 2, 3}, 5, 0.9f)};
  std::vector<std::vector<int32_t>> expected;
  for (const GenRequest& request : requests) {
    uinfer::KVCache cache(model->config(), 32);
    uinfer::GenerateOptions generate;
    generate.max_new_tokens = request.max_new_tokens;
    generate.sampler = request.sampler;
    expected.push_back(uinfer::Generate(*model, cache, request.prompt, generate).ids);
  }

  int failures = 0;
  for (int64_t fail_at = 0;; ++fail_at) {
    ASSERT_LT(fail_at, 100'000);
    uinfer::PagedKVPool pool(model->config(), 16, 4);
    uinfer::Scheduler scheduler(*model, pool, 3);
    std::map<uint64_t, std::vector<int32_t>> streamed;
    scheduler.on_token([&](uint64_t id, int32_t token) {
      // The callback's own memory is not what is tested here.
      const int64_t left = std::exchange(g_allocations_left, -1);
      streamed[id].push_back(token);
      g_allocations_left = left;
    });

    bool failed = false;
    const auto retry = [&](const auto& call) {
      try {
        call();
      } catch (const std::bad_alloc&) {
        EXPECT_FALSE(failed);
        failed = true;
        call();
      }
    };
    std::vector<uint64_t> ids;
    ids.reserve(requests.size());
    g_allocations_left = fail_at;
    for (size_t i = 0; i < requests.size(); ++i) {
      if (i == 2) {
        retry([&] { scheduler.step(); });  // The last two join later.
      }
      retry([&] { ids.push_back(scheduler.submit(requests[i]).value()); });
    }
    for (int step = 0; step < 40 && !scheduler.idle(); ++step) {
      retry([&] { scheduler.step(); });
    }
    g_allocations_left = -1;

    ASSERT_TRUE(scheduler.idle()) << fail_at;
    for (size_t i = 0; i < ids.size(); ++i) {
      ASSERT_TRUE(scheduler.finished(ids[i])) << fail_at;
      ASSERT_EQ(scheduler.take_output(ids[i]), expected[i]) << fail_at;
      ASSERT_EQ(streamed[ids[i]], expected[i]) << fail_at;
    }
    ASSERT_EQ(pool.free_blocks(), pool.total_blocks()) << fail_at;
    if (!failed) {
      break;  // Past the last allocation.
    }
    ++failures;
  }
  EXPECT_GT(failures, 40);
}

}  // namespace
