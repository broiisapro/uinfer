#include <uinfer/kv_cache.h>
#include <uinfer/model.h>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>
#include <span>
#include <vector>

#include "fixture.h"

namespace {

std::atomic<bool> g_counting{false};
std::atomic<size_t> g_allocations{0};

void* CountedAllocate(std::size_t size) {
  if (g_counting.load(std::memory_order_relaxed)) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  }
  void* pointer = std::malloc(size == 0 ? 1 : size);
  if (pointer == nullptr) {
    throw std::bad_alloc();
  }
  return pointer;
}

}  // namespace

void* operator new(std::size_t size) { return CountedAllocate(size); }
void* operator new[](std::size_t size) { return CountedAllocate(size); }
// The library's own nothrow forms would allocate uncounted, and memory from them
// must not go to the operator delete below. std::stable_sort uses them on Linux.
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  try {
    return CountedAllocate(size);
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

TEST(Qwen2, WarmedForwardPerformsNoHeapAllocations) {
  const uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const int vocab = fixture.weights.config.vocab;
  const std::vector<int32_t>& prompt = fixture.prompts[1];

  // The formats whose groups fit the 64 columns of the fixture.
  using Quant = uinfer::LoadOptions::Quant;
  for (const Quant quant :
       {Quant::F32, Quant::Int8, Quant::Int8Dot, Quant::Int8G32, Quant::Int8G64, Quant::Bf16}) {
    uinfer::LoadOptions options;
    options.backend = uinfer::Backend::Ref;
    options.quant = quant;
    options.threads = 4;
    options.max_seq = 512;
    std::unique_ptr<uinfer::Qwen2Model> model =
        uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options);

    uinfer::KVCache cache(model->config(), 512);
    std::vector<float> logits(static_cast<size_t>(vocab));
    std::vector<int32_t> prefill(prompt.begin(), prompt.begin() + 32);
    model->forward(prefill, 0, cache, logits, false);
    model->forward(std::span<const int32_t>(prompt.data() + 32, 1), 32, cache, logits, false);

    g_allocations.store(0, std::memory_order_relaxed);
    g_counting.store(true, std::memory_order_relaxed);
    void* probe = ::operator new(64);
    ::operator delete(probe);
    probe = ::operator new(64, std::nothrow);
    ::operator delete(probe);
    g_counting.store(false, std::memory_order_relaxed);
    ASSERT_EQ(g_allocations.load(std::memory_order_relaxed), 2u);

    g_allocations.store(0, std::memory_order_relaxed);
    g_counting.store(true, std::memory_order_relaxed);
    model->forward(std::span<const int32_t>(prompt.data() + 33, 1), 33, cache, logits, false);
    g_counting.store(false, std::memory_order_relaxed);
    EXPECT_EQ(g_allocations.load(std::memory_order_relaxed), 0u) << uinfer::quant_name(quant);
  }
}

TEST(Qwen2, DecodeIsBitIdenticalAcrossThreadCounts) {
  const uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const int vocab = fixture.weights.config.vocab;

  for (const uinfer::LoadOptions::Quant quant :
       {uinfer::LoadOptions::Quant::F32, uinfer::LoadOptions::Quant::Int8}) {
    uinfer::LoadOptions options;
    options.backend = uinfer::Backend::Ref;
    options.quant = quant;
    options.max_seq = 512;
    options.threads = 1;
    std::unique_ptr<uinfer::Qwen2Model> single =
        uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options);
    options.threads = 4;
    std::unique_ptr<uinfer::Qwen2Model> parallel =
        uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options);

    const std::vector<int32_t>& prompt = fixture.prompts[1];
    uinfer::KVCache single_cache(single->config(), 512);
    uinfer::KVCache parallel_cache(parallel->config(), 512);
    std::vector<float> single_logits(static_cast<size_t>(vocab));
    std::vector<float> parallel_logits(static_cast<size_t>(vocab));

    single->forward(std::span<const int32_t>(prompt.data(), 10), 0, single_cache, single_logits,
                    false);
    parallel->forward(std::span<const int32_t>(prompt.data(), 10), 0, parallel_cache,
                      parallel_logits, false);
    const size_t bytes = static_cast<size_t>(vocab) * sizeof(float);
    ASSERT_EQ(std::memcmp(single_logits.data(), parallel_logits.data(), bytes), 0)
        << (quant == uinfer::LoadOptions::Quant::Int8 ? "int8" : "f32") << " prefill";

    for (int pos = 10; pos < 32; ++pos) {
      single->forward(std::span<const int32_t>(prompt.data() + pos, 1), pos, single_cache,
                      single_logits, false);
      parallel->forward(std::span<const int32_t>(prompt.data() + pos, 1), pos, parallel_cache,
                        parallel_logits, false);
      ASSERT_EQ(std::memcmp(single_logits.data(), parallel_logits.data(), bytes), 0)
          << (quant == uinfer::LoadOptions::Quant::Int8 ? "int8" : "f32") << " position " << pos;
    }
  }
}
