#include <uinfer/paged_kv.h>

#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

using uinfer::ModelConfig;
using uinfer::PagedKVPool;

static_assert(std::is_constructible_v<PagedKVPool, const ModelConfig&, int>);
static_assert(std::is_constructible_v<PagedKVPool, const ModelConfig&, int, int>);
static_assert(!std::is_copy_constructible_v<PagedKVPool>);
static_assert(std::is_same_v<decltype(&PagedKVPool::alloc_block), int (PagedKVPool::*)()>);
static_assert(std::is_same_v<decltype(&PagedKVPool::free_block), void (PagedKVPool::*)(int)>);
static_assert(std::is_same_v<decltype(&PagedKVPool::free_blocks), int (PagedKVPool::*)() const>);
static_assert(std::is_same_v<decltype(&PagedKVPool::total_blocks), int (PagedKVPool::*)() const>);
static_assert(std::is_same_v<decltype(&PagedKVPool::block_tokens), int (PagedKVPool::*)() const>);
static_assert(
    std::is_same_v<decltype(&PagedKVPool::k), float* (PagedKVPool::*)(int, int, int, int)>);
static_assert(
    std::is_same_v<decltype(&PagedKVPool::v), float* (PagedKVPool::*)(int, int, int, int)>);
static_assert(
    std::is_same_v<decltype(&PagedKVPool::config), const ModelConfig& (PagedKVPool::*)() const>);

TEST(Contract, BlockTableStartsEmpty) {
  const uinfer::BlockTable table;
  EXPECT_TRUE(table.blocks.empty());
  EXPECT_EQ(table.size, 0);
}
