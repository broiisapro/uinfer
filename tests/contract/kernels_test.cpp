#include <uinfer/kernels.h>

#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>

#include <gtest/gtest.h>

#include <uinfer/tensor.h>
#include <uinfer/threadpool.h>

namespace {

using uinfer::KernelTable;
using uinfer::QMatrix4;
using uinfer::QMatrix8;
using uinfer::QMatrixBF16;
using uinfer::ThreadPool;

// The signatures other code is written against.
static_assert(std::is_same_v<decltype(KernelTable::quantize_act_q8),
                             void (*)(const float*, int, int8_t*, float*)>);
static_assert(std::is_same_v<decltype(KernelTable::gemv_q8_dot),
                             void (*)(const QMatrix8&, const int8_t*, float, const float*, float*,
                                      ThreadPool&)>);
static_assert(std::is_same_v<decltype(KernelTable::gemm_q8_dot),
                             void (*)(const int8_t*, const float*, const QMatrix8&, const float*,
                                      float*, int, ThreadPool&)>);
static_assert(
    std::is_same_v<decltype(KernelTable::gemv_q8g),
                   void (*)(const QMatrix8&, const float*, const float*, float*, ThreadPool&)>);
static_assert(std::is_same_v<decltype(KernelTable::gemm_q8g),
                             void (*)(const float*, const QMatrix8&, const float*, float*, int,
                                      ThreadPool&)>);
static_assert(
    std::is_same_v<decltype(KernelTable::gemv_bf16),
                   void (*)(const QMatrixBF16&, const float*, const float*, float*, ThreadPool&)>);
static_assert(std::is_same_v<decltype(KernelTable::gemm_bf16),
                             void (*)(const float*, const QMatrixBF16&, const float*, float*, int,
                                      ThreadPool&)>);
static_assert(
    std::is_same_v<decltype(KernelTable::gemv_q4),
                   void (*)(const QMatrix4&, const float*, const float*, float*, ThreadPool&)>);
static_assert(std::is_same_v<decltype(KernelTable::gemm_q4),
                             void (*)(const float*, const QMatrix4&, const float*, float*, int,
                                      ThreadPool&)>);
static_assert(std::is_same_v<decltype(KernelTable::rmsnorm_quant_q8),
                             void (*)(const float*, const float*, float, int, int8_t*, float*)>);

void ExpectNewEntriesNull(const KernelTable& table) {
  EXPECT_EQ(table.quantize_act_q8, nullptr);
  EXPECT_EQ(table.gemv_q8_dot, nullptr);
  EXPECT_EQ(table.gemm_q8_dot, nullptr);
  EXPECT_EQ(table.gemv_q8g, nullptr);
  EXPECT_EQ(table.gemm_q8g, nullptr);
  EXPECT_EQ(table.gemv_bf16, nullptr);
  EXPECT_EQ(table.gemm_bf16, nullptr);
  EXPECT_EQ(table.gemv_q4, nullptr);
  EXPECT_EQ(table.gemm_q4, nullptr);
  EXPECT_EQ(table.rmsnorm_quant_q8, nullptr);
}

}  // namespace

TEST(Contract, Kernels) {
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Ref), "ref");
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Neon), "neon");
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Accelerate), "accelerate");
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Avx2), "avx2");
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Sme), "sme");
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Metal), "metal");
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Auto), "auto");

  EXPECT_EQ(uinfer::parse_backend("ref"), std::optional<uinfer::Backend>(uinfer::Backend::Ref));
  EXPECT_EQ(uinfer::parse_backend("neon"), std::optional<uinfer::Backend>(uinfer::Backend::Neon));
  EXPECT_EQ(uinfer::parse_backend("accelerate"),
            std::optional<uinfer::Backend>(uinfer::Backend::Accelerate));
  EXPECT_EQ(uinfer::parse_backend("avx2"), std::optional<uinfer::Backend>(uinfer::Backend::Avx2));
  EXPECT_EQ(uinfer::parse_backend("sme"), std::optional<uinfer::Backend>(uinfer::Backend::Sme));
  EXPECT_EQ(uinfer::parse_backend("metal"), std::optional<uinfer::Backend>(uinfer::Backend::Metal));
  EXPECT_EQ(uinfer::parse_backend("auto"), std::optional<uinfer::Backend>(uinfer::Backend::Auto));
  EXPECT_EQ(uinfer::parse_backend("REF"), std::nullopt);
  EXPECT_EQ(uinfer::parse_backend(""), std::nullopt);
  EXPECT_EQ(uinfer::parse_backend("neon "), std::nullopt);

  // Ref is always usable.
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  EXPECT_STREQ(ref->name, "ref");

  // Auto always resolves to a backend that is actually available, and
  // kernels_for(Auto) is kernels_for(that backend).
  const uinfer::Backend resolved = uinfer::resolve_auto();
  EXPECT_NE(resolved, uinfer::Backend::Auto);
  EXPECT_NE(resolved, uinfer::Backend::Sme);
  EXPECT_NE(resolved, uinfer::Backend::Metal);
  const uinfer::KernelTable* selected = uinfer::kernels_for(resolved);
  ASSERT_NE(selected, nullptr);
  EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Auto), selected);
  EXPECT_STREQ(selected->name, uinfer::backend_name(resolved));
}

// A table that says nothing about an optional entry leaves it null, so a caller
// can always tell a missing kernel from a present one.
TEST(Contract, OptionalKernelEntriesDefaultToNull) {
  const KernelTable table{};
  ExpectNewEntriesNull(table);
}

// No backend implements the optional entries yet, and each table is still
// complete for f32.
TEST(Contract, OptionalKernelEntriesAreNullOnEveryBackend) {
  for (const uinfer::Backend backend :
       {uinfer::Backend::Ref, uinfer::Backend::Neon, uinfer::Backend::Accelerate,
        uinfer::Backend::Avx2, uinfer::Backend::Sme}) {
    SCOPED_TRACE(uinfer::backend_name(backend));
    const KernelTable* table = uinfer::kernels_for(backend);
    if (table != nullptr) {
      EXPECT_NE(table->gemv_f32, nullptr);
      ExpectNewEntriesNull(*table);
    }
  }
}

TEST(Contract, MetalHasNoKernelTable) {
  EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Metal), nullptr);
}
