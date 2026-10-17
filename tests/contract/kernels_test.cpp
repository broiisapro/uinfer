#include <uinfer/kernels.h>

#include <optional>
#include <string_view>

#include <gtest/gtest.h>

#include <uinfer/tensor.h>
#include <uinfer/threadpool.h>

TEST(Contract, Kernels) {
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Ref), "ref");
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Neon), "neon");
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Accelerate), "accelerate");
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Avx2), "avx2");
  EXPECT_STREQ(uinfer::backend_name(uinfer::Backend::Auto), "auto");

  EXPECT_EQ(uinfer::parse_backend("ref"), std::optional<uinfer::Backend>(uinfer::Backend::Ref));
  EXPECT_EQ(uinfer::parse_backend("neon"), std::optional<uinfer::Backend>(uinfer::Backend::Neon));
  EXPECT_EQ(uinfer::parse_backend("accelerate"),
            std::optional<uinfer::Backend>(uinfer::Backend::Accelerate));
  EXPECT_EQ(uinfer::parse_backend("avx2"), std::optional<uinfer::Backend>(uinfer::Backend::Avx2));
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
  const uinfer::KernelTable* selected = uinfer::kernels_for(resolved);
  ASSERT_NE(selected, nullptr);
  EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Auto), selected);
  EXPECT_STREQ(selected->name, uinfer::backend_name(resolved));
}
