#include "../../src/model/weight_format.h"

#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/kernels.h>
#include <uinfer/model.h>

#include "fixture.h"

namespace {

using Quant = uinfer::LoadOptions::Quant;

template <class F>
std::string ErrorOf(F&& call) {
  try {
    call();
  } catch (const uinfer::Error& error) {
    return error.what();
  }
  return {};
}

}  // namespace

TEST(WeightFormat, ListsEveryNameOnce) {
  const std::vector<Quant>& quants = uinfer::detail::AllQuants();
  EXPECT_EQ(quants.size(), 9u);
  for (size_t i = 0; i < quants.size(); ++i) {
    EXPECT_EQ(static_cast<size_t>(quants[i]), i);
    EXPECT_EQ(uinfer::parse_quant(uinfer::quant_name(quants[i])), quants[i]);
  }
}

TEST(WeightFormat, SupportFollowsTheKernelSlots) {
  uinfer::KernelTable table = *uinfer::kernels_for(uinfer::Backend::Ref);
  EXPECT_TRUE(uinfer::detail::SupportsQuant(table, Quant::F32));
  EXPECT_TRUE(uinfer::detail::SupportsQuant(table, Quant::Int8));
  table.gemm_q8 = nullptr;
  EXPECT_FALSE(uinfer::detail::SupportsQuant(table, Quant::Int8));
  const std::string message = ErrorOf([&] { uinfer::detail::RequireQuant(table, Quant::Int8); });
  EXPECT_NE(message.find("int8"), std::string::npos) << message;
  EXPECT_NE(message.find("ref"), std::string::npos) << message;
}

TEST(WeightFormat, LoadedWeightsNameTheirFormat) {
  const std::filesystem::path dir = uinfer::test::TinyFixturePath("");
  EXPECT_EQ(uinfer::detail::LoadWeights(dir, Quant::F32).quant, Quant::F32);
  const uinfer::Weights int8 = uinfer::detail::LoadWeights(dir, Quant::Int8);
  EXPECT_EQ(int8.quant, Quant::Int8);
  EXPECT_TRUE(int8.is_q8);
  uinfer::Weights converted = uinfer::test::LoadTinyFixture().weights;
  EXPECT_EQ(converted.quant, Quant::F32);
  converted.quantize_q8();
  EXPECT_EQ(converted.quant, Quant::Int8);
}

TEST(WeightFormat, Int4FromAModelFolderExplainsItself) {
  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.quant = Quant::Int4;
  const std::string message =
      ErrorOf([&] { uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options); });
  EXPECT_NE(message.find("GPTQ"), std::string::npos) << message;
  EXPECT_NE(message.find("int4-rtn"), std::string::npos) << message;
}
