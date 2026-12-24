#include "../../src/model/weight_format.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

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

// The one matrix in Weights serves the token lookup and the output, so a model
// with two different ones must be refused, not run with the wrong one.
TEST(WeightFormat, SeparateOutputMatrixIsRefused) {
  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  uinfer::Weights untied = uinfer::test::LoadTinyFixture().weights;
  untied.config.tied_embeddings = false;
  const std::string message =
      ErrorOf([&] { uinfer::Qwen2Model::from_weights(std::move(untied), options); });
  EXPECT_NE(message.find("tie_word_embeddings"), std::string::npos) << message;

  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("uinfer_untied_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::ifstream source(uinfer::test::TinyFixturePath("config.json"));
  nlohmann::json config = nlohmann::json::parse(source);
  config["tie_word_embeddings"] = false;
  std::ofstream(dir / "config.json") << config.dump();
  const std::string load_message = ErrorOf([&] { uinfer::Qwen2Model::load(dir, options); });
  std::filesystem::remove_all(dir);
  EXPECT_NE(load_message.find("tie_word_embeddings"), std::string::npos) << load_message;
}
