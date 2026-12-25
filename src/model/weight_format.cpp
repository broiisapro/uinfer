#include "weight_format.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include <nlohmann/json.hpp>

#include <uinfer/config.h>
#include <uinfer/error.h>
#include <uinfer/format.h>
#include <uinfer/safetensors.h>

#include "../io/config_json.h"
#include "weight_matrix.h"

namespace uinfer::detail {
namespace {

using Quant = LoadOptions::Quant;

bool HasKernels(const KernelTable& table, Quant quant) {
  switch (quant) {
    case Quant::F32:
      return table.gemv_f32 != nullptr && table.gemm_f32 != nullptr;
    case Quant::Int8:
      return table.gemv_q8 != nullptr && table.gemm_q8 != nullptr;
    case Quant::Int8Dot:
      return table.quantize_act_q8 != nullptr && table.gemv_q8_dot != nullptr &&
             table.gemm_q8_dot != nullptr;
    case Quant::Int8G32:
    case Quant::Int8G64:
    case Quant::Int8G128:
      return table.gemv_q8g != nullptr && table.gemm_q8g != nullptr;
    case Quant::Bf16:
      return table.gemv_bf16 != nullptr && table.gemm_bf16 != nullptr;
    case Quant::Int4:  // Its embedding may need more; see EmbeddingQuant().
      return table.gemv_q4 != nullptr && table.gemm_q4 != nullptr;
    case Quant::Int4Rtn:  // With an int8 embedding.
      return HasKernels(table, Quant::Int4) && HasKernels(table, Quant::Int8);
  }
  return false;
}

}  // namespace

const std::vector<Quant>& AllQuants() {
  static const std::vector<Quant> quants = {Quant::F32,     Quant::Int8,    Quant::Int8Dot,
                                            Quant::Int8G32, Quant::Int8G64, Quant::Int8G128,
                                            Quant::Bf16,    Quant::Int4,    Quant::Int4Rtn};
  return quants;
}

bool SupportsQuant(const KernelTable& table, Quant quant) { return HasKernels(table, quant); }

void RequireQuant(const KernelTable& table, Quant quant) {
  if (SupportsQuant(table, quant)) {
    return;
  }
  std::string supported;
  for (const Quant candidate : AllQuants()) {
    if (SupportsQuant(table, candidate)) {
      supported += supported.empty() ? "" : ", ";
      supported += quant_name(candidate);
    }
  }
  throw Error(std::string("Qwen2Model: ") + quant_name(quant) +
              " weights are not supported on backend " + table.name +
              " in this build; it supports " + supported);
}

bool SameStorage(Quant a, Quant b) {
  const auto storage = [](Quant quant) { return quant == Quant::Int8Dot ? Quant::Int8 : quant; };
  return storage(a) == storage(b);
}

void RequireTiedEmbeddings(const ModelConfig& config) {
  if (!config.tied_embeddings) {
    throw Error(
        "Qwen2Model: models with a separate output matrix (tie_word_embeddings false in "
        "config.json) are not supported");
  }
}

bool IsUinferFile(const std::filesystem::path& path) {
  std::error_code ignored;
  if (!std::filesystem::is_regular_file(path, ignored)) {
    return false;
  }
  std::ifstream input(path, std::ios::binary);
  char magic[sizeof(kUinferMagic)] = {};
  return input.read(magic, sizeof(magic)) && std::memcmp(magic, kUinferMagic, sizeof(magic)) == 0;
}

Quant ReadUinferQuant(const std::filesystem::path& file) {
  const auto fail = [&file](const std::string& what) -> Error {
    return Error("'" + file.string() + "': " + what);
  };
  std::ifstream input(file, std::ios::binary);
  unsigned char prefix[12] = {};
  if (!input.read(reinterpret_cast<char*>(prefix), sizeof(prefix))) {
    throw fail("the .uinfer header is cut off");
  }
  const auto little_endian = [&prefix](size_t at) {
    return static_cast<uint32_t>(prefix[at]) | static_cast<uint32_t>(prefix[at + 1]) << 8 |
           static_cast<uint32_t>(prefix[at + 2]) << 16 |
           static_cast<uint32_t>(prefix[at + 3]) << 24;
  };
  const uint32_t version = little_endian(4);
  if (version != kUinferVersion) {
    throw fail("unsupported .uinfer version " + std::to_string(version) + " (expected " +
               std::to_string(kUinferVersion) + ")");
  }
  // Compare with the file size before allocating: a damaged length can be 4 GB.
  const uint32_t length = little_endian(8);
  if (length > std::filesystem::file_size(file) - sizeof(prefix)) {
    throw fail("the .uinfer header is cut off");
  }
  std::string text(length, '\0');
  if (!input.read(text.data(), static_cast<std::streamsize>(length))) {
    throw fail("the .uinfer header is cut off");
  }
  const nlohmann::json header = nlohmann::json::parse(text, nullptr, false);
  if (!header.is_object() || !header.contains("quant") || !header["quant"].is_string()) {
    throw fail("the .uinfer header is not a JSON object with a \"quant\" name");
  }
  const std::string name = header["quant"].get<std::string>();
  const std::optional<Quant> quant = parse_quant(name);
  if (!quant.has_value()) {
    throw fail("unknown weight format \"" + name + "\" in the .uinfer header");
  }
  return *quant;
}

void RequireSource(const std::filesystem::path& model, Quant quant,
                   const std::string& tensor_prefix) {
  if (IsUinferFile(model)) {
    if (!tensor_prefix.empty()) {
      throw Error("'" + model.string() +
                  "': a tensor prefix works only with a folder of safetensors weights");
    }
    const Quant stored = ReadUinferQuant(model);
    if (!SameStorage(stored, quant)) {
      throw Error("'" + model.string() + "' holds " + quant_name(stored) +
                  " weights and cannot be loaded as " + quant_name(quant));
    }
    return;
  }
  std::error_code ignored;
  if (!std::filesystem::exists(model, ignored)) {
    throw Error("'" + model.string() + "' does not exist");
  }
  if (std::filesystem::is_regular_file(model, ignored)) {
    throw Error("'" + model.string() + "' is neither a model folder nor a .uinfer file");
  }
  if (quant == Quant::Int4) {
    throw Error(
        "int4 weights load only from a .uinfer file: their codes are chosen with calibration "
        "data (GPTQ) and cannot be computed from the safetensors weights alone. Make the file "
        "with uinfer-gptq, or use int4-rtn, which rounds the weights while loading");
  }
}

namespace {

// The architecture of the decoder that a tensor prefix picks out of a larger
// checkpoint.
ModelConfig ReadDecoderConfig(const std::filesystem::path& file) {
  std::ifstream input(file);
  if (!input) {
    throw Error("cannot open '" + file.string() + "'");
  }
  const nlohmann::json document = nlohmann::json::parse(input, nullptr, false);
  if (document.is_object() && document.contains("decoder_config") &&
      document["decoder_config"].is_object()) {
    return ParseModelConfig(document["decoder_config"], file.string() + ": decoder_config");
  }
  return ModelConfig::from_json(file);
}

}  // namespace

Weights LoadWeights(const std::filesystem::path& model, Quant quant,
                    const std::string& tensor_prefix) {
  RequireSource(model, quant, tensor_prefix);
  if (IsUinferFile(model)) {
    Weights weights = read_uinfer(model);
    weights.quant = quant;
    return weights;
  }
  const std::filesystem::path weights_file = model / "model.safetensors";
  if (!tensor_prefix.empty()) {
    return WeightsFromSafetensors(SafetensorsFile::open(weights_file),
                                  ReadDecoderConfig(model / "config.json"), quant, tensor_prefix);
  }
  const ModelConfig config = ModelConfig::from_json(model / "config.json");
  RequireTiedEmbeddings(config);
  const SafetensorsFile file = SafetensorsFile::open(weights_file);
  return WeightsFromSafetensors(file, config, quant);
}

}  // namespace uinfer::detail
