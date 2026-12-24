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

namespace uinfer::detail {
namespace {

using Quant = LoadOptions::Quant;

// Formats the forward pass and the loader handle so far.
bool ModelRuns(Quant quant) { return quant == Quant::F32 || quant == Quant::Int8; }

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
    case Quant::Int4:
    case Quant::Int4Rtn:
      return table.gemv_q4 != nullptr && table.gemm_q4 != nullptr;
  }
  return false;
}

// Int8 and Int8Dot differ only in the kernels, not in how weights are stored.
bool SameStorage(Quant a, Quant b) {
  const auto storage = [](Quant quant) { return quant == Quant::Int8Dot ? Quant::Int8 : quant; };
  return storage(a) == storage(b);
}

}  // namespace

const std::vector<Quant>& AllQuants() {
  static const std::vector<Quant> quants = {Quant::F32,     Quant::Int8,    Quant::Int8Dot,
                                            Quant::Int8G32, Quant::Int8G64, Quant::Int8G128,
                                            Quant::Bf16,    Quant::Int4,    Quant::Int4Rtn};
  return quants;
}

bool SupportsQuant(const KernelTable& table, Quant quant) {
  return ModelRuns(quant) && HasKernels(table, quant);
}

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

void RequireSource(const std::filesystem::path& model, Quant quant) {
  if (IsUinferFile(model)) {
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

Weights LoadWeights(const std::filesystem::path& model, Quant quant) {
  RequireSource(model, quant);
  if (IsUinferFile(model)) {
    Weights weights = read_uinfer(model);
    weights.quant = quant;
    return weights;
  }
  if (!ModelRuns(quant) && quant != Quant::Int8Dot) {
    throw Error(std::string("converting safetensors weights to ") + quant_name(quant) +
                " is not supported in this build");
  }
  const ModelConfig config = ModelConfig::from_json(model / "config.json");
  RequireTiedEmbeddings(config);
  const SafetensorsFile file = SafetensorsFile::open(model / "model.safetensors");
  Weights weights = Weights::from_safetensors(file, config, quant != Quant::F32);
  weights.quant = quant;
  return weights;
}

}  // namespace uinfer::detail
