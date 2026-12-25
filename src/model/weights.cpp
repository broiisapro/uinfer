#include <uinfer/model.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/quant.h>
#include <uinfer/safetensors.h>
#include <uinfer/tensor.h>

#include "weight_matrix.h"

namespace uinfer {
namespace {

std::string ShapeText(const std::vector<int64_t>& shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      text += ", ";
    }
    text += std::to_string(shape[i]);
  }
  return text + "]";
}

std::string JoinNames(const std::set<std::string>& names) {
  std::string text;
  for (const std::string& name : names) {
    if (!text.empty()) {
      text += ", ";
    }
    text += name;
  }
  return text;
}

std::string DTypeName(DType dtype) {
  switch (dtype) {
    case DType::F32:
      return "F32";
    case DType::F16:
      return "F16";
    case DType::BF16:
      return "BF16";
    case DType::I8:
      return "I8";
  }
  return "unknown";
}

using ExpectedShapes = std::map<std::string, std::vector<int64_t>>;

void AddExpected(ExpectedShapes& expected, std::string name, std::vector<int64_t> shape) {
  expected.emplace(std::move(name), std::move(shape));
}

// The name in the file of the tensor that a plain checkpoint calls `name`.
std::string NameInFile(const std::string& name, const std::string& prefix) {
  constexpr std::string_view kStandard = "model.";
  if (prefix.empty() || name.rfind(kStandard, 0) != 0) {
    return name;
  }
  return prefix + name.substr(kStandard.size());
}

// The number of consecutive layers under `prefix`, counted from 0.
int CountLayers(const SafetensorsFile& file, const std::string& prefix) {
  std::set<std::string> names;
  for (const std::string& name : file.names()) {
    names.insert(name);
  }
  int layers = 0;
  for (;; ++layers) {
    const std::string start = prefix + "layers." + std::to_string(layers) + ".";
    const auto found = names.lower_bound(start);
    if (found == names.end() || found->rfind(start, 0) != 0) {
      return layers;
    }
  }
}

// With their names in a plain checkpoint.
ExpectedShapes ExpectedTensorShapes(const ModelConfig& config, bool has_output_layer) {
  const int64_t hidden = config.hidden;
  const int64_t intermediate = config.intermediate;
  const int64_t q_dim = static_cast<int64_t>(config.n_heads) * config.head_dim;
  const int64_t kv_dim = static_cast<int64_t>(config.n_kv_heads) * config.head_dim;

  ExpectedShapes expected;
  AddExpected(expected, "model.embed_tokens.weight", {config.vocab, hidden});
  AddExpected(expected, "model.norm.weight", {hidden});
  for (int layer = 0; layer < config.n_layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";
    AddExpected(expected, prefix + "input_layernorm.weight", {hidden});
    AddExpected(expected, prefix + "self_attn.q_proj.weight", {q_dim, hidden});
    AddExpected(expected, prefix + "self_attn.q_proj.bias", {q_dim});
    AddExpected(expected, prefix + "self_attn.k_proj.weight", {kv_dim, hidden});
    AddExpected(expected, prefix + "self_attn.k_proj.bias", {kv_dim});
    AddExpected(expected, prefix + "self_attn.v_proj.weight", {kv_dim, hidden});
    AddExpected(expected, prefix + "self_attn.v_proj.bias", {kv_dim});
    AddExpected(expected, prefix + "self_attn.o_proj.weight", {hidden, q_dim});
    AddExpected(expected, prefix + "post_attention_layernorm.weight", {hidden});
    AddExpected(expected, prefix + "mlp.gate_proj.weight", {intermediate, hidden});
    AddExpected(expected, prefix + "mlp.up_proj.weight", {intermediate, hidden});
    AddExpected(expected, prefix + "mlp.down_proj.weight", {hidden, intermediate});
  }
  if (has_output_layer && !config.tied_embeddings) {
    AddExpected(expected, "lm_head.weight", {config.vocab, hidden});
  }
  return expected;
}

void ValidateConfig(const ModelConfig& config) {
  if (config.hidden < 1 || config.intermediate < 1 || config.n_layers < 1 || config.n_heads < 1 ||
      config.n_kv_heads < 1 || config.head_dim < 1 || config.vocab < 1) {
    throw Error("Weights::from_safetensors: config dimensions must all be positive");
  }
  if (config.n_heads % config.n_kv_heads != 0) {
    throw Error("Weights::from_safetensors: n_heads must be divisible by n_kv_heads");
  }
  if (config.hidden != config.n_heads * config.head_dim) {
    throw Error("Weights::from_safetensors: hidden must equal n_heads * head_dim");
  }
}

// Tensors outside a non-empty `prefix` belong to other parts of the checkpoint.
void CheckTensorSet(const SafetensorsFile& file, const ExpectedShapes& expected,
                    const std::string& prefix) {
  std::set<std::string> missing;
  std::set<std::string> unexpected;
  for (const auto& entry : expected) {
    if (file.find(entry.first) == nullptr) {
      missing.insert(entry.first);
    }
  }
  for (const std::string& name : file.names()) {
    if (name.rfind(prefix, 0) == 0 && expected.find(name) == expected.end()) {
      unexpected.insert(name);
    }
  }
  if (missing.empty() && unexpected.empty()) {
    return;
  }
  std::string message = "Weights::from_safetensors:";
  if (!missing.empty()) {
    message += " missing tensors: " + JoinNames(missing);
  }
  if (!unexpected.empty()) {
    if (!missing.empty()) {
      message += ";";
    }
    message += " unexpected tensors: " + JoinNames(unexpected);
  }
  throw Error(message);
}

const TensorView& RequireTensor(const SafetensorsFile& file, const std::string& name,
                                const std::vector<int64_t>& shape) {
  const TensorView* tensor = file.find(name);
  if (tensor == nullptr) {
    throw Error("Weights::from_safetensors: missing tensor '" + name + "'");
  }
  if (tensor->shape != shape) {
    throw Error("Weights::from_safetensors: tensor '" + name + "' has shape " +
                ShapeText(tensor->shape) + ", expected " + ShapeText(shape));
  }
  return *tensor;
}

// Source bytes copied per read. Every tensor is walked in blocks of this size,
// so the file's bytes resident at any moment stay bounded by one block instead
// of by the whole checkpoint mapping.
constexpr size_t kSourceBlockBytes = 4u * 1024 * 1024;

// Reusable staging buffers for source bytes and their f32 conversion; one
// instance serves a whole load so the buffers are allocated once.
struct SourceBuffer {
  std::vector<std::byte> bytes;
  std::vector<float> block;
};

[[noreturn]] void ThrowUnsupportedDtype(const TensorView& tensor) {
  throw Error("Weights::from_safetensors: tensor '" + tensor.name + "' has unsupported dtype " +
              DTypeName(tensor.dtype) + " (expected BF16 or F32)");
}

// Copies `count` elements of `tensor`, starting at element `first`, converted
// to f32, into `dst`. Source bytes pass through `scratch` one block at a time.
void ReadF32Elements(const SafetensorsFile& file, const TensorView& tensor, size_t first,
                     size_t count, float* dst, SourceBuffer& scratch) {
  if (tensor.dtype != DType::F32 && tensor.dtype != DType::BF16) {
    ThrowUnsupportedDtype(tensor);
  }
  if (count == 0) {
    return;
  }
  const size_t element_size = dtype_size(tensor.dtype);
  size_t block_elements = kSourceBlockBytes / element_size;
  if (block_elements == 0) {
    block_elements = 1;
  }
  if (block_elements > count) {
    block_elements = count;
  }
  scratch.bytes.resize(block_elements * element_size);

  for (size_t done = 0; done < count; done += block_elements) {
    const size_t batch = std::min(block_elements, count - done);
    const size_t batch_bytes = batch * element_size;
    file.read_tensor_range(tensor.name, static_cast<uint64_t>(first + done) * element_size,
                           scratch.bytes.data(), batch_bytes);
    if (tensor.dtype == DType::F32) {
      std::memcpy(dst + done, scratch.bytes.data(), batch_bytes);
    } else {
      bf16_to_f32(reinterpret_cast<const uint16_t*>(scratch.bytes.data()), dst + done, batch);
    }
  }
}

void LoadF32(const SafetensorsFile& file, const TensorView& tensor, std::vector<float>& out,
             SourceBuffer& scratch) {
  out.resize(static_cast<size_t>(tensor.numel()));
  ReadF32Elements(file, tensor, 0, static_cast<size_t>(tensor.numel()), out.data(), scratch);
}

std::vector<float> LoadF32(const SafetensorsFile& file, const std::string& name,
                           const std::vector<int64_t>& shape, SourceBuffer& scratch) {
  std::vector<float> values;
  LoadF32(file, RequireTensor(file, name, shape), values, scratch);
  return values;
}

// Converts and stores a matrix in blocks of rows straight from the source, so
// the f32 values in memory never exceed one block.
void LoadMatrix(const SafetensorsFile& file, const detail::MatrixSlot& slot,
                const std::vector<int64_t>& shape, LoadOptions::Quant quant,
                SourceBuffer& scratch) {
  const TensorView& tensor = RequireTensor(file, slot.name, shape);
  if (quant == LoadOptions::Quant::F32) {
    LoadF32(file, tensor, *slot.f32, scratch);
    return;
  }
  if (tensor.dtype != DType::F32 && tensor.dtype != DType::BF16) {
    ThrowUnsupportedDtype(tensor);
  }
  detail::PrepareSlot(slot, quant);
  const size_t cols = static_cast<size_t>(slot.cols);
  const size_t bytes_per_row = std::max<size_t>(cols * dtype_size(tensor.dtype), 1);
  const int block_rows = static_cast<int>(std::max<size_t>(kSourceBlockBytes / bytes_per_row, 1));
  std::vector<float>& block = scratch.block;
  for (int first = 0; first < slot.rows; first += block_rows) {
    const int count = std::min(block_rows, slot.rows - first);
    const size_t elements = static_cast<size_t>(count) * cols;
    block.resize(elements);
    ReadF32Elements(file, tensor, static_cast<size_t>(first) * cols, elements, block.data(),
                    scratch);
    detail::StoreRows(slot, quant, block.data(), first, count);
  }
}

}  // namespace

Weights detail::WeightsFromSafetensors(const SafetensorsFile& file, const ModelConfig& config,
                                       LoadOptions::Quant quant, const std::string& tensor_prefix) {
  Weights weights;
  weights.config = config;
  weights.has_output_layer = tensor_prefix.empty();
  if (!tensor_prefix.empty()) {
    weights.config.n_layers = CountLayers(file, tensor_prefix);
    if (weights.config.n_layers == 0) {
      throw Error("Weights::from_safetensors: no layers under the tensor prefix '" + tensor_prefix +
                  "'");
    }
  }
  ValidateConfig(weights.config);
  const auto in_file = [&](const std::string& name) { return NameInFile(name, tensor_prefix); };
  ExpectedShapes expected;
  for (auto& [name, shape] : ExpectedTensorShapes(weights.config, weights.has_output_layer)) {
    expected.emplace(in_file(name), shape);
  }
  const std::string final_norm = in_file("model.norm.weight");
  const bool has_final_norm = weights.has_output_layer || file.find(final_norm) != nullptr;
  if (!has_final_norm) {
    expected.erase(final_norm);
  }
  CheckTensorSet(file, expected, tensor_prefix);

  SourceBuffer scratch;
  const auto load_vector = [&](const std::string& name) {
    return LoadF32(file, in_file(name), expected.at(in_file(name)), scratch);
  };
  const auto load_matrix = [&](const MatrixSlot& slot, LoadOptions::Quant target) {
    MatrixSlot source = slot;
    source.name = in_file(slot.name);
    LoadMatrix(file, source, expected.at(source.name), target, scratch);
  };

  if (weights.has_output_layer && !config.tied_embeddings) {
    RequireTensor(file, "model.embed_tokens.weight", expected.at("model.embed_tokens.weight"));
  }
  load_matrix(EmbeddingSlot(weights), EmbeddingTarget(quant));
  if (has_final_norm) {
    weights.final_norm = load_vector("model.norm.weight");
  }
  weights.layers.resize(static_cast<size_t>(weights.config.n_layers));
  for (int layer = 0; layer < weights.config.n_layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";
    LayerWeights& lw = weights.layers[static_cast<size_t>(layer)];
    lw.attn_norm = load_vector(prefix + "input_layernorm.weight");
    lw.bq = load_vector(prefix + "self_attn.q_proj.bias");
    lw.bk = load_vector(prefix + "self_attn.k_proj.bias");
    lw.bv = load_vector(prefix + "self_attn.v_proj.bias");
    lw.mlp_norm = load_vector(prefix + "post_attention_layernorm.weight");
    for (const MatrixSlot& slot : LayerSlots(weights, layer)) {
      load_matrix(slot, quant);
    }
  }
  weights.quant = quant;
  weights.is_q8 = IsInt8Storage(quant);
  return weights;
}

Weights Weights::from_safetensors(const SafetensorsFile& file, const ModelConfig& config,
                                  bool quantize_q8) {
  return detail::WeightsFromSafetensors(
      file, config, quantize_q8 ? LoadOptions::Quant::Int8 : LoadOptions::Quant::F32);
}

void Weights::quantize_q8() {
  if (is_q8) {
    return;
  }
  ValidateConfig(config);
  detail::ConvertWeights(*this, LoadOptions::Quant::Int8);
}

}  // namespace uinfer
