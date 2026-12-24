#include <uinfer/model.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/quant.h>
#include <uinfer/safetensors.h>
#include <uinfer/tensor.h>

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

ExpectedShapes ExpectedTensorShapes(const ModelConfig& config) {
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
  if (!config.tied_embeddings) {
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

void CheckTensorSet(const SafetensorsFile& file, const ExpectedShapes& expected) {
  std::set<std::string> missing;
  std::set<std::string> unexpected;
  for (const auto& entry : expected) {
    if (file.find(entry.first) == nullptr) {
      missing.insert(entry.first);
    }
  }
  for (const std::string& name : file.names()) {
    if (expected.find(name) == expected.end()) {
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

void LoadMatrixQ8(const SafetensorsFile& file, const TensorView& tensor, int rows, int cols,
                  Q8Matrix& out, SourceBuffer& scratch) {
  if (tensor.dtype != DType::F32 && tensor.dtype != DType::BF16) {
    ThrowUnsupportedDtype(tensor);
  }
  const size_t element_size = dtype_size(tensor.dtype);
  const size_t bytes_per_row = std::max<size_t>(static_cast<size_t>(cols) * element_size, 1);
  size_t block_rows = kSourceBlockBytes / bytes_per_row;
  if (block_rows == 0) {
    block_rows = 1;
  }

  Q8Matrix matrix;
  matrix.rows = rows;
  matrix.cols = cols;
  matrix.group = 0;
  matrix.q.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0);
  matrix.scale.assign(static_cast<size_t>(rows), 0.0f);

  // Convert and quantize row blocks straight from the source. quantize_rows_q8
  // derives one scale per row and codes each row independently, so splitting
  // the matrix gives bit-identical codes and scales to quantizing it whole.
  std::vector<float>& block = scratch.block;
  for (size_t first = 0; first < static_cast<size_t>(rows); first += block_rows) {
    const size_t batch = std::min(block_rows, static_cast<size_t>(rows) - first);
    const size_t batch_elements = batch * static_cast<size_t>(cols);
    block.resize(batch_elements);
    ReadF32Elements(file, tensor, first * static_cast<size_t>(cols), batch_elements, block.data(),
                    scratch);
    const Q8Matrix quantized = quantize_rows_q8(block.data(), static_cast<int>(batch), cols);
    std::copy(quantized.q.begin(), quantized.q.end(), matrix.q.begin() + first * cols);
    std::copy(quantized.scale.begin(), quantized.scale.end(), matrix.scale.begin() + first);
  }
  out = std::move(matrix);
}

void LoadMatrix(const SafetensorsFile& file, const std::string& name,
                const std::vector<int64_t>& shape, bool quantize, std::vector<float>& out,
                Q8Matrix& qout, SourceBuffer& scratch) {
  const TensorView& tensor = RequireTensor(file, name, shape);
  if (!quantize) {
    LoadF32(file, tensor, out, scratch);
    return;
  }
  if (shape.size() != 2) {
    throw Error("Weights::from_safetensors: tensor '" + name + "' is not a matrix");
  }
  if (shape[0] > std::numeric_limits<int>::max() || shape[1] > std::numeric_limits<int>::max()) {
    throw Error("Weights::from_safetensors: tensor '" + name +
                "' is too large for row-wise quantization");
  }
  LoadMatrixQ8(file, tensor, static_cast<int>(shape[0]), static_cast<int>(shape[1]), qout, scratch);
}

Q8Matrix QuantizeVector(std::vector<float>& values, int rows, int cols, const std::string& name) {
  if (static_cast<int64_t>(values.size()) != static_cast<int64_t>(rows) * cols) {
    throw Error("Weights::quantize_q8: " + name + " has " + std::to_string(values.size()) +
                " elements, expected " + std::to_string(static_cast<int64_t>(rows) * cols));
  }
  Q8Matrix matrix = quantize_rows_q8(values.data(), rows, cols);
  std::vector<float>().swap(values);
  return matrix;
}

}  // namespace

Weights Weights::from_safetensors(const SafetensorsFile& file, const ModelConfig& config,
                                  bool quantize_q8) {
  ValidateConfig(config);
  const ExpectedShapes expected = ExpectedTensorShapes(config);
  CheckTensorSet(file, expected);

  Weights weights;
  weights.config = config;
  SourceBuffer scratch;
  const auto shape_of = [&expected](const std::string& name) -> const std::vector<int64_t>& {
    return expected.at(name);
  };

  const std::string embed_name =
      config.tied_embeddings ? "model.embed_tokens.weight" : "lm_head.weight";
  if (!config.tied_embeddings) {
    RequireTensor(file, "model.embed_tokens.weight", shape_of("model.embed_tokens.weight"));
  }
  LoadMatrix(file, embed_name, shape_of(embed_name), quantize_q8, weights.embed, weights.q_embed,
             scratch);
  weights.final_norm = LoadF32(file, "model.norm.weight", shape_of("model.norm.weight"), scratch);
  weights.layers.resize(static_cast<size_t>(config.n_layers));
  for (int layer = 0; layer < config.n_layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";
    LayerWeights& lw = weights.layers[static_cast<size_t>(layer)];
    const auto load_vector = [&file, &shape_of, &scratch](const std::string& name) {
      return LoadF32(file, name, shape_of(name), scratch);
    };
    const auto load_matrix = [&file, &shape_of, &scratch, quantize_q8](
                                 const std::string& name, std::vector<float>& out, Q8Matrix& qout) {
      LoadMatrix(file, name, shape_of(name), quantize_q8, out, qout, scratch);
    };
    lw.attn_norm = load_vector(prefix + "input_layernorm.weight");
    load_matrix(prefix + "self_attn.q_proj.weight", lw.wq, lw.q_wq);
    lw.bq = load_vector(prefix + "self_attn.q_proj.bias");
    load_matrix(prefix + "self_attn.k_proj.weight", lw.wk, lw.q_wk);
    lw.bk = load_vector(prefix + "self_attn.k_proj.bias");
    load_matrix(prefix + "self_attn.v_proj.weight", lw.wv, lw.q_wv);
    lw.bv = load_vector(prefix + "self_attn.v_proj.bias");
    load_matrix(prefix + "self_attn.o_proj.weight", lw.wo, lw.q_wo);
    lw.mlp_norm = load_vector(prefix + "post_attention_layernorm.weight");
    load_matrix(prefix + "mlp.gate_proj.weight", lw.w_gate, lw.q_gate);
    load_matrix(prefix + "mlp.up_proj.weight", lw.w_up, lw.q_up);
    load_matrix(prefix + "mlp.down_proj.weight", lw.w_down, lw.q_down);
  }
  weights.is_q8 = quantize_q8;
  weights.quant = quantize_q8 ? LoadOptions::Quant::Int8 : LoadOptions::Quant::F32;
  return weights;
}

void Weights::quantize_q8() {
  if (is_q8) {
    return;
  }
  ValidateConfig(config);
  const int hidden = config.hidden;
  const int intermediate = config.intermediate;
  const int q_dim = config.n_heads * config.head_dim;
  const int kv_dim = config.n_kv_heads * config.head_dim;
  if (static_cast<int>(layers.size()) != config.n_layers) {
    throw Error("Weights::quantize_q8: expected " + std::to_string(config.n_layers) +
                " layers, got " + std::to_string(layers.size()));
  }
  q_embed = QuantizeVector(embed, config.vocab, hidden, "model.embed_tokens.weight");
  for (int layer = 0; layer < config.n_layers; ++layer) {
    LayerWeights& lw = layers[static_cast<size_t>(layer)];
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";
    lw.q_wq = QuantizeVector(lw.wq, q_dim, hidden, prefix + "self_attn.q_proj.weight");
    lw.q_wk = QuantizeVector(lw.wk, kv_dim, hidden, prefix + "self_attn.k_proj.weight");
    lw.q_wv = QuantizeVector(lw.wv, kv_dim, hidden, prefix + "self_attn.v_proj.weight");
    lw.q_wo = QuantizeVector(lw.wo, hidden, q_dim, prefix + "self_attn.o_proj.weight");
    lw.q_gate = QuantizeVector(lw.w_gate, intermediate, hidden, prefix + "mlp.gate_proj.weight");
    lw.q_up = QuantizeVector(lw.w_up, intermediate, hidden, prefix + "mlp.up_proj.weight");
    lw.q_down = QuantizeVector(lw.w_down, hidden, intermediate, prefix + "mlp.down_proj.weight");
  }
  is_q8 = true;
  quant = LoadOptions::Quant::Int8;
}

}  // namespace uinfer
