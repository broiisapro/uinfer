#include <uinfer/error.h>
#include <uinfer/format.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "config_json.h"

namespace uinfer {

namespace {

static_assert(std::endian::native == std::endian::little,
              ".uinfer files are little-endian and are read and written without conversion");

using Quant = LoadOptions::Quant;

// Magic, version and header length.
constexpr uint64_t kPrefixBytes = 12;

uint64_t AlignUp(uint64_t value) {
  return (value + kUinferAlignment - 1) / kUinferAlignment * kUinferAlignment;
}

std::string FileError(const std::filesystem::path& path, const std::string& detail) {
  return "uinfer file '" + path.string() + "': " + detail;
}

// How the linears are stored for one quant, and the embedding with them unless
// it takes the other choice that int4 has.
struct Storage {
  const char* kind = "f32";
  int group = 0;           // Required group; 0 for the kinds without groups.
  bool any_group = false;  // int4: 32, 64 or 128, the same for every matrix.
};

Storage StorageFor(Quant quant) {
  switch (quant) {
    case Quant::F32:
      return {"f32"};
    case Quant::Int8:
    case Quant::Int8Dot:
      return {"q8_row"};
    case Quant::Int8G32:
      return {"q8_group", 32};
    case Quant::Int8G64:
      return {"q8_group", 64};
    case Quant::Int8G128:
      return {"q8_group", 128};
    case Quant::Bf16:
      return {"bf16"};
    case Quant::Int4:
    case Quant::Int4Rtn:
      return {"q4_group", 0, true};
  }
  throw Error("uinfer file: unknown quant value");
}

// The embedding of an int4 model may be stored like this instead.
constexpr Storage kInt8Embedding = {"q8_row"};

bool EmbeddingMayBeInt8(Quant quant) { return quant == Quant::Int4 || quant == Quant::Int4Rtn; }

bool IsQ8(Quant quant) { return std::string(StorageFor(quant).kind).starts_with("q8"); }

// One tensor of the model: its name and shape, and the members of Weights that
// can hold it. Vectors (norms and biases) have only `f32`. `W` is Weights or
// const Weights.
template <typename W>
struct Slot {
  template <typename T>
  using Pointer = std::conditional_t<std::is_const_v<W>, const T*, T*>;

  std::string name;
  int64_t rows = 0;
  int64_t cols = 0;  // 0 for a vector of `rows` elements.
  Pointer<std::vector<float>> f32 = nullptr;
  Pointer<Q8Matrix> q8 = nullptr;
  Pointer<Q4Matrix> q4 = nullptr;
  Pointer<BF16Matrix> bf16 = nullptr;
  bool is_embedding = false;

  bool is_matrix() const { return cols != 0; }
  // Never overflows: both factors come from positive ints.
  uint64_t elements() const {
    return static_cast<uint64_t>(rows) * static_cast<uint64_t>(is_matrix() ? cols : 1);
  }
  std::vector<int64_t> shape() const {
    return is_matrix() ? std::vector<int64_t>{rows, cols} : std::vector<int64_t>{rows};
  }
};

// Every tensor of the model in file order. `weights.layers` must already have
// `config.n_layers` entries.
template <typename W>
std::vector<Slot<W>> SlotsOf(W& weights) {
  const ModelConfig& config = weights.config;
  const int64_t hidden = config.hidden;
  const int64_t intermediate = config.intermediate;
  const int64_t q_dim = static_cast<int64_t>(config.n_heads) * config.head_dim;
  const int64_t kv_dim = static_cast<int64_t>(config.n_kv_heads) * config.head_dim;

  std::vector<Slot<W>> slots;
  slots.push_back({config.tied_embeddings ? "model.embed_tokens.weight" : "lm_head.weight",
                   config.vocab, hidden, &weights.embed, &weights.q_embed, &weights.q4_embed,
                   &weights.bf_embed, /*is_embedding=*/true});
  for (size_t i = 0; i < weights.layers.size(); ++i) {
    auto& layer = weights.layers[i];
    const std::string prefix = "model.layers." + std::to_string(i) + ".";
    const auto vector = [&](const char* name, int64_t size, auto& values) {
      slots.push_back({prefix + name, size, 0, &values});
    };
    const auto matrix = [&](const char* name, int64_t rows, int64_t cols, auto& f32, auto& q8,
                            auto& q4, auto& bf16) {
      slots.push_back({prefix + name, rows, cols, &f32, &q8, &q4, &bf16});
    };
    vector("input_layernorm.weight", hidden, layer.attn_norm);
    matrix("self_attn.q_proj.weight", q_dim, hidden, layer.wq, layer.q_wq, layer.q4_wq,
           layer.bf_wq);
    vector("self_attn.q_proj.bias", q_dim, layer.bq);
    matrix("self_attn.k_proj.weight", kv_dim, hidden, layer.wk, layer.q_wk, layer.q4_wk,
           layer.bf_wk);
    vector("self_attn.k_proj.bias", kv_dim, layer.bk);
    matrix("self_attn.v_proj.weight", kv_dim, hidden, layer.wv, layer.q_wv, layer.q4_wv,
           layer.bf_wv);
    vector("self_attn.v_proj.bias", kv_dim, layer.bv);
    matrix("self_attn.o_proj.weight", hidden, q_dim, layer.wo, layer.q_wo, layer.q4_wo,
           layer.bf_wo);
    vector("post_attention_layernorm.weight", hidden, layer.mlp_norm);
    matrix("mlp.gate_proj.weight", intermediate, hidden, layer.w_gate, layer.q_gate, layer.q4_gate,
           layer.bf_gate);
    matrix("mlp.up_proj.weight", intermediate, hidden, layer.w_up, layer.q_up, layer.q4_up,
           layer.bf_up);
    matrix("mlp.down_proj.weight", hidden, intermediate, layer.w_down, layer.q_down, layer.q4_down,
           layer.bf_down);
  }
  slots.push_back({"model.norm.weight", hidden, 0, &weights.final_norm});
  return slots;
}

// Sizes in bytes of the two blocks of a tensor. The caller has checked `group`
// against the kind and the columns, and that `elements * 4` can't overflow.
struct BlockSizes {
  uint64_t data = 0;
  uint64_t scale = 0;
};

BlockSizes SizesFor(const std::string& kind, uint64_t elements, uint64_t rows, int group) {
  if (kind == "f32") {
    return {4 * elements, 0};
  }
  if (kind == "bf16") {
    return {2 * elements, 0};
  }
  if (kind == "q8_row") {
    return {elements, 4 * rows};
  }
  const uint64_t scales = elements / static_cast<uint64_t>(group);
  return kind == "q8_group" ? BlockSizes{elements, 4 * scales}
                            : BlockSizes{elements / 2, 2 * scales};
}

// Empty when `group` is one that `storage` allows for `cols` columns.
std::string GroupProblem(const Storage& storage, int64_t group, int64_t cols) {
  if (storage.any_group) {
    if (group != 32 && group != 64 && group != 128) {
      return "group " + std::to_string(group) + " is not 32, 64 or 128";
    }
  } else if (group != storage.group) {
    return "group is " + std::to_string(group) + ", expected " + std::to_string(storage.group);
  }
  if (group != 0 && cols % group != 0) {
    return std::to_string(cols) + " columns are not a multiple of group " + std::to_string(group);
  }
  return "";
}

class FileDescriptor {
 public:
  explicit FileDescriptor(int fd) : fd_(fd) {}
  ~FileDescriptor() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }
  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;

  int get() const { return fd_; }
  // Closes now, so that a late write error is not lost.
  bool close() { return ::close(std::exchange(fd_, -1)) == 0; }

 private:
  int fd_;
};

// One read or write call moves at most this much: macOS rejects sizes above
// INT_MAX.
constexpr size_t kMaxTransferBytes = size_t{1} << 30;

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

struct Block {
  const void* bytes = nullptr;
  uint64_t size = 0;
};

// The new file under a temporary name; removed again unless it was renamed.
class TemporaryFile {
 public:
  explicit TemporaryFile(const std::filesystem::path& out) : out_(out), fd_(Create(out, path_)) {}
  ~TemporaryFile() {
    if (!path_.empty()) {
      ::unlink(path_.c_str());
    }
  }
  TemporaryFile(const TemporaryFile&) = delete;
  TemporaryFile& operator=(const TemporaryFile&) = delete;

  void write(const void* data, uint64_t size) {
    const auto* bytes = static_cast<const std::byte*>(data);
    uint64_t done = 0;
    while (done < size) {
      const size_t batch = static_cast<size_t>(std::min<uint64_t>(size - done, kMaxTransferBytes));
      const ssize_t wrote = ::write(fd_.get(), bytes + done, batch);
      if (wrote < 0) {
        if (errno == EINTR) {
          continue;
        }
        throw Error(FileError(out_, std::string("write failed: ") + std::strerror(errno)));
      }
      done += static_cast<uint64_t>(wrote);
    }
    position_ += size;
  }

  void pad_to_alignment() {
    static constexpr std::byte kZeros[kUinferAlignment] = {};
    write(kZeros, AlignUp(position_) - position_);
  }

  void commit() {
    if (::fsync(fd_.get()) != 0 || !fd_.close()) {
      throw Error(FileError(out_, std::string("write failed: ") + std::strerror(errno)));
    }
    if (::rename(path_.c_str(), out_.c_str()) != 0) {
      throw Error(
          FileError(out_, std::string("cannot rename the finished file: ") + std::strerror(errno)));
    }
    path_.clear();
  }

 private:
  static int Create(const std::filesystem::path& out, std::string& path) {
    for (int attempt = 0; attempt < 100; ++attempt) {
      const std::string candidate =
          out.string() + ".tmp-" + std::to_string(::getpid()) + "-" + std::to_string(attempt);
      const int fd = ::open(candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
      if (fd >= 0) {
        path = candidate;
        return fd;
      }
      if (errno != EEXIST) {
        break;
      }
    }
    throw Error(FileError(out, std::string("cannot create: ") + std::strerror(errno)));
  }

  std::filesystem::path out_;
  std::string path_;  // Before fd_: Create fills it.
  FileDescriptor fd_;
  uint64_t position_ = 0;
};

nlohmann::json ConfigJson(const ModelConfig& config) {
  return {
      {"hidden_size", config.hidden},
      {"intermediate_size", config.intermediate},
      {"num_hidden_layers", config.n_layers},
      {"num_attention_heads", config.n_heads},
      {"num_key_value_heads", config.n_kv_heads},
      {"vocab_size", config.vocab},
      {"max_position_embeddings", config.max_pos},
      {"rms_norm_eps", config.rms_eps},
      {"rope_theta", config.rope_theta},
      {"tie_word_embeddings", config.tied_embeddings},
  };
}

template <typename Matrix>
void CheckMatrixShape(const std::filesystem::path& out, const Slot<const Weights>& slot,
                      const Matrix& matrix) {
  if (matrix.rows != slot.rows || matrix.cols != slot.cols) {
    throw Error(
        FileError(out, "tensor '" + slot.name + "' is stored as [" + std::to_string(matrix.rows) +
                           ", " + std::to_string(matrix.cols) + "], expected [" +
                           std::to_string(slot.rows) + ", " + std::to_string(slot.cols) + "]"));
  }
}

// Whether the embedding is written from `q8`. An int4 model has it in exactly one
// of two members; two would leave open which one is meant.
bool WritesInt8Embedding(const std::filesystem::path& out, const Slot<const Weights>& slot,
                         Quant quant) {
  if (!slot.is_embedding || !EmbeddingMayBeInt8(quant)) {
    return false;
  }
  const bool int4 = !slot.q4->q.empty();
  const bool int8 = !slot.q8->q.empty();
  if (int4 == int8) {
    throw Error(
        FileError(out, "tensor '" + slot.name + "' is stored " +
                           (int4 ? "both in int4 and in int8" : "neither in int4 nor in int8")));
  }
  return int8;
}

template <typename T>
Block BlockOf(const std::vector<T>& values) {
  return {values.data(), values.size() * sizeof(T)};
}

}  // namespace

void write_uinfer(const std::filesystem::path& out, const Weights& weights, Quant quant) {
  const Storage storage = StorageFor(quant);
  const auto per_row_int8 = [](Quant value) {
    return value == Quant::Int8 || value == Quant::Int8Dot;
  };
  if (weights.quant != quant && !(per_row_int8(weights.quant) && per_row_int8(quant))) {
    throw Error(FileError(out, std::string("weights stored as ") + quant_name(weights.quant) +
                                   " cannot be written as " + quant_name(quant)));
  }
  if (weights.config.n_layers < 1 ||
      weights.layers.size() != static_cast<size_t>(weights.config.n_layers)) {
    throw Error(FileError(out, "the weights have " + std::to_string(weights.layers.size()) +
                                   " layers but the config says " +
                                   std::to_string(weights.config.n_layers)));
  }
  // The file can't say that the layer is missing: it would read back as present.
  if (!weights.has_output_layer) {
    throw Error(FileError(out, "weights without an output layer cannot be written"));
  }
  const nlohmann::json config = ConfigJson(weights.config);
  // What the reader will refuse must not be written in the first place.
  const ModelConfig parsed = ParseModelConfig(config, FileError(out, "config"));
  if (parsed.head_dim != weights.config.head_dim) {
    throw Error(FileError(out, "config: head_dim must be hidden_size / num_attention_heads"));
  }

  nlohmann::json tensors = nlohmann::json::array();
  std::vector<Block> blocks;
  uint64_t cursor = 0;
  const auto place = [&cursor, &blocks](const Block& block) {
    cursor = AlignUp(cursor);
    const uint64_t offset = cursor;
    cursor += block.size;
    blocks.push_back(block);
    return offset;
  };

  int common_group = -1;
  for (const Slot<const Weights>& slot : SlotsOf(weights)) {
    const Storage wanted = !slot.is_matrix()                       ? Storage{}
                           : WritesInt8Embedding(out, slot, quant) ? kInt8Embedding
                                                                   : storage;
    const std::string kind = wanted.kind;
    int group = 0;
    Block data;
    Block scale;
    if (kind == "f32") {
      data = BlockOf(*slot.f32);
    } else if (kind == "bf16") {
      CheckMatrixShape(out, slot, *slot.bf16);
      data = BlockOf(slot.bf16->w);
    } else if (kind == "q4_group") {
      CheckMatrixShape(out, slot, *slot.q4);
      group = slot.q4->group;
      data = BlockOf(slot.q4->q);
      scale = BlockOf(slot.q4->scale_f16);
    } else {
      CheckMatrixShape(out, slot, *slot.q8);
      group = slot.q8->group;
      data = BlockOf(slot.q8->q);
      scale = BlockOf(slot.q8->scale);
    }
    std::string problem = GroupProblem(wanted, group, slot.cols);
    if (problem.empty() && wanted.any_group) {
      common_group = common_group < 0 ? group : common_group;
      if (group != common_group) {
        problem = "group " + std::to_string(group) + " differs from the other tensors' " +
                  std::to_string(common_group);
      }
    }
    if (problem.empty()) {
      const BlockSizes sizes =
          SizesFor(kind, slot.elements(), static_cast<uint64_t>(slot.rows), group);
      if (data.size != sizes.data || scale.size != sizes.scale) {
        problem = "holds " + std::to_string(data.size) + " + " + std::to_string(scale.size) +
                  " bytes, but " + kind + " needs " + std::to_string(sizes.data) + " + " +
                  std::to_string(sizes.scale);
      }
    }
    if (!problem.empty()) {
      throw Error(FileError(out, "tensor '" + slot.name + "': " + problem));
    }

    const uint64_t data_offset = place(data);
    const uint64_t scale_offset = scale.size == 0 ? 0 : place(scale);
    tensors.push_back({{"name", slot.name},
                       {"kind", kind},
                       {"shape", slot.shape()},
                       {"group", group},
                       {"data_offset", data_offset},
                       {"data_bytes", data.size},
                       {"scale_offset", scale_offset},
                       {"scale_bytes", scale.size}});
  }

  const std::string header =
      nlohmann::json{{"config", config}, {"quant", quant_name(quant)}, {"tensors", tensors}}.dump();
  if (header.size() > std::numeric_limits<uint32_t>::max()) {
    throw Error(FileError(out, "the header does not fit its 32-bit length"));
  }
  const auto header_length = static_cast<uint32_t>(header.size());

  TemporaryFile file(out);
  file.write(kUinferMagic, sizeof(kUinferMagic));
  file.write(&kUinferVersion, sizeof(kUinferVersion));
  file.write(&header_length, sizeof(header_length));
  file.write(header.data(), header.size());
  for (const Block& block : blocks) {
    file.pad_to_alignment();
    file.write(block.bytes, block.size);
  }
  file.commit();
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

namespace {

// The bytes are read with pread and not through a memory map: every block is
// copied into its own vector anyway, mapped pages would stay resident beside the
// copy, and a file that shrinks while it is read gives an error instead of a
// signal.
class Reader {
 public:
  explicit Reader(const std::filesystem::path& path)
      : path_(path), fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
    if (fd_.get() < 0) {
      throw Error(FileError(path_, std::string("cannot open: ") + std::strerror(errno)));
    }
    struct stat status{};
    if (::fstat(fd_.get(), &status) != 0 || !S_ISREG(status.st_mode)) {
      throw Error(FileError(path_, "is not a regular file"));
    }
    size_ = static_cast<uint64_t>(status.st_size);
  }

  uint64_t size() const { return size_; }

  // The caller has checked that [offset, offset + size) is inside the file.
  void read(uint64_t offset, void* dst, uint64_t size) const {
    auto* out = static_cast<std::byte*>(dst);
    uint64_t done = 0;
    while (done < size) {
      const size_t batch = static_cast<size_t>(std::min<uint64_t>(size - done, kMaxTransferBytes));
      const ssize_t got = ::pread(fd_.get(), out + done, batch, static_cast<off_t>(offset + done));
      if (got < 0) {
        if (errno == EINTR) {
          continue;
        }
        throw Error(FileError(path_, std::string("read failed: ") + std::strerror(errno)));
      }
      if (got == 0) {
        throw Error(FileError(path_, "the file became shorter while it was read"));
      }
      done += static_cast<uint64_t>(got);
    }
  }

 private:
  std::filesystem::path path_;
  FileDescriptor fd_;
  uint64_t size_ = 0;
};

// One entry of the header's tensor table, with types checked but no meaning yet.
struct Entry {
  std::string kind;
  std::vector<int64_t> shape;
  int64_t group = 0;
  uint64_t data_offset = 0;
  uint64_t data_bytes = 0;
  uint64_t scale_offset = 0;
  uint64_t scale_bytes = 0;
};

const nlohmann::json& Field(const nlohmann::json& object, const char* key,
                            const std::string& where) {
  const auto it = object.find(key);
  if (it == object.end()) {
    throw Error(where + "missing '" + key + "'");
  }
  return *it;
}

std::string StringField(const nlohmann::json& object, const char* key, const std::string& where) {
  const nlohmann::json& value = Field(object, key, where);
  if (!value.is_string()) {
    throw Error(where + "'" + key + "' must be a string");
  }
  return value.get<std::string>();
}

// A JSON integer from 0 to INT64_MAX.
uint64_t Count(const nlohmann::json& value, const char* key, const std::string& where) {
  const bool fits = value.is_number_unsigned()
                        ? value.get<uint64_t>() <= std::numeric_limits<int64_t>::max()
                        : value.is_number_integer() && value.get<int64_t>() >= 0;
  if (!fits) {
    throw Error(where + "'" + key + "' must be a non-negative integer");
  }
  return value.get<uint64_t>();
}

std::map<std::string, Entry> ParseTensors(const nlohmann::json& tensors,
                                          const std::filesystem::path& path) {
  if (!tensors.is_array()) {
    throw Error(FileError(path, "header: 'tensors' must be an array"));
  }
  std::map<std::string, Entry> entries;
  for (const nlohmann::json& item : tensors) {
    if (!item.is_object()) {
      throw Error(FileError(path, "header: every entry of 'tensors' must be an object"));
    }
    const std::string name = StringField(item, "name", FileError(path, "header: a tensor: "));
    const std::string where = FileError(path, "tensor '" + name + "': ");
    Entry entry;
    entry.kind = StringField(item, "kind", where);
    const nlohmann::json& shape = Field(item, "shape", where);
    if (!shape.is_array()) {
      throw Error(where + "'shape' must be an array");
    }
    for (const nlohmann::json& dim : shape) {
      entry.shape.push_back(static_cast<int64_t>(Count(dim, "shape", where)));
    }
    const auto count = [&item, &where](const char* key) {
      return Count(Field(item, key, where), key, where);
    };
    entry.group = static_cast<int64_t>(count("group"));
    entry.data_offset = count("data_offset");
    entry.data_bytes = count("data_bytes");
    entry.scale_offset = count("scale_offset");
    entry.scale_bytes = count("scale_bytes");
    if (!entries.emplace(name, std::move(entry)).second) {
      throw Error(where + "listed twice");
    }
  }
  return entries;
}

// Names every tensor that only one side has.
void CheckNames(const std::vector<Slot<Weights>>& slots,
                const std::map<std::string, Entry>& entries, const std::filesystem::path& path) {
  std::map<std::string, bool> wanted;
  std::string problems;
  for (const Slot<Weights>& slot : slots) {
    wanted.emplace(slot.name, true);
    if (!entries.contains(slot.name)) {
      problems += " missing tensor '" + slot.name + "'";
    }
  }
  for (const auto& [name, entry] : entries) {
    if (!wanted.contains(name)) {
      problems += " unexpected tensor '" + name + "'";
    }
  }
  if (!problems.empty()) {
    throw Error(FileError(path, "header:" + problems));
  }
}

struct Range {
  uint64_t begin = 0;
  uint64_t end = 0;
  std::string name;
};

// Checks one block against the data section and returns the bytes it covers.
Range CheckBlock(const char* what, uint64_t offset, uint64_t bytes, uint64_t expected_bytes,
                 uint64_t section_bytes, const std::string& name, const std::string& where) {
  const std::string field = std::string(what);
  if (bytes != expected_bytes) {
    throw Error(where + "'" + field + "_bytes' is " + std::to_string(bytes) + ", expected " +
                std::to_string(expected_bytes));
  }
  if (offset % kUinferAlignment != 0) {
    throw Error(where + "'" + field + "_offset' " + std::to_string(offset) +
                " is not a multiple of " + std::to_string(kUinferAlignment));
  }
  if (offset > section_bytes || bytes > section_bytes - offset) {
    throw Error(where + "the " + field + " block ends past the end of the file");
  }
  return {offset, offset + bytes, name};
}

template <typename T>
void ReadBlock(const Reader& reader, uint64_t offset, uint64_t bytes, std::vector<T>& out) {
  out.resize(static_cast<size_t>(bytes / sizeof(T)));
  reader.read(offset, out.data(), bytes);
}

}  // namespace

Weights read_uinfer(const std::filesystem::path& path) {
  const Reader reader(path);
  if (reader.size() < kPrefixBytes) {
    throw Error(FileError(path, "too short to be a .uinfer file"));
  }
  char prefix[kPrefixBytes] = {};
  reader.read(0, prefix, sizeof(prefix));
  if (std::memcmp(prefix, kUinferMagic, sizeof(kUinferMagic)) != 0) {
    throw Error(FileError(path, "wrong magic, not a .uinfer file"));
  }
  uint32_t version = 0;
  uint32_t header_length = 0;
  std::memcpy(&version, prefix + 4, sizeof(version));
  std::memcpy(&header_length, prefix + 8, sizeof(header_length));
  if (version != kUinferVersion) {
    throw Error(FileError(path, "version " + std::to_string(version) + " is not supported (only " +
                                    std::to_string(kUinferVersion) + ")"));
  }
  if (header_length > reader.size() - kPrefixBytes) {
    throw Error(FileError(path, "the header is cut off"));
  }
  std::string text(header_length, '\0');
  reader.read(kPrefixBytes, text.data(), text.size());
  const nlohmann::json header = nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
  if (!header.is_object()) {
    throw Error(FileError(path, "the header is not a JSON object"));
  }

  const std::string in_header = FileError(path, "header: ");
  Weights weights;
  weights.config = ParseModelConfig(Field(header, "config", in_header), FileError(path, "config"));
  const std::string quant_text = StringField(header, "quant", in_header);
  const std::optional<Quant> quant = parse_quant(quant_text);
  if (!quant) {
    throw Error(in_header + "unknown quant '" + quant_text + "'");
  }
  weights.quant = *quant;
  weights.is_q8 = IsQ8(*quant);
  const Storage storage = StorageFor(*quant);

  const std::map<std::string, Entry> entries =
      ParseTensors(Field(header, "tensors", in_header), path);
  // Before anything is sized by the config: a layer needs several tensors, so a
  // made-up layer count can't make this allocate more than the table did.
  if (static_cast<uint64_t>(weights.config.n_layers) > entries.size()) {
    throw Error(in_header + "config has " + std::to_string(weights.config.n_layers) +
                " layers but 'tensors' lists only " + std::to_string(entries.size()) + " tensors");
  }
  weights.layers.resize(static_cast<size_t>(weights.config.n_layers));
  const std::vector<Slot<Weights>> slots = SlotsOf(weights);
  CheckNames(slots, entries, path);

  // Check every tensor before the first one is allocated or read.
  const uint64_t data_start = AlignUp(kPrefixBytes + header_length);
  const uint64_t section_bytes = reader.size() > data_start ? reader.size() - data_start : 0;
  std::vector<Range> ranges;
  int64_t common_group = -1;
  for (const Slot<Weights>& slot : slots) {
    const Entry& entry = entries.at(slot.name);
    const std::string where = FileError(path, "tensor '" + slot.name + "': ");
    const bool may_be_int8 = slot.is_embedding && EmbeddingMayBeInt8(*quant);
    const Storage wanted = !slot.is_matrix()                                  ? Storage{}
                           : may_be_int8 && entry.kind == kInt8Embedding.kind ? kInt8Embedding
                                                                              : storage;
    if (entry.kind != wanted.kind) {
      throw Error(where + "kind '" + entry.kind + "', expected '" + wanted.kind + "'" +
                  (may_be_int8 ? std::string(" or '") + kInt8Embedding.kind + "'" : "") +
                  " for quant " + quant_text);
    }
    if (entry.shape != slot.shape()) {
      throw Error(where + "'shape' does not match the config");
    }
    const std::string problem = GroupProblem(wanted, entry.group, slot.cols);
    if (!problem.empty()) {
      throw Error(where + problem);
    }
    if (wanted.any_group) {
      common_group = common_group < 0 ? entry.group : common_group;
      if (entry.group != common_group) {
        throw Error(where + "group " + std::to_string(entry.group) +
                    " differs from the other tensors' " + std::to_string(common_group));
      }
    }
    // Every kind takes at least half a byte per element. This also keeps the
    // sizes below far away from overflowing.
    if (slot.elements() / 2 > section_bytes) {
      throw Error(where + "the data block ends past the end of the file");
    }
    const BlockSizes sizes = SizesFor(entry.kind, slot.elements(), static_cast<uint64_t>(slot.rows),
                                      static_cast<int>(entry.group));
    ranges.push_back(CheckBlock("data", entry.data_offset, entry.data_bytes, sizes.data,
                                section_bytes, slot.name, where));
    if (sizes.scale != 0) {
      ranges.push_back(CheckBlock("scale", entry.scale_offset, entry.scale_bytes, sizes.scale,
                                  section_bytes, slot.name, where));
    } else if (entry.scale_offset != 0 || entry.scale_bytes != 0) {
      throw Error(where + "kind '" + entry.kind + "' has no scale block");
    }
  }
  std::sort(ranges.begin(), ranges.end(),
            [](const Range& a, const Range& b) { return a.begin < b.begin; });
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].begin < ranges[i - 1].end) {
      throw Error(FileError(path, "tensor '" + ranges[i].name + "': overlaps a block of '" +
                                      ranges[i - 1].name + "'"));
    }
  }

  for (const Slot<Weights>& slot : slots) {
    const Entry& entry = entries.at(slot.name);
    const uint64_t data = data_start + entry.data_offset;
    const uint64_t scale = data_start + entry.scale_offset;
    const auto set_shape = [&slot, &entry](auto& matrix) {
      matrix.rows = static_cast<int>(slot.rows);
      matrix.cols = static_cast<int>(slot.cols);
      if constexpr (requires { matrix.group; }) {
        matrix.group = static_cast<int>(entry.group);
      }
    };
    if (entry.kind == "f32") {
      ReadBlock(reader, data, entry.data_bytes, *slot.f32);
    } else if (entry.kind == "bf16") {
      set_shape(*slot.bf16);
      ReadBlock(reader, data, entry.data_bytes, slot.bf16->w);
    } else if (entry.kind == "q4_group") {
      set_shape(*slot.q4);
      ReadBlock(reader, data, entry.data_bytes, slot.q4->q);
      ReadBlock(reader, scale, entry.scale_bytes, slot.q4->scale_f16);
    } else {
      set_shape(*slot.q8);
      ReadBlock(reader, data, entry.data_bytes, slot.q8->q);
      ReadBlock(reader, scale, entry.scale_bytes, slot.q8->scale);
    }
  }
  return weights;
}

}  // namespace uinfer
