#include <uinfer/error.h>
#include <uinfer/safetensors.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace uinfer {

namespace {

constexpr uint64_t kMaxHeaderBytes = 100ull * 1024 * 1024;

std::string TensorError(const std::string& tensor, const std::string& detail) {
  return "safetensors: tensor '" + tensor + "': " + detail;
}

DType ParseDType(const std::string& text, const std::string& tensor) {
  if (text == "F32") {
    return DType::F32;
  }
  if (text == "F16") {
    return DType::F16;
  }
  if (text == "BF16") {
    return DType::BF16;
  }
  if (text == "I8") {
    return DType::I8;
  }
  throw Error(TensorError(tensor, "unknown dtype '" + text + "'"));
}

// Decodes the 8-byte little-endian header length without assuming host
// endianness.
uint64_t ReadHeaderLength(const std::byte* bytes) {
  uint64_t length = 0;
  for (int i = 7; i >= 0; --i) {
    length = (length << 8) | std::to_integer<uint8_t>(bytes[i]);
  }
  return length;
}

// Non-negative integer fields reject negative and fractional JSON numbers.
uint64_t NonNegativeInteger(const nlohmann::json& value, const std::string& tensor,
                            const std::string& field) {
  if (value.is_number_unsigned()) {
    return value.get<uint64_t>();
  }
  if (value.is_number_integer()) {
    const int64_t signed_value = value.get<int64_t>();
    if (signed_value < 0) {
      throw Error(TensorError(tensor, "negative " + field));
    }
    return static_cast<uint64_t>(signed_value);
  }
  throw Error(TensorError(tensor, field + " must be an integer"));
}

}  // namespace

struct SafetensorsFile::Impl {
  int fd = -1;
  void* mapping = nullptr;
  size_t mapping_size = 0;
  std::map<std::string, TensorView> views;
  std::map<std::string, uint64_t> file_offsets;
  std::map<std::string, std::string> metadata;

  ~Impl() {
    if (mapping != nullptr) {
      ::munmap(mapping, mapping_size);
    }
    if (fd >= 0) {
      ::close(fd);
    }
  }
};

SafetensorsFile::SafetensorsFile(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

SafetensorsFile::SafetensorsFile(SafetensorsFile&&) noexcept = default;

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&&) noexcept = default;

SafetensorsFile::~SafetensorsFile() = default;

SafetensorsFile SafetensorsFile::open(const std::filesystem::path& path) {
  auto impl = std::make_unique<Impl>();
  impl->fd = ::open(path.c_str(), O_RDONLY);
  if (impl->fd < 0) {
    throw Error("safetensors: cannot open '" + path.string() + "'");
  }
  struct stat status{};
  if (::fstat(impl->fd, &status) != 0 || !S_ISREG(status.st_mode)) {
    throw Error("safetensors: '" + path.string() + "' is not a regular file");
  }
  const auto file_size = static_cast<uint64_t>(status.st_size);
  if (file_size < sizeof(uint64_t)) {
    throw Error("safetensors: '" + path.string() +
                "': file is shorter than the 8-byte header length field");
  }
  impl->mapping_size = static_cast<size_t>(file_size);
  impl->mapping = ::mmap(nullptr, impl->mapping_size, PROT_READ, MAP_PRIVATE, impl->fd, 0);
  if (impl->mapping == MAP_FAILED) {
    impl->mapping = nullptr;
    throw Error("safetensors: cannot memory-map '" + path.string() + "'");
  }

  const std::byte* base = static_cast<const std::byte*>(impl->mapping);
  const uint64_t header_len = ReadHeaderLength(base);
  if (header_len > kMaxHeaderBytes) {
    throw Error("safetensors: '" + path.string() + "': header length " +
                std::to_string(header_len) + " exceeds the 100 MB limit");
  }
  if (header_len + sizeof(uint64_t) > file_size) {
    throw Error("safetensors: '" + path.string() + "': header length " +
                std::to_string(header_len) + " extends past the end of the file");
  }
  const std::byte* data = base + sizeof(uint64_t) + header_len;
  const uint64_t data_offset = sizeof(uint64_t) + header_len;
  const uint64_t data_size = file_size - sizeof(uint64_t) - header_len;

  nlohmann::json header;
  try {
    header = nlohmann::json::parse(reinterpret_cast<const char*>(base + sizeof(uint64_t)),
                                   reinterpret_cast<const char*>(data));
  } catch (const nlohmann::json::exception&) {
    throw Error("safetensors: '" + path.string() + "': malformed JSON header");
  }
  if (!header.is_object()) {
    throw Error("safetensors: '" + path.string() + "': header must be a JSON object");
  }

  const auto metadata_entry = header.find("__metadata__");
  if (metadata_entry != header.end()) {
    if (!metadata_entry->is_object()) {
      throw Error("safetensors: '" + path.string() + "': '__metadata__' must be an object");
    }
    for (auto it = metadata_entry->begin(); it != metadata_entry->end(); ++it) {
      if (!it.value().is_string()) {
        throw Error("safetensors: '" + path.string() + "': '__metadata__[\"" + it.key() +
                    "\"]' must be a string");
      }
      impl->metadata.emplace(it.key(), it.value().get<std::string>());
    }
  }

  struct Range {
    uint64_t begin = 0;
    uint64_t end = 0;
    std::string name;
  };
  std::vector<Range> ranges;

  for (auto it = header.begin(); it != header.end(); ++it) {
    const std::string name = it.key();
    if (name == "__metadata__") {
      continue;
    }
    const nlohmann::json& entry = it.value();
    if (!entry.is_object()) {
      throw Error(TensorError(name, "entry must be a JSON object"));
    }

    const auto dtype_it = entry.find("dtype");
    if (dtype_it == entry.end() || !dtype_it->is_string()) {
      throw Error(TensorError(name, "missing or non-string 'dtype'"));
    }
    const DType dtype = ParseDType(dtype_it->get<std::string>(), name);

    const auto shape_it = entry.find("shape");
    if (shape_it == entry.end() || !shape_it->is_array()) {
      throw Error(TensorError(name, "missing or non-array 'shape'"));
    }
    std::vector<int64_t> shape;
    shape.reserve(shape_it->size());
    uint64_t numel = 1;
    for (const nlohmann::json& dim : *shape_it) {
      const uint64_t value = NonNegativeInteger(dim, name, "shape entry");
      if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw Error(TensorError(name, "shape entry does not fit in int64"));
      }
      shape.push_back(static_cast<int64_t>(value));
      if (value != 0 && numel > std::numeric_limits<uint64_t>::max() / value) {
        throw Error(TensorError(name, "shape product overflows"));
      }
      numel *= value;
    }

    const auto offsets_it = entry.find("data_offsets");
    if (offsets_it == entry.end() || !offsets_it->is_array() || offsets_it->size() != 2) {
      throw Error(TensorError(name, "missing or malformed 'data_offsets'"));
    }
    const uint64_t begin = NonNegativeInteger((*offsets_it)[0], name, "data_offsets entry");
    const uint64_t end = NonNegativeInteger((*offsets_it)[1], name, "data_offsets entry");
    if (end < begin) {
      throw Error(TensorError(name, "'data_offsets' end precedes begin"));
    }

    const uint64_t element_size = static_cast<uint64_t>(dtype_size(dtype));
    if (numel > std::numeric_limits<uint64_t>::max() / element_size) {
      throw Error(TensorError(name, "tensor size overflows"));
    }
    const uint64_t expected_bytes = numel * element_size;
    if (end - begin != expected_bytes) {
      throw Error(TensorError(name, "'data_offsets' span " + std::to_string(end - begin) +
                                        " bytes but shape and dtype need " +
                                        std::to_string(expected_bytes)));
    }
    if (end > data_size + 8) {
      throw Error(TensorError(name, "data ends at byte " + std::to_string(end) +
                                        " but the data section is only " +
                                        std::to_string(data_size) + " bytes"));
    }

    TensorView view;
    view.name = name;
    view.dtype = dtype;
    view.shape = std::move(shape);
    view.data = data + begin;
    view.nbytes = static_cast<size_t>(expected_bytes);
    impl->views.emplace(name, std::move(view));
    impl->file_offsets.emplace(name, data_offset + begin);
    ranges.push_back({begin, end, name});
  }

  std::sort(ranges.begin(), ranges.end(),
            [](const Range& a, const Range& b) { return a.begin < b.begin; });
  uint64_t cursor = 0;
  std::string previous_name;
  for (const Range& range : ranges) {
    if (range.begin < cursor) {
      throw Error("safetensors: tensors '" + previous_name + "' and '" + range.name +
                  "' have overlapping data_offsets");
    }
    if (range.begin > cursor) {
      if (cursor == 0) {
        throw Error("safetensors: hole before the first tensor '" + range.name +
                    "' (data starts at byte " + std::to_string(range.begin) + ")");
      }
      throw Error("safetensors: hole between tensors from byte " + std::to_string(cursor) +
                  " to byte " + std::to_string(range.begin) + " before tensor '" + range.name +
                  "'");
    }
    cursor = range.end;
    previous_name = range.name;
  }

  return SafetensorsFile(std::move(impl));
}

const TensorView* SafetensorsFile::find(std::string_view name) const {
  if (impl_ == nullptr) {
    return nullptr;
  }
  const auto it = impl_->views.find(std::string(name));
  return it == impl_->views.end() ? nullptr : &it->second;
}

std::vector<std::string> SafetensorsFile::names() const {
  std::vector<std::string> result;
  if (impl_ == nullptr) {
    return result;
  }
  result.reserve(impl_->views.size());
  for (const auto& [name, view] : impl_->views) {
    result.push_back(name);
  }
  return result;
}

const std::map<std::string, std::string>& SafetensorsFile::metadata() const {
  static const std::map<std::string, std::string> kEmpty;
  return impl_ == nullptr ? kEmpty : impl_->metadata;
}

void SafetensorsFile::read_tensor_range(std::string_view name, uint64_t offset, void* dst,
                                        size_t nbytes) const {
  const std::string tensor_name(name);
  if (impl_ == nullptr) {
    throw Error("safetensors: cannot read tensor '" + tensor_name + "': the file is not open");
  }
  const auto view_it = impl_->views.find(tensor_name);
  if (view_it == impl_->views.end()) {
    throw Error("safetensors: cannot read tensor '" + tensor_name + "': no such tensor");
  }
  const TensorView& view = view_it->second;
  if (offset > view.nbytes || nbytes > view.nbytes - offset) {
    throw Error("safetensors: tensor '" + tensor_name + "': range [" + std::to_string(offset) +
                ", " + std::to_string(offset + nbytes) + ") exceeds the tensor's " +
                std::to_string(view.nbytes) + " bytes");
  }
  if (nbytes == 0) {
    return;
  }
  if (dst == nullptr) {
    throw Error("safetensors: tensor '" + tensor_name + "': destination is null");
  }

  const uint64_t file_offset = impl_->file_offsets.at(tensor_name) + offset;
  auto* out = static_cast<std::byte*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    const ssize_t got =
        ::pread(impl_->fd, out + done, nbytes - done, static_cast<off_t>(file_offset + done));
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw Error("safetensors: tensor '" + tensor_name +
                  "': read failed: " + std::strerror(errno));
    }
    if (got == 0) {
      throw Error("safetensors: tensor '" + tensor_name + "': file ended before " +
                  std::to_string(nbytes) + " bytes could be read");
    }
    done += static_cast<size_t>(got);
  }
}

void SafetensorsFile::read_tensor_into(std::string_view name, void* dst) const {
  const TensorView* view = find(name);
  if (view == nullptr) {
    throw Error("safetensors: cannot read tensor '" + std::string(name) + "': no such tensor");
  }
  read_tensor_range(name, 0, dst, view->nbytes);
}

}  // namespace uinfer
