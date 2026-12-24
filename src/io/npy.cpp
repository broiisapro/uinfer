#include <uinfer/npy.h>

#include <charconv>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

#include <uinfer/error.h>

namespace uinfer {

namespace {

constexpr char kMagic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};

std::string NpyError(const std::filesystem::path& path, const std::string& detail) {
  return "npy '" + path.string() + "': " + detail;
}

uint16_t ReadLe16(const char* bytes) {
  const auto* raw = reinterpret_cast<const unsigned char*>(bytes);
  return static_cast<uint16_t>(raw[0] | (raw[1] << 8));
}

uint32_t ReadLe32(const char* bytes) {
  const auto* raw = reinterpret_cast<const unsigned char*>(bytes);
  return static_cast<uint32_t>(raw[0]) | (static_cast<uint32_t>(raw[1]) << 8) |
         (static_cast<uint32_t>(raw[2]) << 16) | (static_cast<uint32_t>(raw[3]) << 24);
}

uint64_t CheckedShapeProduct(const std::vector<int64_t>& shape, const std::string& error_prefix) {
  uint64_t product = 1;
  for (int64_t dim : shape) {
    if (dim < 0) {
      throw Error(error_prefix + "shape entries must be non-negative");
    }
    const auto value = static_cast<uint64_t>(dim);
    if (value != 0 && product > std::numeric_limits<uint64_t>::max() / value) {
      throw Error(error_prefix + "shape product overflows");
    }
    product *= value;
  }
  return product;
}

std::string FormatShape(const std::vector<int64_t>& shape) {
  std::string text = "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      text += ", ";
    }
    text += std::to_string(shape[i]);
  }
  if (shape.size() == 1) {
    text += ",";
  }
  text += ")";
  return text;
}

// The header is a Python dict literal; the three fields are located by their
// key rather than by position.
std::string ExtractString(const std::string& header, const char* key,
                          const std::filesystem::path& path) {
  const std::string prefix = std::string("'") + key + "': '";
  const size_t start = header.find(prefix);
  if (start == std::string::npos) {
    throw Error(NpyError(path, std::string("header is missing '") + key + "'"));
  }
  const size_t value_start = start + prefix.size();
  const size_t end = header.find('\'', value_start);
  if (end == std::string::npos) {
    throw Error(NpyError(path, std::string("header field '") + key + "' is malformed"));
  }
  return header.substr(value_start, end - value_start);
}

bool ExtractBool(const std::string& header, const char* key, const std::filesystem::path& path) {
  const std::string prefix = std::string("'") + key + "': ";
  const size_t start = header.find(prefix);
  if (start == std::string::npos) {
    throw Error(NpyError(path, std::string("header is missing '") + key + "'"));
  }
  const size_t value_start = start + prefix.size();
  if (header.compare(value_start, 4, "True") == 0) {
    return true;
  }
  if (header.compare(value_start, 5, "False") == 0) {
    return false;
  }
  throw Error(NpyError(path, std::string("header field '") + key + "' is not a boolean"));
}

std::vector<int64_t> ExtractShape(const std::string& header, const std::filesystem::path& path) {
  const std::string prefix = "'shape': (";
  const size_t start = header.find(prefix);
  if (start == std::string::npos) {
    throw Error(NpyError(path, "header is missing 'shape'"));
  }
  const size_t end = header.find(')', start + prefix.size());
  if (end == std::string::npos) {
    throw Error(NpyError(path, "header field 'shape' is malformed"));
  }
  std::vector<int64_t> shape;
  size_t cursor = start + prefix.size();
  while (cursor < end) {
    while (cursor < end && (header[cursor] == ' ' || header[cursor] == ',')) {
      ++cursor;
    }
    if (cursor >= end) {
      break;
    }
    const size_t number_start = cursor;
    while (cursor < end && header[cursor] != ',' && header[cursor] != ' ') {
      ++cursor;
    }
    int64_t value = 0;
    const auto* first = header.data() + number_start;
    const auto* last = header.data() + cursor;
    const auto result = std::from_chars(first, last, value);
    if (result.ec != std::errc() || result.ptr != last) {
      throw Error(NpyError(path, "header field 'shape' has a malformed entry"));
    }
    shape.push_back(value);
  }
  if (shape.empty()) {
    throw Error(NpyError(path, "shape must have 1 to 4 dimensions"));
  }
  if (shape.size() > 4) {
    throw Error(NpyError(path, "shape must have 1 to 4 dimensions"));
  }
  return shape;
}

}  // namespace

void write_npy_f32(const std::filesystem::path& path, std::span<const float> data,
                   std::vector<int64_t> shape) {
  if (shape.empty()) {
    throw Error("write_npy_f32: shape must have at least one dimension");
  }
  for (int64_t dim : shape) {
    if (dim <= 0) {
      throw Error("write_npy_f32: shape dimensions must be positive");
    }
  }
  const uint64_t product = CheckedShapeProduct(shape, "write_npy_f32: ");
  if (product != data.size()) {
    throw Error("write_npy_f32: shape product " + std::to_string(product) +
                " does not match data size " + std::to_string(data.size()));
  }

  std::string header =
      "{'descr': '<f4', 'fortran_order': False, 'shape': " + FormatShape(shape) + ", }";
  // The data section starts at a multiple of 64 bytes: 6 magic + 2 version +
  // 2 header length + header must be 64-byte aligned, and the header ends
  // with a newline.
  const size_t unpadded = 10 + header.size() + 1;
  const size_t padded = (unpadded + 63) / 64 * 64;
  header.append(padded - unpadded, ' ');
  header.push_back('\n');
  if (header.size() > std::numeric_limits<uint16_t>::max()) {
    throw Error("write_npy_f32: header is too large for format v1.0");
  }

  std::ofstream stream(path, std::ios::binary);
  if (!stream) {
    throw Error("write_npy_f32: cannot open '" + path.string() + "'");
  }
  const auto header_len = static_cast<uint16_t>(header.size());
  const char version[2] = {1, 0};
  const char length_bytes[2] = {static_cast<char>(header_len & 0xFF),
                                static_cast<char>((header_len >> 8) & 0xFF)};
  stream.write(kMagic, sizeof(kMagic));
  stream.write(version, sizeof(version));
  stream.write(length_bytes, sizeof(length_bytes));
  stream.write(header.data(), static_cast<std::streamsize>(header.size()));
  stream.write(reinterpret_cast<const char*>(data.data()),
               static_cast<std::streamsize>(data.size() * sizeof(float)));
  // Closing writes what is still in the buffer, and that can fail too.
  stream.close();
  if (!stream) {
    throw Error("write_npy_f32: cannot write '" + path.string() + "'");
  }
}

NpyF32 read_npy_f32(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw Error(NpyError(path, "cannot open file"));
  }
  const std::string bytes{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
  if (bytes.size() < 10 || std::memcmp(bytes.data(), kMagic, sizeof(kMagic)) != 0) {
    throw Error(NpyError(path, "bad magic, not a .npy file"));
  }
  const unsigned char major = static_cast<unsigned char>(bytes[6]);
  const unsigned char minor = static_cast<unsigned char>(bytes[7]);
  size_t header_offset = 0;
  uint64_t header_len = 0;
  if (major == 1 && minor == 0) {
    header_offset = 10;
    header_len = ReadLe16(bytes.data() + 8);
  } else if (major == 2 && minor == 0) {
    header_offset = 12;
    if (bytes.size() < header_offset) {
      throw Error(NpyError(path, "file is cut off in the header length"));
    }
    header_len = ReadLe32(bytes.data() + 8);
  } else {
    throw Error(NpyError(
        path, "unsupported format version " + std::to_string(major) + "." + std::to_string(minor)));
  }
  if (header_offset + header_len > bytes.size()) {
    throw Error(NpyError(path, "header extends past the end of the file"));
  }
  const std::string header = bytes.substr(header_offset, header_len);

  const std::string descr = ExtractString(header, "descr", path);
  if (descr != "<f4") {
    throw Error(NpyError(path, "unsupported descr '" + descr + "' (only little-endian '<f4')"));
  }
  if (ExtractBool(header, "fortran_order", path)) {
    throw Error(NpyError(path, "fortran_order must be False"));
  }
  const std::vector<int64_t> shape = ExtractShape(header, path);
  const uint64_t numel = CheckedShapeProduct(shape, NpyError(path, ""));
  if (numel > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
    throw Error(NpyError(path, "shape product overflows"));
  }
  const uint64_t expected_bytes = numel * sizeof(float);
  const uint64_t available = bytes.size() - header_offset - header_len;
  if (available < expected_bytes) {
    throw Error(NpyError(path, "data section is truncated: " + std::to_string(available) +
                                   " bytes for " + std::to_string(expected_bytes) + " expected"));
  }
  if (available > expected_bytes) {
    throw Error(NpyError(path, "data section is longer than the shape (" +
                                   std::to_string(available) + " bytes for " +
                                   std::to_string(expected_bytes) + " expected)"));
  }

  NpyF32 result;
  result.shape = shape;
  result.data.resize(static_cast<size_t>(numel));
  // memcpy takes no null pointer, not even for 0 bytes.
  if (expected_bytes > 0) {
    std::memcpy(result.data.data(), bytes.data() + header_offset + header_len,
                static_cast<size_t>(expected_bytes));
  }
  return result;
}

}  // namespace uinfer
