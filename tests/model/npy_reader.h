#pragma once

// Minimal little-endian f32 .npy reader for model tests. It covers exactly
// what the committed fixtures use (v1/v2 headers, C order, '<f4') so the tests
// do not depend on the production reader landing first.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace uinfer::test {

struct NpyF32 {
  std::vector<int64_t> shape;
  std::vector<float> data;

  int64_t count() const {
    int64_t product = 1;
    for (const int64_t dim : shape) {
      product *= dim;
    }
    return product;
  }
};

inline std::string TrimToken(std::string_view text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) {
    return {};
  }
  const auto last = text.find_last_not_of(" \t\r\n");
  return std::string(text.substr(first, last - first + 1));
}

inline std::vector<int64_t> ParseShape(std::string_view header) {
  const auto key = header.find("'shape':");
  if (key == std::string_view::npos) {
    throw std::runtime_error("npy header has no shape");
  }
  const auto open = header.find('(', key);
  const auto close = header.find(')', open);
  if (open == std::string_view::npos || close == std::string_view::npos) {
    throw std::runtime_error("npy shape is malformed");
  }
  std::vector<int64_t> shape;
  std::string_view rest = header.substr(open + 1, close - open - 1);
  while (true) {
    const auto comma = rest.find(',');
    const std::string token = TrimToken(rest.substr(0, comma));
    if (!token.empty()) {
      shape.push_back(std::stoll(token));
    }
    if (comma == std::string_view::npos) {
      break;
    }
    rest.remove_prefix(comma + 1);
  }
  return shape;
}

inline NpyF32 ReadNpyF32(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open " + path.string());
  }
  char magic[6] = {};
  in.read(magic, 6);
  if (!in || std::string(magic, 6) != std::string("\x93NUMPY", 6)) {
    throw std::runtime_error("bad npy magic in " + path.string());
  }
  uint8_t major = 0;
  uint8_t minor = 0;
  in.read(reinterpret_cast<char*>(&major), 1);
  in.read(reinterpret_cast<char*>(&minor), 1);
  uint32_t header_size = 0;
  if (major == 1) {
    uint16_t size16 = 0;
    in.read(reinterpret_cast<char*>(&size16), 2);
    header_size = size16;
  } else if (major == 2 || major == 3) {
    in.read(reinterpret_cast<char*>(&header_size), 4);
  } else {
    throw std::runtime_error("unsupported npy version in " + path.string());
  }
  std::string header(header_size, '\0');
  in.read(header.data(), static_cast<std::streamsize>(header_size));
  if (!in) {
    throw std::runtime_error("truncated npy header in " + path.string());
  }
  if (header.find("'<f4'") == std::string::npos) {
    throw std::runtime_error("not little-endian f32: " + path.string());
  }
  if (header.find("'fortran_order': False") == std::string::npos) {
    throw std::runtime_error("not C order: " + path.string());
  }
  NpyF32 result;
  result.shape = ParseShape(header);
  const int64_t elements = result.count();
  result.data.resize(static_cast<size_t>(elements));
  if (elements > 0) {
    in.read(reinterpret_cast<char*>(result.data.data()),
            elements * static_cast<int64_t>(sizeof(float)));
    if (!in) {
      throw std::runtime_error("truncated npy data in " + path.string());
    }
  }
  return result;
}

}  // namespace uinfer::test
