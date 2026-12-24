#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "targets.h"

// The build defines UINFER_FUZZ_TARGET as the part of a function name in targets.h after "fuzz_".
#define UINFER_FUZZ_STRING_(name) #name
#define UINFER_FUZZ_STRING(name) UINFER_FUZZ_STRING_(name)
#define UINFER_FUZZ_FUNCTION_(name) fuzz_##name
#define UINFER_FUZZ_FUNCTION(name) UINFER_FUZZ_FUNCTION_(name)

extern "C" size_t LLVMFuzzerMutate(uint8_t* data, size_t size, size_t max_size);

namespace {

// Where a format keeps the length of its JSON or text header (little-endian).
// Without help nearly every change of the header's length would leave a wrong
// number here, and the fuzzer would hardly get past this first check.
struct LengthField {
  size_t offset = 0;
  size_t bytes = 0;

  size_t end() const { return offset + bytes; }
};

constexpr LengthField FieldOf(std::string_view target) {
  if (target == "safetensors") {
    return {0, 8};
  }
  if (target == "uinfer") {
    return {8, 4};
  }
  if (target == "npy") {
    return {8, 2};
  }
  return {};
}

constexpr LengthField kField = FieldOf(UINFER_FUZZ_STRING(UINFER_FUZZ_TARGET));

// Changes one step of the text: replaces a whole number in it by one that readers
// tend to get wrong, or lets libFuzzer change some bytes. Random bytes alone rarely
// turn 1e-06 or an offset into another valid number, and sizes, offsets and ids are
// where these formats are dangerous. `text` has room for `room` bytes.
size_t MutateText(uint8_t* text, size_t size, size_t room, std::minstd_rand& random) {
  const auto in_number = [text](size_t i) {
    return std::isdigit(text[i]) != 0 || text[i] == '-' || text[i] == '.';
  };
  std::vector<std::pair<size_t, size_t>> numbers;
  for (size_t i = 0; i < size; ++i) {
    if (in_number(i)) {
      const size_t begin = i;
      while (i < size && (in_number(i) || text[i] == 'e' || text[i] == 'E' || text[i] == '+')) {
        ++i;
      }
      numbers.emplace_back(begin, i);
    }
  }
  if (numbers.empty() || random() % 2 == 0) {
    return LLVMFuzzerMutate(text, size, room);
  }

  const auto [begin, end] = numbers[random() % numbers.size()];
  const std::string old(text + begin, text + end);
  const uint64_t value = std::strtoull(old.c_str(), nullptr, 10);
  std::string changed;
  switch (random() % 6) {
    case 0:
      changed = std::to_string(value + 1);
      break;
    case 1:
      changed = std::to_string(value - 1);
      break;
    case 2:
      changed = std::to_string(value * 2);
      break;
    case 3:
      changed = std::to_string((uint64_t{1} << (random() % 64)) - random() % 2);
      break;
    case 4: {
      const auto [first, last] = numbers[random() % numbers.size()];
      changed.assign(text + first, text + last);
      break;
    }
    default: {
      constexpr const char* kValues[] = {"0", "-1", "1.5", "1e300", "1e-300", "1e999"};
      changed = kValues[random() % std::size(kValues)];
    }
  }
  if (size - old.size() + changed.size() > room) {
    return LLVMFuzzerMutate(text, size, room);
  }
  std::memmove(text + begin + changed.size(), text + end, size - end);
  std::copy(changed.begin(), changed.end(), text + begin);
  return size - old.size() + changed.size();
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  // -1 keeps refused inputs out of the corpus. Otherwise they soon outnumber the
  // valid files by far, and hardly any new input is one step away from a valid one.
  return uinfer_fuzz::UINFER_FUZZ_FUNCTION(UINFER_FUZZ_TARGET)({data, size}) ? 0 : -1;
}

// Seven times out of eight: changes only the header and corrects its length.
extern "C" size_t LLVMFuzzerCustomMutator(uint8_t* data, size_t size, size_t max_size,
                                          unsigned int seed) {
  std::minstd_rand random(seed);
  if (kField.bytes == 0) {
    return MutateText(data, size, max_size, random);
  }
  if (size < kField.end() || random() % 8 == 0) {
    return LLVMFuzzerMutate(data, size, max_size);
  }
  uint64_t length = 0;
  for (size_t i = kField.bytes; i-- > 0;) {
    length = (length << 8) | data[kField.offset + i];
  }
  if (length > size - kField.end()) {
    return LLVMFuzzerMutate(data, size, max_size);
  }

  const uint8_t* header = data + kField.end();
  const uint8_t* end = data + size;
  const std::vector<uint8_t> rest(header + length, end);
  std::vector<uint8_t> changed(header, header + length);
  changed.resize(max_size - kField.end() - rest.size());
  if (changed.empty()) {
    return LLVMFuzzerMutate(data, size, max_size);
  }
  const size_t new_length = MutateText(changed.data(), length, changed.size(), random);

  std::copy_n(changed.begin(), new_length, data + kField.end());
  std::copy(rest.begin(), rest.end(), data + kField.end() + new_length);
  for (size_t i = 0; i < kField.bytes; ++i) {
    data[kField.offset + i] = static_cast<uint8_t>(new_length >> (8 * i));
  }
  return kField.end() + new_length + rest.size();
}
