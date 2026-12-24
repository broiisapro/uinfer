#include <uinfer/format.h>

#include <fstream>
#include <iterator>

#include "targets.h"

namespace uinfer_fuzz {

namespace {

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

}  // namespace

bool fuzz_uinfer(Input input) {
  const std::filesystem::path path = write_input(input);
  const auto weights = Accepted([&] { return ::uinfer::read_uinfer(path); });
  if (!weights) {
    return false;
  }
  // The writer checks every matrix against the config and the quant, so it also
  // checks what the reader let through. Two rounds, because the input may have
  // its tensors in another order than the writer's.
  ::uinfer::write_uinfer(output_path(), *weights, weights->quant);
  const std::string first = ReadFile(output_path());
  const ::uinfer::Weights again = ::uinfer::read_uinfer(output_path());
  ::uinfer::write_uinfer(output_path(), again, again.quant);
  Check(first == ReadFile(output_path()), "weights survive writing and reading bit for bit");
  return true;
}

}  // namespace uinfer_fuzz
