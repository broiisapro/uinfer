#include <unistd.h>

#include <fstream>
#include <system_error>

#include "targets.h"

namespace uinfer_fuzz {

namespace {

// Removes both files when the process ends normally.
struct Files {
  std::filesystem::path base =
      std::filesystem::temp_directory_path() / ("uinfer-fuzz-" + std::to_string(::getpid()));
  std::filesystem::path input = base.string() + ".in";
  std::filesystem::path output = base.string() + ".out";

  ~Files() {
    std::error_code ignored;
    std::filesystem::remove(input, ignored);
    std::filesystem::remove(output, ignored);
  }
};

const Files& TheFiles() {
  static const Files files;
  return files;
}

}  // namespace

std::filesystem::path write_input(Input input) {
  std::ofstream stream(TheFiles().input, std::ios::binary | std::ios::trunc);
  stream.write(reinterpret_cast<const char*>(input.data()),
               static_cast<std::streamsize>(input.size()));
  stream.close();
  Check(stream.good(), "the test can write its own input file");
  return TheFiles().input;
}

std::filesystem::path output_path() { return TheFiles().output; }

}  // namespace uinfer_fuzz
