#pragma once

#include <unistd.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace uinfer_test {

/// Private temporary directory for one test run (D-TEST-1): mkdtemp under the
/// system temp directory with the PID in the name, removed by the destructor.
class TempDir {
 public:
  TempDir() {
    const std::string pattern = (std::filesystem::temp_directory_path() /
                                 ("uinfer_test_" + std::to_string(::getpid()) + "_XXXXXX"))
                                    .string();
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    const char* created = ::mkdtemp(buffer.data());
    if (created == nullptr) {
      throw std::runtime_error("mkdtemp failed for " + pattern);
    }
    path_ = created;
  }

  ~TempDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }

  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  TempDir(TempDir&&) = delete;
  TempDir& operator=(TempDir&&) = delete;

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

}  // namespace uinfer_test
