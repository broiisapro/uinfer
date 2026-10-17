#include <uinfer/config.h>
#include <uinfer/error.h>

namespace uinfer {

ModelConfig ModelConfig::from_json(const std::filesystem::path&) {
  throw Error("not implemented: uinfer::ModelConfig::from_json");
}

}  // namespace uinfer
