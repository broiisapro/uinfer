#include <uinfer/error.h>
#include <uinfer/model.h>

namespace uinfer {

Weights Weights::from_safetensors(const SafetensorsFile&, const ModelConfig&, bool) {
  throw Error("not implemented: uinfer::Weights::from_safetensors");
}

void Weights::quantize_q8() { throw Error("not implemented: uinfer::Weights::quantize_q8"); }

}  // namespace uinfer
