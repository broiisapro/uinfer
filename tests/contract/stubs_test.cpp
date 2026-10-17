#include <gtest/gtest.h>

#include <string>

#include <uinfer/config.h>
#include <uinfer/cpu_info.h>
#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/npy.h>
#include <uinfer/quant.h>
#include <uinfer/safetensors.h>
#include <uinfer/sampler.h>
#include <uinfer/tokenizer.h>

namespace {

// Every entry point in this list is declared but not implemented in Epic 0;
// each must fail loudly with Error("not implemented: ...") instead of
// returning empty data. When an implementation lands in a later wave, this
// test is updated with it.
template <class Fn>
void ExpectNotImplemented(Fn&& fn) {
  try {
    fn();
    ADD_FAILURE() << "expected Error(\"not implemented: ...\")";
  } catch (const uinfer::Error& error) {
    const std::string message = error.what();
    EXPECT_EQ(message.rfind("not implemented: ", 0), 0u) << message;
  }
}

}  // namespace

TEST(Contract, StubsThrowNotImplemented) {
  ExpectNotImplemented([] { uinfer::SafetensorsFile::open("missing.safetensors"); });
  ExpectNotImplemented([] { uinfer::ModelConfig::from_json("missing-config.json"); });
  ExpectNotImplemented([] { uinfer::read_npy_f32("missing.npy"); });
  ExpectNotImplemented([] { uinfer::Tokenizer::from_file("missing-tokenizer.json"); });
  ExpectNotImplemented([] { uinfer::CpuInfo::get(); });
  ExpectNotImplemented(
      [] { uinfer::Qwen2Model::load("missing-model-dir", uinfer::LoadOptions{}); });
  ExpectNotImplemented([] { uinfer::quantize_rows_q8(nullptr, 1, 1, 0); });
  ExpectNotImplemented([] { uinfer::KVCache cache(uinfer::ModelConfig{}, 4); });
  ExpectNotImplemented([] {
    uinfer::Sampler sampler(uinfer::SamplerConfig{});
    sampler.sample(std::span<const float>());
  });
}
