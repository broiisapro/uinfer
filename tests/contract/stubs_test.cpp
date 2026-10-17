#include <gtest/gtest.h>

#include <string>

#include <uinfer/error.h>
#include <uinfer/model.h>

namespace {

// Qwen2Model::load is the only entry point that stays unimplemented through
// Epic 1 (it lands with the real-model work in Epic 2); it must fail loudly
// with Error("not implemented: ...") instead of returning empty data.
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

TEST(Contract, RemainingStubsThrowNotImplemented) {
  ExpectNotImplemented(
      [] { uinfer::Qwen2Model::load("missing-model-dir", uinfer::LoadOptions{}); });
}
