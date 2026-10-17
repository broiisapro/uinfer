#include <benchmark/benchmark.h>
#include <uinfer/kernels.h>

#include <cstddef>
#include <vector>

namespace {

void BmRefDot(benchmark::State& state) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  const size_t length = static_cast<size_t>(state.range(0));
  const std::vector<float> a(length, 1.0f);
  const std::vector<float> b(length, 2.0f);
  for (auto _ : state) {
    benchmark::DoNotOptimize(ref->dot(a.data(), b.data(), static_cast<int>(length)));
  }
}

}  // namespace

BENCHMARK(BmRefDot)->Arg(64);

BENCHMARK_MAIN();
