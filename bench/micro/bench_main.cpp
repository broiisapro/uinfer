#include <benchmark/benchmark.h>

#include "bench_register.h"

int main(int argc, char** argv) {
  // Register before parsing arguments so --benchmark_list_tests and
  // --benchmark_filter see the full set.
  uinfer::bench::RegisterGemvBenchmarks();
  uinfer::bench::RegisterGemmBenchmarks();
  uinfer::bench::RegisterQuantBenchmarks();
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
