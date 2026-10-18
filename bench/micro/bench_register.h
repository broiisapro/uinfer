#pragma once

namespace uinfer::bench {

/// Registers every GEMV benchmark with the Google Benchmark registry; called
/// from bench/micro/bench_main.cpp before benchmark::Initialize.
void RegisterGemvBenchmarks();

/// Registers every GEMM benchmark with the Google Benchmark registry.
void RegisterGemmBenchmarks();

}  // namespace uinfer::bench
