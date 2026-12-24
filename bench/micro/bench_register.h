#pragma once

namespace uinfer::bench {

/// Registers every GEMV benchmark with the Google Benchmark registry; called
/// from bench/micro/bench_main.cpp before benchmark::Initialize.
void RegisterGemvBenchmarks();

/// Registers every GEMM benchmark with the Google Benchmark registry.
void RegisterGemmBenchmarks();

/// Registers rows for the entries from quantize_act_q8 to rmsnorm_quant_q8 that
/// a compiled backend has, and says on stderr which ones none of them has.
void RegisterQuantBenchmarks();

/// Registers the memory read bandwidth measurements.
void RegisterBandwidthBenchmarks();

}  // namespace uinfer::bench
