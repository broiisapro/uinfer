file(GLOB UINFER_MICRO_BENCH_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_executable(uinfer_micro_bench ${UINFER_MICRO_BENCH_SOURCES})
target_link_libraries(uinfer_micro_bench PRIVATE uinfer::uinfer benchmark::benchmark)
uinfer_set_warnings(uinfer_micro_bench)
# The AVX2 baseline is the only file here with x86 intrinsics; it runs only after
# the CPU check in bench_backends.h.
if(UINFER_HAVE_AVX2)
  set(UINFER_BENCH_AVX2_OPTIONS -mavx2)
  if(UINFER_X86_FMA)
    list(APPEND UINFER_BENCH_AVX2_OPTIONS -mfma)
  endif()
  set_source_files_properties(gemm_baseline_avx2.cpp PROPERTIES
    COMPILE_OPTIONS "${UINFER_BENCH_AVX2_OPTIONS}")
endif()
