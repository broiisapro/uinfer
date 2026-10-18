file(GLOB UINFER_KERNELS_AVX2_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_kernels_avx2 STATIC ${UINFER_KERNELS_AVX2_SOURCES})
target_link_libraries(uinfer_kernels_avx2 PUBLIC uinfer_build_config)
# AVX2 plus FMA; -mf16c is deliberately absent (Rosetta 2 does not translate it
# and Phase 1 has no f16 compute - see the Rosetta notes in docs/architecture.md).
target_compile_options(uinfer_kernels_avx2 PRIVATE -mavx2)
if(UINFER_X86_FMA)
  target_compile_options(uinfer_kernels_avx2 PRIVATE -mfma)
endif()
# The kernels call ThreadPool::parallel_for, which lives in uinfer_runtime,
# while uinfer_runtime links the kernel libraries: declare the dependency so
# CMake orders the archives such that GNU ld (Linux x86_64) can resolve the
# cycle; ld64 resolves it either way. Issue #60 tracks the same need for neon.
target_link_libraries(uinfer_kernels_avx2 PRIVATE uinfer_runtime)
uinfer_set_warnings(uinfer_kernels_avx2)
