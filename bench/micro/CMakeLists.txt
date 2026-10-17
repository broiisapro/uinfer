file(GLOB UINFER_MICRO_BENCH_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_executable(uinfer_micro_bench ${UINFER_MICRO_BENCH_SOURCES})
target_link_libraries(uinfer_micro_bench PRIVATE uinfer::uinfer benchmark::benchmark)
uinfer_set_warnings(uinfer_micro_bench)
