file(GLOB UINFER_KERNELS_NEON_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_kernels_neon STATIC ${UINFER_KERNELS_NEON_SOURCES})
target_link_libraries(uinfer_kernels_neon PUBLIC uinfer_build_config)
# The kernels call ThreadPool::parallel_for, which lives in uinfer_runtime,
# while uinfer_runtime links the kernel libraries: declare the dependency so
# CMake orders the archives such that GNU ld, which scans each archive once,
# can resolve the cycle; ld64 resolves it either way.
target_link_libraries(uinfer_kernels_neon PRIVATE uinfer_runtime)
uinfer_set_warnings(uinfer_kernels_neon)
