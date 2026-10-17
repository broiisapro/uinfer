file(GLOB UINFER_KERNELS_NEON_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_kernels_neon STATIC ${UINFER_KERNELS_NEON_SOURCES})
target_link_libraries(uinfer_kernels_neon PUBLIC uinfer_build_config)
uinfer_set_warnings(uinfer_kernels_neon)
