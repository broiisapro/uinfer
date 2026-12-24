# Experimental arm64 SME backend, built only with UINFER_SME=ON.
file(GLOB UINFER_KERNELS_SME_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_kernels_sme STATIC ${UINFER_KERNELS_SME_SOURCES})
target_link_libraries(uinfer_kernels_sme PUBLIC uinfer_build_config)
target_link_libraries(uinfer_kernels_sme PRIVATE uinfer_kernels_neon uinfer_runtime)
uinfer_set_warnings(uinfer_kernels_sme)
