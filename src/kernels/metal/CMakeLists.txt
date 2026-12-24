# Metal backend, built only with UINFER_METAL=ON. The shaders are a string that
# is compiled on the device at run time, so no Metal toolchain is needed.
file(GLOB UINFER_KERNELS_METAL_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_kernels_metal STATIC ${UINFER_KERNELS_METAL_SOURCES})
target_link_libraries(uinfer_kernels_metal PUBLIC uinfer_build_config)
target_link_libraries(uinfer_kernels_metal PUBLIC metal_cpp)
uinfer_set_warnings(uinfer_kernels_metal)
