file(GLOB UINFER_KERNELS_REF_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/../registry.cpp")
add_library(uinfer_kernels_ref STATIC ${UINFER_KERNELS_REF_SOURCES})
target_link_libraries(uinfer_kernels_ref PUBLIC uinfer_build_config)

# registry.cpp dispatches to every compiled backend, so ref depends on them.
if(TARGET uinfer_kernels_neon)
  target_link_libraries(uinfer_kernels_ref PRIVATE uinfer_kernels_neon)
endif()
if(TARGET uinfer_kernels_accelerate)
  target_link_libraries(uinfer_kernels_ref PRIVATE uinfer_kernels_accelerate)
endif()
if(TARGET uinfer_kernels_avx2)
  target_link_libraries(uinfer_kernels_ref PRIVATE uinfer_kernels_avx2)
endif()
if(TARGET uinfer_kernels_sme)
  target_link_libraries(uinfer_kernels_ref PRIVATE uinfer_kernels_sme)
endif()

uinfer_set_warnings(uinfer_kernels_ref)
