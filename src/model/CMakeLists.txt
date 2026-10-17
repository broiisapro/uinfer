file(GLOB UINFER_MODEL_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_model STATIC ${UINFER_MODEL_SOURCES})
target_link_libraries(uinfer_model PUBLIC
  uinfer_build_config
  uinfer_io
  uinfer_quant
  uinfer_kernels_ref)
uinfer_set_warnings(uinfer_model)
