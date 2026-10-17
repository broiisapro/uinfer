file(GLOB UINFER_RUNTIME_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_runtime STATIC ${UINFER_RUNTIME_SOURCES})
target_link_libraries(uinfer_runtime PUBLIC
  uinfer_build_config
  uinfer_io
  uinfer_tokenizer
  uinfer_quant
  uinfer_model
  uinfer_kernels_ref)
find_package(Threads REQUIRED)
target_link_libraries(uinfer_runtime PRIVATE Threads::Threads)
if(UINFER_OPENMP)
  target_link_libraries(uinfer_runtime PRIVATE OpenMP::OpenMP_CXX)
endif()
uinfer_set_warnings(uinfer_runtime)
