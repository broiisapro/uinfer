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
# The runtime, the model and the kernels need each other. Linkers that read the
# libraries in order must see this cycle a third time when a program reaches the
# kernels only through the model: they in turn need CpuInfo from here.
set_target_properties(uinfer_runtime PROPERTIES LINK_INTERFACE_MULTIPLICITY 3)
if(UINFER_OPENMP)
  target_link_libraries(uinfer_runtime PRIVATE OpenMP::OpenMP_CXX)
endif()
uinfer_set_warnings(uinfer_runtime)
