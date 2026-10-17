file(GLOB UINFER_QUANT_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_quant STATIC ${UINFER_QUANT_SOURCES})
target_link_libraries(uinfer_quant PUBLIC uinfer_build_config)
uinfer_set_warnings(uinfer_quant)
