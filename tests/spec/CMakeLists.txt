file(GLOB UINFER_SPEC_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
if(UINFER_SPEC_TEST_SOURCES)
  # The tiny Qwen2 fixture loader is shared with the model tests.
  uinfer_add_test(uinfer_spec_tests
    SOURCES ${UINFER_SPEC_TEST_SOURCES} "${CMAKE_CURRENT_SOURCE_DIR}/../model/fixture.cpp"
    LIBS uinfer::uinfer uinfer_spec)
endif()
