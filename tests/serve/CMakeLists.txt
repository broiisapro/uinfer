file(GLOB UINFER_SERVE_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
uinfer_add_test(uinfer_serve_tests
  SOURCES ${UINFER_SERVE_TEST_SOURCES} "${CMAKE_SOURCE_DIR}/tests/model/fixture.cpp"
  LIBS uinfer::uinfer httplib::httplib)
