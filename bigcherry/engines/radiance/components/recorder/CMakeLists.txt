# Engine composition (S1b) includes this component once, just as kv-cache
# is included through its managed CMake seam. Its sources have no GPU dep.
if(TARGET rad_core)
  target_sources(rad_core PRIVATE "${CMAKE_CURRENT_LIST_DIR}/recorder.cpp"
                                  "${CMAKE_CURRENT_LIST_DIR}/providers.cpp"
                                  "${CMAKE_CURRENT_LIST_DIR}/session.cpp"
                                  "${CMAKE_CURRENT_LIST_DIR}/server.cpp")
  target_include_directories(rad_core PUBLIC "${CMAKE_CURRENT_LIST_DIR}")
  if(RAD_BUILD_TESTS)
    add_executable(bc_recorder_test "${CMAKE_CURRENT_LIST_DIR}/tests/recorder_test.cpp")
    target_link_libraries(bc_recorder_test PRIVATE rad_core)
    # The engine enables CTest only after add_subdirectory(core): the
    # managed tests/CMakeLists.txt patch registers these targets.
    add_executable(bc_recorder_providers_test "${CMAKE_CURRENT_LIST_DIR}/tests/providers_test.cpp")
    target_link_libraries(bc_recorder_providers_test PRIVATE rad_core)
  endif()
else()
  cmake_minimum_required(VERSION 3.18)
  project(bc_recorder_card_free LANGUAGES CXX)
  enable_testing()
  add_library(bc_recorder STATIC recorder.cpp)
  target_compile_features(bc_recorder PUBLIC cxx_std_17)
  target_include_directories(bc_recorder PUBLIC "${CMAKE_CURRENT_LIST_DIR}")
  add_executable(bc_recorder_test tests/recorder_test.cpp)
  target_link_libraries(bc_recorder_test PRIVATE bc_recorder)
  add_test(NAME bc_recorder_test COMMAND bc_recorder_test)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(NAME bc_recorder_python_contract COMMAND
    "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_LIST_DIR}/tests/validate_wire.py"
    "$<TARGET_FILE:bc_recorder_test>")
endif()
