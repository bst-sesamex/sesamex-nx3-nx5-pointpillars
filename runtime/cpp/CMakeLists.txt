cmake_minimum_required(VERSION 3.15)
project(pointpillars_deploy VERSION 0.0.1)

# Common setup
include("${CMAKE_CURRENT_SOURCE_DIR}/tools/cmake/common_setup.cmake")

add_executable(pointpillars-infer ${sources})
target_compile_options(pointpillars-infer PRIVATE -O3)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|AARCH64|ARM64)$")
  target_compile_options(pointpillars-infer PRIVATE -march=armv8.2-a+fp16)
endif()
# No stdc++fs: the runner must not use std::filesystem (see src/main.cpp).
target_link_libraries(pointpillars-infer ${OpenCV_LIBS} ${BSNN_LIB} ${BSRPC_LIB} pthread dl)
target_link_opencv_sysroot_math(pointpillars-infer)
target_link_options(pointpillars-infer PRIVATE $<$<CONFIG:Release>:-s>)

install(TARGETS pointpillars-infer DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/prebuild/app)
