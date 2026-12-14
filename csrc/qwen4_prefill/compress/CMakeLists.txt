cmake_minimum_required(VERSION 3.16)
project(wp4 LANGUAGES CXX)
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann")
set(SOC_VERSION "Ascend910_9382")
set(RUN_MODE "npu")
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
ascendc_library(qsa_pool SHARED pool.cpp)

ascendc_compile_options(qsa_pool PRIVATE -fno-math-errno)
