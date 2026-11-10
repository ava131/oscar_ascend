# Archive G7-G13/#83/#126/#145/#148/#164: isolated A2 simulator build.
# Compile the current production sources without changing kernel math or ABI.
# This target supplies direct-launch exports to the functional replay harness;
# neither compiling it nor a CAModel pass establishes NPU/model performance.
cmake_minimum_required(VERSION 3.18)
project(oscar_offload_910b4 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release CACHE STRING "isolated functional build" FORCE)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

if(NOT SOC_VERSION STREQUAL "ascend910b4" OR NOT ASCEND_HOME_PATH)
  message(FATAL_ERROR "Requires explicit SOC_VERSION=ascend910b4 and the local CANN SDK")
endif()
set(ASCEND_COMPUTE_UNIT "${SOC_VERSION}" CACHE STRING "A2 target" FORCE)
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}")
set(ENV{ASCEND_CANN_PACKAGE_PATH} "${ASCEND_HOME_PATH}")
foreach(path "${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake"
             "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
  if(EXISTS "${path}/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${path}")
    break()
  endif()
endforeach()
if(NOT ASCENDC_CMAKE_DIR)
  message(FATAL_ERROR "CANN ascendc.cmake missing")
endif()
include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")

set(OSCAR_OFFLOAD_SOURCES
    ../../kernels/store_aligned_int2.cpp
    ../../kernels/attention_official_tasks.cpp
    ../../kernels/attention_cv_official_decode.cpp
    ../../kernels/attention_cv_official_cluster4.cpp
    ../../kernels/attention_cv_official_cluster16.cpp
    ../../kernels/merge_lse.cpp)
ascendc_library(oscar_offload_910b4 SHARED ${OSCAR_OFFLOAD_SOURCES})

# Record source identity for the independent replay receipt. Header and SDK
# identities are recorded by the orchestration layer with the built library.
set(binding "{\n  \"soc\": \"${SOC_VERSION}\",\n  \"sources\": {")
set(separator "")
foreach(source IN LISTS OSCAR_OFFLOAD_SOURCES)
  get_filename_component(absolute "${source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  get_filename_component(name "${source}" NAME)
  file(SHA256 "${absolute}" sha)
  string(APPEND binding "${separator}\n    \"csrc/kernels/${name}\": \"${sha}\"")
  set(separator ",")
endforeach()
string(APPEND binding "\n  }\n}\n")
file(WRITE "${CMAKE_BINARY_DIR}/source_binding.json" "${binding}")
