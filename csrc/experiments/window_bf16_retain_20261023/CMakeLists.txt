# Archive #126/#145/#164; D.4: exact BF16 publication, CPU functional only.
cmake_minimum_required(VERSION 3.18)
project(oscar_bf16_retain_check LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(tikicpulib REQUIRED PATHS "${ASCEND_HOME_PATH}/tools/tikicpulib/lib/cmake" NO_DEFAULT_PATH)
add_executable(oscar_bf16_retain_check probe.cpp)
target_link_libraries(oscar_bf16_retain_check PRIVATE tikicpulib::Ascend910B4)
target_compile_options(oscar_bf16_retain_check PRIVATE -O0 -g)
