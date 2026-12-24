cmake_minimum_required(VERSION 3.24)
project(fp4ecs LANGUAGES CXX CUDA)

find_package(OpenMP REQUIRED)

add_library(fp4ecr_fast SHARED rans_fast.cpp)
target_compile_features(fp4ecr_fast PRIVATE cxx_std_17)
target_compile_options(fp4ecr_fast PRIVATE -Wall -Wextra -Wpedantic)

add_executable(fp4ecs_decoder decoder_main.cpp fp4ecs.cpp)
target_compile_features(fp4ecs_decoder PRIVATE cxx_std_17)
target_compile_options(fp4ecs_decoder PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(fp4ecs_decoder PRIVATE OpenMP::OpenMP_CXX)

add_executable(fp4ecs_cuda cuda_main.cu)
set_target_properties(fp4ecs_cuda PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 120)
target_compile_options(fp4ecs_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
