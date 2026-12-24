cmake_minimum_required(VERSION 3.24)
project(pair1_research LANGUAGES CXX CUDA)

find_package(Threads REQUIRED)
find_library(CBLAS_LIBRARY NAMES cblas REQUIRED)

add_library(fullpin SHARED cpp/full_pin_encoder.cpp)
add_library(sparse_residual_v2_native SHARED sparse_residual_v2_native.cpp)
add_library(alternative_codec_v2_trellis SHARED alternative_codec_v2_trellis.cpp)
add_library(entropin SHARED cpp/entropy_pin_encoder.cpp)
add_library(sparse_residual_v2_fullpin SHARED sparse_residual_v2_fullpin_encoder.cu)

foreach(target fullpin sparse_residual_v2_native alternative_codec_v2_trellis entropin sparse_residual_v2_fullpin)
    target_compile_features(${target} PRIVATE cxx_std_17)
endforeach()
foreach(target fullpin alternative_codec_v2_trellis entropin)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    target_link_libraries(${target} PRIVATE Threads::Threads)
endforeach()

target_link_libraries(sparse_residual_v2_native PRIVATE Threads::Threads ${CBLAS_LIBRARY})
set_target_properties(sparse_residual_v2_fullpin PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES 120)
