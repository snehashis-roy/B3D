cmake_minimum_required(VERSION 3.18)
project(B3D LANGUAGES C CXX CUDA)

find_package(HDF5 REQUIRED COMPONENTS C HL)
find_package(CUDAToolkit REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Stage public and private headers under the same cudaCompress prefix.
set(INCLUDE_ROOT "${CMAKE_CURRENT_BINARY_DIR}/include")
file(MAKE_DIRECTORY "${INCLUDE_ROOT}/cudaCompress")
file(COPY source/src/B3D_cudaCompress/
    DESTINATION "${INCLUDE_ROOT}/cudaCompress"
    FILES_MATCHING
    PATTERN "*.h"
    PATTERN "*.hpp"
    PATTERN "*.cuh"
    PATTERN "*.cui"
)
file(COPY source/include/cudaCompress/
    DESTINATION "${INCLUDE_ROOT}/cudaCompress"
)

file(GLOB CORE_CPP CONFIGURE_DEPENDS
    source/src/B3D_cudaCompress/*.cpp
    source/src/B3D_cudaCompress/B3D/*.cpp
    source/src/B3D_cudaCompress/reduce/*.cpp
    source/src/B3D_cudaCompress/scan/*.cpp
    source/src/B3D_cudaCompress/util/*.cpp
    source/src/B3D_cudaCompress/profiler/*.cpp
)
file(GLOB CPU_CPP CONFIGURE_DEPENDS
    source/src/B3D_cudaCompress/CPU/*.cpp
)
list(FILTER CPU_CPP EXCLUDE REGEX "EncoderTestSuite\\.cpp$")

file(GLOB CUDA_SRC CONFIGURE_DEPENDS
    source/src/B3D_cudaCompress/*.cu
    source/src/B3D_cudaCompress/util/*.cu
)
file(GLOB PLUGIN_SRC CONFIGURE_DEPENDS
    source/src/B3D_HDF5_plugin/*.cpp
)

add_library(B3D_HDF5_plugin MODULE
    ${CORE_CPP}
    ${CPU_CPP}
    ${CUDA_SRC}
    ${PLUGIN_SRC}
)
target_include_directories(B3D_HDF5_plugin PRIVATE
    "${INCLUDE_ROOT}"
    ${HDF5_INCLUDE_DIRS}
)
target_link_libraries(B3D_HDF5_plugin PRIVATE
    CUDA::cudart
    OpenMP::OpenMP_CXX
    ${HDF5_LIBRARIES}
    ${HDF5_HL_LIBRARIES}
)
set_target_properties(B3D_HDF5_plugin PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
