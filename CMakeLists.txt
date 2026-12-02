cmake_minimum_required(VERSION 3.16)
project(ckks_encrypted_neural_network CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# OpenFHE built with WITH_OPENMP=ON; pass -DCMAKE_PREFIX_PATH=<install prefix> if it is not on the default path
find_package(OpenFHE CONFIG REQUIRED)
string(REPLACE "-Werror" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenFHE_CXX_FLAGS}")
include_directories(${OPENMP_INCLUDES} ${OpenFHE_INCLUDE} ${OpenFHE_INCLUDE}/core ${OpenFHE_INCLUDE}/pke ${OpenFHE_INCLUDE}/binfhe)
link_directories(${OpenFHE_LIBDIR} ${OPENMP_LIBRARIES})

add_library(nn STATIC src/Operations.cpp src/MNISTReader.cpp)

add_executable(neural_network src/neural_network.cpp)
target_link_libraries(neural_network nn)

foreach(prog neural_network_encrypted timeRecord simple_matrix_multiplication)
    add_executable(${prog} src/${prog}.cpp)
    target_link_libraries(${prog} nn ${OpenFHE_SHARED_LIBRARIES})
endforeach()
