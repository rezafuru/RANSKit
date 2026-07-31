cmake_minimum_required(VERSION 3.18)
project(ranskit VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR
    "RANSKit requires a 64-bit target because its rANS state is 64-bit")
endif()

find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

add_library(ranskit_core STATIC cpp/src/core.cpp)
target_include_directories(ranskit_core PUBLIC cpp/include)
target_compile_features(ranskit_core PUBLIC cxx_std_17)

pybind11_add_module(_core MODULE cpp/src/bindings.cpp)
target_link_libraries(_core PRIVATE ranskit_core)
target_include_directories(_core PRIVATE cpp/include)
target_compile_features(_core PRIVATE cxx_std_17)

if(MSVC)
  target_compile_options(ranskit_core PRIVATE /O2 /W4)
  target_compile_options(_core PRIVATE /O2 /W4)
else()
  target_compile_options(ranskit_core PRIVATE -O3 -Wall -Wextra -Wpedantic)
  target_compile_options(_core PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

install(
  TARGETS _core
  LIBRARY DESTINATION ranskit
  RUNTIME DESTINATION ranskit
)
install(
  FILES README.md THIRD_PARTY_NOTICES
  DESTINATION ranskit
)
install(
  DIRECTORY fixtures/
  DESTINATION ranskit/fixtures
)
