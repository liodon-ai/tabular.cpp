cmake_minimum_required(VERSION 3.16)
project(tabular.cpp VERSION 0.1 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ─── Options ─────────────────────────────────────────────────────────────────
option(TB_CUDA          "CUDA backend"            OFF)
option(TB_METAL         "Metal backend"           OFF)
option(TB_BUILD_EXAMPLES "Build example tools"   ON)
option(TB_BUILD_TESTS   "Build unit tests"        OFF)
option(TB_STATIC        "Static library"          OFF)

# ─── ggml ────────────────────────────────────────────────────────────────────
include(FetchContent)
FetchContent_Declare(
    ggml
    GIT_REPOSITORY https://github.com/ggml-org/ggml.git
    GIT_TAG        master
    GIT_SHALLOW    TRUE
)
set(GGML_CUDA   ${TB_CUDA}  CACHE BOOL "" FORCE)
set(GGML_METAL  ${TB_METAL} CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(ggml)

# ─── Library ─────────────────────────────────────────────────────────────────
set(TB_SOURCES
    src/tabular.cpp
    src/trees/trees.cpp
    src/models/tabpfn/tabpfn.cpp
    src/models/fttransformer/fttransformer.cpp
)

if(TB_STATIC)
    add_library(tabularcpp STATIC ${TB_SOURCES})
else()
    add_library(tabularcpp SHARED ${TB_SOURCES})
endif()

target_include_directories(tabularcpp
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(tabularcpp PUBLIC ggml)

# ─── Examples ────────────────────────────────────────────────────────────────
if(TB_BUILD_EXAMPLES)
    add_executable(tb-predict examples/predict.cpp)
    target_link_libraries(tb-predict PRIVATE tabularcpp)
    target_include_directories(tb-predict PRIVATE include)
endif()

# ─── Tests ───────────────────────────────────────────────────────────────────
if(TB_BUILD_TESTS)
    enable_testing()
    add_executable(test_trees tests/test_trees.cpp src/trees/trees.cpp)
    target_include_directories(test_trees PRIVATE src include)
    target_link_libraries(test_trees PRIVATE ggml)
    add_test(NAME test_trees COMMAND test_trees)
endif()

# ─── Install ─────────────────────────────────────────────────────────────────
install(TARGETS tabularcpp LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(FILES include/tabular.h DESTINATION include)
