# Catch2-based unit tests for the SymbolicResource library.
#
# Like the DecompGraphSolver tests, these use Catch2 (not Google Test) because the library is a
# standalone C++ component with no MLIR/LLVM dependencies.

include(FetchContent)

# Declared identically in unittests/DecompGraphSolver; FetchContent populates it only once.
FetchContent_Declare(
Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v3.11.0
)

FetchContent_MakeAvailable(Catch2)

target_compile_options(Catch2 PRIVATE -Wno-error -w)

# Required for catch_discover_tests().
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(CTest)
include(Catch)

add_executable(runner_tests_symbolic_resource
    Test_Expression.cpp
    Test_ResourceArithmetic.cpp
)

target_link_libraries(runner_tests_symbolic_resource PRIVATE
    Catch2WithMain
    symbolicresource
)

catch_discover_tests(runner_tests_symbolic_resource)
