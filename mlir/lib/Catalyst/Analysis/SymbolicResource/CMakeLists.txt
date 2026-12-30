# Standalone symbolic resource arithmetic (C++ port of pennylane2/resource/expression.py and the
# merge helpers in pennylane2/resource/parsing.py / extension.py).
#
# Pure C++20, no MLIR/LLVM dependencies, mirroring the DecompGraphSolver layout. Not linked into
# catalyst-analysis yet; ResourceAnalysis will consume it once call-site merging is wired up.
add_library(symbolicresource OBJECT Expression.cpp ResourceArithmetic.cpp)

target_include_directories(symbolicresource PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_features(symbolicresource PUBLIC cxx_std_20)

set_property(TARGET symbolicresource PROPERTY POSITION_INDEPENDENT_CODE ON)
