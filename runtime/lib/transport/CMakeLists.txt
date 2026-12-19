###############################################
# library rt_transport                        #
###############################################

add_library(rt_transport SHARED TransportCAPI.cpp TransportWrappers.cpp)

target_include_directories(rt_transport
    PUBLIC
    ${runtime_includes}
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/common/interface  # WireProtocol.hpp, ConfigParser.hpp
    ${PROJECT_SOURCE_DIR}/lib/backend/common  # DynamicLibraryLoader.hpp
)

target_link_libraries(rt_transport PRIVATE
    ${CMAKE_DL_LIBS}  # dlopen/dlsym for backend plugins
)

set_property(TARGET rt_transport PROPERTY POSITION_INDEPENDENT_CODE ON)

catalyst_runtime_install(rt_transport)

###############################################
# transport backends                          #
###############################################
# Backends:            built when
#   memcpy             always
#   memcpy_gpu         HIP
#   cpu_verbs (RDMA)   libibverbs
#   gpu_verbs (RDMA)   libibverbs + HIP
#   fpga_verbs (RDMA)  libibverbs + ENABLE_TRANSPORT_FPGA
#   fpga_hwhs (RDMA)   libibverbs + ENABLE_TRANSPORT_FPGA
#   fpga_hsb (UIO)     ENABLE_TRANSPORT_FPGA, aarch64
#   fpga_balboa (UIO)  ENABLE_TRANSPORT_FPGA, aarch64
#
# Shared libs under common/:
#   common/interface   headers (WireProtocol, ConfigParser)         ::common
#   common/coproc/cpu  CoprocessorFn plugins (steane, echo)         ::coproc
#   common/coproc/gpu  HIP plumbing + device decoders               ::coproc
#
# "HIP" above is the HIP language: headers plus a compiler. On AMD both come from an installed
# ROCm; on NVIDIA the compiler is nvcc and only the headers come from ROCm. TRANSPORT_HIP
# overrides the detection: OFF skips the GPU backends, ON requires them.

find_package(Threads REQUIRED)
find_library(IBVERBS_LIB ibverbs)
find_library(MLX5_LIB mlx5)

add_custom_target(transport_all)
add_custom_target(transport_backends)
add_dependencies(transport_all rt_transport)

# Search multiple layers for the HIP tooling: the path env-var, a venv install, and system install
if(DEFINED ENV{ROCM_PATH})
    set(ROCM_ROOT "$ENV{ROCM_PATH}")
elseif(DEFINED ENV{VIRTUAL_ENV} AND EXISTS "$ENV{VIRTUAL_ENV}/bin/rocm-sdk")
    execute_process(
        COMMAND rocm-sdk path --root
        OUTPUT_VARIABLE ROCM_SDK_ROOT_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE ROCM_SDK_RESULT
    )
    if(ROCM_SDK_RESULT EQUAL 0 AND EXISTS "${ROCM_SDK_ROOT_DIR}")
        message(STATUS "Found rocm-sdk root inside venv: ${ROCM_SDK_ROOT_DIR}")

        # Force CMake to find hip-lang-config.cmake inside the venv
        set(CMAKE_HIP_COMPILER_ROCM_ROOT "${ROCM_SDK_ROOT_DIR}" CACHE PATH "ROCm SDK root")
        set(CMAKE_PREFIX_PATH "${ROCM_SDK_ROOT_DIR}" ${CMAKE_PREFIX_PATH})

        # Force where amdclang++ lives
        set(CMAKE_HIP_COMPILER "${ROCM_SDK_ROOT_DIR}/llvm/bin/amdclang++" CACHE FILEPATH "HIP Compiler")

        set(ENV{HIP_PATH} "${ROCM_SDK_ROOT_DIR}")
        set(ENV{ROCM_PATH} "${ROCM_SDK_ROOT_DIR}")
        set(ENV{HIPCXX} "${ROCM_SDK_ROOT_DIR}/llvm/bin/clang++")

        # Also seed the standard cache variables just in case
        set(CMAKE_HIP_COMPILER "${ROCM_SDK_ROOT_DIR}/llvm/bin/clang++" CACHE FILEPATH "HIP Compiler" FORCE)
        set(CMAKE_HIP_COMPILER_ROCM_ROOT "${ROCM_SDK_ROOT_DIR}" CACHE PATH "ROCm SDK root" FORCE)
        set(CMAKE_PREFIX_PATH "${ROCM_SDK_ROOT_DIR}" ${CMAKE_PREFIX_PATH})

        list(APPEND CMAKE_BUILD_RPATH "${ROCM_SDK_ROOT_DIR}/lib")
    else()
        message(WARNING "rocm-sdk CLI failed or was not found in the active environment.")
    endif()

elseif(NOT ROCM_ROOT AND EXISTS "/opt/rocm")
    set(ROCM_ROOT "/opt/rocm")
endif()

if(ROCM_ROOT)
  list(PREPEND CMAKE_PREFIX_PATH "${ROCM_ROOT}")
endif()

# On NVIDIA the compiler is nvcc and ROCm supplies only the headers, so point CMake at both
# for check_language(HIP) below. Whoever installs hip-dev sets ROCM_PATH; see the
# check-transport workflow, which pins the packages it fetches.
find_path(_hip_include_dir hip/hip_runtime.h PATH_SUFFIXES include)
find_program(_nvcc nvcc HINTS ENV CUDA_PATH ENV CUDA_HOME /usr/local/cuda PATH_SUFFIXES bin)
if(_hip_include_dir AND _nvcc)
    get_filename_component(_hip_root "${_hip_include_dir}" DIRECTORY)
    # CMakeDetermineHIPCompiler reads ROCM_ROOT when set, else shells out to hipconfig, which
    # is not on PATH. check_language(HIP) probes in a nested project, so the other two are
    # cached rather than plain variables. No FORCE: a developer can still override them.
    set(CMAKE_HIP_COMPILER_ROCM_ROOT "${_hip_root}")
    set(CMAKE_HIP_PLATFORM "nvidia" CACHE STRING "HIP platform")
    set(CMAKE_HIP_COMPILER "${_nvcc}" CACHE FILEPATH "HIP compiler")
endif()

# If value is set, force the compiler bin path to the above
if(ROCM_ROOT AND NOT CMAKE_HIP_COMPILER)
    list(APPEND CMAKE_BUILD_RPATH "${ROCM_ROOT}/lib")
    if(NOT CMAKE_HIP_COMPILER) # SDK found, but nothing set yet
        list(APPEND CMAKE_PREFIX_PATH "${ROCM_ROOT}")
        set(CMAKE_HIP_COMPILER_ROCM_ROOT "${ROCM_ROOT}" CACHE PATH "ROCm root directory")

        if(NOT CMAKE_HIP_COMPILER AND EXISTS "${ROCM_ROOT}/bin/amdclang++")
            set(CMAKE_HIP_COMPILER "${ROCM_ROOT}/bin/amdclang++" CACHE FILEPATH "HIP compiler")
        endif()
    endif()
endif()

# Whether to build the GPU backends once detection has run. AUTO keeps the detected result.
set(TRANSPORT_HIP AUTO CACHE STRING
    "Build the GPU (HIP) transport backends: AUTO if a HIP toolchain is found, ON to require one, OFF to skip them")
set_property(CACHE TRANSPORT_HIP PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${TRANSPORT_HIP}" TRANSPORT_HIP)
if(NOT TRANSPORT_HIP MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "TRANSPORT_HIP must be AUTO, ON or OFF, got '${TRANSPORT_HIP}'")
endif()

include(CheckLanguage)
check_language(HIP)
set(TRANSPORT_HAS_HIP FALSE CACHE INTERNAL "transport: HIP toolchain available")
if(TRANSPORT_HIP STREQUAL "OFF")
    message(STATUS "transport: TRANSPORT_HIP=OFF -> GPU backends skipped")
elseif(CMAKE_HIP_COMPILER)
    message(STATUS "transport: HIP found (${CMAKE_HIP_COMPILER}) -> GPU backends enabled")
    enable_language(HIP)
    if(DEFINED CMAKE_HIP_PLATFORM)
        set(HIP_PLATFORM "${CMAKE_HIP_PLATFORM}" CACHE STRING "HIP platform" FORCE)
    endif()
    find_package(hip REQUIRED)
    if(CMAKE_HIP_COMPILER_ID STREQUAL "NVIDIA")
        find_package(CUDAToolkit REQUIRED)
    endif()
    set(TRANSPORT_HAS_HIP TRUE CACHE INTERNAL "transport: HIP toolchain available")
elseif(TRANSPORT_HIP STREQUAL "ON")
    message(FATAL_ERROR "transport: TRANSPORT_HIP=ON but no HIP compiler was found "
                        "(no installed ROCm, or no nvcc)")
else()
    message(STATUS "transport: no HIP compiler -> GPU backends skipped "
                   "(no installed ROCm, or no nvcc)")
endif()

add_subdirectory(common)

# CoprocessorFn plugins are always built (no RDMA deps); any backend dlopens them at runtime.
add_dependencies(transport_all steane_coprocessor_cpu echo_coprocessor_cpu)
add_dependencies(transport_backends steane_coprocessor_cpu echo_coprocessor_cpu)
# The ONNX CoprocessorFn library is absent when CATALYST_TRANSPORT_ONNX is OFF or its header is
# unavailable (see common/coproc/onnx).
if(TARGET catalyst_onnx_coprocessor)
    add_dependencies(transport_all catalyst_onnx_coprocessor)
    add_dependencies(transport_backends catalyst_onnx_coprocessor)
endif()

# --- RDMA (cpu_verbs / gpu_verbs) --------------------------------------------
if(IBVERBS_LIB)
    add_subdirectory(rdma/common)
    add_subdirectory(rdma/cpu_verbs)
    add_dependencies(transport_all
        catalyst_transport_cpu_verbs_controller
        catalyst_transport_cpu_verbs_coprocessor)
    add_dependencies(transport_backends
        catalyst_transport_cpu_verbs_controller
        catalyst_transport_cpu_verbs_coprocessor)

    if(TRANSPORT_HAS_HIP)
        add_subdirectory(rdma/gpu_verbs)
        add_dependencies(transport_all catalyst_transport_gpu_verbs_coprocessor)
        add_dependencies(transport_backends catalyst_transport_gpu_verbs_coprocessor)
    endif()

    if(ENABLE_TRANSPORT_FPGA)
        message(STATUS "transport: ENABLE_TRANSPORT_FPGA -> building FPGA controllers")
        add_subdirectory(rdma/fpga_verbs)
        add_dependencies(transport_all catalyst_transport_fpga_verbs_controller)
        add_dependencies(transport_backends catalyst_transport_fpga_verbs_controller)

        if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
            add_subdirectory(rdma/fpga_hwhs)
            add_dependencies(transport_all catalyst_transport_hwhs_controller)
            add_dependencies(transport_backends catalyst_transport_hwhs_controller)
        else()
            message(STATUS
                "transport: fpga_hwhs skipped -- aarch64 only, this is ${CMAKE_SYSTEM_PROCESSOR}")
        endif()
    endif()
else()
    message(STATUS "transport: libibverbs not found -> RDMA backends skipped")
endif()

# --- HSB (NVIDIA Holoscan Sensor Bridge) --------------------------------------
if(ENABLE_TRANSPORT_FPGA AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    add_subdirectory(rdma/fpga_hsb)
    add_dependencies(transport_all catalyst_transport_hsb_hwhs_controller)
    add_dependencies(transport_backends catalyst_transport_hsb_hwhs_controller)
endif()

# --- BALBOA (BALBOA RoCE v2 stack) --------------------------------------------
if(ENABLE_TRANSPORT_FPGA AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    add_subdirectory(rdma/fpga_balboa)
    add_dependencies(transport_all catalyst_transport_balboa_hwhs_controller)
    add_dependencies(transport_backends catalyst_transport_balboa_hwhs_controller)
endif()

# --- Memcpy (in-process shim) -------------------------------------------------
add_subdirectory(memcpy)
add_dependencies(transport_all
    catalyst_transport_memcpy_controller
    catalyst_transport_memcpy_coprocessor)
add_dependencies(transport_backends
    catalyst_transport_memcpy_controller
    catalyst_transport_memcpy_coprocessor)
if(TARGET catalyst_transport_memcpy_gpu_coprocessor)
    add_dependencies(transport_all catalyst_transport_memcpy_gpu_coprocessor)
    add_dependencies(transport_backends catalyst_transport_memcpy_gpu_coprocessor)
endif()
