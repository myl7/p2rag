# P2RAG beta-server spike targets.
#
# This file is included via add_subdirectory(proto), so paths are relative
# to this directory.
#
# DCF: the myl7/fss library (v1.3.0, commit 5c5605f, headers vendored at
# vendor/fss/include) is compiled as CUDA host code - its headers need
# libcu++ even on the CPU path. All fss usage lives in dcf_wrap.cu behind
# dcf_wrap.h so a GPU path can be added later.

set(CMAKE_CUDA_ARCHITECTURES OFF)  # host-only code, no GPU codegen
if(NOT CMAKE_CUDA_COMPILER)
  foreach(_nvcc /usr/local/cuda-12.6/bin/nvcc /usr/local/cuda-13.2/bin/nvcc
           /usr/local/cuda/bin/nvcc)
    if(EXISTS ${_nvcc})
      set(CMAKE_CUDA_COMPILER ${_nvcc})
      break()
    endif()
  endforeach()
endif()
enable_language(CUDA)

find_package(Threads REQUIRED)

set(SPIKE_CORE_SRC
  src/common.cpp
  src/prng.cpp
  src/transport.cpp
  src/preproc.cpp
  src/dealer.cpp
  src/gadgets.cpp
  src/protocol.cpp
  src/dcf_wrap.cu
  src/delta.cpp
  src/delta_run.cpp
  src/delta_gpu.cu
)

add_library(spike_core STATIC ${SPIKE_CORE_SRC})
target_include_directories(spike_core
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/fss/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/fss/include)
target_compile_features(spike_core PUBLIC cxx_std_17)
set_target_properties(spike_core PROPERTIES CUDA_STANDARD 20)
# AES-NI for the fss Aes128MmoRaw PRG (host side of the CUDA TU).
target_compile_options(spike_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-maes,-msse4.2>)
target_link_libraries(spike_core PUBLIC OpenSSL::Crypto OpenMP::OpenMP_CXX
                                          Threads::Threads)

add_executable(spike_dealer src/main_dealer.cpp)
target_link_libraries(spike_dealer PRIVATE spike_core)

add_executable(spike_server src/main_server.cpp)
target_link_libraries(spike_server PRIVATE spike_core)

add_executable(spike_user src/main_user.cpp)
target_link_libraries(spike_user PRIVATE spike_core)

add_executable(spike_test src/main_test.cpp)
target_link_libraries(spike_test PRIVATE spike_core)

add_executable(spike_delta_test src/delta_tests.cpp)
target_link_libraries(spike_delta_test PRIVATE spike_core)

add_executable(spike_delta_gpu_test src/delta_gpu_test.cu)
set_target_properties(spike_delta_gpu_test PROPERTIES CUDA_STANDARD 20)
target_link_libraries(spike_delta_gpu_test PRIVATE spike_core)

add_executable(spike_dcf_bench src/bench_dcf.cpp)
target_link_libraries(spike_dcf_bench PRIVATE spike_core)

# W3 GPU microbenchmark: needs real CUDA compilation (device code), so it
# gets its own arch setting (unlike the host-only dcf_wrap.cu).
add_executable(spike_dcf_gpu_bench src/bench_dcf_gpu.cu)
set_target_properties(spike_dcf_gpu_bench PROPERTIES CUDA_STANDARD 20)
set_property(TARGET spike_dcf_gpu_bench PROPERTY CUDA_ARCHITECTURES
             OFF)  # nvcc default: native detection
target_include_directories(spike_dcf_gpu_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/vendor/fss/include)
target_compile_options(spike_dcf_gpu_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-maes,-msse4.2>)
target_link_libraries(spike_dcf_gpu_bench PRIVATE spike_core)
