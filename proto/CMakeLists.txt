# P2RAG implementation targets.
#
# This file is included via add_subdirectory(proto), so paths are relative
# to this directory.
#
# DCF: the myl7/fss library (v1.3.0, commit 5c5605f, headers vendored at
# vendor/fss/include) is compiled as CUDA host code - its headers need
# libcu++ even on the CPU path. All fss usage lives in dcf_wrap.cu behind
# dcf_wrap.h.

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

set(P2RAG_CORE_SRC
  src/common.cpp
  src/prng.cpp
  src/transport.cpp
  src/store.cpp
  src/pir.cpp
  src/profiles.cpp
  src/material.cpp
  src/dealer.cpp
  src/query.cpp
  src/dcf_wrap.cu
)

add_library(p2rag_core STATIC ${P2RAG_CORE_SRC})
target_include_directories(p2rag_core
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(p2rag_core SYSTEM
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/fss/include)
target_compile_features(p2rag_core PUBLIC cxx_std_17)
set_target_properties(p2rag_core PROPERTIES CUDA_STANDARD 20)
# AES-NI for the fss Aes128MmoRaw PRG (host side of the CUDA TU).
target_compile_options(p2rag_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-maes,-msse4.2>)
target_link_libraries(p2rag_core PUBLIC OpenSSL::Crypto OpenMP::OpenMP_CXX
                                          Threads::Threads)

add_executable(p2rag_dealer src/main_dealer.cpp)
target_link_libraries(p2rag_dealer PRIVATE p2rag_core)

add_executable(p2rag_owner src/main_owner.cpp)
target_link_libraries(p2rag_owner PRIVATE p2rag_core)

add_executable(p2rag_server src/main_server.cpp)
target_link_libraries(p2rag_server PRIVATE p2rag_core)

add_executable(p2rag_user src/main_user.cpp)
target_link_libraries(p2rag_user PRIVATE p2rag_core)

add_executable(p2rag_probe src/main_probe.cpp)
target_link_libraries(p2rag_probe PRIVATE p2rag_core)

add_executable(p2rag_test src/tests.cpp)
target_link_libraries(p2rag_test PRIVATE p2rag_core)

# Tests our changes to the vendored fss (the compact key layout) directly
# against the library, independent of the wrapper.
add_executable(p2rag_fss_test src/fss_test.cu)
set_target_properties(p2rag_fss_test PROPERTIES CUDA_STANDARD 20)
target_include_directories(p2rag_fss_test SYSTEM
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/fss/include)
# -w: instantiating the vendored clamped-127-bit group makes GCC emit an
# untagged "integer constant is so large that it is unsigned" diagnostic at
# the instantiation site (no -W flag controls it); the test targets the
# vendored library, so warnings are off for this TU only.
target_compile_options(p2rag_fss_test PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-maes,-msse4.2,-w>)
target_link_libraries(p2rag_fss_test PRIVATE p2rag_core)

add_executable(p2rag_dcf_bench src/bench_dcf.cpp)
target_link_libraries(p2rag_dcf_bench PRIVATE p2rag_core)
