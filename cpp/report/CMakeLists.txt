# 网络上报模块：纯 POSIX + STL，不依赖 OpenCV / RKNN / ONNX Runtime，
# x86 和板端用同一份代码、同一套单测。
add_library(mm_report STATIC
  src/codec.cpp
  src/frame_ring.cpp
  src/client.cpp
  src/reporter.cpp
)
target_include_directories(mm_report
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include   # common.h（Observation / Detection，纯 STL，不引 OpenCV）
)
target_link_libraries(mm_report PUBLIC pthread)
target_compile_options(mm_report PRIVATE -Wall -Wextra)

add_executable(report_demo demo/report_demo.cpp)
target_link_libraries(report_demo PRIVATE mm_report)
target_compile_options(report_demo PRIVATE -Wall -Wextra)

# 自包含基准：一条命令跑完「正常链路延迟」+「断网补发校验」
add_executable(report_bench demo/report_bench.cpp)
target_link_libraries(report_bench PRIVATE mm_report)
target_compile_options(report_bench PRIVATE -Wall -Wextra)

if(MM_BUILD_TESTS)
  # 默认自己拉一份 GTest：宿主环境里常混进 Windows/其它架构的 gtest，
  # find_package 很容易捡到不匹配的那份，链接阶段才炸。
  option(MM_REPORT_USE_SYSTEM_GTEST "Link against an installed GTest instead of fetching one" OFF)
  if(MM_REPORT_USE_SYSTEM_GTEST)
    find_package(GTest REQUIRED)
    set(MM_GTEST_MAIN GTest::gtest_main)
  else()
    include(FetchContent)
    FetchContent_Declare(googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    set(MM_GTEST_MAIN gtest_main)
  endif()

  foreach(t codec queue client reporter)
    add_executable(report_test_${t} tests/test_${t}.cpp)
    target_link_libraries(report_test_${t} PRIVATE mm_report ${MM_GTEST_MAIN})
    target_compile_options(report_test_${t} PRIVATE -Wall -Wextra)
    add_test(NAME report_${t} COMMAND report_test_${t})
  endforeach()
endif()
