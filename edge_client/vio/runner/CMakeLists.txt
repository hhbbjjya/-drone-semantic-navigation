# Build ov_replay against an upstream OpenVINS ROS-free build (no patches).
#   cmake -S edge_client/vio/runner -B ~/thirdparty/build/ov_replay \
#         -DOPENVINS_SRC=~/thirdparty/open_vins -DOPENVINS_BUILD=~/thirdparty/build/ov_msckf \
#         -DSYSROOT=~/thirdparty/sysroot/usr -DCMAKE_BUILD_TYPE=Release
#   cmake --build ~/thirdparty/build/ov_replay -j2
cmake_minimum_required(VERSION 3.16)
project(ov_replay CXX)
set(CMAKE_CXX_STANDARD 17)
set(OPENVINS_SRC "" CACHE PATH "open_vins checkout")
set(OPENVINS_BUILD "" CACHE PATH "build dir containing libov_msckf_lib.so")
set(SYSROOT "" CACHE PATH "local sysroot/usr with boost, ceres headers")
list(APPEND CMAKE_PREFIX_PATH ${SYSROOT})
find_package(Eigen3 REQUIRED)
find_package(OpenCV 4 REQUIRED)   # all modules: libov_msckf_lib uses calib3d, video, features2d
find_package(Boost REQUIRED COMPONENTS system filesystem thread date_time)
add_compile_definitions(ENABLE_ARUCO_TAGS=0)
add_executable(ov_replay ov_replay.cpp)
target_include_directories(ov_replay PRIVATE ${OPENVINS_SRC}/ov_msckf/src ${OPENVINS_SRC}/ov_core/src
                           ${OPENVINS_SRC}/ov_init/src ${EIGEN3_INCLUDE_DIR} ${SYSROOT}/include)
target_link_libraries(ov_replay PRIVATE ${OPENVINS_BUILD}/libov_msckf_lib.so ${OpenCV_LIBS} Boost::system
                      Boost::filesystem Boost::thread Boost::date_time)
set_target_properties(ov_replay PROPERTIES BUILD_RPATH "${OPENVINS_BUILD};${SYSROOT}/lib/aarch64-linux-gnu")
