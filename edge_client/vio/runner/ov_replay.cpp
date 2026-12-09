// N2 offline OpenVINS replay (ROS-free). Reads the directory written by
// edge_client.vio.convert_hallway and feeds every IMU sample and every stereo frame, in time
// order, to an unmodified ov_msckf::VioManager. No frame is skipped: the program fails if any
// frame cannot be fed.
//
// Feeding logic mirrors Codex's 2026-12-01/d/work/stereo.cpp (the runner behind its replays):
//   * events merged by timestamp; at equal time camera precedes IMU (ROS bag order of Codex's bag)
//   * a frame is fed once IMU time > frame time + calib dt (OpenVINS interpolates across it)
//   * num_opencv_threads = 1, no multithreaded pubs/subs (forced, as Codex did)
//   * --include-zupt-start: also output the pose when a start-up ZUPT advanced the state
//
// Outputs (in OUT_DIR):
//   poses.csv   frame,t_ns,state_time_s,px,py,pz,qx,qy,qz,qw   (q: JPL world->IMU coefficients ==
//               Hamilton IMU->world, as in Codex's runner; t_ns = left SOF of the frame, TSC clock)
//   health.csv  frame,t_ns,initialized,updated,n_msckf,n_slam,proc_ms
//   summary.txt counts
#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "state/State.h"
#include "utils/opencv_yaml_parse.h"
#include "utils/sensor_data.h"

#include <opencv2/core.hpp>

#include <chrono>
#include <cstdint>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr int W = 640, H = 360;

struct Frame {
  long long frame, t_ns;
};
struct Imu {
  long long t_ns;
  double g[3], a[3];
};

std::vector<std::vector<std::string>> read_csv(const std::string &path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open " + path);
  std::vector<std::vector<std::string>> rows;
  std::string line;
  std::getline(in, line); // header
  while (std::getline(in, line)) {
    std::vector<std::string> cols;
    std::stringstream ss(line);
    std::string c;
    while (std::getline(ss, c, ','))
      cols.push_back(c);
    rows.push_back(cols);
  }
  return rows;
}

struct Mapped {
  const uint8_t *data = nullptr;
  size_t size = 0;
  explicit Mapped(const std::string &path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
      throw std::runtime_error("cannot open " + path);
    struct stat st {};
    fstat(fd, &st);
    size = st.st_size;
    void *p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED)
      throw std::runtime_error("mmap failed " + path);
    data = static_cast<const uint8_t *>(p);
  }
  ~Mapped() { munmap(const_cast<uint8_t *>(data), size); }
  cv::Mat image(size_t i) const {
    return cv::Mat(H, W, CV_8UC1, const_cast<uint8_t *>(data + i * W * H)).clone();
  }
};
} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "usage: ov_replay CONFIG_YAML INPUT_DIR OUT_DIR [--include-zupt-start]\n";
    return 2;
  }
  const std::string config = argv[1], in = argv[2], out = argv[3];
  const bool include_zupt_start = argc > 4 && std::string(argv[4]) == "--include-zupt-start";
  try {
    std::vector<Frame> frames;
    for (auto &r : read_csv(in + "/frames.csv"))
      frames.push_back({std::stoll(r.at(0)), std::stoll(r.at(3))});
    std::vector<Imu> imus;
    for (auto &r : read_csv(in + "/imu.csv")) {
      Imu m{std::stoll(r.at(0)), {}, {}};
      for (int k = 0; k < 3; ++k) {
        m.g[k] = std::stod(r.at(1 + k));
        m.a[k] = std::stod(r.at(4 + k));
      }
      imus.push_back(m);
    }
    Mapped left(in + "/left_rect.u8"), right(in + "/right_rect.u8");
    if (left.size != frames.size() * W * H || right.size != frames.size() * W * H)
      throw std::runtime_error("image files do not match frames.csv");

    auto parser = std::make_shared<ov_core::YamlParser>(config);
    ov_msckf::VioManagerOptions options;
    options.print_and_load(parser);
    if (!parser->successful() || options.state_options.num_cameras != 2)
      throw std::runtime_error("expected a valid stereo estimator config");
    options.num_opencv_threads = 1;
    options.use_multi_threading_pubs = false;
    options.use_multi_threading_subs = false;
    ov_msckf::VioManager estimator(options);
    const auto state = estimator.get_state();

    std::ofstream poses(out + "/poses.csv"), health(out + "/health.csv");
    if (!poses || !health)
      throw std::runtime_error("cannot open outputs in " + out);
    poses << "frame,t_ns,state_time_s,px,py,pz,qx,qy,qz,qw\n" << std::setprecision(17);
    health << "frame,t_ns,initialized,updated,n_msckf,n_slam,proc_ms\n" << std::setprecision(9);

    double last_imu = -std::numeric_limits<double>::infinity(), last_pose = last_imu;
    std::deque<size_t> pending;
    size_t fed = 0, pose_count = 0, fi = 0, ii = 0;
    auto drain = [&] {
      while (!pending.empty()) {
        const size_t k = pending.front();
        const double t = frames[k].t_ns * 1e-9;
        if (!(t + state->_calib_dt_CAMtoIMU->value()(0) < last_imu))
          break;
        ov_core::CameraData cam;
        cam.timestamp = t;
        cam.sensor_ids = {0, 1};
        cam.images = {left.image(k), right.image(k)};
        cam.masks = {cv::Mat::zeros(H, W, CV_8UC1), cv::Mat::zeros(H, W, CV_8UC1)};
        const auto start = std::chrono::steady_clock::now();
        estimator.feed_measurement_camera(cam);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        ++fed;
        const bool initialized = estimator.initialized();
        const bool startup = include_zupt_start && estimator.initialized_time() > 0 && state->_timestamp == t;
        const bool updated = (initialized || startup) && state->_timestamp > last_pose;
        health << frames[k].frame << ',' << frames[k].t_ns << ',' << initialized << ',' << updated << ','
               << estimator.get_good_features_MSCKF().size() << ',' << estimator.get_features_SLAM().size() << ','
               << ms << '\n';
        if (updated) {
          last_pose = state->_timestamp;
          const auto p = state->_imu->pos();
          const auto q = state->_imu->quat();
          poses << frames[k].frame << ',' << frames[k].t_ns << ',' << state->_timestamp << ',' << p(0) << ',' << p(1)
                << ',' << p(2) << ',' << q(0) << ',' << q(1) << ',' << q(2) << ',' << q(3) << '\n';
          ++pose_count;
        }
        pending.pop_front();
      }
    };
    while (fi < frames.size() || ii < imus.size()) {
      const bool take_camera = fi < frames.size() && (ii >= imus.size() || frames[fi].t_ns <= imus[ii].t_ns);
      if (take_camera) {
        pending.push_back(fi++);
        if (pending.size() > 120)
          throw std::runtime_error("camera backlog: verify IMU availability and clock");
      } else {
        const Imu &m = imus[ii++];
        ov_core::ImuData d;
        d.timestamp = m.t_ns * 1e-9;
        if (!(d.timestamp > last_imu))
          throw std::runtime_error("non-increasing IMU time");
        d.wm << m.g[0], m.g[1], m.g[2];
        d.am << m.a[0], m.a[1], m.a[2];
        estimator.feed_measurement_imu(d);
        last_imu = d.timestamp;
      }
      drain();
    }
    poses.flush();
    health.flush();
    std::ofstream summary(out + "/summary.txt");
    summary << "frames=" << frames.size() << "\nfed=" << fed << "\nunfed=" << pending.size() << "\nposes=" << pose_count
            << "\nimu=" << imus.size() << '\n';
    std::cout << "frames=" << frames.size() << " fed=" << fed << " unfed=" << pending.size() << " poses=" << pose_count
              << '\n';
    // Not dropping frames is a requirement: any unfed frame is a failure.
    return poses && health && fed == frames.size() ? 0 : 3;
  } catch (const std::exception &e) {
    std::cerr << "replay failed: " << e.what() << '\n';
    return 1;
  }
}
