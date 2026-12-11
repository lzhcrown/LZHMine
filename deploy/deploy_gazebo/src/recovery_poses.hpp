#pragma once

#include "g12_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

// Reference poses from rl_sar/models/nezha3/base.yaml. Each group is one
// leg (FL, FR, RL, RR) in hip, thigh, calf, wheel order.
class RecoveryPose {
public:
  void start(char key, const JointVector &measured) {
    if (key != '3' && key != '4') throw std::invalid_argument("Unknown Nezha recovery pose");
    poses_[0] = measured;

    if (key == '3') {
      move_seconds_ = 4.0;  // 800 reference control ticks at 5 ms
      poses_[1] = {0.0,  2.6, -2.35, 0.0,
                   1.3,  2.6, -2.39, 0.0,
                   0.0, -2.6,  2.35, 0.0,
                   1.5, -2.6,  1.81, 0.0};
      poses_[2] = poses_[1];
      poses_[2][12] = 0.0;  // RR hip
      poses_[3] = poses_[2];
      poses_[3][14] = 2.41;  // RR calf
      poses_[4] = poses_[3];
      poses_[4][6] = -1.64;  // FR calf
      poses_[5] = poses_[4];
      poses_[5][4] = 0.0;  // FR hip
      poses_[5][14] = 2.35;
    } else {
      move_seconds_ = 6.0;  // 1200 reference control ticks at 5 ms
      poses_[1] = {0.0,  2.6, -1.60, 0.0,
                   0.0,  2.6, -2.45, 0.0,
                   0.0, -2.6,  2.45, 0.0,
                   0.0, -2.6,  1.70, 0.0};
      for (std::size_t i = 0; i < measured.size(); i += 4) poses_[1][i] = measured[i];
      poses_[2] = poses_[1];
      poses_[2][0] = poses_[2][12] = 0.0;  // FL/RR hips move first
      poses_[3] = poses_[2];
      poses_[3][2] = -2.45;
      poses_[3][14] = 2.45;
      poses_[4] = poses_[3];
      poses_[4][6] = -1.7;
      poses_[4][10] = 1.6;
      poses_[5] = poses_[4];
      poses_[5][4] = poses_[5][8] = 0.0;  // FR/RL hips move second
    }
    poses_[6] = { 0.1, 2.5, -2.4, 0.0,
                 -0.1, 2.5, -2.4, 0.0,
                  0.1, 2.5, -2.4, 0.0,
                 -0.1, 2.5, -2.4, 0.0};
  }

  bool finished(double elapsed_seconds) const {
    return elapsed_seconds >= 6 * move_seconds_ + 5 * hold_seconds_;
  }

  JointVector sample(double elapsed_seconds) const {
    if (finished(elapsed_seconds)) return poses_.back();
    const double elapsed = std::max(0.0, elapsed_seconds);
    const double period = move_seconds_ + hold_seconds_;
    const auto phase = static_cast<std::size_t>(elapsed / period);
    const double fraction = std::min(1.0, (elapsed - phase * period) / move_seconds_);
    const double weight = 0.5 * (1.0 - std::cos(3.14159265358979323846 * fraction));
    // The reference joint controller clips the interpolated setpoint before
    // applying PD. Both Nezha3 URDFs have the same hip/thigh/calf limits.
    constexpr std::array<double, 3> lower{-0.6, -0.3, -2.5};
    constexpr std::array<double, 3> upper{0.6, 2.6, -0.7};
    JointVector result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
      const auto part = i % 4;
      if (part == 3) continue;  // wheel velocity target is zero throughout
      const auto from = poses_[phase][i];
      const auto to = poses_[phase + 1][i];
      result[i] = std::clamp(from + weight * (to - from), lower[part], upper[part]);
    }
    return result;
  }

private:
  static constexpr double hold_seconds_ = 0.5;
  double move_seconds_ = 4.0;
  std::array<JointVector, 7> poses_{};
};
