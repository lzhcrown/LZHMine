#pragma once

#include "recovery_poses.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

// Modes are advanced by synchronized Gazebo feedback, so a paused world also
// pauses posture interpolation and policy history.
class KeyboardControl {
public:
  enum class Mode { External, Waiting, GetUp, Stand, Manual, Navigation, Wheel,
                    GetDown, ReturnToStand, Roll, TBase };

  Mode mode() const { return mode_; }
  Vec3 manual_velocity() const { return {0.1 * ticks_[0], 0.1 * ticks_[1], 0.1 * ticks_[2]}; }
  const char *mode_name() const {
    switch (mode_) {
      case Mode::External: return "external /cmd_vel";
      case Mode::Waiting: return "waiting";
      case Mode::GetUp: return "getting up";
      case Mode::Stand: return "standing";
      case Mode::Manual: return "manual policy";
      case Mode::Navigation: return "navigation policy";
      case Mode::Wheel: return "wheel";
      case Mode::GetDown: return "getting down";
      case Mode::ReturnToStand: return "returning to stand";
      case Mode::Roll: return "roll";
      case Mode::TBase: return "T-base";
    }
    return "unknown";
  }

  void reset() {
    ticks_ = {};
    enter(Mode::Waiting);
  }

  void key(char key) {
    if (key == 'r') { reset(); return; }
    if (mode_ == Mode::External) enter(Mode::Waiting);
    switch (key) {
      case 'w': ++ticks_[0]; return;
      case 's': --ticks_[0]; return;
      case 'j': ++ticks_[1]; return;
      case 'l': --ticks_[1]; return;
      case 'a': ++ticks_[2]; return;
      case 'd': --ticks_[2]; return;
      case ' ': ticks_ = {}; return;
      case '0':
        if (mode_ == Mode::Manual || mode_ == Mode::Navigation) enter(Mode::ReturnToStand);
        else if (mode_ == Mode::Roll || mode_ == Mode::TBase) next_ = Mode::GetUp;
        else if (mode_ == Mode::GetUp || mode_ == Mode::ReturnToStand) next_ = Mode::Stand;
        else if (mode_ != Mode::Stand) enter(Mode::GetUp);
        return;
      case '1':
        if (mode_ != Mode::Waiting && mode_ != Mode::Roll && mode_ != Mode::TBase &&
            mode_ != Mode::GetDown) enter(Mode::GetDown);
        return;
      case '3': request_motion(Mode::Roll); return;
      case '4': request_motion(Mode::TBase); return;
      case 'p': request_motion(Mode::Manual); return;
      case 'n': request_motion(Mode::Navigation); return;
      case 'o': request_motion(Mode::Wheel); return;
    }
  }

  // Sample the active posture. On a transition to a learned mode the caller
  // can use the policy output immediately, including when velocity is zero.
  JointVector targets(int64_t stamp, const JointVector &measured, const JointVector &standing) {
    if (start_stamp_ < 0) {
      start_stamp_ = stamp;
      start_q_ = measured;
      for (size_t i = 3; i < start_q_.size(); i += 4) start_q_[i] = 0.;
      if (mode_ == Mode::Roll || mode_ == Mode::TBase)
        recovery_.start(mode_ == Mode::Roll ? '3' : '4', start_q_);
    }
    const double elapsed = (stamp - start_stamp_) * 1e-9;
    switch (mode_) {
      case Mode::GetUp:
        if (elapsed < 4.3) return interpolate(start_q_, folded, elapsed / 4.);
        if (elapsed < 9.1) return interpolate(folded, halfway, (elapsed - 4.3) / 4.);
        if (elapsed < 13.1) return interpolate(halfway, standing, (elapsed - 9.1) / 4.);
        enter(next_);
        return targets(stamp, measured, standing);
      case Mode::ReturnToStand:
        if (elapsed < 4.) return interpolate(start_q_, standing, elapsed / 4., false);
        enter(next_);
        return targets(stamp, measured, standing);
      case Mode::GetDown:
        if (elapsed < 4.) return interpolate(start_q_, folded, elapsed / 4.);
        enter(Mode::Waiting);
        return targets(stamp, measured, standing);
      case Mode::Roll:
      case Mode::TBase:
        if (next_ == Mode::GetUp && recovery_.finished(elapsed)) {
          enter(Mode::GetUp);
          return targets(stamp, measured, standing);
        }
        return recovery_.sample(elapsed);
      case Mode::Waiting: {
        auto hold = measured;
        for (size_t i = 3; i < hold.size(); i += 4) hold[i] = 0.;
        return hold;
      }
      case Mode::Wheel: {
        const auto velocity = manual_velocity();
        const double linear = 3. * velocity[0], angular = 4.5 * velocity[2];
        const double turn = linear == 0. ? -angular : angular * 0.7 / 2.;
        auto wheels = standing;
        wheels[3] = wheels[11] = linear + turn;
        wheels[7] = wheels[15] = linear - turn;
        return wheels;
      }
      default: return standing;
    }
  }

  const char *gain_profile() const {
    switch (mode_) {
      case Mode::Waiting: return "waiting";
      case Mode::Wheel: return "wheel";
      case Mode::GetUp: case Mode::Stand: case Mode::GetDown:
      case Mode::Roll: case Mode::TBase: case Mode::ReturnToStand: return "fixed_pose";
      default: return "";
    }
  }

private:
  void request_motion(Mode requested) {
    const bool recovery = requested == Mode::Roll || requested == Mode::TBase;
    const bool policy_switch = (mode_ == Mode::Manual || mode_ == Mode::Navigation) &&
                               (requested == Mode::Manual || requested == Mode::Navigation);
    if (mode_ == Mode::Stand || (mode_ == Mode::Waiting && recovery) || policy_switch) {
      if (mode_ != requested) enter(requested);
    } else if (mode_ == Mode::GetUp || mode_ == Mode::ReturnToStand) next_ = requested;
  }

  void enter(Mode mode) {
    mode_ = mode;
    next_ = Mode::Stand;
    start_stamp_ = -1;
  }

  static JointVector interpolate(const JointVector &from, const JointVector &to,
                                 double progress, bool cosine = true) {
    double fraction = std::clamp(progress, 0., 1.);
    if (cosine) fraction = (1. - std::cos(3.141592653589793 * fraction)) / 2.;
    JointVector result;
    for (size_t i = 0; i < result.size(); ++i) result[i] = from[i] + fraction * (to[i] - from[i]);
    return result;
  }

  // Nezha3 G12 home_dof_pos and home_dof_pos1 in FL, FR, RL, RR order.
  static constexpr JointVector folded{.1,2.5,-2.4,0, -.1,2.5,-2.4,0, .1,2.5,-2.4,0, -.1,2.5,-2.4,0};
  static constexpr JointVector halfway{0,2.1,-2.4,0, 0,2.1,-2.4,0, 0,2.1,-2.4,0, 0,2.1,-2.4,0};
  std::array<int64_t,3> ticks_{};
  Mode mode_ = Mode::External, next_ = Mode::Stand;
  int64_t start_stamp_ = -1;
  JointVector start_q_{};
  RecoveryPose recovery_;
};
