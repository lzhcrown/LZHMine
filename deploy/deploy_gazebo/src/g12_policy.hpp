#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

// G12 uses three leg position targets and one wheel velocity target per leg.
using JointVector = std::array<double, 16>;
using Vec3 = std::array<double, 3>;

class G12Policy {
public:
  G12Policy(const std::string &policy_path, const std::string &metadata_path);
  ~G12Policy();
  const std::vector<std::string> &joint_names() const;
  JointVector standing_targets() const;
  void reset();
  JointVector step(const Vec3 &angular_velocity, const Vec3 &gravity_body,
                   const Vec3 &command, const JointVector &position, const JointVector &velocity);
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
