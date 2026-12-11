#include "g12_policy.hpp"
#include "keyboard_control.hpp"

#include <geometry_msgs/msg/twist.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/time_synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>

#include <algorithm>
#include <cmath>

namespace {
using Imu = sensor_msgs::msg::Imu;
using Joints = sensor_msgs::msg::JointState;
using Twist = geometry_msgs::msg::Twist;
using Targets = std_msgs::msg::Float64MultiArray;
using Key = std_msgs::msg::String;
using Mode = KeyboardControl::Mode;

Vec3 projected_gravity(const geometry_msgs::msg::Quaternion &q) {
  // Rotate world [0,0,-1] into the trunk frame. The IMU gyro is already body-fixed.
  const double n = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
  if (!std::isfinite(n) || n < 1e-12) throw std::runtime_error("Invalid IMU orientation");
  return {2*(q.w*q.y - q.x*q.z)/n, -2*(q.w*q.x + q.y*q.z)/n, 2*(q.x*q.x + q.y*q.y)/n - 1};
}

class G12PolicyNode : public rclcpp::Node {
public:
  G12PolicyNode() : Node("g12_policy"), policy_(
      declare_parameter<std::string>("policy_path", ""),
      declare_parameter<std::string>("metadata_path", "")) {
    // Warm the TorchScript graph while the Gazebo plugin holds the nominal pose.
    for (int i = 0; i < 4; ++i) policy_.step({}, {0,0,-1}, {}, policy_.standing_targets(), {});
    policy_.reset();
    publisher_ = create_publisher<Targets>("/nezha/joint_targets", 1);
    commands_ = create_subscription<Twist>("/cmd_vel", 1, [this](Twist::ConstSharedPtr msg) {
      const Vec3 command = {msg->linear.x, msg->linear.y, msg->angular.z};
      if (!std::all_of(command.begin(), command.end(), [](double v){ return std::isfinite(v); })) {
        navigation_ = {};
        RCLCPP_ERROR(get_logger(), "Non-finite /cmd_vel; clearing navigation velocity");
      } else navigation_ = command;
    });
    keyboard_events_ = create_subscription<Key>("/nezha/keyboard_event", 32, [this](Key::ConstSharedPtr msg) {
      if (msg->data.size() != 1 || msg->data.find_first_of("0pon134rwsjlad ") == std::string::npos) return;
      const auto previous = keyboard_.mode();
      const char key = msg->data.front();
      keyboard_.key(key);
      if (key == 'r') navigation_ = {};
      if (previous != keyboard_.mode() || key == 'r') reset_policy();
      if ((previous == Mode::GetUp || previous == Mode::ReturnToStand) &&
          msg->data.find_first_of("pon34") != std::string::npos)
        RCLCPP_INFO(get_logger(), "Queued '%c' until standing is complete", key);
    });
    joint_sub_.subscribe(this, "/joint_states", rmw_qos_profile_sensor_data);
    imu_sub_.subscribe(this, "/imu", rmw_qos_profile_sensor_data);
    sync_ = std::make_unique<message_filters::TimeSynchronizer<Joints, Imu>>(joint_sub_, imu_sub_, 10);
    sync_->registerCallback(std::bind(&G12PolicyNode::feedback, this, std::placeholders::_1,
                                      std::placeholders::_2));
    RCLCPP_INFO(get_logger(), "Loaded %s; accepting /cmd_vel or keyboard controls",
                get_parameter("policy_path").as_string().c_str());
  }
private:
  void reset_policy() {
    active_ = false;
    policy_.reset();
  }

  void stop() {
    navigation_ = {};
    if (keyboard_.mode() != Mode::External) keyboard_.reset();
    reset_policy();
  }

  void read_joints(const Joints &joints, JointVector &q, JointVector &dq) {
    if (joints.name != previous_names_ || previous_names_.empty()) {
      const auto &names = policy_.joint_names();
      std::array<size_t,16> order;
      for (size_t i = 0; i < names.size(); ++i) {
        const auto it = std::find(joints.name.begin(), joints.name.end(), names[i]);
        if (it == joints.name.end()) throw std::runtime_error("Missing joint " + names[i]);
        order[i] = std::distance(joints.name.begin(), it);
      }
      order_ = order;
      previous_names_ = joints.name;
    }
    for (size_t i = 0; i < q.size(); ++i) {
      q[i] = joints.position.at(order_[i]);
      dq[i] = joints.velocity.at(order_[i]);
      if (!std::isfinite(q[i]) || !std::isfinite(dq[i])) throw std::runtime_error("Non-finite joint state");
    }
  }

  void feedback(const Joints::ConstSharedPtr &joints, const Imu::ConstSharedPtr &imu) {
    const int64_t stamp = rclcpp::Time(joints->header.stamp).nanoseconds();
    if (last_stamp_ >= 0 && (stamp < last_stamp_ || stamp - last_stamp_ > 250000000)) {
      stop();
      last_decision_ = -1;
    }
    last_stamp_ = stamp;
    if (last_decision_ >= 0 && stamp - last_decision_ < 20000000) return;
    last_decision_ = stamp;
    auto targets = policy_.standing_targets();
    try {
      JointVector q, dq;
      read_joints(*joints, q, dq);
      targets = keyboard_.targets(stamp, q, targets);
      const auto mode = keyboard_.mode();
      auto command = navigation_;
      bool run_policy = false;
      if (mode == Mode::External) {
        run_policy = std::any_of(command.begin(), command.end(), [](double v) { return std::abs(v) > 1e-6; });
      } else if (mode == Mode::Manual || mode == Mode::Navigation) {
        if (mode == Mode::Manual) command = keyboard_.manual_velocity();
        const double yaw_limit = mode == Mode::Manual ? 1. : .5;
        command = {std::clamp(command[0], -1., 1.), std::clamp(command[1], -.6, .6),
                   std::clamp(command[2], -yaw_limit, yaw_limit)};
        run_policy = true;
      }
      if (run_policy) {
        const auto &w = imu->angular_velocity;
        targets = policy_.step({w.x,w.y,w.z}, projected_gravity(imu->orientation), command, q, dq);
        active_ = true;
      } else if (active_) reset_policy();
    } catch (const std::exception &e) {
      stop();
      targets = policy_.standing_targets();
      RCLCPP_ERROR(get_logger(), "Resetting policy: %s", e.what());
    }
    if (reported_mode_ != keyboard_.mode()) {
      reported_mode_ = keyboard_.mode();
      RCLCPP_INFO(get_logger(), "Nezha control mode: %s", keyboard_.mode_name());
    }
    Targets msg;
    const std::string profile = keyboard_.gain_profile();
    if (!profile.empty()) {
      auto &dim = msg.layout.dim.emplace_back();
      dim.label = profile;
      dim.size = dim.stride = targets.size();
    }
    msg.data.assign(targets.begin(), targets.end());
    publisher_->publish(msg);
  }
  G12Policy policy_;
  KeyboardControl keyboard_;
  Mode reported_mode_ = Mode::External;
  Vec3 navigation_{};
  bool active_ = false;
  int64_t last_stamp_ = -1, last_decision_ = -1;
  std::array<size_t,16> order_{};
  std::vector<std::string> previous_names_;
  rclcpp::Publisher<Targets>::SharedPtr publisher_;
  rclcpp::Subscription<Twist>::SharedPtr commands_;
  rclcpp::Subscription<Key>::SharedPtr keyboard_events_;
  message_filters::Subscriber<Joints> joint_sub_;
  message_filters::Subscriber<Imu> imu_sub_;
  std::unique_ptr<message_filters::TimeSynchronizer<Joints, Imu>> sync_;
};
}  // namespace

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  try { rclcpp::spin(std::make_shared<G12PolicyNode>()); }
  catch (const std::exception &e) {
    RCLCPP_ERROR(rclcpp::get_logger("g12_policy"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
}
