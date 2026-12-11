// Low-level G12 position/velocity control at Gazebo's physics timestep.
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_srvs/srv/trigger.hpp>

namespace nezha
{
using JointState = sensor_msgs::msg::JointState;
using Imu = sensor_msgs::msg::Imu;
using Targets = std_msgs::msg::Float64MultiArray;
using SimTime = gazebo::common::Time;
using Trigger = std_srvs::srv::Trigger;
constexpr size_t kNumJoints = 16;
using Command = std::array<double, kNumJoints>;
enum class Gains {Policy, FixedPose, Wheel, Waiting};

Gains target_gains(const Targets &message)
{
  if (!message.layout.dim.empty()) {
    const auto &mode = message.layout.dim.front().label;
    if (mode == "fixed_pose") return Gains::FixedPose;
    if (mode == "wheel") return Gains::Wheel;
    if (mode == "waiting") return Gains::Waiting;
  }
  return Gains::Policy;
}

struct Motor
{
  gazebo::physics::JointPtr joint;
  bool wheel;
  double home, kp, kd, limit;
};

class GazeboPD : public gazebo::ModelPlugin
{
public:
  void Load(gazebo::physics::ModelPtr model, sdf::ElementPtr sdf) override
  {
    model_ = model;
    spawn_pose_ = model->WorldPose();
    trunk_ = model->GetLink("trunk");
    if (!trunk_) {
      throw std::runtime_error("G12 requires the Nezha3 trunk link");
    }
    size_t i = 0;
    auto element = sdf->HasElement("actuator") ? sdf->GetElement("actuator") : nullptr;
    for (; element; element = element->GetNextElement("actuator")) {
      if (i >= kNumJoints) {
        throw std::runtime_error("Unexpected extra G12 joint");
      }
      const auto name = element->Get<std::string>("joint_name");
      auto &m = motors_[i++];
      m = {model->GetJoint(name), element->Get<bool>("wheel"),
           element->Get<double>("default_position"), element->Get<double>("kp"),
           element->Get<double>("kd"), element->Get<double>("effort_limit")};
      if (!m.joint || !(m.limit > 0.) || m.kp < 0. || m.kd < 0.) {
        throw std::runtime_error("Invalid G12 joint or gains: " + name);
      }
      joint_state_.name.push_back(name);
    }
    if (i != kNumJoints) {
      throw std::runtime_error("G12 requires 16 joints in policy order");
    }
    joint_state_.position.resize(kNumJoints);
    joint_state_.velocity.resize(kNumJoints);
    joint_state_.effort.resize(kNumJoints);
    imu_.header.frame_id = "trunk";
    node_ = gazebo_ros::Node::Get(sdf);
    joint_pub_ = node_->create_publisher<JointState>("joint_states", rclcpp::SensorDataQoS());
    imu_pub_ = node_->create_publisher<Imu>("imu", rclcpp::SensorDataQoS());
    targets_sub_ = node_->create_subscription<Targets>(
      "nezha/joint_targets", rclcpp::QoS(1),
      [this](const Targets::ConstSharedPtr msg) {
        if (msg->data.size() != kNumJoints ||
            !std::all_of(msg->data.begin(), msg->data.end(), [](double v) { return std::isfinite(v); })) {
          return;
        }
        std::lock_guard<std::mutex> lock(command_mutex_);
        std::copy(msg->data.begin(), msg->data.end(), pending_.begin());
        pending_gains_ = target_gains(*msg);
        have_pending_ = true;
      });
    Reset();
    pause_service_ = node_->create_service<Trigger>(
      "nezha/toggle_pause", [this](const Trigger::Request::SharedPtr, Trigger::Response::SharedPtr response) {
        const auto world = model_->GetWorld();
        const bool pause = !world->IsPaused();
        world->SetPaused(pause);
        response->success = true;
        response->message = pause ? "Gazebo paused" : "Gazebo running";
      });
    reset_service_ = node_->create_service<Trigger>(
      "nezha/reset_robot", [this](const Trigger::Request::SharedPtr, Trigger::Response::SharedPtr response) {
        const auto physics = model_->GetWorld()->Physics();
        boost::recursive_mutex::scoped_lock lock(*physics->GetPhysicsUpdateMutex());
        model_->ResetPhysicsStates();
        Reset();
        auto pose = spawn_pose_;
        pose.Pos().Z(1.0);  // The reference keyboard reset releases the robot from 1 m.
        model_->SetWorldPose(pose);
        response->success = true;
        response->message = "Robot reset to the selected lane";
      });
    connection_ = gazebo::event::Events::ConnectWorldUpdateBegin(
      std::bind(&GazeboPD::Update, this, std::placeholders::_1));
  }

  void Reset() override
  {
    const auto physics = model_->GetWorld()->Physics();
    boost::recursive_mutex::scoped_lock physics_lock(*physics->GetPhysicsUpdateMutex());
    std::lock_guard<std::mutex> lock(command_mutex_);
    for (size_t i = 0; i < motors_.size(); ++i) {
      const auto &m = motors_[i];
      m.joint->SetPosition(0, m.home);
      m.joint->SetVelocity(0, 0.);
      home_command_[i] = m.wheel ? 0. : m.home;
    }
    targets_ = home_command_;
    gains_ = Gains::Policy;
    have_pending_ = active_ = false;
    next_feedback_ = SimTime::Zero;
  }

private:
  void Update(const gazebo::common::UpdateInfo &info)
  {
    const auto physics = model_->GetWorld()->Physics();
    boost::recursive_mutex::scoped_lock physics_lock(*physics->GetPhysicsUpdateMutex());
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      if (have_pending_) {
        targets_ = pending_;
        gains_ = pending_gains_;
        have_pending_ = false;
        active_ = true;
        last_command_ = info.simTime;
      }
    }
    if (active_ && info.simTime - last_command_ > SimTime(0, 250000000)) {
      targets_ = home_command_;
      gains_ = Gains::Policy;
      active_ = false;
    }
    for (size_t i = 0; i < motors_.size(); ++i) {
      const auto &m = motors_[i];
      const double q = m.joint->Position(0), dq = m.joint->GetVelocity(0);
      // Fixed postures use the reference Nezha3 base.yaml gains in hip/thigh/calf/wheel order.
      constexpr std::array<double, 4> fixed_kp{800., 800., 1000., 0.};
      constexpr std::array<double, 4> fixed_kd{1., 1., 5., 1.};
      const bool fixed = gains_ == Gains::FixedPose || (gains_ == Gains::Wheel && !m.wheel);
      const double kp = fixed ? fixed_kp[i % 4] : m.kp;
      const double kd = fixed ? fixed_kd[i % 4] : m.kd;
      const double u = gains_ == Gains::Waiting ? -4. * dq :
        (m.wheel ? kd * (targets_[i] - dq) : kp * (targets_[i] - q) - kd * dq);
      const double torque = std::clamp(u, -m.limit, m.limit);
      m.joint->SetForce(0, torque);
      joint_state_.position[i] = q;
      joint_state_.velocity[i] = dq;
      joint_state_.effort[i] = torque;
    }
    if (info.simTime < next_feedback_) {
      return;
    }
    next_feedback_ = info.simTime + SimTime(0, 5000000);  // 200 Hz at a 1 or 5 ms physics step
    joint_state_.header.stamp.sec = info.simTime.sec;
    joint_state_.header.stamp.nanosec = info.simTime.nsec;
    imu_.header.stamp = joint_state_.header.stamp;
    const auto rotation = trunk_->WorldPose().Rot();
    const auto gyro = trunk_->RelativeAngularVel();
    const auto accel = rotation.RotateVectorReverse(trunk_->WorldLinearAccel() - trunk_->GetWorld()->Gravity());
    imu_.orientation.x = rotation.X();
    imu_.orientation.y = rotation.Y();
    imu_.orientation.z = rotation.Z();
    imu_.orientation.w = rotation.W();
    imu_.angular_velocity.x = gyro.X();
    imu_.angular_velocity.y = gyro.Y();
    imu_.angular_velocity.z = gyro.Z();
    imu_.linear_acceleration.x = accel.X();
    imu_.linear_acceleration.y = accel.Y();
    imu_.linear_acceleration.z = accel.Z();
    imu_pub_->publish(imu_);
    joint_pub_->publish(joint_state_);
  }

  std::array<Motor, kNumJoints> motors_{};
  Command pending_{}, targets_{}, home_command_{};
  Gains gains_{Gains::Policy}, pending_gains_{Gains::Policy};
  bool have_pending_{false}, active_{false};
  std::mutex command_mutex_;
  SimTime last_command_, next_feedback_;
  JointState joint_state_;
  Imu imu_;
  gazebo::physics::ModelPtr model_;
  ignition::math::Pose3d spawn_pose_;
  gazebo::physics::LinkPtr trunk_;
  gazebo_ros::Node::SharedPtr node_;
  rclcpp::Publisher<JointState>::SharedPtr joint_pub_;
  rclcpp::Publisher<Imu>::SharedPtr imu_pub_;
  rclcpp::Subscription<Targets>::SharedPtr targets_sub_;
  rclcpp::Service<Trigger>::SharedPtr pause_service_, reset_service_;
  gazebo::event::ConnectionPtr connection_;
};

GZ_REGISTER_MODEL_PLUGIN(GazeboPD)
}  // namespace nezha
