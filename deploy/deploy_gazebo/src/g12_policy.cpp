#include "g12_policy.hpp"

#include <ATen/Parallel.h>
#include <torch/script.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace {
const std::array<std::string, 7> names = {
  "base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos",
  "joint_vel", "actions", "height_command"};
const std::vector<int> wheels = {3, 7, 11, 15};

void require(bool test, const std::string &field) {
  if (!test) throw std::runtime_error("Incompatible G12 policy or sensor value: " + field);
}

template<std::size_t N>
torch::Tensor signal(const std::array<double, N> &data) {
  return torch::tensor(std::vector<float>(data.begin(), data.end()));
}
}  // namespace

struct G12Policy::Impl {
  Impl(const std::string &path, const std::string &metadata_path) : model(torch::jit::load(path, torch::kCPU)) {
    at::set_num_threads(1);
    model.eval();
    const auto method = [&](const char *name) { return model.get_method(name)({}); };
    require(method("get_architecture").toStringRef() == "nezha_moe_cts" &&
            !method("get_student_frozen_terrain").toBool(), "proprioceptive CTS student");
    require(method("get_num_actions").toInt() == 16, "action count");
    const auto obs = YAML::Load(method("get_observation_config_json").toStringRef());
    const auto ctl = YAML::Load(method("get_control_config_json").toStringRef());
    require(obs["history_length"].as<int>() == 4 && obs["history_layout"].as<std::string>() == "term_major"
            && obs["history_order"].as<std::string>() == "oldest_first", "history layout");
    if (const auto height_spec = obs["height_command"]) {
      const auto range = height_spec["range_m"].as<std::vector<float>>();
      const auto height = height_spec["default_m"].as<float>();
      require(range.size() == 2 && range[0] < range[1] && height >= range[0] && height <= range[1],
              "height command");
      height_command = torch::tensor({(2 * height - range[0] - range[1]) / (range[1] - range[0])});
      dims.push_back(1);
    }
    require(method("get_num_actor_obs").toInt() == 4 * std::accumulate(dims.begin(), dims.end(), int64_t{0}),
            "observation dimensions");
    require(obs["wheel_indices"].as<std::vector<int>>() == wheels &&
            ctl["wheel_indices"].as<std::vector<int>>() == wheels, "wheel order");
    joint_names = ctl["joint_names"].as<std::vector<std::string>>();
    std::vector<std::string> expected_names;
    for (const auto *leg : {"FL", "FR", "RL", "RR"})
      for (const auto *part : {"hip", "thigh", "calf", "foot"})
        expected_names.push_back(std::string(leg) + "_" + part + "_joint");
    require(joint_names == expected_names, "joint order");
    std::vector<float> low, high, scale;
    const auto terms = obs["proprioceptive_terms"];
    require(terms.size() == dims.size(), "observation term count");
    for (size_t i = 0; i < dims.size(); ++i) {
      const auto t = terms[i];
      require(t["name"].as<std::string>() == names[i] && t["dim"].as<int>() == dims[i], names[i]);
      const auto clip = t["clip"].as<std::vector<float>>();
      require(clip.size() == 2 && clip[0] <= clip[1], names[i] + " clip");
      low.insert(low.end(), dims[i], clip[0]);
      high.insert(high.end(), dims[i], clip[1]);
      if (t["scale"].IsScalar()) scale.insert(scale.end(), dims[i], t["scale"].as<float>());
      else {
        const auto s = t["scale"].as<std::vector<float>>();
        require(s.size() == static_cast<size_t>(dims[i]), names[i] + " scale");
        scale.insert(scale.end(), s.begin(), s.end());
      }
    }
    lower = torch::tensor(low); upper = torch::tensor(high); scales = torch::tensor(scale);
    default_q = torch::tensor(ctl["default_dof_pos"].as<std::vector<float>>());
    require(default_q.numel() == 16 && std::abs(ctl["control_dt"].as<double>() - .02) < 1e-6,
            "default positions / control period");
    for (size_t i = 0; i < standing.size(); ++i)
      standing[i] = i % 4 == 3 ? 0.0 : default_q[i].item<float>();
    leg_scale = ctl["action_scale"].as<float>();
    wheel_scale = ctl["wheel_velocity_scale"].as<float>();
    clip_action = ctl["clip_actions"].as<float>();
    require(leg_scale > 0 && wheel_scale > 0 && clip_action > 0, "action limits");
    const auto sidecar = YAML::LoadFile(metadata_path)["control_config"];
    require(sidecar["joint_names"].as<std::vector<std::string>>() == joint_names &&
            sidecar["wheel_indices"].as<std::vector<int>>() == wheels, "exported joint order");
    for (const char *field : {"default_dof_pos", "p_gains", "d_gains", "torque_limits"}) {
      auto configured = torch::tensor(sidecar[field].as<std::vector<float>>());
      auto exported = torch::tensor(ctl[field].as<std::vector<float>>());
      require(configured.sizes() == exported.sizes() && torch::allclose(configured, exported), field);
    }
    previous = torch::zeros({16});
  }
  torch::jit::Module model;
  std::vector<std::string> joint_names;
  JointVector standing{};
  float leg_scale, wheel_scale, clip_action;
  std::vector<int64_t> dims{3, 3, 3, 16, 16, 16};
  // Policies trained without a height command concatenate only the six base terms.
  torch::Tensor height_command = torch::empty({0}, torch::kFloat32);
  torch::Tensor lower, upper, scales, default_q, previous, history;
};

G12Policy::G12Policy(const std::string &path, const std::string &metadata) : impl_(new Impl(path, metadata)) {}
G12Policy::~G12Policy() = default;
const std::vector<std::string> &G12Policy::joint_names() const { return impl_->joint_names; }
JointVector G12Policy::standing_targets() const { return impl_->standing; }
void G12Policy::reset() {
  c10::InferenceMode guard;
  impl_->history = torch::Tensor();
  impl_->previous.zero_();
}

JointVector G12Policy::step(const Vec3 &angular, const Vec3 &gravity, const Vec3 &command,
                            const JointVector &q, const JointVector &dq) {
  c10::InferenceMode guard;
  auto &p = *impl_;
  auto relative = signal(q) - p.default_q;
  for (int wheel : wheels) relative[wheel] = 0;
  auto raw = torch::cat({signal(angular), signal(gravity), signal(command), relative,
                         signal(dq), p.previous, p.height_command});
  require(raw.isfinite().all().item<bool>(), "non-finite observation");
  auto frame = torch::minimum(torch::maximum(raw, p.lower), p.upper) * p.scales;
  if (p.history.defined()) p.history = torch::cat({p.history.slice(0,1), frame.unsqueeze(0)});
  else p.history = frame.repeat({4,1});
  auto terms = p.history.split_with_sizes(p.dims, 1);
  for (auto &term : terms) term = term.reshape({-1});
  auto action = p.model.forward({torch::cat(terms).reshape({1,-1})}).toTensor();
  require(action.sizes() == torch::IntArrayRef({1,16}) && action.isfinite().all().item<bool>(),
          "non-finite or malformed actions");
  // The history input for the next decision is the clipped, unscaled action.
  p.previous = action.reshape({16}).clamp(-p.clip_action, p.clip_action).contiguous().clone();
  JointVector targets = p.standing;
  const auto *values = p.previous.data_ptr<float>();
  for (size_t i = 0; i < targets.size(); ++i)
    targets[i] += values[i] * (i % 4 == 3 ? p.wheel_scale : p.leg_scale);
  return targets;
}
