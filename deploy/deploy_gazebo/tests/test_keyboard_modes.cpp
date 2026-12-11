#include "keyboard_control.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using Mode = KeyboardControl::Mode;
constexpr JointVector standing{0,.8,-1.6,0, 0,.8,-1.6,0, 0,.8,-1.6,0, 0,.8,-1.6,0};
// Spinning wheels have a nonzero measured angle but zero target speed at rest.
constexpr JointVector measured{0,.73,-1.65,12, 0,.72,-1.61,-9, 0,.81,-1.6,3, 0,.82,-1.6,-4};

void check(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

JointVector sample(KeyboardControl &control, int64_t milliseconds) {
  return control.targets(milliseconds * 1000000, measured, standing);
}

void test_control_modes() {
  KeyboardControl control;
  check(control.mode() == Mode::External, "startup must preserve the external /cmd_vel interface");
  control.key('p');
  auto hold = sample(control, 0);
  check(control.mode() == Mode::Waiting && hold[1] == measured[1] && hold[3] == 0.,
        "manual policy must wait for stand-up, with zero wheel velocity");

  control.key('0');
  control.key('p');
  sample(control, 1000);
  check(sample(control, 5120)[1] == 2.5, "first stand-up hold");
  check(sample(control, 9600)[1] == 2.1, "second stand-up hold");
  sample(control, 14080);
  check(control.mode() == Mode::GetUp, "queued policy started before stand-up completed");
  sample(control, 14100);
  check(control.mode() == Mode::Manual, "queued policy did not start after stand-up");

  for (char key : std::string_view("wja")) control.key(key);
  check(control.manual_velocity() == Vec3{.1,.1,.1}, "positive velocity increments");
  for (char key : std::string_view("sld")) control.key(key);
  check(control.manual_velocity() == Vec3{}, "negative velocity increments");
  for (char key : std::string_view("sla ")) control.key(key);
  check(control.manual_velocity() == Vec3{} && control.mode() == Mode::Manual,
        "space must clear velocity and keep the manual policy active");
  control.key('n');
  check(control.mode() == Mode::Navigation, "manual to navigation");
  control.key('p');
  check(control.mode() == Mode::Manual, "navigation to manual");

  control.key('0');
  control.key('o');
  sample(control, 15000);
  sample(control, 19000);
  check(control.mode() == Mode::Wheel, "wheel control after returning to stand");
  control.key('a');
  auto wheels = sample(control, 19020);
  check(wheels[3] < 0 && wheels[7] > 0 && wheels[3] == wheels[11] && wheels[7] == wheels[15],
        "wheel mode must counter-rotate the left and right wheels for in-place yaw");
  control.key('w');
  wheels = sample(control, 19040);
  check(std::abs(wheels[3] - .4575) < 1e-9 && std::abs(wheels[7] - .1425) < 1e-9,
        "wheel differential for combined forward and yaw input");
  control.key('1');
  sample(control, 20000);
  check(control.mode() == Mode::GetDown, "start lowering");
  sample(control, 24000);
  check(control.mode() == Mode::Waiting, "lowering must return to waiting");
  control.key('r');
  check(control.manual_velocity() == Vec3{}, "reset must clear latched velocity");
}

void test_recovery(char key, Mode expected, int64_t duration_ms) {
  KeyboardControl control;
  control.key(key);
  sample(control, 0);
  control.key('0');
  sample(control, duration_ms - 20);
  check(control.mode() == expected, "recovery must finish before getting up");
  sample(control, duration_ms);
  check(control.mode() == Mode::GetUp, "queued stand-up after recovery");
  control.key('r');
  check(control.mode() == Mode::Waiting, "reset during a posture transition");
}
}  // namespace

int main() {
  try {
    test_control_modes();
    test_recovery('3', Mode::Roll, 26500);
    test_recovery('4', Mode::TBase, 38500);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
