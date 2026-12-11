#!/usr/bin/python3
"""Interactive ROS 2 keyboard controller for the Nezha Gazebo simulation."""

import os
import select
import sys
import termios
import tty
from contextlib import contextmanager


POLICY_KEYS = frozenset("0pon134wsjlad ")
HELP = """Nezha Gazebo 键盘控制（使用小写，无需回车确认）
0 起立    p 手动策略    o 轮式    n 导航（/cmd_vel）    1 趴下
3 翻滚    4 TBase
w / s 前进、后退    j / l 左移、右移    a / d 左转、右转
每按一次，线速度指令增减 0.1 m/s，转向指令增减 0.1 rad/s。
空格 清零手动速度    r 复位    回车 暂停或继续    Ctrl+C 退出键盘节点"""


@contextmanager
def keyboard_terminal(fd):
    original = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, original)


def read_key(fd):
    """Read one key without buffering. Consume a function key as one input."""
    if not select.select([fd], [], [], 0.1)[0]:
        return None
    key = os.read(fd, 1)
    if key == b"\x1b" and select.select([fd], [], [], 0.03)[0]:
        if os.read(fd, 1) in (b"[", b"O"):
            # CSI/SS3 sequences may contain digits that are robot commands.
            while select.select([fd], [], [], 0.03)[0]:
                char = os.read(fd, 1)
                if not char or b"@" <= char <= b"~":
                    break
    return "\n" if key == b"\r" else key.decode("ascii", errors="replace")


def call_gazebo_service(node, client):
    import rclpy
    from std_srvs.srv import Trigger

    if not client.wait_for_service(timeout_sec=1.0):
        node.get_logger().warning(f"Gazebo 服务未就绪 {client.srv_name}")
        return False
    response = client.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, response, timeout_sec=5.0)
    if not response.done():
        node.get_logger().warning(f"等待 Gazebo 服务响应超时 {client.srv_name}")
        return False
    result = response.result()
    if result.success:
        node.get_logger().info(result.message)
    else:
        node.get_logger().warning(result.message)
    return result.success


def control_loop(node, fd):
    import rclpy
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    events = node.create_publisher(String, "/nezha/keyboard_event", 10)
    pause = node.create_client(Trigger, "/nezha/toggle_pause")
    reset = node.create_client(Trigger, "/nezha/reset_robot")
    with keyboard_terminal(fd):
        print(HELP, flush=True)
        while rclpy.ok():
            key = read_key(fd)
            if key is None:
                continue
            if key in ("", "\x03", "\x04"):
                break
            if key == "\n":
                call_gazebo_service(node, pause)
                continue
            if key not in POLICY_KEYS and key != "r":
                node.get_logger().info(f"未识别的按键 {key!r}")
                continue
            if not events.get_subscription_count():
                node.get_logger().warning("等待 Gazebo 策略节点连接，请连接后重新按键")
                continue
            if key == "r" and not call_gazebo_service(node, reset):
                continue
            events.publish(String(data=key))


def main():
    if not sys.stdin.isatty():
        print("请在单独的交互式终端运行 ros2 run lzhmine_gazebo keyboard_control", file=sys.stderr)
        return 1

    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init()
    node = rclpy.create_node("nezha_keyboard")
    try:
        control_loop(node, sys.stdin.fileno())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
