"""Start the Nezha3 G12 controller in the nine-lane Gazebo Classic course."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from ament_index_python.resources import get_resource
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.logging import launch_config
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from lzhmine_gazebo.robot_model import make_robot_description


def start(context, share, root):
    cfg = LaunchConfiguration("cfg").perform(context)
    policy_override = LaunchConfiguration("policy_path").perform(context)
    policy_dir = root / "deploy/deploy_mujoco/nezha/policy"
    policy = ((root / Path(policy_override).expanduser()).resolve() if policy_override
              else policy_dir / f"{cfg}.pt")
    if not policy.is_file():
        raise FileNotFoundError(f"Missing exported TorchScript policy: {policy}")
    metadata = policy.with_suffix(".json")
    control = json.loads(metadata.read_text())["control_config"]

    world = share / "worlds/nezha_course.world"
    tree = ET.parse(world)
    scene = tree.getroot().find("world")
    # Model origins mark the lane starts. Collisions are offset ahead of each origin.
    lanes = {m.get("name"): m for m in scene.findall("model") if m.get("name") != "ground_plane"}
    terrain = LaunchConfiguration("terrain").perform(context)
    if terrain not in lanes:
        raise RuntimeError(f"Unknown terrain {terrain!r}. Available: {', '.join(lanes)}")
    x, y = (float(v) for v in lanes[terrain].findtext("pose").split()[:2])
    if LaunchConfiguration("gui").perform(context).lower() in ("true", "1"):
        camera = ET.SubElement(ET.SubElement(scene, "gui"), "camera", name="user_camera")
        ET.SubElement(camera, "pose").text = f"{x - 3.5} {y - 5} 3.2 0 0.42 0.76"
        world = Path(launch_config.log_dir) / "nezha_course.world"
        tree.write(world, encoding="utf-8", xml_declaration=True)

    description = make_robot_description(root / "resources/robots/urdf2.1/urdf/nezha3_description.urdf", control)
    gazebo_launch = Path(get_package_share_directory("gazebo_ros")) / "launch/gazebo.launch.py"
    gazebo = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(gazebo_launch)),
        launch_arguments={"world": str(world), "gui": LaunchConfiguration("gui"),
                          "server_required": "true", "gui_required": "true"}.items())
    state = Node(package="robot_state_publisher", executable="robot_state_publisher",
                 parameters=[{"use_sim_time": True, "robot_description": ParameterValue(description, value_type=str)}])
    policy_node = Node(package="lzhmine_gazebo", executable="g12_policy_node", output="screen",
                       parameters=[{"use_sim_time": True, "metadata_path": str(metadata),
                                    "policy_path": str(policy)}],
                       on_exit=Shutdown(reason="G12 policy node exited"))
    spawn = Node(package="gazebo_ros", executable="spawn_entity.py", output="screen",
                 arguments=["-entity", "nezha3", "-topic", "/robot_description", "-x", str(x),
                            "-y", str(y), "-z", "0.57", "-timeout", "60"],
                 on_exit=lambda event, _: [] if event.returncode == 0 else
                 [Shutdown(reason=f"Nezha3 spawn failed (exit {event.returncode})")])
    return [gazebo, state, policy_node, spawn]


def generate_launch_description():
    share = Path(get_package_share_directory("lzhmine_gazebo"))
    root = Path(get_resource("lzhmine_source_root", "lzhmine_gazebo")[0].strip())
    return LaunchDescription([
        DeclareLaunchArgument("terrain", default_value="stairs_25cm", description="Starting lane in the shared world"),
        DeclareLaunchArgument("cfg", default_value="g12_v4_20000", description="Exported policy filename without .pt"),
        DeclareLaunchArgument("policy_path", default_value="", description="TorchScript path, absolute or relative to LZHMine"),
        DeclareLaunchArgument("gui", default_value="true", choices=["true", "false"]),
        OpaqueFunction(function=start, args=[share, root]),
    ])
