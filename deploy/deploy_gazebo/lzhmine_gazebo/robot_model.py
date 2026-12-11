"""Attach the exported G12 controller to LZHMine's Nezha3 training URDF."""
from pathlib import Path
from xml.etree import ElementTree as ET


def make_robot_description(urdf_path, control):
    urdf_path = Path(urdf_path).resolve()
    robot = ET.parse(urdf_path).getroot()
    # Gazebo receives XML on /robot_description and has no URDF directory to
    # resolve the training model's ../meshes references against.
    for mesh in robot.iter("mesh"):
        local_mesh = (urdf_path.parent / mesh.attrib["filename"]).resolve()
        if not local_mesh.is_file():
            raise FileNotFoundError(local_mesh)
        mesh.set("filename", local_mesh.as_uri())

    plugin = ET.SubElement(ET.SubElement(robot, "gazebo"), "plugin",
                           name="nezha_gazebo_pd", filename="libnezha_gazebo_pd.so")
    dofs = control["joint_names"]
    active = {j.get("name") for j in robot.findall("joint")
              if j.get("type") in ("revolute", "continuous")}
    if len(dofs) != 16 or set(dofs) != active:
        raise ValueError("The 16 configured motor names must match the Nezha3 URDF")
    wheels = set(control["wheel_indices"])
    if {dofs[i] for i in wheels} != {j for j in active if j.endswith("_foot_joint")}:
        raise ValueError("Wheel indices in the G12 configuration must identify all four wheels")
    for field in ("default_dof_pos", "p_gains", "d_gains", "torque_limits"):
        if len(control[field]) != len(dofs):
            raise ValueError(f"{field} must have one entry per joint")
    for i, joint_name in enumerate(dofs):
        actuator = ET.SubElement(plugin, "actuator")
        for key, value in (
            ("joint_name", joint_name),
            ("wheel", "true" if i in wheels else "false"),
            ("default_position", control["default_dof_pos"][i]),
            ("kp", control["p_gains"][i]),
            ("kd", control["d_gains"][i]),
            ("effort_limit", control["torque_limits"][i]),
        ):
            ET.SubElement(actuator, key).text = str(value)
    return ET.tostring(robot, encoding="unicode")
