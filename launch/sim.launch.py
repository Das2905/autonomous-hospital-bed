"""The hospital with the autonomous bed in Gazebo, bridged to ROS 2.

    ./run.sh ros2 launch launch/sim.launch.py [gui:=true|false] [rviz:=false] [x:=.. y:=.. yaw:=..]

* the robot (URDF from description/urdf.py, converted with `gz sdf -p`) is written into a copy of the world,
  out/hospital_run.sdf (no spawn service: the server loads both in one go), parked in the bed store A1;
* Gazebo server (+ GUI), models from worlds/models (GZ_SIM_RESOURCE_PATH);
* robot_state_publisher; /clock on a bridge of its own (behind camera images it arrives late and in bursts);
  sensors, odometry, TF, joint states and cmd_vel on a second bridge;
* task/scan_merger.py: /lidar_front/scan + /lidar_rear/scan -> /scan (360 deg, frame base_scan).
"""
import os, subprocess, sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "description")); sys.path.insert(0, os.path.join(ROOT, "task"))
from urdf import urdf  # noqa: E402
from hospital import HOME  # noqa: E402  (the bed store, as in the CAD)


def robot_world(world, pose):
    """Write the URDF and a copy of the world with the bed in it; returns (urdf text, world path)."""
    desc = urdf()
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    urdf_path = os.path.join(ROOT, "out", "hospital_bed.urdf"); open(urdf_path, "w").write(desc)
    model = subprocess.run(["gz", "sdf", "-p", urdf_path], capture_output=True, text=True, check=True).stdout
    model = model[model.index("<model"):model.rindex("</model>") + len("</model>")]
    model = model.replace("<model name='hospital_bed'>",
                          f"<model name='hospital_bed'><pose>{pose[0]} {pose[1]} 0.002 0 0 {pose[2]}</pose>", 1)
    txt = open(world).read(); k = txt.rindex("</world>")
    path = os.path.join(ROOT, "out", "hospital_run.sdf")
    open(path, "w").write(txt[:k] + model + "\n" + txt[k:])
    return desc, path


def setup(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)          # noqa: E731
    pose = tuple(float(arg(n)) if arg(n) else d for n, d in zip(("x", "y", "yaw"), HOME))
    desc, world_run = robot_world(os.path.join(ROOT, arg("world")), pose)
    acts = [SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.join(ROOT, "worlds", "models")),
            ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "-v", "2", world_run], output="screen", name="gz_server")]
    if arg("gui").lower() == "true":
        acts.append(ExecuteProcess(cmd=["gz", "sim", "-g", "-v", "1"], output="log", name="gz_gui"))
    sim = {"use_sim_time": True}
    acts.append(Node(package="robot_state_publisher", executable="robot_state_publisher", output="log",
                     parameters=[{"robot_description": desc, **sim}]))
    acts.append(Node(package="ros_gz_bridge", executable="parameter_bridge", name="clock_bridge", output="log",
                     parameters=[sim], arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]))
    acts.append(Node(package="ros_gz_bridge", executable="parameter_bridge", name="sensor_bridge", output="log",
                     parameters=[sim],
                     arguments=["/lidar_front/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                                "/lidar_rear/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                                "/camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
                                "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                                "/camera/depth/image@sensor_msgs/msg/Image[gz.msgs.Image",
                                "/camera/depth/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                                "/camera_rear/image@sensor_msgs/msg/Image[gz.msgs.Image",
                                "/camera_rear/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                                "/camera_rear/depth/image@sensor_msgs/msg/Image[gz.msgs.Image",
                                "/camera_rear/depth/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                                "/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
                                "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                                "/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
                                "/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
                                "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist"],
                     remappings=[("/joint_states", "/joint_states")]))
    acts.append(ExecuteProcess(cmd=[sys.executable, os.path.join(ROOT, "task", "scan_merger.py")], output="screen",
                               name="scan_merger"))
    if arg("rviz").lower() == "true":
        acts.append(Node(package="rviz2", executable="rviz2", output="log", parameters=[sim],
                         arguments=["-d", os.path.join(ROOT, "config", "bed.rviz")]))
    return acts


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("world", default_value="worlds/hospital.sdf"),
        DeclareLaunchArgument("x", default_value=""), DeclareLaunchArgument("y", default_value=""),
        DeclareLaunchArgument("yaw", default_value=""),
        OpaqueFunction(function=setup),
    ])
