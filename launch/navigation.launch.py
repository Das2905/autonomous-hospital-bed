"""Navigation: the simulation with the saved map, AMCL and Nav2 (config/nav2.yaml).

    ./run.sh ros2 launch launch/navigation.launch.py [gui:=false] [rviz:=false] [map:=maps/hospital.yaml]
                                                     [x:=.. y:=.. yaw:=..]      (start pose, world frame)

* launch/sim.launch.py (Gazebo + bridges + merged /scan), the bed parked in the bed store unless x/y/yaw are given;
* nav2_bringup localization_launch.py: map_server + AMCL, which starts at the bed's start pose: the map frame is
  where the bed stood when the map was made (the bed store A1, launch/sim.launch.py HOME), so a start pose in the
  world frame becomes map = HOME^-1 * world;
* nav2_bringup navigation_launch.py: planner (Smac Lattice), controller (RPP), smoother, behaviours, velocity
  smoother, collision monitor, BT navigator, waypoint follower;
* the keep-out mask (maps/keepout.yaml: every room) for the global costmap's KeepoutFilter: a map_server for the
  mask and a costmap_filter_info_server, with their own lifecycle manager.
config/nav2.yaml is written to out/nav2_run.yaml with the Smac primitives path and the AMCL start pose filled in.
"""
import os, sys

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import HOME, world_to_map  # noqa: E402


def setup(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)          # noqa: E731
    pose = tuple(float(arg(n)) if arg(n) else d for n, d in zip(("x", "y", "yaw"), HOME))
    P = yaml.safe_load(open(os.path.join(ROOT, "config", "nav2.yaml")))
    lat = P["planner_server"]["ros__parameters"]["GridBased"]
    lat["lattice_filepath"] = lat["lattice_filepath"].replace(
        "SMAC_PRIMITIVES", os.path.join(get_package_share_directory("nav2_smac_planner"), "sample_primitives"))
    bt = P["bt_navigator"]["ros__parameters"]
    bt["default_nav_to_pose_bt_xml"] = bt["default_nav_to_pose_bt_xml"].replace("CONFIG_DIR", os.path.join(ROOT, "config"))
    mx, my, myaw = world_to_map(*pose)
    P["amcl"]["ros__parameters"]["initial_pose"] = {"x": mx, "y": my, "z": 0.0, "yaw": myaw}
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    params = os.path.join(ROOT, "out", "nav2_run.yaml"); yaml.safe_dump(P, open(params, "w"), sort_keys=False)
    bringup = os.path.join(get_package_share_directory("nav2_bringup"), "launch")
    common = {"use_sim_time": "true", "params_file": params, "autostart": "true"}
    return [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(ROOT, "launch", "sim.launch.py")),
                                 launch_arguments={"gui": arg("gui"), "rviz": arg("rviz"), "x": str(pose[0]),
                                                   "y": str(pose[1]), "yaw": str(pose[2])}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(bringup, "localization_launch.py")),
                                 launch_arguments={**common, "map": os.path.join(ROOT, arg("map"))}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(bringup, "navigation_launch.py")),
                                 launch_arguments=common.items()),
        Node(package="nav2_map_server", executable="map_server", name="filter_mask_server", output="log",
             parameters=[{"use_sim_time": True, "yaml_filename": os.path.join(ROOT, "maps", "keepout.yaml"),
                          "topic_name": "/keepout_filter_mask", "frame_id": "map"}]),
        Node(package="nav2_map_server", executable="costmap_filter_info_server", name="costmap_filter_info_server",
             output="log", parameters=[{"use_sim_time": True, "type": 0, "filter_info_topic": "/costmap_filter_info",
                                        "mask_topic": "/keepout_filter_mask", "base": 0.0, "multiplier": 1.0}]),
        ExecuteProcess(cmd=[sys.executable, os.path.join(ROOT, "task", "people_guard.py"), "--ros-args", "-p",
                            "use_sim_time:=true"], output="log", name="people_guard"),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_filters",
             output="log", parameters=[{"use_sim_time": True, "autostart": True,
                                        "node_names": ["filter_mask_server", "costmap_filter_info_server"]}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="false"), DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("map", default_value="maps/hospital.yaml"),
        DeclareLaunchArgument("x", default_value=""), DeclareLaunchArgument("y", default_value=""),
        DeclareLaunchArgument("yaw", default_value=""),
        OpaqueFunction(function=setup),
    ])
