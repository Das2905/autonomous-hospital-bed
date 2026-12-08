"""Mapping: the simulation (launch/sim.launch.py) with SLAM Toolbox building the map from the merged /scan.

    ./run.sh ros2 launch launch/mapping.launch.py [gui:=false] [rviz:=false]
    ./run.sh python task/map_route.py          # drives the mapping route, then saves maps/hospital.{pgm,yaml}

SLAM Toolbox (online, async, config/slam.yaml) publishes map -> odom and /map; the map frame is where the bed
stood at the start (the bed store A1).
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def generate_launch_description():
    args = [DeclareLaunchArgument("gui", default_value="false"), DeclareLaunchArgument("rviz", default_value="false")]
    sim = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(ROOT, "launch", "sim.launch.py")),
                                   launch_arguments={"gui": LaunchConfiguration("gui"),
                                                     "rviz": LaunchConfiguration("rviz")}.items())
    # slam_toolbox 2.8 is a lifecycle node: its own launch file configures and activates it
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("slam_toolbox"), "launch",
                                                   "online_async_launch.py")),
        launch_arguments={"slam_params_file": os.path.join(ROOT, "config", "slam.yaml"), "use_sim_time": "true"}.items())
    return LaunchDescription(args + [sim, slam])
