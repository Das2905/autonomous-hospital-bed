"""URDF of the autonomous hospital bed, from the CAD (cad/robot.json + description/meshes, cad/export_hospital.py).

    urdf() -> str

Frames (REP 105 / 103): base_link on the floor under the middle of the drive axle, x forward = the FOOT end (the
patient faces the direction of travel), y left, z up.
  * wheel_left / wheel_right: the two 260 mm drive wheels (continuous joints, track 0.82 m) at the bed's centre, so
    the bed turns on the spot; four casters (CAD visuals; frictionless spheres as collisions, 3 mm off the floor);
  * lidar_front (front-left corner) and lidar_rear (rear-right corner), 0.396 m above the floor: 270 deg each, so
    together they see all around the bed (task/scan_merger.py makes one 360 deg /scan);
  * camera_link at the foot end on the footboard grab rail, 1.19 m up, looking forward: colour (1280 x 720, 69 deg)
    and depth (848 x 480, 87 deg) like an Intel RealSense D435 (two sensors: rgbd_camera crashes ogre2 on Metal);
  * camera_rear_link on the headboard, 1.21 m up, looking backward: the same lenses at a lower resolution (colour
    640 x 360, depth 424 x 240: people within a few metres behind the bed; a quarter of the front camera's data);
  * imu_link.
Gazebo: DiffDrive (cmd_vel -> wheels, odom + odom->base_link TF) with the drive's limits below, joint states.
Mass: 160 kg bed (a patient is added by the mission, phase 7).
Mesh paths are absolute file:// URIs, so the URDF works in Gazebo and RViz without a ROS package.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ROBOT = json.load(open(os.path.join(ROOT, "cad", "robot.json")))
MESH = "file://" + os.path.join(HERE, "meshes")

WHEEL_R, TRACK = 0.13, 0.82
FOOTPRINT = [[1.07, 0.505], [1.07, -0.505], [-1.07, -0.505], [-1.07, 0.505]]   # outer outline incl. bumpers (m)
# patient comfort (hospital transport practice: smooth, walking pace or slower; tilting / sloshing kept low)
V_MAX, A_MAX = 1.0, 0.35          # m/s, m/s^2   forward (comfort: the velocity smoother keeps to it)
A_BRAKE, ALPHA_BRAKE = 1.0, 1.5  # m/s^2, rad/s^2: what the drive can do (safety stops by the Nav2 collision monitor);
                                  # Gazebo's DiffDrive limits the change, not the braking, so these are its limits and
                                  # the comfort limits above are kept by Nav2's velocity smoother
W_MAX, ALPHA_MAX = 0.6, 0.6       # rad/s, rad/s^2
LIDARS = {"lidar_front": (0.83, 0.40, 0.396, np.radians(45)), "lidar_rear": (-0.83, -0.40, 0.396, np.radians(-135))}
CAMERA = (1.05, 0.0, 1.19)
CAMERA_REAR = (-1.05, 0.0, 1.21)  # on the headboard (top 1.17 m), looking backward: the corridor when backing out
# the drive wheels carry the bed (on a real central-drive bed they are sprung onto the floor); the four casters ride
# 3 mm above it and only catch the bed when it pitches. With all six rigid on the floor the casters take the weight
# and the drive wheels slip (odometry 4.9 m for 2.9 m driven).
CASTER_GAP = 0.003


def _v(x):
    return " ".join(f"{float(a):.6g}" for a in x)


def _box_inertia(m, sx, sy, sz):
    return (f'<inertial><mass value="{m}"/><inertia ixx="{m * (sy * sy + sz * sz) / 12:.4f}" ixy="0" ixz="0" '
            f'iyy="{m * (sx * sx + sz * sz) / 12:.4f}" iyz="0" izz="{m * (sx * sx + sy * sy) / 12:.4f}"/></inertial>')


def _mat(name, c):
    return f'<material name="{name}"><color rgba="{_v(c)} 1"/></material>'


def lidar_xml(name, yaw):
    return f"""<gazebo reference="{name}"><sensor name="{name}" type="gpu_lidar"><topic>{name}/scan</topic>
  <gz_frame_id>{name}</gz_frame_id><update_rate>10</update_rate><always_on>1</always_on><visualize>false</visualize>
  <lidar><scan><horizontal><samples>541</samples><resolution>1</resolution><min_angle>{-np.radians(135):.5f}</min_angle>
  <max_angle>{np.radians(135):.5f}</max_angle></horizontal><vertical><samples>1</samples><min_angle>0</min_angle><max_angle>0</max_angle></vertical></scan>
  <range><min>0.12</min><max>25.0</max><resolution>0.01</resolution></range>
  <noise><type>gaussian</type><mean>0</mean><stddev>0.01</stddev></noise></lidar></sensor></gazebo>"""


def urdf(name="hospital_bed"):
    parts = ROBOT["parts"]
    wheel_mesh = {"wheel_left": [p for p in parts if p["name"] in ("DriveWheel_R", "DriveHub_R")],   # CAD R = robot left
                  "wheel_right": [p for p in parts if p["name"] in ("DriveWheel_L", "DriveHub_L")]}
    body = [p for p in parts if not p["name"].startswith(("DriveWheel", "DriveHub"))]
    x = [f'<?xml version="1.0"?>\n<robot name="{name}">']
    # base_link: the whole bed (visuals in the base frame), collision = deck box + bumper band, raised off the floor
    x.append('<link name="base_link">')
    x.append('<inertial><origin xyz="0 0 0.45"/><mass value="160"/><inertia ixx="25" ixy="0" ixz="0" iyy="70" iyz="0" izz="80"/></inertial>')
    for p in body:
        x.append(f'<visual name="{p["name"]}"><geometry><mesh filename="{MESH}/{p["file"]}"/></geometry>'
                 f'{_mat(p["name"], p["colour"])}</visual>')
    x.append('<collision name="chassis"><origin xyz="0 0 0.42"/><geometry><box size="2.12 1.0 0.56"/></geometry></collision>')
    x.append('<collision name="deck"><origin xyz="0 0 0.93"/><geometry><box size="2.1 0.97 0.46"/></geometry></collision>')
    x.append("</link>")
    for i, (cx, cy) in enumerate([(0.76, 0.36), (0.76, -0.36), (-0.76, 0.36), (-0.76, -0.36)]):
        x.append(f'<link name="caster_{i}"><inertial><mass value="1"/><inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>'
                 f'<collision><geometry><sphere radius="0.055"/></geometry></collision></link>'
                 f'<joint name="caster_{i}_joint" type="fixed"><parent link="base_link"/><child link="caster_{i}"/>'
                 f'<origin xyz="{cx} {cy} {0.055 + CASTER_GAP}"/></joint>'
                 f'<gazebo reference="caster_{i}"><mu1>0.0</mu1><mu2>0.0</mu2></gazebo>')
    for wn, sgn in (("wheel_left", 1), ("wheel_right", -1)):
        c = np.array([0.0, sgn * TRACK / 2, WHEEL_R])
        x.append(f'<link name="{wn}"><inertial><mass value="6"/><inertia ixx="0.03" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.03"/></inertial>')
        for p in wheel_mesh[wn]:
            x.append(f'<visual><origin xyz="{_v(-c)}"/><geometry><mesh filename="{MESH}/{p["file"]}"/></geometry>'
                     f'{_mat(p["name"], p["colour"])}</visual>')
        x.append(f'<collision><origin rpy="1.5708 0 0"/><geometry><cylinder radius="{WHEEL_R}" length="0.08"/></geometry></collision></link>')
        x.append(f'<joint name="{wn}_joint" type="continuous"><parent link="base_link"/><child link="{wn}"/>'
                 f'<origin xyz="{_v(c)}"/><axis xyz="0 1 0"/><dynamics damping="0.1"/></joint>')
        x.append(f'<gazebo reference="{wn}"><mu1>1.0</mu1><mu2>1.0</mu2><kp>1e7</kp><kd>1e3</kd></gazebo>')
    for ln, (lx, ly, lz, yaw) in LIDARS.items():
        x.append(f'<link name="{ln}"/><joint name="{ln}_joint" type="fixed"><parent link="base_link"/><child link="{ln}"/>'
                 f'<origin xyz="{lx} {ly} {lz}" rpy="0 0 {yaw:.5f}"/></joint>')
        x.append(lidar_xml(ln, yaw))
    x.append('<link name="base_scan"/><joint name="base_scan_joint" type="fixed"><parent link="base_link"/>'
             f'<child link="base_scan"/><origin xyz="0 0 {LIDARS["lidar_front"][2]}"/></joint>')   # the merged 360 deg scan
    x.append(f'<link name="camera_link"><visual><origin xyz="-0.0125 0 0"/><geometry><box size="0.025 0.09 0.025"/></geometry>'
             f'{_mat("camera", (0.15, 0.15, 0.17))}</visual></link>'
             f'<joint name="camera_joint" type="fixed"><parent link="base_link"/><child link="camera_link"/><origin xyz="{_v(CAMERA)}"/></joint>'
             '<link name="camera_optical_frame"/><joint name="camera_optical_joint" type="fixed"><parent link="camera_link"/>'
             '<child link="camera_optical_frame"/><origin rpy="-1.5708 0 -1.5708"/></joint>')
    x.append("""<gazebo reference="camera_link">
  <sensor name="camera_color" type="camera"><topic>camera/image</topic><gz_frame_id>camera_optical_frame</gz_frame_id>
    <update_rate>10</update_rate><always_on>1</always_on><camera><camera_info_topic>camera/camera_info</camera_info_topic>
    <horizontal_fov>1.204</horizontal_fov><image><width>1280</width><height>720</height><format>R8G8B8</format></image>
    <clip><near>0.1</near><far>40</far></clip></camera></sensor>
  <sensor name="camera_depth" type="depth_camera"><topic>camera/depth/image</topic><gz_frame_id>camera_optical_frame</gz_frame_id>
    <update_rate>10</update_rate><always_on>1</always_on><camera><camera_info_topic>camera/depth/camera_info</camera_info_topic>
    <horizontal_fov>1.518</horizontal_fov><image><width>848</width><height>480</height><format>R_FLOAT32</format></image>
    <clip><near>0.2</near><far>10</far></clip></camera></sensor>
</gazebo>""")
    x.append(f'<link name="camera_rear_link"><visual><origin xyz="-0.0125 0 0"/><geometry><box size="0.025 0.09 0.025"/></geometry>'
             f'{_mat("camera", (0.15, 0.15, 0.17))}</visual></link>'
             f'<joint name="camera_rear_joint" type="fixed"><parent link="base_link"/><child link="camera_rear_link"/>'
             f'<origin xyz="{_v(CAMERA_REAR)}" rpy="0 0 3.14159"/></joint>'
             '<link name="camera_rear_optical_frame"/><joint name="camera_rear_optical_joint" type="fixed"><parent link="camera_rear_link"/>'
             '<child link="camera_rear_optical_frame"/><origin rpy="-1.5708 0 -1.5708"/></joint>')
    x.append("""<gazebo reference="camera_rear_link">
  <sensor name="camera_rear_color" type="camera"><topic>camera_rear/image</topic><gz_frame_id>camera_rear_optical_frame</gz_frame_id>
    <update_rate>10</update_rate><always_on>1</always_on><camera><camera_info_topic>camera_rear/camera_info</camera_info_topic>
    <horizontal_fov>1.204</horizontal_fov><image><width>640</width><height>360</height><format>R8G8B8</format></image>
    <clip><near>0.1</near><far>40</far></clip></camera></sensor>
  <sensor name="camera_rear_depth" type="depth_camera"><topic>camera_rear/depth/image</topic><gz_frame_id>camera_rear_optical_frame</gz_frame_id>
    <update_rate>10</update_rate><always_on>1</always_on><camera><camera_info_topic>camera_rear/depth/camera_info</camera_info_topic>
    <horizontal_fov>1.518</horizontal_fov><image><width>424</width><height>240</height><format>R_FLOAT32</format></image>
    <clip><near>0.2</near><far>10</far></clip></camera></sensor>
</gazebo>""")
    x.append('<link name="imu_link"/><joint name="imu_joint" type="fixed"><parent link="base_link"/><child link="imu_link"/>'
             '<origin xyz="0 0 0.3"/></joint><gazebo reference="imu_link"><sensor name="imu" type="imu"><topic>imu</topic>'
             '<gz_frame_id>imu_link</gz_frame_id><update_rate>50</update_rate><always_on>1</always_on></sensor></gazebo>')
    x.append(f"""<gazebo>
  <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
    <left_joint>wheel_left_joint</left_joint><right_joint>wheel_right_joint</right_joint>
    <wheel_separation>{TRACK}</wheel_separation><wheel_radius>{WHEEL_R}</wheel_radius>
    <max_linear_velocity>{V_MAX}</max_linear_velocity><min_linear_velocity>-0.3</min_linear_velocity>
    <max_angular_velocity>{W_MAX}</max_angular_velocity><min_angular_velocity>{-W_MAX}</min_angular_velocity>
    <max_linear_acceleration>{A_BRAKE}</max_linear_acceleration><min_linear_acceleration>{-A_BRAKE}</min_linear_acceleration>
    <max_angular_acceleration>{ALPHA_BRAKE}</max_angular_acceleration><min_angular_acceleration>{-ALPHA_BRAKE}</min_angular_acceleration>
    <topic>cmd_vel</topic><odom_topic>odom</odom_topic><tf_topic>tf</tf_topic>
    <frame_id>odom</frame_id><child_frame_id>base_link</child_frame_id><odom_publish_frequency>50</odom_publish_frequency>
  </plugin>
  <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher"><topic>joint_states</topic></plugin>
  <plugin filename="gz-sim-detachable-joint-system" name="gz::sim::systems::DetachableJoint">
    <parent_link>base_link</parent_link><child_model>patient_sitting</child_model><child_link>link</child_link>
    <attach_topic>/patient/attach</attach_topic><detach_topic>/patient/detach</detach_topic>
    <output_topic>/patient/state</output_topic><suppress_child_warning>true</suppress_child_warning>
  </plugin>
</gazebo>""")
    x.append("</robot>\n")
    return "\n".join(x)


if __name__ == "__main__":
    print(urdf())
