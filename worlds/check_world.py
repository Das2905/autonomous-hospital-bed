"""Check the Gazebo world: a camera visits every entrance sign and must read the right AprilTag; overview pictures.

    ./run.sh python worlds/check_world.py [--views]      (starts its own headless Gazebo; GZ_PARTITION=hb_check)

For every tag in cad/hospital.json the camera (1280 x 720, 69 deg wide like a RealSense D435 colour camera) is
placed in the corridor 2.5 m in front of the sign at 1.2 m height, 15 deg off its normal, looking at it; OpenCV's
tag36h11 detector must return exactly the tag's id. Writes out/world_check/ (pictures) and prints a summary.
"""
import json, math, os, subprocess, sys, time
import numpy as np
import cv2
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.boolean_pb2 import Boolean

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import build_world  # noqa: E402

OUT = os.path.join(ROOT, "out", "world_check"); os.makedirs(OUT, exist_ok=True)
H = json.load(open(os.path.join(ROOT, "cad", "hospital.json")))
HFOV = 1.204                                                     # 69 deg
CAM = f"""  <model name="check_cam"><pose>27 0 1.2 0 0 0</pose><static>false</static>
    <link name="link"><gravity>false</gravity><inertial><mass>0.1</mass></inertial>
      <sensor name="cam" type="camera"><topic>check_cam/image</topic><update_rate>10</update_rate><always_on>1</always_on>
        <camera><horizontal_fov>{HFOV}</horizontal_fov><image><width>1280</width><height>720</height><format>R8G8B8</format></image>
          <clip><near>0.05</near><far>120</far></clip></camera></sensor></link></model>"""


def quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def main():
    world = os.path.join(OUT, "check.sdf")
    open(world, "w").write(build_world.world(CAM).replace("<shadows>true</shadows>", "<shadows>false</shadows>"))
    env = dict(os.environ, GZ_SIM_RESOURCE_PATH=os.path.join(HERE, "models"), GZ_PARTITION="hb_check", GZ_IP="127.0.0.1")
    srv = subprocess.Popen(["gz", "sim", "-s", "-r", "-v", "1", world], env=env)
    os.environ.update(GZ_PARTITION="hb_check", GZ_IP="127.0.0.1")
    node = Node(); last = {}

    def on_img(m):
        last["img"] = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3); last["t"] = time.time()
    node.subscribe(Image, "/check_cam/image", on_img)
    t0 = time.time()
    while "img" not in last and time.time() - t0 < 120:
        time.sleep(0.5)
    if "img" not in last:
        srv.terminate(); sys.exit("no camera image from Gazebo")

    def look(x, y, z, yaw, pitch=0.0):
        p = Pose(); p.name = "check_cam"; p.position.x, p.position.y, p.position.z = x, y, z
        q = quat(0, pitch, yaw); p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = q
        ok, _ = node.request("/world/hospital/set_pose", p, Pose, Boolean, 3000)
        t = time.time(); time.sleep(0.4)
        while last.get("t", 0) < t + 0.25: time.sleep(0.05)
        return cv2.cvtColor(last["img"], cv2.COLOR_RGB2BGR)

    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
    ok_n, bad = 0, []
    for t in H["tags"]:
        lo, hi = np.array(t["panel_min"]), np.array(t["panel_max"]); n = np.array(t["normal"])
        c = (lo[:2] + hi[:2]) / 2; zc = (t["tag_min"][2] + t["tag_max"][2]) / 2
        ang = math.atan2(n[1], n[0]) + math.radians(15)                  # 15 deg off the sign's normal
        cam = c + 2.5 * np.array([math.cos(ang), math.sin(ang)])
        yaw = math.atan2(c[1] - cam[1], c[0] - cam[0]); pitch = -math.atan2(zc - 1.2, 2.5)
        img = look(cam[0], cam[1], 1.2, yaw, pitch)
        corners, ids, _ = det.detectMarkers(img)
        got = sorted(ids.flatten().tolist()) if ids is not None else []
        good = got == [t["id"]]
        ok_n += good
        if not good: bad.append((t["id"], t["room"], got))
        if not good or t["id"] in (2, 6, 13, 32, 36):
            cv2.aruco.drawDetectedMarkers(img, corners, ids); cv2.imwrite(os.path.join(OUT, f"tag{t['id']:02d}.jpg"), img)
    print(f"tags read correctly from the corridor: {ok_n}/{len(H['tags'])}" + (f"   wrong: {bad}" if bad else ""))
    if "--views" in sys.argv:
        for name, (x, y, z, yaw, pitch) in {"overview": (27.5, -48.0, 40.0, math.pi / 2, 0.72),
                                             "main_corridor": (3.0, -0.5, 1.6, 0.0, 0.05),
                                             "cross_corridor": (27.45, -22.0, 1.6, math.pi / 2, 0.05),
                                             "side_corridor": (3.0, -15.7, 1.6, 0.0, 0.05),
                                             "bed_store": (66.0, -0.5, 1.8, math.pi + 0.35, 0.12)}.items():
            cv2.imwrite(os.path.join(OUT, f"{name}.jpg"), look(x, y, z, yaw, pitch))
    srv.terminate(); srv.wait(10)
    return 0 if ok_n == len(H["tags"]) else 1


if __name__ == "__main__":
    sys.exit(main())
