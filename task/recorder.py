"""Recorder for the video (with launch/navigation.launch.py; start it before task/demo.py, stop with Ctrl-C).

Spawns a chase camera (1280 x 720, 15 Hz, 70 deg) that follows the bed from behind and above (6 m up, 5 m back,
over the 3 m walls into the rooms), and writes a new folder out/recording/<date-time>/ (newest: latest.txt):
  chase/<sim ms>.jpg    the chase camera
  front/<sim ms>.jpg    the bed's foot-end camera, 640 x 360, 10 Hz
  signals.jsonl         one JSON object per line, sim time t [s]:
      {"k": "pose", "p": [x, y, yaw]}           the bed's true pose (Gazebo, world frame), 10 Hz
      {"k": "status", ...}                       /mission/status (task/mission.py)
      {"k": "limit", "v"}                        /speed_limit (people guard; 0 = none)
      {"k": "cmd", "v", "w"}                     /cmd_vel to the wheels (after the collision monitor), 10 Hz
      {"k": "cm", "action", "polygon"}           collision monitor state, on change
      {"k": "plan", "xy": [[x, y], ...]}         Nav2's plan (world frame, every ~0.4 m), every 2 s
      {"k": "tracks", "xy": [[x, y], ...]}       the people guard's tracks (ring centres, world frame), 4 Hz
      {"k": "det", "w", "h", "boxes"}            /people/detections (YOLO boxes, m ahead)
  actors.json (written by task/demo.py): the people's scripts, for the map.
"""
import json, math, os, queue, signal, sys, threading, time
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from nav2_msgs.msg import SpeedLimit, CollisionMonitorState
from sensor_msgs.msg import PointCloud2
from gz.transport13 import Node as GzNode
from gz.msgs10.image_pb2 import Image as GzImage
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.boolean_pb2 import Boolean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import map_to_world  # noqa: E402
from people import spawn  # noqa: E402

CHASE_RATE, FRONT_RATE = 15.0, 10.0
BACK, UP, AHEAD, HFOV = 5.0, 6.0, 0.8, 1.22
TAU_YAW, TAU_POS = 1.5, 0.35


def chase_sdf():
    return f"""<?xml version="1.0"?><sdf version="1.9"><model name="chase_cam"><pose>58 -6 6 0 0.8 1.57</pose>
  <link name="link"><gravity>false</gravity><kinematic>true</kinematic>
    <sensor name="chase" type="camera"><topic>chase_camera/image</topic><update_rate>{CHASE_RATE}</update_rate>
      <always_on>1</always_on><camera><horizontal_fov>{HFOV}</horizontal_fov><image><width>1280</width>
      <height>720</height><format>R8G8B8</format></image><clip><near>0.2</near><far>60</far></clip></camera></sensor>
  </link></model></sdf>"""


class Recorder(Node):
    def __init__(self, out):
        super().__init__("recorder", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.out = out
        for d in ("chase", "front"):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        self.sig = open(os.path.join(out, "signals.jsonl"), "w"); self.lock = threading.Lock()
        self.jobs = queue.Queue(maxsize=300); self.n = {"chase": 0, "front": 0}
        self.last = {"chase": -1.0, "front": -1.0, "pose": -1.0, "cmd": -1.0, "plan": -1.0, "tracks": -1.0}
        self.pose = None; self.cm = None
        threading.Thread(target=self._writer, daemon=True).start()
        self.gz = GzNode()
        spawn(chase_sdf(), "chase_cam").wait()
        self.gz.subscribe(GzImage, "/chase_camera/image", lambda m: self._image("chase", m, CHASE_RATE))
        self.gz.subscribe(GzImage, "/camera/image", lambda m: self._image("front", m, FRONT_RATE, half=True))
        self.gz.subscribe(Pose_V, "/world/hospital/dynamic_pose/info", self._pose)
        q = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/mission/status", lambda m: self.write(**{**json.loads(m.data), "t": self.now(), "k": "status"}), q)
        self.create_subscription(SpeedLimit, "/speed_limit", lambda m: self.write(t=self.now(), k="limit", v=round(m.speed_limit, 2)), 10)
        self.create_subscription(Twist, "/cmd_vel", self._cmd, 20)
        self.create_subscription(CollisionMonitorState, "/collision_monitor_state", self._cm, 10)
        self.create_subscription(Path, "/plan", self._plan, 5)
        self.create_subscription(PointCloud2, "/people/cloud", self._tracks, 10)
        self.create_subscription(String, "/people/detections", lambda m: self.write(k="det", **json.loads(m.data)), 10)
        self.create_timer(10.0, self._tick)
        threading.Thread(target=self._chase, daemon=True).start()

    def _tick(self):
        with self.lock:
            self.sig.flush()
        self.get_logger().info(f"recording: {self.n['chase']} chase, {self.n['front']} front frames")

    def now(self):
        return round(self.get_clock().now().nanoseconds * 1e-9, 3)

    def write(self, **kw):
        with self.lock:
            self.sig.write(json.dumps(kw) + "\n")

    def _image(self, kind, m, rate, half=False):
        t = m.header.stamp.sec + m.header.stamp.nsec * 1e-9
        if t - self.last[kind] < 1.0 / rate - 1e-3:
            return
        self.last[kind] = t
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        if half:
            img = cv2.resize(img, (m.width // 2, m.height // 2), interpolation=cv2.INTER_AREA)
        try:
            self.jobs.put_nowait((kind, t, img.copy()))
        except queue.Full:
            pass

    def _writer(self):
        while True:
            kind, t, rgb = self.jobs.get()
            cv2.imwrite(os.path.join(self.out, kind, f"{int(round(t * 1000)):010d}.jpg"),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.n[kind] += 1

    def _pose(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        for p in msg.pose:
            if p.name == "hospital_bed":
                self.pose = (t, p.position.x, p.position.y, 2 * math.atan2(p.orientation.z, p.orientation.w))
                if t - self.last["pose"] >= 0.1 - 1e-4:
                    self.last["pose"] = t; self.write(t=round(t, 3), k="pose", p=[round(v, 3) for v in self.pose[1:]])
                return

    def _cmd(self, m):
        t = self.now()
        if t - self.last["cmd"] >= 0.1 - 1e-4:
            self.last["cmd"] = t; self.write(t=t, k="cmd", v=round(m.linear.x, 3), w=round(m.angular.z, 3))

    def _cm(self, m):
        s = (int(m.action_type), m.polygon_name)
        if s != self.cm:
            self.cm = s; self.write(t=self.now(), k="cm", action=s[0], polygon=s[1])

    def _plan(self, m):
        t = self.now()
        if t - self.last["plan"] < 2.0 or not m.poses:
            return
        self.last["plan"] = t; xy = []; px = None
        for p in m.poses:
            x, y, _ = map_to_world(p.pose.position.x, p.pose.position.y)
            if px is None or math.hypot(x - px[0], y - px[1]) > 0.4:
                xy.append([round(x, 2), round(y, 2)]); px = (x, y)
        self.write(t=t, k="plan", xy=xy)

    def _tracks(self, m):
        t = self.now()
        if t - self.last["tracks"] < 0.25:
            return
        self.last["tracks"] = t; n = m.width // 49
        P = np.frombuffer(bytes(m.data), np.float32).reshape(-1, 3)[-n:] if n else []
        self.write(t=t, k="tracks", xy=[[round(c, 2) for c in map_to_world(float(x), float(y))[:2]] for x, y, _ in P])

    def _chase(self):
        """Behind and above the bed, looking at a point ahead of it; heading and position low-pass filtered (turns
        on the spot swing the view slowly instead of whipping it round)."""
        cam = None; t_prev = None
        while True:
            time.sleep(0.05)
            if self.pose is None:
                continue
            t, x, y, yaw = self.pose
            tx, ty = x + AHEAD * math.cos(yaw), y + AHEAD * math.sin(yaw)
            if cam is None:
                cam = [tx, ty, yaw]
            else:
                dt = max(t - t_prev, 0.0)
                ky, kp = 1 - math.exp(-dt / TAU_YAW), 1 - math.exp(-dt / TAU_POS)
                cam[2] += ky * math.remainder(yaw - cam[2], 2 * math.pi)
                cam[0] += kp * (tx - cam[0]); cam[1] += kp * (ty - cam[1])
            t_prev = t
            m = Pose(); m.name = "chase_cam"
            m.position.x = cam[0] - BACK * math.cos(cam[2]); m.position.y = cam[1] - BACK * math.sin(cam[2]); m.position.z = UP
            pitch = math.atan2(UP - 0.8, BACK)
            cy, sy, cp, sp = math.cos(cam[2] / 2), math.sin(cam[2] / 2), math.cos(pitch / 2), math.sin(pitch / 2)
            m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = cy * cp, -sy * sp, cy * sp, sy * cp
            try:
                self.gz.request("/world/hospital/set_pose", m, Pose, Boolean, 200)
            except Exception:                                          # noqa: BLE001
                pass


def main():
    rec_root = os.path.join(ROOT, "out", "recording")
    out = os.path.join(rec_root, time.strftime("%Y%m%d-%H%M%S")); os.makedirs(out, exist_ok=True)
    open(os.path.join(rec_root, "latest.txt"), "w").write(os.path.basename(out))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    rclpy.init(); n = Recorder(out)
    print(f"recording to {os.path.relpath(out, ROOT)}", flush=True)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.sig.flush()


if __name__ == "__main__":
    main()
