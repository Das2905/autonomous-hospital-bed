"""The patient, for the simulation only (a picture for the video: nothing else uses it): a plain figure (blanket,
gown, head) that follows the mission manager's /mission/status.

  * a mission is accepted:          the patient lies on the bed of the patient room;
  * patient_on_board turns true:    the patient sits on the robot bed (backrest raised) and rides with it;
  * patient_on_board turns false:   the patient lies on the exam room's table (MRI / CT / X-ray / ultrasound).

Two models without collisions (gravity off): one lying (kinematic), one sitting, the one not used is parked 10 m
under the floor. Neither is in the LiDAR's plane (both above 0.6 m) nor in front of the foot-end camera.
The sitting one rides on a fixed joint to the bed's base_link (Gazebo's DetachableJoint in description/urdf.py,
/patient/attach and /patient/detach): placed on the stopped bed, then attached, it moves with the bed exactly.
(Following the bed with set_pose at 20 Hz lagged it by a frame or two: the patient shook while the bed drove.)
A separate process, so that gz.transport's blocking calls (set_pose) cannot stall the bed's own processes.

    ./run.sh python task/patient_sim.py        # with launch/navigation.launch.py and task/mission.py
"""
import json, math, os, sys, threading, time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String
from gz.transport13 import Node as GzNode
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.empty_pb2 import Empty
from gz.msgs10.stringmsg_pb2 import StringMsg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hospital import H  # noqa: E402
from people import spawn  # noqa: E402

SKIN, GOWN, BLANKET, PILLOW = (0.87, 0.70, 0.58), (0.72, 0.82, 0.86), (0.25, 0.42, 0.68), (0.95, 0.95, 0.95)
HIDDEN = (0.0, 0.0, -10.0, 0.0)
BACK = math.radians(42.0)                    # the robot bed's backrest (description/meshes/Cushion_Back.stl)


def _vis(name, xyz, geom, rgb, pitch=0.0):
    c = " ".join(f"{v:.2f}" for v in rgb)
    return (f'<visual name="{name}"><pose>{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 0 {pitch:.3f} 0</pose><geometry>{geom}</geometry>'
            f'<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material></visual>')


def _box(sx, sy, sz):
    return f"<box><size>{sx} {sy} {sz}</size></box>"


def _ball(r):
    return f"<sphere><radius>{r}</radius></sphere>"


def lying():
    """Lying on its back, origin on the surface it lies on, at the middle of it; head towards -x."""
    return (_vis("pillow", (-0.78, 0, 0.04), _box(0.32, 0.5, 0.08), PILLOW)
            + _vis("head", (-0.80, 0, 0.17), _ball(0.11), SKIN)
            + _vis("torso", (-0.45, 0, 0.10), _box(0.5, 0.44, 0.20), GOWN)
            + _vis("legs", (0.28, 0, 0.08), _box(1.0, 0.42, 0.16), BLANKET)
            + _vis("feet", (0.74, 0, 0.13), _box(0.08, 0.30, 0.12), BLANKET))


def sitting():
    """On the robot bed (its base_link frame): legs on the seat (top 0.86 m, x -0.31..0.97), back on the backrest
    raised by 42 deg from its hinge at x -0.28, head above its top."""
    hx, hz = -0.28, 0.88; u = (-math.cos(BACK), math.sin(BACK)); n = (math.sin(BACK), math.cos(BACK))
    at = lambda s, d: (hx + s * u[0] + d * n[0], 0.0, hz + s * u[1] + d * n[1])  # noqa: E731
    return (_vis("torso", at(0.27, 0.10), _box(0.5, 0.44, 0.20), GOWN, pitch=BACK)
            + _vis("head", at(0.63, 0.13), _ball(0.11), SKIN)
            + _vis("legs", (0.33, 0, 0.93), _box(1.1, 0.42, 0.14), BLANKET)
            + _vis("feet", (0.86, 0, 1.04), _box(0.08, 0.30, 0.12), BLANKET))


def model_sdf(name, visuals, kinematic=True):
    """kinematic=False: a light body (2 kg) that a joint can carry (the sitting patient, on the bed's joint)."""
    body = ("<kinematic>true</kinematic>" if kinematic else
            "<inertial><mass>2.0</mass><inertia><ixx>0.1</ixx><iyy>0.1</iyy><izz>0.1</izz></inertia></inertial>")
    return (f'<?xml version="1.0"?><sdf version="1.9"><model name="{name}"><pose>0 0 -10 0 0 0</pose>'
            f'<link name="link"><gravity>false</gravity>{body}{visuals}</link></model></sdf>')


def lie_pose(room):
    """Where a patient lies in a room: (x, y, z, yaw) of the mattress / table cushion's top centre, +x to the feet.
    Head end: by the patient bed's headboard, into the MRI / CT bore, by the ultrasound cart / X-ray column."""
    eq = [c for c in H["collide"] if c["group"] == f"equip_{room}"]
    top = next((c for k in ("_Mattress", "_Cushion", "_TableTop") for c in eq if c["name"].endswith(k)), None)
    if top is None:
        return None
    (x0, y0, _), (x1, y1, z1) = top["min"], top["max"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    along_x = (x1 - x0) >= (y1 - y0)
    head = next((c for k in ("PB_Head", "MRI_Magnet", "CT_Gantry", "US_Cart", "XR_Column") for c in eq if c["name"] == k), None)
    s = -1.0                                                            # head towards -axis unless something says
    if head:
        hc = [(head["min"][i] + head["max"][i]) / 2 for i in (0, 1)]
        s = math.copysign(1.0, (hc[0] - cx) if along_x else (hc[1] - cy))
    yaw = (0.0 if s < 0 else math.pi) if along_x else (math.pi / 2 if s < 0 else -math.pi / 2)
    return (cx, cy, z1, yaw)


class PatientSim(Node):
    def __init__(self):
        super().__init__("patient_sim")
        self.gz = GzNode(); self.lock = threading.Lock(); self.bed = None
        self.on_board = False; self.mission = None; self.handed_over = False; self.ready = False; self.last = None
        q = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/mission/status", self._on_status, q)
        procs = [spawn(model_sdf("patient_lying", lying()), "patient_lying"),
                 spawn(model_sdf("patient_sitting", sitting(), kinematic=False), "patient_sitting")]
        for p in procs:
            p.wait()
        self.joint = None
        self.pub_attach = self.gz.advertise("/patient/attach", Empty); self.pub_detach = self.gz.advertise("/patient/detach", Empty)
        self.gz.subscribe(StringMsg, "/patient/state", self._on_joint)
        self.gz.subscribe(Pose_V, "/world/hospital/dynamic_pose/info", self._on_pose)
        if not self._joint(False):                               # it attaches on its own once the model exists
            self.joint = "detached"                              # (or it never did: then no state is published)
        self.ready = True
        if self.last:
            self._on_status(self.last)
        self.get_logger().info("patient models spawned; following /mission/status")

    def _on_pose(self, msg):
        for p in msg.pose:
            if p.name == "hospital_bed":
                with self.lock:
                    self.bed = (p.position.x, p.position.y, p.position.z, 2 * math.atan2(p.orientation.z, p.orientation.w))
                return

    def _on_joint(self, msg):
        self.joint = msg.data                                    # "attached" / "detached"

    def _joint(self, attach, wait=3.0):
        """Attach the sitting patient to the bed (where it is now relative to the bed) or detach it; waits for the
        joint's state (published on change)."""
        want = "attached" if attach else "detached"
        if self.joint == want:
            return True
        t = time.time()
        while time.time() - t < wait:
            (self.pub_attach if attach else self.pub_detach).publish(Empty())
            t1 = time.time()
            while time.time() - t1 < 0.3:
                if self.joint == want:
                    return True
                time.sleep(0.02)
        self.get_logger().warn(f"patient joint not {want} (state {self.joint})")
        return False

    def _set(self, name, x, y, z, yaw):
        m = Pose(); m.name = name
        m.position.x, m.position.y, m.position.z = x, y, z
        m.orientation.z, m.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        try:
            self.gz.request("/world/hospital/set_pose", m, Pose, Boolean, 500)
        except Exception as e:                                   # noqa: BLE001
            self.get_logger().warn(f"set_pose {name}: {e}")

    def _lie_in(self, room):
        p = lie_pose(room)
        self._set("patient_sitting", *HIDDEN)
        if p:
            self._set("patient_lying", *p); self.get_logger().info(f"patient lying in {room} at {tuple(round(v, 2) for v in p)}")
        else:
            self._set("patient_lying", *HIDDEN)

    def _on_status(self, m):
        """State, not events (a message may be missed): before the handover the patient is in the patient room or on
        the bed, after it in the exam room."""
        self.last = m
        if not self.ready:
            return
        s = json.loads(m.data)
        if "patient_room" not in s:
            return
        key = (s["patient_room"], s.get("exam_room"))
        if key != self.mission or s.get("state") == "accepted":
            self.mission = key; self.handed_over = False; self.on_board = None
        on = bool(s.get("patient_on_board"))
        if on == self.on_board:
            return
        if on:                                                   # the bed stands still for the transfer
            self._set("patient_lying", *HIDDEN)
            with self.lock:
                b = self.bed
            self._joint(False)
            if b:
                self._set("patient_sitting", *b)
            time.sleep(0.2)                                      # the pose is applied on the next sim step
            self._joint(True); self.get_logger().info("patient on the bed")
        else:
            if self.on_board:
                self.handed_over = True
            self._joint(False)
            self._lie_in(s["exam_room"] if self.handed_over else s["patient_room"])
        self.on_board = on

    def run(self):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)


def main():
    rclpy.init(); PatientSim().run()


if __name__ == "__main__":
    main()
