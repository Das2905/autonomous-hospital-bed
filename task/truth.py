"""Ground truth for the tests (never used for driving): the bed's true pose from Gazebo, measured at 10 Hz.

    tr = Truth(bed)                   # bed: task/bed.Bed (for TF and sim time)
    tr.people.append(wps)             # an actor's waypoints (task/people.walk), to measure distances to people
    tr.obstacles.append((x, y, yaw, length, width))
    tr.mark()  ...  tr.since(mark)    # numbers over a stretch of the drive

Per sample: clearance of the true bed outline to walls / fixtures (task/hospital.clearance), localisation error
(TF map -> base_link vs truth), true speed, and for people (circles of radius 0.25 m around the actor) and placed
obstacles (rectangles): the gap between them and the bed outline, and how fast the bed went while a person was
close (< 1.5 m); and the people guard's last decision (/people/status: [speed limit, why, boxes, located, tracks,
LiDAR-only]), to tell a person the guard missed from a limit the bed did not keep.
"""
import math, os, sys, threading, time
import numpy as np
from gz.transport13 import Node as GzNode
from gz.msgs10.pose_v_pb2 import Pose_V
from rclpy.time import Time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "description"))
from hospital import clearance, map_to_world  # noqa: E402
from people import actor_pose  # noqa: E402
from urdf import FOOTPRINT  # noqa: E402

HX, HY = max(p[0] for p in FOOTPRINT), max(p[1] for p in FOOTPRINT)
PERSON_R = 0.25
CLOSE = 1.5


def outline_gap(bx, by, byaw, px, py):
    """Distance from the point (px, py) to the bed outline at (bx, by, byaw); 0 inside."""
    c, s = math.cos(byaw), math.sin(byaw); dx, dy = px - bx, py - by
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return math.hypot(max(abs(lx) - HX, 0.0), max(abs(ly) - HY, 0.0))


def rect_gap(bed, rect):
    """Gap between the bed outline and an obstacle rectangle (x, y, yaw, length, width): sampled on the obstacle's
    outline (5 cm), good enough for clearances of centimetres."""
    x, y, yaw, L, W = rect; c, s = math.cos(yaw), math.sin(yaw); best = 9.9
    for u in np.linspace(-L / 2, L / 2, max(int(L / 0.05), 2)):
        for v in (-W / 2, W / 2):
            best = min(best, outline_gap(*bed, x + c * u - s * v, y + s * u + c * v))
    for v in np.linspace(-W / 2, W / 2, max(int(W / 0.05), 2)):
        for u in (-L / 2, L / 2):
            best = min(best, outline_gap(*bed, x + c * u - s * v, y + s * u + c * v))
    return best


class Truth:
    def __init__(self, bed):
        self.bed = bed; self.lock = threading.Lock(); self.pose = None; self.samples = []; self._t = 0.0; self._prev = None
        self.people = []; self.obstacles = []; self.worst = {}   # person index -> (gap, t, bed pose, v)
        self.guard = None                                        # the people guard's last decision (/people/status)
        try:
            from std_msgs.msg import String
            bed.nav.create_subscription(String, "/people/status", self._on_guard, 10)
        except Exception:
            pass
        self.gz = GzNode(); self.gz.subscribe(Pose_V, "/world/hospital/dynamic_pose/info", self._on)
        t0 = time.time()
        while self.pose is None and time.time() - t0 < 10:
            time.sleep(0.1)

    def _on_guard(self, m):
        import json
        d = json.loads(m.data)
        self.guard = [d["lim"], d["why"], d["boxes"], d["located"], len(d["tracks"]), len(d["lidar"])]

    def _on(self, msg):
        for p in msg.pose:
            if p.name != "hospital_bed":
                continue
            pose = (p.position.x, p.position.y, 2 * math.atan2(p.orientation.z, p.orientation.w)); self.pose = pose
            if time.time() - self._t < 0.1:
                return
            self._t = time.time(); t = self.bed.sim_time()
            v = 0.0
            if self._prev and t > self._prev[0]:
                v = math.hypot(pose[0] - self._prev[1][0], pose[1] - self._prev[1][1]) / (t - self._prev[0])
            self._prev = (t, pose)
            loc = None
            try:
                tf = self.bed.dp.tf.lookup_transform("map", "base_link", Time())
                wx, wy, _ = map_to_world(tf.transform.translation.x, tf.transform.translation.y)
                loc = math.hypot(wx - pose[0], wy - pose[1])
            except Exception:
                pass
            gaps = [outline_gap(*pose, *actor_pose(w, t)[:2]) - PERSON_R for w in self.people]
            person = min(gaps, default=9.9)
            for i, g in enumerate(gaps):
                if g < self.worst.get(i, (9.9,))[0]:
                    self.worst[i] = (g, t, tuple(round(c, 2) for c in pose), v, tuple(round(c, 2) for c in actor_pose(self.people[i], t)[:2]))
            obst = min((rect_gap(pose, r) for r in self.obstacles), default=9.9)
            with self.lock:
                self.samples.append(dict(t=t, pose=pose, v=v, wall=clearance(*pose), loc=loc, person=person, obst=obst,
                                         guard=self.guard))

    def mark(self):
        with self.lock:
            return len(self.samples)

    def since(self, mark=0):
        with self.lock:
            S = self.samples[mark:]
        if not S:
            return {}
        loc = [s["loc"] for s in S if s["loc"] is not None]
        near = [s["v"] for s in S if s["person"] < CLOSE]
        return dict(wall=min(s["wall"] for s in S), person=min(s["person"] for s in S), obst=min(s["obst"] for s in S),
                    loc=loc, loc_max=max(loc, default=float("nan")), v_near_person=max(near, default=0.0),
                    v_max=max(s["v"] for s in S), t=S[-1]["t"] - S[0]["t"])
