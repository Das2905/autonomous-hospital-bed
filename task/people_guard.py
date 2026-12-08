"""People guard: the bed slows to walking pace near people it sees with its cameras and LiDAR (ROS 2 node).

    started by launch/navigation.launch.py;  ./run.sh python task/people_guard.py  on its own

Every 0.25 s: persons in the latest colour frame (task/people.py PersonDetector, YOLO11n), each located with the depth
camera, transformed into base_link and map with TF. Two cameras: the foot end's (/camera, forward) and the head end's
(/camera_rear, backward; 640 x 360). The one facing the way the bed travels (the head end's while it backs out of a
room, /odom) every step, the other every second step (YOLO is the node's main cost). Out:
  * /people          geometry_msgs/PoseArray (map): where the people are (RViz, the mission log, the evaluation);
  * /people/image    sensor_msgs/Image: the camera frame with the boxes and distances, 2 Hz (RViz);
  * /people/detections  std_msgs/String, JSON {t, w, h, boxes: [[x1, y1, x2, y2, confidence, m ahead]]} (the video);
  * /people/status   std_msgs/String, JSON {t, lim, why, age_cam, age_scan, boxes, located, tracks, lidar}: each
                     step's speed limit and what set it (the tests record it with the ground truth);
  * /people/cloud    sensor_msgs/PointCloud2 (map), 4 Hz, always (empty when nobody is near): every person as a
                     ring of points 0.5 m around them. A person the camera has seen is followed on the LiDAR (beside
                     and behind the bed the camera does not see them) while the scan shows a leg-sized cluster there
                     that is not a mapped wall, for up to 60 s, but only 8 s once it has not moved 0.5 m in 8 s
                     (a track can latch onto a door leaf or a fixture; its ring blocked the bed at a door). Also an obstacle source of both costmaps: the planner and the
                     controller keep the whole bed outline (a long bed's swinging end too) off people; A source of Nav2's collision monitor: its stop zones are only +-0.55 m wide (door
                     jambs must not stop a door pass), the ring keeps them 0.5 m further from people, and only people;
  * /speed_limit     nav2_msgs/SpeedLimit (absolute m/s) for Nav2's controller and task/door_pass.py: a person
                     less than 3 m beyond the end the bed travels towards or 1.6 m beside the bed -> 0.3 m/s,
                     less than 6 m -> 0.5 m/s, otherwise no limit. Beside the bed the cameras see nobody: someone who walks up from behind or along the bed, or stops beside it while it
                     stands, was never tracked. So the LiDAR also counts on its own: a leg-sized cluster (a scan
                     segment 3 cm - 0.7 m long, cut where the range jumps > 0.15 m, so not part of a wall) that is
                     off the map (0.3 m dilated: AMCL is off by up to 0.5 m) within 1.6 m of the outline, in 2 scans
                     in a row, is a person too: 0.3 m/s, kept 1 s after the LiDAR last saw it; once it has moved
                     0.8 m (in the map) also a ring in /people/cloud, for as long as it is followed, standing or not.
                     Unmapped things that look like legs (a wheelchair) slow the bed too, but never move: no ring
                     (a ring round a parked wheelchair closed the gap beside a parked bed: 12 min stuck); unless a
                     camera has seen the spot clearly in 3 fresh frames (a line of sight to 1 m above it, 0.6-6 m
                     away) with no person there: not a person, no slowing; a LiDAR-only person who drops out of the
                     scan while within 1.6 m of the outline is remembered there for up to 10 s (slow, no ring);
                     held 2 s after the person was last seen (a person can be hidden for a frame or two).
                     Blind -> 0.3 m/s too: a camera frame older than 0.6 s or a scan older than 0.5 s (under load the
                     bridge and this node lag; a stale frame showing nobody let the bed pass a person at 0.8 m/s).
  * /obstacles/depth sensor_msgs/PointCloud2 (camera_optical_frame), 4 Hz: depth points 5 cm - 1.5 m above the floor
                     (the bed's height with a patient): what the LiDARs' single plane (0.396 m) misses, a parked bed's
                     chassis and its frame and mattress overhanging it, a wheelchair's footrest, seat and backrest, a
                     handrail; people's boxes left out (their ring is in /people/cloud). A marking source of the
                     costmaps' depth_layer, which the LiDAR does not clear (its rays pass over / under these);
  * /obstacles/floor sensor_msgs/PointCloud2 (camera_optical_frame), 4 Hz: depth points on the floor, the depth_layer's
                     clearing source (an object taken away is cleared once the camera sees the floor there).
The basic safety does not depend on this node: the collision monitor stops the bed for anything on the LiDAR,
person or not; this node adds the extra margin for people (and if it stops publishing the cloud, the collision
monitor stops the bed: an outdated source counts as a blocked one).
The rear camera covers the corridor when the bed backs out of a room (0.2 m/s): people behind it get their ring
at once, before they have moved, and the 0.3 / 0.5 m/s limits apply to the way it backs.
"""
import json, math, os, sys, time
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import Odometry
from nav2_msgs.msg import SpeedLimit
from sensor_msgs.msg import CameraInfo, Image, LaserScan, PointCloud2, PointField
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task")); sys.path.insert(0, os.path.join(ROOT, "description"))
from people import PersonDetector, locate  # noqa: E402
from urdf import FOOTPRINT  # noqa: E402

FRONT = max(p[0] for p in FOOTPRINT)                 # foot end, m ahead of base_link
ZONES = ((3.0, 0.3), (6.0, 0.5))                     # (distance ahead of the foot end, speed limit m/s)
LANE = 2.0                                           # |y| in base_link: people beside the bed's way count
HOLD = 2.0
RING = 0.5                                           # m: ring of points around a person (collision monitor)
KEEP_CAM = 1.5                                       # s a person is kept after the camera last saw them ...
KEEP_LIDAR, TRACK_R, LEGS = 1.0, 0.45, 0.7           # ... or while the LiDAR has a compact cluster (< 0.7 m) there
STATIC_DILATE = 3                                    # cells (0.15 m): scan points this close to a mapped wall are walls
WIDE_DILATE = 6                                      # cells (0.3 m): the same for clusters the camera has not confirmed
SEG_JUMP, SEG_LEN, SEG_PTS = 0.15, (0.03, 0.7), 3    # LiDAR-only people: segment cut, length range (m), min. points
UNSEEN_SCANS = 2                                     # ... in this many scans in a row
REMEMBER = 10.0                                      # s a LiDAR-only person who vanishes right beside the bed (within
                                                     # BESIDE of the outline) is remembered where last seen: slow, no
                                                     # ring. A walker who walked through the stopped bed and stood
                                                     # 0.65 m beside it dropped out of the scan; 0.77 m/s past them
MOVED = 0.8                                          # m a LiDAR-only cluster must move to get a ring (a person, not a
                                                     # wheelchair, whose centre shifts as the bed sees other sides of it)
MAX_UNCONFIRMED = 60.0                               # s a track lives on the LiDAR alone at most ...
STILL_DROP, STILL_R = 8.0, 0.5                       # ... and 8 s once it has not moved 0.5 m for 8 s:
                                                     # a track can latch onto anything compact off the map (a door
                                                     # leaf, a fixture); its ring kept the bed shuffling at a door for
                                                     # 200 s. Someone who stays beside the bed is still a LiDAR-only
                                                     # person (0.3 m/s; a ring once they have walked 0.8 m)
STALE_CAM, STALE_SCAN = 0.6, 0.5                     # s: older camera frame / scan = blind -> 0.3 m/s (both 10 Hz)
VETO_N, VETO_Z, VETO_RANGE = 3, 1.0, (0.6, 6.0)       # a LiDAR-only cluster a fresh camera has seen clearly (line of
                                                     # sight to 1 m above it, 0.6-6 m away) with no person there in
                                                     # 3 frames is not a person (a wheelchair, a trolley): no slowing
BESIDE = 1.6                                         # m: a person this close to the bed's outline -> 0.3 m/s
                                                     # (1 m + braking: 0.8 -> 0.3 m/s at 0.35 m/s^2 takes ~0.8 m)
DEPTH_Z = (0.05, 1.5)                                # m above the floor: obstacles from the depth camera
DEPTH_RANGE, STRIDE = 5.0, 4                           # m; every 4th depth pixel (212 x 120)


def _img(m):
    a = np.frombuffer(bytes(m.data), np.uint8 if m.encoding in ("rgb8", "bgr8") else np.float32)
    if m.encoding in ("rgb8", "bgr8"):
        a = a.reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        return a[:, :, ::-1] if m.encoding == "bgr8" else a
    return a.reshape(m.height, m.step // 4)[:, :m.width]


def _tf_R(t):
    q = t.transform.rotation; w, x, y, z = q.w, q.x, q.y, q.z
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R, np.array([t.transform.translation.x, t.transform.translation.y, t.transform.translation.z])


def _tf_point(t, p):
    R, tr = _tf_R(t)
    return R @ np.asarray(p) + tr


class Cam:
    """One colour + depth camera: its latest messages and intrinsics. sign +1: looks forward (foot end), -1: back."""
    def __init__(self, node, ns, frame, sign):
        self.ns, self.frame, self.sign = ns, frame, sign
        self.rgb = self.depth = self.Kc = self.Kd = self.Kc_size = None
        q = qos_profile_sensor_data
        node.create_subscription(Image, f"/{ns}/image", lambda m: setattr(self, "rgb", m), q)
        node.create_subscription(Image, f"/{ns}/depth/image", lambda m: setattr(self, "depth", m), q)
        node.create_subscription(CameraInfo, f"/{ns}/camera_info", lambda m: self._info(m, "Kc"), q)
        node.create_subscription(CameraInfo, f"/{ns}/depth/camera_info", lambda m: self._info(m, "Kd"), q)

    def _info(self, m, key):
        setattr(self, key, np.array(m.k).reshape(3, 3))
        if key == "Kc":
            self.Kc_size = (m.width, m.height)

    def ready(self):
        return (self.rgb is not None and self.depth is not None and self.Kc is not None and self.Kd is not None
                and self.Kc_size == (self.rgb.width, self.rgb.height))

    def stamp(self):
        return -1e9 if self.rgb is None else self.rgb.header.stamp.sec + self.rgb.header.stamp.nanosec * 1e-9


class PeopleGuard(Node):
    def __init__(self):
        super().__init__("people_guard")
        self.det = PersonDetector(os.path.join(ROOT, "models", "yolo11n.onnx"))
        self.seen_t = -1e9; self.limit = 0.0; self.last_img = 0.0; self.n = 0; self.v = 0.0
        self.scan_t = -1e9                                   # stamp of the last scan (sim s)
        self.front = Cam(self, "camera", "camera_optical_frame", +1)
        self.rear = Cam(self, "camera_rear", "camera_rear_optical_frame", -1)
        self.create_subscription(Odometry, "/odom", lambda m: setattr(self, "v", m.twist.twist.linear.x), 10)
        self.pub_people = self.create_publisher(PoseArray, "/people", 10)
        self.pub_img = self.create_publisher(Image, "/people/image", 2)
        self.pub_limit = self.create_publisher(SpeedLimit, "/speed_limit", 10)
        self.pub_cloud = self.create_publisher(PointCloud2, "/people/cloud", 10)
        self.pub_det = self.create_publisher(String, "/people/detections", 10)
        self.pub_status = self.create_publisher(String, "/people/status", 10)
        self.pub_depth = self.create_publisher(PointCloud2, "/obstacles/depth", 10)
        self.pub_floor = self.create_publisher(PointCloud2, "/obstacles/floor", 10)
        self.tracks = []                                     # [x, y (map), t camera, t lidar, x, y, t: last 0.5 m step]
        self.lidar_only = []                                 # [x, y (map), t last seen, scans seen, x0, y0, moved,
                                                     #  frames a camera saw clearly with no person there]
        self._static_map()
        self.create_subscription(LaserScan, "/scan", self._lidar, qos_profile_sensor_data)
        self.tf = Buffer(); self.tfl = TransformListener(self.tf, self)
        self.create_timer(0.25, self.step)

    def _limit(self, nearest, why, now, cam_t=-1e9, **extra):
        """Publish the speed limit for 'nearest' (m ahead of the foot end; 0 = beside; None = nobody) and why. Blind
        (camera frame or scan too old: the bridge or this node lagging under load) counts as someone beside: the
        last frame and scan showing nobody does not mean nobody is there now."""
        age_c, age_s = now - cam_t, now - self.scan_t
        if age_c > STALE_CAM or age_s > STALE_SCAN:
            nearest = 0.0; why = f"blind ({why or 'camera'} {min(age_c, 99):.1f} s, scan {min(age_s, 99):.1f} s old)"
        if nearest is not None and nearest < ZONES[-1][0]:
            lim = next(v for d, v in ZONES if nearest < d)
            if lim < self.limit or self.limit == 0.0 or now - self.seen_t > HOLD:
                self.limit = lim
            self.seen_t = now
        elif now - self.seen_t > HOLD:
            self.limit = 0.0                                       # nav2: 0 = no speed limit
        s = SpeedLimit(); s.header.stamp = self.get_clock().now().to_msg(); s.header.frame_id = "base_link"
        s.percentage = False; s.speed_limit = float(self.limit); self.pub_limit.publish(s)
        self.pub_status.publish(String(data=json.dumps(dict(                 # why, for the tests (task/truth.py)
            t=round(now, 2), lim=self.limit, why=why, age_cam=round(min(age_c, 99), 2), age_scan=round(min(age_s, 99), 2),
            boxes=extra.get("boxes", 0), located=extra.get("located", 0),
            tracks=[[round(k[0], 2), round(k[1], 2)] for k in self.tracks],
            lidar=[[round(o[0], 2), round(o[1], 2), o[3], o[6], o[7]] for o in self.lidar_only],
            cams=extra.get("cams", []), v=round(self.v, 2)))))

    def _lookup(self, frame, cam, stamp):
        try:
            return self.tf.lookup_transform(frame, cam, Time.from_msg(stamp))
        except Exception:
            return self.tf.lookup_transform(frame, cam, Time())

    def _depth_obstacles(self, cam, depth, boxes, tm, header):
        """Depth points in the camera's optical frame (the costmaps raytrace from the camera), split by their height
        above the floor (map frame): /obstacles/depth (DEPTH_Z) and /obstacles/floor (below it, every 3rd point)."""
        Kc, Kd = cam.Kc, cam.Kd
        vv, uu = np.mgrid[0:depth.shape[0]:STRIDE, 0:depth.shape[1]:STRIDE]
        d = depth[::STRIDE, ::STRIDE]
        ok = np.isfinite(d) & (d > 0.3) & (d < DEPTH_RANGE)
        for b in boxes:                                          # people: their ring, not these clouds
            u0, u1 = (Kd[0, 0] * (np.array([b[0], b[2]]) - Kc[0, 2]) / Kc[0, 0] + Kd[0, 2])
            v0, v1 = (Kd[1, 1] * (np.array([b[1], b[3]]) - Kc[1, 2]) / Kc[1, 1] + Kd[1, 2])
            w, h = u1 - u0, v1 - v0
            ok &= ~((uu > u0 - 0.15 * w) & (uu < u1 + 0.15 * w) & (vv > v0 - 0.05 * h) & (vv < v1 + 0.10 * h))
        z = d[ok]
        P = np.c_[(uu[ok] - Kd[0, 2]) / Kd[0, 0] * z, (vv[ok] - Kd[1, 2]) / Kd[1, 1] * z, z].astype(np.float32)
        R, tr = _tf_R(tm)
        hgt = P @ R[2] + tr[2]
        self.pub_depth.publish(_xyz_cloud(P[(hgt > DEPTH_Z[0]) & (hgt < DEPTH_Z[1])], header))
        self.pub_floor.publish(_xyz_cloud(P[hgt <= DEPTH_Z[0]][::3], header))

    def _people(self, ring=False):
        """Everyone to slow for: the tracks (seen by the camera) and the LiDAR-only people seen in UNSEEN_SCANS scans
        in a row that no track explains; ring=True: only those to keep the 0.5 m ring around (the tracks, and the
        LiDAR-only ones that have moved: a person, not a wheelchair)."""
        now = getattr(self, "now", 0.0)
        return self.tracks + [o for o in self.lidar_only if o[3] >= UNSEEN_SCANS
                              and (not ring or (o[6] and now - o[2] < KEEP_LIDAR))
                              and (o[6] or o[7] < VETO_N)
                              and all(math.hypot(o[0] - k[0], o[1] - k[1]) > 0.7 for k in self.tracks)]

    def _cloud(self):
        self.pub_cloud.publish(_ring_cloud(self._people(ring=True), self.get_clock().now().to_msg()))

    def _static_map(self):
        import yaml
        meta = yaml.safe_load(open(os.path.join(ROOT, "maps", "hospital.yaml")))
        img = cv2.imread(os.path.join(ROOT, "maps", meta["image"]), cv2.IMREAD_GRAYSCALE)
        occ = (img < (1 - meta["occupied_thresh"]) * 255).astype(np.uint8)
        self.static = cv2.dilate(occ, np.ones((2 * STATIC_DILATE + 1,) * 2, np.uint8)).astype(bool)
        self.static_wide = cv2.dilate(occ, np.ones((2 * WIDE_DILATE + 1,) * 2, np.uint8)).astype(bool)
        self.res, self.origin = meta["resolution"], meta["origin"][:2]

    def _is_static(self, X, Y, grid=None):
        grid = self.static if grid is None else grid
        c = ((X - self.origin[0]) / self.res).astype(int); r = grid.shape[0] - 1 - ((Y - self.origin[1]) / self.res).astype(int)
        ok = (c >= 0) & (c < grid.shape[1]) & (r >= 0) & (r < grid.shape[0])
        out = np.ones(len(X), bool); out[ok] = grid[r[ok], c[ok]]
        return out

    def _leg_clusters(self, r, a, t):
        """[(x, y) in map] of the leg-sized segments off the map within BESIDE of the bed's outline in the scan
        (base_scan = base_link at the LiDARs' height; r, a: all beams in angle order), whether or not the camera saw
        a person there."""
        out = []
        fin = np.isfinite(r) & (r < 10.0)
        if fin.sum() < SEG_PTS:
            return out
        x, y = np.where(fin, r * np.cos(a), np.nan), np.where(fin, r * np.sin(a), np.nan)
        brk = ~fin | ~(np.hypot(x - np.roll(x, 1), y - np.roll(y, 1)) <= SEG_JUMP)    # a new segment starts here
        if not brk.any():
            return out
        s0 = int(np.argmax(brk)); idx = np.roll(np.arange(len(r)), -s0)          # start at a cut: no wrap at +-180 deg
        hx, hy = max(p[0] for p in FOOTPRINT), max(p[1] for p in FOOTPRINT)
        q = t.transform.rotation; yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        c, s_ = math.cos(yaw), math.sin(yaw); tx, ty = t.transform.translation.x, t.transform.translation.y
        seg = []
        for i in list(idx) + [None]:
            if i is None or brk[i]:
                if len(seg) >= SEG_PTS:
                    sx, sy = x[seg], y[seg]
                    if SEG_LEN[0] <= math.hypot(sx[-1] - sx[0], sy[-1] - sy[0]) <= SEG_LEN[1] and \
                            max(np.ptp(sx), np.ptp(sy)) <= SEG_LEN[1]:
                        mx, my = float(sx.mean()), float(sy.mean())
                        gap = math.hypot(max(abs(mx) - hx, 0.0), max(abs(my) - hy, 0.0)) - 0.25
                        if gap < BESIDE:
                            X, Y = tx + c * sx - s_ * sy, ty + s_ * sx + c * sy
                            if (~self._is_static(X, Y, self.static_wide)).mean() >= 0.6:
                                out.append((float(X.mean()), float(Y.mean())))
                seg = []
            if i is not None and fin[i]:
                seg.append(i)
        return out

    def _lidar(self, m):
        """Follow the tracked people on the LiDAR, every scan (beside and behind the bed the camera does not see
        them): scan points on mapped walls are left out (dilated static map), a track moves to the centroid of the
        remaining points within 0.45 m if they form a compact cluster (legs); a track the LiDAR no longer supports
        is dropped 1 s later (unless the camera still sees it). Also counts the scans in a row with a person-like
        cluster near the bed that the camera need not have seen (_leg_clusters): self.lidar_only."""
        now = self.get_clock().now().nanoseconds * 1e-9
        self.scan_t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        try:
            t = self.tf.lookup_transform("map", m.header.frame_id, Time())
        except Exception:
            return
        r = np.asarray(m.ranges); a = m.angle_min + np.arange(len(r)) * m.angle_increment
        new, used = [], set()
        for x, y in self._leg_clusters(r, a, t):                   # LiDAR-only people: matched to the last ones
            j = min(range(len(self.lidar_only)), default=None,
                    key=lambda j: math.hypot(self.lidar_only[j][0] - x, self.lidar_only[j][1] - y))
            if j is not None and j not in used and math.hypot(self.lidar_only[j][0] - x, self.lidar_only[j][1] - y) < TRACK_R:
                o = self.lidar_only[j]; used.add(j)
                new.append([x, y, now, o[3] + 1, o[4], o[5], o[6] or math.hypot(x - o[4], y - o[5]) > MOVED, o[7]])
            else:
                new.append([x, y, now, 1, x, y, False, 0])
        R, tr = _tf_R(t); self.now = now
        def beside(o):                                         # o's last position still within BESIDE of the outline
            bx, by, _ = R.T @ (np.array([o[0], o[1], tr[2]]) - tr)
            hx, hy = max(p[0] for p in FOOTPRINT), max(p[1] for p in FOOTPRINT)
            return math.hypot(max(abs(bx) - hx, 0.0), max(abs(by) - hy, 0.0)) - 0.25 < BESIDE
        self.lidar_only = new + [o for j, o in enumerate(self.lidar_only) if j not in used and o[3] >= UNSEEN_SCANS
                                 and (now - o[2] < KEEP_LIDAR or (now - o[2] < REMEMBER and o[7] < VETO_N and beside(o)))]
        if not self.tracks:
            return
        k = np.isfinite(r) & (r > m.range_min) & (r < 10.0)
        pts = np.c_[r[k] * np.cos(a[k]), r[k] * np.sin(a[k]), np.zeros(k.sum())]
        q = t.transform.rotation; yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        c, s_ = math.cos(yaw), math.sin(yaw)
        X = t.transform.translation.x + c * pts[:, 0] - s_ * pts[:, 1]; Y = t.transform.translation.y + s_ * pts[:, 0] + c * pts[:, 1]
        dyn = ~self._is_static(X, Y); X, Y = X[dyn], Y[dyn]
        for tr in self.tracks:
            d = np.hypot(X - tr[0], Y - tr[1]); n = d < TRACK_R
            if n.sum() >= 2:
                px, py = X[n], Y[n]
                if max(np.ptp(px), np.ptp(py)) < LEGS:
                    tr[0], tr[1], tr[3] = float(px.mean()), float(py.mean()), now
                    if math.hypot(tr[0] - tr[4], tr[1] - tr[5]) > STILL_R:
                        tr[4], tr[5], tr[6] = tr[0], tr[1], now

    def _veto(self, cam, depth, boxes, tm):
        """LiDAR-only clusters this camera frame shows clearly (a line of sight to VETO_Z above them) with no person
        box there: their count of clear frames goes up; a person box there resets it."""
        R, tr = _tf_R(tm)                                        # optical -> map
        W, H = cam.Kc_size
        for o in self.lidar_only:
            if o[6]:
                continue
            pc = R.T @ (np.array([o[0], o[1], VETO_Z]) - tr)
            if not VETO_RANGE[0] < pc[2] < VETO_RANGE[1]:
                continue
            u = cam.Kc[0, 0] * pc[0] / pc[2] + cam.Kc[0, 2]; v = cam.Kc[1, 1] * pc[1] / pc[2] + cam.Kc[1, 2]
            if not (0.05 * W < u < 0.95 * W and 0.05 * H < v < 0.95 * H):
                continue
            if any(b[0] - 0.2 * (b[2] - b[0]) <= u <= b[2] + 0.2 * (b[2] - b[0]) and b[1] <= v <= b[3] + 0.1 * (b[3] - b[1])
                   for b in boxes):
                o[7] = 0; continue
            ud = int(cam.Kd[0, 0] * pc[0] / pc[2] + cam.Kd[0, 2]); vd = int(cam.Kd[1, 1] * pc[1] / pc[2] + cam.Kd[1, 2])
            win = depth[max(vd - 2, 0):vd + 3, max(ud - 2, 0):ud + 3]
            d = win[np.isfinite(win) & (win > 0)]
            if d.size == 0 or float(np.median(d)) > pc[2] - 0.3:   # nothing nearer than the point: it is in view
                o[7] += 1

    def _camera(self, cam, now, travel):
        """YOLO on cam's latest frame: people located in map (fresh tracks) and, if this camera looks the way the bed
        travels, the nearest in its lane (m beyond the bed's end). None if the camera or TF is not there."""
        if not cam.ready():
            return None
        m = cam.rgb; rgb, depth = _img(m), _img(cam.depth)
        boxes = self.det(rgb)
        try:
            tb, tm = (self._lookup(f, cam.frame, m.header.stamp) for f in ("base_link", "map"))
        except Exception:
            return None
        nearest = None; found = []; fresh = []
        for b in boxes:
            p = locate(b, depth, cam.Kc, cam.Kd)
            if p is None:
                found.append((b, None)); continue
            pb, pm = _tf_point(tb, p), _tf_point(tm, p)
            fresh.append([float(pm[0]), float(pm[1]), now, now, float(pm[0]), float(pm[1]), now])
            ahead = cam.sign * pb[0] - FRONT                     # beyond the end this camera looks out of
            found.append((b, ahead))
            if travel and abs(pb[1]) < LANE and ahead > -0.5 and (nearest is None or ahead < nearest):
                nearest = ahead
        if now - cam.stamp() < STALE_CAM:
            self._veto(cam, depth, boxes, tm)
        return dict(m=m, rgb=rgb, depth=depth, boxes=boxes, tm=tm, found=found, fresh=fresh, nearest=nearest)

    def step(self):
        """Every 0.25 s: the camera facing the way the bed travels (the foot end's, the head end's when backing),
        the other one every second step; tracks, rings, the speed limit."""
        now = self.get_clock().now().nanoseconds * 1e-9; self.n += 1
        back = self.v < -0.02
        lead, other = (self.rear, self.front) if back else (self.front, self.rear)
        res = {}
        for cam in [lead] + ([other] if self.n % 2 == 0 else []):
            r = self._camera(cam, now, cam is lead)
            if r is not None:
                res[cam.ns] = r
        fresh = [k for r in res.values() for k in r["fresh"]]
        nearest = min((r["nearest"] for r in res.values() if r["nearest"] is not None), default=None)
        out = PoseArray(); out.header.frame_id = "map"; out.header.stamp = self.get_clock().now().to_msg()
        for k in fresh:
            ps = Pose(); ps.position.x, ps.position.y = k[0], k[1]; ps.orientation.w = 1.0; out.poses.append(ps)
        if res:
            self.pub_people.publish(out)
        f = res.get("camera")
        if f is not None:                                       # the front camera: depth obstacles, the video's boxes
            self._depth_obstacles(self.front, f["depth"], f["boxes"], f["tm"], self.front.depth.header)
            m = f["m"]
            self.pub_det.publish(String(data=json.dumps(dict(
                t=m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, w=m.width, h=m.height,
                boxes=[[round(float(v), 1) for v in b[:4]] + [round(float(b[4]), 2), None if d is None else round(float(d), 2)]
                       for b, d in f["found"]]))))
        # tracks: camera detections, followed on the LiDAR; a ring for the collision monitor
        self.tracks = fresh + [k for k in self.tracks
                               if (now - k[2] < KEEP_CAM or now - k[3] < KEEP_LIDAR) and now - k[2] < MAX_UNCONFIRMED
                               and (now - k[2] < STILL_DROP or now - k[6] < STILL_DROP)
                               and all(math.hypot(k[0] - g[0], k[1] - g[1]) > 0.7 for g in fresh)]
        self._cloud()
        why = None if nearest is None else f"{'rear ' if back else ''}camera {nearest:.1f}"
        if lead.ns not in res:
            why = "no camera" if not lead.ready() else "no tf"
        try:                                                    # anyone close beside / behind the bed: slow
            tbo = self.tf.lookup_transform("base_link", "map", Time())
            for k in self._people():
                x, y, _ = _tf_point(tbo, (k[0], k[1], 0.0))
                gap = math.hypot(max(abs(x) - FRONT, 0.0), max(abs(y) - max(p[1] for p in FOOTPRINT), 0.0)) - 0.25
                if gap < BESIDE:
                    nearest = min(nearest, 0.0) if nearest is not None else 0.0
                    why = f"{'track' if any(k is t for t in self.tracks) else 'lidar'} beside {gap:.1f}"
        except Exception:
            nearest, why = 0.0, "no tf"                             # cannot tell who is beside: slow
        self._limit(nearest, why, now, lead.stamp(), cams=sorted(res),
                    boxes=sum(len(r["found"]) for r in res.values()),
                    located=sum(d is not None for r in res.values() for _, d in r["found"]))
        if f is not None and time.time() - self.last_img > 0.5 and self.pub_img.get_subscription_count():
            self.last_img = time.time(); img = f["rgb"].copy()
            for b, d in f["found"]:
                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 3)
                cv2.putText(img, f"person {b[4]:.2f}" + (f"  {d:.1f} m" if d is not None else ""),
                            (int(b[0]), max(int(b[1]) - 10, 20)), 0, 0.9, (0, 200, 0), 2)
            cv2.putText(img, f"speed limit {self.limit:.1f} m/s" if self.limit else "no speed limit", (20, 40), 0, 1.1,
                        (255, 80, 0) if self.limit else (0, 160, 0), 3)
            im = Image(); im.header = f["m"].header; im.height, im.width = img.shape[:2]; im.encoding = "rgb8"
            im.step = im.width * 3; im.data = img.tobytes(); self.pub_img.publish(im)

def _xyz_cloud(pts, header):
    c = PointCloud2(); c.header.frame_id = "camera_optical_frame"; c.header.stamp = header.stamp
    c.height = 1; c.width = len(pts)
    c.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
    c.is_bigendian = False; c.point_step = 12; c.row_step = 12 * len(pts); c.is_dense = True
    c.data = np.ascontiguousarray(pts, np.float32).tobytes()
    return c


def _ring_cloud(tracks, stamp):
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    pts = [np.c_[k[0] + RING * np.cos(a), k[1] + RING * np.sin(a), np.full(len(a), 0.5)] for k in tracks]
    pts = np.vstack(pts + [np.c_[[k[0] for k in tracks], [k[1] for k in tracks], [0.5] * len(tracks)]]).astype(np.float32) \
        if tracks else np.zeros((0, 3), np.float32)
    c = PointCloud2(); c.header.frame_id = "map"; c.header.stamp = stamp; c.height = 1; c.width = len(pts)
    c.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
    c.is_bigendian = False; c.point_step = 12; c.row_step = 12 * len(pts); c.is_dense = True; c.data = pts.tobytes()
    return c


def main():
    rclpy.init(); n = PeopleGuard()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
