"""Room identification: is the door in front of the bed the room the mission wants? Three independent cues must agree.

1. AprilTag (tag36h11, 360 mm, on the sign beside every door): the ID names the room (cad/hospital.json "tags");
2. position: the tag's 3D position from the camera (solvePnP on its corners, camera pose from TF) must match where
   that tag hangs in the map (< 0.5 m), so a tag seen through a door, a sign misplaced or a copied tag do not count;
3. colour: the band at the top of the sign, measured relative to the sign's white panel (cancels the lighting),
   must be the colour of the room's type (MRI blue, CT teal, X-ray red, patient green, ...).
"verified" only when all three hold for the expected room; anything else is reported with the reason, so the
mission manager can stop instead of entering the wrong room.

Pure functions (detect, band_colour, classify, verify) work on an RGB image and a camera pose; RoomIdentifier wraps
them for ROS (front camera /camera/image + /camera/camera_info, TF map -> camera_optical_frame).
"""
import math, os, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hospital import H, world_to_map  # noqa: E402

TAG = 0.36                                                    # black square edge (m)
TAGS = {t["id"]: t for t in H["tags"]}
_DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                               cv2.aruco.DetectorParameters())


def _lin(c):
    """sRGB (0..1) -> linear light."""
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# reference colour of each room type: the band albedo in linear light (the white panel is 1.0)
TYPE_COLOUR = {}
for _t in H["tags"]:
    TYPE_COLOUR.setdefault(_t["type"], _lin(_t["colour"]))


def tag_centre_world(tid):
    t = TAGS[tid]
    return np.array([(a + b) / 2 for a, b in zip(t["tag_min"], t["tag_max"])])


def door_tags(room):
    """Tag ids on the sign(s) beside the room's doors."""
    return [t["id"] for t in H["tags"] if t["room"] == room]


def sign_bearing(room, x, y, yaw):
    """Bearing (rad, + = left) from a camera at the world pose (x, y, yaw) to the nearest sign of the room: if it is
    off the edge of the view, the bed turns this much (less ~10 deg) to read it."""
    best = None
    for tid in door_tags(room):
        c = tag_centre_world(tid); d = math.hypot(c[0] - x, c[1] - y)
        if best is None or d < best[0]:
            best = (d, math.remainder(math.atan2(c[1] - y, c[0] - x) - yaw, 2 * math.pi))
    return best[1] if best else 0.0


def detect(rgb, K):
    """AprilTags in an RGB image: [{id, corners (4x2: TL TR BR BL), t (tag centre in the optical frame, m)}]."""
    corners, ids, _ = _DET.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    out = []
    if ids is None:
        return out
    obj = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], np.float32) * TAG / 2
    for c, i in zip(corners, ids.flatten()):
        c = c.reshape(4, 2)
        ok, rvec, tvec = cv2.solvePnP(obj, c.astype(np.float32), np.asarray(K, np.float32), None,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            out.append({"id": int(i), "corners": c, "t": tvec.flatten()})
    return out


def band_colour(rgb, corners):
    """Colour of the band above the tag relative to the white panel beside it (linear light), from the tag's own
    corners: the sign is planar, so a homography from the tag square (u, v in tag edges, v down) reaches the band
    (45..155 mm above the tag) and the white panel (275 mm either side of it)."""
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(corners))

    def sample(u0, u1, v0, v1):
        u, v = np.meshgrid(np.linspace(u0, u1, 12), np.linspace(v0, v1, 6))
        p = cv2.perspectiveTransform(np.float32(np.c_[u.ravel(), v.ravel()])[None], Hm)[0]
        x = np.clip(p[:, 0].round().astype(int), 0, rgb.shape[1] - 1); y = np.clip(p[:, 1].round().astype(int), 0, rgb.shape[0] - 1)
        return np.median(_lin(rgb[y, x] / 255.0), axis=0)
    band = sample(0.05, 0.95, -0.38, -0.18)
    white = np.maximum((sample(-0.6, -0.2, 0.2, 0.8) + sample(1.2, 1.6, 0.2, 0.8)) / 2, 1e-3)
    return band / white


def classify(refl):
    """Nearest room-type colour -> (type, distance, margin to the second nearest)."""
    d = sorted((float(np.linalg.norm(refl - c)), k) for k, c in TYPE_COLOUR.items())
    return d[0][1], d[0][0], d[1][0] - d[0][0]


def verify(detections, cam_to_map, expected_room, max_pos_err=0.5):
    """detections: from detect() (with "colour" added by the caller); cam_to_map(t) -> map xyz of an optical-frame
    point. Returns (verified, report): verified when a tag of expected_room is seen, sits where that tag hangs in
    the map and its band has the room's type colour."""
    room_type = {r["id"]: r["type"] for r in H["rooms"]}.get(expected_room)
    seen = []
    for d in detections:
        tid = d["id"]
        rec = {"id": tid, "room": TAGS[tid]["room"] if tid in TAGS else "?"}
        if tid in TAGS:
            wx, wy, wz = tag_centre_world(tid); mx, my, _ = world_to_map(wx, wy)
            px, py, pz = cam_to_map(d["t"])
            rec["pos_err"] = round(math.hypot(px - mx, py - my), 2)
        if "colour" in d:
            rec["colour"], rec["colour_dist"], _ = classify(d["colour"])
        rec["ok"] = (tid in TAGS and TAGS[tid]["room"] == expected_room and rec.get("pos_err", 9) <= max_pos_err
                     and rec.get("colour") == room_type)
        seen.append(rec)
    ok = any(r["ok"] for r in seen)
    if ok:
        why = "verified"
    elif not seen:
        why = "no tag seen"
    else:
        r = next((r for r in seen if r["room"] == expected_room), seen[0])
        why = ("wrong room: " + r["room"] if r["room"] != expected_room else
               f"tag {r['id']} is {r.get('pos_err')} m from where it belongs" if r.get("pos_err", 9) > max_pos_err else
               f"band colour {r.get('colour')} is not {room_type}")
    return ok, {"expected": expected_room, "type": room_type, "result": why, "seen": seen}


class RoomIdentifier:
    """Room check on the live front camera, for the mission (ROS 2):

        rid = RoomIdentifier(node, door_pass)     # door_pass: task/door_pass.DoorPass (TF buffer, spinning, turning)
        ok, report = rid.check("14")              # bed standing at the room's approach pose, facing the door

    Takes a camera frame that arrived after the bed stopped, puts each tag into the map with TF
    map -> camera_optical_frame, and runs verify(). If the room's sign is not read (a sign beside a 2 m door is off
    the edge of the 69 deg view), the bed turns towards where the map says the sign hangs, looks again and turns back.
    rid.recheck(other_room) re-runs verify() on the last frame for another room (it must refuse)."""

    def __init__(self, node, door_pass, image_topic="/camera/image", info_topic="/camera/camera_info"):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        self.node = node; self.dp = door_pass; self.K = None; self.img = None; self.n = 0; self.last = None
        node.create_subscription(Image, image_topic, self._on_img, qos_profile_sensor_data)
        node.create_subscription(CameraInfo, info_topic, self._on_info, qos_profile_sensor_data)

    def _on_info(self, m):
        if self.img is None or (m.width, m.height) == (self.img.width, self.img.height):   # only the colour camera's
            self.K = np.array(m.k).reshape(3, 3); self.K_size = (m.width, m.height)

    def _on_img(self, m):
        self.img = m; self.n += 1

    @staticmethod
    def _rgb(m):
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        if m.encoding.lower().startswith("bgr"):
            a = a[:, :, ::-1]
        return np.ascontiguousarray(a)

    def glance_start(self):
        self.glances = []; self._glance_n = self.n; self._glance_t = 0.0
        self.glance_stats = dict(frames=0, tags=0, no_tf=0)

    def glance(self, every=0.25):
        """While the bed turns to face a door: decode the newest frame (at most every 'every' s) and keep the tags it
        shows, each put into the map with the camera pose at that frame's time (skipped if TF has no pose for it
        yet: a turning camera must not borrow a later pose). Bed.verify judges them afterwards, against the door
        the bed faces once the turn is done; so the sign is usually read by the time the bed faces the door."""
        import time
        from rclpy.time import Time
        if self.K is None or self.n <= self._glance_n or time.time() - self._glance_t < every:
            return
        m = self.img; self._glance_n = self.n; self._glance_t = time.time()
        if getattr(self, "K_size", None) != (m.width, m.height):
            return
        rgb = self._rgb(m); dets = detect(rgb, self.K); self.glance_stats["frames"] += 1
        if not dets:
            return
        self.glance_stats["tags"] += 1
        try:
            t = self.dp.tf.lookup_transform("map", m.header.frame_id or "camera_optical_frame", Time.from_msg(m.header.stamp))
        except Exception:
            self.glance_stats["no_tf"] += 1
            return
        for d in dets:
            d["colour"] = band_colour(rgb, d["corners"])
        self.glances.append((dets, self._c2m(t)))

    def _frame(self, timeout=10.0):
        """RGB of the third frame from now (the first may have been exposed while the bed was still turning)."""
        import time
        n0 = self.n; t0 = time.time()
        while (self.n < n0 + 3 or self.K is None) and time.time() - t0 < timeout:
            self.dp._spin()
        if self.n < n0 + 3 or self.K is None:
            return None, None
        m = self.img
        if getattr(self, "K_size", None) != (m.width, m.height):
            return None, None
        return self._rgb(m), m

    def _tf(self, frame, stamp=None, timeout=3.0):
        """map <- frame at 'stamp' if buffered, else the latest; spins while TF fills up."""
        import time
        from rclpy.time import Time
        t0 = time.time()
        while True:
            for when in ([Time.from_msg(stamp)] if stamp is not None else []) + [Time()]:
                try:
                    return self.dp.tf.lookup_transform("map", frame, when)
                except Exception as e:
                    err = e
            if time.time() - t0 > timeout:
                raise err
            self.dp._spin()

    def _cam_to_map(self, m):
        """optical-frame point -> map point, with the camera pose at the frame's time (latest if not buffered)."""
        return self._c2m(self._tf(m.header.frame_id or "camera_optical_frame", m.header.stamp))

    @staticmethod
    def _c2m(t):
        q = t.transform.rotation; w, x, y, z = q.w, q.x, q.y, q.z
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        p = np.array([t.transform.translation.x, t.transform.translation.y, t.transform.translation.z])
        return lambda v: tuple(R @ np.asarray(v, float) + p)

    def _look(self, room):
        rgb, m = self._frame()
        if rgb is None:
            return False, {"expected": room, "result": "no camera image", "seen": []}
        dets = detect(rgb, self.K)
        for d in dets: d["colour"] = band_colour(rgb, d["corners"])
        c2m = self._cam_to_map(m)
        self.last = (dets, c2m, rgb)
        return verify(dets, c2m, room)

    def _bed_world_pose(self):
        from hospital import map_to_world
        t = self._tf("camera_link")
        q = t.transform.rotation; yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return map_to_world(t.transform.translation.x, t.transform.translation.y, yaw)

    def check(self, room, turn_margin=math.radians(10), camera_ahead=1.05, turn_back=True):
        """Look at the sign of 'room'. Not read at once (the signs of some doors are at the edge of the view from the
        approach point): turn towards it (less turn_margin), look, turn back (turn_back=False: stay; the door pass
        lines up on the door axis anyway, and Nav2 turns as it needs, so the bed is spared a turn and a stop). Where to turn: towards the room's sign if
        the bed is where it should be; if the sign is not where it would be seen from the room's approach point (the
        bed is at another door), beside the door in front of it, left and then right, until a sign is read: an
        oblique tag far off to the side is not readable, and the sign of the door in front tells where the bed is."""
        from hospital import approach_pose
        ok, rep = self._look(room)
        if ok or any(r["room"] == room for r in rep["seen"]):    # read but refused: turning will not change it
            return ok, rep
        x, y, yaw = self._bed_world_pose()
        b = sign_bearing(room, x, y, yaw)
        ax, ay, ayaw = approach_pose(room)
        b_rel = sign_bearing(room, ax + camera_ahead * math.cos(ayaw), ay + camera_ahead * math.sin(ayaw), ayaw)
        turns = [b] if abs(b - b_rel) < math.radians(15) else [abs(b_rel), -abs(b_rel)]
        seen = list(rep["seen"]); off = 0.0                       # off: how far the bed is turned from where it was
        for t in turns:
            turn = math.copysign(max(abs(t) - turn_margin, 0.0), t)
            if abs(turn) < math.radians(3):
                continue
            off += self.dp.turn(turn - off)
            ok, rep = self._look(room)
            ids = {r["id"] for r in rep["seen"]}                  # keep what every look read (e.g. a wrong door's tag)
            seen = rep["seen"] + [r for r in seen if r["id"] not in ids]
            rep["seen"] = seen; rep["turned_deg"] = round(math.degrees(off))
            if ok or any(r["room"] != "?" for r in seen):
                break
        if turn_back and abs(off) > math.radians(1):
            self.dp.turn(-off)
        return ok, rep

    def recheck(self, room):
        """verify() of the last frame against another room."""
        if self.last is None:
            return False, {"expected": room, "result": "no frame yet", "seen": []}
        return verify(self.last[0], self.last[1], room)
