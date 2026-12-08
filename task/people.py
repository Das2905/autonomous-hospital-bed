"""People: walking actors for the simulation, and person detection on the bed's front camera.

Simulation side (Gazebo actors, the skinned "walking person" from Fuel):
  * actor_sdf(name, wps) -> SDF of an actor following waypoints [(t, x, y, yaw), ...] in SIM time: an actor's
    script clock is the world's sim time (an actor spawned at t = 100 s with a waypoint at t = 30 s is already
    past it), so a scenario can be started at any moment by spawning an actor that stands still until then;
  * actor_pose(wps, t) -> (x, y, yaw) of that actor at sim time t: the ground truth for the evaluation (Gazebo
    publishes no actor poses). Actors cannot be removed (UserCommands only removes models and lights): a scenario
    ends with its people standing somewhere out of the way.

Perception side (the foot-end camera: colour 1280 x 720 / 69 deg and depth 848 x 480 / 87 deg, same optical frame):
  * PersonDetector: YOLO11n (COCO, ONNX through OpenCV DNN, no PyTorch at run time; task/get_detector.sh makes the
    ONNX file), persons only;
  * locate(box, depth, Kc, Kd): the person's position in the optical frame from the depth pixels behind the box.
"""
import bisect, math
import numpy as np
import cv2

WALK = "https://fuel.gazebosim.org/1.0/mingfei/models/actor/1/files/meshes/walk.dae"
HIP = 1.0                                       # the walk.dae skeleton's origin is at the hips, 1.0 m up


# ---------------------------------------------------------------------------------------------- actors (sim)
def actor_sdf(name, wps, wrap=True):
    """wps: [(t, x, y, yaw)], t in sim seconds, increasing. Looping script (a non-looping one never starts in gz-sim
    8) whose period is a day after the last waypoint, so it never loops in practice. wrap=False: the bare <actor>
    element, to put into a world file."""
    wps = list(wps)
    if wps[0][0] > 0:
        wps = [(0.0, *wps[0][1:])] + wps                  # stand at the start until the first waypoint
    wps = wps + [(wps[-1][0] + 86400.0, *wps[-1][1:])]
    w = "".join(f"<waypoint><time>{t:.2f}</time><pose>{x:.3f} {y:.3f} {HIP} 0 0 {yaw:.4f}</pose></waypoint>"
                for t, x, y, yaw in wps)
    a = f"""<actor name="{name}">
  <skin><filename>{WALK}</filename><scale>1.0</scale></skin>
  <animation name="walking"><filename>{WALK}</filename><scale>1.0</scale><interpolate_x>true</interpolate_x></animation>
  <script><loop>true</loop><auto_start>true</auto_start><trajectory id="0" type="walking">{w}</trajectory></script>
</actor>"""
    return f'<?xml version="1.0"?><sdf version="1.9">{a}</sdf>' if wrap else a


def walk(t0, path, speed=1.2, turn=1.0):
    """Waypoints for walking 'path' [(x, y), ...] from sim time t0 at 'speed' m/s, turning on the spot (turn s) at
    each corner to face the next leg; ends standing at the last point."""
    out = []; t = t0
    for i in range(len(path) - 1):
        (x0, y0), (x1, y1) = path[i], path[i + 1]
        yaw = math.atan2(y1 - y0, x1 - x0)
        if out:
            t += turn
        out.append((t, x0, y0, yaw))
        t += math.hypot(x1 - x0, y1 - y0) / speed
        out.append((t, x1, y1, yaw))
    return out


def actor_pose(wps, t):
    """(x, y, yaw) of the actor at sim time t (linear between waypoints, like Gazebo)."""
    if t <= wps[0][0]:
        return wps[0][1:]
    i = bisect.bisect_left(wps, t, key=lambda w: w[0])          # the first waypoint at or after t (long scripts)
    if i >= len(wps):
        return wps[-1][1:]
    a, b = wps[i - 1], wps[i]
    f = (t - a[0]) / max(b[0] - a[0], 1e-9)
    return (a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * math.remainder(b[3] - a[3], 2 * math.pi))


# ----------------------------------------------------------------------------------------- detection (bed)
class PersonDetector:
    def __init__(self, onnx_path, conf=0.35, nms=0.5, size=640):
        self.net = cv2.dnn.readNetFromONNX(onnx_path); self.conf, self.nms, self.size = conf, nms, size

    def __call__(self, rgb):
        """[(x1, y1, x2, y2, confidence)] of the persons in an RGB image (pixels of that image)."""
        h, w = rgb.shape[:2]; s = self.size / max(h, w)
        img = np.full((self.size, self.size, 3), 114, np.uint8)
        nh, nw = int(round(h * s)), int(round(w * s)); img[:nh, :nw] = cv2.resize(rgb, (nw, nh))
        self.net.setInput(cv2.dnn.blobFromImage(img, 1 / 255.0, (self.size, self.size), swapRB=False))
        out = self.net.forward()[0].T                        # 8400 x (4 box + 80 classes), YOLOv8/11 head
        p = out[:, 4]                                        # class 0 = person
        k = p > self.conf
        if not k.any():
            return []
        cx, cy, bw, bh = (out[k, :4] / s).T
        boxes = np.c_[cx - bw / 2, cy - bh / 2, bw, bh]
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), p[k].tolist(), self.conf, self.nms)
        res = []
        for i in np.array(keep).flatten():
            x, y, bw_, bh_ = boxes[i]
            res.append((max(x, 0), max(y, 0), min(x + bw_, w - 1), min(y + bh_, h - 1), float(p[k][i])))
        return res


def locate(box, depth, Kc, Kd, near=0.2, far=10.0):
    """Position (x right, y down, z ahead; m) in the optical frame of the person in 'box' (colour pixels), from the
    depth image (same optical centre, other intrinsics): the depth pixels of the box's middle part (the torso,
    not the floor or the wall between the legs), the near 10 % of them (the person is in front of whatever shows
    around them; a person cut by the image edge leaves mostly background in the box), plus half a body depth
    (0.12 m) to the person's centre. None if no valid depth (e.g. beyond the depth camera's 10 m).
    A box cut by the image's side edge: the torso need not be in the box's middle, so the whole width and the near
    5 % (close by and half out of view, the person can fill as little as ~15 % of the middle part)."""
    x1, y1, x2, y2 = box[:4]
    cut = x1 <= 2 or x2 >= 2 * Kc[0, 2] - 3                # principal point in the image centre
    u0, u1 = (x1, x2) if cut else (x1 + 0.3 * (x2 - x1), x2 - 0.3 * (x2 - x1))
    v0, v1 = y1 + 0.2 * (y2 - y1), y1 + 0.6 * (y2 - y1)

    def to_depth(u, v):                                  # colour pixel -> depth pixel (same ray)
        return (Kd[0, 0] * (u - Kc[0, 2]) / Kc[0, 0] + Kd[0, 2], Kd[1, 1] * (v - Kc[1, 2]) / Kc[1, 1] + Kd[1, 2])
    (a0, b0), (a1, b1) = to_depth(u0, v0), to_depth(u1, v1)
    H, W = depth.shape
    a0, a1 = int(np.clip(a0, 0, W - 1)), int(np.clip(a1, 0, W - 1) + 1); b0, b1 = int(np.clip(b0, 0, H - 1)), int(np.clip(b1, 0, H - 1) + 1)
    d = depth[b0:b1, a0:a1].ravel(); d = d[np.isfinite(d) & (d > near) & (d < far)]
    if d.size < 5:
        return None
    uc, vc = (x1 + x2) / 2, (y1 + y2) / 2
    ray = np.array([(uc - Kc[0, 2]) / Kc[0, 0], (vc - Kc[1, 2]) / Kc[1, 1], 1.0])
    p = ray * float(np.percentile(d, 5 if cut else 10))
    return tuple(p + 0.12 * ray / np.linalg.norm(ray))


def spawn(sdf, name, timeout_ms=60000):
    """Create an entity in the running world through the gz CLI in a subprocess (returns at once; Popen). Not with
    gz.transport's Python Node.request: it holds the GIL while it waits, which froze every other Python thread of the
    caller (the bed's control loop included) for as long as Gazebo took to answer (up to 30 s for a new mesh)."""
    import os, subprocess, tempfile
    f = os.path.join(tempfile.gettempdir(), f"hb_spawn_{os.getpid()}_{name}.sdf"); open(f, "w").write(sdf)
    return subprocess.Popen(["gz", "service", "-s", "/world/hospital/create", "--reqtype", "gz.msgs.EntityFactory",
                             "--reptype", "gz.msgs.Boolean", "--timeout", str(timeout_ms), "--req", f'sdf_filename: "{f}"'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ------------------------------------------------------------------------------------- obstacles (sim)
def _box(name, x, y, z, sx, sy, sz, rgb):
    c = " ".join(f"{v:.2f}" for v in rgb)
    return (f'<visual name="{name}"><pose>{x} {y} {z} 0 0 0</pose><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>'
            f'<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material></visual>'
            f'<collision name="{name}_c"><pose>{x} {y} {z} 0 0 0</pose><geometry><box><size>{sx} {sy} {sz}</size></box></geometry></collision>')


def _wheel(name, x, y, z, r, w, rgb=(0.1, 0.1, 0.1)):
    c = " ".join(f"{v:.2f}" for v in rgb)
    g = f'<geometry><cylinder><radius>{r}</radius><length>{w}</length></cylinder></geometry>'
    return (f'<visual name="{name}"><pose>{x} {y} {z} 1.5708 0 0</pose>{g}<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material></visual>'
            f'<collision name="{name}_c"><pose>{x} {y} {z} 1.5708 0 0</pose>{g}</collision>')


OBSTACLES = {   # kind: (length, width) of the footprint, parts (in the model frame, x = length)
    "wheelchair": ((1.05, 0.66), lambda: (
        _wheel("wl", -0.15, 0.31, 0.30, 0.30, 0.04) + _wheel("wr", -0.15, -0.31, 0.30, 0.30, 0.04)
        + _wheel("cl", 0.38, 0.22, 0.07, 0.07, 0.04) + _wheel("cr", 0.38, -0.22, 0.07, 0.07, 0.04)
        + _box("seat", 0.05, 0, 0.50, 0.45, 0.46, 0.06, (0.15, 0.25, 0.45))
        + _box("back", -0.22, 0, 0.75, 0.05, 0.46, 0.45, (0.15, 0.25, 0.45))
        + _box("frame", 0.05, 0, 0.36, 0.60, 0.50, 0.04, (0.7, 0.7, 0.72))
        + _box("foot", 0.45, 0, 0.12, 0.12, 0.40, 0.03, (0.7, 0.7, 0.72)))),
    "bed": ((2.14, 1.01), lambda: (
        "".join(_wheel(f"w{i}", sx * 0.95, sy * 0.40, 0.065, 0.065, 0.05) for i, (sx, sy) in
                enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))))
        + _box("chassis", 0, 0, 0.30, 1.90, 0.80, 0.16, (0.55, 0.57, 0.6))
        + _box("frame", 0, 0, 0.50, 2.00, 0.95, 0.08, (0.85, 0.86, 0.88))
        + _box("mattress", 0, 0, 0.62, 1.95, 0.90, 0.16, (0.75, 0.85, 0.95))
        + _box("head", -1.04, 0, 0.75, 0.06, 1.01, 0.60, (0.85, 0.80, 0.70))
        + _box("foot", 1.04, 0, 0.65, 0.06, 1.01, 0.40, (0.85, 0.80, 0.70)))),
}


def obstacle_sdf(name, kind, x, y, yaw):
    """A static wheelchair or parked bed at (x, y, yaw); its footprint rectangle for task/truth.py: (x, y, yaw, L, W)."""
    (L, W), parts = OBSTACLES[kind]
    sdf = (f'<?xml version="1.0"?><sdf version="1.9"><model name="{name}"><static>true</static>'
           f'<pose>{x:.3f} {y:.3f} 0 0 0 {yaw:.4f}</pose><link name="link">{parts()}</link></model></sdf>')
    return sdf, (x, y, yaw, L, W)
