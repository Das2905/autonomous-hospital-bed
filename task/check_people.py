"""Offline check of person detection (task/people.py) on Gazebo renders, as the bed's front camera sees people.

    ./run.sh python task/check_people.py          (own headless Gazebo, GZ_PARTITION=hb_check)

A walking-person actor stands at the junction of the main and the cross corridor, facing east. A camera with the
bed's two sensors (colour 1280 x 720 / 69 deg, depth 848 x 480 / 87 deg, 1.19 m up) looks at it from the front,
the back and both sides, 2-10 m away, on its axis and 1.5 m to the side: is the person detected, and how far off
is the position from the depth image? Then views along empty corridors: false alarms. Every detection is located
(depth + camera pose) and matched to the actor or to one of the CAD's people (patients, staff) within 0.8 m.
Pictures: out/people_check/.
"""
import math, os, subprocess, sys, time
import numpy as np
import cv2
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.boolean_pb2 import Boolean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ("worlds", "task", "description"):
    sys.path.insert(0, os.path.join(ROOT, d))
import build_world  # noqa: E402
from check_world import quat  # noqa: E402
from hospital import H, X_CROSS, Y_MAIN, Y_SOUTH, Y_NORTH  # noqa: E402
from people import PersonDetector, actor_sdf, locate  # noqa: E402
from urdf import CAMERA  # noqa: E402

OUT = os.path.join(ROOT, "out", "people_check"); os.makedirs(OUT, exist_ok=True)
CW, CH, CF = 1280, 720, 1.204
DW, DH, DF = 848, 480, 1.518


def K(w, h, hfov):
    f = (w / 2) / math.tan(hfov / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])


CAM = f"""  <model name="check_cam"><pose>27 0 1.2 0 0 0</pose><static>false</static>
    <link name="link"><gravity>false</gravity><inertial><mass>0.1</mass></inertial>
      <sensor name="cam" type="camera"><topic>check_cam/image</topic><update_rate>10</update_rate><always_on>1</always_on>
        <camera><horizontal_fov>{CF}</horizontal_fov><image><width>{CW}</width><height>{CH}</height><format>R8G8B8</format></image>
          <clip><near>0.1</near><far>40</far></clip></camera></sensor>
      <sensor name="depth" type="depth_camera"><topic>check_cam/depth</topic><update_rate>10</update_rate><always_on>1</always_on>
        <camera><horizontal_fov>{DF}</horizontal_fov><image><width>{DW}</width><height>{DH}</height><format>R_FLOAT32</format></image>
          <clip><near>0.2</near><far>10</far></clip></camera></sensor></link></model>"""
PERSON = (X_CROSS, Y_MAIN, 0.0)                          # the actor: x, y, facing (yaw)


def cases():
    """(name, camera x, y, yaw, person in view?)"""
    px, py, _ = PERSON; out = []
    for d in (2, 3, 4, 6, 8, 10):
        for off in (0.0, 1.5):
            out += [(f"front {d} m, {off} m aside", px + d, py + off, math.pi, True),
                    (f"back {d} m, {off} m aside", px - d, py + off, 0.0, True),
                    (f"left side {d} m, {off} m aside", px + off, py + d, -math.pi / 2, True),
                    (f"right side {d} m, {off} m aside", px + off, py - d, math.pi / 2, True)]
    for x, y, yaw in ((45.0, Y_MAIN, 0.0), (52.0, Y_MAIN, 0.0), (10.0, Y_MAIN, math.pi), (18.0, Y_MAIN, math.pi),
                      (X_CROSS - 3, Y_SOUTH, math.pi), (X_CROSS + 3, Y_SOUTH, 0.0), (X_CROSS - 3, Y_NORTH, math.pi),
                      (X_CROSS + 3, Y_NORTH, 0.0), (X_CROSS, Y_NORTH - 1, math.pi / 2), (58.0, Y_MAIN + 1.0, 0.0)):
        out.append((f"empty corridor at {x:.0f}, {y:.0f}", x, y, yaw, False))
    return out


def main():
    det = PersonDetector(os.path.join(ROOT, "models", "yolo11n.onnx"))
    world = os.path.join(OUT, "check.sdf")
    actor = actor_sdf("check_person", [(0.0, *PERSON)], wrap=False)
    open(world, "w").write(build_world.world(CAM + actor))
    env = dict(os.environ, GZ_SIM_RESOURCE_PATH=os.path.join(ROOT, "worlds", "models"), GZ_PARTITION="hb_check", GZ_IP="127.0.0.1")
    srv = subprocess.Popen(["gz", "sim", "-s", "-r", "-v", "1", world], env=env)
    os.environ.update(GZ_PARTITION="hb_check", GZ_IP="127.0.0.1")
    node = Node(); last = {}

    def on_img(m):
        last["img"] = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy(); last["n"] = last.get("n", 0) + 1

    def on_depth(m):
        last["depth"] = np.frombuffer(m.data, np.float32).reshape(m.height, m.width).copy(); last["nd"] = last.get("nd", 0) + 1
    node.subscribe(Image, "/check_cam/image", on_img); node.subscribe(Image, "/check_cam/depth", on_depth)
    t0 = time.time()
    while ("img" not in last or "depth" not in last) and time.time() - t0 < 120: time.sleep(0.5)
    if "img" not in last or "depth" not in last:
        srv.terminate(); sys.exit("no camera images from Gazebo")
    Kc, Kd = K(CW, CH, CF), K(DW, DH, DF)
    known = [(PERSON[0], PERSON[1], "actor")] + [((p["min"][0] + p["max"][0]) / 2, (p["min"][1] + p["max"][1]) / 2, p["name"])
                                                  for p in H["people"]]

    def look(x, y, yaw):
        p = Pose(); p.name = "check_cam"; p.position.x, p.position.y, p.position.z = x, y, CAMERA[2]
        q = quat(0, 0, yaw); p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = q
        node.request("/world/hospital/set_pose", p, Pose, Boolean, 3000)
        # count frames, not wall time: a frame that arrives after the move can still have been rendered before it
        # (one or two are in flight), and then colour and depth show the previous pose
        n, nd = last["n"], last["nd"]
        while last["n"] < n + 3 or last["nd"] < nd + 3: time.sleep(0.02)
        return last["img"], last["depth"]

    rows = []; false_alarms = []; t_det = []
    for name, x, y, yaw, present in cases():
        rgb, depth = look(x, y, yaw)
        t1 = time.time(); boxes = det(rgb); t_det.append(time.time() - t1)
        hit = None; img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for b in boxes:
            p = locate(b, depth, Kc, Kd)
            if p is None:                                         # beyond the depth range: seen, not located
                if present and math.hypot(PERSON[0] - x, PERSON[1] - y) > 9.5 and hit is None:
                    hit = (None, b[4], None)
                else:
                    false_alarms.append((name, "no depth"))
                continue
            fx, fy = p[2], -p[0]                                  # optical -> camera body (x ahead, y left)
            wx, wy = x + math.cos(yaw) * fx - math.sin(yaw) * fy, y + math.sin(yaw) * fx + math.cos(yaw) * fy
            m = min(known, key=lambda k: math.hypot(k[0] - wx, k[1] - wy)); e = math.hypot(m[0] - wx, m[1] - wy)
            if e > 0.8:
                false_alarms.append((name, f"({wx:.1f}, {wy:.1f})"))
            elif m[2] == "actor":
                hit = (e, b[4], math.hypot(PERSON[0] - x, PERSON[1] - y))
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 220, 0) if e <= 0.8 else (0, 0, 255), 3)
            cv2.putText(img, f"{b[4]:.2f} {m[2] if e <= 0.8 else '?'} {e:.2f} m", (int(b[0]), int(b[1]) - 8), 0, 0.8, (0, 220, 0), 2)
        rows.append((name, present, hit))
        if (present and hit is None) or not present or name.startswith(("front 6", "left side 4", "back 10")):
            cv2.imwrite(os.path.join(OUT, name.replace(" ", "_").replace(",", "") + ".jpg"), img)
    srv.terminate(); srv.wait(10)

    pres = [r for r in rows if r[1]]
    for r in pres:
        print(f"{r[0]:<28} " + (("detected  conf %.2f  " % r[2][1]) + ("position error %3.0f cm" % (r[2][0] * 100) if r[2][0] is not None
                                 else "beyond the depth range") if r[2] else "MISSED"))
    by_d = {}
    for r in pres:
        d = int(r[0].split()[-5] if r[0].startswith(("left", "right")) else r[0].split()[1])
        by_d.setdefault(d, []).append(r[2] is not None)
    errs = [r[2][0] for r in pres if r[2] and r[2][0] is not None]
    print("detection rate by distance:", {d: f"{sum(v)}/{len(v)}" for d, v in sorted(by_d.items())})
    print(f"position error (depth): mean {np.mean(errs) * 100:.0f} cm, max {max(errs) * 100:.0f} cm;"
          f" false alarms {len(false_alarms)} {false_alarms or ''}; detector {np.median(t_det) * 1000:.0f} ms/frame")
    near = [r for r in pres if int(r[0].split()[-5] if r[0].startswith(("left", "right")) else r[0].split()[1]) <= 6]
    good = all(r[2] for r in near) and not false_alarms and max(errs) < 0.4
    print("PEOPLE CHECK " + ("PASSED" if good else "FAILED") + "  (all detected up to 6 m, no false alarm, error < 40 cm)")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
