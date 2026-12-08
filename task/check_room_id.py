"""Offline check of room identification (task/room_id.py) on Gazebo renders of every door, as the bed sees them.

    ./run.sh python task/check_room_id.py          (starts its own headless Gazebo; GZ_PARTITION=hb_check)

For every sign the camera stands where the bed's front camera is when the bed waits at that door
(task/hospital.py approach_pose: 3.6 m out, camera 1.05 m ahead of the bed's centre, 1.19 m up, facing the door).
Per sign: tag ID, tag position error (solvePnP vs the CAD), band colour class; then room_id.verify must say
"verified" for the right room and refuse a neighbouring room and the bed store. A sign off the edge of the view
(1.5 m beside a 2 m door) is read the way the bed does it: turn towards where the map says it hangs, look again.
Pictures: out/room_id_check/.
"""
import math, os, subprocess, sys, time
import numpy as np
import cv2
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.boolean_pb2 import Boolean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "worlds")); sys.path.insert(0, os.path.join(ROOT, "task")); sys.path.insert(0, os.path.join(ROOT, "description"))
import build_world  # noqa: E402
from check_world import CAM, HFOV, quat  # noqa: E402
from hospital import H, world_to_map  # noqa: E402
from room_id import TAGS, detect, band_colour, classify, verify, tag_centre_world, sign_bearing  # noqa: E402
from urdf import CAMERA  # noqa: E402

OUT = os.path.join(ROOT, "out", "room_id_check"); os.makedirs(OUT, exist_ok=True)
W, Hh = 1280, 720
F = (W / 2) / math.tan(HFOV / 2); K = np.array([[F, 0, W / 2], [0, F, Hh / 2], [0, 0, 1]])


def viewpoint(tid):
    """Camera (x, y, z, yaw) for the door of tag tid, as at the bed's approach pose; signs without a door (the
    reception): 2.55 m in front of the sign."""
    door = next((d for d in H["doors"] if tid in d.get("tags", [])), None)
    if door is None:
        t = TAGS[tid]; c = tag_centre_world(tid); n = np.array(t["normal"])
        p = c[:2] + n * 2.55; return p[0], p[1], CAMERA[2], math.atan2(-n[1], -n[0])
    ux, uy = door["into_corridor"]; d = 3.6 - CAMERA[0]
    return door["centre"][0] + ux * d, door["centre"][1] + uy * d, CAMERA[2], math.atan2(-uy, -ux)


def main():
    world = os.path.join(OUT, "check.sdf")
    open(world, "w").write(build_world.world(CAM))
    env = dict(os.environ, GZ_SIM_RESOURCE_PATH=os.path.join(ROOT, "worlds", "models"), GZ_PARTITION="hb_check", GZ_IP="127.0.0.1")
    srv = subprocess.Popen(["gz", "sim", "-s", "-r", "-v", "1", world], env=env)
    os.environ.update(GZ_PARTITION="hb_check", GZ_IP="127.0.0.1")
    node = Node(); last = {}

    def on_img(m):
        last["img"] = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy(); last["t"] = time.time()
    node.subscribe(Image, "/check_cam/image", on_img)
    t0 = time.time()
    while "img" not in last and time.time() - t0 < 120: time.sleep(0.5)
    if "img" not in last:
        srv.terminate(); sys.exit("no camera image from Gazebo")

    def look(x, y, z, yaw):
        p = Pose(); p.name = "check_cam"; p.position.x, p.position.y, p.position.z = x, y, z
        q = quat(0, 0, yaw); p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = q
        node.request("/world/hospital/set_pose", p, Pose, Boolean, 3000)
        t = time.time(); time.sleep(0.4)
        while last.get("t", 0) < t + 0.25: time.sleep(0.05)
        return last["img"]

    rows = []; refuse_bad = []; types = sorted({t["type"] for t in TAGS.values()})
    confusion = {}
    for tid in sorted(TAGS):
        room = TAGS[tid]["room"]; x, y, z, yaw = viewpoint(tid); turned = 0.0
        for attempt in range(2):
            rgb = look(x, y, z, yaw)
            c, s = math.cos(yaw), math.sin(yaw)

            def cam_to_map(t, x=x, y=y, z=z, c=c, s=s):          # optical frame -> world -> map
                fx, fy, fz = t[2], -t[0], -t[1]                  # optical (x right, y down, z ahead) -> camera link
                wx, wy = x + c * fx - s * fy, y + s * fx + c * fy
                return (*world_to_map(wx, wy)[:2], z + fz)
            dets = detect(rgb, K)
            for d in dets: d["colour"] = band_colour(rgb, d["corners"])
            ok, rep = verify(dets, cam_to_map, room)
            if ok or attempt: break
            b = sign_bearing(room, x, y, yaw)                    # not read: turn towards the sign and look again
            turned = math.copysign(max(abs(b) - math.radians(10), 0), b); yaw += turned
        mine = [r for r in rep["seen"] if r["id"] == tid]
        cls = mine[0].get("colour") if mine else None
        confusion[(TAGS[tid]["type"], cls)] = confusion.get((TAGS[tid]["type"], cls), 0) + 1
        # must refuse: a neighbouring room (another room id) and the bed store
        others = [r["id"] for r in H["rooms"] if r["id"] not in (room, "R")][:1] + [H["bed_store"]]
        for o in others:
            if o != room and verify(dets, cam_to_map, o)[0]:
                refuse_bad.append((tid, o))
        rows.append((tid, room, TAGS[tid]["type"], ok, mine[0].get("pos_err") if mine else None, cls,
                     round(mine[0].get("colour_dist", 0), 3) if mine else None,
                     rep["result"] + (f" (turned {math.degrees(turned):.0f} deg)" if turned else "")))
        if not ok or tid in (2, 6, 13, 21, 32, 36):
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for d in dets:
                cv2.polylines(img, [d["corners"].astype(np.int32)], True, (0, 220, 0), 3)
                cv2.putText(img, f"tag {d['id']}", tuple(d["corners"][0].astype(int) + [0, -10]), 0, 1.0, (0, 220, 0), 2)
            cv2.putText(img, f"expected room {room}: {rep['result']}", (20, 40), 0, 1.1, (0, 0, 255) if not ok else (0, 160, 0), 2)
            cv2.imwrite(os.path.join(OUT, f"tag{tid:02d}_{room}.jpg"), img)
    srv.terminate(); srv.wait(10)
    for r in rows:
        print(f"tag {r[0]:2d} room {r[1]:>2} {r[2]:<11} {'VERIFIED' if r[3] else 'not verified':<13} pos err {r[4]} m"
              f"  colour {r[5]} (dist {r[6]})  {r[7] if (not r[3] or 'turned' in r[7]) else ''}")
    n_ok = sum(r[3] for r in rows); errs = [r[4] for r in rows if r[4] is not None]
    print(f"verified {n_ok}/{len(rows)}; tag position error mean {np.mean(errs) * 100:.1f} cm, max {max(errs) * 100:.1f} cm;"
          f" wrong rooms accepted: {len(refuse_bad)} {refuse_bad if refuse_bad else ''}")
    print("colour confusion (true type -> classified):", {f"{a}->{b}": n for (a, b), n in sorted(confusion.items(), key=str) if a != b} or "none")
    good = n_ok == len(rows) and not refuse_bad
    print("ROOM ID CHECK " + ("PASSED" if good else "FAILED"))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
