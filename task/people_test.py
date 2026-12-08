"""People and obstacles test (run with launch/navigation.launch.py): store -> patient room 10 -> store, and on the
way people step in the bed's way, timed by where the bed really is (Gazebo actors, task/people.py):

  1. crossing   a nurse crosses the main corridor ~4 m in front of the bed, steps aside by the wall for 20 s and
                walks on: slow down / stop, do not swing the bed's end into her;
  2. oncoming   a visitor walks up the cross corridor towards the bed, along its east wall: pass at walking pace;
  3. parked     a parked bed against the wall and a wheelchair in the middle of the south corridor (there from the
                start): plan around them;
  4. doorway    a nurse stands in front of room 10's door when the bed gets there, for ~35 s: the bed cannot plan
                around her, it waits (collision monitor), then goes in once she has walked off.

Measured against the truth (task/truth.py): the smallest gap between the bed outline and a person (circle 0.25 m)
or an obstacle, the bed's speed while a person was within 1.5 m, how long it stood still, success of the trip
(and the room signs). PASSED if the trip is completed, no gap to a person below 0.30 m while the bed moves (a Gazebo actor walks its
script blindly, also into a bed that has stopped for it), nor to an obstacle below 0.15 m nor to a wall below
0.02 m, and never faster than 0.5 m/s within 1.0 m of a person standing there (someone who steps in front of
the bed is the brakes' business: the gap rule).

    ./run.sh python task/people_test.py
"""
import math, os, sys, time
import rclpy
from nav2_msgs.msg import SpeedLimit
from geometry_msgs.msg import PoseArray
from sensor_msgs.msg import PointCloud2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import H, X_CROSS, Y_MAIN, Y_SOUTH, room_door, approach_pose, map_to_world  # noqa: E402
from people import actor_sdf, actor_pose, walk, obstacle_sdf, spawn  # noqa: E402
from bed import Bed  # noqa: E402
from truth import Truth, outline_gap, PERSON_R, CLOSE  # noqa: E402

ROOM = "10"
NEAR = 1.0                                           # m: past a standing person this close, at most 0.5 m/s


class Director:
    """Spawns people and obstacles into the running Gazebo world (task/people.spawn: a gz CLI subprocess)."""
    def __init__(self, truth, log):
        self.truth = truth; self.log = log; self.n = 0; self.procs = []

    def person(self, wps, what):
        self.n += 1; name = f"person_{self.n}"
        self.truth.people.append(wps); self.procs.append(spawn(actor_sdf(name, wps), name))
        self.log(f"  {what}: {name} from ({wps[0][1]:.1f}, {wps[0][2]:.1f}) at sim {wps[0][0]:.0f} s")

    def obstacle(self, kind, x, y, yaw):
        self.n += 1; sdf, rect = obstacle_sdf(f"{kind}_{self.n}", kind, x, y, yaw)
        self.truth.obstacles.append(rect); self.procs.append(spawn(sdf, f"{kind}_{self.n}"))
        self.log(f"  parked {kind} at ({x:.1f}, {y:.1f})")


def main():
    rclpy.init(); bed = Bed(debug=False); tr = Truth(bed)
    T0 = time.time()

    def log(s):
        print(f"[{bed.sim_time():7.1f} s] {s}", flush=True)
    d = Director(tr, log); fired = set(); limits = []
    bed.nav.create_subscription(SpeedLimit, "/speed_limit", lambda m: limits.append((bed.sim_time(), m.speed_limit)), 10)
    seen = []                                         # (sim t, [(x, y) world]) from the people guard
    tracked = []                                      # (sim t, [(x, y) world]): the people guard's tracks (ring centres)

    def on_cloud(m):
        n = m.width // 49
        if n:
            p = np.frombuffer(bytes(m.data), np.float32).reshape(-1, 3)[-n:]
            tracked.append((bed.sim_time(), [map_to_world(x, y)[:2] for x, y, _ in p]))
    bed.nav.create_subscription(PointCloud2, "/people/cloud", on_cloud, 10)
    bed.nav.create_subscription(PoseArray, "/people", lambda m: seen.append(
        (bed.sim_time(), [map_to_world(p.position.x, p.position.y)[:2] for p in m.poses])), 10)

    # warm-up: the first actor makes Gazebo load the walking-person mesh (seconds); stand it in the annex A4
    d.person([(0.0, 64.0, 6.3, -math.pi / 2)], "warm-up (annex A4)")
    # 3. parked: a bed against the north wall of the south corridor, a wheelchair in the middle of it
    d.obstacle("bed", 22.0, Y_SOUTH + 3.2 - 0.6, 0.0)
    d.obstacle("wheelchair", 24.0, Y_SOUTH - 0.2, math.pi / 2)
    door = room_door(ROOM)["centre"]; ax, ay, _ = approach_pose(ROOM)

    def tick():
        if tr.pose is None: return
        x, y, yaw = tr.pose; t = bed.sim_time()
        if "cross" not in fired and abs(y - Y_MAIN) < 2.5 and math.cos(yaw) < -0.7 and x < 50:
            fired.add("cross"); xc = x - 5.0                     # 1. crossing, ~4 m before the foot end, then back east
            w = walk(t + 0.5, [(xc, Y_MAIN + 2.9), (xc, Y_MAIN - 2.9), (xc + 2.0, Y_MAIN - 2.9)], speed=1.2)
            w += walk(w[-1][0] + 20.0, [(xc + 2.0, Y_MAIN - 2.9), (xc + 8.0, Y_MAIN - 2.9)], speed=1.0)   # stands 20 s by the wall
            d.person(w,
                     "nurse crossing the main corridor")
        if "oncoming" not in fired and abs(x - X_CROSS) < 1.5 and y < Y_MAIN - 4.0 and math.sin(yaw) < -0.7:
            fired.add("oncoming")                                # 2. oncoming, by the far wall
            xo = X_CROSS + 2.4                                   # 0.85 m from the east wall
            d.person(walk(t + 0.5, [(xo, max(y - 10.0, Y_SOUTH - 2.5)), (xo, Y_MAIN - 2.0), (xo, 14.0), (X_CROSS + 6.0, 15.7)], speed=1.0),
                     "visitor walking up the cross corridor")
        if "doorway" not in fired and math.hypot(x - ax, y - ay) < 7.0:
            fired.add("doorway")                                 # 4. standing in front of the door, then walks off west
            px, py = door[0] + 0.3, door[1] + 1.4
            d.person([(0.0, px, py, math.pi / 2)] + walk(t + 35.0, [(px, py), (px - 7.0, py)], speed=1.0),
                     "nurse standing in front of the door of 10")

    rows = []; ok = True
    for step, arg in (("leave", H["bed_store"]), ("go_to_door", ROOM), ("verify", ROOM), ("enter", ROOM),
                      ("leave", ROOM), ("go_to_door", H["bed_store"]), ("verify", H["bed_store"]), ("enter", H["bed_store"])):
        m = tr.mark(); t0 = bed.sim_time()
        if step == "go_to_door":
            ok, info = bed.go_to_door(arg, tick=tick)
        elif step == "verify":
            ok, rep = bed.verify(arg); info = rep["text"]
        else:
            ok, info = getattr(bed, step)(arg)
        r = tr.since(m); rows.append(r)
        stood = sum(1 for s in tr.samples[m:] if s["v"] < 0.02) * 0.1
        log(f"{step} {arg}: {'ok' if ok else 'FAILED'} ({bed.sim_time() - t0:.0f} s)  {info}")
        if r:
            log(f"    closest: person {r['person']:.2f} m, obstacle {r['obst']:.2f} m, wall {r['wall']:.2f} m;"
                f" max speed {r['v_max']:.2f} m/s, within 1.5 m of a person {r['v_near_person']:.2f} m/s; stood still {stood:.0f} s")
        if not ok:
            break
    a = tr.since()
    lim = sorted({round(v, 1) for _, v in limits})
    print(f"trip {'completed' if ok else 'NOT completed'} in {a['t']:.0f} s sim ({time.time() - T0:.0f} s wall)")
    print(f"closest to a person {a['person']:.2f} m, to an obstacle {a['obst']:.2f} m, to a wall {a['wall']:.2f} m;"
          f" fastest within 1.5 m of a person {a['v_near_person']:.2f} m/s; speed limits from the camera: {lim}")
    for i, (g, t, bp, v, pp) in sorted(tr.worst.items()):
        lim_t = [l for tt, l in limits if tt <= t][-1:] or [None]
        print(f"  person {i + 1}: closest {g:5.2f} m at sim {t:6.1f} s, person at {pp}, bed at {bp} going {v:.2f} m/s,"
              f" speed limit then {lim_t[0]}")
    # per person: the fastest moment within CLOSE, and whether the camera had them then; closest while moving
    moving_gap = 9.9; fast_by_standing = 0.0
    for i, w in enumerate(tr.people):
        worst = None
        for smp in tr.samples:
            t = smp["t"]; g = outline_gap(*smp["pose"], *actor_pose(w, t)[:2]) - PERSON_R
            if smp["v"] > 0.05: moving_gap = min(moving_gap, g)
            (x0, y0), (x1, y1) = actor_pose(w, t - 0.3)[:2], actor_pose(w, t)[:2]
            standing = math.hypot(x1 - x0, y1 - y0) < 0.06          # < 0.2 m/s
            if standing and g < NEAR and (worst is None or smp["v"] > worst[0]):
                worst = (smp["v"], smp["t"], g, smp["pose"])
        if worst:
            v, t, g, bp = worst; px, py = actor_pose(w, t)[:2]
            cam = any(abs(tt - t) < 1.0 and any(math.hypot(x - px, y - py) < 1.0 for x, y in P) for tt, P in seen)
            trk = any(abs(tt - t) < 0.5 and any(math.hypot(x - px, y - py) < 0.6 for x, y in P) for tt, P in tracked)
            lim_t = [l for tt, l in limits if tt <= t][-1:] or [None]
            fast_by_standing = max(fast_by_standing, v)
            print(f"  person {i + 1}: fastest within {NEAR} m while they stood: {v:.2f} m/s at sim {t:.1f} s (gap {g:.2f} m, bed at"
                  f" {tuple(round(c, 2) for c in bp)}, person at ({px:.2f}, {py:.2f})); camera had them: {cam}; tracked: {trk};"
                  f" speed limit {lim_t[0]}")
    print(f"closest to a person while the bed was moving: {moving_gap:.2f} m (overall {a['person']:.2f} m: actors walk"
          f" their script, also into a bed that has stopped)")
    good = ok and moving_gap >= 0.30 and fast_by_standing <= 0.5 and a["obst"] >= 0.15 and a["wall"] > 0.02
    print("PEOPLE TEST " + ("PASSED" if good else "FAILED"), flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    code = main(); sys.stdout.flush()
    os._exit(code)
