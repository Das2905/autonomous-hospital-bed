"""The run for the video (with launch/navigation.launch.py and task/recorder.py): one patient transport, room 10 to
MRI, with the patient figure (task/patient_sim.py) and people timed by where the bed is (as in task/people_test.py):

  * two people walking up and down the main and the south corridor by the wall (there from the start);
  * a nurse crossing the main corridor ahead of the bed, standing by the wall, walking on;
  * a visitor walking up the cross corridor towards the bed;
  * a nurse standing in front of room 10's door when the bed gets there (~25 s): the bed waits, then goes in;
  * a navigation fault: the first time the bed is sent to the MRI's door it goes to the CT's door instead; the sign
    check refuses it and the bed drives on to the MRI.

The people's scripts are written to the recording (actors.json) for the map in the video.

    ./run.sh python task/demo.py
"""
import json, math, os, subprocess, sys, time
import rclpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import X_CROSS, Y_MAIN, Y_SOUTH, room_door, approach_pose  # noqa: E402
from people import actor_sdf, walk, spawn  # noqa: E402
from bed import Bed  # noqa: E402
from truth import Truth  # noqa: E402
from mission import Mission  # noqa: E402


def pace(t0, a, b, speed, until):
    """Walk a <-> b from sim t0 until 'until', stopping 4 s at each end."""
    w = []; t = t0; p, q = a, b
    while t < until:
        seg = walk(t, [p, q], speed=speed); w += seg; t = seg[-1][0] + 4.0; w.append((t, *q, seg[-1][3])); p, q = q, p
    return w


def main():
    rec_root = os.path.join(ROOT, "out", "recording")                  # the recorder's folder, if it is running
    latest = os.path.join(rec_root, "latest.txt")
    rec = os.path.join(rec_root, open(latest).read().strip()) if os.path.exists(latest) else None
    sim = subprocess.Popen([sys.executable, "-u", os.path.join(ROOT, "task", "patient_sim.py")],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rclpy.init(); bed = Bed(); tr = Truth(bed)
    actors = {}; procs = []; fired = set()

    def person(name, wps, what):
        actors[name] = dict(what=what, wps=[[round(v, 3) for v in w] for w in wps]); tr.people.append(wps)
        procs.append(spawn(actor_sdf(name, wps), name))
        if rec:
            json.dump(actors, open(os.path.join(rec, "actors.json"), "w"))
        print(f"[{bed.sim_time():7.1f} s] {what}", flush=True)

    t0 = bed.sim_time() + 5.0
    person("warmup", [(0.0, 64.0, 6.3, -math.pi / 2)], "warm-up (annex A4)")
    procs[-1].wait()
    person("walker_main", pace(t0, (34.0, Y_MAIN + 2.4), (52.0, Y_MAIN + 2.4), 1.0, t0 + 3600), "a visitor walking the main corridor")
    person("walker_south", pace(t0, (4.0, Y_SOUTH - 2.4), (15.0, Y_SOUTH - 2.4), 0.9, t0 + 3600), "a nurse walking the south corridor")
    door = room_door("10")["centre"]; ax, ay, _ = approach_pose("10")

    def tick():
        if tr.pose is None:
            return
        x, y, yaw = tr.pose; t = bed.sim_time()
        if "cross" not in fired and abs(y - Y_MAIN) < 2.5 and math.cos(yaw) < -0.7 and x < 50:
            fired.add("cross"); xc = x - 6.0
            w = walk(t + 0.5, [(xc, Y_MAIN + 2.9), (xc, Y_MAIN - 2.6), (xc + 2.0, Y_MAIN - 2.6)], speed=1.2)
            w += walk(w[-1][0] + 15.0, [(xc + 2.0, Y_MAIN - 2.6), (xc + 9.0, Y_MAIN - 2.6)], speed=1.0)
            person("nurse_cross", w, "a nurse crossing the main corridor ahead of the bed")
        if "oncoming" not in fired and abs(x - X_CROSS) < 1.5 and y < Y_MAIN - 4.0 and math.sin(yaw) < -0.7:
            fired.add("oncoming"); xo = X_CROSS + 2.3
            person("visitor_cross", walk(t + 0.5, [(xo, max(y - 10.0, Y_SOUTH - 2.5)), (xo, Y_MAIN - 2.0), (xo, 14.0)], speed=1.0),
                   "a visitor walking up the cross corridor")
        if "doorway" not in fired and math.hypot(x - ax, y - ay) < 9.0:
            fired.add("doorway"); px, py = door[0] + 0.3, door[1] + 1.4
            person("nurse_door", [(0.0, px, py, math.pi / 2)] + walk(t + 30.0, [(px, py), (px - 7.0, py)], speed=1.0),
                   "a nurse standing in front of room 10's door")

    go = bed.go_to_door
    bed.go_to_door = lambda room, **kw: go(room, tick=tick, **kw)
    time.sleep(3.0)                                                     # patient models
    m = Mission(bed, auto_confirm=6.0, fault_door={"14": "34"}, log=lambda s: print(s, flush=True))
    r = m.run("10", "MRI")
    print(f"demo mission {'completed' if r['ok'] else 'FAILED'}: {r['reason']}", flush=True)
    time.sleep(4.0); sim.terminate()
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    code = main(); sys.stdout.flush()
    os._exit(code)
