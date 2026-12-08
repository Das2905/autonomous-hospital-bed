"""Mission test (run with launch/navigation.launch.py): whole patient transports through the mission manager
(task/mission.py), with a navigation fault injected, measured against the truth (task/truth.py).

  mission 1: patient in room 10 to MRI (room 14). Fault: the first time the bed is sent to the MRI's door, it is
             sent to the CT's door (34) instead. The sign check must refuse it (tag of 34), the bed must not go in,
             drive to the MRI's door and go in there.

The patient figure (task/patient_sim.py) runs beside it: it lies in room 10, rides on the bed, lies on the MRI table.

PASSED if the mission ends with the bed back in its store; the faulted door was refused and the bed never went into
a room it was not sent to (true pose after every entry inside the right room); every parking within 0.25 m of its
parking pose; never closer than 0.02 m to a wall; the patient on board between pickup and handover only.

    ./run.sh python task/mission_test.py [--fault 14=34] [--patient 10] [--exam MRI]
"""
import argparse, math, os, subprocess, sys, threading, time
import rclpy
from nav2_msgs.msg import SpeedLimit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import H, park_pose  # noqa: E402
from bed import Bed  # noqa: E402
from truth import Truth  # noqa: E402
from mission import Mission, exam_room  # noqa: E402

ROOMS = {r["id"]: r for r in H["rooms"]}


def inside(room, x, y):
    r = ROOMS[room]
    return r["min"][0] <= x <= r["max"][0] and r["min"][1] <= y <= r["max"][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="10"); ap.add_argument("--exam", default="MRI")
    ap.add_argument("--fault", default="14=34", help="ROOM=OTHER: sent to ROOM's door the first time, go to OTHER's")
    ap.add_argument("--auto-confirm", type=float, default=8.0)
    ap.add_argument("--no-patient", action="store_true", help="do not start task/patient_sim.py")
    ap.add_argument("--watch", action="store_true", help="every 30 s: the node's sim time, true pose, speed limit")
    a = ap.parse_args()
    fault = dict([a.fault.split("=")]) if a.fault else {}

    sim = None if a.no_patient else subprocess.Popen([sys.executable, "-u", os.path.join(ROOT, "task", "patient_sim.py")],
                                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rclpy.init(); bed = Bed(); tr = Truth(bed); T0 = time.time()
    entries = []                                                    # (room, true pose after the entry, parking error)
    enter = bed.enter

    def checked_enter(room):
        ok, info = enter(room)
        x, y, yaw = tr.pose; px, py, _ = park_pose(room)
        entries.append((room, (round(x, 2), round(y, 2)), math.hypot(x - px, y - py), inside(room, x, y)))
        return ok, info
    bed.enter = checked_enter

    m = Mission(bed, auto_confirm=a.auto_confirm, fault_door=fault, log=lambda s: print(s, flush=True))
    limit = [None]
    bed.nav.create_subscription(SpeedLimit, "/speed_limit", lambda msg: limit.__setitem__(0, round(msg.speed_limit, 2)), 10)

    def watchdog():                                                 # a thread: shows a stalled node or a slow drive
        while True:
            time.sleep(30.0)
            p = tr.pose and tuple(round(c, 2) for c in tr.pose)
            print(f"    [watch {time.time() - T0:5.0f} s wall] node sim time {bed.sim_time():7.1f} s, true pose {p},"
                  f" speed limit {limit[0]}", flush=True)
    if a.watch:
        threading.Thread(target=watchdog, daemon=True).start()
    time.sleep(3.0 if sim else 0.0)                                 # the patient models are being spawned
    r = m.run(a.patient, a.exam)
    dest = exam_room(a.exam, a.patient)
    ev = r.get("events", [])

    s = tr.since()
    print(f"\nmission {'completed' if r['ok'] else 'FAILED'}: {r['reason']}; {r.get('time', 0):.0f} s sim, {time.time() - T0:.0f} s wall")
    for room, p, err, ins in entries:
        print(f"  entered {room}: bed at {p}, {err * 100:.0f} cm from the parking pose, inside {room}: {ins}")
    expected = [a.patient, dest, H["bed_store"]]
    rooms_entered = [e[0] for e in entries]
    refused = [e for e in ev if e["state"] == "refused"]
    for e in refused:
        print(f"  refused at {e['t']:.0f} s: {e['info']}")
    board = [(e["state"], e["patient_on_board"]) for e in ev]
    on = [i for i, (_, b) in enumerate(board) if b]
    board_ok = bool(on) and ev[on[0] - 1]["step"] == "patient on board" and ev[on[-1]]["step"] == "patient handed over" \
        and not ev[-1]["patient_on_board"]
    print(f"closest to a wall {s['wall']:.2f} m, localisation error max {s['loc_max']:.2f} m; patient on board pickup -> handover: {board_ok}")
    good = (r["ok"] and rooms_entered == expected and all(e[3] for e in entries) and all(e[2] < 0.25 for e in entries)
            and s["wall"] > 0.02 and board_ok and (len(refused) >= 1 if fault else not refused))
    print("MISSION TEST " + ("PASSED" if good else "FAILED"), flush=True)
    if sim:
        sim.terminate()
    return 0 if good else 1


if __name__ == "__main__":
    code = main(); sys.stdout.flush()
    os._exit(code)
