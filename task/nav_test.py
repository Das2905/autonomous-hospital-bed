"""Navigation test (run with launch/navigation.launch.py): the bed visits rooms through their doors and comes home.

    ./run.sh python task/nav_test.py [--rooms 10 14 02]

For each room (task/hospital.py):
  1. back straight out of the room the bed is in, along the door it sees on the LiDAR (task/door_pass.py), to the
     corridor in front of that door (at the start: out of the bed store);
  2. Nav2 NavigateToPose (Smac Lattice + RPP, AMCL) along the corridors to the point in front of the next door,
     arriving along the corridor (hospital.arrival_pose), then a turn on the spot to face the door;
  3. read the sign at the door (task/room_id.py RoomIdentifier: AprilTag id + position + band colour, turning
     towards a sign that is out of view); the bed goes in only if it says "verified", and the same view must be
     refused for a room the bed is not at;
  4. straight in along that door to the parking pose (door_pass.py).
Finally back into the bed store. The steps are task/bed.py's; measured against Gazebo's true pose
(task/truth.py, never used for driving):
  * success and time per room, final position / heading error at the parking pose;
  * closest approach: the true bed outline (description/urdf.py FOOTPRINT) to any wall, door leaf, fixture or
    person that cuts the LiDAR plane (cad/hospital.json), over the whole drive;
  * localisation error: the bed's pose in the map frame (TF map -> base_link: AMCL + odometry) vs the truth.
"""
import argparse, math, os, sys
import numpy as np
import rclpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import H, park_pose  # noqa: E402
from bed import Bed  # noqa: E402
from truth import Truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rooms", nargs="+", default=["10", "14", "02"])
    ap.add_argument("--no-verify", action="store_true", help="skip reading the room signs"); a = ap.parse_args()
    rclpy.init(); bed = Bed(debug=True); tr = Truth(bed); wrong_ok = []
    rows = []; here = H["bed_store"]
    for name in list(a.rooms) + [H["bed_store"]]:
        t0 = bed.sim_time(); m = tr.mark(); notes = []
        ok, info = bed.leave(here); notes.append(info)                       # 1. out of the room the bed is in
        if ok:
            ok, info = bed.go_to_door(name)                                   # 2. Nav2 to the next door
            if not ok: notes.append(info)
        if ok and not a.no_verify:                                            # 3. is this the room?
            ok, rep = bed.verify(name); notes.append(rep["text"])
            other = next(r for r in list(a.rooms) + [H["bed_store"], "10"] if r != name)
            if bed.rid.recheck(other)[0]:
                wrong_ok.append((name, other)); notes.append(f"  ACCEPTED as room {other} too")
            if not ok: notes.append(f"not entering {name}")
        if ok:
            ok, info = bed.enter(name); notes.append(info)                    # 4. straight in
        park = park_pose(name); tx, ty, tyaw = tr.pose; r = tr.since(m)
        err = math.hypot(tx - park[0], ty - park[1]); yerr = math.degrees(abs(math.remainder(tyaw - park[2], 2 * math.pi)))
        rows.append((name, ok, bed.sim_time() - t0, err, yerr, r["wall"]))
        print(f"{name:>4}: {'reached' if ok else 'FAILED '}  {rows[-1][2]:5.0f} s sim  final error {err * 100:4.0f} cm {yerr:4.1f} deg"
              f"  closest approach {r['wall'] * 100:4.0f} cm  localisation max error {r['loc_max'] * 100:3.0f} cm", flush=True)
        for n in notes: print("      " + n, flush=True)
        if not ok: break
        here = name
    e = np.array(tr.since()["loc"] or [np.nan]); worst = min(r[5] for r in rows)
    print(f"localisation (map pose vs truth): mean {np.nanmean(e) * 100:.1f} cm, 95th pct {np.nanpercentile(e, 95) * 100:.1f} cm,"
          f" max {np.nanmax(e) * 100:.1f} cm")
    print(f"closest approach overall {worst * 100:.0f} cm")
    if not a.no_verify:
        print(f"rooms verified before entering: {sum(r[1] for r in rows)}/{len(a.rooms) + 1}; "
              f"views accepted for a room the bed was not at: {len(wrong_ok)} {wrong_ok or ''}")
    good = (len(rows) == len(a.rooms) + 1 and all(r[1] for r in rows) and worst > 0.02 and all(r[3] < 0.25 for r in rows)
            and not wrong_ok)
    print("NAV TEST " + ("PASSED" if good else "FAILED"), flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    code = main(); sys.stdout.flush()
    os._exit(code)
