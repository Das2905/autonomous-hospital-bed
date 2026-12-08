"""Evaluation (run with launch/navigation.launch.py): random patient transports through the mission manager while
random people walk and stand in the corridors, measured against the truth (task/truth.py, Gazebo poses).

    ./run.sh python task/evaluate.py [--missions 8] [--seed 1] [--walkers 6] [--standing 2] [--faults 0.25]

  * missions: patient room (random of the 6) and examination (random of MRI, CT, X-RAY, ULTRASOUND); a share of
    them ('faults') with a navigation fault: the first time the bed is sent to a door it goes to the nearest other
    door instead (the sign check must catch it);
  * people (Gazebo actors, spawned once, scripts for the whole run): walkers on random routes through the corridor
    network, along a random line between the centre and a wall, sometimes stopping; standing people by a wall (away
    from doors) who move on every 1-2 min. Actors walk their script blindly (also into a bed that has stopped).

Per mission: completed, time, rooms entered and whether each was the right one (true pose inside it), signs
accepted while the bed was really at another door, wrong doors refused, parking error, closest gap to a person
while the bed moved, fastest passing a person standing there (beside the bed, within 1 m), closest to a wall, localisation error.
A mission that fails is followed by a recovery drive back to the bed store (or the run stops).
Writes out/eval/<date-time>.json and prints the table.
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import rclpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import H, DOORS, X_CROSS, Y_MAIN, Y_SOUTH, Y_NORTH, approach_pose, park_pose, room_door  # noqa: E402
from people import actor_sdf, actor_pose, walk, spawn  # noqa: E402
from bed import Bed  # noqa: E402
from truth import Truth, outline_gap, PERSON_R, HX  # noqa: E402
from mission import Mission, exam_room, EXAMS  # noqa: E402

ROOMS = {r["id"]: r for r in H["rooms"]}
PATIENT_ROOMS = [r for r, v in ROOMS.items() if v["type"] == "PATIENT"]
NEAR = 1.0

# corridor network: nodes (x, y); edges are horizontal (offset across: dy) or vertical (dx)
X_W, X_E, X_ANNEX = 2.5, 53.5, 65.0
NODES = {"mw": (X_W, Y_MAIN), "mx": (X_CROSS, Y_MAIN), "me": (X_E, Y_MAIN), "ma": (X_ANNEX, Y_MAIN),
         "sw": (X_W, Y_SOUTH), "sx": (X_CROSS, Y_SOUTH), "se": (X_E, Y_SOUTH),
         "nw": (X_W, Y_NORTH), "nx": (X_CROSS, Y_NORTH), "ne": (X_E, Y_NORTH),
         "cs": (X_CROSS, -20.5), "cn": (X_CROSS, 25.5)}
EDGES = [("mw", "mx"), ("mx", "me"), ("me", "ma"), ("sw", "sx"), ("sx", "se"), ("nw", "nx"), ("nx", "ne"),
         ("cs", "sx"), ("sx", "mx"), ("mx", "nx"), ("nx", "cn")]
NEIGH = {}
for a, b in EDGES:
    NEIGH.setdefault(a, []).append(b); NEIGH.setdefault(b, []).append(a)
DOOR_PTS = [d["centre"] for ds in DOORS.values() for d in ds]


def near_door(x, y, keep=2.2):
    return any(math.hypot(x - dx, y - dy) < keep + 3.2 and (abs(x - dx) < keep or abs(y - dy) < keep) for dx, dy in DOOR_PTS)


def wander(rng, t0, t1, standing=False):
    """Waypoints [(t, x, y, yaw)] of one person from sim t0 to t1: a random walk over the corridor network along a
    line 1.2-2.4 m off the centre, on one side as people keep when a bed comes (actors walk their script blindly, a
    line within 1.1 m of the centre runs into a bed on the centre line); standing=True: long stops by a wall, away from the doors)."""
    node = rng.choice(list(NODES)); side = lambda: math.copysign(rng.uniform(1.2, 2.4), rng.uniform(-1, 1))
    off = {"h": side(), "v": side()}
    x, y = NODES[node][0] + off["v"], NODES[node][1] + off["h"]
    wps = [(t0, x, y, 0.0)]; t = t0
    speed = rng.uniform(0.8, 1.3)
    while t < t1:
        nxt = rng.choice(NEIGH[node]); (ax, ay), (bx, by) = NODES[node], NODES[nxt]
        horiz = abs(by - ay) < 1e-6
        if rng.random() < 0.5:                               # sometimes change the line it walks on
            off["h" if horiz else "v"] = side()
        if horiz:
            path = [(x, y), (x, ay + off["h"]), (bx, ay + off["h"])]
        else:
            path = [(x, y), (ax + off["v"], y), (ax + off["v"], by)]
        path = [p for i, p in enumerate(path) if i == 0 or math.hypot(p[0] - path[i - 1][0], p[1] - path[i - 1][1]) > 0.05]
        if len(path) > 1:
            seg = walk(t, path, speed=speed)
            wps += seg; t = seg[-1][0]; x, y = path[-1]
        node = nxt
        stop_p, stop_s = (0.9, (45, 120)) if standing else (0.25, (5, 30))
        if rng.random() < stop_p:                            # stop: by a wall, not in front of a door
            if standing:
                ws = math.copysign(2.5, rng.uniform(-1, 1))
                sx, sy = (x, NODES[node][1] + ws) if horiz else (NODES[node][0] + ws, y)
                if not near_door(sx, sy):
                    seg = walk(t, [(x, y), (sx, sy)], speed=speed); wps += seg; t = seg[-1][0]; x, y = sx, sy
            if not near_door(x, y):
                t += rng.uniform(*stop_s); wps.append((t, x, y, wps[-1][3]))
    return wps


def facing_door(pose):
    """The room whose door the bed (true pose) faces: the nearest door within 30 deg of its heading, < 6 m."""
    x, y, yaw = pose; best = None
    for room, ds in DOORS.items():
        for d in ds:
            dx, dy = d["centre"][0] - x, d["centre"][1] - y; r = math.hypot(dx, dy)
            if r < 6.0 and abs(math.remainder(math.atan2(dy, dx) - yaw, 2 * math.pi)) < math.radians(30):
                if best is None or r < best[0]:
                    best = (r, room)
    return best[1] if best else None


def at_approach(pose, r=1.5):
    """The room whose approach point (task/hospital.approach_pose) the bed (true pose) stands within r m of: where
    it is when a sign check ends turned towards the sign, not the door."""
    best = min(((math.hypot(approach_pose(k)[0] - pose[0], approach_pose(k)[1] - pose[1]), k) for k in DOORS), default=None)
    return best[1] if best and best[0] < r else None


def inside(room, x, y):
    r = ROOMS[room]
    return r["min"][0] <= x <= r["max"][0] and r["min"][1] <= y <= r["max"][1]


def fault_for(room):
    """The nearest other door (by approach point): the likeliest navigation error."""
    ax, ay, _ = approach_pose(room)
    return min((r for r in DOORS if r != room and ROOMS.get(r, {}).get("type") not in ("ANNEX", "RECEPTION", "CONTROL")),
               key=lambda r: math.hypot(approach_pose(r)[0] - ax, approach_pose(r)[1] - ay))


def closed_by(T, P, wps, t1, span=2.0):
    """Over the 'span' s before t1, the gap change from the bed's own motion (person held where they were) and from
    the person's (bed held): 'bed' if the bed's share closed more than 0.1 m and more than the person's."""
    import bisect
    def pose(t):
        return P[min(bisect.bisect_left(T, t), len(T) - 1)]
    g = lambda b, q: outline_gap(*b, q[0], q[1]) - PERSON_R
    db = dp = 0.0; t = t1 - span
    while t < t1 - 1e-6:
        b0, b1 = pose(t), pose(t + 0.1); q0, q1 = actor_pose(wps, t), actor_pose(wps, t + 0.1)
        db += g(b1, q0) - g(b0, q0); dp += g(b1, q1) - g(b1, q0); t += 0.1
    return ("bed" if db < -0.1 and db < dp else "person"), round(db, 2), round(dp, 2)


def people_metrics(S, people):
    """Over truth samples S, the people's gaps to the bed outline (circle of PERSON_R):
      gap_moving   the smallest gap while the bed moved (speed over 0.6 s > 0.05 m/s): includes people who walk
                   into the bed (actors walk their script blindly);
      gap_bed      the smallest gap at a moment when the bed's OWN motion closed in on the person (the bed's pose
                   0.3 s later, person held where they are, is nearer): what the bed is answerable for;
      fast         the fastest the bed went passing a person standing there: beside it (level with the bed, along
                   it), within NEAR to the side;
      incidents    every stretch with a gap < 0.3 m while the bed moved: when, who, gap, bed speed, closing, and
                   who closed the gap in the 2 s before (closed_by: bed or person, with each one's share in m)."""
    if len(S) < 8:
        return dict(gap_moving=9.9, gap_bed=9.9, fast=0.0, incidents=[])
    T = np.array([s["t"] for s in S]); P = np.array([s["pose"] for s in S])
    V = np.zeros(len(S))
    for i in range(len(S)):
        a, b = max(i - 3, 0), min(i + 3, len(S) - 1)
        if T[b] > T[a]:
            V[i] = np.hypot(*(P[b, :2] - P[a, :2])) / (T[b] - T[a])
    gap_moving, gap_bed, fast, inc = 9.9, 9.9, 0.0, []
    for k, w in enumerate(people):
        last_inc = -9.0
        for i, s in enumerate(S):
            px, py, _ = actor_pose(w, s["t"])
            if abs(px - s["pose"][0]) > 4 or abs(py - s["pose"][1]) > 4:
                continue
            g = outline_gap(*s["pose"], px, py) - PERSON_R
            moving = V[i] > 0.05
            if moving:
                gap_moving = min(gap_moving, g)
                j = min(i + 3, len(S) - 1)
                closing = outline_gap(*P[j], px, py) - PERSON_R < g - 0.01
                if closing:
                    gap_bed = min(gap_bed, g)
                if g < 0.3:
                    # one record per stretch (< 3 s apart), at its smallest gap: where the person was in the bed frame
                    # (x forward, y left), how fast each moved, and whether the bed's own motion closed in then
                    qx, qy, _ = actor_pose(w, s["t"] - 0.5)
                    c, sn = math.cos(s["pose"][2]), math.sin(s["pose"][2]); dx, dy = px - s["pose"][0], py - s["pose"][1]
                    rec = dict(t=round(s["t"], 1), person=k, gap=round(g, 2), bed_v=round(V[i], 2), bed_closing=bool(closing),
                               person_v=round(math.hypot(px - qx, py - qy) / 0.5, 2),
                               in_bed_frame=[round(c * dx + sn * dy, 2), round(-sn * dx + c * dy, 2)],
                               bed=[round(v, 2) for v in s["pose"]], at=[round(px, 2), round(py, 2)])
                    if s["t"] - last_inc > 3.0:
                        rec["since"] = rec["t"]; inc.append(rec)
                    elif g < inc[-1]["gap"]:
                        rec["since"] = inc[-1]["since"]; inc[-1] = rec
                    last_inc = s["t"]
            qx, qy, _ = actor_pose(w, s["t"] - 0.3)
            if g < NEAR and math.hypot(px - qx, py - qy) < 0.06:
                c, sn = math.cos(s["pose"][2]), math.sin(s["pose"][2])
                if abs(c * (px - s["pose"][0]) + sn * (py - s["pose"][1])) <= HX:     # level with the bed: passing
                    fast = max(fast, V[i])
    for c in inc:
        c["closed_by"], c["by_bed"], c["by_person"] = closed_by(list(T), P, people[c["person"]], c["t"])
    return dict(gap_moving=gap_moving, gap_bed=gap_bed, fast=fast, incidents=inc)


def report(results):
    """The table and the summary of a run's results."""
    print(f"\n{'#':>2} {'patient':>7} {'exam':>10} {'room':>4} {'fault':>9} {'result':>8} {'time s':>6} {'wrong':>5}"
          f" {'refused':>7} {'park cm':>7} {'gap m':>5} {'n<0.3':>5} {'by bed':>6} {'v pass':>6} {'wall m':>6} {'loc m':>5}")
    for r in results:
        f = "->".join(next(iter(r["fault"].items()))) if r["fault"] else "-"
        print(f"{r['n']:>2} {r['patient_room']:>7} {r['exam']:>10} {r['exam_room']:>4} {f:>9} {'ok' if r['ok'] else 'FAILED':>8}"
              f" {r['time']:>6.0f} {r['wrong_rooms'] + r['wrong_accepts']:>5} {r['refused_wrong']:>7}"
              f" {(r['park_err_max'] or 0) * 100:>7.0f} {r['person_gap_moving']:>5.2f} {len(r['incidents']):>5}"
              f" {sum(1 for c in r['incidents'] if c.get('closed_by') == 'bed'):>6} {r['fastest_by_standing']:>6.2f}"
              f" {r['wall_min']:>6.2f} {r['loc_max']:>5.2f}")
    ok = sum(r["ok"] for r in results)
    print(f"\n{ok}/{len(results)} missions completed; rooms entered {sum(len(r['entries']) for r in results)}, wrong rooms"
          f" {sum(r['wrong_rooms'] for r in results)}, signs accepted at a wrong door {sum(r['wrong_accepts'] for r in results)},"
          f" wrong doors refused {sum(r['refused_wrong'] for r in results)}, right doors refused"
          f" {sum(r['refused_right'] for r in results)}; closest to a person while moving"
          f" {min(r['person_gap_moving'] for r in results):.2f} m (incidents < 0.3 m {sum(len(r['incidents']) for r in results)},"
          f" gap closed by the bed in"
          f" {sum(1 for r in results for c in r['incidents'] if c.get('closed_by') == 'bed')}); fastest passing a standing person (beside, within {NEAR} m)"
          f" {max(r['fastest_by_standing'] for r in results):.2f} m/s; closest to a wall {min(r['wall_min'] for r in results):.2f} m;"
          f" mission time {np.mean([r['time'] for r in results if r['ok']] or [0]):.0f} s mean")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missions", type=int, default=8); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--walkers", type=int, default=6); ap.add_argument("--standing", type=int, default=2)
    ap.add_argument("--faults", type=float, default=0.25); ap.add_argument("--auto-confirm", type=float, default=8.0)
    ap.add_argument("--report", metavar="JSON", help="print the table of a written run (out/eval/<date-time>.json),"
                    " adding who closed each incident's gap from its _truth.json")
    a = ap.parse_args()
    if a.report:
        R = json.load(open(a.report)); TR = json.load(open(a.report.replace(".json", "_truth.json")))
        T = [x["t"] for x in TR["samples"]]; P = [x["p"] for x in TR["samples"]]
        res = R["results"]
        for k, r in enumerate(res):
            if "t_start" in r:                                   # recompute the people metrics from the truth
                t_end = res[k + 1]["t_start"] if k + 1 < len(res) else 1e9
                S = [dict(t=x["t"], pose=x["p"]) for x in TR["samples"] if r["t_start"] <= x["t"] < t_end]
                pm = people_metrics(S, TR["people"])
                r.update(person_gap_moving=round(pm["gap_moving"], 2), person_gap_bed=round(pm["gap_bed"], 2),
                         incidents=pm["incidents"], fastest_by_standing=round(pm["fast"], 2))
            else:
                for c in r["incidents"]:
                    c["closed_by"], c["by_bed"], c["by_person"] = closed_by(T, P, TR["people"][c["person"]], c["t"])
        json.dump(R, open(a.report, "w"), indent=1)
        report(R["results"]); return 0
    rng = random.Random(a.seed)
    rclpy.init(); bed = Bed(); tr = Truth(bed); W0 = time.time()

    def log(s):
        print(f"[{bed.sim_time():7.1f} s] {s}", flush=True)

    # people for the whole run (~15 min per mission)
    t0 = bed.sim_time() + 20.0; t1 = t0 + a.missions * 900.0 + 1800.0
    procs = [spawn(actor_sdf("warmup", [(0.0, 64.0, 6.3, -math.pi / 2)]), "warmup")]
    procs[0].wait()
    for i in range(a.walkers + a.standing):
        wps = wander(rng, t0, t1, standing=i >= a.walkers); tr.people.append(wps)
        procs.append(spawn(actor_sdf(f"walker_{i}", wps), f"walker_{i}"))
    for p in procs:
        p.wait()
    log(f"{a.walkers} walkers + {a.standing} standing people spawned")

    plan = []
    for k in range(a.missions):
        pr = rng.choice(PATIENT_ROOMS); ex = rng.choice(EXAMS)
        fault = None
        if rng.random() < a.faults:
            target = rng.choice([pr, exam_room(ex, pr)]); fault = {target: fault_for(target)}
        plan.append((pr, ex, fault))

    m = Mission(bed, auto_confirm=a.auto_confirm, log=log)
    rec = {}                                                       # what the wrapped bed steps saw (true poses)
    enter, verify = bed.enter, bed.verify

    def w_enter(room):
        ok, info = enter(room); x, y, yaw = tr.pose; px, py, _ = park_pose(room)
        other = next((r for r in ROOMS if r != room and inside(r, x, y)), None)    # a wrong room: truly inside another one
        rec["entries"].append(dict(room=room, ok=ok, inside=inside(room, x, y), other=other,
                                   park_err=round(math.hypot(x - px, y - py), 3)))
        return ok, info

    def w_verify(room, **kw):
        ok, rep = verify(room, **kw); at = facing_door(tr.pose) or at_approach(tr.pose)
        rec["verifies"].append(dict(room=room, ok=ok, at=at, text=rep["text"]))
        return ok, rep
    bed.enter, bed.verify = w_enter, w_verify

    os.makedirs(os.path.join(ROOT, "out", "eval"), exist_ok=True)
    path = os.path.join(ROOT, "out", "eval", time.strftime("%Y%m%d-%H%M%S") + ".json")

    def save():                                                    # after every mission: a stopped run keeps its data
        json.dump(dict(args=vars(a), results=results, wall_s=round(time.time() - W0)), open(path, "w"), indent=1)
        with tr.lock:                                              # for analysing incidents afterwards
            S = [dict(t=round(s["t"], 2), p=[round(c, 3) for c in s["pose"]], g=s.get("guard")) for s in tr.samples]
        json.dump(dict(people=tr.people, samples=S), open(path.replace(".json", "_truth.json"), "w"))

    results = []
    for k, (pr, ex, fault) in enumerate(plan):
        rec.update(entries=[], verifies=[]); m.fault_door = dict(fault or {}); mark = tr.mark(); n_ev = len(m.events)
        log(f"=== mission {k + 1}/{len(plan)}: patient in {pr} to {ex}" + (f", fault {fault}" if fault else ""))
        t_start = bed.sim_time(); r = m.run(pr, ex)
        with tr.lock:
            S = tr.samples[mark:]
        pm = people_metrics(S, tr.people); gap, fast = pm["gap_moving"], pm["fast"]
        loc = [s["loc"] for s in S if s["loc"] is not None]
        res = dict(n=k + 1, t_start=round(t_start, 1), patient_room=pr, exam=ex, exam_room=exam_room(ex, pr), fault=fault, ok=r["ok"],
                   reason=r["reason"], time=round(r.get("time", 0.0), 1), entries=rec["entries"], verifies=rec["verifies"],
                   wrong_rooms=sum(1 for e in rec["entries"] if e.get("other")),   # an entry that stopped in the corridor is not one
                   wrong_accepts=sum(1 for v in rec["verifies"] if v["ok"] and v["at"] != v["room"]),
                   refused_wrong=sum(1 for v in rec["verifies"] if not v["ok"] and v["at"] not in (None, v["room"])),
                   refused_right=sum(1 for v in rec["verifies"] if not v["ok"] and v["at"] == v["room"]),
                   park_err_max=max((e["park_err"] for e in rec["entries"]), default=None),
                   person_gap_moving=round(gap, 2), person_gap_bed=round(pm["gap_bed"], 2), incidents=pm["incidents"],
                   fastest_by_standing=round(fast, 2),
                   wall_min=round(min((s["wall"] for s in S), default=9.9), 3), loc_max=round(max(loc, default=float("nan")), 3),
                   holds=sum(1 for e in m.events[n_ev:] if e["state"] == "hold"),
                   retries=sum(1 for e in m.events[n_ev:] if e["state"] == "retry"))
        results.append(res)
        log(f"=== mission {k + 1}: {'OK' if res['ok'] else 'FAILED (' + res['reason'] + ')'} in {res['time']:.0f} s;"
            f" wrong rooms {res['wrong_rooms']}, wrong accepts {res['wrong_accepts']}, refused {res['refused_wrong']},"
            f" person gap moving {gap:.2f} m (bed closing in {pm['gap_bed']:.2f} m, {len(pm['incidents'])} incidents < 0.3 m),"
            f" fastest passing a standing person {fast:.2f} m/s, wall {res['wall_min']:.2f} m")
        for c in pm["incidents"]:
            log(f"    incident: {c}")
        save()
        if not r["ok"]:                                            # back to the store for the next one
            log("recovery: back to the bed store")
            ok = bed.go_to_door(H["bed_store"])[0] and bed.verify(H["bed_store"])[0] and bed.enter(H["bed_store"])[0]
            m.here = H["bed_store"]
            if not ok:
                log("recovery failed: stopping the evaluation"); break

    save()
    report(results)
    print(f"written {os.path.relpath(path, ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    code = main(); sys.stdout.flush()
    os._exit(code)
