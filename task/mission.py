"""Mission manager: one patient transport, from a request to the bed back in its store (ROS 2).

    ./run.sh python task/mission.py                       # serve requests (with launch/navigation.launch.py)
    ./run.sh python task/request.py 10 MRI                # ... from another terminal: patient in room 10, MRI
    ./run.sh python task/mission.py --once 10 MRI         # one mission, then exit

A request names the patient's room and the examination (MRI, CT, X-RAY, ULTRASOUND, or an exam room's id). The
exam room is the room of that type (X-ray: the nearest of 02 / 12 / 42 to the patient's room). Then, with the steps of
task/bed.py:

   bed store --leave--> corridor --Nav2--> patient room's door --sign verified?--> in --[patient transfer: staff
   confirm]--> out --Nav2--> exam room's door --sign verified?--> in --[transfer: staff confirm]--> out --Nav2-->
   bed store's door --sign verified?--> in: done.

The bed never enters a room whose sign it has not verified (task/room_id.py: tag ID + position + colour). If the sign
shows another room, the bed knows from that tag where it really is and drives to the right door once more; then it
stops and calls staff. Any other step that fails is tried once more; then the bed holds where it is (in the
corridor, never inside a wrong room) and calls staff ("hold"). Staff confirm a patient transfer on /mission/confirm
(std_msgs/String "ok"; "abort" ends the mission); in the simulation a transfer confirms itself after auto_confirm s.

Interfaces (JSON in std_msgs/String, so that no interface package has to be built):
  /mission/request   {"patient_room": "10", "exam": "MRI"}
  /mission/status    {"state", "step", "patient_room", "exam_room", "patient_on_board", "info", "t"} (latched)
  /mission/confirm   "ok" | "abort"
"""
import argparse, json, math, os, sys, time
import rclpy
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hospital import H, approach_pose  # noqa: E402
from bed import Bed  # noqa: E402

ROOMS = {r["id"]: r for r in H["rooms"]}
EXAMS = ("MRI", "CT", "X-RAY", "ULTRASOUND")


def exam_room(exam, patient_room):
    """Room id for an examination type (nearest of its kind to the patient's room) or an exam room's id."""
    e = str(exam).upper().replace("XRAY", "X-RAY")
    if e in ROOMS and ROOMS[e]["type"] in EXAMS:
        return e
    if e not in EXAMS:
        raise ValueError(f"unknown examination {exam!r} (one of {', '.join(EXAMS)} or an exam room's id)")
    px, py, _ = approach_pose(patient_room)
    return min((r for r in ROOMS.values() if r["type"] == e),
               key=lambda r: math.hypot(approach_pose(r["id"])[0] - px, approach_pose(r["id"])[1] - py))["id"]


class Mission:
    def __init__(self, bed, auto_confirm=12.0, log=print, fault_door=None):
        """fault_door: {room: other room} - for tests: the first time the bed is sent to room's door it goes to
        other room's door instead (a navigation error), to check that the sign check catches it."""
        self.bed = bed; self.auto_confirm = auto_confirm; self.log = log; self.fault_door = dict(fault_door or {})
        self.here = H["bed_store"]; self.status = {}; self.confirm = None
        q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = bed.nav.create_publisher(String, "/mission/status", q)
        bed.nav.create_subscription(String, "/mission/confirm", lambda m: setattr(self, "confirm", m.data.strip().lower()), 10)
        self.events = []

    def _status(self, state, step, info="", **kw):
        self.status.update(state=state, step=step, info=info, t=round(self.bed.sim_time(), 1), **kw)
        self.pub.publish(String(data=json.dumps(self.status)))
        self.events.append(dict(self.status)); self.log(f"[{self.status['t']:7.1f} s] {state:<8} {step}" + (f"  - {info}" if info else ""))

    def _wait(self, s):
        t = time.time()
        while time.time() - t < s:
            self.bed.dp._spin()

    def _try(self, step, fn, *args):
        """Run a bed step, once more if it fails. Returns (ok, info)."""
        for attempt in (1, 2):
            ok, info = fn(*args)
            if ok:
                return True, info
            self._status("retry" if attempt == 1 else "hold", step, info)
            if attempt == 1:
                self._wait(3.0)
        return False, info

    def _to_room(self, room, purpose):
        """From the corridor in front of the room the bed is in (already left) to inside 'room'."""
        target = self.fault_door.pop(room, room)               # test fault: the wrong door, once
        self._status("driving", f"to the door of {room} ({purpose})")
        ok, info = self._try(f"to the door of {room}", self.bed.go_to_door, target)
        if not ok:
            return False
        for attempt in (1, 2):
            self._status("checking", f"sign of {room}")
            ok, rep = self.bed.verify(room)
            if ok:
                self._status("checking", f"sign of {room}", rep["text"]); break
            other = next((r["room"] for r in rep["seen"] if r["room"] not in (room, "?")), None)
            self._status("refused", f"sign of {room}", rep["text"] + "; NOT entering")
            if attempt == 2 or other is None:
                self._status("hold", f"at a door, not {room}", "sign not verified: staff called"); return False
            self._status("driving", f"at the door of {other}, not {room}: to the door of {room}")
            ok, info = self._try(f"to the door of {room}", self.bed.go_to_door, room)
            if not ok:
                return False
        self._status("entering", f"room {room}")
        ok, info = self._try(f"into {room}", self.bed.enter, room)
        if ok:
            self.here = room
        return ok

    def _leave(self):
        self._status("leaving", f"room {self.here}")
        ok, info = self._try(f"out of {self.here}", self.bed.leave, self.here)
        return ok

    def _transfer(self, what):
        """Patient transfer by staff: wait for "ok" on /mission/confirm (simulation: by itself after auto_confirm s)."""
        self.confirm = None; t0 = time.time()
        self._status("transfer", what, "staff: confirm on /mission/confirm" +
                     (f" (simulation: by itself in {self.auto_confirm:.0f} s)" if self.auto_confirm else ""))
        while self.confirm is None:
            self.bed.dp._spin()
            if self.auto_confirm and time.time() - t0 > self.auto_confirm:
                self.confirm = "ok"
        return self.confirm == "ok"

    def run(self, patient_room, exam):
        t0 = self.bed.sim_time()
        try:
            dest = exam_room(exam, patient_room)
        except ValueError as e:
            self._status("rejected", "request", str(e)); return dict(ok=False, reason=str(e))
        if ROOMS.get(patient_room, {}).get("type") != "PATIENT":
            self._status("rejected", "request", f"{patient_room} is not a patient room"); return dict(ok=False, reason="not a patient room")
        self.status = dict(patient_room=patient_room, exam_room=dest, exam=str(exam).upper(), patient_on_board=False)
        self._status("accepted", f"patient in {patient_room} to {exam} ({dest})")
        legs = [(patient_room, "pick up the patient", "patient on board", True),
                (dest, f"{ROOMS[dest]['type']} examination", "patient handed over", False),
                (H["bed_store"], "back to the bed store", None, None)]
        for room, purpose, transfer, on_board in legs:
            if not self._leave() or not self._to_room(room, purpose):
                return self._end(False, t0, f"stopped on the way to {room}")
            if transfer:
                if not self._transfer(transfer):
                    return self._end(False, t0, "aborted by staff")
                self.status["patient_on_board"] = on_board
        return self._end(True, t0, "bed back in its store")

    def _end(self, ok, t0, info):
        self._status("done" if ok else "failed", "mission", f"{info}; {self.bed.sim_time() - t0:.0f} s")
        return dict(ok=ok, reason=info, time=self.bed.sim_time() - t0, events=list(self.events))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", nargs=2, metavar=("PATIENT_ROOM", "EXAM"))
    ap.add_argument("--auto-confirm", type=float, default=12.0, help="s; 0: wait for staff on /mission/confirm")
    a = ap.parse_args()
    rclpy.init(); bed = Bed(); m = Mission(bed, auto_confirm=a.auto_confirm)
    if a.once:
        r = m.run(*a.once); os._exit(0 if r["ok"] else 1)
    queue = []
    bed.nav.create_subscription(String, "/mission/request", lambda msg: queue.append(json.loads(msg.data)), 10)
    m._status("idle", "waiting for a request on /mission/request")
    while rclpy.ok():
        bed.dp._spin()
        if queue:
            q = queue.pop(0); m.run(str(q.get("patient_room")), q.get("exam"))
            m._status("idle", "waiting for a request on /mission/request")


if __name__ == "__main__":
    main()
