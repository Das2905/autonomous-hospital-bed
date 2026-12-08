"""The bed's driving steps, shared by the tests and the mission manager (ROS 2, with launch/navigation.launch.py).

    bed = Bed()                       # rclpy.init() first; waits for Nav2 (AMCL)
    bed.leave("A1")                   # back straight out of a room to the corridor in front of its door (LiDAR)
    bed.go_to_door("14")              # Nav2 along the corridors, arriving along the corridor, then face the door
    ok, report = bed.verify("14")     # read the door sign (task/room_id.py)
    bed.enter("14")                   # straight in along the door to the parking pose (LiDAR)

Rooms and poses come from task/hospital.py; door passes from task/door_pass.py; nothing here uses Gazebo.
Each step returns (ok, info).
"""
import math, os, sys, time
import rclpy
import rclpy.parameter
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hospital import world_to_map, map_to_world, room_door, park_pose, approach_pose, arrival_pose  # noqa: E402
from door_pass import DoorPass  # noqa: E402
from room_id import RoomIdentifier, verify as verify_tags, TAGS  # noqa: E402

NEAR_GOAL = 0.4                      # m: a Nav2 leg to a door is done this close to its goal (see go_to_door)


def door_depth(room, target):
    """How far 'target' (world x, y) lies from the centre of room_door(room), along its axis: DoorPass stops the bed
    there, measured from the door it sees on the LiDAR (into the room: the parking pose; out: the approach)."""
    d = room_door(room); ux, uy = d["into_corridor"]
    return abs((target[0] - d["centre"][0]) * ux + (target[1] - d["centre"][1]) * uy)


class Bed:
    def __init__(self, debug=False):
        self.nav = BasicNavigator()
        self.nav.set_parameters([rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])  # /clock
        self.dp = DoorPass(self.nav); self.rid = RoomIdentifier(self.nav, self.dp)
        self.debug = debug; self.glanced = None
        self.nav.waitUntilNav2Active(localizer="amcl")

    def sim_time(self):
        return self.nav.get_clock().now().nanoseconds * 1e-9

    def map_pose(self):
        """The bed's pose (world frame) from localisation (TF map -> base_link)."""
        t = self.rid._tf("base_link", timeout=10.0); q = t.transform.rotation
        return map_to_world(t.transform.translation.x, t.transform.translation.y,
                            math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def _pose_msg(self, x, y, yaw):
        p = PoseStamped(); p.header.frame_id = "map"; p.header.stamp = self.nav.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = x, y
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def leave(self, room):
        """Back straight out of 'room' (head end first) to the corridor in front of its door."""
        ok, info = self.dp.run(room_door(room)["centre"], direction=-1, stop_at=door_depth(room, approach_pose(room)),
                               speed=0.2, debug=self.debug)
        return ok, f"out of {room}: {info}"

    def arrival(self, room):
        """The approach point of 'room', heading along the corridor the way the bed will come in: the shorter of
        Nav2's two plans (one per direction). Which way the bed arrives depends on the route, not on where the door
        is from here (from the bed store, room 40 lies west, but the route comes round through the cross corridor
        and arrives heading east: a goal heading west there made the bed turn round at the end)."""
        ax, ay, _ = approach_pose(room); ux, uy = room_door(room)["into_corridor"]
        best = None
        for yaw in (math.atan2(ux, -uy), math.atan2(-ux, uy)):         # the two ways along the corridor
            path = self.nav.getPath(PoseStamped(), self._pose_msg(*world_to_map(ax, ay, yaw)), use_start=False)
            if path is not None and len(path.poses) > 1:
                P = path.poses
                L = sum(math.hypot(P[i + 1].pose.position.x - P[i].pose.position.x,
                                   P[i + 1].pose.position.y - P[i].pose.position.y) for i in range(len(P) - 1))
                if best is None or L < best[0]:
                    best = (L, yaw)
        if best is None:                                               # no plan: the straight-line guess
            bx, by, _ = self.map_pose()
            return arrival_pose(room, bx, by)
        return ax, ay, best[1]

    def go_to_door(self, room, timeout=900.0, tick=None, retarget=6.0, depths=(3.2, 4.4)):
        """Nav2 along the corridors to the point in front of room's door, arriving along the corridor, then turn on
        the spot to face the door. tick(): called while Nav2 drives (e.g. a test's scenario director).

        The goal is on the door's axis; how far out from the door (its depth) does not matter to the door pass,
        which drives along the axis from wherever it starts. So 'retarget' m before the goal, driving along the
        corridor, the goal is moved to the depth the bed is driving at (within 'depths': room to turn, >= 2 m to
        line up): Nav2 would otherwise shift the 2.2 m bed sideways in the last metre, which its lattice planner and
        pure pursuit do by looping and turning on the spot (room 40: 1 m off, 45 s).
        Within NEAR_GOAL of the goal's position for 1.5 s the leg is done, whatever the heading: the turn on the spot
        sets it. Nav2 would fix the last half-radian with lattice loops, the 2.2 m bed swinging round a junction
        (room 36's door: 0.18 m from the goal, 0.5 rad off, 120 s of looping)."""
        gx, gy, gyaw = self.arrival(room)
        self.nav.goToPose(self._pose_msg(*world_to_map(gx, gy, gyaw)))
        d = room_door(room); (cx, cy), (ux, uy) = d["centre"], d["into_corridor"]
        w0 = time.time(); t_look = 0.0; looked = False; near_since = None; near = False
        while not self.nav.isTaskComplete():
            rclpy.spin_once(self.nav, timeout_sec=0.1)
            if tick: tick()
            if not looked and time.time() - t_look > 0.5:
                t_look = time.time(); x, y, yaw = self.map_pose()
                along = (gx - x) * math.cos(gyaw) + (gy - y) * math.sin(gyaw)
                if 0.0 < along < retarget and math.cos(yaw - gyaw) > 0.9:
                    looked = True
                    depth = min(max((x - cx) * ux + (y - cy) * uy, depths[0]), depths[1])
                    if abs(depth - door_depth(room, (gx, gy))) > 0.1:
                        gx, gy = cx + ux * depth, cy + uy * depth
                        self.nav.goToPose(self._pose_msg(*world_to_map(gx, gy, gyaw)))
            x, y, _ = self.map_pose()
            if math.hypot(gx - x, gy - y) < NEAR_GOAL:
                near_since = near_since or time.time()
                if time.time() - near_since > 1.5:
                    self.nav.cancelTask(); near = True; break
            else:
                near_since = None
            if time.time() - w0 > timeout:
                self.nav.cancelTask(); break
        res = self.nav.getResult()
        if res != TaskResult.SUCCEEDED and not near:
            return False, f"Nav2 to the door of {room}: {res}"
        self.rid.glance_start()                                        # read the sign while turning to the door
        for _ in range(2):                                             # face the door (again if far off)
            e = math.remainder(approach_pose(room)[2] - self.map_pose()[2], 2 * math.pi)
            if abs(e) < math.radians(10):
                break
            self.dp.turn(e, on_step=self.rid.glance)
        self.glanced = list(self.rid.glances)
        return True, f"at the door of {room}" + (f" ({door_depth(room, (gx, gy)):.1f} m out)" if looked else "")

    def facing_room(self):
        """The room whose door is straight ahead of the bed (its localised pose): within 30 deg of its heading, < 6 m."""
        from hospital import H
        x, y, yaw = self.map_pose(); best = None                       # world frame
        for r in H["rooms"]:
            try:
                c = room_door(r["id"])["centre"]
            except Exception:
                continue
            d = math.hypot(c[0] - x, c[1] - y); a = abs(math.remainder(math.atan2(c[1] - y, c[0] - x) - yaw, 2 * math.pi))
            if d < 6.0 and a < math.radians(30) and (best is None or d < best[0]):
                best = (d, r["id"])
        return best[1] if best else None

    def _glanced(self, room):
        """The sign check on the frames taken while the bed turned to face the door (go_to_door). Only the tags of
        the door it now faces (map pose) count: on the way round the camera may sweep past a neighbouring door's
        sign. It decides only the clear cases: this room's sign verified, or the facing door's sign read and it is
        another room's. Anything else (nothing read, a tag off its place, a colour not matched): None, and the bed
        looks again standing still, as before. (ok, report) or None."""
        looks, self.glanced = self.glanced or [], None
        facing = self.facing_room()
        if facing is None or not looks:
            return None
        other = None
        for dets, c2m in looks:
            ok, rep = verify_tags([d for d in dets if d["id"] in TAGS and TAGS[d["id"]]["room"] == facing], c2m, room)
            if ok:
                return True, dict(rep, seen=[r for r in rep["seen"] if r["ok"]], turned_deg=0)
            if facing != room and rep["seen"]:
                other = rep
        if other is not None:
            return False, dict(other, seen=other["seen"][:1], turned_deg=0)
        return None

    def verify(self, room, attempts=3, wait=5.0):
        """Read the sign; a person may stand in front of it: up to 'attempts' looks, 'wait' s apart, until a sign is
        read (this room's, or another room's: then the bed knows it is at the wrong door). Read already while the bed
        turned to face the door (go_to_door): no further look."""
        stats = dict(getattr(self.rid, "glance_stats", {}), facing=self.facing_room())
        g = self._glanced(room)
        if g is not None:
            ok, rep = g; rep["attempts"] = 0
            seen = ", ".join(f"tag {r['id']} ({r['room']}, {r.get('pos_err')} m, {r.get('colour')})" for r in rep["seen"])
            rep["text"] = f"sign of {room}: {rep['result']} (read while turning to the door); seen {seen}"
            return ok, rep
        for i in range(attempts):
            ok, rep = self.rid.check(room, turn_back=False)   # refused: Nav2 drives on from here
            if ok or any(r["room"] != "?" for r in rep["seen"]) or i == attempts - 1:   # a sign read: no use waiting
                break
            t = time.time()
            while time.time() - t < wait:
                self.dp._spin()
        rep["attempts"] = i + 1
        if ok and abs(rep.get("turned_deg", 0)) > 3:       # going in: face the door again (the door pass finds the
            e = math.remainder(approach_pose(room)[2] - self.map_pose()[2], 2 * math.pi)   # wall ahead, not at 30 deg)
            self.dp.turn(e)
        seen = ", ".join(f"tag {r['id']} ({r['room']}, {r.get('pos_err')} m, {r.get('colour')})" for r in rep["seen"])
        rep["text"] = (f"sign of {room}: {rep['result']}" + (f", turned {rep['turned_deg']} deg" if "turned_deg" in rep else "")
                       + f"; seen {seen or 'nothing'}" + (f" ({rep['attempts']} looks)" if rep["attempts"] > 1 else ""))
        rep["while_turning"] = stats                     # frames / frames with tags / no camera pose; the door faced
        return ok, rep

    def enter(self, room):
        """Straight in through room's door, foot end first, to its parking pose."""
        ok, info = self.dp.run(room_door(room)["centre"], direction=+1, speed=0.3,
                               stop_at=door_depth(room, park_pose(room)), debug=self.debug)
        return ok, f"into {room}: {info}"
