"""The hospital layout from cad/hospital.json, shared by the launch files and the tasks.

H        the whole JSON (rooms, doors, tags, walls, ...), world frame (m), from cad/export_hospital.py
ROOM     room id -> room;  DOORS: room id -> its doors
HOME     where the bed parks: the middle of the bed store, foot end facing south (as in the CAD); the SLAM map was
         made from here, so the map frame IS this pose
Y_MAIN, Y_SOUTH, Y_NORTH, X_CROSS   corridor centre lines
world_to_map / map_to_world          poses (x, y, yaw) between the world (Gazebo) and the map frame
"""
import json, math, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = json.load(open(os.path.join(ROOT, "cad", "hospital.json")))
ROOM = {r["id"]: r for r in H["rooms"]}
DOORS = {}
for _d in H["doors"]:
    if _d.get("room"):
        DOORS.setdefault(_d["room"], []).append(_d)
_S = ROOM[H["bed_store"]]
HOME = ((_S["min"][0] + _S["max"][0]) / 2, (_S["min"][1] + _S["max"][1]) / 2, -math.pi / 2)
Y_MAIN = (ROOM["02"]["max"][1] + ROOM["04"]["min"][1]) / 2
Y_SOUTH = (ROOM["00"]["max"][1] + ROOM["02"]["min"][1]) / 2
Y_NORTH = (ROOM["04"]["max"][1] + ROOM["06"]["min"][1]) / 2
X_CROSS = (ROOM["10"]["max"][0] + ROOM["30"]["min"][0]) / 2


def world_to_map(x, y, yaw=0.0):
    c, s = math.cos(HOME[2]), math.sin(HOME[2]); dx, dy = x - HOME[0], y - HOME[1]
    return c * dx + s * dy, -s * dx + c * dy, math.remainder(yaw - HOME[2], 2 * math.pi)


def map_to_world(x, y, yaw=0.0):
    c, s = math.cos(HOME[2]), math.sin(HOME[2])
    return HOME[0] + c * x - s * y, HOME[1] + s * x + c * y, math.remainder(yaw + HOME[2], 2 * math.pi)


# ---- free poses for the bed (outline from description/urdf.py) against the true geometry at the LiDAR plane ----
Z_LIDAR = 0.396
_BOXES = None


def _boxes():
    global _BOXES
    if _BOXES is None:
        import numpy as np
        _BOXES = np.array([b["min"][:2] + b["max"][:2] for b in H["walls"] + H["collide"]
                           if b["min"][2] <= Z_LIDAR <= b["max"][2]])           # x0 y0 x1 y1
    return _BOXES


def clearance(x, y, yaw, footprint=None):
    """Smallest distance (m) from the bed outline at the world pose (x, y, yaw) to any wall, door leaf, fixture or
    person box cutting the LiDAR plane; -0.01 when they overlap."""
    import numpy as np
    if footprint is None:
        sys_path = os.path.join(ROOT, "description")
        import sys
        if sys_path not in sys.path: sys.path.insert(0, sys_path)
        from urdf import FOOTPRINT as footprint
    fp = np.asarray(footprint, float); edge = np.concatenate([np.linspace(fp[i], fp[(i + 1) % len(fp)], 25)
                                                              for i in range(len(fp))])
    c, s = math.cos(yaw), math.sin(yaw)
    px, py = x + c * edge[:, 0] - s * edge[:, 1], y + s * edge[:, 0] + c * edge[:, 1]
    B = _boxes(); B = B[(B[:, 0] < x + 4) & (B[:, 2] > x - 4) & (B[:, 1] < y + 4) & (B[:, 3] > y - 4)]
    if not len(B): return 9.9
    dx = np.maximum(np.maximum(B[None, :, 0] - px[:, None], 0), px[:, None] - B[None, :, 2])
    dy = np.maximum(np.maximum(B[None, :, 1] - py[:, None], 0), py[:, None] - B[None, :, 3])
    d = np.hypot(dx, dy); d[(dx == 0) & (dy == 0)] = -0.01
    return float(d.min())


def room_door(room):
    """The room's door the bed uses: the widest door to a corridor (MRI / CT have 2 m doors to the main corridor)."""
    return max((d for d in DOORS[room] if d["kind"] == "door"), key=lambda d: (d["width"], -abs(d["centre"][1] - Y_MAIN)))


def turn_clearance(x, y):
    """Smallest clearance of the bed outline over a full turn on the spot at (x, y) (headings every 10 deg)."""
    return min(clearance(x, y, math.radians(a)) for a in range(0, 180, 10))


def park_pose(room, min_clear=0.15, sweep_clear=0.05, depths=(1.6, 3.0)):
    """World pose where the bed parks in a room, foot end first, on the axis of room_door(room): reached straight in
    (every pose on the way clear by sweep_clear) and left by backing straight out, so no room to turn is needed
    (clinical rooms rarely have it: open door leaves, X-ray tables). Of the depths (centre behind the door line, the
    whole bed inside) the one with the most clearance, at least min_clear."""
    d = room_door(room); ux, uy = d["into_corridor"]; yaw = math.atan2(-uy, -ux)
    best = None
    for k in range(int(depths[0] * 10), int(depths[1] * 10) + 1):
        x, y = d["centre"][0] - ux * k / 10, d["centre"][1] - uy * k / 10
        c = clearance(x, y, yaw)
        if c < sweep_clear:
            break                                                  # the way in is blocked from here on
        if c >= min_clear and (best is None or c > best[0] + 0.01):
            best = (c, (x, y, yaw))
    if best is None:
        raise ValueError(f"no free parking pose in room {room}")
    return best[1]


def approach_pose(room, dist=3.6):
    """World pose in the corridor in front of room_door(room), facing the door (foot end first), 3.6 m out: 2.5 m to
    line up on the door (task/door_pass.py) before the foot end reaches it."""
    d = room_door(room); ux, uy = d["into_corridor"]
    return d["centre"][0] + ux * dist, d["centre"][1] + uy * dist, math.atan2(-uy, -ux)


def arrival_pose(room, x, y):
    """Nav2 goal for a corridor leg to 'room' from world (x, y): the approach point, heading ALONG the corridor the
    way the bed comes in. The 90 deg turn to face the door is then made on the spot (task/door_pass.py turn): asked
    of Nav2, the lattice planner makes it with arcs that swing the 2.2 m bed towards the corridor wall and RPP stops
    ("collision ahead"). The 6 m corridors leave room for the turn (turn_clearance)."""
    ax, ay, _ = approach_pose(room); ux, uy = room_door(room)["into_corridor"]
    cx, cy = -uy, ux                                         # along the corridor
    if (ax - x) * cx + (ay - y) * cy < 0:
        cx, cy = -cx, -cy
    return ax, ay, math.atan2(cy, cx)


def door_in(room):
    """Waypoints into a room: line up in the corridor in front of the door, then straight in to the parking pose.
    (Smac Lattice threads the 2.2 m bed through a 1.4 m door from a lined-up pose, but searching for that alignment
    from far away exhausts it, so a trip is planned leg by leg with NavigateThroughPoses.)"""
    return [approach_pose(room), park_pose(room)]


def back_out(room):
    """Leaving a room: back straight out from its parking pose to its approach pose in the corridor; the distance (m)."""
    p, q = park_pose(room), approach_pose(room)
    return math.hypot(p[0] - q[0], p[1] - q[1])
