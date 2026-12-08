"""Door passage on the LiDAR: drive the bed straight through a door along the axis of the opening it sees.

A 1.4 m door leaves the 1.07 m wide (padded) bed 16 cm per side; global localisation (AMCL, ~5-10 cm) plus one
costmap cell is too coarse for that, so Nav2 brings the bed to the corridor in front of the door
(task/hospital.py approach_pose) and this controller does the rest, like a driver who looks at the door frame:

1. find the door in the merged /scan where the map says it should be: the points on the door's wall line
   (straight-line fit), the gap between the two jambs (1.1-2.4 m) nearest to the expected door centre;
2. the door axis = the wall normal through the middle of the gap, fixed in the odometry frame (the wheel odometry
   is good to millimetres over a few metres), refreshed while both jambs are still in view;
3. pure pursuit along the axis, foot end first into a room (direction +1) or backing out head end first
   (direction -1, the rear LiDAR sees the jambs), at walking pace or slower, until the bed's centre is 'stop_at' m
   past the door centre it saw (or for a given distance): parking depth comes from the door itself, not from the
   map pose, so the AMCL error (10-20 cm) does not end up in where the bed parks.
Commands go to /cmd_vel_nav, i.e. through Nav2's velocity smoother (comfort limits) and collision monitor (people).

    dp = DoorPass(node)            # node: any rclpy Node (e.g. nav2_simple_commander's BasicNavigator)
    ok, info = dp.run(door_world_xy, direction=+1, stop_at=2.3, speed=0.3)
"""
import math, os, sys, time
import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hospital import world_to_map  # noqa: E402


def _yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def find_door(x, y, expect, gap=(1.1, 2.4)):
    """Door in scan points (base frame). expect = (x, y) of the door centre in the base frame (from the map).
    Returns (cx, cy, nx, ny, width): the middle of the opening and the wall normal (pointing away from the bed), or
    None. Works ahead (expect x > 0) and behind (expect x < 0)."""
    ex, ey = expect
    k = (np.abs(x - ex) < 0.6) & (np.abs(y - ey) < 3.0)
    if k.sum() < 20:
        return None
    px, py = x[k], y[k]
    # wall line x = a*y + b by a robust fit (two rounds, inliers within 8 cm)
    a, b = 0.0, float(np.median(px)); keep = np.ones(len(px), bool)
    for _ in range(3):
        A = np.c_[py[keep], np.ones(keep.sum())]
        a, b = np.linalg.lstsq(A, px[keep], rcond=None)[0]
        keep = np.abs(px - (a * py + b)) < 0.08
        if keep.sum() < 10:
            return None
    wy = np.sort(py[keep])
    gaps = np.diff(wy); i = np.where((gaps > gap[0]) & (gaps < gap[1]))[0]
    if not len(i):
        return None
    mids = (wy[i] + wy[i + 1]) / 2
    j = i[np.argmin(np.abs(mids - ey))]
    cy = (wy[j] + wy[j + 1]) / 2; cx = a * cy + b; width = wy[j + 1] - wy[j]
    n = np.array([1.0, -a]) / math.hypot(1.0, a)              # normal to the wall line
    if np.dot(n, [cx, cy]) < 0:
        n = -n                                                  # pointing from the bed through the door
    return float(cx), float(cy), float(n[0]), float(n[1]), float(width)


class DoorPass:
    def __init__(self, node):
        self.node = node; self.scan = None; self.odom = None; self.odom_t = 0.0
        node.create_subscription(LaserScan, "/scan", lambda m: setattr(self, "scan", m), qos_profile_sensor_data)
        node.create_subscription(Odometry, "/odom", self._on_odom, 20)
        self.pub = node.create_publisher(Twist, "/cmd_vel_nav", 10); self.limit = 0.0
        from nav2_msgs.msg import SpeedLimit                    # walking pace near people (task/people_guard.py)
        node.create_subscription(SpeedLimit, "/speed_limit", lambda m: setattr(self, "limit", m.speed_limit), 10)
        self.tf = Buffer(); self.tfl = TransformListener(self.tf, node, spin_thread=False)
        # the door axis (odom frame) and width of the last pass into a room, reused to back out of it: seen from
        # inside, open door leaves and equipment next to the jambs can shift the detected gap by centimetres
        self.entered = None

    def _spin(self):
        """Handle every waiting callback (odometry 50 Hz, TF, scans), not just one: rclpy.spin_once takes a single
        callback, and one per control step let odometry and TF fall seconds behind."""
        import rclpy
        rclpy.spin_once(self.node, timeout_sec=0.02)
        t = time.time()
        while time.time() - t < 0.03:
            rclpy.spin_once(self.node, timeout_sec=0.0)

    def _on_odom(self, m):
        self.odom = m; self.odom_t = time.time()

    def stale(self, since, age=1.0):
        """No odometry for 'age' s (wall), counted from 'since' (the start of a step: the first callbacks handled
        after a pause are often camera frames and scans, not odometry): this process has stopped receiving (seen
        once, under heavy load: the bed kept turning on a frozen heading). The steps stop rather than drive blind."""
        return time.time() - max(self.odom_t, since) > age

    def _odom_pose(self):
        p = self.odom.pose.pose
        return p.position.x, p.position.y, _yaw(p.orientation)

    def _points(self):
        m = self.scan; r = np.asarray(m.ranges); a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > m.range_min) & (r < 8.0)
        return r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])

    def _expected(self, door_world):
        """Door centre in the base frame, from the map (AMCL) pose."""
        t = self.tf.lookup_transform("map", "base_link", Time())
        mx, my, _ = world_to_map(*door_world)
        q = t.transform.rotation; yaw = _yaw(q); dx, dy = mx - t.transform.translation.x, my - t.transform.translation.y
        return math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy

    def send(self, v, w):
        m = Twist(); m.linear.x = float(v); m.angular.z = float(w); self.pub.publish(m)

    def turn(self, angle, timeout=30.0, on_step=None):
        """Turn on the spot by 'angle' rad (+ = left) on the wheel odometry; returns the angle actually turned.
        on_step(): called every cycle while turning (e.g. task/room_id.py's glance at the door sign)."""
        w0 = time.time()
        while self.odom is None:
            self._spin()
            if time.time() - w0 > 10: return 0.0
        y0 = self._odom_pose()[2]; e = angle
        while time.time() - w0 < timeout:
            self._spin()
            if self.stale(w0, age=3.0):                # this process has stopped receiving odometry: give up
                break
            if time.time() - self.odom_t > 0.3:        # a gap (on_step, load): hold still until the heading is fresh;
                self.send(0.0, 0.0); continue          # ending the turn here left the bed 40 deg off the door
            e = math.remainder(y0 + angle - self._odom_pose()[2], 2 * math.pi)
            if abs(e) < 0.02:
                break
            self.send(0.0, math.copysign(min(0.5, max(0.08, 0.8 * abs(e))), e))
            if on_step:
                on_step()
        t1 = time.time()
        while time.time() - t1 < 0.4:                  # it ends at <= 0.08 rad/s: settled in well under 0.4 s
            self.send(0, 0); self._spin()
        return math.remainder(self._odom_pose()[2] - y0, 2 * math.pi)

    def run(self, door_world, direction=+1, distance=None, speed=0.3, lookahead=0.8, timeout=120.0, debug=False,
            max_offset=0.10, retries=2, stop_at=None):
        """Drive along the door axis (direction +1 forward through a door ahead, -1 backwards through a door behind)
        until the bed's centre is stop_at m past the door centre (on the far side from where it started), or for
        'distance' m. If the bed is still more than max_offset off the axis when its end reaches the door, it backs
        off 1.5 m along the axis and tries again (retries). Returns (ok, info)."""
        for attempt in range(retries + 1):
            ok, info, retry = self._run(door_world, direction, distance, speed, lookahead, timeout, debug, max_offset,
                                        stop_at=stop_at)
            if not retry:
                return ok, info + (f" (attempt {attempt + 1})" if attempt else "")
            self._run(door_world, -direction, 1.5, 0.2, lookahead, 30.0, debug, None, reverse_of_door=True)
        return False, f"still off the door axis after {retries + 1} attempts"

    def _run(self, door_world, direction, distance, speed, lookahead, timeout, debug, max_offset, reverse_of_door=False,
             stop_at=None):
        w0 = time.time()
        while self.scan is None or self.odom is None or not self.tf.can_transform("map", "base_link", Time()):
            self._spin()
            if time.time() - w0 > 10: return False, "no scan / odom / map pose", False
        axis = None; start = None; worst = 0.0; width = None; armed = None; reused = False
        if direction < 0 and not reverse_of_door and self.entered and self.entered[0] == tuple(door_world):
            (px_, py_, ux_, uy_), width = self.entered[1], self.entered[2]
            axis = (px_, py_, -ux_, -uy_); reused = True        # the way in, turned round: from the bed out through the door
        while True:
            self._spin()
            if time.time() - w0 > timeout:
                self.send(0, 0); return False, "timeout", False
            if self.stale(w0):
                self.send(0, 0); return False, "no odometry (stopped)", False
            ox, oy, oyaw = self._odom_pose()
            # (re)detect the door while its jambs are well in view
            ex, ey = self._expected(door_world)
            if (not reverse_of_door and not reused and direction * ex > 1.5) or axis is None:
                d = find_door(*self._points(), (ex, ey))
                if d is not None:
                    cx, cy, nx, ny, width = d
                    c, s = math.cos(oyaw), math.sin(oyaw)                       # base -> odom
                    axis = (ox + c * cx - s * cy, oy + s * cx + c * cy, c * nx - s * ny, s * nx + c * ny)
                elif axis is None:
                    self.send(0, 0); return False, f"door not seen (expected at {ex:.2f}, {ey:.2f} m in the bed frame)", False
                if reverse_of_door:                     # backing off: move away from the door along its axis
                    px_, py_, ux_, uy_ = axis; axis = (px_, py_, -ux_, -uy_)
            px, py, ux, uy = axis
            if start is None:
                # first face the door axis (foot end towards the door going in, head end going out)
                want = math.atan2(uy, ux) + (0 if direction > 0 else math.pi)
                e = math.remainder(want - oyaw, 2 * math.pi)
                if abs(e) > 0.08:                      # 4.6 deg: the rear stop zone reaches 0.8 m past the head end
                    self.send(0.0, math.copysign(min(0.4, max(0.08, 0.8 * abs(e))), e))
                    continue
                start = (ox, oy)
                # the line-up check below is for an end arriving at the door: not armed when the bed starts with its
                # end already there (parked 1.6 m in, backing out: it came in along this axis)
                armed = abs(ex) - 1.07 > 0.25
            along = (ox - px) * ux + (oy - py) * uy; lateral = -(ox - px) * uy + (oy - py) * ux
            worst = max(worst, abs(lateral))
            # progress from the start along the axis (it points from the bed through the door, in or out alike)
            travelled = (ox - start[0]) * ux + (oy - start[1]) * uy
            left = (stop_at - along) if stop_at is not None else (distance - travelled)
            if left <= 0.01:
                break
            # the bed's leading end is about to enter the door: is it lined up?
            limit = None if max_offset is None else max(max_offset, (width - 2 * 0.535) / 2 - 0.06)   # wider doors: more
            if limit is not None and armed and abs(abs(ex) - 1.07) < 0.25 and direction * ex > 0 and abs(lateral) > limit:
                self.send(0, 0)
                if debug: print(f"  door_pass: {lateral * 100:.0f} cm off the axis at the door -> back off, retry", flush=True)
                return False, "off axis", True
            # pure pursuit to a point on the axis 'lookahead' m further through the door
            tx, ty = px + ux * (along + lookahead), py + uy * (along + lookahead)
            c, s = math.cos(oyaw), math.sin(oyaw)
            bx, by = c * (tx - ox) + s * (ty - oy), -s * (tx - ox) + c * (ty - oy)   # target in the base frame
            v = direction * min(speed, self.limit or speed, math.sqrt(2 * 0.25 * max(left, 0)) + 0.04)
            kappa = 2 * by / (bx * bx + by * by)
            w = float(np.clip(v * kappa, -0.4, 0.4))       # w = v * curvature, also backing up (v < 0)
            self.send(v, w)
            if debug and time.time() - getattr(self, "_dbg", 0) > 1.0:
                self._dbg = time.time()
                print(f"  door_pass: travelled {travelled:5.2f} m, {left:5.2f} to go  lateral {lateral * 100:5.1f} cm  "
                      f"v {v:5.2f} w {w:5.2f}  door at {ex:5.2f}, {ey:5.2f} (bed frame)  odom {ox:6.2f} {oy:6.2f}", flush=True)
        t1 = time.time()
        while time.time() - t1 < 1.0:
            self.send(0, 0); self._spin()
        if not reverse_of_door:
            self.entered = (tuple(door_world), axis, width) if direction > 0 else None
        return True, f"door {width:.2f} m wide, largest offset from its axis {worst * 100:.0f} cm", False
