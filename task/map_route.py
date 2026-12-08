"""Drive the bed through every corridor for SLAM Toolbox, then save the map (run with launch/mapping.launch.py).

    ./run.sh python task/map_route.py [--speed 0.6] [--no-save]

Route (world frame, cad/hospital.json): out of the bed store A1, the annex corridor, the main corridor end to end,
the cross corridor south, the south side corridor end to end, back, the cross corridor north, the north side
corridor end to end, back along the main corridor into A1. Every leg runs on a corridor centre line and each
corridor is driven twice (there and back), so SLAM Toolbox closes loops.

The driver follows the legs on SLAM Toolbox's pose (TF map -> base_link; the map frame is the start pose, see
task/hospital.py): turn on the spot to face the next point, then drive with a look-ahead on the leg, braking within
the comfort deceleration. Wheel odometry alone is not enough: about 1 deg of heading slips away in the turns, 1.4 m
sideways after 60 m. It never reads Gazebo's true pose.
At the end: nav2 map_saver -> maps/hospital.pgm + .yaml, and SLAM Toolbox's pose graph -> maps/hospital_graph.
"""
import argparse, math, os, subprocess, sys, time
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "description"))
from urdf import A_MAX, W_MAX, ALPHA_MAX  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import H, DOORS, HOME, Y_MAIN, Y_SOUTH, Y_NORTH, X_CROSS, world_to_map  # noqa: E402
DOOR = DOORS[H["bed_store"]][0]["centre"]
X_WEST, X_EAST, X_ANNEX = 2.5, 52.5, 64.5
ROUTE = [(DOOR[0], HOME[1] + 1.2), (DOOR[0], Y_MAIN), (X_ANNEX, Y_MAIN), (X_WEST, Y_MAIN), (X_CROSS, Y_MAIN),
         (X_CROSS, Y_SOUTH), (X_WEST, Y_SOUTH), (X_EAST, Y_SOUTH), (X_CROSS, Y_SOUTH), (X_CROSS, -19.5),
         (X_CROSS, Y_NORTH), (X_WEST, Y_NORTH), (X_EAST, Y_NORTH), (X_CROSS, Y_NORTH), (X_CROSS, 24.0),
         (X_CROSS, Y_MAIN), (DOOR[0], Y_MAIN), (DOOR[0], HOME[1] + 1.2), (HOME[0], HOME[1])]


def to_map(p):
    """World point -> map frame (SLAM's map frame is where the bed stood at the start, HOME)."""
    return world_to_map(*p)[:2]


class Driver(Node):
    def __init__(self):
        super().__init__("map_route", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10); self.odom = None
        self.create_subscription(Odometry, "/odom", lambda m: setattr(self, "odom", m), 10)
        self.tf = Buffer(); self.tfl = TransformListener(self.tf, self, spin_thread=False)

    @property
    def pose(self):
        """(x, y, yaw) of base_link in the map frame (SLAM Toolbox), None before the first map -> odom."""
        try:
            t = self.tf.lookup_transform("map", "base_link", Time())
        except Exception:
            return None
        p, q = t.transform.translation, t.transform.rotation
        return (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def send(self, v, w):
        m = Twist(); m.linear.x = float(v); m.angular.z = float(w); self.cmd.publish(m)

    def step(self):
        rclpy.spin_once(self, timeout_sec=0.05)

    def turn_to(self, heading):
        while True:
            self.step(); e = math.remainder(heading - self.pose[2], 2 * math.pi)
            if abs(e) < 0.02: break
            w = min(W_MAX, math.sqrt(2 * 0.8 * ALPHA_MAX * abs(e)), 1.2 * abs(e))   # brake within the comfort limit
            self.send(0.0, math.copysign(max(w, 0.08), e))
        self.halt()

    def halt(self):
        t0 = self.get_clock().now().nanoseconds
        while self.get_clock().now().nanoseconds - t0 < 1.5e9:
            self.send(0.0, 0.0); self.step()

    def leg(self, a, b, speed):
        a, b = np.array(a), np.array(b); u = (b - a) / np.linalg.norm(b - a); L = np.linalg.norm(b - a)
        self.turn_to(math.atan2(u[1], u[0]))
        while True:
            self.step(); p = np.array(self.pose[:2]); s = float(np.dot(p - a, u)); left = L - s
            if left < 0.03: break
            target = a + u * min(L, s + 1.5)                                       # look-ahead on the leg
            e = math.remainder(math.atan2(*(target - p)[::-1]) - self.pose[2], 2 * math.pi)
            v = min(speed, math.sqrt(2 * 0.8 * A_MAX * max(left, 0.0)) + 0.03)     # brake inside the comfort limit
            self.send(v, float(np.clip(1.5 * e, -0.3, 0.3)))
        self.halt()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--speed", type=float, default=0.6)
    ap.add_argument("--no-save", action="store_true"); a = ap.parse_args()
    rclpy.init(); D = Driver(); w0 = time.time()
    while D.pose is None or D.get_clock().now().nanoseconds == 0:
        D.step()
        if time.time() - w0 > 120: print("no map -> base_link (is SLAM Toolbox running?)", flush=True); return 2
    pts = [to_map(p) for p in ROUTE]; cur = D.pose[:2]; t0 = time.time(); s0 = D.get_clock().now().nanoseconds
    length = sum(math.dist(p, q) for p, q in zip([cur] + pts[:-1], pts))
    print(f"mapping route: {len(pts)} legs, {length:.0f} m at {a.speed} m/s", flush=True)
    for i, p in enumerate(pts):
        D.leg(cur, p, a.speed); cur = p
        print(f"  leg {i + 1}/{len(pts)} done -> world {ROUTE[i][0]:.1f}, {ROUTE[i][1]:.1f}   "
              f"(sim {(D.get_clock().now().nanoseconds - s0) * 1e-9:.0f} s, wall {time.time() - t0:.0f} s)", flush=True)
    D.turn_to(0.0)                                                   # park as at the start (map yaw 0)
    if not a.no_save:
        os.makedirs(os.path.join(ROOT, "maps"), exist_ok=True)
        for _ in range(60): D.step()                                 # let SLAM Toolbox take the last scans in
        subprocess.run(["ros2", "run", "nav2_map_server", "map_saver_cli", "-f", os.path.join(ROOT, "maps", "hospital"),
                        "--ros-args", "-p", "use_sim_time:=true", "-p", "save_map_timeout:=20.0"], check=False)
        subprocess.run(["ros2", "service", "call", "/slam_toolbox/serialize_map", "slam_toolbox/srv/SerializePoseGraph",
                        "{filename: '" + os.path.join(ROOT, "maps", "hospital_graph") + "'}"], check=False)
    print("MAPPING ROUTE DONE", flush=True)
    return 0


if __name__ == "__main__":
    code = main(); sys.stdout.flush()
    os._exit(code)          # skip the interpreter teardown (DDS destructors can hang)
