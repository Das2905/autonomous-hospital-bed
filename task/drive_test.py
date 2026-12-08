"""Drive test of the bed in the running simulation (launch/sim.launch.py): sensors, drive, drive limits, odometry.

    ./run.sh python task/drive_test.py

1. every sensor topic publishes (rates over 3 s of sim time);
2. turn on the spot by 180 deg, then 2 m forward at full speed and stop;
3. the drive's limits hold (from /odom: |a| <= A_BRAKE, |v| <= V_MAX; /cmd_vel goes straight to the drive here:
   the comfort limits, 0.35 m/s^2, are kept by Nav2's velocity smoother, which every command of the navigation
   stack passes; the drive itself may brake at 1 m/s^2 for safety stops), the turn stays on the spot (centre
   drift), wheel odometry vs Gazebo's true pose;
4. pictures: the merged 360 deg scan with the bed outline, and the front camera (out/robot_check/).
"""
import math, os, sys, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, Image, Imu
from gz.transport13 import Node as GzNode
from gz.msgs10.pose_v_pb2 import Pose_V

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "description"))
from urdf import V_MAX, A_BRAKE, W_MAX, FOOTPRINT  # noqa: E402
OUT = os.path.join(ROOT, "out", "robot_check"); os.makedirs(OUT, exist_ok=True)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Test(Node):
    def __init__(self):
        super().__init__("drive_test", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.n = {}; self.odom = []; self.last = {}
        for t, typ in (("/scan", LaserScan), ("/lidar_front/scan", LaserScan), ("/lidar_rear/scan", LaserScan),
                       ("/camera/image", Image), ("/camera/depth/image", Image), ("/imu", Imu), ("/odom", Odometry)):
            self.create_subscription(typ, t, lambda m, t=t: self.on(t, m), qos_profile_sensor_data)
        self.truth = []
        self.gz = GzNode(); self.gz.subscribe(Pose_V, "/world/hospital/dynamic_pose/info", self.on_truth)

    def on(self, t, m):
        self.n[t] = self.n.get(t, 0) + 1; self.last[t] = m
        if t == "/odom":
            p = m.pose.pose; v = m.twist.twist
            self.odom.append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, p.position.x, p.position.y,
                              yaw_of(p.orientation), v.linear.x, v.angular.z))

    def on_truth(self, msg):
        for p in msg.pose:
            if p.name == "hospital_bed":
                self.truth.append((time.time(), p.position.x, p.position.y,
                                   math.atan2(2 * (p.orientation.w * p.orientation.z), 1 - 2 * p.orientation.z ** 2)))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, s):
        t0 = self.now(); w0 = time.time()
        while self.now() - t0 < s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.time() - w0 > 30 + 10 * s: raise TimeoutError("sim time does not advance")

    def drive(self, v, w, s):
        t0 = self.now(); w0 = time.time(); m = Twist(); m.linear.x = float(v); m.angular.z = float(w)
        while self.now() - t0 < s:
            self.cmd.publish(m); rclpy.spin_once(self, timeout_sec=0.02)
            if time.time() - w0 > 30 + 10 * s: raise TimeoutError("sim time does not advance")


def main():
    rclpy.init(); T = Test()
    w0 = time.time()
    while T.now() == 0 or "/odom" not in T.n:
        rclpy.spin_once(T, timeout_sec=0.2)
        if time.time() - w0 > 120: print("no /clock or /odom", flush=True); return 2
    T.n = {}; T.spin_for(3.0)
    print("topic rates (Hz, sim time):", {k: round(v / 3.0, 1) for k, v in sorted(T.n.items())})
    missing = [t for t in ("/scan", "/lidar_front/scan", "/lidar_rear/scan", "/camera/image", "/camera/depth/image", "/imu", "/odom") if t not in T.n]
    save_pictures(T, "start")
    print("ground truth messages so far:", len(T.truth), flush=True)
    T.odom = []; T.truth = []; w0 = time.time()
    while not T.truth or not T.odom:
        T.spin_for(0.2)
        if time.time() - w0 > 30: print("no ground truth from gz /world/hospital/dynamic_pose/info", flush=True); return 2
    tr0 = T.truth[-1]; od0 = T.odom[-1]
    T.drive(0.0, W_MAX, math.pi / W_MAX)                # 180 deg: the ramp-down after the command makes up the ramp-up
    T.drive(0.0, 0.0, 2.0)
    tr1 = T.truth[-1]; od1 = T.odom[-1]
    # 2 m: the command time T gives V*T once full speed is reached (V^2/A <= 2 m), else a triangle A*T^2
    T.drive(V_MAX, 0.0, 2.0 / V_MAX if V_MAX ** 2 / A_BRAKE <= 2.0 else math.sqrt(2.0 / A_BRAKE))
    T.drive(0.0, 0.0, 4.0)
    tr2 = T.truth[-1]; od2 = T.odom[-1]
    o = np.array(T.odom); t, v, w = o[:, 0], o[:, 4], o[:, 5]
    k = t > t[0] + 0.5
    a = np.gradient(v, t)[k]
    turn = math.degrees(math.remainder(tr1[3] - tr0[3], 2 * math.pi)); drift = math.hypot(tr1[1] - tr0[1], tr1[2] - tr0[2])
    dist = math.hypot(tr2[1] - tr1[1], tr2[2] - tr1[2])
    od_d = math.hypot(od2[1] - od1[1], od2[2] - od1[2]); tr_d = dist
    print(f"turn on the spot: {turn:.1f} deg, centre drift {drift * 1000:.0f} mm")
    print(f"straight: {dist:.2f} m driven; peak |v| {np.abs(v).max():.2f} m/s (limit {V_MAX}), peak |w| {np.abs(w).max():.2f} rad/s"
          f" (limit {W_MAX}); peak |a| {np.percentile(np.abs(a), 99):.2f} m/s^2 (99th pct, limit {A_BRAKE})")
    print(f"odometry vs Gazebo on the straight: {od_d:.3f} vs {tr_d:.3f} m (error {abs(od_d - tr_d) * 1000:.0f} mm)")
    save_pictures(T, "end")
    ok = (not missing and abs(abs(turn) - 180) < 15 and drift < 0.10 and abs(dist - 2.0) < 0.25
          and abs(od_d - tr_d) < 0.05 * tr_d
          and np.abs(v).max() <= V_MAX + 0.02 and np.percentile(np.abs(a), 99) <= A_BRAKE + 0.05)
    print("DRIVE TEST " + ("PASSED" if ok else f"FAILED (missing topics: {missing})"))
    T.cmd.publish(Twist()); rclpy.shutdown()
    return 0 if ok else 1


def save_pictures(T, tag):
    import cv2
    s = T.last.get("/scan")
    if s is not None:
        r = np.asarray(s.ranges); a = s.angle_min + np.arange(len(r)) * s.angle_increment; ok = np.isfinite(r)
        img = np.full((800, 800, 3), 255, np.uint8); sc = 800 / 16.0                    # 16 m x 16 m around the bed
        P = lambda x, y: (int(400 - y * sc), int(400 - x * sc))                         # noqa: E731  x up, y left
        for x, y in zip(r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])):
            cv2.circle(img, P(x, y), 2, (200, 60, 0), -1)
        fp = np.array([P(*p) for p in FOOTPRINT], np.int32); cv2.polylines(img, [fp], True, (0, 0, 0), 2)
        cv2.arrowedLine(img, P(0, 0), P(0.9, 0), (0, 0, 200), 2)
        cv2.putText(img, f"/scan 360 deg ({tag}), 16 m x 16 m, arrow = foot end", (10, 25), 0, 0.6, (0, 0, 0), 1)
        cv2.imwrite(os.path.join(OUT, f"scan_{tag}.png"), img)
    im = T.last.get("/camera/image")
    if im is not None:
        a = np.frombuffer(im.data, np.uint8).reshape(im.height, im.width, 3)
        cv2.imwrite(os.path.join(OUT, f"camera_{tag}.jpg"), cv2.cvtColor(a, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    code = main(); sys.stdout.flush()
    os._exit(code)          # skip the interpreter teardown: FastDDS can hang in its destructors
