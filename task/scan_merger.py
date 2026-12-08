"""Merge the two corner LiDARs into one 360 deg scan around the bed (ROS 2 node).

    /lidar_front/scan + /lidar_rear/scan (sensor_msgs/LaserScan, 270 deg each)  ->  /scan (frame base_scan, 720 x 0.5 deg)

Every return is moved into the bed frame (the mounts are fixed: description/urdf.py LIDARS), returns on the bed itself
(inside the footprint + 3 cm) are dropped, and each 0.5 deg sector keeps its nearest return, seen from base_scan (the
middle of the bed at the LiDARs' height). Published once both scans of the same instant are in (Gazebo stamps the two
LiDARs alike): pairing a scan with the other LiDAR's previous one (0.1 s older) bends the merged scan by up to 3.4 deg
while turning at 0.6 rad/s, which SLAM takes as heading drift.
"""
import os, sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "description"))
from urdf import LIDARS, FOOTPRINT  # noqa: E402

N, RMAX = 720, 25.0
X_IN = max(p[0] for p in FOOTPRINT) + 0.03; Y_IN = max(p[1] for p in FOOTPRINT) + 0.03


class Merger(Node):
    def __init__(self):
        super().__init__("scan_merger")
        self.last = {}
        self.pub = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        for name in LIDARS:
            self.create_subscription(LaserScan, f"/{name}/scan", lambda m, n=name: self.on_scan(n, m), qos_profile_sensor_data)

    def points(self, name, m):
        x0, y0, _, yaw = LIDARS[name]
        r = np.asarray(m.ranges, np.float32)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment + yaw
        ok = np.isfinite(r) & (r >= m.range_min) & (r <= m.range_max)
        x, y = x0 + r[ok] * np.cos(a[ok]), y0 + r[ok] * np.sin(a[ok])
        out = ~((np.abs(x) < X_IN) & (np.abs(y) < Y_IN))
        return x[out], y[out]

    def on_scan(self, name, m):
        self.last[name] = m
        if len(self.last) < 2:
            return
        stamps = {(s.header.stamp.sec, s.header.stamp.nanosec) for s in self.last.values()}
        newest = max(stamps)
        if len(stamps) > 1 and newest[0] + 1e-9 * newest[1] - min(stamps)[0] - 1e-9 * min(stamps)[1] < 0.2:
            return                                  # the other LiDAR's scan of this instant is still on its way
        if newest == getattr(self, "done", None):
            return
        self.done = newest
        xs, ys = zip(*(self.points(n, s) for n, s in self.last.items()))
        x, y = np.concatenate(xs), np.concatenate(ys)
        r = np.hypot(x, y); k = ((np.arctan2(y, x) + np.pi) / (2 * np.pi) * N).astype(int) % N
        ranges = np.full(N, np.inf, np.float32)
        np.minimum.at(ranges, k, r.astype(np.float32))
        out = LaserScan()
        stamps = [s.header.stamp for s in self.last.values()]
        out.header.stamp = max(stamps, key=lambda s: (s.sec, s.nanosec)); out.header.frame_id = "base_scan"
        out.angle_min, out.angle_increment = -np.pi, 2 * np.pi / N; out.angle_max = out.angle_min + (N - 1) * out.angle_increment
        out.time_increment, out.scan_time = 0.0, 0.1
        out.range_min, out.range_max = 0.1, RMAX
        out.ranges = ranges.tolist()
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(Merger())


if __name__ == "__main__":
    main()
