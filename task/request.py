"""Ask the mission manager (task/mission.py) for a patient transport.

    ./run.sh python task/request.py 10 MRI          # patient in room 10 to MRI
    ./run.sh python task/request.py --confirm       # staff: patient transfer done
    ./run.sh python task/request.py --abort
"""
import argparse, json, time
import rclpy
from std_msgs.msg import String


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("patient_room", nargs="?"); ap.add_argument("exam", nargs="?")
    ap.add_argument("--confirm", action="store_true"); ap.add_argument("--abort", action="store_true"); a = ap.parse_args()
    rclpy.init(); n = rclpy.create_node("transport_request")
    topic, data = (("/mission/confirm", "ok") if a.confirm else ("/mission/confirm", "abort") if a.abort else
                   ("/mission/request", json.dumps({"patient_room": a.patient_room, "exam": a.exam})))
    pub = n.create_publisher(String, topic, 10); t = time.time()
    while pub.get_subscription_count() == 0 and time.time() - t < 10:
        rclpy.spin_once(n, timeout_sec=0.1)
    pub.publish(String(data=data)); rclpy.spin_once(n, timeout_sec=0.5)
    print(f"{topic}: {data}" + ("" if pub.get_subscription_count() else "  (no mission manager listening)"))


if __name__ == "__main__":
    main()
