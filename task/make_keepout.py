"""Keep-out mask for Nav2: every room (and the reception corner) is off limits, the corridors are not.

    ./run.sh python task/make_keepout.py      # -> maps/keepout.pgm + maps/keepout.yaml (same grid as maps/hospital)

Nav2 only drives the corridors: rooms are entered and left by task/door_pass.py, and a room with two doors (the
X-ray rooms open onto two corridors) must never be a shortcut for a bed. The mask is read by Nav2's KeepoutFilter
in the global costmap (config/nav2.yaml, launch/navigation.launch.py); AMCL keeps the plain map.
Rooms from cad/hospital.json, grown by 0.15 m so that their walls and door openings are covered too.
"""
import os, sys
import numpy as np
import cv2
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import H, map_to_world  # noqa: E402

GROW = 0.15


def main():
    meta = yaml.safe_load(open(os.path.join(ROOT, "maps", "hospital.yaml")))
    img = cv2.imread(os.path.join(ROOT, "maps", meta["image"]), cv2.IMREAD_GRAYSCALE)
    res, (ox, oy, _) = meta["resolution"], meta["origin"]
    rows, cols = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    mx = ox + (cols + 0.5) * res; my = oy + (img.shape[0] - rows - 0.5) * res
    wx, wy, _ = map_to_world(mx, my)
    keep = np.zeros(img.shape, bool)
    for r in H["rooms"]:
        keep |= (wx > r["min"][0] - GROW) & (wx < r["max"][0] + GROW) & (wy > r["min"][1] - GROW) & (wy < r["max"][1] + GROW)
    mask = np.where(keep, 0, 254).astype(np.uint8)                 # trinary: 0 = occupied (keep out), 254 = free
    cv2.imwrite(os.path.join(ROOT, "maps", "keepout.pgm"), mask)
    out = dict(meta, image="keepout.pgm")
    yaml.safe_dump(out, open(os.path.join(ROOT, "maps", "keepout.yaml"), "w"), sort_keys=False)
    print(f"keep-out mask: {len(H['rooms'])} rooms, {keep.mean() * 100:.0f} % of the grid -> maps/keepout.pgm")


if __name__ == "__main__":
    main()
