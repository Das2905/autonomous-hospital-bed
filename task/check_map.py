"""Check the SLAM map (maps/hospital.yaml) against the true hospital geometry (cad/hospital.json).

    ./run.sh python task/check_map.py [maps/hospital.yaml]

Truth: every wall, door leaf, fixture and person box that cuts the LiDAR plane (z = 0.396 m), rasterised like the map.
The map frame is where the bed stood when SLAM started (the bed store A1, as in launch/sim.launch.py), so map -> world
is that pose. For every occupied map cell: the distance to the nearest true surface (mean, 95th percentile, share
within 10 cm). Also the share of the corridor-facing wall faces that the map has (recall). Picture: out/map_check/map_vs_truth.png (truth grey, map hits within 10 cm green, others red).
"""
import math, os, sys
import numpy as np
import cv2
import yaml
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import H, HOME, Y_MAIN, Y_SOUTH, Y_NORTH, X_CROSS  # noqa: E402
Z_LIDAR = 0.396
OUT = os.path.join(ROOT, "out", "map_check")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "maps", "hospital.yaml")
    meta = yaml.safe_load(open(path)); img = cv2.imread(os.path.join(os.path.dirname(path), meta["image"]), cv2.IMREAD_GRAYSCALE)
    res, (ox, oy, _) = meta["resolution"], meta["origin"]
    occ = img < 50                                               # map_saver: 0 = occupied, 254 = free, 205 = unknown
    rows, cols = np.nonzero(occ)
    mx = ox + (cols + 0.5) * res; my = oy + (img.shape[0] - rows - 0.5) * res      # map frame (image row 0 = top)
    c, s = math.cos(HOME[2]), math.sin(HOME[2])
    wx, wy = HOME[0] + c * mx - s * my, HOME[1] + s * mx + c * my                   # -> world
    # truth raster in the world frame
    boxes = [b for b in H["walls"] + H["collide"] if b["min"][2] <= Z_LIDAR <= b["max"][2]]
    x0, y0 = min(b["min"][0] for b in boxes) - 2, min(b["min"][1] for b in boxes) - 2
    x1, y1 = max(b["max"][0] for b in boxes) + 2, max(b["max"][1] for b in boxes) + 2
    W, Hh = int((x1 - x0) / res) + 1, int((y1 - y0) / res) + 1
    truth = np.zeros((Hh, W), bool)
    for b in boxes:
        i0, i1 = int((b["min"][0] - x0) / res), int(math.ceil((b["max"][0] - x0) / res))
        j0, j1 = int((b["min"][1] - y0) / res), int(math.ceil((b["max"][1] - y0) / res))
        truth[j0:max(j1, j0 + 1), i0:max(i1, i0 + 1)] = True
    dist = ndimage.distance_transform_edt(~truth) * res                             # m to the nearest true surface
    I = np.clip(((wx - x0) / res).astype(int), 0, W - 1); J = np.clip(((wy - y0) / res).astype(int), 0, Hh - 1)
    d = dist[J, I]
    # recall: the corridor-facing faces of the true walls (cells next to the free corridor space) with a map hit
    # within 10 cm
    gy, gx = np.mgrid[0:Hh, 0:W]; GX, GY = x0 + (gx + 0.5) * res, y0 + (gy + 0.5) * res
    corridor = (((np.min([np.abs(GY - y) for y in (Y_MAIN, Y_SOUTH, Y_NORTH)], axis=0) < 3.0) & (GX > 0.3) & (GX < 66.5))
                | ((np.abs(GX - X_CROSS) < 3.0) & (np.abs(GY) < 21))) & ~truth
    edge = truth & ndimage.binary_dilation(corridor, iterations=2)
    hit = np.zeros_like(truth); hit[J, I] = True
    seen = ndimage.binary_dilation(hit, iterations=2)
    recall = (edge & seen).sum() / max(edge.sum(), 1)
    print(f"map: {img.shape[1]} x {img.shape[0]} cells at {res} m, {occ.sum()} occupied, "
          f"{(img == 254).sum() * res * res:.0f} m^2 free")
    print(f"occupied cells vs truth: mean {d.mean() * 100:.1f} cm, 95th pct {np.percentile(d, 95) * 100:.1f} cm, "
          f"{(d <= 0.10).mean() * 100:.1f} % within 10 cm")
    print(f"corridor walls in the map (recall): {recall * 100:.1f} %")
    print("error by region (mean / 95th pct, cm):", "  ".join(
        f"x {a}-{a + 15}: {d[(wx >= a) & (wx < a + 15)].mean() * 100:.0f}/{np.percentile(d[(wx >= a) & (wx < a + 15)], 95) * 100:.0f}"
        for a in range(0, 61, 15) if ((wx >= a) & (wx < a + 15)).any()))
    os.makedirs(OUT, exist_ok=True)
    pic = np.full((Hh, W, 3), 255, np.uint8); pic[truth] = (170, 170, 170)
    good = d <= 0.10
    pic[J[good], I[good]] = (40, 160, 40); pic[J[~good], I[~good]] = (30, 30, 220)
    pic = cv2.flip(pic, 0)                                                          # north up
    cv2.putText(pic, "SLAM map vs CAD truth: grey truth, green map within 10 cm, red map off", (20, 40), 0, 1.0, (0, 0, 0), 2)
    cv2.imwrite(os.path.join(OUT, "map_vs_truth.png"), pic)
    ok = d.mean() < 0.06 and (d <= 0.10).mean() > 0.9 and recall > 0.8
    print("MAP CHECK " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
