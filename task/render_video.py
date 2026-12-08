"""Render a recorded demo run (task/recorder.py + task/demo.py) to a 1920 x 1080 MP4.

    ./run.sh python task/render_video.py [recording folder, default: newest in out/recording] [--preview]

Layout: chase camera (frames rendered during the run) | the bed's foot-end camera with the YOLO person boxes | a
map of the floor (rooms by type, the bed, its trail and Nav2 plan, the people) | mission steps and events | speed
(true, commanded, the people guard's limit, collision monitor stops) | closest person.
Variable speed: 2x around the moments that matter (sign checks, doors, transfers, people within 3 m, safety stops),
8x on the long corridor drives; the speed is shown. --preview renders 12 frames to out/video_preview/.
Writes out/hospital_bed.mp4.
"""
import glob, json, math, os, sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from hospital import H  # noqa: E402
from people import actor_pose  # noqa: E402
from truth import outline_gap, HX, HY, PERSON_R  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
PREVIEW = "--preview" in sys.argv
REC_ROOT = os.path.join(ROOT, "out", "recording")
REC = os.path.abspath(args[0]) if args else os.path.join(REC_ROOT, open(os.path.join(REC_ROOT, "latest.txt")).read().strip())
W, HGT, FPS = 1920, 1080, 30
SLOW, FAST = 3.0, 10.0

# ------------------------------------------------------------------ style (same palette as the drone and arm videos)
FD = "/System/Library/Fonts/"


def font(name, size, idx=0):
    try:
        return ImageFont.truetype(FD + name, size, index=idx)
    except OSError:
        return ImageFont.load_default(size)


F_TITLE = font("Avenir Next.ttc", 28, 2); F_H = font("Avenir Next.ttc", 19, 2); F_S = font("Avenir Next.ttc", 16, 0)
F_XS = font("Avenir Next.ttc", 14, 0); F_NUM = font("Menlo.ttc", 16); F_NUMB = font("Menlo.ttc", 26, 1)
F_BIG = font("Avenir Next.ttc", 54, 2); F_MID = font("Avenir Next.ttc", 26, 0); F_BADGE = font("Avenir Next.ttc", 22, 2)
BG = (16, 20, 26); PANEL = (24, 29, 37); EDGE = (52, 60, 72); TXT = (226, 232, 240); DIM = (140, 152, 168)
ACC = (56, 189, 248); OK = (74, 222, 128); WARN = (251, 191, 36); BAD = (248, 113, 113); ORG = (251, 146, 60)
ROOMS = {r["id"]: r for r in H["rooms"]}
RCOL = {r["id"]: tuple(int(255 * c) for c in r["colour"]) for r in H["rooms"]}

# ------------------------------------------------------------------ recording
L = [json.loads(l) for l in open(os.path.join(REC, "signals.jsonl")) if l.strip()]
ACTORS = json.load(open(os.path.join(REC, "actors.json"))) if os.path.exists(os.path.join(REC, "actors.json")) else {}
ACTORS = {k: v for k, v in ACTORS.items() if k != "warmup"}
ST = [x for x in L if x["k"] == "status"]
POSE = [x for x in L if x["k"] == "pose"]
PT = np.array([x["t"] for x in POSE]); PP = np.array([x["p"] for x in POSE])
t_start = next(x["t"] for x in ST if x["state"] == "accepted") - 2.0
t_end = next((x["t"] for x in ST if x["state"] in ("done", "failed")), ST[-1]["t"]) + 4.0
MISSION = next(x for x in ST if x["state"] == "accepted")


def frames(kind):
    fs = sorted(glob.glob(os.path.join(REC, kind, "*.jpg")))
    return np.array([int(os.path.basename(f)[:-4]) / 1000 for f in fs]), fs


CH_T, CH_F = frames("chase"); FR_T, FR_F = frames("front")
sel = (CH_T >= t_start) & (CH_T <= t_end); CH_T, CH_F = CH_T[sel], [f for f, s in zip(CH_F, sel) if s]

# true speed (pose differences over 0.6 s), commanded speed, speed limit, collision monitor
V = np.zeros(len(PT))
for i in range(len(PT)):
    a, b = max(i - 3, 0), min(i + 3, len(PT) - 1)
    V[i] = np.hypot(*(PP[b, :2] - PP[a, :2])) / max(PT[b] - PT[a], 1e-6)
CMD = [x for x in L if x["k"] == "cmd"]; CT = np.array([x["t"] for x in CMD]); CV = np.array([abs(x["v"]) for x in CMD])
LIM = [x for x in L if x["k"] == "limit"]; LT = np.array([x["t"] for x in LIM]); LV = np.array([x["v"] for x in LIM])
CM = [x for x in L if x["k"] == "cm"]
PLAN = [x for x in L if x["k"] == "plan"]; TRK = [x for x in L if x["k"] == "tracks"]; DET = [x for x in L if x["k"] == "det"]
DT = np.array([x["t"] for x in DET])
STOP = np.zeros(len(PT), bool)                                   # collision monitor stopping / slowing the bed
for k, c in enumerate(CM):
    t1 = CM[k + 1]["t"] if k + 1 < len(CM) else PT[-1] + 1
    if c["action"] in (1, 2, 3):
        STOP[(PT >= c["t"]) & (PT < t1)] = True

# closest person (true gap between the bed outline and a person's circle)
GAP = np.full(len(PT), 9.9)
for a in ACTORS.values():
    w = [tuple(p) for p in a["wps"]]
    for i, (t, p) in enumerate(zip(PT, PP)):
        px, py, _ = actor_pose(w, t)
        if abs(px - p[0]) < 6 and abs(py - p[1]) < 6:
            GAP[i] = min(GAP[i], outline_gap(*p, px, py) - PERSON_R)

# moments that matter -> slow
EVENT_STATES = ("checking", "refused", "entering", "transfer", "leaving", "hold", "done", "accepted")
EV_T = np.array([x["t"] for x in ST if x["state"] in EVENT_STATES])


def slow_at(t):
    if len(EV_T) and np.min(np.abs(EV_T - t)) < 4.0:
        return True
    i = int(np.clip(np.searchsorted(PT, t), 0, len(PT) - 1))
    if GAP[i] < 3.0 or STOP[i]:
        return True
    s = status_at(t)
    return s["state"] in ("checking", "entering", "leaving", "transfer", "refused", "hold")


def status_at(t):
    k = int(np.searchsorted([x["t"] for x in ST], t, side="right") - 1)
    return ST[k] if k >= 0 else dict(state="", step="", info="", patient_on_board=False)


def at(T, X, t, default=None):
    k = int(np.searchsorted(T, t, side="right") - 1)
    return X[k] if k >= 0 else default


# ------------------------------------------------------------------ drawing
def panel(d, x0, y0, x1, y1, title=None):
    d.rounded_rectangle([x0, y0, x1, y1], 10, fill=PANEL, outline=EDGE)
    if title:
        d.text((x0 + 14, y0 + 9), title, font=F_H, fill=TXT)


def fit(path, w, h):
    img = cv2.imread(path)[:, :, ::-1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def badge(d, x, y, text, f=F_BADGE, col=TXT):
    bw = d.textlength(text, font=f) + 28; bh = f.size + 16
    d.rounded_rectangle([x, y, x + bw, y + bh], 8, fill=(16, 20, 26))
    d.text((x + 14, y + bh / 2), text, font=f, fill=col, anchor="lm")
    return y + bh + 8


def chart(d, x0, y0, x1, y1, t, series, ymax, limits=(), shade=None, ylabel="", window=40.0, step=None, steps=()):
    """Strip chart of the last `window` s: series [(T, Y, colour)], steps [(T, Y, colour)] drawn as steps."""
    d.rectangle([x0, y0, x1, y1], fill=(19, 23, 30), outline=EDGE)
    X = lambda tt: x0 + (tt - (t - window)) / window * (x1 - x0)            # noqa: E731
    Y = lambda v: y1 - np.clip(v / ymax, 0, 1) * (y1 - y0)                 # noqa: E731
    if shade is not None:
        TT, M = shade; k = (TT > t - window) & (TT <= t)
        edges = np.flatnonzero(np.diff(np.r_[0, M[k].astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            d.rectangle([X(TT[k][a]), y0 + 1, X(TT[k][b - 1]), y1 - 1], fill=(58, 34, 34))
    for v in np.arange(0, ymax + 1e-9, step or ymax / 4):
        d.line([x0, Y(v), x1, Y(v)], fill=(34, 40, 50))
        d.text((x0 - 6, Y(v)), f"{v:g}", font=F_XS, fill=DIM, anchor="rm")
    for v, col, lab in limits:
        yy = Y(v)
        for xx in range(int(x0), int(x1), 12):
            d.line([xx, yy, min(xx + 6, x1), yy], fill=col, width=2)
        d.text((x1 - 6, yy - 3), lab, font=F_XS, fill=col, anchor="rb")
    for TT, YY, col in steps:
        k = np.flatnonzero((TT > t - window) & (TT <= t)); pts = []
        k0 = int(np.searchsorted(TT, t - window) - 1)
        v = YY[k0] if k0 >= 0 else None
        x_prev = x0
        for j in k:
            if v is not None and v > 0:
                pts.append([(x_prev, Y(v)), (X(TT[j]), Y(v))])
            v = YY[j]; x_prev = X(TT[j])
        if v is not None and v > 0:
            pts.append([(x_prev, Y(v)), (x1, Y(v))])
        for p in pts:
            for xx in range(int(p[0][0]), int(p[1][0]), 10):
                d.line([xx, p[0][1], min(xx + 5, p[1][0]), p[0][1]], fill=col, width=2)
    for TT, YY, col in series:
        k = (TT > t - window) & (TT <= t)
        if k.sum() > 1:
            d.line(list(zip(X(TT[k]), Y(YY[k]))), fill=col, width=2)
    d.text((x0 + 6, y0 + 4), ylabel, font=F_XS, fill=DIM)


# floor plan
MX0, MX1, MY0, MY1 = -1.0, 68.0, -29.0, 29.0
MAP_W, MAP_H = 620, 302                                    # the legend goes below
MS = min(MAP_W / (MX1 - MX0), MAP_H / (MY1 - MY0))


def base_map():
    img = Image.new("RGB", (MAP_W, MAP_H), (19, 23, 30)); d = ImageDraw.Draw(img)
    for r in H["rooms"]:
        c = RCOL[r["id"]]; f = tuple(int(0.35 * v + 0.65 * 30) for v in c)
        d.rectangle([*mp(r["min"][0], r["max"][1]), *mp(r["max"][0], r["min"][1])], fill=f)
        if r["type"] not in ("ANNEX",):
            d.text(mp((r["min"][0] + r["max"][0]) / 2, (r["min"][1] + r["max"][1]) / 2), r["id"], font=F_XS,
                   fill=tuple(min(255, int(v * 0.6 + 100)) for v in c), anchor="mm")
    for w in H["walls"]:
        d.rectangle([*mp(w["min"][0], w["max"][1]), *mp(w["max"][0], w["min"][1])], fill=(150, 158, 170))
    return img


def mp(x, y):
    ox = (MAP_W - (MX1 - MX0) * MS) / 2
    return ox + (x - MX0) * MS, (MY1 - y) * MS


BASE = base_map()


def draw_map(t, s):
    img = BASE.copy(); d = ImageDraw.Draw(img)
    for room, col in ((s.get("patient_room"), OK), (s.get("exam_room"), ACC), (H["bed_store"], DIM)):
        if room in ROOMS:
            r = ROOMS[room]
            d.rectangle([*mp(r["min"][0], r["max"][1]), *mp(r["max"][0], r["min"][1])], outline=col, width=2)
    k = int(np.searchsorted([x["t"] for x in PLAN], t, side="right") - 1)
    if k >= 0 and t - PLAN[k]["t"] < 6 and s.get("state") == "driving":
        pts = [mp(*p) for p in PLAN[k]["xy"]]
        if len(pts) > 1:
            d.line(pts, fill=(56, 189, 248), width=2)
    j = int(np.searchsorted(PT, t, side="right"))
    trail = [mp(*p[:2]) for p in PP[max(0, j - 3000):j:5]]
    if len(trail) > 1:
        d.line(trail, fill=(250, 250, 250), width=1)
    for a in ACTORS.values():
        px, py, _ = actor_pose([tuple(p) for p in a["wps"]], t)
        x, y = mp(px, py); d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=ORG)
    k = int(np.searchsorted([x["t"] for x in TRK], t, side="right") - 1)
    if k >= 0 and t - TRK[k]["t"] < 1.0:
        for px, py in TRK[k]["xy"]:
            x, y = mp(px, py); r = 0.75 * MS + 3
            d.ellipse([x - r, y - r, x + r, y + r], outline=BAD, width=2)
    if j > 0:
        x, y, yaw = PP[j - 1]; c, sn = math.cos(yaw), math.sin(yaw)
        corners = [mp(x + c * u - sn * v, y + sn * u + c * v) for u, v in ((HX, HY), (HX, -HY), (-HX, -HY), (-HX, HY))]
        d.polygon(corners, fill=OK if s.get("patient_on_board") else TXT, outline=BG)
        fx, fy = mp(x + c * (HX + 0.6), y + sn * (HX + 0.6)); cx, cy = mp(x, y)
        d.line([cx, cy, fx, fy], fill=BG, width=2)
    return img



def mission_panel(d, x0, y0, x1, y1, t, s):
    panel(d, x0, y0, x1, y1, "Mission")
    pr, er = MISSION.get("patient_room"), MISSION.get("exam_room")
    chips = [(H["bed_store"], "bed store"), (pr, f"room {pr} · pick up"), (er, f"room {er} · {ROOMS[er]['type']}"),
             (H["bed_store"], "bed store")]
    entered = [x for x in ST if x["state"] == "entering" and x["t"] <= t]
    done = len(entered) + 1 if s.get("state") not in ("done",) else 4
    xx = x0 + 16; yy = y0 + 44
    for i, (_, lab) in enumerate(chips):
        cur = i == done and s.get("state") not in ("done", "failed")
        col = OK if i < done else ACC if cur else (36, 43, 54)
        w_ = d.textlength(lab, font=F_S) + 20
        d.rounded_rectangle([xx, yy, xx + w_, yy + 28], 7, fill=col)
        d.text((xx + w_ / 2, yy + 14), lab, font=F_S, fill=BG if i <= done else DIM, anchor="mm")
        xx += w_ + 4
        if i < len(chips) - 1:
            d.text((xx + 4, yy + 14), "→", font=F_NUM, fill=DIM, anchor="lm"); xx += 22
    on = s.get("patient_on_board")
    d.text((x0 + 16, yy + 44), "patient on board" if on else "no patient on board", font=F_S, fill=OK if on else DIM)
    d.text((x1 - 16, yy + 44), f"mission time {max(t - MISSION['t'], 0):5.0f} s", font=F_NUM, fill=DIM, anchor="ra")
    ev = [x for x in ST if x["t"] <= t and x["state"] not in ("idle",)][-5:]
    for i, e in enumerate(ev):
        col = BAD if e["state"] in ("refused", "hold", "failed") else OK if (e["state"] in ("done",) or "verified" in e.get("info", "")) else TXT
        line = f"{e['t'] - MISSION['t']:5.0f} s  {e['state']:<9} {e['step']}"
        if e.get("info") and e["state"] in ("checking", "refused"):
            line += "  · " + e["info"].split(";")[0].replace(f"sign of {e['step'].split()[-1]}: ", "")
        while d.textlength(line, font=F_NUM) > x1 - x0 - 32:
            line = line[:-2]
        d.text((x0 + 16, yy + 76 + 26 * i), line, font=F_NUM, fill=col)


def compose(t, f_chase, play):
    canvas = Image.new("RGB", (W, HGT), BG); d = ImageDraw.Draw(canvas)
    s = status_at(t)
    d.text((22, 14), "Autonomous hospital bed · patient transport", font=F_TITLE, fill=TXT)
    d.text((W - 22, 20), f"ROS 2 Jazzy · Nav2 · Gazebo Harmonic · AprilTag · YOLO      {play:g}× speed", font=F_S, fill=DIM, anchor="ra")
    canvas.paste(Image.fromarray(fit(f_chase, 1280, 720)), (0, 60))
    y = badge(d, 16, 76, f"{s.get('state', '')}  ·  {s.get('step', '')}" if s.get("state") else "starting")
    if s.get("state") in ("checking", "refused") and s.get("info"):
        y = badge(d, 16, y, s["info"].split(";")[0], F_S, OK if "verified" in s["info"] else BAD)
    i = int(np.clip(np.searchsorted(PT, t), 0, len(PT) - 1))
    lim = at(LT, LV, t, 0.0)
    if STOP[i]:
        y = badge(d, 16, y, "collision monitor: stopping for an obstacle / person", F_S, BAD)
    elif lim:
        y = badge(d, 16, y, f"person ahead: speed limited to {lim:.1f} m/s", F_S, WARN)
    # foot-end camera with the YOLO boxes
    j = int(np.clip(np.searchsorted(FR_T, t, side="right") - 1, 0, len(FR_F) - 1))
    img = Image.fromarray(fit(FR_F[j], 640, 360)); dd = ImageDraw.Draw(img)
    k = int(np.searchsorted(DT, t, side="right") - 1)
    if k >= 0 and t - DT[k] < 0.6:
        sc = 640 / DET[k]["w"]
        for b in DET[k]["boxes"]:
            dd.rectangle([b[0] * sc, b[1] * sc, b[2] * sc, b[3] * sc], outline=ORG, width=3)
            dd.text((b[0] * sc + 4, max(b[1] * sc - 20, 2)), f"person {b[4]:.2f}" + (f" · {b[5]:.1f} m" if b[5] is not None else ""),
                    font=F_XS, fill=ORG)
    canvas.paste(img, (1280, 60))
    tag = "foot-end camera · YOLO persons + depth · AprilTag room signs"
    d.rounded_rectangle([1290, 70, 1290 + d.textlength(tag, font=F_XS) + 20, 96], 6, fill=(16, 20, 26))
    d.text((1300, 83), tag, font=F_XS, fill=TXT, anchor="lm")
    # map
    panel(d, 1280, 426, W - 10, 776)
    canvas.paste(draw_map(t, s), (1290, 436))
    d.text((1300, 444), "floor plan", font=F_XS, fill=DIM)
    d.text((W - 24, 768), "bed (green: patient on board) · Nav2 plan · people (orange) · tracked by the bed (red)",
           font=F_XS, fill=DIM, anchor="rb")
    # bottom strip
    yb0, yb1 = 784, HGT - 12
    mission_panel(d, 10, yb0, 760, yb1, t, s)
    panel(d, 770, yb0, 1340, yb1, "Speed")
    chart(d, 815, yb0 + 44, 1322, yb1 - 30, t, [(PT, V, TXT), (CT, CV, ACC)], 1.0, steps=[(LT, LV, WARN)],
          shade=(PT, STOP), ylabel="m/s", step=0.25)
    d.text((815, yb1 - 24), "white true · blue commanded · yellow people limit · red collision monitor", font=F_XS, fill=DIM)
    panel(d, 1350, yb0, W - 10, yb1, "Closest person (true gap to the bed's outline)")
    chart(d, 1395, yb0 + 44, W - 28, yb1 - 30, t, [(PT, np.minimum(GAP, 5.0), ORG)], 5.0, limits=[(1.0, BAD, "1 m")],
          ylabel="m", step=1.0)
    g = GAP[i]
    d.text((W - 28, yb0 + 12), f"{g:4.1f} m" if g < 9 else "–", font=F_NUM, fill=ORG, anchor="ra")
    return canvas


def card(lines, sub=None):
    canvas = Image.new("RGB", (W, HGT), BG); d = ImageDraw.Draw(canvas); y = 330
    for text, f, col in lines:
        d.text((W / 2, y), text, font=f, fill=col, anchor="mm"); y += f.size * 1.6
    if sub:
        d.text((W / 2, HGT - 90), sub, font=F_S, fill=DIM, anchor="mm")
    return canvas


def outro_lines():
    end = next((x for x in ST if x["state"] in ("done", "failed")), None)
    refused = [x for x in ST if x["state"] == "refused"]
    lines = [("Result", F_BIG, TXT)]
    if end:
        lines.append((f"this run: {'mission completed' if end['state'] == 'done' else 'mission stopped'} in "
                      f"{end['t'] - MISSION['t']:.0f} s · wrong door refused {len(refused)}× · closest to a person while moving "
                      f"{np.min(np.where(V > 0.05, GAP, 9.9)):.2f} m", F_MID, OK if end["state"] == "done" else BAD))
    ev = sorted(f for f in glob.glob(os.path.join(ROOT, "out", "eval", "*.json")) if not f.endswith("_truth.json"))
    if ev:
        R = json.load(open(ev[-1]))["results"]
        lines.append((f"evaluation, {len(R)} random missions with people walking: {sum(r['ok'] for r in R)}/{len(R)} completed · "
                      f"{sum(r['wrong_rooms'] + r['wrong_accepts'] for r in R)} wrong rooms · "
                      f"{sum(r['refused_wrong'] for r in R)} wrong doors refused", F_MID, TXT))
        inc = [c for r in R for c in r["incidents"]]; by_bed = sum(1 for c in inc if c.get("closed_by") == "bed")
        lines.append((f"people within 0.3 m of the moving bed {len(inc)}× ({len(inc) - by_bed} walked into it) · parking error ≤ "
                      f"{max(r['park_err_max'] or 0 for r in R) * 100:.0f} cm · walls ≥ {min(r['wall_min'] for r in R) * 100:.0f} cm",
                      F_MID, TXT))
    return lines


def timeline():
    """Chase frames to show, with the playback speed: 3x around events, 10x otherwise (each frame held for the sim
    time until the next one: the camera renders at 10-15 Hz)."""
    out = []; acc = 0.0
    for i, t in enumerate(CH_T):
        sp = SLOW if slow_at(t) else FAST
        dt = min(max(CH_T[i + 1] - t, 0.0), 0.5) if i + 1 < len(CH_T) else 0.1   # sim time until the next frame
        acc += dt / sp * FPS                           # video frames this chase frame is worth
        while acc >= 1.0:
            out.append((i, sp)); acc -= 1.0
    return out


def main():
    out = os.path.join(ROOT, "out", "hospital_bed.mp4")
    tl = timeline()
    if PREVIEW:
        os.makedirs(os.path.join(ROOT, "out", "video_preview"), exist_ok=True)
        for n, k in enumerate(np.linspace(0, len(tl) - 1, 12).astype(int)):
            i, sp = tl[k]
            compose(CH_T[i], CH_F[i], sp).save(os.path.join(ROOT, "out", "video_preview", f"frame_{n:02d}.jpg"), quality=88)
        print(f"12 preview frames in out/video_preview ({len(tl) / FPS:.0f} s of run, {CH_T[-1] - CH_T[0]:.0f} s sim)")
        return
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, HGT))
    intro = card([("Autonomous hospital bed", F_BIG, TXT),
                  ("patient transport: bed store  ›  patient's room  ›  MRI / CT / X-ray  ›  bed store", F_MID, DIM),
                  ("ROS 2 Jazzy · Nav2 on a LiDAR map (AMCL) · AprilTag + colour room signs · YOLO + depth people", F_MID, DIM),
                  ("never enters a room whose sign it has not read · slows and stops for people · 2.2 m bed, 1.4 m doors",
                   F_S, ACC)], sub="simulation recording (Gazebo Harmonic), 3× around events, 10× on the corridor drives")
    for _ in range(int(4 * FPS)):
        vw.write(np.asarray(intro)[:, :, ::-1])
    last = None
    for n, (i, sp) in enumerate(tl):
        if last is None or last[0] != i:
            last = (i, np.asarray(compose(CH_T[i], CH_F[i], sp))[:, :, ::-1])
        vw.write(last[1])
        if n % 300 == 0:
            print(f"frame {n}/{len(tl)}", flush=True)
    outro = card(outro_lines(), sub="ROS 2 Jazzy · Nav2 · Gazebo Harmonic · simulation")
    for _ in range(int(7 * FPS)):
        vw.write(np.asarray(outro)[:, :, ::-1])
    vw.release()
    print(f"wrote {out}: {(len(tl) + 11 * FPS) / FPS:.0f} s")


if __name__ == "__main__":
    main()
