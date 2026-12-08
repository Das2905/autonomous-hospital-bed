"""Hospital CAD -> simulation assets, with every corridor widened to 6 m.

    PORTFOLIO_MECH=<folder with common/> <python with CadQuery> cad/export_hospital.py <Hospital_marked_rooms.step>

The source CAD (Hospital_marked_rooms.step, not in the repository) has a 6.0 m main corridor but a 3.4 m cross
corridor and four 2.6 m side corridors. Here the cross corridor is widened by DX = 2.6 m and each side corridor by
DY = 3.4 m: everything east of the cross corridor moves +DX, everything beyond a side corridor moves +-DY. Rooms,
doors, equipment, tags and people keep their size and their place in the room. The walls are rebuilt from the
CAD's wall solids (openings found by point classification), with a lintel above every door (door height 2.2 m).

Writes (world frame = CAD frame, metres):
  cad/hospital.json                    walls, floor, rooms, doors, tags, handrails, signs, fixture collision boxes
  worlds/models/hospital_fixtures/meshes/<group>__<colour>.stl   equipment, doors, people, reception (world frame)
  cad/robot.json + description/meshes/ the AutonomousBedRobot parts in the robot frame (used by phase 2)
  cad/Hospital_6m_corridors.step       the re-laid-out hospital as STEP (not in the repository, like the source)
"""
import json, os, re, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.expanduser(os.environ.get("PORTFOLIO_MECH", "~/portfolio_mech")))
import cadquery as cq  # noqa: E402
from OCP.STEPCAFControl import STEPCAFControl_Reader  # noqa: E402
from OCP.TDocStd import TDocStd_Document  # noqa: E402
from OCP.TCollection import TCollection_ExtendedString  # noqa: E402
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorType, XCAFDoc_ColorTool  # noqa: E402
from OCP.TDF import TDF_LabelSequence, TDF_Label  # noqa: E402
from OCP.TDataStd import TDataStd_Name  # noqa: E402
from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB  # noqa: E402
from OCP.TopAbs import TopAbs_SOLID, TopAbs_FACE, TopAbs_IN, TopAbs_ON  # noqa: E402
from OCP.TopExp import TopExp_Explorer  # noqa: E402
from OCP.TopLoc import TopLoc_Location  # noqa: E402
from OCP.BRepClass3d import BRepClass3d_SolidClassifier  # noqa: E402
from OCP.gp import gp_Pnt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STEP = sys.argv[1]
MESH = os.path.join(ROOT, "worlds", "models", "hospital_fixtures", "meshes")
RMESH = os.path.join(ROOT, "description", "meshes")

DX, DY = 2600.0, 3400.0              # mm: cross corridor 3.4 -> 6.0 m, side corridors 2.6 -> 6.0 m
XS, YS = 26150.0, 14000.0            # the cross corridor's centre line; the side corridors' centre lines at +-YS
X_CROSS_OLD = (24350.0, 27950.0)     # cross corridor wall centre lines in the source CAD
DOOR_H, WALL_H = 2200.0, 3000.0

# room colour code (sRGB). From the CAD: MRI, CT, X-ray, ultrasound, patient, control. New: reception, store, annex.
COLOURS = {"MRI": (0.08, 0.32, 0.76), "CT": (0.02, 0.52, 0.52), "X-RAY": (0.65, 0.21, 0.23),
           "ULTRASOUND": (0.72, 0.40, 0.06), "PATIENT": (0.13, 0.53, 0.27), "CONTROL": (0.46, 0.28, 0.66),
           "RECEPTION": (0.96, 0.74, 0.10), "BED STORE": (0.42, 0.44, 0.47), "ANNEX": (0.72, 0.74, 0.76)}


def sx(x):
    return x + DX if x > XS else x


def sy(y):
    return y - DY if y < -YS else (y + DY if y > YS else y)


Y_SIDE_OLD = ((-15400.0, -12600.0), (12600.0, 15400.0))    # side corridor wall centre lines in the source CAD
WALL_X_OLD = (0.0, 9675.0, 12175.0, 24350.0, 27950.0, 40125.0, 42625.0, 52300.0, 58300.0, 64300.0)   # wall centre
WALL_Y_OLD = (-24650.0, -15400.0, -12600.0, -10000.0, -3600.0, 2600.0, 10000.0, 12600.0, 15400.0, 24650.0)  # lines


def map_pt(x, y):
    """New position (mm) of a point (a part's footprint centre, a door centre): inside a widened corridor it stays on
    the corridor's centre line, elsewhere it moves with its block."""
    nx = x + DX / 2 if X_CROSS_OLD[0] < x < X_CROSS_OLD[1] else sx(x)
    for a, b in Y_SIDE_OLD:
        if a < y < b:
            return nx, y + np.sign(a) * DY / 2
    return nx, sy(y)


def delta(cx, cy):
    """Displacement (mm) of a part whose footprint centre is (cx, cy) in the source CAD."""
    nx, ny = map_pt(cx, cy)
    return np.array([nx - cx, ny - cy, 0.0])


# ------------------------------------------------------------------------------------------------ read the STEP
def read_leaves(path):
    r = STEPCAFControl_Reader(); r.SetNameMode(True); r.SetColorMode(True); r.ReadFile(path)
    doc = TDocStd_Document(TCollection_ExtendedString("doc")); r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()); ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    def name(l):
        a = TDataStd_Name()
        return a.Get().ToExtString() if l.FindAttribute(TDataStd_Name.GetID_s(), a) else "?"

    def col_label(l):
        c = Quantity_Color()
        for t in (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen):
            if XCAFDoc_ColorTool.GetColor_s(l, t, c):
                return tuple(round(v, 3) for v in c.Values(Quantity_TOC_sRGB))
        return None

    def col_shape(s):
        c = Quantity_Color()
        for t in (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen):
            if ct.GetColor(s, t, c):
                return tuple(round(v, 3) for v in c.Values(Quantity_TOC_sRGB))
        return None

    out = []

    def walk(label, loc, path, inst_col):
        n = name(label); col = col_label(label) or inst_col
        if st.IsAssembly_s(label):
            comps = TDF_LabelSequence(); st.GetComponents_s(label, comps)
            for i in range(1, comps.Length() + 1):
                c = comps.Value(i); ref = TDF_Label(); st.GetReferredShape_s(c, ref)
                walk(ref, loc * st.GetLocation_s(c), path + [n], col_label(c) or col)
            return
        raw = st.GetShape_s(label)
        if col is None:
            e = TopExp_Explorer(raw, TopAbs_FACE)
            col = (col_shape(e.Current()) if e.More() else None) or col_shape(raw)
        e = TopExp_Explorer(raw.Moved(loc), TopAbs_SOLID); k = 0
        while e.More():
            out.append(dict(name=n if k == 0 else f"{n}#{k}", path=path, colour=col or (0.7, 0.7, 0.7),
                            shape=cq.Shape.cast(e.Current())))
            k += 1; e.Next()

    free = TDF_LabelSequence(); st.GetFreeShapes(free)
    for i in range(1, free.Length() + 1):
        walk(free.Value(i), TopLoc_Location(), [], None)
    return out


def bbox(s):
    b = s.BoundingBox()
    return np.array([b.xmin, b.ymin, b.zmin]), np.array([b.xmax, b.ymax, b.zmax])


# ------------------------------------------------------------------------------------------------ walls
def inside(shape, x, y, z):
    c = BRepClass3d_SolidClassifier(shape.wrapped, gp_Pnt(x, y, z), 1e-3)
    return c.State() in (TopAbs_IN, TopAbs_ON)


def wall_boxes(leaves):
    """Wall solids -> straight walls in the NEW layout (mm).

    Solids on one line that touch or are less than 2.3 m apart form one wall (a wall in the CAD is often three
    blocks: wall, wall, lintel); its openings are found at 1 m height by point classification (doors <= 2 m, the
    corridor crossings >= 2.8 m stay separate walls). Mapping: the wall's ends move with their blocks (sx, sy), every
    opening keeps its width and moves with its centre (map_pt), so exits stay centred on a widened corridor.
    Every opening gets a lintel from DOOR_H to the wall top. Returns walls [(min, max, kind)], openings [dict]."""
    sol = []
    for L in leaves:
        if not re.match(r"(WH|WV|Perim_[NSWE])", L["name"]):
            continue
        a, b = bbox(L["shape"])
        if (b - a)[2] < 200:                              # the annex floor slab (Perim_E#3)
            continue
        ax = 0 if (b - a)[0] > (b - a)[1] else 1
        sol.append(dict(shape=L["shape"], a=a, b=b, ax=ax, mid=(a[1 - ax] + b[1 - ax]) / 2,
                        box=len(L["shape"].Faces()) == 6))
    clusters = []
    for s in sorted(sol, key=lambda s: (s["ax"], round(s["mid"] / 10), s["a"][s["ax"]])):
        c = clusters[-1] if clusters else None
        if c and c["ax"] == s["ax"] and abs(c["mid"] - s["mid"]) < 60 and s["a"][s["ax"]] <= c["hi"] + 2300:
            c["sol"].append(s); c["hi"] = max(c["hi"], s["b"][s["ax"]])
        else:
            clusters.append(dict(ax=s["ax"], mid=s["mid"], lo=s["a"][s["ax"]], hi=s["b"][s["ax"]], sol=[s]))
    walls, openings = [], []
    for c in clusters:
        ax, o = c["ax"], 1 - c["ax"]
        full = [s for s in c["sol"] if s["a"][2] < 1000 < s["b"][2]]
        if not full:
            continue
        t0 = min(s["a"][o] for s in c["sol"]); t1 = max(s["b"][o] for s in c["sol"])
        z0 = min(s["a"][2] for s in full); z1 = max(s["b"][2] for s in c["sol"])

        def occupied(v):
            p = [0.0, 0.0]; p[ax] = v; p[o] = c["mid"]
            for s in full:
                if s["a"][ax] - 1 <= v <= s["b"][ax] + 1:
                    if s["box"] or inside(s["shape"], p[0], p[1], 1000.0):
                        return True
            return False
        vs = np.arange(c["lo"] + 5, c["hi"] - 4, 20.0)
        occ = [occupied(v) for v in vs]
        gaps, start = [], None
        for v, f in zip(vs, occ):
            if not f and start is None: start = v
            if f and start is not None: gaps.append((start - 10, v - 10)); start = None
        gaps = [(round(g0 / 10) * 10, round(g1 / 10) * 10) for g0, g1 in gaps if g1 - g0 > 300]
        # map to the new layout
        def m_along(v):
            return sx(v) if ax == 0 else sy(v)
        nmid = sy(c["mid"]) if ax == 0 else sx(c["mid"])
        nlo, nhi = m_along(c["lo"]), m_along(c["hi"])
        ng = []
        for g0, g1 in gaps:
            cc = [0.0, 0.0]; cc[ax] = (g0 + g1) / 2; cc[o] = c["mid"]
            nc = map_pt(*cc)[ax]; w = g1 - g0
            ng.append((nc - w / 2, nc + w / 2))
            centre = [0.0, 0.0]; centre[ax] = nc; centre[o] = nmid
            openings.append(dict(centre=centre, width=w, axis=ax, kind="door" if w <= 2300 else "passage"))
        edges = [nlo] + [v for g in ng for v in g] + [nhi]
        assert all(e1 > e0 for e0, e1 in zip(edges[:-1], edges[1:])), (c["mid"], edges)
        tl, th = t0 + (nmid - c["mid"]), t1 + (nmid - c["mid"])
        for k in range(0, len(edges), 2):
            lo = np.zeros(3); hi = np.zeros(3); lo[ax], hi[ax] = edges[k], edges[k + 1]
            lo[o], hi[o] = tl, th; lo[2], hi[2] = z0, z1
            walls.append((lo, hi, "wall"))
        for g0, g1 in ng:
            lo = np.zeros(3); hi = np.zeros(3); lo[ax], hi[ax] = g0, g1
            lo[o], hi[o] = tl, th; lo[2], hi[2] = DOOR_H, z1
            walls.append((lo, hi, "lintel"))
    return walls, openings


def shift_box(lo, hi):
    lo, hi = lo.copy(), hi.copy()
    lo[0], hi[0] = sx(lo[0]), sx(hi[0]); lo[1], hi[1] = sy(lo[1]), sy(hi[1])
    return lo, hi


# ------------------------------------------------------------------------------------------------ meshes
def tess(shape):
    a, b = bbox(shape); size = float(max(b - a))
    v, f = shape.tessellate(max(1.0, size / 60), 0.4)
    V = np.array([(p.x, p.y, p.z) for p in v]) / 1000.0
    return V[np.array(f)] if len(f) else np.zeros((0, 3, 3))


def write_stl(path, T):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    with open(path, "wb") as f:
        f.write(b"hospital_bed".ljust(80, b" ")); f.write(struct.pack("<I", len(T)))
        rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"] = n; rec["v"] = T; f.write(rec.tobytes())


def cname(c):
    return "c%02x%02x%02x" % tuple(int(round(v * 255)) for v in c)


# ------------------------------------------------------------------------------------------------ main
def main():
    t0 = time.time()
    leaves = read_leaves(STEP)
    print(f"{len(leaves)} solids read ({time.time() - t0:.0f} s)", flush=True)
    for d in (MESH, RMESH):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if f.endswith(".stl"): os.remove(os.path.join(d, f))

    # walls (source frame) -> shifted
    boxes, door_cuts = wall_boxes(leaves)
    walls = [dict(min=(lo / 1000).round(4).tolist(), max=(hi / 1000).round(4).tolist(), kind=kind) for lo, hi, kind in boxes]
    print(f"walls: {sum(w['kind'] == 'wall' for w in walls)} pieces, {sum(w['kind'] == 'lintel' for w in walls)} lintels;"
          f" {sum(d['kind'] == 'door' for d in door_cuts)} doors, {sum(d['kind'] == 'passage' for d in door_cuts)} passages", flush=True)
    floors = []
    for L in leaves:
        if L["name"] == "Floor" or L["name"] == "Perim_E#3":
            a, b = bbox(L["shape"]); a, b = shift_box(a, b)
            floors.append(dict(min=(a / 1000).round(4).tolist(), max=(b / 1000).round(4).tolist()))

    # fixtures: everything else that stays, moved with its room / corridor
    groups = {}                         # (group, colour) -> [triangles]
    collide, step_parts, robot = [], [], []
    room_of = {}
    for L in leaves:
        n, path = L["name"], L["path"]
        top = path[1] if len(path) > 1 else n
        if re.match(r"(WH|WV|Perim|Floor|Handrail)", n):
            continue
        if top == "AutonomousBedRobot":
            robot.append(L); continue
        a, b = bbox(L["shape"])
        if top.startswith("ENTRANCE"):
            key = top                                           # move the whole tag assembly with its panel
        elif "Equipment" in path:
            key = path[-1]
        else:
            key = n
        room_of.setdefault(key, []).append((L, a, b))
    moved = {}
    for key, items in room_of.items():
        a = np.min([i[1] for i in items], 0); b = np.max([i[2] for i in items], 0); c = (a + b) / 2
        if key.startswith("ENTRANCE"):          # a sign moves with the wall it hangs on, not with the corridor
            thin = int(np.argmin((b - a)[:2]))
            lines = WALL_X_OLD if thin == 0 else WALL_Y_OLD
            w = min(lines, key=lambda v: abs(v - c[thin])); assert abs(w - c[thin]) < 300, (key, c)
            c = c.copy(); c[thin] = w
        d = delta(c[0], c[1])
        moved[key] = d
        for L, la, lb in items:
            L["moved"] = L["shape"].moved(cq.Location(cq.Vector(*d)))
            step_parts.append(L)
            if key.startswith("ENTRANCE"):
                continue                                         # tags are drawn as textures in Gazebo
            if key.startswith("PERSON"): grp = "people"
            elif key.startswith("Door"): grp = "doors"
            elif key.startswith("Room_"): grp = "equip_" + key.split("_")[1]
            else: grp = "reception"
            groups.setdefault((grp, L["colour"]), []).append(tess(L["moved"]))
            collide.append(dict(name=L["name"], group=grp, min=((la + d) / 1000).round(4).tolist(),
                                max=((lb + d) / 1000).round(4).tolist()))
    meshes = []
    for (grp, col), Ts in sorted(groups.items()):
        T = np.concatenate(Ts); f = f"{grp}__{cname(col)}.stl"
        write_stl(os.path.join(MESH, f), T.astype(np.float32)); meshes.append(dict(file=f, group=grp, colour=col, tris=len(T)))
    print(f"fixtures: {len(meshes)} meshes, {sum(m['tris'] for m in meshes)} triangles ({time.time() - t0:.0f} s)", flush=True)

    # tags (source assemblies) -> pose in the new frame
    tags = []
    for key, items in room_of.items():
        if not key.startswith("ENTRANCE"):
            continue
        m = re.match(r"ENTRANCE - (\S+) (.+?) - AprilTag (\d+)", key)
        room, rtype, tid = m.group(1), m.group(2), int(m.group(3))
        d = moved[key]
        panel = [i for i in items if i[0]["name"].startswith("White panel")][0]
        tiles = [i for i in items if i[0]["name"].startswith("Black tile")]
        pa, pb = panel[1] + d, panel[2] + d
        ta = np.min([t[1] for t in tiles], 0) + d; tb = np.max([t[2] for t in tiles], 0) + d
        thin = int(np.argmin((pb - pa)[:2]))
        tags.append(dict(id=tid, room=room, type=rtype, panel_min=(pa / 1000).round(4).tolist(),
                         panel_max=(pb / 1000).round(4).tolist(), tag_min=(ta / 1000).round(4).tolist(),
                         tag_max=(tb / 1000).round(4).tolist(), wall_axis=thin))
    print(f"tags: {len(tags)}", flush=True)

    # doors: shift, attach the tag on the same wall within 1.5 m, room and corridor side from the tag
    doors = [dict(centre=(np.array(dc["centre"]) / 1000).round(4).tolist(), width=round(dc["width"] / 1000, 3),
                  wall="xy"[dc["axis"]], kind=dc["kind"]) for dc in door_cuts]
    xo = (min(w["min"][0] for w in walls), max(w["max"][0] for w in walls)); yo = (min(w["min"][1] for w in walls), max(w["max"][1] for w in walls))
    for d in doors:                                   # openings in the outer walls lead out of the department
        if min(abs(d["centre"][0] - v) for v in xo) < 0.3 or min(abs(d["centre"][1] - v) for v in yo) < 0.3:
            d["kind"] = "exit"
    for t in tags:
        pc = (np.array(t["panel_min"]) + t["panel_max"]) / 2
        best = None
        for d in doors:
            if d["kind"] != "door" or d["wall"] != "xy"[1 - t["wall_axis"]]:
                continue
            ax = 0 if d["wall"] == "x" else 1
            off = abs(d["centre"][1 - ax] - pc[1 - ax]); along = abs(d["centre"][ax] - pc[ax])
            if off < 0.3 and along < 2.0 and (best is None or along < best[0]):
                best = (along, d)
        if best is None:
            print("  no door for tag", t["id"]); continue
        d = best[1]; d.setdefault("tags", []).append(t["id"]); d["room"] = t["room"]; d["type"] = t["type"]
        ax = 1 - t["wall_axis"]; o = t["wall_axis"]
        # the panel hangs on the corridor face: normal into the corridor = from the wall centre line to the panel
        n = np.zeros(2); n[o] = np.sign(pc[o] - d["centre"][o]); d["into_corridor"] = n.tolist()
        t["normal"] = n.tolist()

    # rooms: 4 rows x 4 columns + annex, from the source grid (mm) -> shifted rectangles
    cols = {"S": [(0, 12175), (12175, 24350), (27950, 40125), (40125, 52300)]}
    cols["MS"] = cols["N"] = cols["S"]; cols["MN"] = [(0, 9675), (9675, 24350), (27950, 42625), (42625, 52300)]
    rows = {"S": (-24650, -15400), "MS": (-12600, -3600), "MN": (2600, 12600), "N": (15400, 24650)}
    ids = {"S": ["00", "10", "30", "40"], "MS": ["02", "12", "32", "42"], "MN": ["04", "14", "34", "44"],
           "N": ["06", "16", "36", "46"]}
    names = {t["room"]: t["type"] for t in tags}
    rooms = []
    for r, (y0, y1) in rows.items():
        for (x0, x1), rid in zip(cols[r], ids[r]):
            rooms.append(dict(id=rid, type=names[rid], min=[sx(x0) / 1000 + 0.1, sy(y0) / 1000 + 0.1],
                              max=[sx(x1) / 1000 - 0.1, sy(y1) / 1000 - 0.1]))
    for rid, (x0, x1, y0, y1) in {"A1": (52400, 58200, -10000, -3600), "A2": (58400, 64300, -10000, -3600),
                                  "A3": (52400, 58200, 2600, 10000), "A4": (58400, 64300, 2600, 10000)}.items():
        rooms.append(dict(id=rid, type=names[rid], min=[sx(x0) / 1000 + 0.1, y0 / 1000 + 0.1],
                          max=[sx(x1) / 1000 - 0.1, y1 / 1000 - 0.1]))
    for rm in rooms:
        rm["colour"] = COLOURS[rm["type"]]
        rm["doors"] = [i for i, d in enumerate(doors) if d.get("room") == rm["id"]]
        rm["fixtures"] = [c for c in collide if c["group"] == "equip_" + rm["id"]]

    # handrails: along both walls of the main corridor (as in the CAD: 0.88-0.92 m, 85 mm off the wall), with a
    # 0.3 m gap on either side of every door and none across the cross corridor
    rails = []
    for yw, sgn in ((-3.5, 1), (2.5, -1)):
        x_ends = [(0.2, 24.25), (sx(28050) / 1000, sx(52200) / 1000)]
        cuts = sorted((d["centre"][0] - d["width"] / 2 - 0.3, d["centre"][0] + d["width"] / 2 + 0.3) for d in doors
                      if d["wall"] == "x" and abs(d["centre"][1] - (yw - sgn * 0.1)) < 0.2)
        for a, b in x_ends:
            s = a
            for c0, c1 in cuts:
                if c1 < a or c0 > b: continue
                if c0 - s > 0.5: rails.append(dict(min=[s, min(yw, yw + sgn * 0.085), 0.88], max=[c0, max(yw, yw + sgn * 0.085), 0.92]))
                s = c1
            if b - s > 0.5: rails.append(dict(min=[s, min(yw, yw + sgn * 0.085), 0.88], max=[b, max(yw, yw + sgn * 0.085), 0.92]))

    # reception: AprilTag 36 + yellow band on the wall behind the desk (south wall, facing north)
    rec = [c for c in collide if c["name"] == "Reception"][0]
    rx = (rec["min"][0] + rec["max"][0]) / 2 + 2.1; yw = sy(-24550) / 1000     # beside the south exit (2.6 m wide)
    tags.append(dict(id=36, room="R", type="RECEPTION", panel_min=[rx - 0.455, yw, 1.345], panel_max=[rx + 0.455, yw + 0.009, 1.915],
                     tag_min=[rx - 0.18, yw, 1.4], tag_max=[rx + 0.18, yw + 0.011, 1.76], wall_axis=1, normal=[0.0, 1.0]))
    rooms.append(dict(id="R", type="RECEPTION", colour=COLOURS["RECEPTION"], min=[X_CROSS_OLD[0] / 1000 + 0.1, sy(-24650) / 1000 + 0.1],
                      max=[(X_CROSS_OLD[0] + 6200) / 1000 - 0.1, sy(-19000) / 1000], doors=[], fixtures=[c for c in collide if c["group"] == "reception"]))
    for t in tags:
        t["colour"] = COLOURS[t["type"]]

    # people (static, from the CAD)
    pp = {}
    for key, d in moved.items():
        if key.startswith("PERSON"):
            for L, la, lb in room_of[key]:
                q = pp.setdefault(key[9:].split("#")[0], [la + d, lb + d]); q[0] = np.minimum(q[0], la + d); q[1] = np.maximum(q[1], lb + d)
    people = [dict(name=k, min=(v[0] / 1000).round(3).tolist(), max=(v[1] / 1000).round(3).tolist()) for k, v in pp.items()]

    # robot parts in the robot frame (origin on the floor under the drive axle centre, x = foot end, z up)
    if robot:
        dw = [L for L in robot if L["name"] in ("DriveWheel_L", "DriveWheel_R")]
        ca, cb = zip(*[bbox(L["shape"]) for L in dw]); c = (np.min(ca, 0) + np.max(cb, 0)) / 2
        foot = [L for L in robot if L["name"] == "Bumper_Foot"][0]; fa, fb = bbox(foot["shape"])
        fwd = np.sign(((fa + fb) / 2 - c)[:2]); assert abs(fwd[0]) < 0.5, fwd     # foot end along -y in the CAD
        rparts = []
        for L in robot:
            T = tess(L["shape"]) - np.array([c[0], c[1], 0]) / 1000
            if fwd[1] < 0:                      # CAD -y (foot) -> robot +x, CAD +x -> robot +y (rotation +90 deg about z)
                T = np.stack([-T[..., 1], T[..., 0], T[..., 2]], -1)
            else:
                T = np.stack([T[..., 1], -T[..., 0], T[..., 2]], -1)
            f = f"{L['name'].replace(' ', '_')}.stl"; write_stl(os.path.join(RMESH, f), T.astype(np.float32))
            a, b = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
            rparts.append(dict(name=L["name"], group=L["path"][-1], colour=L["colour"], file=f,
                               min=a.round(4).tolist(), max=b.round(4).tolist()))
        json.dump(dict(origin_cad_mm=c.round(1).tolist(), foot_dir_cad=fwd.tolist(), parts=rparts),
                  open(os.path.join(HERE, "robot.json"), "w"), indent=1)
        print(f"robot: {len(rparts)} parts -> description/meshes, origin {c.round(0)} mm", flush=True)

    store = [r for r in rooms if r["id"] == "A1"][0]
    json.dump(dict(source=os.path.basename(STEP), dx=DX / 1000, dy=DY / 1000, wall_height=WALL_H / 1000,
                   door_height=DOOR_H / 1000, floors=floors, walls=walls, doors=doors, rooms=rooms, tags=sorted(tags, key=lambda t: t["id"]),
                   handrails=rails, people=people, fixtures=meshes, collide=collide, bed_store=store["id"]),
              open(os.path.join(HERE, "hospital.json"), "w"), indent=1)
    print(f"cad/hospital.json written ({time.time() - t0:.0f} s)", flush=True)

    # the re-laid-out hospital as STEP (walls rebuilt, everything else moved, new bands / signs / tag 36)
    if "--no-step" in sys.argv:
        return
    asm = cq.Assembly(name="Hospital_6m_corridors")
    env = cq.Assembly(name="Building")
    wcol = cq.Color(0.9, 0.9, 0.88)
    for i, w in enumerate(walls):
        lo, hi = np.array(w["min"]) * 1000, np.array(w["max"]) * 1000
        env.add(cq.Workplane().box(*(hi - lo), centered=False).translate(tuple(lo)), name=f"{w['kind']}_{i}", color=wcol)
    for i, f in enumerate(floors):
        lo, hi = np.array(f["min"]) * 1000, np.array(f["max"]) * 1000
        env.add(cq.Workplane().box(*(hi - lo), centered=False).translate(tuple(lo)), name=f"floor_{i}", color=cq.Color(0.6, 0.62, 0.64))
    for i, r in enumerate(rails):
        lo, hi = np.array(r["min"]) * 1000, np.array(r["max"]) * 1000
        env.add(cq.Workplane().box(*(hi - lo), centered=False).translate(tuple(lo)), name=f"handrail_{i}", color=cq.Color(0.75, 0.75, 0.72))
    asm.add(env)
    fix = cq.Assembly(name="Fixtures")
    for k, L in enumerate(step_parts):
        fix.add(L["moved"], name=f"{L['name']}_{k}", color=cq.Color(*L["colour"]))
    asm.add(fix)
    new = cq.Assembly(name="NewMarkings")
    for t in tags:
        if t["id"] < 32 and t["id"] != 36:
            continue
        lo, hi = np.array(t["panel_min"]) * 1000, np.array(t["panel_max"]) * 1000
        band_lo = lo.copy(); band_lo[2] = 1805; band_hi = hi.copy(); band_hi[2] = 1915
        o = 1 - t["wall_axis"]; s = t["normal"][t["wall_axis"]]
        band_lo[t["wall_axis"]] = hi[t["wall_axis"]] if s > 0 else lo[t["wall_axis"]] - 3
        band_hi[t["wall_axis"]] = band_lo[t["wall_axis"]] + 3
        new.add(cq.Workplane().box(*(band_hi - band_lo), centered=False).translate(tuple(band_lo)), name=f"band_tag{t['id']}", color=cq.Color(*t["colour"]))
        if t["id"] == 36:
            new.add(cq.Workplane().box(*(hi - lo), centered=False).translate(tuple(lo)), name="panel_tag36", color=cq.Color(0.96, 0.96, 0.96))
    for i, d in enumerate(doors):
        if "into_corridor" not in d:
            continue
        n = np.array(d["into_corridor"]); c = np.array(d["centre"]) * 1000; ax = 0 if d["wall"] == "x" else 1
        size = np.array([0.0, 0.0, 280.0]); size[ax] = 1200; size[1 - ax] = 6
        lo = np.array([c[0], c[1], 2280.0]) - size / 2; lo[1 - ax] = c[1 - ax] + n[1 - ax] * 100 + (0 if n[1 - ax] > 0 else -6)
        lo[ax] = c[ax] - 600
        new.add(cq.Workplane().box(*size, centered=False).translate(tuple(lo)), name=f"sign_{d['room']}_{i}", color=cq.Color(*COLOURS[d["type"]]))
    asm.add(new)
    out = os.path.join(HERE, "Hospital_6m_corridors.step")
    asm.export(out)
    print(f"STEP: {out} ({os.path.getsize(out) / 1e6:.0f} MB, {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
