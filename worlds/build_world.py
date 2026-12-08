"""Gazebo world of the hospital imaging department, from cad/hospital.json (cad/export_hospital.py).

    ./run.sh python worlds/build_world.py          -> worlds/hospital.sdf + worlds/models/hospital_*/

Models (static, world frame):
  hospital_building   floors, walls, lintels, handrails: boxes with collisions (what the LiDARs and the depth camera
                      see); visual finishes: sheet vinyl (rooms lightly tinted with their colour code), 10 cm
                      skirting (below the LiDARs), grass and paving outside; textures generated here
The world adds ceiling lights (rooms, corridors) and opens the GUI looking straight down on the whole floor.
  hospital_fixtures   equipment, open doors, people, reception desk: CAD meshes, box collisions
  hospital_markings   every entrance sign as a textured panel (tag36h11 AprilTag + colour band, exactly as in the
                      CAD) and a room-name sign above every door ("14 MRI" on the room colour), one OBJ + textures
Load with GZ_SIM_RESOURCE_PATH=<repo>/worlds/models (the launch file sets it).
"""
import json, os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
H = json.load(open(os.path.join(ROOT, "cad", "hospital.json")))
MODELS = os.path.join(HERE, "models")
WALL_RGB = (0.93, 0.92, 0.89)                   # matt off-white paint
FLOOR_RGB = (0.80, 0.80, 0.78)                  # light grey sheet vinyl (corridors)
SLAB_RGB = (0.62, 0.62, 0.60)                   # concrete slab edge, seen from outside
RAIL_RGB = (0.80, 0.80, 0.76)
SKIRT_RGB = (0.45, 0.46, 0.48)                  # coved vinyl skirting, 10 cm: below the LiDARs (0.396 m)
SKIRT_H, SKIRT_T = 0.10, 0.012
TAG_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
PX_MM = 1.0                                     # sign texture resolution: 1 px per mm (tag cell = 45 px)
VINYL_TILE = 2.0                                # m per floor texture repeat: one 2 m vinyl sheet (seam on one edge)


def mat(rgb, emissive=0.0, rough=None):
    r, g, b = rgb
    e = f"<emissive>{r * emissive:.3f} {g * emissive:.3f} {b * emissive:.3f} 1</emissive>" if emissive else ""
    p = f"<pbr><metal><roughness>{rough}</roughness><metalness>0</metalness></metal></pbr>" if rough is not None else ""
    return (f"<material><ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient><diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>"
            f"<specular>0.05 0.05 0.05 1</specular>{e}{p}</material>")


def box_xml(name, lo, hi, rgb, collide=True, rough=None):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); c = (lo + hi) / 2; s = np.maximum(hi - lo, 1e-3)
    geo = f"<geometry><box><size>{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}</size></box></geometry>"
    col = f'<collision name="{name}_c">{geo}</collision>' if collide else ""
    return (f'<link name="{name}"><pose>{c[0]:.4f} {c[1]:.4f} {c[2]:.4f} 0 0 0</pose>'
            f'<visual name="{name}_v">{geo}{mat(rgb, rough=rough)}</visual>{col}</link>')


# ------------------------------------------------------------------------------------------------ textures
def wrap_blur(a, sigma):
    """Gaussian blur that wraps round the edges, so the texture tiles without a seam."""
    p = int(4 * sigma) + 1
    return cv2.GaussianBlur(np.pad(a, p, mode="wrap"), (0, 0), sigma)[p:-p, p:-p]


def noise(n, sigma, rng):
    a = wrap_blur(rng.standard_normal((n, n)).astype(np.float32), sigma)
    return a / (a.std() + 1e-9)


def vinyl_texture(rgb, path, n=512, seed=0):
    """Speckled sheet vinyl, one 2 m sheet per repeat: faint mottling, fine chips, a welded seam on one edge."""
    rng = np.random.default_rng(seed)
    base = np.array(rgb, np.float32)[None, None, :] * np.ones((n, n, 1), np.float32)
    img = base * (1.0 + 0.008 * noise(n, 90, rng)[..., None])                # barely any mottling
    # fine chips, low contrast: high-contrast specks alias into blotches when the floor is seen from far away
    for frac, gain in ((0.05, 0.94), (0.04, 1.03), (0.006, 0.86)):           # dark, light and darker chips
        chips = wrap_blur((rng.random((n, n)) < frac).astype(np.float32), 0.7)
        img *= 1.0 + (gain - 1.0) * np.clip(chips * 2.0, 0, 1)[..., None]
    img[:, :1] *= 0.93                                                       # weld seam every sheet
    Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8)).save(path, quality=92)


def grass_texture(path, n=1024, seed=1):
    rng = np.random.default_rng(seed)
    g = 0.35 * noise(n, 120, rng) + 0.30 * noise(n, 10, rng) + 0.35 * noise(n, 1.0, rng)
    lo, hi = np.array([0.24, 0.36, 0.17]), np.array([0.40, 0.52, 0.25])
    t = np.clip(0.5 + 0.22 * g, 0, 1)[..., None]
    Image.fromarray(np.clip((lo + (hi - lo) * t) * 255, 0, 255).astype(np.uint8)).save(path, quality=90)


def paving_texture(path, n=512, seed=2):
    """Light concrete paving slabs, 0.6 m (one repeat = 2 x 2 slabs, 1.2 m)."""
    rng = np.random.default_rng(seed)
    img = np.full((n, n, 3), (0.76, 0.75, 0.72), np.float32) * (1 + 0.015 * noise(n, 30, rng))[..., None]
    img *= (1 + 0.025 * noise(n, 1.0, rng))[..., None]
    h = n // 2
    for k in (0, h):
        img[k:k + 3] *= 0.78; img[:, k:k + 3] *= 0.78
    img[h:, :h] *= 0.97; img[:h, h:] *= 1.02
    Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8)).save(path, quality=90)


def flat_obj(path, rects, z, tile):
    """Horizontal quads (x0, y0, x1, y1) at height z, facing up, UVs in metres / tile (the texture repeats)."""
    with open(path, "w") as o:
        o.write("vn 0 0 1\n")
        for i, (x0, y0, x1, y1) in enumerate(rects):
            for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                o.write(f"v {x:.4f} {y:.4f} {z:.4f}\nvt {x / tile:.4f} {y / tile:.4f}\n")
            k = 4 * i
            o.write(f"f {k + 1}/{k + 1}/1 {k + 2}/{k + 2}/1 {k + 3}/{k + 3}/1\nf {k + 1}/{k + 1}/1 {k + 3}/{k + 3}/1 {k + 4}/{k + 4}/1\n")


def boxes_obj(path, boxes):
    """Many axis-aligned boxes (lo, hi) in one OBJ: one visual (one draw call) instead of one per box."""
    corners = lambda lo, hi: [(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])]
    faces = (((0, 2, 3, 1), 6), ((4, 5, 7, 6), 5), ((0, 1, 5, 4), 4), ((2, 6, 7, 3), 3), ((0, 4, 6, 2), 2), ((1, 3, 7, 5), 1))
    with open(path, "w") as o:
        o.write("vn 1 0 0\nvn -1 0 0\nvn 0 1 0\nvn 0 -1 0\nvn 0 0 1\nvn 0 0 -1\n")  # +x -x +y -y +z -z
        for i, (lo, hi) in enumerate(boxes):
            for v in corners(lo, hi):
                o.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
            k = 8 * i
            for (a, b_, c, d), n in faces:
                o.write(f"f {k + a + 1}//{n} {k + b_ + 1}//{n} {k + c + 1}//{n}\nf {k + a + 1}//{n} {k + c + 1}//{n} {k + d + 1}//{n}\n")


def textured(name, model, obj, png, rough):
    return (f'<visual name="{name}"><geometry><mesh><uri>meshes/{obj}</uri></mesh></geometry>'
            f'<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0.1 0.1 0.1 1</specular>'
            f'<pbr><metal><albedo_map>model://{model}/meshes/{png}</albedo_map><roughness>{rough}</roughness>'
            f'<metalness>0</metalness></metal></pbr></material><cast_shadows>false</cast_shadows></visual>')


def model_files(name, body, desc):
    d = os.path.join(MODELS, name); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "model.config"), "w").write(
        f'<?xml version="1.0"?><model><name>{name}</name><version>1.0</version><sdf version="1.9">model.sdf</sdf>'
        f"<description>{desc}</description></model>\n")
    open(os.path.join(d, "model.sdf"), "w").write(
        f'<?xml version="1.0"?>\n<sdf version="1.9"><model name="{name}"><static>true</static>\n' + "\n".join(body) + "\n</model></sdf>\n")


# ------------------------------------------------------------------------------------------------ building
def building():
    body = []
    rooms = H["rooms"]
    name = "hospital_building"; mdir = os.path.join(MODELS, name, "meshes"); os.makedirs(mdir, exist_ok=True)
    for f in os.listdir(mdir):
        os.remove(os.path.join(mdir, f))
    slabs = []
    for i, f in enumerate(H["floors"]):             # the collision floor; its top face is covered by the vinyl
        lo, hi = np.array(f["min"]), np.array(f["max"]); hi[2] = 0.0; lo[2] = -0.15
        body.append(box_xml(f"floor_{i}", lo, hi, SLAB_RGB)); slabs.append((lo[0], lo[1], hi[0], hi[1]))
    finish = ['<link name="finishes">']             # visual only: what the eye sees, nothing the sensors measure differently
    vinyl_texture(FLOOR_RGB, os.path.join(mdir, "vinyl_corridor.jpg"), seed=10)
    flat_obj(os.path.join(mdir, "floor_corridor.obj"), slabs, 0.002, VINYL_TILE)
    finish.append(textured("floor_corridor", name, "floor_corridor.obj", "vinyl_corridor.jpg", 0.55))
    tints = {}
    for r in rooms:                                 # each room: vinyl lightly tinted with its colour code
        key = tuple(np.round(r["colour"], 3))
        if key not in tints:
            tints[key] = f"vinyl_{len(tints)}.jpg"
            vinyl_texture(0.78 * np.array(FLOOR_RGB) + 0.22 * np.array(r["colour"]), os.path.join(mdir, tints[key]),
                          seed=20 + len(tints))
        flat_obj(os.path.join(mdir, f"floor_{r['id']}.obj"), [(*r["min"][:2], *r["max"][:2])], 0.004, VINYL_TILE)
        finish.append(textured(f"floor_{r['id']}", name, f"floor_{r['id']}.obj", tints[key], 0.55))
    lo = np.min([s[:2] for s in slabs], 0); hi = np.max([s[2:] for s in slabs], 0)
    grass_texture(os.path.join(mdir, "grass.jpg")); paving_texture(os.path.join(mdir, "paving.jpg"))
    flat_obj(os.path.join(mdir, "ground_grass.obj"), [(lo[0] - 120, lo[1] - 120, hi[0] + 120, hi[1] + 120)], -0.152, 12.0)
    flat_obj(os.path.join(mdir, "ground_paving.obj"), [(lo[0] - 4, lo[1] - 4, hi[0] + 4, hi[1] + 4)], -0.148, 1.2)
    finish.append(textured("ground_grass", name, "ground_grass.obj", "grass.jpg", 0.95))
    finish.append(textured("ground_paving", name, "ground_paving.obj", "paving.jpg", 0.9))
    finish.append("</link>")
    skirting = []
    for i, w in enumerate(H["walls"]):
        body.append(box_xml(f"{w['kind']}_{i}", w["min"], w["max"], WALL_RGB, rough=0.9))
        if w["kind"] == "wall" and w["min"][2] <= 0.0:          # skirting on both faces
            lo_, hi_ = np.array(w["min"], float), np.array(w["max"], float)
            ax = int(np.argmin((hi_ - lo_)[:2])); lo_[ax] -= SKIRT_T; hi_[ax] += SKIRT_T; hi_[2] = SKIRT_H
            skirting.append((lo_, hi_))
    boxes_obj(os.path.join(mdir, "skirting.obj"), skirting)
    finish.insert(-1, f'<visual name="skirting"><geometry><mesh><uri>meshes/skirting.obj</uri></mesh></geometry>'
                      f'{mat(SKIRT_RGB, rough=0.6)}<cast_shadows>false</cast_shadows></visual>')
    for i, h in enumerate(H["handrails"]):
        body.append(box_xml(f"handrail_{i}", h["min"], h["max"], RAIL_RGB, rough=0.5))
    body += finish
    model_files(name, body, "Floors (sheet vinyl), walls, skirting, lintels, handrails and the ground outside "
                            "the imaging department (6 m corridors)")
    return len(body)


# ------------------------------------------------------------------------------------------------ fixtures
def fixtures():
    body = ['<link name="fixtures">']
    for m in H["fixtures"]:
        body.append(f'<visual name="{m["file"][:-4]}"><geometry><mesh><uri>meshes/{m["file"]}</uri></mesh></geometry>'
                    f'{mat(m["colour"])}</visual>')
    for i, c in enumerate(H["collide"]):
        lo, hi = np.array(c["min"]), np.array(c["max"]); ctr = (lo + hi) / 2; s = np.maximum(hi - lo, 0.01)
        body.append(f'<collision name="c{i}"><pose>{ctr[0]:.3f} {ctr[1]:.3f} {ctr[2]:.3f} 0 0 0</pose>'
                    f'<geometry><box><size>{s[0]:.3f} {s[1]:.3f} {s[2]:.3f}</size></box></geometry></collision>')
    body.append("</link>")
    model_files("hospital_fixtures", body, "Equipment, open doors, people and reception from the hospital CAD")
    return len(H["fixtures"])


# ------------------------------------------------------------------------------------------------ markings
def font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/Library/Fonts/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def panel_texture(t, path):
    """The CAD sign panel: white, the tag (8 x 8 cells of 45 mm incl. the black border) centred, colour band on top."""
    lo, hi = np.array(t["panel_min"]), np.array(t["panel_max"]); ax = 1 - t["wall_axis"]
    w_mm, h_mm = hi[ax] - lo[ax], hi[2] - lo[2]
    W, Hh = int(round(w_mm * 1000 * PX_MM)), int(round(h_mm * 1000 * PX_MM))
    img = np.full((Hh, W, 3), 245, np.uint8)
    band = int(round(0.110 * 1000 * PX_MM))
    img[:band] = (np.array(t["colour"]) * 255).astype(np.uint8)
    cell = int(round(45 * PX_MM)); tag = cv2.aruco.generateImageMarker(TAG_DICT, t["id"], 8 * cell)
    top = int(round((hi[2] - t["tag_max"][2]) * 1000 * PX_MM)); left = (W - 8 * cell) // 2
    img[top:top + 8 * cell, left:left + 8 * cell] = tag[..., None]
    Image.fromarray(img).save(path)


def sign_texture(text, rgb, path, w=1200, h=280):
    im = Image.new("RGB", (w // 2, h // 2), tuple(int(v * 255) for v in rgb)); d = ImageDraw.Draw(im)
    f = font(int(h * 0.30)); bb = d.textbbox((0, 0), text, font=f)
    d.text(((w // 2 - (bb[2] - bb[0])) / 2 - bb[0], (h // 2 - (bb[3] - bb[1])) / 2 - bb[1]), text, fill=(255, 255, 255), font=f)
    im.save(path)


def quad(centre, n, width, z0, z1):
    """Corners (bottom-left, bottom-right, top-right, top-left) of a vertical quad facing n (seen from the n side)."""
    n3 = np.array([n[0], n[1], 0.0]); right = np.cross(-n3, [0, 0, 1.0])      # viewer looks along -n
    c = np.array([centre[0], centre[1], 0.0]) + 0.004 * n3
    bl = c - right * width / 2; br = c + right * width / 2
    return [bl + [0, 0, z0], br + [0, 0, z0], br + [0, 0, z1], bl + [0, 0, z1]]


def markings():
    d = os.path.join(MODELS, "hospital_markings"); mdir = os.path.join(d, "meshes"); tex = mdir   # textures next to the OBJ
    os.makedirs(mdir, exist_ok=True)
    quads = []                                        # (material, corners)
    for t in H["tags"]:
        f = f"tag{t['id']:02d}.png"; panel_texture(t, os.path.join(tex, f))
        lo, hi = np.array(t["panel_min"]), np.array(t["panel_max"]); n = np.array(t["normal"]); o = t["wall_axis"]
        face = hi[o] if n[o] > 0 else lo[o]
        c = (lo[:2] + hi[:2]) / 2; c[o] = face
        quads.append((f[:-4], f, quad(c, n, hi[1 - o] - lo[1 - o], lo[2], hi[2])))
    names = {"PATIENT": "PATIENT", "X-RAY": "X-RAY", "MRI": "MRI", "CT": "CT", "ULTRASOUND": "ULTRASOUND",
             "CONTROL": "CONTROL", "BED STORE": "BED STORE", "ANNEX": "ANNEX"}
    for i, dr in enumerate(H["doors"]):
        if "into_corridor" not in dr:
            continue
        n = np.array(dr["into_corridor"]); ax = 0 if dr["wall"] == "x" else 1
        f = f"sign_{dr['room']}_{i}.png"; sign_texture(f"{dr['room']}  {names[dr['type']]}", dr.get("colour") or
                                                        [r for r in H["rooms"] if r["id"] == dr["room"]][0]["colour"], os.path.join(tex, f))
        c = np.array(dr["centre"], float); c[1 - ax] += n[1 - ax] * 0.10
        quads.append((f[:-4], f, quad(c, n, 1.2, 2.24, 2.52)))
    rec = [r for r in H["rooms"] if r["id"] == "R"][0]; t36 = [t for t in H["tags"] if t["id"] == 36][0]
    sign_texture("RECEPTION", rec["colour"], os.path.join(tex, "sign_reception.png"), w=1800)
    c = (np.array(t36["panel_min"][:2]) + t36["panel_max"][:2]) / 2; c[1] = t36["panel_max"][1]
    quads.append(("sign_reception", "sign_reception.png", quad(c, np.array(t36["normal"]), 1.8, 2.05, 2.33)))
    for f in os.listdir(mdir):                        # one OBJ (with UVs) per sign; the texture is an SDF PBR albedo map
        if f.endswith((".obj", ".mtl")): os.remove(os.path.join(mdir, f))
    body = ['<link name="signs">']
    for name, f, q in quads:
        with open(os.path.join(mdir, f"{name}.obj"), "w") as o:
            o.write("vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n")
            for p in q:
                o.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
            n = np.cross(q[1] - q[0], q[3] - q[0]); n /= np.linalg.norm(n)
            o.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\nf 1/1/2 2/2/2 3/3/2\nf 1/1/2 3/3/2 4/4/2\n")
        body.append(f'<visual name="{name}"><geometry><mesh><uri>meshes/{name}.obj</uri></mesh></geometry>'
                    f'<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0.05 0.05 0.05 1</specular>'
                    f'<pbr><metal><albedo_map>model://hospital_markings/meshes/{f}</albedo_map>'
                    f'<roughness>0.8</roughness><metalness>0</metalness></metal></pbr></material></visual>')
    body.append("</link>")
    model_files("hospital_markings", body, "Entrance AprilTag panels (tag36h11, colour band) and room-name signs")
    return len(quads)


# ------------------------------------------------------------------------------------------------ world
def ceiling_lights():
    """Ceiling lights 2.8 m up: one over every room's centre and every ~6.5 m along the corridor centre lines.
    No shadows (cheap in ogre2's Forward+), short range, so the sun keeps the shadows and these light the interior."""
    R = {r["id"]: r for r in H["rooms"]}
    y_main = (R["02"]["max"][1] + R["04"]["min"][1]) / 2; y_south = (R["00"]["max"][1] + R["02"]["min"][1]) / 2
    y_north = (R["04"]["max"][1] + R["06"]["min"][1]) / 2; x_cross = (R["10"]["max"][0] + R["30"]["min"][0]) / 2
    x_end, x_annex = R["40"]["max"][0], R["A2"]["max"][0]
    pts = [((r["min"][0] + r["max"][0]) / 2, (r["min"][1] + r["max"][1]) / 2) for r in H["rooms"]]
    for y, x1 in ((y_main, x_annex), (y_south, x_end), (y_north, x_end)):
        pts += [(x, y) for x in np.linspace(3.0, x1 - 3.0, int(round((x1 - 6.0) / 6.5)) + 1)]
    ys = [y for y in np.arange(-25.5, 27.0, 6.5) if min(abs(y - c) for c in (y_main, y_south, y_north)) > 3.0]
    pts += [(x_cross, y) for y in ys]
    out = []
    for i, (x, y) in enumerate(pts):
        out.append(f'  <light type="point" name="ceiling_{i}"><pose>{x:.2f} {y:.2f} 2.8 0 0 0</pose>'
                   f'<diffuse>1.0 0.97 0.92 1</diffuse><specular>0.15 0.15 0.15 1</specular><intensity>0.5</intensity>'
                   f'<attenuation><range>9</range><constant>0.6</constant><linear>0.05</linear><quadratic>0.012</quadratic>'
                   f'</attenuation><cast_shadows>false</cast_shadows><visualize>false</visualize></light>')
    return "\n".join(out)


def world(extra=""):
    # GUI: straight down over the whole floor (x to the right, y up, as on the floor plan); a hair off vertical so
    # the orbit control keeps a defined heading. 45 deg wide from 120 m: the width always shows the whole building
    # (67 m) with grass either side; in a 3:2 window the height shows it and its paving (64 m), maximised it still
    # shows the whole building. Narrower than the default 90 deg: less fish-eye, the walls stand nearly upright.
    gui_eye = (33.45, 0.0, 120.0); pitch, yaw = 1.5700, np.pi / 2
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
<world name="hospital">
  <physics name="1ms" type="ignored"><max_step_size>0.002</max_step_size><real_time_factor>1.0</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
  <scene><ambient>0.45 0.45 0.46 1</ambient><background>0.66 0.77 0.88 1</background><shadows>true</shadows><grid>false</grid></scene>
  <light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 30 0 0 0</pose>
    <diffuse>0.80 0.79 0.75 1</diffuse><specular>0.1 0.1 0.1 1</specular><direction>-0.3 0.25 -0.92</direction><visualize>false</visualize></light>
  <light type="directional" name="fill"><cast_shadows>false</cast_shadows><pose>0 0 30 0 0 0</pose>
    <diffuse>0.30 0.31 0.34 1</diffuse><specular>0 0 0 1</specular><direction>0.4 -0.3 -0.85</direction><visualize>false</visualize></light>
{ceiling_lights()}
  <include><uri>model://hospital_building</uri></include>
  <include><uri>model://hospital_fixtures</uri></include>
  <include><uri>model://hospital_markings</uri></include>
{extra}
  <gui fullscreen="0">
    <plugin filename="MinimalScene" name="3D View"><gz-gui><title>3D View</title><property type="bool" key="showTitleBar">false</property>
      <property type="string" key="state">docked</property></gz-gui><engine>ogre2</engine><scene>scene</scene>
      <ambient_light>0.62 0.62 0.63</ambient_light><background_color>0.66 0.77 0.88</background_color>
      <camera_pose>{gui_eye[0]} {gui_eye[1]} {gui_eye[2]} 0 {pitch:.4f} {yaw:.4f}</camera_pose><camera_clip><near>0.5</near><far>600</far></camera_clip>
      <horizontal_fov>45</horizontal_fov></plugin>
    <plugin filename="GzSceneManager" name="Scene Manager"><gz-gui><property key="state" type="string">floating</property>
      <property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
    <plugin filename="InteractiveViewControl" name="Interactive view control"><gz-gui><property key="state" type="string">floating</property>
      <property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
    <plugin filename="CameraTracking" name="Camera Tracking"><gz-gui><property key="state" type="string">floating</property>
      <property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
    <plugin filename="WorldControl" name="World control"><gz-gui><title>World control</title><property type="bool" key="showTitleBar">false</property>
      <property type="bool" key="resizable">false</property><property type="double" key="height">72</property><property type="double" key="width">121</property>
      <property type="double" key="z">1</property><property type="string" key="state">floating</property>
      <anchors target="3D View"><line own="left" target="left"/><line own="bottom" target="bottom"/></anchors></gz-gui>
      <play_pause>true</play_pause><step>true</step><start_paused>false</start_paused></plugin>
    <plugin filename="WorldStats" name="World stats"><gz-gui><title>World stats</title><property type="bool" key="showTitleBar">false</property>
      <property type="bool" key="resizable">false</property><property type="double" key="height">110</property><property type="double" key="width">290</property>
      <property type="double" key="z">1</property><property type="string" key="state">floating</property>
      <anchors target="3D View"><line own="right" target="right"/><line own="bottom" target="bottom"/></anchors></gz-gui>
      <sim_time>true</sim_time><real_time>true</real_time><real_time_factor>true</real_time_factor><iterations>true</iterations></plugin>
  </gui>
</world>
</sdf>
"""


if __name__ == "__main__":
    nb = building(); nf = fixtures(); nm = markings()
    open(os.path.join(HERE, "hospital.sdf"), "w").write(world())
    print(f"worlds/hospital.sdf: building {nb} boxes, {nf} fixture meshes, {nm} textured signs")
