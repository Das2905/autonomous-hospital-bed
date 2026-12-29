# Autonomous hospital bed · Navigation through narrow doors

**The bed completed eight simulated transports, entered 24 rooms and never entered the wrong room.** I also injected two wrong-door navigation faults. Both times it read the AprilTag beside the door and refused entry.

I built the Gazebo environment from my bed and hospital CAD models. Nav2 plans the corridor route, then a LiDAR routine aligns the bed with the 1.4 m doorway. A camera and LiDAR track people along the route. Parking error ranged from 7 to 9 cm.

I developed this project during my mechatronics internship (August–October 2024). I built a digital twin from Siemens NX and Teamcenter CAD, which completed 19 of 20 simulated runs through six or more doorways. I also built the ROS 2 navigation system for the bed's patient transports.

The system completed eight of eight simulated transports during the internship. I repeated the evaluation in December 2026, and the logged results below come from that re-run.

The mechanical design was part of the same internship. Changing the frame sections reduced the calculated chassis mass by 9.3 kg to 28.8 kg, with an FEA safety factor of 7.38. A larger lift spindle raised the calculated buckling safety factor from 1.6 to 5.2.

[Results](#results) · [How it works](#how-it-works) · [Run it](#run-it) · [Mechanical design](https://das2905.github.io/projects/hospital-bed.html) · [Robotics](https://das2905.github.io/projects/hospital-bed-navigation.html) · [All projects](https://github.com/Das2905)

![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros)
![Nav2](https://img.shields.io/badge/Nav2-1.3-1A73E8)
![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-F58113)
![AprilTag](https://img.shields.io/badge/AprilTag-36h11-555555)
![YOLO11n](https://img.shields.io/badge/YOLO11n-ONNX-00A67E)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

<p align="center">
  <img src="docs/media/demo.gif" width="100%" alt="The bed, with the patient on board, stops at the CT room's door, reads its sign, refuses to enter and drives on to the MRI room; the foot-end camera, floor plan, mission steps, speed and the closest person are shown beside it">
</p>

<p align="center">
  <b><a href="../../releases/latest">▶ Watch the whole transport (2:00, 1080p)</a></b>
</p>

<table>
  <tr>
    <td width="33%"><img src="docs/media/corridor_person.jpg" alt="Driving to the patient's room: a nurse walks towards the bed in the corridor; the people guard has seen the person and holds the bed to 0.3 m/s"></td>
    <td width="33%"><img src="docs/media/patient_room.jpg" alt="The bed has read room 10's sign and drives foot end first through the 1.4 m door to the patient"></td>
    <td width="33%"><img src="docs/media/wrong_door.jpg" alt="Sent to the wrong door, the bed reads the CT room's sign, refuses to enter and drives on to the MRI room"></td>
  </tr>
  <tr>
    <td align="center"><sub>A nurse ahead: found by the camera, the bed slows down</sub></td>
    <td align="center"><sub>Sign read, foot end first through a 1.4 m door</sub></td>
    <td align="center"><sub>Wrong door (CT, not MRI): refused, on to the right one</sub></td>
  </tr>
</table>

---

## Results

Eight random patient transports (`task/evaluate.py`, seed 1). For the whole run, 6 people walk the corridors and 2
stand by the walls. Everything is measured against Gazebo's true poses, which the bed never reads.

| | |
|---|---|
| Transports completed | **8 / 8**, 24 rooms entered, 509 s each on average (simulated time) |
| Rooms entered that were the wrong room | **0** |
| Wrong doors refused by the sign check | **2 / 2** injected navigation faults; no right door refused |
| Parking error in the room | 7–9 cm |
| Closest to a wall or equipment | 0.14 m |
| Fastest passing a standing person (beside the bed, within 1 m) | 0.31 m/s (the limit is 0.3 m/s) |
| People within 0.3 m of the moving bed | 21, every one closed by the person: the actors walk a fixed script and do not see the bed, and walk into it while it stands or creeps (≤ 0.3 m/s). None closed by the bed's own motion |
| Localisation error (AMCL) | up to 0.73 m with people around the LiDAR; parking stays within cm because the bed parks against the door it sees |

<details><summary>Per transport</summary>

```
 # patient       exam room     fault   result time s wrong refused park cm gap m n<0.3 by bed v pass wall m loc m
 1      36        MRI   14    14->12       ok    526     0       1       9 -0.25     2      0   0.31   0.17  0.30
 2      00      X-RAY   02         -       ok    603     0       0       7 -0.25     6      0   0.30   0.16  0.66
 3      06        MRI   14         -       ok    577     0       0       8 -0.25     5      0   0.30   0.17  0.73
 4      40 ULTRASOUND   30         -       ok    414     0       0       8  1.25     0      0   0.00   0.14  0.52
 5      40        MRI   14         -       ok    489     0       0       8 -0.25     2      0   0.00   0.14  0.35
 6      00         CT   34         -       ok    406     0       0       9  0.44     0      0   0.00   0.17  0.43
 7      06         CT   34         -       ok    470     0       0       7 -0.25     3      0   0.00   0.18  0.63
 8      06      X-RAY   02    02->12       ok    583     0       1       8 -0.25     3      0   0.07   0.15  0.59
```

`fault`: the first drive to that room went to the other door instead. `gap m`: the closest a person came to the bed
outline while it moved (−0.25: the actor walked into it). `n<0.3`: people within 0.3 m. `by bed`: of those, how
many the bed's own motion closed more than the person's. `v pass`: fastest past a standing person.
</details>

---

## How it works

```
 hospital CAD (STEP) ──► export (6 m corridors) ──► Gazebo world: walls, doors, equipment, door signs
 bed CAD ─────────────► robot model (URDF): diff drive, 2 LiDARs, 2 RGB-D cameras
                                       │
            two LiDARs ──► one 360° scan ──► SLAM map (once) ──► AMCL localisation ──► Nav2 (corridors)
                                       │                                                  │
                                       └──► door pass (LiDAR, door axis) ◄────────────────┤
            front camera ──► AprilTag + position + colour ──► room verified? ─────────────┤
     front + rear camera + depth ──► YOLO people ──► speed limit, people rings ───────────┤
                                                                                           ▼
                        mission manager: store → patient room → exam room → store ◄── /mission/request
```

1. **Hospital and bed from CAD.** `cad/export_hospital.py` reads the STEP model (1295 solids) and widens every
   corridor to 6 m so a 2.2 m bed can turn. It writes `cad/hospital.json` (walls, rooms, doors, signs, equipment) and
   the meshes. `worlds/build_world.py` builds the Gazebo world from it: walls, MRI / CT / X-ray equipment, and a sign
   at every door with an AprilTag and the room type's colour band.
2. **The bed.** 2.14 × 1.01 m, two drive wheels in the middle so it turns on the spot. Two 270° LiDARs on opposite
   corners are merged into one 360° scan. An RGB-D camera sits at the foot end and a second one on the headboard,
   looking back. The foot end is the front, so the patient faces the way they travel. Comfort limit is 0.35 m/s²; top speed 0.8 m/s.
3. **Map and localisation.** SLAM Toolbox mapped the hospital once (424 m drive; mean error 3.7 cm against the CAD).
   AMCL localises on that map.
4. **Corridors (Nav2).** The Smac Lattice planner plans with the bed's full outline, and Regulated Pure Pursuit
   follows the path. A keep-out mask closes every room to the planner. A custom behaviour tree waits when the bed is
   blocked, and never spins or backs up into people. Nav2 brings the bed along the corridor to a point in front of
   the door, and the bed turns on the spot to face it.
5. **Through the door (LiDAR).** A 1.4 m door leaves 16 cm per side, too tight for map-based control.
   `task/door_pass.py` finds the door jambs in the live scan, follows the door's axis, and stops at a depth measured
   from the door it sees. Parking is within 4–8 cm.
6. **Which room?** `task/room_id.py` reads the sign, while the bed turns to face the door. The AprilTag ID, the
   tag's 3D position compared with the map, and the colour band must all agree before the bed goes in. At a wrong
   door it reads that door's sign, knows where it is, and drives to the right one.
7. **People.** The collision monitor stops the bed for anything on the LiDAR, with zones that grow with speed and
   cover the swinging ends of a long bed. YOLO11n with depth finds people in front of the bed. Near them the bed
   slows to 0.3–0.5 m/s, and keeps a 0.5 m ring around each person, followed on the LiDAR beside and behind the bed.
   A rear camera on the headboard watches the corridor when the bed backs out of a room. Someone neither camera
   saw (stopping right beside the bed) slows it too: a leg-sized cluster on the LiDAR that is not on the map, within
   1.6 m of the bed, unless a camera has a clear view of that spot and sees no person there. If the camera frame or the scan is stale, the guard
   counts itself blind and slows too.
8. **Mission.** `task/mission.py` turns a request ("patient in 10, MRI") into legs: bed store → patient room →
   exam room → bed store. A failed step is retried once, then the bed holds in the corridor and calls staff. It never
   holds inside a wrong room.

The full step-by-step explanation is in **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**.

### ROS 2 graph

```
 Gazebo ── ros_gz_bridge ──► /clock, /lidar_front/scan, /lidar_rear/scan, /odom, /tf, /imu,
   ▲                          /camera/image, /camera/depth/image, /camera_rear/... (+ camera_info)
   │                                │
   │                 scan_merger ──► /scan ──► AMCL ──► map → odom
   │                                │
   │                  people_guard ─┴─► /people, /people/cloud, /speed_limit
   │                                          │
 /cmd_vel ◄── collision_monitor ◄── velocity_smoother ◄── controller_server (RPP) ◄── bt_navigator ◄── planner (Smac)
                     ▲                      ▲
                     │              /cmd_vel_nav (door passes, turns)
                     │                      │
                     └──────────── mission (task/mission.py, task/bed.py) ──► /mission/status
                                     ▲  /mission/request, /mission/confirm
```

---

## Run it

Tested on macOS (Apple Silicon). Everything (ROS 2 Jazzy, Nav2, SLAM Toolbox, Gazebo Harmonic) comes from one
project-local [pixi](https://pixi.sh) environment built from [RoboStack](https://robostack.github.io). The walking
people are downloaded from [Gazebo Fuel](https://app.gazebosim.org) on first use.

```bash
pixi install                                                    # once: creates .pixi/ in the project folder
task/get_detector.sh                                            # once: exports YOLO11n to models/yolo11n.onnx
./run.sh ros2 launch launch/navigation.launch.py                # Gazebo (headless), the map, AMCL, Nav2, people guard
./run.sh ros2 launch launch/navigation.launch.py gui:=true      # with the Gazebo window (rviz:=true for RViz)
./run.sh python task/mission.py --once 10 MRI                   # in a second terminal: one patient transport
```

Or run the mission manager as a service and send it requests:

```bash
./run.sh python task/mission.py                     # waits on /mission/request
./run.sh python task/request.py 10 MRI              # patient in room 10 to MRI
./run.sh python task/request.py --confirm           # staff: patient transfer done
./run.sh python task/patient_sim.py                 # optional: show the patient in the simulation
```

| Command (with the navigation launch running) | What it does |
|---|---|
| `./run.sh python task/drive_test.py` | Sensors, turn on the spot, straight run, drive limits, odometry |
| `./run.sh python task/nav_test.py` | Store → patient room → MRI → X-ray → store through the doors: parking, clearance, signs |
| `./run.sh python task/people_test.py` | People crossing, coming towards the bed, blocking a door; a parked bed and a wheelchair |
| `./run.sh python task/mission_test.py` | A whole transport with a wrong-door fault: refused and re-routed |
| `./run.sh python task/evaluate.py --missions 8` | The evaluation above → `out/eval/` |
| `./run.sh python task/check_room_id.py` | Offline: every door sign from the bed's camera position (own headless Gazebo) |
| `./run.sh python task/check_people.py` | Offline: person detection and position from depth (own headless Gazebo) |

`run.sh` runs a command in the pixi environment, with CycloneDDS as the ROS 2 middleware (FastDDS delivered no data
between processes on macOS).

### Record the video

```bash
./run.sh ros2 launch launch/navigation.launch.py
./run.sh python task/recorder.py                    # second terminal: chase camera + signals → out/recording/
./run.sh python task/demo.py                        # third terminal: the demo mission; then Ctrl-C the recorder
./run.sh python task/render_video.py                # → out/hospital_bed.mp4
```

### Rebuild the map or the world (optional)

```bash
./run.sh ros2 launch launch/mapping.launch.py gui:=false    # SLAM Toolbox
./run.sh python task/map_route.py                           # drive every corridor, save maps/hospital.*
./run.sh python task/make_keepout.py                        # rooms closed to the planner → maps/keepout.*
./run.sh python worlds/build_world.py                       # Gazebo world from cad/hospital.json
```

`cad/export_hospital.py` needs the source STEP file, which is not in the repository. Its outputs (`cad/hospital.json`,
`cad/robot.json`, the meshes) are committed.

---

## Repository layout

```
cad/            hospital.json (walls, rooms, doors, signs, equipment), robot.json, and the CAD exporter
description/    URDF builder and the bed's meshes
worlds/         world builder, the Gazebo world and its models (building, equipment, door signs)
maps/           the SLAM map and the keep-out mask
launch/         simulation, mapping and navigation launch files
config/         Nav2 (and its behaviour tree), SLAM Toolbox, RViz
task/           scan merger, door pass, room identification, people guard, mission manager, tests, evaluation, video
docs/           HOW_IT_WORKS.md (full explanation) and the images used here
```

| Key file | Role |
|---|---|
| `task/mission.py` | Mission manager: legs, sign checks, retries, hold, staff confirmation, status |
| `task/bed.py` | The bed's steps: leave a room, Nav2 to a door, read the sign, enter |
| `task/door_pass.py` | Through a door on the LiDAR: find the jambs, follow the door axis, stop at a depth from the door |
| `task/room_id.py` | AprilTag + tag position + colour band → room verified or refused |
| `task/people_guard.py` | YOLO + depth people, LiDAR tracking, speed limit, people rings for the costmaps and the collision monitor |
| `config/nav2.yaml` | AMCL, Smac Lattice, RPP, velocity smoother, collision monitor zones, keep-out filter |
| `launch/navigation.launch.py` | Starts Gazebo, the bridges, the scan merger, the map, AMCL, Nav2 and the people guard |

---

## Limitations and next steps

- Simulation only. The people are scripted actors that do not react to the bed. A patient transfer is staff
  confirming it, not the bed sensing the patient.
- The cameras look forward and back, not sideways. Right beside the bed, the LiDAR slows the bed for anything
  leg-sized that is not on the map, so a wheelchair parked beside it slows it too. Someone only the LiDAR has seen
  gets the 0.5 m ring once they have moved 0.8 m.
- The safety layer is the LiDAR plane, 0.4 m up. Obstacles entirely above or below it (a table top, a parked bed's
  mattress) reach the costmaps through the depth camera, but only in front of the bed and not the collision monitor.
- One floor with open doors. Lifts and powered doors would need their own interfaces.
- With people around the LiDAR, the AMCL localisation error reached 0.73 m. The bed parks against the door it sees,
  so this does not show in the parking (7–9 cm), but a corridor goal can be off by that much.
- Rooms are entered and left through the same door, which suits examination rooms. A ward with a through-passage
  would need the planner to drive inside rooms too.

## License

[MIT](LICENSE). The YOLO11n weights are not included: `task/get_detector.sh` downloads and exports them (Ultralytics,
AGPL-3.0).
