# How the autonomous hospital bed works, from start to end

This document explains the whole project in plain words. It covers where the hospital and the bed come from, how the
bed finds its way along the corridors and through narrow doors, and how it knows which room it is at. It also covers
how it treats people, how a patient transport runs from request to return, and how the result was measured. The
numbers come from the tests and the evaluation described in section 11.

---

## 0. The idea in one paragraph

A hospital bed that drives itself carries a patient from their room to an examination (MRI, CT, X-ray or
ultrasound) and comes back to the bed store. Staff ask for a transport ("patient in room 10, MRI"). The bed leaves
the bed store and drives along the corridors to the patient's room. It reads the sign beside the door, goes in, and
waits for the staff to move the patient onto it. Then it takes the patient to the MRI room, again reading the sign
before it goes in, and finally returns to the store. It never enters a room whose sign it has not read and checked.
It slows down for people, stops for anything in its way, and waits instead of forcing its way past someone standing
in a doorway.

Everything runs in the **Gazebo** simulator, driven by **Nav2** over **ROS 2**, the same navigation stack used on
real mobile robots.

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

---

## 1. The tools used

| Part | Tool | What it does here |
|---|---|---|
| Simulator | **Gazebo Harmonic** (gz-sim 8) | Physics, the hospital, the bed's LiDARs and cameras, walking people (actors) |
| Robot middleware | **ROS 2 Jazzy** (CycloneDDS) | Carries messages between the programs: scans, images, poses, commands |
| Mapping | **SLAM Toolbox** | Builds the map of the hospital from the LiDAR, once |
| Navigation | **Nav2**: AMCL, Smac Lattice planner, Regulated Pure Pursuit, velocity smoother, collision monitor, keep-out filter, behaviour tree | Localisation on the map, path planning and path following along the corridors, safety stops |
| Room signs | **AprilTag** (tag36h11) with **OpenCV** | Reads the room's tag on the sign beside each door |
| People | **YOLO11n** (Ultralytics), run with **OpenCV DNN** | Finds people in the front and rear camera images |
| Environment | **pixi** + **RoboStack** | One project-local environment with ROS 2, Nav2 and Gazebo, on macOS (Apple Silicon) |
| CAD | **CadQuery / OpenCascade** | Reads the STEP file of the hospital and the bed |

---

## 2. Step 1: the hospital and the bed from CAD

**Files:** `cad/export_hospital.py`, `cad/hospital.json`, `cad/robot.json`, `worlds/build_world.py`

1. The hospital imaging department was designed in CAD as one STEP file (1295 solids), not included in this
   repository. It has 16 rooms (six patient rooms, MRI, CT, three X-ray rooms, three ultrasound rooms,
   two control rooms), a reception, a bed store with annex rooms, 36 door signs with AprilTags, and the bed
   robot itself.
2. The source layout had a 6 m main corridor but only 3.4 m and 2.6 m side corridors: too narrow to turn a 2.2 m
   bed. The export **widens every corridor to 6 m**. Everything beyond a widened corridor moves over, and the rooms
   keep their size and contents. The walls are rebuilt from the CAD's wall solids, with an opening for every door
   and a lintel above it.
3. The export writes `cad/hospital.json`. It holds every wall, room (type, colour, size), door (centre, width),
   tag (ID, position) and the collision boxes of the equipment. Everything else reads the hospital from this file.
   It also writes the equipment meshes (MRI scanner, CT gantry, X-ray tables, beds, people) and the bed robot's parts.
4. `worlds/build_world.py` turns the JSON into the Gazebo world: walls and floors as boxes (what the LiDARs see),
   the equipment as meshes, and every door sign as a textured panel. Each sign carries the AprilTag and a colour
   band for the room type (MRI blue, CT teal, X-ray red, patient green, ultrasound orange), with the room's name
   above the door. The finishes are visual only and leave every surface the sensors measure where it was: sheet vinyl
   floors (each room tinted with its colour), matt painted walls, a 10 cm skirting below the LiDARs, ceiling lights,
   grass and paving outside. The Gazebo window opens looking straight down on the whole floor.

## 3. Step 2: the bed robot

**Files:** `description/urdf.py`, `task/scan_merger.py`, `launch/sim.launch.py`, `task/drive_test.py`

- **Size:** 2.14 m long, 1.01 m wide (with bumpers), 160 kg. The **foot end is the front**: the patient faces the
  direction of travel.
- **Drive:** two 260 mm drive wheels in the middle (0.82 m apart), so the bed can **turn on the spot**, plus four
  casters. A diff-drive base is the simplest way to steer a long bed through a door: it can line up exactly with the
  door before it moves in.
- **Speeds:** at most 0.8 m/s in the corridors and 0.2–0.3 m/s through doors. The **comfort limit** is 0.35 m/s²
  of acceleration and braking, so a patient is not jolted; the velocity smoother keeps every command within it. The
  wheels' own limits (1.0 m/s², 1.5 rad/s²) are the **safety limits**, so an emergency stop is not slowed down by
  the comfort limit.
- **Sensors:**
  - two **270° LiDARs** on opposite corners (front-left and rear-right, 0.4 m up). `task/scan_merger.py` merges them
    into one 360° scan around the bed and drops the returns that hit the bed itself;
  - a **colour + depth camera** at the foot end, 1.19 m up, looking forward (like an Intel RealSense D435);
  - a second one on the headboard, 1.21 m up, looking **back**, at a lower resolution (colour 640 × 360, depth
    424 × 240: people within a few metres; a quarter of the front camera's data, for the sake of the computer);
  - an IMU and wheel odometry.
- `task/drive_test.py` checks every sensor's rate, a 180° turn on the spot, a 2 m straight run, the drive limits and
  the odometry against Gazebo's true pose.

## 4. Step 3: the map (SLAM, once)

**Files:** `launch/mapping.launch.py`, `task/map_route.py`, `config/slam.yaml`, `task/check_map.py`, `maps/`

1. With SLAM Toolbox running, `task/map_route.py` drives the bed through every corridor and back (424 m). It
   steers on SLAM's own pose: wheel odometry alone drifted 1.4 m sideways after 60 m.
2. The map is saved as `maps/hospital.pgm` + `.yaml` (5 cm cells). Its frame is where the bed stood when mapping
   started: the middle of the bed store.
3. `task/check_map.py` compares the map with the true walls from the CAD. Mean error is **3.7 cm**, **92 %** of the
   map's wall cells are within 10 cm, and 91 % of the corridor walls are in the map.
4. One fix was needed on the way. The scan merger first paired each front scan with the rear scan from 0.1 s
   before, which bent the merged scan by up to 3.4° while turning. SLAM read that as heading drift. Now only scans
   from the same instant are merged.

## 5. Step 4: driving the corridors (Nav2)

**Files:** `launch/navigation.launch.py`, `config/nav2.yaml`, `config/bt_hospital.xml`, `task/make_keepout.py`,
`task/bed.py`

- **Localisation:** AMCL (a particle filter) matches the live 360° scan against the map. Measured against
  Gazebo's true pose, it is typically 10–17 cm off.
- **Planning:** the Smac Lattice planner plans with the bed's **full rectangular outline** and motions a
  diff-drive bed can actually make, so the plan never swings the bed's corners into a wall.
- **Keeping to the middle:** in the planner's costmap, the cost of being near a wall reaches across half a corridor
  (3.3 m) and falls off gently, so the cheapest line is the corridor's centre line. With the usual short reach
  (1.3 m), the middle of a 6 m corridor cost nothing and the plans took the shortest line: up to 1.7 m off centre,
  on the inside of every corner. Measured against Gazebo's true pose on the demo transport, the bed now drives
  0.36 m from the centre line on average (was 0.91 m); the larger offsets left are the door manoeuvres.
- **Corridors only:** a **keep-out mask** (`task/make_keepout.py`) closes every room to the planner. Without it,
  the planner took a shortcut through an X-ray room that has doors on two corridors. Rooms are only ever entered by
  the door pass (step 5).
- **Following the path:** the Regulated Pure Pursuit controller follows the path at up to 0.8 m/s. It slows in
  tight curves and near obstacles, and turns on the spot when the path points more than 23° (0.4 rad) away. With
  an 11° limit, every re-plan that moved the path 20 cm towards the corridor's centre made it brake, turn on the
  spot and speed up again: the speed swung between 0.3 and 0.8 m/s 26 times in one transport and the bed weaved.
  With 23° and a 2 s look-ahead (1.6 m at full speed) the same transport had no speed swings, a third of the
  steering reversals (all below 0.08 rad/s) and took 435 s instead of 495 s. 45° was smoother still on paper, but
  left the bed facing a wall near a goal, where every arc it tried ended in "collision ahead": it stood for 5 min.
- **When something blocks the way:** a custom behaviour tree (`config/bt_hospital.xml`) replans once a second.
  When the bed is blocked it **waits** 3 s and clears its local map, up to 30 times. It never spins on the spot or
  backs up to free itself, which a bed with a patient on it, in a corridor with people in it, must not do.
- **Arriving at a door:** Nav2 brings the bed to a point 3.6 m in front of the door, arriving **along** the corridor,
  then the bed turns on the spot to face the door. Asking Nav2 for the 90° turn at the goal made it swing the 2.2 m
  bed in arcs towards the corridor wall, and the controller gave up. Four details make the arrival clean:
  - the direction of arrival comes from the route. `Bed.arrival` asks Nav2's planner for both directions along the
    corridor and takes the shorter plan, because a door to the west may well be reached heading east, round a
    corner;
  - 6 m before the goal, the goal is moved along the door's axis to the distance from the door the bed is already
    driving at (3.2–4.4 m). Nav2 would otherwise shift the bed sideways in the last metre, which its planner does by
    looping;
  - at every approach point the bed has at least 0.66 m to spare while turning on the spot;
  - within 0.4 m of the goal the leg is over, whatever the heading: the turn on the spot sets it. At room 36, whose
    door is at a corridor junction, the bed stood 0.18 m from the goal but 0.5 rad off, and Nav2 looped the bed
    round the junction for 2 minutes to fix the heading.

## 6. Step 5: through the door (LiDAR)

**File:** `task/door_pass.py`

A 1.4 m door leaves a 1.07 m wide bed **16 cm per side**. Localisation (10–20 cm) and one costmap cell (5 cm) are too
coarse for that. Nav2's controller stopped with "collision ahead" in the doorway. So the last few metres are driven
the way a person drives a bed: **by looking at the door frame**.

1. In the live scan, find the wall line of the door (a straight-line fit) and the gap between the two door jambs
   nearest to where the map says the door is.
2. The **door axis** is the line through the middle of the gap, square to the wall. It is fixed in the wheel
   odometry frame (accurate to millimetres over a few metres) and refreshed while both jambs are in view.
3. Pure pursuit along the axis: into a room **foot end first** at 0.3 m/s, out of a room **backing out** at 0.2 m/s
   (the rear LiDAR sees the jambs). If the bed is still more than 10 cm off the axis when its end reaches a 1.4 m
   door, it backs off 1.5 m and tries again. Backing out, the bed follows the axis it came in by, turned round.
   From inside a room, open door leaves and equipment beside the jambs can shift the detected gap by centimetres.
4. It stops at a set depth past the door **it sees**, not at a map position, so the localisation error never ends up
   in where the bed parks. Parking errors are 4–8 cm.
5. Clinical rooms have no space to turn a bed (MRI table, X-ray stand, open door leaves). The bed parks on the door
   axis, where there is the most room, and leaves the way it came in.

All door-pass commands go through Nav2's velocity smoother and collision monitor, like Nav2's own. If odometry stops
arriving for a second, the door pass stops the bed instead of driving blind.

## 7. Step 6: which room is this? (door signs)

**Files:** `task/room_id.py`, `task/check_room_id.py`

Before going in, the bed reads the sign beside the door with its front camera. **Three independent checks must
agree** before the room counts as "verified":

1. **Tag ID:** the AprilTag (tag36h11, 360 mm) names the room.
2. **Position:** the tag's 3D position, from the camera (solvePnP on its four corners plus the camera's pose on the
   map), must be within 0.5 m of where that tag hangs on the map. A tag seen through a door, a copied tag or a
   misplaced sign does not count.
3. **Colour:** the band on top of the sign, measured relative to the sign's own white panel (which cancels the
   lighting), must be the colour of the room type.

The bed reads the sign **while it turns to face the door** (90° on the spot, after Nav2 brings it along the
corridor): every 0.25 s a frame is decoded and its tags put on the map with the camera's pose at that frame's time.
Only the tags of the door the bed faces when the turn is done count, as the camera sweeps past the neighbouring
door's sign on the way round. They settle only the clear cases: this room's sign verified (the bed goes straight
in, no stop to look), or the door's sign read and it is another room's (refused). Anything else, and the bed looks
again standing still. In the tests, 3 of 4 signs were read during the turn; a stop to look took 4–14 s.

From the approach point, the signs beside the wide MRI and CT doors and the bed store sit at the edge of the
camera's view. If the turn did not settle it, the bed turns towards where the sign should be and looks again. It turns back to the
door only if it is going in; if it refuses the door, Nav2 drives on from there, which spares a turn and a stop. If the expected sign
is not where it would be from the right approach point, the bed is at another door. It then looks beside the door
it is facing, left and right, and reads that door's sign. That tells the mission manager where the bed really is.

`task/check_room_id.py` renders every sign in Gazebo from where the bed's camera is at that door: **37/37 verified**,
tag position error 4 cm on average, no colour confusion, and **no sign accepted for a wrong room**.

## 8. Step 7: people and obstacles

**Files:** `task/people.py`, `task/people_guard.py`, `task/check_people.py`, `config/nav2.yaml` (collision monitor)

Safety has two layers. The basic layer does not depend on recognising anything.

1. **Collision monitor (any obstacle):** Nav2's collision monitor checks the LiDAR scan against zones around the bed
   that grow with speed. Fast: stop at 0.9 m ahead. Slow: 0.35 m. Crawling: 0.12 m. Behind the head end when
   backing: 0.8 m, narrowing to ±0.35 m at the far end (0.35 m crawling). Backing out of a room, the front camera
   looks into the room; the rear camera and the LiDAR watch the corridor. A 1.55 m circle when turning on the spot, and the outer rear
   corner when curving: a 2.2 m bed pivoting in its middle swings its far end out. The zones are only ±0.55 m wide,
   so the jambs of a 1.4 m door do not stop the bed. A footprint check stops it 2 s before any contact.
   The turning circle looks at the LiDAR only, not at the people's 0.5 m rings: steering slowly round a nurse
   standing 1 m beside the bed, the ring reached into the circle and the bed stopped and started 14 times in 6 s.
   Near people, a separate zone (the outline + 0.3 m, people only) stops the bed, turning or driving straight.
2. **People guard (people):** every 0.25 s, YOLO11n looks for people in the image of the camera facing the way the
   bed travels (the rear one while it backs out of a room), and every 0.5 s in the other one. The depth image says
   where each one is. The guard then:
   - sets a **speed limit**: 0.3 m/s with a person within 3 m ahead (behind, when backing) or 1.6 m beside the
     bed, 0.5 m/s within 6 m. It holds for 2 s, because a person can be hidden for a frame. Right beside the bed
     neither camera sees anybody, so the LiDAR also counts on its own: a **leg-sized cluster** within 1.6 m of the bed's outline
     that is not on the map, in two scans in a row, also means 0.3 m/s. A cluster is a run of scan points cut
     where the range jumps by more than 0.15 m, 3 cm – 0.7 m long (a wall is one long run). It must lie 0.3 m off
     anything mapped, as AMCL can be off by tens of cm. The evaluation before this check had the bed pass a person
     standing beside it at 0.8 m/s: they had walked up from behind, and the camera never saw them. An unmapped
     wheelchair is leg-sized too. Ahead of or behind the bed a camera settles it: if a fresh frame has a clear line
     of sight to 1 m above the cluster (the depth image shows nothing nearer), 0.6–6 m away, and no person box
     there, three times, it is not a person and the bed does not slow for it. Right beside the bed, where neither
     camera looks, a wheelchair still slows the bed; a parked bed is not leg-sized.
     If the guard cannot see, it slows too: a camera frame older than 0.6 s or a scan older than 0.5 s counts as
     **blind**, 0.3 m/s. Under load in one evaluation the guard kept reading old frames that showed nobody, released
     the limit and the bed passed a walker who had stopped 0.6 m beside it at 0.8 m/s. Every decision and its reason
     go out on `/people/status`, and the evaluation stores them with the ground truth. Someone the LiDAR loses while
     they are within 1.6 m of the bed's outline is **remembered** where they were last seen for up to 10 s (slow, no
     ring): a walker who had walked through the stopped bed and stood 0.65 m beside it dropped out of the scan, and
     the bed passed them at 0.77 m/s;
   - puts a **0.5 m ring** around every person into the collision monitor and both costmaps. The planner keeps the
     whole bed outline off people and the monitor stops 0.5 m earlier for them. A person the rear camera sees gets
     the ring at once, before they move. Beside the bed, where the cameras cannot see, the guard **follows each
     person on the LiDAR**. It uses only scan points that the map
     does not explain (a leg-sized cluster that is not a wall). A followed track that has not moved 0.5 m in 8 s is
     dropped: one latched onto a door leaf for a minute, and its ring kept the bed shuffling at the door for 200 s.
     A LiDAR-only cluster gets the ring too once it has
     moved 0.8 m: a person who walked up from behind and stopped beside the bed, whom a swinging corner must not
     reach. Things that never move get no ring: a ring round the parked wheelchair closed the gap beside a parked
     bed in the people test, and the bed waited 12 min;
   - turns the depth image into **obstacle points 5 cm – 1.5 m above the floor**, people's boxes left out, for a
     costmap layer of their own (`depth_layer`, both costmaps). The LiDARs scan one plane 0.4 m up: a parked bed
     (chassis below it, frame and mattress above it), a wheelchair's footrest and seat or a handrail are not on it.
     The LiDAR cannot clear this layer (its rays pass over and under these things); the camera clears a cell when
     it sees the floor there again.

   If the guard stops publishing, the collision monitor stops the bed: an outdated source counts as blocked.
3. **Waiting:** a person standing in a doorway cannot be planned around. The bed waits, through the behaviour tree
   or in the door pass, until they move.

`task/check_people.py` checks detection offline in Gazebo renders. A person at 2–10 m (front, back, sides, on axis
and 1.5 m aside) is found **48/48** times, with **no false alarms** in 10 empty-corridor views. The position from
depth is 13 cm off on average, and detection takes 46 ms per frame.

In the simulation, people are Gazebo actors (an animated walking person) following scripts. They walk their script
blindly, also into a bed that has stopped for them, so the tests judge the gap only while the bed moves. For every
moment someone comes within 0.3 m, the evaluation also splits the closing of the gap over the 2 s before it into
the bed's own motion (the person held still) and the person's (the bed held still), which tells a person walking
into the bed from the bed driving into a person.

## 9. Step 8: the mission

**Files:** `task/mission.py`, `task/request.py`, `task/bed.py`, `task/patient_sim.py`

A request names the patient's room and the examination. The exam room is the room of that type nearest to the
patient (there are three X-ray rooms and three ultrasound rooms). The mission has three legs, each built from four
steps of `task/bed.py`:

```
 leave the room (back out on the LiDAR) → Nav2 to the door → read the sign → go in (LiDAR) → [patient transfer]
 legs:  bed store → patient's room (pick up) → exam room (hand over) → bed store
```

- **Never the wrong room:** if the sign is not verified, the bed does not go in. If the sign belongs to another room,
  the bed knows where it really is, drives to the right door once more and checks again. If that fails, it holds in
  the corridor and calls staff.
- **Any other failed step** (Nav2 gave up, a door pass timed out) is tried once more, then the bed holds and calls
  staff.
- **Patient transfers** wait for staff to confirm (`/mission/confirm`: "ok" or "abort"). In the simulation they
  confirm themselves after a few seconds.
- **Interfaces** are JSON in plain `std_msgs/String`, so nothing has to be compiled:
  - `/mission/request`: `{"patient_room": "10", "exam": "MRI"}`;
  - `/mission/status`: state, step, rooms, patient on board, latched;
  - `/mission/confirm`: `"ok"` or `"abort"`.
- `task/patient_sim.py` puts a simple patient figure into the simulation, for the video. The figure lies on the
  room's bed, sits on the robot bed (backrest up) during the trip, and lies on the exam table after the handover.
  On the bed it rides on a fixed joint (Gazebo's DetachableJoint on the bed's base_link): placed on the stopped
  bed, then attached. Moving it with set_pose 20 times a second lagged a frame or two behind the bed and the
  patient shook; on the joint it does not move against the bed at all (0.000 m over a whole transport).

## 10. The tests

Each test runs against the live simulation and measures against Gazebo's true poses, which the bed never reads
(`task/truth.py`):

| Test | What it checks |
|---|---|
| `task/drive_test.py` | sensor rates, turn on the spot, straight run, drive limits, odometry |
| `task/check_map.py` | the SLAM map against the CAD walls |
| `task/check_room_id.py` | every sign from the bed's camera position (offline renders) |
| `task/check_people.py` | person detection and depth position (offline renders) |
| `task/nav_test.py` | store → patient room → MRI → X-ray → store through the doors: parking error, clearance, signs |
| `task/people_test.py` | a nurse crossing, a visitor coming towards the bed, a parked bed and a wheelchair, a nurse blocking a door |
| `task/mission_test.py` | a whole transport with a wrong-door fault: refused, re-routed, never in the wrong room |
| `task/evaluate.py` | random transports with random people walking and standing |

## 11. Results

**The targeted tests**, last run after the smoother driving and the LiDAR-only people check:

| Test | Result |
|---|---|
| `nav_test.py` | 4 / 4 rooms verified before entering, 0 views accepted for the wrong room; parking 5–7 cm; closest approach to anything 16 cm; localisation error 12 cm mean, 35 cm max; with nobody around, the LiDAR-only people check never fired |
| `people_test.py` | closest to a person while the bed moved 0.66–0.71 m; at most 0.32 m/s with a person within 1.5 m; closest to the parked bed and wheelchair 0.08–0.29 m over the last six runs, below the test's 0.15 m limit in two: the bed sometimes passes a parked bed (whose mattress overhangs the LiDAR plane) too close. Open |
| `mission_test.py` | sent to the CT's door instead of the MRI's: sign read, refused, re-routed; parking 6–7 cm in each room; patient on board from pick-up to handover |

**The evaluation** (`task/evaluate.py --missions 8 --seed 1`): eight transports with a random patient room and a
random examination. A quarter of them get a navigation fault: the first drive to one of the rooms goes to the
nearest other door. Six people walk the corridor network on random routes for the whole run, along lines 1.2–2.4 m
off the corridor centre, sometimes stopping. Two people stand by the walls, away from the doors, and move on every
1–2 minutes.

| Measure | Result |
|---|---|
| Transports completed | 8 / 8 (24 rooms entered), 509 s on average in simulated time |
| Wrong rooms entered | 0 |
| Signs accepted at a wrong door | 0 |
| Wrong doors refused | 2 of 2 faults; no right door refused |
| Parking error | 7–9 cm |
| Closest to a wall or equipment | 0.14 m |
| Fastest passing a standing person (beside the bed, within 1 m) | 0.31 m/s (0.80 m/s before the LiDAR-only check) |
| People within 0.3 m of the moving bed | 21, all closed by the person; none by the bed |
| Localisation error | up to 0.73 m |

What the numbers say:

- **The sign check holds.** Both faults put the bed in front of the wrong X-ray room's door. It read the other
  room's tag, refused, and drove on to the right door.
- **People walk into the bed, not the other way round.** The actors walk their script blindly and never step aside.
  The bed stops or creeps for them (at most 0.3 m/s), and they walk on into it. In all 21 cases the person closed
  most of the gap. In the evaluation before the last fixes the bed closed 1–2 itself, a corner swinging towards a
  walker the camera had not seen and backing out of a room as a walker crossed behind; since moving LiDAR-only
  people get the 0.5 m ring too, none.
- **Caution costs a little time.** The bed went at walking pace because of someone beside it for about a quarter
  of the run (1030 s of LiDAR-only slow-downs, twice as long as before people who drop out of the scan were
  remembered), and transports took 509 s instead of 489 s.
- **Localisation is the weak part with people around.** With six walkers around the LiDAR, the AMCL error reached
  0.73 m. It does not reach the parking: the bed parks against the door it sees, not a map position, so the
  parking error stays at 7–9 cm.

**What the evaluation found and fixed:**

- **The bed passed people standing beside it at 0.8 m/s.** The speed limit came only from people the front camera
  had seen. Someone who walked up from behind, or stopped beside the bed while it stood, was never seen. The LiDAR
  now slows the bed on its own for anything leg-sized and unmapped within 1.6 m (section 8); since then, 0.30 m/s.
- **Under load the people guard went blind without knowing it.** In one run the bed passed a walker who had stopped
  0.6 m beside it at 0.81 m/s. The guard had seen them once, then read camera frames and scans that were too old
  and showed nobody, and released the limit. A repeat of the scene under light load held 0.3 m/s. Now a frame
  older than 0.6 s or a scan older than 0.5 s counts as blind (0.3 m/s); in the final evaluation it never was.
- **The turn to face a door stopped 40° short.** The turn gave up as soon as odometry looked a second old, and the
  sign reading during the turn (a 1280 × 720 frame every 0.25 s, on the same thread) caused such gaps under load.
  The bed then faced the wall beside the door, could not find the door and called staff. Now the turn holds still
  through a gap and goes on; it gives up only after 3 s without odometry.
- **A person track latched onto the door.** The guard follows a person beside the bed on any compact unmapped
  LiDAR cluster, and one such track stayed on a door leaf or fixture for a minute. Its 0.5 m ring made the space
  round the bed look occupied, and the bed shuffled in front of room 36 for 200 s and gave up. A track that has
  not moved 0.5 m in 8 s is now dropped.

- **The bed backed out of a room into people crossing behind it.** The camera looks into the room, so only the
  LiDAR sees the corridor, and the rear stop zone reached only 0.35 m behind the head end. It now reaches 0.8 m.
- **The bed failed to back out of the X-ray room (02).** From inside, the open door leaves made the detected door
  gap look a few centimetres off-centre. The door pass then judged the parked bed "off the axis", backed off deeper
  into the room, and turned. Turned by 8°, the longer rear zone took in the door jamb. Now the bed backs out along
  the axis it came in by, and it lines up within 4.6° before driving.
- **The first walker scripts were unrealistic.** Some walkers walked straight down the corridor centre line, where
  any bed drives, which no person in a hospital does when a bed comes. They now keep to one side.


## 12. Limitations

- **Simulation only.** The people are scripted actors and do not react to the bed. The patient transfer is staff
  pressing "ok", not sensing the patient.
- **The cameras look forward and back, not sideways.** Right beside the bed, people are followed on the LiDAR once
  a camera has seen them. Someone only the LiDAR has seen gets the 0.3 m/s limit from the LiDAR-only check, and the
  0.5 m ring once they have moved 0.8 m. Anything leg-sized and unmapped right beside the bed (a wheelchair) slows
  it the same way; ahead or behind, a camera's clear view with no person in it rules it out.
- **The LiDAR plane is 0.4 m up.** Obstacles entirely above or below it (a table top, a parked bed) reach the
  costmaps through the depth camera, but only in front of the bed, and not the collision monitor (its stops are
  LiDAR and people only). In the people test the bed has passed the parked bed as close as 0.08 m.
- **One floor, open doors.** Lifts and doors that open on request are not modelled.
- **Localisation with people around.** With six walkers around the LiDAR, AMCL was off by up to 0.73 m. Parking does
  not depend on it (the bed parks against the door it sees), but Nav2's corridor goals do.
- **Corridor network:** Nav2 plans only in the corridors, and every room is entered and left through the same
  door, which fits treatment rooms but not a ward with a through-passage.
