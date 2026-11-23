# Camera placement guide

Puts the two cameras back where they were in an earlier session, or where you plan
them to be, so recordings stay comparable without recalibrating from scratch. It
tracks a calibration board live in each camera, works out where that camera is
relative to the floor origin, and tells you how to move it.

Live Capture tab → start the preview → **📐 Camera placement**. While the panel is
open the cameras run full frame (the calibration's intrinsics are for the full
sensor). Tracking runs about 5 times a second.

## What you see

- **Solid outline**: the board as the camera sees it now (green = origin board,
  yellow = reference board).
- **Dashed outline (ghost)**: where that board must appear when the camera is in
  the target position (cyan = origin board, pink = reference board). Move the camera
  until the solid outline sits on the ghost. If the ghost is off-screen, an arrow
  points toward it.
- **Top line and border**: the instruction, e.g. `move 3.2 cm right, 1.0 cm up ·
  pan left 2.1°`, in the camera's own directions (right / up / forward as seen
  through the camera; pan = turn left/right, tilt = up/down, roll = rotate about the
  lens axis). The border turns green within the tolerance (default 1 cm and 0.5°).
- **Guidance panel**: the same per camera, and **Right vs left**: the error of the
  right camera relative to the left one (needs a board both cameras see).
- **Readout tables**: one for the origin board, one for the reference board, a row
  per camera, filled only while that camera sees that board: azimuth (around the
  board's normal, 0° = its long side), elevation (above the board plane), distance
  to the board centre, height above the board plane, tilt, roll, and "aim off" (how
  far the board centre is from the image centre). Hover a column title for its
  definition.

## Targets

| Target | Where the cameras should be |
|---|---|
| This calibration's placement | where they were when the calibration was made. Needs its world frame (Calibration Mode → *Set coordinate system*). Without one, only Right vs left is checked. |
| Another calibration… | the same, from an older `calibration.yml` |
| Saved placement file… | a `placement.yml` saved with **Save current placement…** |
| Look at the origin | per camera: azimuth around the origin (0° = board's long side, +X), tilt (looking down), distance, and the height of the aim point above the origin; the horizon is level. **Fill from cameras** sets them to where the cameras are now, so you can keep that as the target or adjust it (e.g. tilt +5°). |

The guide uses the intrinsics of the calibration chosen at the top of the panel
(default: the project's `calibration.yml`). The origin board comes from the
placement file, else the calibration's world frame, else the Calibration Mode board
settings.

## Set origin here

**Set origin here (save to calibration)** makes the origin board, where it lies now,
the world origin of the calibration file: the same as Calibration Mode → *Set
coordinate system*, without leaving the guide. It analyses 12 frames (ChArUco seen
by both cameras gives a stereo fit; otherwise single-camera poses are voted), saves
`world_frame` to the calibration, and the Reconstruction tab and Live Pose pick it
up. With the target "This calibration's placement", the target then becomes where
the cameras are now.

## Typical session

1. After calibrating and setting the coordinate system, open the guide and press
   **Save current placement…** (it averages about a second of poses) →
   `<project>/placement.yml`.
2. Next session: lay the origin board at the same spot, open the guide, choose
   **Saved placement file…** (or the old calibration), and move each camera until
   its line turns green.
3. Recalibrate if you need the best accuracy; the guide gets you back to the same
   views, so the new calibration matches the old setup.

## Reference board (when the floor board is hard to see)

A board lying on the floor is seen at a grazing angle and is hard to detect. Tick
**Use a reference board** and place a second board anywhere both cameras see it well,
e.g. standing up behind the floor board.

- **Same dictionary is fine** when the boards have different square counts (e.g. a
  7×5 floor board and a 5×4 reference board, both `DICT_4X4_50`). Boards printed with
  OpenCV number their markers from 0, so both carry the same marker ids; BatPose
  detects the markers once, groups the ones that sit together, and gives each group
  to the board whose layout fits it. Keep the two boards from touching in the image.
  Boards with the same dictionary **and** the same squares cannot be told apart (the
  panel says so); a different dictionary always works.
- **Anchor reference board**: with one camera seeing both boards, hold still while
  it collects 15 views. From then on the reference board alone gives each camera's
  position relative to the origin. It must not move afterwards; anchor again if it
  does (the anchor is per session).
- Without an anchor, the reference board still checks the right camera relative to
  the left one (Right vs left), with a ghost in the right view.

## Notes

- Accuracy depends on how large and sharp the board is in the image: a board that
  fills a good part of the view gives millimetre-level positions; a small, oblique
  floor board gives centimetres. Prefer ChArUco boards; a plain chessboard can be
  read 180° turned, which the guide resolves from the previous frame.
- `placement.yml` stores `T_world_cam1/2` (4×4, camera → world, metres), the
  left→right transform, the board configurations, the camera serials and the
  source calibration.
