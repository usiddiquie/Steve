# Steve

Steve (Neobotix MPO-700 base + UR5e + Robotiq 2F-85) in Isaac Lab. A scripted expert with privileged information
(cuRobo whole-body MPC) moves base and arm together in simulation; its demonstrations will train a whole-body policy
that runs on the real robot.

Started from the `steve_il` project (branch `whole-body-wip` plus the uncommitted base response model), keeping only
what the whole-body pipeline needs. `steve_il/` next to this README is the old project, ignored by git and kept
for reference.

**Status.** The expert picks a cube from a table while driving up to it, in Isaac Sim, against a randomised model
of the swerve base. Not yet: the policy interface (relative arm joint targets), recording demonstrations, training.

## Setup
Isaac Sim 5.1, Isaac Lab 2.3, [cuRobo](https://github.com/NVlabs/curobo) v2 at commit `78fd485` (main, 2026-09-10;
the tag `v0.8.0` lacks `MotionPlannerCfg.create(interpolation_dt=...)`), an NVIDIA GPU.

On this machine: `~/isaac/envs/steve_curobo` is a venv on top of `~/isaac/envs/env_a2world` (Isaac Sim / Isaac Lab /
torch) with only cuRobo installed in it. Do not install into `env_a2world`; it belongs to another project. Run
Isaac Sim pinned to cores 16-31 (`~/isaac/env.sh`).
```bash
export OMNI_KIT_ACCEPT_EULA=YES
PY="taskset -c 16-31 $HOME/isaac/envs/steve_curobo/bin/python"

# how steve_curobo was made (once)
~/isaac/envs/env_a2world/bin/python -m venv --system-site-packages ~/isaac/envs/steve_curobo
git clone https://github.com/NVlabs/curobo ~/isaac/src/curobo_steve && git -C ~/isaac/src/curobo_steve checkout 78fd485
$PY -m pip install ~/isaac/src/curobo_steve   # kernels are compiled at run time (warp), no nvcc needed
$PY -m pip install websockets==12.0           # cuRobo's viser pulls a newer one, which breaks Isaac Sim

$PY scripts/convert_urdf.py --headless        # once: builds assets/steve/usd/holonomic/ (not committed)
```
cuRobo cannot run inside the Isaac Sim process (Kit loads its own warp, cuRobo needs a newer one), so the scripts
start it as a separate process (`planning/server.py`) and talk to it over a Unix socket (`planning/client.py`). Its
output goes to `logs/planner_server.log`. The first start compiles kernels (~1 min).

## Run
```bash
python3 -m unittest discover -s tests -v       # URDF / planning checks; the base model tests skip without torch
$PY -m unittest discover -s tests -v           # everything (144 tests), no Isaac Sim or GPU needed

$PY scripts/base_response_check.py --headless  # base model in Isaac Sim, 16 random bases; plot in logs/

$PY scripts/whole_body_demo.py --headless --episodes 3                        # MP4s in logs/videos/
$PY scripts/whole_body_demo.py --headless --episodes 30 --no-video            # pass / fail only
$PY scripts/whole_body_demo.py --headless --episodes 30 --no-video --base ideal
$PY scripts/whole_body_demo.py --headless --episodes 1 --seed 7 --max-time 60 # replay one episode
$PY scripts/whole_body_demo.py --episodes 1 --seed 7                          # watch it in the viewer
$PY scripts/pick_place_demo.py --headless --episodes 3               # pick and place: overview + wrist RGB-D videos
$PY scripts/pick_place_demo.py --headless --episodes 30 --no-video   # pass / fail, phase times, base speeds
$PY scripts/expert_throughput.py --headless --envs 64 --servers 4    # parallel expert episodes per hour (~13 min)
$PY scripts/collect_expert.py --headless --episodes 100              # expert dataset -> data/pick_place_v1/ (resumable)
$PY scripts/render_dataset.py --headless --video 3                   # wrist RGB-D images into it, 10 Hz (resumable)
$PY scripts/segment_dataset.py --shard 0/3 & ...                     # cube masks: Grounding DINO + SAM 2 (no Isaac)
$PY scripts/render_dataset.py --headless --gt-mask                   # the cube's true masks, to measure them against
$PY scripts/mask_report.py                                           # mask quality vs the true masks
$PY scripts/show_masks.py                                           # look at them: videos + image grids in logs/masks/
$PY scripts/train_fm.py --name v1                                    # flow-matching policy -> outputs/fm/v1/ (~70 min)
$PY scripts/eval_policy.py --headless --run outputs/fm/v1 --ckpt 30000 100000   # closed loop, 50 held-out seeds
$PY scripts/eval_policy.py --headless --run outputs/fm/v1 --ckpt 100000 --episodes 3 --envs 3 --video 3

# pick and lift (the first real-robot experiment)
$PY scripts/pick_lift_start_pose.py                                  # start arm joints + what the camera sees (no Isaac)
$PY scripts/pick_lift_demo.py --headless --envs 8 --episodes 16      # expert, videos + start images in logs/pick_lift/
$PY scripts/collect_expert.py --headless --task pick_lift --episodes 1000   # -> data/pick_lift_v1/
$PY scripts/twin_check.py --headless --views <real captures>/twin/views.json # real wrist views vs the same in Isaac
$PY scripts/render_dataset.py --headless --data data/pick_lift_v1          # D435i images, 128 x 96
$PY scripts/train_fm.py --data data/pick_lift_v1 --name pick_lift_v1     # crop 88 x 116, colour jitter, depth >= 155 mm
$PY scripts/eval_policy.py --headless --run outputs/fm/pick_lift_v1 --ckpt 80000   # closed loop in sim, 50 seeds
$PY scripts/serve_policy.py --run outputs/fm/pick_lift_v1 --ckpt 80000   # the policy for the real robot (port 5555)
ssh -R 5555:127.0.0.1:5555 steve                                          # then on the robot, next to real/wire.py:
  python3 policy_bridge.py --dry          # observe + ask, move nothing;  python3 policy_bridge.py --log RUN_DIR

# only when the robot description or the base limits change
python3 tools/make_holonomic_urdf.py                 # steve_minimal.urdf -> steve_holonomic.urdf
python3 tools/make_whole_body_planning_urdf.py       # steve_holonomic.urdf -> steve_whole_body_planning.urdf
PYTHONPATH=<dir with websockets>=13> $PY tools/build_curobo_robot.py   # -> curobo/steve_whole_body.yml (GPU);
                                                     # fits only new links (--keep-spheres none: all)
```

## Layout
```
assets/steve/      urdf/  steve_minimal (the robot), steve_holonomic (+ virtual x/y/yaw base, simulated),
                          steve_whole_body_planning (cuRobo's 9-joint model)
                   curobo/steve_whole_body.yml (collision spheres, limits), meshes/, README.md (URDF provenance)
source/steve_il/
  robots/          steve_names (joint / link names, poses), steve_cfg (Isaac Lab articulation), gripper,
                   base_limits, base_response (swerve base response model, pure torch), wrist_camera (RGB-D
                   cameras: intrinsics + mount; the D405-like one of pick_place, the real D435i)
  mdp/             actions (base twist -> virtual joints via the response model; gripper), observations
  envs/            steve_env_cfg (robot alone, action layout), whole_body_pick_env_cfg (table + cube),
                   pick_place_env_cfg (room; policy / privileged observations; wrist and video cameras),
                   whole_body_scene (sizes and scenario sampler, plain numpy), pick_place_scene (room, two tables,
                   fixed place pose, sampler; plain numpy), pick_lift_scene / pick_lift_env_cfg (one table, the
                   robot next to it, base still; the measured numbers of the real setup)
  planning/        whole_body_mpc (cuRobo MPC), whole_body_control (task logic, numpy), whole_body_pick (expert),
                   whole_body_pick_place (expert: pick, carry, place),
                   grasps, geometry, world, server / client (the cuRobo processes; ExpertPool), mps (CUDA MPS)
  collect/         tasks (pick_place / pick_lift: scenario, expert, success), episode (one expert episode:
                   gripper schedule, success check; numpy), parallel (N sub-envs,
                   each running its own episodes, one controller each; records them), dataset (HDF5 episodes,
                   index, resumable seeds)
  perception/      tracker (Grounding DINO finds the cube from a prompt, SAM 2 tracks it; causal, many streams)
  policy/          data (10 Hz samples from the dataset, normalisers), model (RGB-D ResNet-18 + 1D U-Net, flow matching),
                   rollout (10 Hz chunks -> 30 Hz env actions, gripper driver, episode judge; numpy)
scripts/           convert_urdf, base_response_check, whole_body_demo, pick_place_demo, expert_throughput,
                   collect_expert, render_dataset, segment_dataset, mask_report, show_masks, train_fm, eval_policy,
                   pick_lift_start_pose, pick_lift_demo
tools/             derive the URDFs and the cuRobo model
tests/             test_urdf, test_planning, test_base_response, test_pick_place_scene, test_wrist_camera, test_collect,
                   test_policy, test_perception, test_pick_lift_scene
```

## How it fits together
- **Robot model** (`assets/steve/`). Matched to the real robot on 2026-12-15: the arm mounted turned 90 deg, its
  factory calibration, the DROID wrist-camera mount (gripper 9.5 mm further out, and 4 mm along -x of tool0 as
  measured) and the D435i at its calibrated pose; tool0, the gripper and the camera frame equal the real robot's
  description exactly. Details in `assets/steve/README.md`.
  Everything before that commit (the pick-place datasets and policies) used the old model.
- **Pick and lift** (`envs/pick_lift_scene.py`, `envs/pick_lift_env_cfg.py`, task `pick_lift` in
  `collect/tasks.py`): the first real-robot experiment. Steve stands at a large table (its footprint 5-15 cm from
  the edge at the closest point, so base_link 0.40-0.56 m; anywhere +-0.30 m along it, turned +-15 deg), the arm
  starts in a fixed pose with the TCP 0.75 m ahead and 0.30 m above the table, tool down, fingers closing along the
  base's y axis: the real arm's home view (the image's bottom towards the robot, the cabinet's edge in it) from the
  same wrist configuration, at most 15 deg per joint from that home pose. The cube is put within +-8 x +-10 cm of the
  table point the camera sees at row 170 of 480 (above the fingers: in view and clear of them in ~96% of the starts),
  any heading; the table top is the measured 0.717 m +-1 cm. The cube is the real one: 5 cm, green top,
  white sides (`envs/two_tone_cube.py`), 10 g until weighed; the detector's prompt for this task is "a green cube."
  (it found the real cube in all 15 real wrist images). The
  expert is the pick expert with the base held still (no comfort term, base hold on all the way; the env gets a zero
  base twist), the grasp with the least wrist turn from the start (`nearest_grasp`), and a 30.5 cm (12 in) lift;
  success: the cube ends 25 cm or more above where it rested. 16/16 in the demo, ~14 s per episode. Every number of the real setup (table, base footprint, cube) is in the first block
  of `pick_lift_scene.py` (only the cube's mass is still a guess); `scripts/pick_lift_start_pose.py` gives the start
  joints (`ARM_START`, also the real robot's start pose) and the cube region's centre (`CUBE_REGION_XY`) for them.
  The camera is `wrist_camera.D435I`: the real D435i's 640 x 480 colour intrinsics (factory calibration,
  55.8 x 43.4 deg) resized to 128 x 96 (the depth is aligned to the colour stream on the robot), at the mount
  calibrated on the robot on 2026-12-15 (the `droid_d435i` frame of the URDF: gripper's -y side, 8.7 cm out, tilted
  21.8 deg towards the approach axis); no depth closer than 0.155 m (the nearest valid depth in every real capture).
  The fingers are low in the image as on the robot (the -x finger in view, the +x one at the right edge). From the
  start pose the cube region's centre is 0.45 m from the camera. **Checked on the robot** (2026-12-15): the real arm
  moved from home to `ARM_START` and back; its capture rendered in Isaac (`twin_check.py` with RealSteve's
  `twin/views_start.json`): table depth real - sim -1.0 mm median, cube outline IoU 0.82, fingers and cabinet edge
  where the sim has them.
- **Twin check** (`scripts/twin_check.py`). The real wrist-camera views of the 2026-12-15 calibration (arm joints,
  colour, depth aligned to it; table and cube measured from them, RealSteve `robot_reference/.../twin_scene.py`)
  rendered in Isaac with the same joints, table and cube at 640 x 480; compares depth on the table and the cube, the
  cube's outline, and writes real | sim | blend panels. Result (9 views): table depth real - sim median -0.4 .. +2.5
  mm (p10..p90 within -6.5 .. +8.3: the D435i's noise), cube outline IoU 0.73-0.89, its centre within 0-4.5 px of 640.
  The gripper is 13-20 px off in every view: in the real images it sits at (-4, +3, +1) mm in the camera frame
  relative to the model (a 3D shift of the rendered gripper surface matched to the real gripper's dark pixels). The
  table + cube calibration pins the camera's translation down only to a few mm (4 mm in any direction raises its
  rms from 4.77 to 4.85 mm), so the gripper is the better measure there; with the camera moved by that (5.1 mm, the
  rotation refitted: 0.46 deg) the gripper lines up (left 2 mm) and the table and cube agree as well
  (`--json-camera` with RealSteve's `twin/views_refined.json`). A test on the robot settled it the other way: the
  fingers centred a free cube 3.5-3.7 mm along -x of tool0 in two grasps 90 deg apart, and the same cube seen at two
  wrist angles agrees better with the committed camera than with the refined one. So the camera stays, and the gripper
  moved 4 mm along -x of tool0 in the model.
- **Pick-lift policy on the real robot** (`scripts/serve_policy.py` here, `real/policy_bridge.py` on the robot:
  the robot PC has no GPU or torch, this PC no ROS; they talk over an ssh tunnel, `real/wire.py`: length + npz).
  The bridge observes (colour 640 x 480 -> 128 x 96, area average; aligned depth, nearest; arm joints; the gripper
  reading), the server turns that into the policy's inputs as in sim (`gripper.sim_angle_from_real`, depth nearer
  than 155 mm dropped, centre crop, base terms zero) and answers with 8 steps of absolute arm targets and gripper
  closed. The bridge sends them as one joint trajectory (a point every 0.1 s, a smooth spline), observes at the last
  two steps and asks again: the arm pauses while the policy thinks, as time stands still in sim. Closing: close at
  20 N (the real gripper stops on the cube). It refuses to start unless the arm is within 0.02 rad of
  `ARM_START`, and stops on a target more than 0.9 rad from it or jumping more than 0.12 rad in 0.1 s.
- **Pick-lift images** match the real D435i: light 150 (the default 2500 overexposed everything), a neutral grey
  table and a bluish-green cube top, set from the twin-check views (table ~143 in both, cube top real (15, 53, 34),
  sim (13, 63, 36)); training jitters brightness 0.55-1.25, contrast 0.7-1.3 and each colour channel +-10 %.
- **Gripper reading, real vs sim** (`robots/gripper.py`: `sim_angle_from_real`, `real_command_from_sim`). The real
  gripper's "rad" (real_steve_gripper: the URCap count, linear, 0.7929 at 255) is not the simulated `finger_joint`:
  the same finger pose is ~1.2 x larger in the sim. Measured on the robot 2026-12-15 from the wrist images of a sweep
  of the count (finger outlines matched to the sim's, about +-0.02 rad); the fingers meet at count 229 = sim 0.8.
  For a policy on the robot: its gripper observation is `sim_angle_from_real(reading)`, its command
  `real_command_from_sim(action)` (the sim's squeeze target 0.75 is count 200; the real gripper stops on the object at
  its force). Holding the 5 cm cube the real fingers close ~4 mm further than the sim's (0.41 vs 0.37 in sim terms:
  soft pads, underactuated fingertips).
- **Simulated base.** The base moves on three velocity-driven virtual joints (x, y prismatic; yaw) under a
  world-welded anchor, like Isaac Lab's Ridgeback-Franka. The policy never sees them: it commands a body twist
  (vx, vy, wz).
- **Base response model** (`robots/base_response.py`). Sits between the twist command and the virtual joints:
  delay -> acceleration ramps -> each module steers towards its direction at a limited rate (or drives backwards) ->
  wheels push along where the modules point now -> wheel deadband / speed limit -> rigid-body fit = **wheel
  odometry** -> x gain error + noise = **true motion**. Every parameter is a range drawn per env at each reset;
  `BaseResponseCfg.nominal()` is one fixed plausible base, `.ideal()` the plain command + ramp. **No value is measured
  yet**: the command sequence of `scripts/base_response_check.py` is the test to repeat on the real base (mocap).
  Not modelled: the 5 cm castor offset, steering acceleration, base dynamics or contact (the virtual drive pushes
  with up to 10 kN; a blocked base keeps "driving" in its odometry).
- **Action** (`envs/steve_env_cfg.py`, dim 10): base twist 3 (normalised) | 6 absolute arm joint targets | finger
  angle. **Observations**: arm joints, gripper, TCP pose, true base pose / twist (privileged), wheel odometry.
- **Gripper** (Robotiq 2F-85, `mdp/actions.py`, `robots/steve_cfg.py`). The URDF's four-bar linkage is six joints, five
  of them `<mimic>`; they are imported as ordinary driven joints, not as PhysX mimic joints (those got no drive force:
  the pads folded back under a grasp). The action drives the two outer knuckles like the real gripper's one motor: a
  squeeze towards the command (15 Nm/rad) and a stiff pull (1000 Nm/rad) holding the fingers symmetric; the
  inner-finger joints keep the pads parallel. If an old USD is still in `assets/`, the action refuses to start:
  rerun `scripts/convert_urdf.py`.
- **Expert** (`planning/`). cuRobo's `ModelPredictiveControl` on 9 joints (virtual base + arm), world frame, one
  solve every 3 control steps (10 Hz, 2 s horizon), ~19 ms per solve; between solves the arm follows the plan's
  joint positions and the base gets the plan's velocity as a body twist. Task logic as functions of the measured
  state: grasp latched at the start, funnel goal that comes down as the gripper gets over the cube, cost weights
  that shift from "where to stand" to "hold the base, place the gripper", then close and lift 20 cm. Details and
  the cuRobo pitfalls are in the module docstrings.
- **Demo** (`scripts/whole_body_demo.py`). Every episode samples a cube and a base start pose from its seed and
  reseeds the base model with the same seed, so `--seed N --episodes 1` replays episode N. The gripper closes fast to
  just before contact, then slowly, while the expert holds still.
- **Pick and place** (`envs/pick_place_*`, `planning/whole_body_pick_place.py`, `scripts/pick_place_demo.py`). A 5 x 5 m
  room, the pick table at +y, the place table at -y (so no heading the expert needs is on the planner's +-pi yaw
  limit), the cube to a fixed pose on the place table. After the pick: measure where the cube sits in the hand, latch
  the TCP pose that puts it on the target; carry: a carrot pose runs ahead of the base towards a waypoint in front of
  the place table, the base is pulled to it (joint-target term on the base joints) and the TCP goal is a fixed pose
  relative to it, so the arm keeps one pose while the base drives; place through a funnel, open, retreat 10 cm.
  Ideal base. Wrist RGB-D camera (`robots/wrist_camera.py`) in the videos.
- **Parallel expert** (`collect/parallel.py`, `planning/client.ExpertPool`, `scripts/expert_throughput.py`). N sub-envs
  in one Isaac Sim process, each running its own episodes (reset on its own, then the next seed), one pick-place
  controller per sub-env, spread over K server processes. The cuRobo MPC is GPU-bound: one solve leaves most of the
  GPU idle, but without MPS solves of different processes never overlap, so 1 or 12 processes top out at the same
  rate; under a private CUDA MPS daemon (`planning/mps.py`, started and stopped by the pool) 4 processes do ~1.6x
  more. More servers than 4 add little. A server that errors, dies or hangs is restarted; the episodes it was running
  are aborted and their seeds run again.
- **Expert dataset** (`scripts/collect_expert.py`, `collect/dataset.py`). The parallel expert with recording on: every
  control step the expert acts in (30 Hz) stores all robot joint positions and velocities and the cube pose (enough
  to put the scene back into that state), every observation term, the action sent and the expert's command (phase,
  twist, arm target, grip, TCP, goal). One HDF5 file per successful episode (~0.4 MB, gzip),
  `data/pick_place_v1/episodes/seed_NNNNNN.h5`; `index.jsonl` has every seed's outcome, `meta.json` the joint order,
  action layout and the runs (commit, arguments). Running again with a larger `--episodes` skips finished seeds. No
  cameras: wrist images come from a render pass over the recorded states. Recording costs 0.3 ms per step.
- **Render pass** (`scripts/render_dataset.py`). No physics: 32 sub-envs each take an episode, every iteration writes
  each sub-env's next recorded state (all joints, cube) and renders once. Every 30 Hz row is rendered and every third
  kept (10 Hz, `render/wrist_rgb` uint8, `render/wrist_depth_mm` uint16, 0 = no hit), because the RTX renderer
  accumulates lighting over frames: a second render of the same state differs a little (RGB mean ~2-4 of 255, some
  edge pixels much more, in every anti-aliasing mode), so the images get the frame history a live env gives them
  (one render per control step; 15 frames of the first state for the settle). `--check` renders twice: the depth is
  identical (no lag). The wrist camera is a `TiledCamera` (all sub-envs in one render): ~12x faster than one camera
  per sub-env, the same depth, RGB a little noisier (faint ringing at the image edges), so the policy must see the
  tiled camera too.
- **Cube masks** (`perception/tracker.py`, `scripts/segment_dataset.py`), for the sim-to-real observation (depth +
  object mask, no RGB into the policy): made from the rendered RGB the way the real robot will make them, not taken
  from the renderer. Grounding DINO (tiny, prompt "a red cube.") runs on every frame until its best box scores 0.5
  (background boxes score ~0.3, the cube 0.6-0.9), then SAM 2.1 (small, bfloat16, streaming) tracks the cube from
  that box; 3 frames without a mask drop the track and the search starts again. A box or mask over 10 % of the
  image is not the cube (held in the gripper it covers at most 7 %): with the cube far away or not yet in view, the
  detector's best box was at times the table or the gripper (score 0.5-0.67), and SAM 2 then tracked that for the
  rest of the episode (150 of 1000 episodes; mean IoU 0.84 before this rule, 0.92 after). Causal (a frame's mask depends on
  it and earlier frames only), so the same code runs live. SAM 2's session keeps every frame and output; the tracker
  drops all but the 16 frames SAM 2 reads back (flat ~1.6 GB per stream set instead of ~12 MB more per frame).
  Many streams share the models: one detector batch for the searching ones, the image encoder in batches. Cost on
  the RTX 4080 SUPER: detector ~100 ms per image (the library's post-processing, which decodes the text of all 900
  boxes, cost 150 ms more and is skipped), SAM 2 ~24 ms per frame (encoder 11, memory + decoder 13). Stored as
  `render/wrist_mask` (+ `wrist_mask_state`: searching / detected / tracked) next to the images; settings in
  `masks.json`. `render_dataset.py --gt-mask` renders the cube's true mask (instance segmentation) at the kept rows
  into `render/wrist_mask_gt`, and re-renders the depth to check the replay (identical but for 1-4 silhouette-edge
  pixels per frame); `mask_report.py` compares the two. On all 1000 episodes (~304k frames, cube in view in 91 %):
  IoU with the true mask 0.92 (5th percentile 0.86; 0.90 while approaching, when the cube is small, 0.93-0.94
  around the grasp); in view without a mask 1.2 % of frames, all before the first detection, none lost after it;
  1 frame with a wrong mask and 33 masked with no cube in view; first mask 0.1 s after the cube comes into view
  (median; 95th percentile 1.8 s, max 5.3 s); every episode masked. The pass took ~2.2 h with three processes
  sharing the GPU (~12 frames/s each).
- **Flow-matching policy** (`policy/`, `scripts/train_fm.py`). 10 Hz; step j is recorded row 3j. Observation, 2
  steps: wrist RGB-D (depth clipped at 2 m; random 116 x 116 crop in training, centre crop otherwise) and the
  `obs/policy` state (arm joints, gripper joint, base x, y, sin / cos yaw in the room, odometry twist); no privileged
  state, no goal. Action chunk, 16 steps (8 executed): base twist as the env takes it (mean of the step's 3 rows),
  arm joint targets relative to the arm joints observed at the chunk start (the expert's target at the step's last
  row), gripper closed / open. Model (28.6 M parameters): ResNet-18 with GroupNorm on 4 channels, from scratch,
  spatial softmax (32 keypoints) -> 64 features per image; with the normalised state the condition of a 1D U-Net
  (128 / 256 / 512, FiLM) over the chunk; linear flow from noise, uniform t, 10 Euler steps. AdamW 1e-4, cosine,
  batch 64, EMA; the dataset lives on the GPU if it fits (100 episodes), else in RAM (1000 episodes: 24 GB) with
  whole frames gathered by a background thread and cropped on the GPU; 25-28 steps/s on the RTX 4080 SUPER either way. 5 episodes held
  out for the validation numbers; the checkpoint to keep is chosen by closed-loop success (eval).
- **Policy evaluation** (`scripts/eval_policy.py`, `policy/rollout.py`). Seeds from 10000 (never in the dataset), one
  episode per sub-env, all in one wave: reset, settle 0.5 s, the policy, settle 1 s. A chunk is sampled when the
  last one's 8 steps are used up; within a 10 Hz step the arm target moves linearly from the last target to the new
  one over the 3 control steps, the twist is held; gripper "closed" runs the expert's closing profile for the
  (fixed-size) cube, like a Robotiq given a speed. Live images go through the dataset's quantisation (depth in mm)
  and the centre crop; from a training seed's start state the live observation equals the dataset's (state exactly,
  RGB within the renderer's noise) and so do the sampled chunks. Ends: placed (expert's success test) and the
  gripper open for 1 s, the cube below the table top, or 60 s. Success: the expert's test with the gripper open.

## Results (seeds 0-29, `--headless --episodes 30 --no-video`)
| base | success | time to close (median / max) | TCP sideways at close (median / max) |
|---|---|---|---|
| `--base ideal` | 30/30 | 9.4 / 11.4 s | 2.0 / 5.2 mm |
| `--base random` | 29/30 | 12.8 / 29.6 s | 2.0 / 5.6 mm |

The failure (seed 7) ran out of the 30 s limit; replayed alone with `--max-time 60` it succeeds (closes at 21.8 s):
the expert is not deterministic between runs. Slow episodes have a large wheel deadband and a long delay (deadband
< 5 mm/s: median 11.2 s, >= 5 mm/s: 14.6 s): near the cube the MPC asks for base corrections the base ignores. The
expert does not know about the deadband or the delay yet.

Pick and place (`scripts/pick_place_demo.py --headless --episodes 30 --no-video`, ideal base, seeds 0-29): **30/30**.
Episode 30.6 s median (42.0 max): approach to close 9.9 s, carry 4.7 s, place to opening 7.8 s (medians). Cube on
the target within 2.5 mm median (5 max), 0.6 deg; in the hand (simulator's poses) it moves 0 mm median while carried
(20 max: an edge of the cube touching the table first while placing). The tool tilts up to 9 deg median (27 max) in
the carry. The carry drives the base at up to 0.8 m/s and 1.0 rad/s (the simulator's limits: 0.8 m/s per axis,
1.0 rad/s; the planner's own limits, 0.6 m/s and 0.75 rad/s, are soft and the carry's base pull goes past them).
1.2 s of wall clock per simulated second (one env, no cameras).

Parallel expert (`scripts/expert_throughput.py`, 5 min measured after 90 s, no cameras, no recording; RTX 4080 SUPER):

| envs | servers | MPS | per step: env.step / expert [ms] | env-s per wall-s | episodes / h | success | GPU memory |
|---|---|---|---|---|---|---|---|
| 8 | 4 | yes | 36 / 43 | 3.4 | 378 | 32/32 | 4.8 GB |
| 16 | 1 | no | 37 / 134 | 3.1 | 356 | 31/32 | 4.5 GB |
| 16 | 4 | yes | 37 / 85 | 4.4 | 496 | 46/48 | 5.6 GB |
| 16 | 8 | yes | 37 / 76 | 4.7 | 530 | 46/48 | 6.9 GB |
| 32 | 4 | yes | 39 / 154 | 5.5 | 622 | 57/58 | 7.1 GB |
| 64 | 4 | yes | 39 / 277 | 6.7 | 758 | 64/64 | 10.3 GB |

Dataset `pick_place_v1` (seeds 0-99): collected in 9 min with 64 envs on 4 servers, **100/100** successful,
episodes 30.3 s median (37.4 s max); rendered in 95 s (32 sub-envs, ~970 images/s); 7.2 MB per episode, 0.72 GB.

Policy `outputs/fm/v1_100ep` (`scripts/train_fm.py --name v1_100ep`: 95 train / 5 val episodes, 100k steps, 59 min).
Sampled chunks against the expert's over the 8 executed steps (EMA weights, centre crop):

| step | val FM loss | val base twist MAE | val arm MAE | val gripper | train FM loss | train arm MAE |
|---|---|---|---|---|---|---|
| 2k | 0.097 | 0.070 | 1.98 deg | 96.1 % | 0.070 | 1.72 deg |
| 10k | 0.083 | 0.054 | 1.48 deg | 97.1 % | 0.038 | 1.00 deg |
| 30k | 0.128 | 0.050 | 1.31 deg | 97.1 % | 0.021 | 0.46 deg |
| 100k | 0.283 | 0.052 | 1.27 deg | 97.7 % | 0.010 | 0.20 deg |

The val FM loss rises from 6k steps on while the sampled actions keep improving or hold: the loss also rewards
calibrated noise, the samples only the mode (as with Diffusion Policy, the validation loss does not pick the
checkpoint). Train errors are 6x below val: 95 episodes are few, so more data should help more than more steps.

Closed loop (`scripts/eval_policy.py`), policy `v1_100ep`:

| checkpoint | training seeds 0-9 | held-out seeds 10000-10049 | picked (held-out) |
|---|---|---|---|
| 10k | 0/10 | | |
| 30k | 0/10 | 2/50 | 3/50 |
| 60k | | 1/50 | 2/50 |
| 80k | | 0/50 | 0/50 |
| 100k | 7/10 (5-19 mm off, 26-31 s) | 0/50 | 1/50 |

It reproduces its demonstrations, not the task: on new seeds it drives to the pick table and reaches over it but
misses the cube, which then leaves the wrist camera's view; the demonstrations never show a recovery. (The cube is
not hidden from it: in the demonstrations it is in view from 2.4 s on, 74 % of the approach, median.) 95
demonstrations are too few.

Policy `v1_1000ep` (`--name v1_1000ep --steps 200000 --save-every 25000 --val-every 5000 --val-episodes 20`: 980 train
/ 20 val episodes, 200k steps in 122 min, data in RAM). Validation stays close to training (200k: val arm MAE 0.72
deg, train 0.54; gripper 99.1 %). Closed loop, held-out seeds 10000-10049:

| checkpoint | success | picked | successes: time, cube off target |
|---|---|---|---|
| 50k | 5/50 | 14/50 | 38.7 s, 9 mm |
| 100k | 13/50 | 17/50 | 39.2 s, 7 mm |
| 150k | 16/50 | 18/50 | 41.8 s, 5 mm |
| 200k | 16/50 | 21/50 | 39.2 s, 4 mm |

10x the demonstrations: 0-2/50 -> 16/50. The grasp is now the bottleneck: once the cube is lifted it is placed in
16 of 21 episodes (200k), but in 29 of 50 it never is, and lifting takes 25-29 s (median, successes) where the
expert's grasp is done by ~13 s: the policy hovers over the cube before it closes. Outcomes vary between runs
(other sub-env count: slightly different physics; other noise samples): seed 10003 failed in the 50-env run and
succeeded with 4 envs, so 16/50 is good to about +-7. Videos: `logs/videos/policy_v1_1000ep_ckpt_200000_seed1000*.mp4`.

env.step costs the same for 8 or 64 sub-envs; the expert is ~4.3 ms per sub-env and step at 64 (the servers together do ~230 expert
control steps per second). The failures (seeds 4 and 40 at 16 envs, 21 at 32) repeat exactly
with the same number of sub-envs: the cube slips in the pads while lifted (14 cm up at the carry start instead of
18) and drops in the carry. 16 envs on 4 servers without MPS crashed once in cuRobo (CUDA illegal memory access).

## Next
1. Expert aware of the base: hold the base near the grasp and let the arm correct, no commands inside the deadband.
2. Policy action: relative arm joint targets; a model of the arm interface (latency, interpolation) on the real UR5e.
3. Split policy observations (wrist camera, lidar, odometry) from the expert's privileged ones; record demos.
4. Measure the real base (step responses with mocap) and narrow the randomisation ranges.
