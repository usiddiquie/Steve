# Work summary: imitation learning for pick and place on Steve

Steve is a Neobotix MPO-700 base with a UR5e arm and a Robotiq 2F-85 gripper, simulated in Isaac Sim 5.1 /
Isaac Lab 2.3. The goal: collect demonstrations with a scripted whole-body expert (cuRobo MPC), then train a
flow-matching imitation policy on them and run it closed loop. Details, commands and all numbers are in the
[README](../README.md).

## Pipeline

| step | what | where |
|---|---|---|
| Scene | 5 x 5 m room, pick table and place table, red 5 cm cube; cube pose and robot start randomised per seed, fixed place pose | `envs/pick_place_scene.py`, `envs/pick_place_env_cfg.py` |
| Expert | cuRobo whole-body MPC (base + arm): approach, grasp, lift, carry, place, release, retreat; 30/30 in the single-env demo | `planning/whole_body_pick_place.py`, `scripts/pick_place_demo.py` |
| Gripper | URDF mimic joints imported as driven joints, fingers coupled like the real gripper (fixed the pads folding back) | `mdp/actions.py`, `robots/gripper.py` |
| Parallel expert | 64 sub-envs in one Isaac Sim process, one MPC per sub-env over 4 planner processes under CUDA MPS; crashed planners restart | `collect/parallel.py`, `planning/client.py`, `planning/mps.py` |
| Dataset | every expert step at 30 Hz: full state, observations, actions, expert command; one HDF5 file per episode, resumable | `scripts/collect_expert.py`, `collect/dataset.py` |
| Render pass | wrist RGB-D (128 x 128) from the recorded states at 10 Hz, tiled camera, no physics | `scripts/render_dataset.py` |
| Cube masks | Grounding DINO finds the cube in the wrist RGB, SAM 2 tracks it (causal, as on the robot); the renderer's true masks to measure them | `perception/tracker.py`, `scripts/segment_dataset.py`, `scripts/mask_report.py` |
| Policy | 2 observation steps of wrist RGB-D + robot state (no privileged state) -> 16-step chunks of base twist, relative arm targets, gripper; ResNet-18 (GroupNorm) + conditional 1D U-Net, flow matching, 10 Euler steps | `policy/data.py`, `policy/model.py`, `scripts/train_fm.py` |
| Evaluation | closed loop on held-out seeds (10000+), 8 of 16 steps executed, 50 episodes in parallel | `policy/rollout.py`, `scripts/eval_policy.py` |

## Numbers

- Expert throughput: ~760 episodes/h with 64 envs and 4 MPS servers (~110/h with one env); 1.9 % of seeds fail
  and are left out.
- Dataset `pick_place_v1`: 1000 episodes collected in 80 min (plus 9 min for the first 100), rendered in ~12 min;
  7.2 MB per episode.
- Training: 25-28 steps/s on an RTX 4080 SUPER; 100 episodes fit on the GPU, 1000 are kept in RAM.
- Policy on 100 episodes (`v1_100ep`): 7/10 on seeds it trained on, 0-2/50 on held-out seeds. It reproduces
  its demonstrations but misses the cube on new seeds and never recovers.
- Policy on 1000 episodes (`v1_1000ep`, 200k steps, 2 h): **16/50 on held-out seeds** (150k and 200k
  checkpoints), placed 4-5 mm off the target; validation error close to training error. Once the cube is lifted
  it is placed in 16 of 21 episodes; 29 of 50 never lift it, and lifting takes ~2x as long as the expert's.
  Outcomes vary between runs, so 16/50 is good to about +-7.
- Cube masks (Grounding DINO + SAM 2) on all 1000 episodes: IoU 0.92 with the true masks, never lost once found,
  1 wrong frame; first mask 0.1 s (median) after the cube comes into view. ~2.2 h for the dataset.

## Findings

- The RTX renderer accumulates lighting over frames, so the render pass renders every 30 Hz row (keeping every
  third) to give images the same history as a live env.
- The planner MPC is GPU-bound: separate processes only overlap on the GPU under CUDA MPS (~1.6x).
- The detector's best box is not always the object: with the cube far away it was the table or the gripper in 15 %
  of episodes. A size limit (box or mask over 10 % of the image) fixed all of them.
- Flow-matching validation loss does not pick checkpoints; closed-loop success does.
- With 95 demonstrations the policy memorises (7/10 on training seeds, 0-2/50 on new ones); with 980 it
  generalises (16/50). The grasp is the bottleneck now.

## Next

1. The grasp: demonstrations with perturbed execution near the cube so recoveries are shown (DART), and / or
   more demonstrations.
2. More evaluation episodes (or repeats) to tell checkpoints and changes apart.
3. Sim-to-real (in progress): policy on depth + cube mask instead of RGB-D, then closed loop with live masks.
