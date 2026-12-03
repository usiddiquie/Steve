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
- Policy on 1000 episodes (`v1_1000ep`, 200k steps): validation error close to training error (no over-fitting);
  closed-loop evaluation in progress.

## Findings

- The RTX renderer accumulates lighting over frames, so the render pass renders every 30 Hz row (keeping every
  third) to give images the same history as a live env.
- The planner MPC is GPU-bound: separate processes only overlap on the GPU under CUDA MPS (~1.6x).
- Flow-matching validation loss does not pick checkpoints; closed-loop success does.
- With 95 demonstrations the policy memorises; more data is the first lever, then demonstrations with perturbed
  execution so recoveries are shown (DART).

## Next

1. Closed-loop results of the 1000-episode policy.
2. If held-out success is still low: perturbed demonstrations.
3. Later: base response model and real-robot interfaces (sim-to-real).
