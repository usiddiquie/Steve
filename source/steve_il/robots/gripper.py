"""Robotiq 2F-85 closing geometry as simulated (pure python, no Isaac).

The pad centre distance as a function of the driven ``finger_joint`` angle was measured in the
simulator by ramping the finger target from 0 to 0.8 rad with nothing between the pads (the
four-bar linkage is six separate joints in the model, so there is no closed form to rely on). The pick
controller uses it to close quickly to just before the pads should touch an object of known width and
only then ramp slowly, so the object is not shoved: the finger target ramps (fast, then slowly) to ``GRIP_TARGET``;
with the squeeze gain of the outer knuckles (``steve_cfg.GRIPPER_SQUEEZE``) this holds the object with a roughly
constant force (see ``MimicGripperPositionAction``).
"""

from __future__ import annotations

import numpy as np

# finger_joint targets [rad]. The squeeze torque is gain * (target - angle), so a fixed, large target gives a roughly
# constant force whatever angle the fingers stop at
GRIP_OPEN = 0.0
GRIP_TARGET = 0.75  # while holding
GRIP_PRE_CLOSE = 0.15  # close quickly to this far before the expected contact angle ...
GRIP_CLOSE_RATE = 0.30  # [rad/s] ... then ramp the target this slowly up to GRIP_TARGET

# all joints of the closed, empty gripper with the target at GRIP_TARGET, as simulated
CLOSED_JOINTS = {"finger_joint": 0.748, "right_outer_knuckle_joint": 0.748, "left_inner_knuckle_joint": 0.748,
                 "right_inner_knuckle_joint": 0.748, "left_inner_finger_joint": -0.748, "right_inner_finger_joint": -0.748}

PAD_THICKNESS = 0.00635  # [m] box collider of the inner finger pads along the closing axis

# finger_joint [rad] -> distance between the two pad *centres* [m]
_THETA = np.array([0.0, 0.1067, 0.2133, 0.32, 0.4267, 0.5333, 0.64, 0.7467, 0.8])
_PAD_DISTANCE = np.array([0.0924, 0.0829, 0.0725, 0.0616, 0.0501, 0.0383, 0.0262, 0.0140, 0.0079])


def pad_distance(theta: float) -> float:
    """Distance between the pad centres [m] when ``finger_joint`` is at ``theta`` [rad] (unobstructed)."""
    return float(np.interp(theta, _THETA, _PAD_DISTANCE))


def finger_angle_for_width(width: float) -> float:
    """``finger_joint`` angle [rad] at which the pad faces touch an object of the given ``width`` [m]."""
    target = width + PAD_THICKNESS
    if not _PAD_DISTANCE[-1] <= target <= _PAD_DISTANCE[0]:
        raise ValueError(f"width {width:.3f} m is outside the gripper's range")
    return float(np.interp(target, _PAD_DISTANCE[::-1], _THETA[::-1]))

# --- the real gripper (measured 2026-12-15) ---------------------------------------------------------------------
# The real 2F-85 is driven through its URCap: position count 0 (open) .. 255, which real_steve_gripper reads and
# commands as REAL_CLOSED * count / 255 rad, linear in the count. The simulated finger_joint is not linear in the
# finger opening, so the two "rad" differ (the sim angle is ~1.2 x the real reading). Measured at the pick-lift start
# pose with nothing between the fingers: the real gripper stepped through the counts below and each wrist image's
# finger outline matched to the simulated one over finger_joint 0..0.8 (RealSteve robot_reference/2026-12-15/
# gripper_map; outline IoU 0.70-0.76 up to count 160, 0.61 at 200, about +-0.02 rad). The fingers meet at count 229
# (reading 0.712): the model's closed end, 0.8 (the outlines barely change past ~0.75, so counts 220-255 are left out).
# Holding the real 5 cm cube at 20 N the real gripper read 0.323 rad -> 0.41 here, while the simulated pads meet a 5 cm
# object at 0.37: once they touch, the real fingers close ~4 mm further (soft pads, underactuated fingertips).
REAL_CLOSED = 0.7929  # [rad] real_steve_gripper's reading at count 255
_REAL_COUNT = np.array([0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 229])
_REAL_READING = np.array([0.0093, 0.0622, 0.1244, 0.1866, 0.2488, 0.3109, 0.3731, 0.4353, 0.4975, 0.5597, 0.6219, 0.7121])
_SIM_THETA = np.array([0.020, 0.089, 0.165, 0.246, 0.321, 0.396, 0.470, 0.544, 0.616, 0.686, 0.749, 0.800])


def sim_angle_from_real(reading: float) -> float:
    """Real gripper reading [rad] (real_steve_gripper's joint_states) -> the simulated finger_joint angle [rad]."""
    return float(np.interp(reading, _REAL_READING, _SIM_THETA))


def real_command_from_sim(theta: float) -> float:
    """Simulated finger_joint command [rad] -> the real gripper's command [rad] (real_steve_gripper's gripper_cmd).
    Beyond the angle where the real fingers meet: fully closed. The real gripper stops on an object at its force
    setting, so a command past the object's width holds it, like the sim's squeeze target (GRIP_TARGET)."""
    if theta >= _SIM_THETA[-1]:
        return REAL_CLOSED
    return float(np.interp(theta, _SIM_THETA, _REAL_READING))
