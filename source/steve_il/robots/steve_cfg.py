"""Isaac Lab articulation config for Steve (requires a running Isaac Sim app to import).

``STEVE_HOLONOMIC_CFG``: the robot on a virtual x / y / yaw base welded to the world. The base joints are
velocity-driven (``HolonomicBaseVelocityAction``), the arm joints position-driven, and the gripper is driven per
finger by ``MimicGripperPositionAction`` (``GRIPPER_DRIVEN`` / ``GRIPPER_FOLLOWERS``). Casters and wheels stay in
the model for collision and looks; they are held still and do not drive the robot.

Gains are first-pass values: they hold pose and track joint targets but are not tuned further.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from steve_il import HOLONOMIC_USD_PATH
from steve_il.robots import steve_names as n

# Gripper (see MimicGripperPositionAction): the two outer knuckles are driven: a soft squeeze towards the command
# (GRIPPER_SQUEEZE) and a stiff pull keeping the fingers symmetric (their actuator stiffness, GRIPPER_STIFFNESS);
# the inner-finger joints hold the pads parallel to the palm; the inner knuckles just follow.
# 4 Nm/rad let a 0.1 kg cube creep out of the (parallel) pads while carried; 15 holds it within ~1 mm
GRIPPER_SQUEEZE = 15.0  # [Nm/rad] squeeze per rad of (command - mean finger angle)
GRIPPER_STIFFNESS = 1000.0  # [Nm/rad] outer knuckles: finger against finger (the real fingers share one motor)
GRIPPER_DAMPING = 2.0
GRIPPER_INNER_FINGER_STIFFNESS = 300.0
GRIPPER_INNER_FINGER_DAMPING = 15.0
GRIPPER_KNUCKLE_STIFFNESS = 20.0
GRIPPER_KNUCKLE_DAMPING = 1.0
GRIPPER_DRIVEN = (n.GRIPPER_DRIVEN_JOINT, "right_outer_knuckle_joint")
# follower -> (outer knuckle of the same side, multiplier); multipliers are the URDF mimic values
GRIPPER_FOLLOWERS = {
    "left_inner_finger_joint": (n.GRIPPER_DRIVEN_JOINT, n.GRIPPER_MIMIC_JOINTS["left_inner_finger_joint"]),
    "left_inner_knuckle_joint": (n.GRIPPER_DRIVEN_JOINT, n.GRIPPER_MIMIC_JOINTS["left_inner_knuckle_joint"]),
    "right_inner_finger_joint": ("right_outer_knuckle_joint", n.GRIPPER_MIMIC_JOINTS["right_inner_finger_joint"]),
    "right_inner_knuckle_joint": ("right_outer_knuckle_joint", n.GRIPPER_MIMIC_JOINTS["right_inner_knuckle_joint"]),
}


def _spawn(usd_path, disable_gravity: bool = False) -> sim_utils.UsdFileCfg:
    return sim_utils.UsdFileCfg(
        usd_path=str(usd_path),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=disable_gravity,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
        ),
    )


def _joint_pos(arm=n.ARM_READY) -> dict[str, float]:
    return {
        **dict(zip(n.ARM_JOINTS, arm)),
        n.GRIPPER_DRIVEN_JOINT: 0.0,
        **{j: 0.0 for j in n.GRIPPER_MIMIC_JOINTS},
        **{j: 0.0 for j in n.CASTER_JOINTS},
        **{j: 0.0 for j in n.WHEEL_JOINTS},
    }


def _actuators() -> dict[str, ImplicitActuatorCfg]:
    return {
        "arm_big": ImplicitActuatorCfg(
            joint_names_expr=list(n.ARM_JOINTS[:3]), stiffness=1500.0, damping=150.0
        ),
        "arm_wrist": ImplicitActuatorCfg(
            joint_names_expr=list(n.ARM_JOINTS[3:]), stiffness=300.0, damping=30.0
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=list(GRIPPER_DRIVEN), stiffness=GRIPPER_STIFFNESS, damping=GRIPPER_DAMPING
        ),
        "gripper_mimic": ImplicitActuatorCfg(  # the inner-finger joints
            joint_names_expr=[j for j in GRIPPER_FOLLOWERS if "finger" in j],
            stiffness=GRIPPER_INNER_FINGER_STIFFNESS,
            damping=GRIPPER_INNER_FINGER_DAMPING,
        ),
        "casters": ImplicitActuatorCfg(
            joint_names_expr=list(n.CASTER_JOINTS), stiffness=400.0, damping=40.0
        ),
        # velocity-controlled: stiffness 0, target = rad/s (zero target brakes the wheels)
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=list(n.WHEEL_JOINTS), stiffness=0.0, damping=50.0
        ),
        # velocity drive (stiffness 0): target velocity -> force via damping, saturating at the effort limit.
        # Same structure as Isaac Lab's Ridgeback-Franka base.
        "base_planar": ImplicitActuatorCfg(
            joint_names_expr=list(n.BASE_PLANAR_JOINTS),
            effort_limit_sim=10000.0,
            velocity_limit_sim=5.0,
            stiffness=0.0,
            damping=1.0e5,
        ),
        "gripper_knuckles": ImplicitActuatorCfg(
            joint_names_expr=[j for j in GRIPPER_FOLLOWERS if "knuckle" in j],
            stiffness=GRIPPER_KNUCKLE_STIFFNESS,
            damping=GRIPPER_KNUCKLE_DAMPING,
        ),
    }


STEVE_HOLONOMIC_CFG = ArticulationCfg(
    # Gravity is off for the robot's own links: a real UR5e holds position exactly (its controller
    # compensates gravity), whereas a plain PD joint would sag ~1 cm. Payload (grasped objects)
    # still has its own gravity. The base is kinematic (virtual joints), so it is unaffected.
    spawn=_spawn(HOLONOMIC_USD_PATH, disable_gravity=True),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={**_joint_pos(), **{j: 0.0 for j in n.BASE_PLANAR_JOINTS}},
    ),
    actuators=_actuators(),
)
