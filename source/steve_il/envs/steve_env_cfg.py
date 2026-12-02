"""Base environment: Steve alone on a ground plane, with its controllers and observations.

Task environments (``whole_body_pick_env_cfg``) inherit from ``SteveEnvCfg`` and add objects, cameras, etc.

Timing: physics 120 Hz, control 30 Hz (decimation 4).

Action (dim ``ACTION_DIM`` = 10), see ``steve_il.mdp.actions``:
    [vx vy wz (normalised) | 6 absolute arm joint positions [rad], ``ARM_JOINTS`` order | finger_joint target [rad]]
    The gripper command is continuous (0 = open ... 0.8 = closed) and drives all six Robotiq joints, so a
    controller can close it slowly and with a force set by the gripper gain * (target - contact angle).
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

import steve_il.mdp as mdp
from steve_il.robots import base_limits as lim
from steve_il.robots import steve_names as n
from steve_il.robots.steve_cfg import GRIPPER_DRIVEN, GRIPPER_FOLLOWERS, GRIPPER_SQUEEZE, STEVE_HOLONOMIC_CFG

ACTION_DIM = 10
BASE = slice(0, 3)
ARM = slice(3, 9)
GRIPPER = 9


@configclass
class SteveSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    robot: ArticulationCfg = STEVE_HOLONOMIC_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class ActionsCfg:
    # order defines the layout of the action vector: base (3) | arm joints (6) | gripper (1)
    base = mdp.HolonomicBaseVelocityActionCfg(
        asset_name="robot",
        joint_names=list(n.BASE_PLANAR_JOINTS),
        scale=lim.SIM_MAX_SPEED,
    )
    arm = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(n.ARM_JOINTS),
        scale=1.0,
        use_default_offset=False,
        preserve_order=True,
    )
    gripper = mdp.MimicGripperPositionActionCfg(
        asset_name="robot",
        driven_joints=list(GRIPPER_DRIVEN),
        followers=GRIPPER_FOLLOWERS,
        squeeze_gain=GRIPPER_SQUEEZE,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        arm_joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(n.ARM_JOINTS), preserve_order=True)},
        )
        arm_joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(n.ARM_JOINTS), preserve_order=True)},
        )
        gripper_pos = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[n.GRIPPER_DRIVEN_JOINT])},
        )
        tcp_pose = ObsTerm(func=mdp.tcp_pose_in_base)  # base_link frame, [xyz, wxyz]
        base_pose = ObsTerm(func=mdp.base_pose_xy_yaw)  # env frame [x, y, yaw], true (privileged)
        base_vel = ObsTerm(func=mdp.base_velocity_body)  # body frame [vx, vy, wz], true (privileged)
        base_odom_vel = ObsTerm(func=mdp.base_odom_velocity)  # body frame, as the wheel odometry reports it
        base_odom_pose = ObsTerm(func=mdp.base_odom_pose)  # env frame, integrated odometry (drifts)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False  # keep keys separate (robomimic-style dict observations)

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")


@configclass
class RewardsCfg:
    """No reward: imitation learning only. (RewardManager requires the section to exist.)"""


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class SteveEnvCfg(ManagerBasedRLEnvCfg):
    scene: SteveSceneCfg = SteveSceneCfg(num_envs=1, env_spacing=8.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.episode_length_s = 30.0
        self.viewer.eye = (2.8, -2.8, 1.8)
        self.viewer.lookat = (0.0, 0.0, 0.6)
