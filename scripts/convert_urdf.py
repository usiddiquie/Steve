"""Convert assets/steve/urdf/steve_holonomic.urdf to USD (Isaac Sim 5.1 / Isaac Lab 2.3).

    OMNI_KIT_ACCEPT_EULA=YES python scripts/convert_urdf.py --headless

Settings that matter for this robot:
  * merge_fixed_joints=False  keeps frames such as ``ur5e_tool0`` / ``ur5e_flange`` (the
    default would collapse them and break name-based lookups).
  * fix_base=True             welds ``world_anchor`` (the root of the virtual base joints) to the world.
  * mimic parsing off         the 5 Robotiq mimic joints become ordinary driven joints. The coupling is done by
                              ``MimicGripperPositionAction`` (position targets per finger). As PhysX mimic joints
                              they would be soft springs to ``finger_joint`` and the importer gives them a drive
                              force limit of 0: under a grasp the far finger stops short and both pads fold back
                              to their joint limits.
  * joint drives are zeroed   actuator gains come from the ArticulationCfg at spawn time.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--urdf", type=Path, default=None, help="input URDF (default: assets/steve/urdf/steve_holonomic.urdf)")
parser.add_argument("--usd", type=Path, default=None,
                    help="output USD (default: assets/steve/usd/holonomic/steve_holonomic.usd)")
parser.add_argument(
    "--merge-fixed", action="store_true", help="merge links joined by fixed joints (importer default)"
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

from steve_il import HOLONOMIC_URDF_PATH, HOLONOMIC_USD_PATH  # noqa: E402


def count_mimic_joints(usd_path: Path) -> int:
    """PhysX mimic joints in the written USD (expected: none)."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    return sum(s.startswith("PhysxMimicJointAPI") for prim in stage.Traverse() for s in prim.GetAppliedSchemas())


def main() -> None:
    urdf = (args.urdf or HOLONOMIC_URDF_PATH).resolve()
    usd = (args.usd or HOLONOMIC_USD_PATH).resolve()
    usd.parent.mkdir(parents=True, exist_ok=True)
    cfg = UrdfConverterCfg(
        asset_path=str(urdf),
        usd_dir=str(usd.parent),
        usd_file_name=usd.name,
        fix_base=True,  # welds world_anchor to the world
        merge_fixed_joints=args.merge_fixed,
        # Isaac Lab forwards this flag to the importer's set_parse_mimic() (the name is misleading): True would
        # import <mimic> as PhysX mimic joints; False gives ordinary joints, coupled by MimicGripperPositionAction
        convert_mimic_joints_to_normal_joints=False,
        self_collision=False,
        collider_type="convex_hull",
        force_usd_conversion=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
    )
    converter = UrdfConverter(cfg)
    n_mimic = count_mimic_joints(Path(converter.usd_path))
    if n_mimic:
        raise RuntimeError(f"{n_mimic} PhysX mimic joints in {converter.usd_path}; expected none")
    print(f"[convert_urdf] {urdf} -> {converter.usd_path} (no mimic joints)", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
