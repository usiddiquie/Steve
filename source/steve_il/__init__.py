"""Steve mobile manipulator (Neobotix MPO-700 + UR5e + Robotiq 2F-85) for Isaac Lab."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PROJECT_ROOT / "assets" / "steve"

# the robot as described (no virtual joints); the source of the other URDFs
URDF_PATH = ASSETS_DIR / "urdf" / "steve_minimal.urdf"

# simulated robot: virtual x/y/yaw joints under base_link, world-fixed anchor (see tools/make_holonomic_urdf.py)
HOLONOMIC_URDF_PATH = ASSETS_DIR / "urdf" / "steve_holonomic.urdf"
HOLONOMIC_USD_PATH = ASSETS_DIR / "usd" / "holonomic" / "steve_holonomic.usd"

# whole-body planning model (virtual base joints + arm), derived by tools/make_whole_body_planning_urdf.py; cuRobo
# robot config by tools/build_curobo_robot.py (paths inside the YAML are relative to ASSETS_DIR)
WHOLE_BODY_PLANNING_URDF_PATH = ASSETS_DIR / "urdf" / "steve_whole_body_planning.urdf"
CUROBO_WHOLE_BODY_PATH = ASSETS_DIR / "curobo" / "steve_whole_body.yml"
