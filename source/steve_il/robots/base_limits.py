"""Speed and acceleration limits of the (simulated) base, and what the whole-body planner may use of them.

Pure Python. The ``SIM_*`` numbers restate what the simulator does and must match it:
``scale`` of the base action term in the env configs (normalised action 1.0 = ``SIM_MAX_SPEED``) and
``max_lin_acc`` / ``max_ang_acc`` of ``HolonomicBaseVelocityActionCfg``. They are placeholders for the
real MPO-700 (not measured). With the swerve response model (``base_response.py``) the simulated base's
acceleration is drawn per episode, up to ``SIM_MAX_ACC`` (the upper end of its default ranges), and it also lags by a
delay and by module steering. Order everywhere: (x, y, yaw) in the base *body* frame for speeds, the
same joints as ``steve_names.BASE_PLANAR_JOINTS`` for the planner.
"""

import math

SIM_MAX_SPEED = (0.8, 0.8, 1.0)  # [m/s, m/s, rad/s]
SIM_MAX_ACC = (2.0, 2.0, 3.0)  # [m/s^2, m/s^2, rad/s^2]

# The planner plans at a fraction of what the base can do: a tracker that follows the plan needs
# headroom to catch up when it lags, and a base at its limit cannot.
PLAN_FRACTION = 0.75
# The planner limits the virtual x / y joints, i.e. the velocity along each *world* axis, but the simulator limits
# each *body* axis. A base heading 45 degrees off the world axes that moves at the world-axis limit in both x and y
# would ask for sqrt(2) times that along its own forward axis, so the world-axis limits get a factor 1/sqrt(2):
# whatever the heading, the body-frame components then stay within PLAN_FRACTION of the simulator's limits.
_AXIS = (1 / math.sqrt(2), 1 / math.sqrt(2), 1.0)
PLAN_SPEED = tuple(PLAN_FRACTION * f * v for f, v in zip(_AXIS, SIM_MAX_SPEED))
PLAN_ACC = tuple(PLAN_FRACTION * f * a for f, a in zip(_AXIS, SIM_MAX_ACC))
PLAN_JERK = (10.0, 10.0, 15.0)  # [m/s^3, m/s^3, rad/s^3]: smooths the acceleration steps; not a sim limit

# The virtual x / y joints get position limits of +-WORKSPACE (anchor = environment origin). It only bounds the
# planner's search space; episodes start well inside it.
WORKSPACE_HALF_EXTENT = 4.0  # [m]


def plan_velocity_scale(max_speed) -> tuple[float, float, float]:
    """cuRobo ``velocity_scale`` of the three base joints that makes the planner plan at ``PLAN_FRACTION`` of
    ``max_speed`` (body frame, x / y / yaw) instead of ``SIM_MAX_SPEED`` (whatever the heading, as ``PLAN_SPEED``)."""
    return tuple(min(1.0, m / s) for m, s in zip(max_speed, SIM_MAX_SPEED))
