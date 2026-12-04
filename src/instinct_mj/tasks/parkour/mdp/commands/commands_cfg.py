from dataclasses import MISSING, dataclass

from instinct_mj.managers import CommandTermCfg

from .pose_velocity_command import PoseVelocityCommand


@dataclass(kw_only=True)
class PoseVelocityCommandCfg(CommandTermCfg):
    """Configuration for the position command generator."""

    class_type: type = PoseVelocityCommand

    entity_name: str = MISSING
    """Name of the entity in the environment for which commands are generated."""

    velocity_control_stiffness: float = 1.0
    """Scale factor to convert the position error to linear velocity command. Defaults to 1.0."""

    heading_control_stiffness: float = 1.0
    """Scale factor to convert the heading error to angular velocity command. Defaults to 1.0."""

    only_positive_lin_vel_x: bool = False
    """Whether to only sample positive linear x velocity commands. Defaults to False."""

    @dataclass(kw_only=True)
    class Ranges:
        """Uniform distribution ranges for the velocity commands."""

        lin_vel_x: tuple[float, float] = MISSING
        """Range for the linear-x velocity command (in m/s)."""

        lin_vel_y: tuple[float, float] = MISSING
        """Range for the linear-y velocity command (in m/s)."""

        ang_vel_z: tuple[float, float] = MISSING
        """Range for the angular-z velocity command (in rad/s)."""

    ranges: Ranges = MISSING
    """Distribution ranges for the velocity commands. Only used in random_velocity_terrains."""

    random_velocity_terrain: list[str] = None
    """List of terrain types for which the velocity commands should be randomized."""

    random_velocity_ranges: dict = None
    """Optional random command ranges keyed by terrain type.

    When unset, every random-velocity terrain uses ``ranges``.
    """

    random_velocity_resampling_time_range: tuple[float, float] | None = None
    """Optional resampling interval used only by random-velocity terrains."""

    random_velocity_rel_standing_envs: float | None = None
    """Optional standing probability used only by random-velocity terrains."""

    turning_velocity_terrain: list[str] = None
    """Terrain types that use zero-linear-velocity turning commands."""

    turning_ang_vel_abs_range: tuple[float, float] = (0.0, 0.0)
    """Absolute angular velocity range for turning-only environments."""

    standing_overrides_random_velocity: bool = False
    """Whether standing samples override random and turning-only commands."""

    random_ang_vel_deadband: float = 0.5
    """Set random angular commands below this magnitude to zero."""

    random_lin_vel_deadband: float = 0.0
    """Set random planar commands below this speed magnitude to zero."""

    velocity_ranges: dict = None
    """Dictionary containing velocity ranges for different terrains. If not None, the velocity ranges will be set based on the terrain type."""

    lin_vel_threshold: float = 0.15
    """Minimal threshold for the linear velocity command (in m/s)."""

    ang_vel_threshold: float = 0.15
    """Minimal threshold for the angular velocity command (in rad/s)."""

    lin_vel_metrics_std: float = 0.5
    """Standard deviation for the linear velocity metrics."""

    ang_vel_metrics_std: float = 0.5
    """Standard deviation for the angular velocity metrics."""

    rel_standing_envs: float = 0.0
    """The sampled probability of environments that should be standing still. Defaults to 0.0."""

    target_dis_threshold: float = 0.2
    """The distance threshold to the target position below which the command is set to zero. Defaults to 0.2."""

    route_state_enabled: bool = False
    """Whether to track goal progress, success, and stalls for route training."""

    success_hold_time_s: float = 0.1
    """Time the robot must remain inside the goal region before success."""

    success_upright_threshold: float = 0.7
    """Minimum upright cosine required while confirming route success."""

    stall_window_s: float = 1.0
    """Window used to decide whether commanded route progress has stalled."""

    stall_min_progress: float = 0.1
    """Minimum goal-distance reduction over the stall window, in meters."""

    stall_command_threshold: float = 0.2
    """Minimum intended forward speed for stall detection, in m/s."""

    patch_vis: bool = False
    """Whether to visualize all flat patches (can be expensive with many patches)."""

    def build(self, env):
        return PoseVelocityCommand(self, env)
