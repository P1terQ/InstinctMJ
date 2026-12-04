from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from mjlab.managers import ManagerTermBase, SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor
from mjlab.utils.lab_api import math as math_utils
from mjlab.utils.lab_api.math import quat_apply_inverse

from instinct_mj.envs.mdp.rewards.regularizations import (
    applied_torque_limits_by_ratio as _applied_torque_limits_by_ratio_general,
)
from instinct_mj.envs.mdp.rewards.regularizations import motors_power_square as _motors_power_square_general

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers import RewardTermCfg

    from .commands import PoseVelocityCommand


def goal_progress(
    env: ManagerBasedRlEnv,
    command_name: str,
    max_abs_speed: float = 1.0,
) -> torch.Tensor:
    """Reward signed progress toward the current route goal."""
    command: PoseVelocityCommand = env.command_manager.get_term(command_name)
    progress_speed = command.step_progress / env.step_dt
    return torch.clamp(progress_speed, min=-max_abs_speed, max=max_abs_speed)


def goal_success(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Emit an episode-scale impulse when the route goal is first reached."""
    command: PoseVelocityCommand = env.command_manager.get_term(command_name)
    return command.just_succeeded.float() / env.step_dt


def goal_stall(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Return one while a nonzero route command is making insufficient progress."""
    command: PoseVelocityCommand = env.command_manager.get_term(command_name)
    return command.stalled.float()


def route_overspeed(
    env: ManagerBasedRlEnv,
    command_name: str,
    margin: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize running faster than the route command in the forward direction."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    forward_speed = asset.data.root_link_lin_vel_b[:, 0]
    forward_command = command[:, 0]
    return torch.clamp(forward_speed - forward_command - margin, min=0.0)


def track_lin_vel_xy_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking of reference linear velocity (x/y in body frame)."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    lin_vel_error = torch.sum(
        torch.square(command[:, :2] - asset.data.root_link_lin_vel_b[:, :2]),
        dim=1,
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking of reference yaw angular velocity (body frame)."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    ang_vel_error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def heading_error(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Compute heading command magnitude."""
    command = env.command_manager.get_command(command_name)
    return torch.abs(command[:, 2])


def dont_wait(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize standing still when there is a forward velocity command."""
    asset: Entity = env.scene[asset_cfg.name]
    lin_vel_cmd_x = env.command_manager.get_command(command_name)[:, 0]
    lin_vel_x = asset.data.root_link_lin_vel_b[:, 0]

    return (lin_vel_cmd_x > 0.3) * (
        (lin_vel_x < 0.15).float() + (lin_vel_x < 0.0).float() + (lin_vel_x < -0.15).float()
    )


def stand_still(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.15,
    offset: float = 1.0,
    joint_velocity_scale: float = 0.0,
    feet_airborne_scale: float = 0.0,
    sensor_name: str = "contact_forces",
    zero_command_threshold: float = 0.02,
    upright_threshold: float = 0.9,
    airborne_time_threshold: float = 0.08,
) -> torch.Tensor:
    """Penalize pose deviation and optionally stepping during upright standing."""
    asset: Entity = env.scene[asset_cfg.name]
    dof_error = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)

    cmd = env.command_manager.get_command(command_name)
    cmd_lin_norm = torch.norm(cmd[:, :2], dim=1)
    cmd_yaw_abs = torch.abs(cmd[:, 2])

    cost = (dof_error - offset) * (cmd_lin_norm < threshold) * (cmd_yaw_abs < threshold)
    if joint_velocity_scale != 0.0 or feet_airborne_scale != 0.0:
        standing = (cmd_lin_norm < zero_command_threshold) & (cmd_yaw_abs < zero_command_threshold)
        standing &= -asset.data.projected_gravity_b[:, 2] > upright_threshold
        recovery_mask = getattr(env.termination_manager, "_recovery_env_mask", None)
        if recovery_mask is not None:
            standing &= ~recovery_mask
        motion_cost = torch.zeros_like(cost)
        if joint_velocity_scale != 0.0:
            motion_cost += joint_velocity_scale * torch.mean(torch.square(asset.data.joint_vel), dim=1)
        if feet_airborne_scale != 0.0:
            sensor: ContactSensor = env.scene[sensor_name]
            airborne = sensor.data.current_air_time > airborne_time_threshold
            motion_cost += feet_airborne_scale * airborne.float().sum(dim=1)
        cost += torch.where(standing, motion_cost, torch.zeros_like(motion_cost))
    return cost


def feet_air_time(
    env: ManagerBasedRlEnv,
    command_name: str,
    vel_threshold: float,
    sensor_name: str,
) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold
    and also keeping one foot at a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step),
    then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene[sensor_name]
    air_time = contact_sensor.data.current_air_time
    contact_time = contact_sensor.data.current_contact_time
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]

    # no reward for zero command
    cmd = env.command_manager.get_command(command_name)
    reward *= torch.logical_or(
        torch.norm(cmd[:, :2], dim=1) > vel_threshold,
        torch.abs(cmd[:, 2]) > vel_threshold,
    )
    return reward


class touchdown_stride_progress(ManagerTermBase):
    """Reward adjacent-foot forward steps at touchdown on ordinary stairs."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.asset: Entity = env.scene[asset_cfg.name]
        self.asset_cfg = asset_cfg
        self.sensor_name = cfg.params["sensor_name"]
        command = env.command_manager.get_term(cfg.params["command_name"])
        terrain_names = cfg.params.get("terrain_names", ("pyramid_stairs", "pyramid_stairs_inv"))
        self.terrain_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.ascending_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.descending_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for terrain_name in terrain_names:
            self.terrain_mask |= command.terrain_name_indices[terrain_name]
            if terrain_name == "pyramid_stairs":
                self.ascending_mask |= command.terrain_name_indices[terrain_name]
            elif terrain_name == "pyramid_stairs_inv":
                self.descending_mask |= command.terrain_name_indices[terrain_name]
        self.last_touchdown_xy = torch.zeros(env.num_envs, 2, device=env.device)
        self.last_touchdown_z = torch.zeros(env.num_envs, device=env.device)
        self.last_touchdown_foot = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self.last_touchdown_was_up_step = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.has_touchdown = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.last_rewarded_z = torch.zeros(env.num_envs, device=env.device)
        self.has_rewarded_touchdown = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.last_touchdown_xy[env_ids] = 0.0
        self.last_touchdown_z[env_ids] = 0.0
        self.last_touchdown_foot[env_ids] = -1
        self.last_touchdown_was_up_step[env_ids] = False
        self.has_touchdown[env_ids] = False
        self.last_rewarded_z[env_ids] = 0.0
        self.has_rewarded_touchdown[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        command_name: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        terrain_names: tuple[str, ...] = ("pyramid_stairs", "pyramid_stairs_inv"),
        command_threshold: float = 0.3,
        min_stride: float = 0.25,
        target_stride: float = 0.35,
        plateau_max_stride: float | None = None,
        max_stride: float = 0.50,
        min_height_change: float = 0.03,
        same_step_penalty: float = 0.25,
        height_scanner_names: tuple[str, str] | None = None,
    ) -> torch.Tensor:
        del terrain_names
        contact_sensor: ContactSensor = env.scene[sensor_name]
        first_contact = contact_sensor.compute_first_contact(env.step_dt)
        foot_xy = self.asset.data.body_link_pos_w[:, asset_cfg.body_ids, :2]
        if first_contact.shape[1] != foot_xy.shape[1]:
            raise ValueError(
                f"Contact sensor '{sensor_name}' tracks {first_contact.shape[1]} bodies, "
                f"but touchdown_stride_progress received {foot_xy.shape[1]} feet."
            )

        touchdown = first_contact.any(dim=1)
        touchdown_foot = torch.argmax(first_contact.to(torch.int64), dim=1)
        touchdown_xy = foot_xy[torch.arange(env.num_envs, device=env.device), touchdown_foot]
        foot_z = self.asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
        touchdown_z = foot_z[torch.arange(env.num_envs, device=env.device), touchdown_foot]
        touchdown_level_valid = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        if height_scanner_names is not None:
            scanner_levels = []
            scanner_valid = []
            for scanner_name in height_scanner_names:
                scanner: RayCastSensor = env.scene[scanner_name]
                valid_hit = scanner.data.distances >= 0.0
                hit_z = scanner.data.hit_pos_w[..., 2]
                scanner_levels.append(
                    torch.where(valid_hit, hit_z, torch.full_like(hit_z, -torch.inf)).max(dim=1).values
                )
                scanner_valid.append(valid_hit.any(dim=1))
            terrain_levels = torch.stack(scanner_levels, dim=1)
            terrain_level_valid = torch.stack(scanner_valid, dim=1)
            env_indices = torch.arange(env.num_envs, device=env.device)
            touchdown_z = terrain_levels[env_indices, touchdown_foot]
            touchdown_level_valid = terrain_level_valid[env_indices, touchdown_foot]
        displacement = touchdown_xy - self.last_touchdown_xy
        height_change = touchdown_z - self.last_touchdown_z
        heading = self.asset.data.heading_w
        forward_stride = displacement[:, 0] * torch.cos(heading)
        forward_stride += displacement[:, 1] * torch.sin(heading)
        if plateau_max_stride is None:
            plateau_max_stride = target_stride
        stride_score = torch.clamp(
            (forward_stride - min_stride) / max(target_stride - min_stride, 1.0e-6),
            min=0.0,
            max=1.0,
        )
        in_range_score = torch.minimum(
            stride_score,
            torch.clamp(
                (max_stride - forward_stride) / max(max_stride - plateau_max_stride, 1.0e-6),
                min=0.0,
                max=1.0,
            ),
        )
        overshoot_score = -torch.clamp((forward_stride - max_stride) / max_stride, min=0.0, max=1.0)
        stride_score = torch.where(forward_stride > max_stride, overshoot_score, in_range_score)

        command = env.command_manager.get_command(command_name)
        active = self.terrain_mask & (command[:, 0] > command_threshold)
        height_step = (
            (self.ascending_mask & (height_change > min_height_change))
            | (self.descending_mask & (height_change < -min_height_change))
        )
        alternating_foot = touchdown_foot != self.last_touchdown_foot
        new_rewarded_level = (
            ~self.has_rewarded_touchdown
            | (self.ascending_mask & (touchdown_z > self.last_rewarded_z + min_height_change))
            | (self.descending_mask & (touchdown_z < self.last_rewarded_z - min_height_change))
        )
        rewarded_touchdown = touchdown & touchdown_level_valid & self.has_touchdown & active
        rewarded_touchdown &= height_step & alternating_foot & new_rewarded_level
        reward = stride_score * rewarded_touchdown.float() / env.step_dt

        # Penalize the trailing foot joining the leading foot on the same stair.
        # Requiring a preceding upward step avoids penalizing ordinary walking on
        # the flat approach contained in a pyramid-stairs terrain patch.
        same_step_touchdown = touchdown & self.has_touchdown & active & self.ascending_mask
        same_step_touchdown &= self.last_touchdown_was_up_step & alternating_foot
        same_step_touchdown &= torch.abs(height_change) <= min_height_change
        reward -= same_step_penalty * same_step_touchdown.float() / env.step_dt

        valid_touchdown = touchdown & touchdown_level_valid
        self.last_touchdown_xy[:] = torch.where(
            valid_touchdown.unsqueeze(-1), touchdown_xy, self.last_touchdown_xy
        )
        self.last_touchdown_z[:] = torch.where(valid_touchdown, touchdown_z, self.last_touchdown_z)
        self.last_touchdown_foot[:] = torch.where(
            valid_touchdown, touchdown_foot, self.last_touchdown_foot
        )
        upward_step = self.ascending_mask & (height_change > min_height_change)
        self.last_touchdown_was_up_step[:] = torch.where(
            valid_touchdown,
            upward_step,
            self.last_touchdown_was_up_step,
        )
        consumed_level = rewarded_touchdown & (stride_score > 0.0)
        self.last_rewarded_z[:] = torch.where(consumed_level, touchdown_z, self.last_rewarded_z)
        self.has_rewarded_touchdown |= consumed_level
        self.has_touchdown |= valid_touchdown
        return reward


def feet_slide(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize foot sliding speed while feet are in contact."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]

    in_contact = torch.max(torch.linalg.vector_norm(sensor.data.force_history, dim=-1), dim=2)[0] > threshold
    foot_vel_xy = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]
    slip_speed = torch.norm(foot_vel_xy, dim=-1)
    return torch.sum(slip_speed * in_contact.float(), dim=1)


def foot_stumble(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    horizontal_to_vertical_ratio: float = 4.0,
    min_vertical_force: float = 1.0,
    min_swing_horizontal_force: float = 8.0,
    max_swing_vertical_force: float = 1.0,
    stair_contact_sensor_name: str | None = None,
    stair_terrain_names: tuple[str, ...] = (),
    command_name: str = "base_velocity",
    min_riser_normal_force: float = 8.0,
) -> torch.Tensor:
    """Penalize feet hitting terrain side faces with mostly horizontal force.

    This includes the original support-foot stumble condition and an additional
    swing-foot horizontal hit condition.  The latter catches toe/forefoot impacts
    against stair or obstacle vertical faces when the foot is not yet bearing
    vertical load.
    """
    contact_sensor: ContactSensor = env.scene[sensor_name]
    force_data = contact_sensor.data.force_history
    if force_data is None:
        if contact_sensor.data.force is None:
            return torch.zeros(env.num_envs, device=env.device)
        force_data = contact_sensor.data.force.unsqueeze(2)
    # Compare forces from the same instant before reducing the history window.
    horizontal_force = torch.linalg.vector_norm(force_data[..., :2], dim=-1)
    vertical_force = torch.abs(force_data[..., 2])
    support_stumble = (vertical_force > min_vertical_force) & (
        horizontal_force > horizontal_to_vertical_ratio * vertical_force
    )
    swing_hit = (horizontal_force > min_swing_horizontal_force) & (
        vertical_force < max_swing_vertical_force
    )
    stumble = (support_stumble | swing_hit).any(dim=-1)
    if stair_contact_sensor_name is not None:
        stair_sensor: ContactSensor = env.scene[stair_contact_sensor_name]
        data = stair_sensor.data
        # The dedicated sensor reports unrotated forces: component 0 is normal force.
        riser_hit = (data.found > 0) & (data.normal[..., 2].abs() <= 0.35)
        riser_hit &= data.force[..., 0] >= min_riser_normal_force
        riser_hit = riser_hit.reshape(*stumble.shape, stair_sensor.cfg.num_slots).any(dim=-1)
        command = env.command_manager.get_term(command_name)
        stairs = torch.zeros_like(stumble[:, 0])
        for terrain_name in stair_terrain_names:
            stairs |= command.terrain_name_indices[terrain_name]
        stumble |= riser_hit & stairs.unsqueeze(-1)
    return torch.sum(stumble.float(), dim=1)


def foot_edge(
    env: ManagerBasedRlEnv,
    contact_sensor_name: str,
    height_sensor_name: str,
    height_diff_threshold: float = 0.08,
    max_height_diff: float = 0.28,
    contact_force_threshold: float = 1.0,
    command_name: str | None = None,
    command_threshold: float = 0.05,
    curriculum_start_step: int = 0,
    curriculum_end_step: int = 0,
) -> torch.Tensor:
    """Penalize landing/contact close to local terrain height discontinuities."""
    contact_sensor: ContactSensor = env.scene[contact_sensor_name]
    height_sensor: RayCastSensor = env.scene[height_sensor_name]
    height_data = height_sensor.data

    contact = getattr(contact_sensor.data, "found", None)
    if contact is None:
        force_data = contact_sensor.data.force_history
        if force_data is None:
            if contact_sensor.data.force is None:
                return torch.zeros(env.num_envs, device=env.device)
            force_data = contact_sensor.data.force.unsqueeze(2)
        contact = torch.linalg.vector_norm(force_data, dim=-1).max(dim=-1)[0] > contact_force_threshold
    else:
        contact = contact.bool()
        if contact.dim() > 2:
            contact = contact.any(dim=-1)

    num_feet = contact.shape[1]
    distances = height_data.distances
    num_rays_per_foot = distances.shape[1] // num_feet
    if num_rays_per_foot <= 1:
        return torch.zeros(env.num_envs, device=env.device)

    hit_z = height_data.hit_pos_w[:, :, 2].view(env.num_envs, num_feet, num_rays_per_foot)
    dist = distances.view(env.num_envs, num_feet, num_rays_per_foot)
    normal_z = height_data.normals_w[:, :, 2].view(env.num_envs, num_feet, num_rays_per_foot)
    valid_hit = (dist >= 0.0) & (normal_z >= 0.0)
    valid_count = torch.sum(valid_hit, dim=-1)
    high = torch.where(valid_hit, hit_z, torch.full_like(hit_z, -torch.inf)).max(dim=-1).values
    low = torch.where(valid_hit, hit_z, torch.full_like(hit_z, torch.inf)).min(dim=-1).values
    height_diff = torch.where(valid_count >= 2, high - low, torch.zeros_like(high))
    edge_score = torch.clamp(
        (height_diff - height_diff_threshold) / max(max_height_diff - height_diff_threshold, 1.0e-6),
        min=0.0,
        max=1.0,
    )
    cost = torch.sum(edge_score * contact.float(), dim=1)

    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            active = ((linear_norm + angular_norm) > command_threshold).float()
            cost = cost * active
    if curriculum_end_step > curriculum_start_step:
        progress = (env.common_step_counter - curriculum_start_step) / float(
            curriculum_end_step - curriculum_start_step
        )
        scale = torch.as_tensor(progress, device=env.device, dtype=cost.dtype).clamp(0.0, 1.0)
        cost = cost * scale
    return cost


def feet_near_edge(
    env: ManagerBasedRlEnv,
    contact_sensor_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")),
    edge_obstacle_name: str = "edges",
    edge_distance_threshold: float = 0.12,
    foot_points_local: tuple[tuple[float, float, float], ...] = (
        (-0.025, 0.0, -0.04),
        (0.04, 0.0, -0.04),
        (0.12, 0.0, -0.04),
    ),
    foot_point_edge_margins: tuple[float, ...] | None = None,
    contact_force_threshold: float = 1.0,
    command_name: str | None = None,
    command_threshold: float = 0.05,
    curriculum_start_step: int = 0,
    curriculum_end_step: int = 0,
    curriculum_command_name: str | None = None,
    curriculum_terrain_names: tuple[str, ...] | None = None,
    terrain_weight_scales: dict[str, float] | None = None,
    stair_contact_sensor_name: str | None = None,
    stair_terrain_names: tuple[str, ...] = (),
    stair_foot_points_local: tuple[tuple[float, float, float], ...] = (
        (-0.05, 0.0, -0.035),
        (0.04, 0.0, -0.035),
        (0.13, 0.0, -0.035),
    ),
    stair_edge_margin: float = 0.025,
) -> torch.Tensor:
    """Penalize contacted feet whose sole representative points are too close to terrain edges."""
    contact_sensor: ContactSensor = env.scene[contact_sensor_name]
    contact = getattr(contact_sensor.data, "found", None)
    if contact is None:
        force_data = contact_sensor.data.force_history
        if force_data is None:
            if contact_sensor.data.force is None:
                return torch.zeros(env.num_envs, device=env.device)
            force_data = contact_sensor.data.force.unsqueeze(2)
        contact = torch.linalg.vector_norm(force_data, dim=-1).max(dim=-1)[0] > contact_force_threshold
    else:
        contact = contact.bool()
        if contact.dim() > 2:
            contact = contact.any(dim=-1)

    terrain = getattr(env.scene, "terrain", None)
    virtual_obstacles = getattr(terrain, "virtual_obstacles", {}) if terrain is not None else {}
    edge_obstacle = virtual_obstacles.get(edge_obstacle_name) if isinstance(virtual_obstacles, dict) else None
    if edge_obstacle is None:
        return torch.zeros(env.num_envs, device=env.device)

    asset: Entity = env.scene[asset_cfg.name]
    foot_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
    foot_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids]
    num_envs, num_feet = foot_pos_w.shape[:2]
    local_points = torch.tensor(foot_points_local, device=env.device, dtype=foot_pos_w.dtype)
    if foot_point_edge_margins is None:
        point_margins = torch.full(
            (local_points.shape[0],),
            float(edge_distance_threshold),
            device=env.device,
            dtype=foot_pos_w.dtype,
        )
    else:
        if len(foot_point_edge_margins) != local_points.shape[0]:
            raise ValueError(
                "`foot_point_edge_margins` must have the same length as `foot_points_local` "
                f"({len(foot_point_edge_margins)} != {local_points.shape[0]})."
            )
        point_margins = torch.tensor(foot_point_edge_margins, device=env.device, dtype=foot_pos_w.dtype)
    world_points = math_utils.transform_points(
        local_points.unsqueeze(0).expand(num_envs * num_feet, -1, -1),
        foot_pos_w.reshape(num_envs * num_feet, 3),
        foot_quat_w.reshape(num_envs * num_feet, 4),
    ).reshape(num_envs, num_feet, local_points.shape[0], 3)

    point_scores = []
    for point_idx, point_margin in enumerate(point_margins.tolist()):
        flat_points = world_points[:, :, point_idx, :].reshape(-1, 3).contiguous()
        if hasattr(edge_obstacle, "get_points_near_edge_xy_offset"):
            near_edge_offset = edge_obstacle.get_points_near_edge_xy_offset(flat_points, radius=point_margin)
        elif hasattr(edge_obstacle, "get_points_near_edge_offset"):
            near_edge_offset = edge_obstacle.get_points_near_edge_offset(flat_points, radius=point_margin)
        else:
            near_edge_offset = edge_obstacle.get_points_penetration_offset(flat_points)
        near_edge_offset = torch.nan_to_num(near_edge_offset, nan=0.0, posinf=0.0, neginf=0.0)
        near_edge_depth = torch.linalg.vector_norm(near_edge_offset, dim=-1).reshape(num_envs, num_feet)
        point_scores.append(torch.clamp(near_edge_depth / max(point_margin, 1.0e-6), 0.0, 1.0))
    edge_score = torch.stack(point_scores, dim=-1).max(dim=-1).values
    cost = torch.sum(edge_score * contact[:, :num_feet].float(), dim=1)

    if stair_contact_sensor_name is not None:
        stair_sensor: ContactSensor = env.scene[stair_contact_sensor_name]
        data = stair_sensor.data
        support = (data.found > 0) & (data.normal[..., 2].abs() >= 0.8)
        normal_force = data.force[..., 0].reshape(num_envs, num_feet, stair_sensor.cfg.num_slots)
        support_force = torch.where(support.reshape_as(normal_force), normal_force, 0.0)
        strongest_force, strongest_slot = support_force.max(dim=-1, keepdim=True)
        support_height = data.pos[..., 2].reshape_as(normal_force).gather(-1, strongest_slot)

        # Use the actual loaded tread's height for all sole samples. A 3D query
        # then excludes neighboring steps whose edges overlap in the XY plane.
        stair_points = foot_pos_w.new_tensor(stair_foot_points_local)
        world_stair_points = math_utils.transform_points(
            stair_points.unsqueeze(0).expand(num_envs * num_feet, -1, -1),
            foot_pos_w.reshape(num_envs * num_feet, 3),
            foot_quat_w.reshape(num_envs * num_feet, 4),
        ).reshape(num_envs, num_feet, -1, 3)
        world_stair_points[..., 2] = support_height
        near_edge_offset = edge_obstacle.get_points_near_edge_offset(
            world_stair_points.reshape(-1, 3).contiguous(), radius=stair_edge_margin,
        )
        depth = torch.linalg.vector_norm(near_edge_offset, dim=-1).reshape(num_envs, num_feet, -1)
        stair_score = (depth.max(dim=-1).values / stair_edge_margin).clamp(0.0, 1.0)
        stair_cost = (stair_score * (strongest_force.squeeze(-1) > contact_force_threshold)).sum(dim=1)
        command = env.command_manager.get_term(curriculum_command_name or "base_velocity")
        stairs = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        for terrain_name in stair_terrain_names:
            stairs |= command.terrain_name_indices[terrain_name]
        cost = torch.where(stairs, stair_cost, cost)

    if terrain_weight_scales is not None:
        if curriculum_command_name is None:
            raise ValueError("`curriculum_command_name` is required with `terrain_weight_scales`.")
        command_term = env.command_manager.get_term(curriculum_command_name)
        terrain_scale = torch.ones(env.num_envs, device=env.device, dtype=cost.dtype)
        for terrain_name, weight_scale in terrain_weight_scales.items():
            terrain_scale = torch.where(
                command_term.terrain_name_indices[terrain_name],
                torch.as_tensor(weight_scale, device=env.device, dtype=cost.dtype),
                terrain_scale,
            )
        cost = cost * terrain_scale

    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            active = ((linear_norm + angular_norm) > command_threshold).float()
            cost = cost * active
    if curriculum_end_step > curriculum_start_step:
        progress = (env.common_step_counter - curriculum_start_step) / float(
            curriculum_end_step - curriculum_start_step
        )
        scale = torch.as_tensor(progress, device=env.device, dtype=cost.dtype).clamp(0.0, 1.0)
        if curriculum_terrain_names is None:
            cost = cost * scale
        else:
            if curriculum_command_name is None:
                raise ValueError("`curriculum_command_name` is required with `curriculum_terrain_names`.")
            command_term = env.command_manager.get_term(curriculum_command_name)
            curriculum_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            for terrain_name in curriculum_terrain_names:
                curriculum_mask |= command_term.terrain_name_indices[terrain_name]
            cost = cost * torch.where(curriculum_mask, scale, torch.ones_like(cost))
    return cost


def ang_vel_xy_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def joint_deviation_square(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    joint_error = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(joint_error), dim=1)


def joint_deviation_l1(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    joint_error = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(joint_error), dim=1)


def link_orientation(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize non-flat link orientation using L2 squared kernel."""
    asset: Entity = env.scene[asset_cfg.name]
    link_quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids[0], :]
    link_projected_gravity = quat_apply_inverse(link_quat, asset.data.gravity_vec_w)
    return torch.sum(torch.square(link_projected_gravity[:, :2]), dim=1)


def feet_orientation_contact(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_force_threshold: float = 1.0,
    surface_normal_terrain_names: tuple[str, ...] = (),
    height_sensor_names: tuple[str, ...] = (),
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Penalize foot tilt in contact, relative to the surface on selected terrains."""
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]

    body_link_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
    num_envs, num_feet = body_link_quat_w.shape[:2]

    gravity_w = asset.data.gravity_vec_w.unsqueeze(1).expand(-1, num_feet, -1)
    projected_gravity = quat_apply_inverse(body_link_quat_w.reshape(-1, 4), gravity_w.reshape(-1, 3)).reshape(
        num_envs, num_feet, 3
    )
    orientation_error = torch.linalg.vector_norm(projected_gravity[:, :, :2], dim=-1)

    if surface_normal_terrain_names:
        if len(height_sensor_names) != num_feet:
            raise ValueError("One height sensor is required for each selected foot.")
        command = env.command_manager.get_term(command_name)
        surface_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        for terrain_name in surface_normal_terrain_names:
            surface_mask |= command.terrain_name_indices[terrain_name]
        surface_normals = []
        for sensor_name in height_sensor_names:
            data = env.scene[sensor_name].data
            valid = (data.distances >= 0.0) & (data.normals_w[..., 2] > 0.0)
            normals = torch.where(valid.unsqueeze(-1), data.normals_w, 0.0).sum(dim=1)
            # No surface hit contributes no orientation cost for that foot.
            normals = normals / torch.linalg.vector_norm(normals, dim=-1, keepdim=True).clamp(min=1e-6)
            surface_normals.append(normals)
        normals_w = torch.stack(surface_normals, dim=1)
        normals_b = quat_apply_inverse(
            body_link_quat_w.reshape(-1, 4), normals_w.reshape(-1, 3)
        ).reshape(num_envs, num_feet, 3)
        surface_error = torch.linalg.vector_norm(normals_b[:, :, :2], dim=-1)
        orientation_error = torch.where(surface_mask.unsqueeze(-1), surface_error, orientation_error)

    in_contact = (
        torch.max(torch.linalg.vector_norm(contact_sensor.data.force_history, dim=-1), dim=2)[0]
        > contact_force_threshold
    )

    return torch.sum(orientation_error * in_contact.float(), dim=1)


def feet_at_plane(
    env: ManagerBasedRlEnv,
    contact_sensor_name: str,
    left_height_scanner_name: str,
    right_height_scanner_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_offset: float = 0.035,
    contact_force_threshold: float = 1.0,
) -> torch.Tensor:
    """Reward feet being at certain height above the ground plane."""
    asset: Entity = env.scene[asset_cfg.name]
    body_link_pos_w = asset.data.body_link_pos_w

    contact_sensor: ContactSensor = env.scene[contact_sensor_name]
    is_contact = (
        torch.max(torch.linalg.vector_norm(contact_sensor.data.force_history, dim=-1), dim=2)[0]
        > contact_force_threshold
    )

    left_sensor: RayCastSensor = env.scene[left_height_scanner_name]
    right_sensor: RayCastSensor = env.scene[right_height_scanner_name]
    left_hit_z = left_sensor.data.hit_pos_w[..., 2]
    right_hit_z = right_sensor.data.hit_pos_w[..., 2]
    left_hit_z = torch.where(left_sensor.data.distances < 0.0, 0.0, left_hit_z)
    right_hit_z = torch.where(right_sensor.data.distances < 0.0, 0.0, right_hit_z)

    left_height = body_link_pos_w[:, asset_cfg.body_ids[0], 2].unsqueeze(-1)
    right_height = body_link_pos_w[:, asset_cfg.body_ids[1], 2].unsqueeze(-1)

    left_contact = is_contact[:, 0:1].float()
    right_contact = is_contact[:, 1:2].float()

    left_reward = torch.clamp(left_height - left_hit_z - height_offset, min=0.0, max=0.3) * left_contact
    right_reward = torch.clamp(right_height - right_hit_z - height_offset, min=0.0, max=0.3) * right_contact
    return torch.sum(left_reward, dim=-1) + torch.sum(right_reward, dim=-1)


def swing_over_clearance(
    env: ManagerBasedRlEnv,
    contact_sensor_name: str,
    left_height_scanner_name: str,
    right_height_scanner_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_offset: float = 0.035,
    max_clearance: float = 0.25,
    contact_force_threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize swing feet that are lifted higher than needed above local terrain."""
    asset: Entity = env.scene[asset_cfg.name]
    body_link_pos_w = asset.data.body_link_pos_w

    contact_sensor: ContactSensor = env.scene[contact_sensor_name]
    is_contact = (
        torch.max(torch.linalg.vector_norm(contact_sensor.data.force_history, dim=-1), dim=2)[0]
        > contact_force_threshold
    )

    left_sensor: RayCastSensor = env.scene[left_height_scanner_name]
    right_sensor: RayCastSensor = env.scene[right_height_scanner_name]
    left_hit_z = left_sensor.data.hit_pos_w[..., 2]
    right_hit_z = right_sensor.data.hit_pos_w[..., 2]
    left_hit_z = torch.where(left_sensor.data.distances < 0.0, 0.0, left_hit_z)
    right_hit_z = torch.where(right_sensor.data.distances < 0.0, 0.0, right_hit_z)

    left_height = body_link_pos_w[:, asset_cfg.body_ids[0], 2].unsqueeze(-1)
    right_height = body_link_pos_w[:, asset_cfg.body_ids[1], 2].unsqueeze(-1)

    left_swing = (~is_contact[:, 0:1]).float()
    right_swing = (~is_contact[:, 1:2]).float()

    left_penalty = (
        torch.clamp(left_height - left_hit_z - height_offset - max_clearance, min=0.0, max=0.4) * left_swing
    )
    right_penalty = (
        torch.clamp(right_height - right_hit_z - height_offset - max_clearance, min=0.0, max=0.4) * right_swing
    )
    return torch.sum(left_penalty, dim=-1) + torch.sum(right_penalty, dim=-1)


def swing_min_clearance(
    env: ManagerBasedRlEnv,
    contact_sensor_name: str,
    left_height_scanner_name: str,
    right_height_scanner_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_offset: float = 0.035,
    min_clearance: float = 0.08,
    obstacle_height_threshold: float = 0.03,
    max_penalty: float = 0.30,
    contact_force_threshold: float = 1.0,
    command_name: str | None = None,
    command_threshold: float = 0.05,
    terrain_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
    """Penalize swing feet that do not clear a local height discontinuity."""
    asset: Entity = env.scene[asset_cfg.name]
    body_link_pos_w = asset.data.body_link_pos_w

    contact_sensor: ContactSensor = env.scene[contact_sensor_name]
    is_contact = (
        torch.max(torch.linalg.vector_norm(contact_sensor.data.force_history, dim=-1), dim=2)[0]
        > contact_force_threshold
    )

    left_sensor: RayCastSensor = env.scene[left_height_scanner_name]
    right_sensor: RayCastSensor = env.scene[right_height_scanner_name]
    left_hit_z = left_sensor.data.hit_pos_w[..., 2]
    right_hit_z = right_sensor.data.hit_pos_w[..., 2]
    left_valid = left_sensor.data.distances >= 0.0
    right_valid = right_sensor.data.distances >= 0.0

    left_high = torch.where(left_valid, left_hit_z, torch.full_like(left_hit_z, -torch.inf)).max(dim=-1).values
    right_high = torch.where(right_valid, right_hit_z, torch.full_like(right_hit_z, -torch.inf)).max(dim=-1).values
    left_low = torch.where(left_valid, left_hit_z, torch.full_like(left_hit_z, torch.inf)).min(dim=-1).values
    right_low = torch.where(right_valid, right_hit_z, torch.full_like(right_hit_z, torch.inf)).min(dim=-1).values
    left_valid_count = torch.sum(left_valid, dim=-1)
    right_valid_count = torch.sum(right_valid, dim=-1)

    left_obstacle = (left_valid_count >= 2) & ((left_high - left_low) > obstacle_height_threshold)
    right_obstacle = (right_valid_count >= 2) & ((right_high - right_low) > obstacle_height_threshold)

    left_height = body_link_pos_w[:, asset_cfg.body_ids[0], 2]
    right_height = body_link_pos_w[:, asset_cfg.body_ids[1], 2]
    left_clearance = left_height - left_high - height_offset
    right_clearance = right_height - right_high - height_offset

    left_swing = ~is_contact[:, 0]
    right_swing = ~is_contact[:, 1]
    left_penalty = torch.clamp(min_clearance - left_clearance, min=0.0, max=max_penalty)
    right_penalty = torch.clamp(min_clearance - right_clearance, min=0.0, max=max_penalty)
    penalty = left_penalty * (left_swing & left_obstacle).float()
    penalty += right_penalty * (right_swing & right_obstacle).float()

    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            active = ((linear_norm + angular_norm) > command_threshold).float()
            penalty = penalty * active
    if terrain_names is not None:
        command_term = env.command_manager.get_term(command_name or "base_velocity")
        terrain_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for terrain_name in terrain_names:
            if terrain_name in command_term.terrain_name_indices:
                terrain_mask |= command_term.terrain_name_indices[terrain_name]
        penalty = penalty * terrain_mask.to(penalty.dtype)
    return penalty


def feet_close_xy_gauss(
    env: ManagerBasedRlEnv,
    threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std: float = 0.1,
    signed_distance: bool = False,
) -> torch.Tensor:
    """Penalize when feet are too close together in the y distance."""
    asset: Entity = env.scene[asset_cfg.name]
    body_link_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]

    left_foot_xy = body_link_pos_w[:, 0, :2]
    right_foot_xy = body_link_pos_w[:, 1, :2]
    heading_w = asset.data.heading_w

    cos_heading = torch.cos(heading_w)
    sin_heading = torch.sin(heading_w)

    left_y = -sin_heading * left_foot_xy[:, 0] + cos_heading * left_foot_xy[:, 1]
    right_y = -sin_heading * right_foot_xy[:, 0] + cos_heading * right_foot_xy[:, 1]
    feet_distance_y = left_y - right_y
    if not signed_distance:
        feet_distance_y = torch.abs(feet_distance_y)

    return torch.exp(-torch.clamp(threshold - feet_distance_y, min=0.0) / std**2) - 1


def volume_points_penetration(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    tolerance: float = 0.0,
    curriculum_start_step: int = 0,
    curriculum_end_step: int = 0,
    curriculum_command_name: str | None = None,
    curriculum_terrain_names: tuple[str, ...] | None = None,
    terrain_weight_scales: dict[str, float] | None = None,
) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_name]
    penetration = sensor.data.penetration_offset
    points_vel = sensor.data.points_vel_w

    penetration_depth = torch.linalg.vector_norm(penetration.reshape(env.num_envs, -1, 3), dim=-1)
    in_obstacle = (penetration_depth > tolerance).float()
    points_vel_norm = torch.linalg.vector_norm(points_vel.reshape(env.num_envs, -1, 3), dim=-1)
    velocity_times_penetration = in_obstacle * (points_vel_norm + 1e-6) * penetration_depth
    cost = torch.sum(velocity_times_penetration, dim=-1)
    if terrain_weight_scales is not None:
        if curriculum_command_name is None:
            raise ValueError("`curriculum_command_name` is required with `terrain_weight_scales`.")
        command_term = env.command_manager.get_term(curriculum_command_name)
        terrain_scale = torch.ones(env.num_envs, device=env.device, dtype=cost.dtype)
        for terrain_name, weight_scale in terrain_weight_scales.items():
            terrain_scale = torch.where(
                command_term.terrain_name_indices[terrain_name],
                torch.as_tensor(weight_scale, device=env.device, dtype=cost.dtype),
                terrain_scale,
            )
        cost = cost * terrain_scale
    if curriculum_end_step > curriculum_start_step:
        progress = (env.common_step_counter - curriculum_start_step) / float(
            curriculum_end_step - curriculum_start_step
        )
        scale = torch.as_tensor(progress, device=env.device, dtype=cost.dtype).clamp(0.0, 1.0)
        if curriculum_terrain_names is None:
            cost = cost * scale
        else:
            if curriculum_command_name is None:
                raise ValueError("`curriculum_command_name` is required with `curriculum_terrain_names`.")
            command_term = env.command_manager.get_term(curriculum_command_name)
            curriculum_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            for terrain_name in curriculum_terrain_names:
                curriculum_mask |= command_term.terrain_name_indices[terrain_name]
            cost = cost * torch.where(curriculum_mask, scale, torch.ones_like(cost))
    return cost


def motors_power_square(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_stiffness: bool = True,
    normalize_by_num_joints: bool = False,
) -> torch.Tensor:
    return _motors_power_square_general(
        env=env,
        asset_cfg=asset_cfg,
        normalize_by_stiffness=normalize_by_stiffness,
        normalize_by_num_joints=normalize_by_num_joints,
    )


def applied_torque_limits_by_ratio(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    limit_ratio: float = 0.8,
) -> torch.Tensor:
    """Penalize when the applied torque exceeds a ratio of torque limits."""
    return _applied_torque_limits_by_ratio_general(
        env=env,
        asset_cfg=asset_cfg,
        limit_ratio=limit_ratio,
    )


def undesired_contacts(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene[sensor_name]
    is_contact = torch.max(torch.linalg.vector_norm(contact_sensor.data.force_history, dim=-1), dim=2)[0] > threshold
    return torch.sum(is_contact.float(), dim=1)
