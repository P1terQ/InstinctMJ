from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch
from mjlab.managers import ManagerTermBase, SceneEntityCfg
from mjlab.utils.lab_api import math as math_utils

import instinct_mj.utils.math as instinct_math

from mjlab.utils.lab_api.math import matrix_from_quat, subtract_frame_transforms, quat_apply_inverse

def robot_body_pos_b(env, anchor_cfg=SceneEntityCfg("robot", body_names=()), body_cfg=SceneEntityCfg("robot", body_names=())):
    asset = env.scene[anchor_cfg.name]
    ap = asset.data.body_link_pos_w[:, anchor_cfg.body_ids[0]]
    aq = asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]
    bp = asset.data.body_link_pos_w[:, body_cfg.body_ids]
    bq = asset.data.body_link_quat_w[:, body_cfg.body_ids]
    p, _ = subtract_frame_transforms(ap[:, None, :].expand_as(bp), aq[:, None, :].expand(-1, bp.shape[1], -1), bp, bq)
    return p.reshape(env.num_envs, -1)

def robot_body_ori_b(env, anchor_cfg=SceneEntityCfg("robot", body_names=()), body_cfg=SceneEntityCfg("robot", body_names=())):
    asset = env.scene[anchor_cfg.name]
    ap = asset.data.body_link_pos_w[:, anchor_cfg.body_ids[0]]
    aq = asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]
    bp = asset.data.body_link_pos_w[:, body_cfg.body_ids]
    bq = asset.data.body_link_quat_w[:, body_cfg.body_ids]
    _, q = subtract_frame_transforms(ap[:, None, :].expand(-1, bp.shape[1], -1), aq[:, None, :].expand(-1, bp.shape[1], -1), bp, bq)
    return matrix_from_quat(q)[..., :2].reshape(env.num_envs, -1)

def robot_body_lin_vel_b(env, anchor_cfg=SceneEntityCfg("robot", body_names=()), body_cfg=SceneEntityCfg("robot", body_names=())):
    asset = env.scene[anchor_cfg.name]
    v = asset.data.body_link_lin_vel_w[:, body_cfg.body_ids]
    q = asset.data.body_link_quat_w[:, body_cfg.body_ids]
    return quat_apply_inverse(q.reshape(-1,4), v.reshape(-1,3)).reshape(env.num_envs, -1)

def robot_body_ang_vel_b(env, anchor_cfg=SceneEntityCfg("robot", body_names=()), body_cfg=SceneEntityCfg("robot", body_names=())):
    asset = env.scene[anchor_cfg.name]
    v = asset.data.body_link_ang_vel_w[:, body_cfg.body_ids]
    q = asset.data.body_link_quat_w[:, body_cfg.body_ids]
    return quat_apply_inverse(q.reshape(-1,4), v.reshape(-1,3)).reshape(env.num_envs, -1)

if TYPE_CHECKING:
    from mjlab.entity import Entity as Articulation
    from mjlab.envs import ManagerBasedRlEnv as ManagerBasedEnv
    from mjlab.managers import ObservationTermCfg


class base_pos_offset_since_motion_refresh(ManagerTermBase):
    """Compute short-term/local base position offset since the last motion reference refresh. It is a bit more local
    than get base_pos_w directly. But not good for long-term tracking and for policy observation.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(env)
        reference_cfg = cfg.params.get("reference_cfg", SceneEntityCfg("motion_reference"))
        self.motion_reference = env.scene[reference_cfg.name]
        asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.asset = env.scene[asset_cfg.name]

        self.base_pos_marker = torch.zeros_like(self.asset.data.root_link_pos_w)  # (num_envs, 3)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self.base_pos_marker[env_ids] = self.asset.data.root_link_pos_w[env_ids]

    def __call__(
        self,
        env: ManagerBasedEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        reference_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    ) -> torch.Tensor:
        landmarker_refresh_mask = self.motion_reference.time_passed_from_update < env.step_dt
        # (num_envs, 3)
        self.base_pos_marker[landmarker_refresh_mask] = self.asset.data.root_link_pos_w[landmarker_refresh_mask]
        # (num_envs, 3)
        base_pos_offset = self.asset.data.root_link_pos_w - self.base_pos_marker
        return base_pos_offset  # (num_envs, 3)


def planar_pose_delta(
    previous_pos_w: torch.Tensor,
    previous_quat_w: torch.Tensor,
    current_pos_w: torch.Tensor,
    current_quat_w: torch.Tensor,
) -> torch.Tensor:
    """Return current planar motion expressed in the previous yaw frame."""
    translation_w = current_pos_w - previous_pos_w
    previous_yaw = math_utils.euler_xyz_from_quat(previous_quat_w)[2]
    current_yaw = math_utils.euler_xyz_from_quat(current_quat_w)[2]
    cos_yaw = torch.cos(previous_yaw)
    sin_yaw = torch.sin(previous_yaw)
    delta_x = cos_yaw * translation_w[:, 0] + sin_yaw * translation_w[:, 1]
    delta_y = -sin_yaw * translation_w[:, 0] + cos_yaw * translation_w[:, 1]
    delta_yaw = math_utils.wrap_to_pi(current_yaw - previous_yaw)
    return torch.stack((delta_x, delta_y, delta_yaw), dim=-1)


class base_delta_pose(ManagerTermBase):
    """Measure one-step relative base motion without exposing a world pose."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(env)
        asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.asset = env.scene[asset_cfg.name]
        self._previous_pos_w = self.asset.data.root_link_pos_w.clone()
        self._previous_quat_w = self.asset.data.root_link_quat_w.clone()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._previous_pos_w[env_ids] = self.asset.data.root_link_pos_w[env_ids]
        self._previous_quat_w[env_ids] = self.asset.data.root_link_quat_w[env_ids]

    def __call__(
        self,
        env: ManagerBasedEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        del asset_cfg
        current_pos_w = self.asset.data.root_link_pos_w
        current_quat_w = self.asset.data.root_link_quat_w
        delta = planar_pose_delta(
            self._previous_pos_w,
            self._previous_quat_w,
            current_pos_w,
            current_quat_w,
        )
        delta[env.episode_length_buf == 0] = 0.0
        self._previous_pos_w.copy_(current_pos_w)
        self._previous_quat_w.copy_(current_quat_w)
        return delta


def base_heading_w(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """The heading direction of the robot base in world frame.
    Returns:
        (num_envs, 1)
    """
    asset: Articulation = env.scene[asset_cfg.name]
    base_heading_w = math_utils.euler_xyz_from_quat(asset.data.root_link_quat_w)[2]
    base_heading_w = math_utils.wrap_to_pi(base_heading_w)  # wrap to [-pi, pi]
    base_heading_w = base_heading_w.unsqueeze(-1)  # (num_envs, 1)
    return base_heading_w


def root_tannorm_w(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The orientation of the root link in tangent-normal representation.
    Returns:
        (num_envs, 6)
    """
    asset: Articulation = env.scene[asset_cfg.name]
    root_quat_w = asset.data.root_link_quat_w
    root_tannorm = instinct_math.quat_to_tan_norm(root_quat_w)
    return root_tannorm


def link_pos_b(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), in_base_frame: bool = True
) -> torch.Tensor:
    """The link positions in the robot base frame.
    Returns:
        (num_envs, num_links, 3)
    """
    asset: Articulation = env.scene[asset_cfg.name]
    link_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
    if in_base_frame:
        link_pos = math_utils.transform_points(
            link_pos_w,
            *math_utils.subtract_frame_transforms(
                asset.data.root_link_pos_w,
                asset.data.root_link_quat_w,
            ),
        )
    else:
        link_pos = link_pos_w
    return link_pos


def link_quat_b(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), in_base_frame: bool = True
) -> torch.Tensor:
    """The link orientations in the robot base frame.
    Returns:
        (num_envs, num_links, 4)
    """
    asset: Articulation = env.scene[asset_cfg.name]
    link_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids]
    if in_base_frame:
        link_quat = math_utils.quat_mul(
            math_utils.quat_inv(asset.data.root_link_quat_w).unsqueeze(1).expand(-1, link_quat_w.shape[1], -1),
            link_quat_w,
        )
    else:
        link_quat = link_quat_w
    return link_quat


def link_tannorm_b(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), in_base_frame: bool = True
) -> torch.Tensor:
    """The link orientations in tangent-normal representation in the robot base frame.
    Returns:
        (num_envs, num_links, 6)
    """
    asset: Articulation = env.scene[asset_cfg.name]
    link_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids]
    if in_base_frame:
        link_quat = math_utils.quat_mul(
            math_utils.quat_inv(asset.data.root_link_quat_w).unsqueeze(1).expand(-1, link_quat_w.shape[1], -1),
            link_quat_w,
        )
    else:
        link_quat = link_quat_w
    link_tannorm = instinct_math.quat_to_tan_norm(link_quat)
    return link_tannorm
