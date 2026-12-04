"""Unitree Go2 and A2 asset definitions for mjlab parkour tasks."""

from __future__ import annotations

import copy
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg


_RESOURCE_DIR = Path(__file__).resolve().parent / "resources"
GO2_MJCF_PATH = _RESOURCE_DIR / "unitree_go2" / "xml" / "go2.xml"
A2_MJCF_PATH = _RESOURCE_DIR / "unitree_a2" / "xml" / "a2.xml"


def _get_spec(path: Path) -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(path))


_FOOT_COLLISION_EXPR = "^[FR][LR]_foot_collision$"
_FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={_FOOT_COLLISION_EXPR: 3, ".*_collision": 1},
  priority={_FOOT_COLLISION_EXPR: 1},
  friction={_FOOT_COLLISION_EXPR: (0.6,)},
  solimp={_FOOT_COLLISION_EXPR: (0.9, 0.95, 0.023)},
  contype=1,
  conaffinity=0,
)


_QUADRUPED_INIT_JOINTS = {
  ".*thigh_joint": 0.9,
  ".*calf_joint": -1.8,
  ".*R_hip_joint": 0.1,
  ".*L_hip_joint": -0.1,
}


def _make_robot_cfg(
  *,
  path: Path,
  height: float,
  hip_gains: tuple[float, float, float, float],
  thigh_gains: tuple[float, float, float, float],
  calf_gains: tuple[float, float, float, float],
) -> EntityCfg:
  def spec_fn() -> mujoco.MjSpec:
    return _get_spec(path)

  def actuator(pattern: str, gains: tuple[float, float, float, float]) -> BuiltinPositionActuatorCfg:
    stiffness, damping, effort_limit, armature = gains
    return BuiltinPositionActuatorCfg(
      target_names_expr=(pattern,),
      stiffness=stiffness,
      damping=damping,
      effort_limit=effort_limit,
      armature=armature,
    )

  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, height),
      joint_pos=copy.deepcopy(_QUADRUPED_INIT_JOINTS),
      joint_vel={".*": 0.0},
    ),
    collisions=(copy.deepcopy(_FULL_COLLISION),),
    spec_fn=spec_fn,
    articulation=EntityArticulationInfoCfg(
      actuators=(
        actuator(".*hip_.*", hip_gains),
        actuator(".*thigh_.*", thigh_gains),
        actuator(".*calf_.*", calf_gains),
      ),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


def get_go2_robot_cfg() -> EntityCfg:
  """Return a fresh Unitree Go2 entity configuration."""
  return _make_robot_cfg(
    path=GO2_MJCF_PATH,
    height=0.32,
    hip_gains=(20.0, 1.0, 23.5, 0.01),
    thigh_gains=(20.0, 1.0, 23.5, 0.01),
    calf_gains=(40.0, 2.0, 45.0, 0.02),
  )


def get_a2_robot_cfg() -> EntityCfg:
  """Return a fresh Unitree A2 entity configuration."""
  return _make_robot_cfg(
    path=A2_MJCF_PATH,
    height=0.40,
    hip_gains=(100.0, 4.0, 120.0, 0.03),
    thigh_gains=(100.0, 4.0, 120.0, 0.03),
    calf_gains=(150.0, 6.0, 180.0, 0.03),
  )


__all__ = [
  "A2_MJCF_PATH",
  "GO2_MJCF_PATH",
  "get_a2_robot_cfg",
  "get_go2_robot_cfg",
]
