"""Register pose-aligned depth parkour tasks for Unitree quadrupeds."""

from instinct_mj.tasks.registry import register_instinct_task

from instinct_mj.rl import PrivilegedTeacherStudentRunner, SegmentMatchingRunner

from .agents import (
  A2DepthParkourRunnerCfg,
  A2RouteOneStageRunnerCfg,
  A2RouteSegmentMatchingStudentRunnerCfg,
  A2RouteStudentRunnerCfg,
  A2RouteTeacherRunnerCfg,
  Go2DepthParkourRunnerCfg,
  RouteOneStageRunnerCfg,
  RouteSegmentMatchingStudentRunnerCfg,
  RouteStudentRunnerCfg,
  RouteTeacherRunnerCfg,
)


def _go2_env_cfg(play: bool):
  from .quadruped_depth_parkour_cfg import go2_depth_parkour_env_cfg

  return go2_depth_parkour_env_cfg(play=play)


def _a2_env_cfg(play: bool):
  from .quadruped_depth_parkour_cfg import a2_depth_parkour_env_cfg

  return a2_depth_parkour_env_cfg(play=play)


def _route_env_cfg(robot_name: str, observation_mode: str, play: bool):
  from .quadruped_route_parkour_cfg import quadruped_route_parkour_env_cfg

  return quadruped_route_parkour_env_cfg(
    robot_name,
    observation_mode=observation_mode,
    play=play,
  )


register_instinct_task(
  task_id="Instinct-Parkour-Depth-Belief-Go2-v0",
  env_cfg_factory=lambda: _go2_env_cfg(play=False),
  play_env_cfg_factory=lambda: _go2_env_cfg(play=True),
  instinct_rl_cfg_factory=Go2DepthParkourRunnerCfg,
)

register_instinct_task(
  task_id="Instinct-Parkour-Depth-Belief-A2-v0",
  env_cfg_factory=lambda: _a2_env_cfg(play=False),
  play_env_cfg_factory=lambda: _a2_env_cfg(play=True),
  instinct_rl_cfg_factory=A2DepthParkourRunnerCfg,
)


register_instinct_task(
  task_id="Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1",
  env_cfg_factory=lambda: _route_env_cfg("go2", "depth", False),
  play_env_cfg_factory=lambda: _route_env_cfg("go2", "depth", True),
  instinct_rl_cfg_factory=RouteOneStageRunnerCfg,
)

register_instinct_task(
  task_id="Instinct-Parkour-Route-Teacher-Go2-v1",
  env_cfg_factory=lambda: _route_env_cfg("go2", "teacher", False),
  play_env_cfg_factory=lambda: _route_env_cfg("go2", "teacher", True),
  instinct_rl_cfg_factory=RouteTeacherRunnerCfg,
)

register_instinct_task(
  task_id="Instinct-Parkour-Route-Depth-Belief-Student-Go2-v1",
  env_cfg_factory=lambda: _route_env_cfg("go2", "depth", False),
  play_env_cfg_factory=lambda: _route_env_cfg("go2", "depth", True),
  instinct_rl_cfg_factory=RouteStudentRunnerCfg,
  runner_cls=PrivilegedTeacherStudentRunner,
)

register_instinct_task(
  task_id="Instinct-Parkour-Route-Depth-Belief-SegmentMatching-Go2-v1",
  env_cfg_factory=lambda: _route_env_cfg("go2", "depth", False),
  play_env_cfg_factory=lambda: _route_env_cfg("go2", "depth", True),
  instinct_rl_cfg_factory=RouteSegmentMatchingStudentRunnerCfg,
  runner_cls=SegmentMatchingRunner,
)

register_instinct_task(
  task_id="Instinct-Parkour-Route-Depth-Belief-OneStage-A2-v1",
  env_cfg_factory=lambda: _route_env_cfg("a2", "depth", False),
  play_env_cfg_factory=lambda: _route_env_cfg("a2", "depth", True),
  instinct_rl_cfg_factory=A2RouteOneStageRunnerCfg,
)

register_instinct_task(
  task_id="Instinct-Parkour-Route-Teacher-A2-v1",
  env_cfg_factory=lambda: _route_env_cfg("a2", "teacher", False),
  play_env_cfg_factory=lambda: _route_env_cfg("a2", "teacher", True),
  instinct_rl_cfg_factory=A2RouteTeacherRunnerCfg,
)

register_instinct_task(
  task_id="Instinct-Parkour-Route-Depth-Belief-Student-A2-v1",
  env_cfg_factory=lambda: _route_env_cfg("a2", "depth", False),
  play_env_cfg_factory=lambda: _route_env_cfg("a2", "depth", True),
  instinct_rl_cfg_factory=A2RouteStudentRunnerCfg,
  runner_cls=PrivilegedTeacherStudentRunner,
)

register_instinct_task(
  task_id="Instinct-Parkour-Route-Depth-Belief-SegmentMatching-A2-v1",
  env_cfg_factory=lambda: _route_env_cfg("a2", "depth", False),
  play_env_cfg_factory=lambda: _route_env_cfg("a2", "depth", True),
  instinct_rl_cfg_factory=A2RouteSegmentMatchingStudentRunnerCfg,
  runner_cls=SegmentMatchingRunner,
)
