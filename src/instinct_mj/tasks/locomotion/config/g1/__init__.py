"""Register Instinct Mj locomotion G1 tasks."""

from instinct_mj.tasks.registry import register_instinct_task
from instinct_mj.rl.amp_runner import AmpOnPolicyRunner

from .blind_amp_rl_cfg import g1_blind_amp_rough_no_shoe_instinct_rl_cfg
from .rl_cfgs import g1_locomotion_instinct_rl_cfg


def _locomotion_flat_env_cfg(play: bool):
    from .flat_env_cfg import instinct_g1_locomotion_flat_env_cfg

    return instinct_g1_locomotion_flat_env_cfg(play=play)


def _blind_amp_rough_no_shoe_env_cfg(play: bool):
    from .blind_amp_rough_env_cfg import instinct_g1_blind_amp_rough_no_shoe_env_cfg

    return instinct_g1_blind_amp_rough_no_shoe_env_cfg(play=play)


register_instinct_task(
    task_id="Instinct-G1-Blind-AMP-Rough-NoShoe",
    env_cfg_factory=lambda: _blind_amp_rough_no_shoe_env_cfg(play=False),
    play_env_cfg_factory=lambda: _blind_amp_rough_no_shoe_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_blind_amp_rough_no_shoe_instinct_rl_cfg,
    runner_cls=AmpOnPolicyRunner,
)


register_instinct_task(
    task_id="Instinct-Locomotion-Flat-G1-v0",
    env_cfg_factory=lambda: _locomotion_flat_env_cfg(play=False),
    play_env_cfg_factory=lambda: _locomotion_flat_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_locomotion_instinct_rl_cfg,
)

register_instinct_task(
    task_id="Instinct-Locomotion-Flat-G1-Play-v0",
    env_cfg_factory=lambda: _locomotion_flat_env_cfg(play=True),
    play_env_cfg_factory=lambda: _locomotion_flat_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_locomotion_instinct_rl_cfg,
)
