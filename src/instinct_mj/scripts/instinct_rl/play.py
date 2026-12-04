"""Play Instinct-RL policies on mjlab tasks."""

from __future__ import annotations

import json
import os
import re
import sys
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mjlab
import numpy as np
import torch
import tyro
from instinct_rl.runners import OnPolicyRunner
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

import instinct_mj.tasks  # noqa: F401
from instinct_mj.envs import InstinctRlEnv
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.tasks.registry import list_tasks, load_env_cfg, load_instinct_rl_cfg, load_runner_cls
from instinct_mj.utils.motion_validation import validate_tracking_motion_file


@dataclass(frozen=True)
class PlayConfig:
    agent: Literal["zero", "random", "trained"] = "trained"
    motion_file: str | None = None
    registry_name: str | None = None
    checkpoint_file: str | None = None
    load_run: str | None = None
    checkpoint_pattern: str | None = None
    num_envs: int | None = None
    device: str | None = None
    viewer: Literal["auto", "native", "viser", "none"] = "auto"
    max_steps: int | None = None
    video: bool = False
    video_length: int = 400
    video_dir: str | None = None
    video_height: int | None = None
    video_width: int | None = None
    export_onnx: bool = False
    onnx_output_dir: str | None = None
    use_onnx: bool = False
    onnx_model_dir: str | None = None
    no_debug_vis: bool = False
    no_resume: bool = False
    no_terminations: bool = False
    debug_camera_vis: bool = False
    debug_terrain_scan_vis: bool = False
    debug_foot_scan_vis: bool = False
    debug_virtual_edge_vis: bool = False
    debug_volume_points_vis: bool = False
    debug_scan_rays: bool = False
    debug_depth_image: bool = False
    debug_attention: bool = False
    depth_ablation: Literal["normal", "zero", "shuffle"] = "normal"
    depth_ablation_log_interval: int = 100
    debug_depth_follow_viewer: bool = True
    debug_depth_env_idx: int = 0
    debug_depth_scale: int = 5
    debug_lock_env_camera: bool = False
    eval_summary: bool = False
    eval_gap_diagnostics: bool = False
    eval_policy: Literal["student", "blind", "depth"] = "student"


class _ViewerEnvAdapter:
    """Adapter so mjlab viewers can consume instinct_rl vec envs."""

    def __init__(self, vec_env: InstinctRlVecEnvWrapper):
        self._vec_env = vec_env
        self.num_envs = vec_env.num_envs
        self._policy_reset = None

    @property
    def device(self):
        return self._vec_env.device

    @property
    def cfg(self):
        return self._vec_env.cfg

    @property
    def unwrapped(self):
        return self._vec_env.unwrapped

    def get_observations(self):
        obs, _ = self._vec_env.get_observations()
        return obs

    def step(self, actions):
        result = self._vec_env.step(actions)
        if self._policy_reset is not None:
            self._policy_reset(result[2])
        return result

    def set_policy_reset(self, reset_fn) -> None:
        self._policy_reset = reset_fn

    def reset(self):
        return self._vec_env.reset()

    def close(self):
        return self._vec_env.close()


def _resolve_device(device: str | None) -> str:
    if device is not None:
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _resolve_viewer_backend(viewer: str) -> str:
    if viewer != "auto":
        return viewer
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return "native" if has_display else "viser"


def _disable_headless_debug_visualization(env_cfg) -> None:
    """Disable GUI-dependent debug visualizations for headless play runs."""
    scene = getattr(env_cfg, "scene", None)
    if scene is not None:
        sensors = getattr(scene, "sensors", ())
        for sensor_cfg in sensors:
            if getattr(sensor_cfg, "debug_vis", None) is not None:
                if getattr(sensor_cfg, "reference_entity_name", None) is not None:
                    continue
                sensor_cfg.debug_vis = False

    commands = getattr(env_cfg, "commands", None)
    if isinstance(commands, dict):
        for command_cfg in commands.values():
            if getattr(command_cfg, "debug_vis", None) is not None:
                command_cfg.debug_vis = False

    observations = getattr(env_cfg, "observations", None)
    if isinstance(observations, dict):
        for group_cfg in observations.values():
            if group_cfg is None:
                continue
            terms = getattr(group_cfg, "terms", None)
            if not isinstance(terms, dict):
                continue
            for term_cfg in terms.values():
                params = getattr(term_cfg, "params", None)
                if isinstance(params, dict) and "debug_vis" in params:
                    params["debug_vis"] = False


def _enable_camera_debug_visualization(env_cfg) -> None:
    scene = getattr(env_cfg, "scene", None)
    sensors = getattr(scene, "sensors", ()) if scene is not None else ()
    for sensor_cfg in sensors:
        if getattr(sensor_cfg, "name", None) == "camera":
            if getattr(sensor_cfg, "debug_vis", None) is None:
                raise ValueError("Camera sensor does not support debug visualization.")
            sensor_cfg.debug_vis = True
            return
    raise ValueError("Camera debug visualization requires a task with a `camera` sensor.")


def _enable_terrain_scan_debug_visualization(env_cfg, *, show_rays: bool = False) -> None:
    scene = getattr(env_cfg, "scene", None)
    sensors = getattr(scene, "sensors", ()) if scene is not None else ()
    for sensor_cfg in sensors:
        if getattr(sensor_cfg, "name", None) == "terrain_scan":
            if getattr(sensor_cfg, "debug_vis", None) is None:
                raise ValueError("Terrain scan sensor does not support debug visualization.")
            sensor_cfg.debug_vis = True
            viz_cfg = getattr(sensor_cfg, "viz", None)
            if viz_cfg is not None:
                if hasattr(viz_cfg, "show_rays"):
                    viz_cfg.show_rays = show_rays
                if hasattr(viz_cfg, "hit_sphere_radius"):
                    viz_cfg.hit_sphere_radius = 0.45
                if hasattr(viz_cfg, "hit_sphere_color"):
                    viz_cfg.hit_sphere_color = (1.0, 0.0, 1.0, 1.0)
                if hasattr(viz_cfg, "hit_color"):
                    viz_cfg.hit_color = (1.0, 0.0, 1.0, 0.9)
            print(
                "[INFO] Terrain scan debug visualization enabled "
                f"(show_rays={show_rays}). Press `R` in the native viewer to toggle debug overlays."
            )
            return
    raise ValueError("Terrain scan debug visualization requires a task with a `terrain_scan` sensor.")


def _enable_foot_scan_debug_visualization(env_cfg, *, show_rays: bool = False) -> None:
    scene = getattr(env_cfg, "scene", None)
    sensors = getattr(scene, "sensors", ()) if scene is not None else ()
    enabled_names: list[str] = []
    for sensor_cfg in sensors:
        sensor_name = getattr(sensor_cfg, "name", None)
        if sensor_name not in ("left_height_scanner", "right_height_scanner", "leg_volume_points"):
            continue
        if getattr(sensor_cfg, "debug_vis", None) is None:
            raise ValueError(f"Foot scan sensor `{sensor_name}` does not support debug visualization.")
        sensor_cfg.debug_vis = True
        enabled_names.append(str(sensor_name))
        viz_cfg = getattr(sensor_cfg, "viz", None)
        if viz_cfg is not None:
            if hasattr(viz_cfg, "show_rays"):
                viz_cfg.show_rays = show_rays
            if hasattr(viz_cfg, "hit_sphere_radius"):
                viz_cfg.hit_sphere_radius = 0.08
            if hasattr(viz_cfg, "hit_sphere_color"):
                viz_cfg.hit_sphere_color = (0.0, 1.0, 0.2, 1.0)
            if hasattr(viz_cfg, "hit_color"):
                viz_cfg.hit_color = (0.0, 1.0, 0.2, 0.95)
    if not enabled_names:
        raise ValueError(
            "Foot scan debug visualization requires `left_height_scanner`, "
            "`right_height_scanner`, or `leg_volume_points` sensors."
        )
    print(
        "[INFO] Foot scan debug visualization enabled for "
        f"{', '.join(enabled_names)} (show_rays={show_rays}). "
        "Press `R` in the native viewer to toggle debug overlays."
    )


def _enable_virtual_edge_debug_visualization(env) -> None:
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    if terrain is None or not hasattr(terrain, "set_debug_vis"):
        raise ValueError("Virtual edge debug visualization requires a terrain with `set_debug_vis()` support.")
    if not terrain.set_debug_vis(True):
        raise RuntimeError("Failed to enable virtual edge debug visualization.")
    print("[INFO] Virtual edge debug visualization enabled. Press `R` in the native viewer to toggle debug overlays.")


def _enable_native_show_all_envs_for_terrain_scan(viewer, *, enabled: bool, num_envs: int) -> bool:
    if not enabled or num_envs <= 1:
        return False
    if not hasattr(viewer, "_show_all_envs"):
        return False
    viewer._show_all_envs = True
    return True


def _enable_env_camera_lock(env_cfg, *, env_idx: int) -> None:
    viewer_cfg = getattr(env_cfg, "viewer", None)
    if viewer_cfg is None or not hasattr(viewer_cfg, "OriginType"):
        raise ValueError("Env camera lock requires an mjlab ViewerConfig.")
    viewer_cfg.origin_type = viewer_cfg.OriginType.ASSET_ROOT
    viewer_cfg.entity_name = "robot"
    viewer_cfg.body_name = None
    viewer_cfg.env_idx = max(0, int(env_idx))


def _install_native_env_camera_lock_keys(viewer: NativeMujocoViewer) -> None:
    original_callback = getattr(viewer, "user_key_callback", None)

    def _key_callback(key: int) -> None:
        from mjlab.viewer.native.keys import KEY_LEFT_BRACKET, KEY_RIGHT_BRACKET

        if key == KEY_LEFT_BRACKET:
            viewer.request_action("PREV_ENV")
        elif key == KEY_RIGHT_BRACKET:
            viewer.request_action("NEXT_ENV")
        if original_callback is not None:
            original_callback(key)

    viewer.user_key_callback = _key_callback


def _resolve_observation_component_slice(
    obs_segments: dict[str, tuple[int, ...]],
    component_name: str,
) -> tuple[slice, tuple[int, ...]]:
    start = 0
    for term_name, term_shape in obs_segments.items():
        term_size = 1
        for dim in term_shape:
            term_size *= int(dim)
        if term_name == component_name:
            return slice(start, start + term_size), term_shape
        start += term_size
    raise ValueError(f"Policy observations do not contain `{component_name}`.")


def _camera_image_shape(vec_env: InstinctRlVecEnvWrapper) -> tuple[int, int]:
    try:
        camera = vec_env.unwrapped.scene.sensors["camera"]
    except Exception as exc:
        raise ValueError("Depth image debug requires a task with a `camera` sensor.") from exc
    output = None
    camera_data = getattr(camera, "data", None)
    camera_output = getattr(camera_data, "output", None)
    if camera_output is not None:
        output = camera_output.get("distance_to_image_plane_noised")
        if output is None:
            output = camera_output.get("distance_to_image_plane")
    if output is None:
        image_shape = getattr(camera, "image_shape", None)
        if image_shape is not None:
            return tuple(int(dim) for dim in image_shape)
        raise ValueError("Depth image debug requires a camera depth output.")
    return int(output.shape[1]), int(output.shape[2])


def _show_debug_depth_image(
    observations: torch.Tensor,
    *,
    depth_slice: slice,
    image_shape: tuple[int, int],
    frame_offset: int,
    env_idx: int,
    scale_up_vis: int,
    component_name: str,
) -> None:
    import cv2

    if env_idx < 0 or env_idx >= observations.shape[0]:
        raise ValueError(f"debug_depth_env_idx={env_idx} is outside num_envs={observations.shape[0]}.")
    height, width = image_shape
    depth_size = height * width
    if depth_slice.stop is None or depth_slice.start is None:
        raise ValueError("Depth observation slice must have concrete bounds.")
    if depth_slice.stop - depth_slice.start < frame_offset + depth_size:
        raise ValueError(
            f"`{component_name}` has {depth_slice.stop - depth_slice.start} values, "
            f"but frame_offset={frame_offset} and camera image shape {image_shape} need "
            f"{frame_offset + depth_size}."
        )

    frame_start = depth_slice.start + frame_offset
    depth = observations[env_idx, frame_start : frame_start + depth_size].reshape(height, width)
    depth = torch.nan_to_num(depth.detach(), nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    image = (depth * 255.0).cpu().numpy().astype("uint8")
    image = cv2.resize(
        image,
        (width * scale_up_vis, height * scale_up_vis),
        interpolation=cv2.INTER_NEAREST,
    )
    window_name = f"policy_{component_name}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    if hasattr(cv2, "setWindowTitle"):
        cv2.setWindowTitle(window_name, f"{window_name} env={env_idx}")
    cv2.imshow(window_name, image)
    cv2.waitKey(1)


def _show_debug_depth_attention(
    observations: torch.Tensor,
    attention: torch.Tensor,
    *,
    depth_slice: slice,
    image_shape: tuple[int, int],
    frame_offset: int,
    env_idx: int,
    scale_up_vis: int,
    component_name: str,
    diagnostics: dict[str, float | str] | None = None,
) -> None:
    import cv2

    if env_idx < 0 or env_idx >= observations.shape[0]:
        raise ValueError(f"debug_depth_env_idx={env_idx} is outside num_envs={observations.shape[0]}.")
    if attention.ndim != 2 or attention.shape[0] <= env_idx or attention.shape[1] <= 1:
        return
    height, width = image_shape
    depth_size = height * width
    if depth_slice.stop is None or depth_slice.start is None:
        raise ValueError("Depth observation slice must have concrete bounds.")
    if depth_slice.stop - depth_slice.start < frame_offset + depth_size:
        raise ValueError(
            f"`{component_name}` has {depth_slice.stop - depth_slice.start} values, "
            f"but frame_offset={frame_offset} and camera image shape {image_shape} need "
            f"{frame_offset + depth_size}."
        )

    frame_start = depth_slice.start + frame_offset
    depth = observations[env_idx, frame_start : frame_start + depth_size].reshape(height, width)
    depth = torch.nan_to_num(depth.detach(), nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    depth_image = (depth * 255.0).cpu().numpy().astype("uint8")

    token_weights = attention[env_idx, 1:].detach()
    token_count = int(token_weights.numel())
    token_height = max(1, round(height / 2))
    token_width = max(1, round(width / 2))
    if token_height * token_width != token_count:
        return
    visual_mass_tensor = token_weights.sum().clamp(0.0, 1.0)
    spatial_weights = token_weights.reshape(token_height, token_width)
    spatial_weights = spatial_weights / visual_mass_tensor.clamp_min(1.0e-6)
    spatial_weights = spatial_weights / spatial_weights.amax().clamp_min(1.0e-6)
    spatial_map = cv2.resize(
        spatial_weights.cpu().numpy(), (width, height), interpolation=cv2.INTER_LINEAR
    )
    heatmap = cv2.applyColorMap((spatial_map * 255.0).astype("uint8"), cv2.COLORMAP_JET)

    depth_bgr = cv2.cvtColor(depth_image, cv2.COLOR_GRAY2BGR)
    alpha = (0.75 * float(visual_mass_tensor.cpu()) * spatial_map)[..., None]
    overlay = (depth_bgr * (1.0 - alpha) + heatmap * alpha).astype("uint8")
    overlay = cv2.resize(
        overlay,
        (width * scale_up_vis, height * scale_up_vis),
        interpolation=cv2.INTER_NEAREST,
    )
    null_attention = float(attention[env_idx, 0].detach().cpu())
    visual_mass = 1.0 - null_attention
    if diagnostics is not None:
        lines = [
            f"terrain={diagnostics['terrain']}",
            f"teacher_d={diagnostics['teacher_disagreement']:.3f}  student_d={diagnostics['student_depth_error']:.3f}",
            f"criticality={diagnostics['criticality']:.3f}  importance={diagnostics['importance']:.3f}",
            f"null={null_attention:.3f}  visual={visual_mass:.3f}",
        ]
        line_height = 16
        overlay = cv2.copyMakeBorder(
            overlay, 0, line_height * len(lines) + 4, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)
        )
        text_y = height * scale_up_vis + line_height
        for line in lines:
            cv2.putText(
                overlay,
                line,
                (4, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
            text_y += line_height
    window_name = f"policy_attention_{component_name}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    if hasattr(cv2, "setWindowTitle"):
        cv2.setWindowTitle(
            window_name,
            f"{window_name} env={env_idx} null={null_attention:.3f} visual={visual_mass:.3f}",
        )
    cv2.imshow(window_name, overlay)
    cv2.waitKey(1)


def _wrap_policy_with_depth_debug(
    policy: Callable[[torch.Tensor], torch.Tensor],
    *,
    vec_env: InstinctRlVecEnvWrapper,
    env_idx_getter: Callable[[], int],
    scale_up_vis: int,
) -> Callable[[torch.Tensor], torch.Tensor]:
    obs_segments = vec_env.get_obs_format()["policy"]
    component_name = "depth_packet" if "depth_packet" in obs_segments else "depth_image"
    depth_slice, component_shape = _resolve_observation_component_slice(obs_segments, component_name)
    image_shape = _camera_image_shape(vec_env)
    depth_size = int(image_shape[0]) * int(image_shape[1])
    component_size = 1
    for dim in component_shape:
        component_size *= int(dim)
    frame_offset = component_size - depth_size if component_name == "depth_image" else 0

    def debug_policy(observations: torch.Tensor) -> torch.Tensor:
        _show_debug_depth_image(
            observations,
            depth_slice=depth_slice,
            image_shape=image_shape,
            frame_offset=frame_offset,
            env_idx=int(env_idx_getter()),
            scale_up_vis=scale_up_vis,
            component_name=component_name,
        )
        return policy(observations)

    return debug_policy


def _wrap_policy_with_depth_ablation(
    policy: Callable[[torch.Tensor], torch.Tensor],
    *,
    vec_env: InstinctRlVecEnvWrapper,
    mode: Literal["zero", "shuffle"],
    log_interval: int,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Run a deterministic depth intervention and report action sensitivity."""
    obs_segments = vec_env.get_obs_format()["policy"]
    component_name = "depth_packet" if "depth_packet" in obs_segments else "depth_image"
    depth_slice, component_shape = _resolve_observation_component_slice(obs_segments, component_name)
    if len(component_shape) < 3:
        raise ValueError(
            f"Depth ablation expects at least channel, height, and width dimensions; got {component_shape}."
        )
    height, width = int(component_shape[-2]), int(component_shape[-1])
    spatial_permutation = torch.randperm(height * width, device=vec_env.device)
    calls = 0
    delta_sum = 0.0
    reference_sum = 0.0
    delta_max = 0.0

    def ablated_policy(observations: torch.Tensor) -> torch.Tensor:
        nonlocal calls, delta_sum, reference_sum, delta_max
        with torch.no_grad():
            reference_actions = policy(observations)
            ablated_observations = observations.clone()
            depth = ablated_observations[:, depth_slice].reshape(-1, *component_shape)
            if mode == "zero":
                depth.zero_()
            else:
                depth = depth.reshape(-1, *component_shape[:-2], height * width)
                depth = depth[..., spatial_permutation].reshape(-1, *component_shape)
            ablated_observations[:, depth_slice] = depth.reshape(ablated_observations.shape[0], -1)
            actions = policy(ablated_observations)
            action_delta = (actions - reference_actions).abs()
            delta_sum += float(action_delta.mean().cpu())
            reference_sum += float(reference_actions.abs().mean().cpu())
            delta_max = max(delta_max, float(action_delta.max().cpu()))
            calls += 1
            if log_interval > 0 and calls % log_interval == 0:
                print(
                    f"[DEPTH ABLATION] mode={mode} steps={calls} "
                    f"mean_abs_action_delta={delta_sum / calls:.6f} "
                    f"delta_ratio={delta_sum / max(reference_sum, 1.0e-6):.6f} "
                    f"max_abs_action_delta={delta_max:.6f}"
                )
            return actions

    print(
        f"[INFO] Depth ablation enabled: mode={mode}. "
        "Action deltas are measured against the same state with the original depth input."
    )
    return ablated_policy


def _wrap_policy_with_attention_debug(
    policy: Callable[[torch.Tensor], torch.Tensor],
    *,
    actor_critic,
    vec_env: InstinctRlVecEnvWrapper,
    env_idx_getter: Callable[[], int],
    scale_up_vis: int,
    teacher_algorithm=None,
    policy_normalizer=None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    obs_segments = vec_env.get_obs_format()["policy"]
    component_name = "depth_packet" if "depth_packet" in obs_segments else "depth_image"
    depth_slice, component_shape = _resolve_observation_component_slice(obs_segments, component_name)
    image_shape = _camera_image_shape(vec_env)
    depth_size = int(image_shape[0]) * int(image_shape[1])
    component_size = 1
    for dim in component_shape:
        component_size *= int(dim)
    frame_offset = component_size - depth_size if component_name == "depth_image" else 0

    def debug_policy(observations: torch.Tensor) -> torch.Tensor:
        actions = policy(observations)
        attention = getattr(actor_critic, "last_attention", None)
        if attention is not None:
            env_idx = int(env_idx_getter())
            diagnostics = None
            if teacher_algorithm is not None and hasattr(teacher_algorithm, "teacher_diagnostics"):
                normalized_observations = (
                    policy_normalizer(observations) if policy_normalizer is not None else observations
                )
                teacher_diagnostics = teacher_algorithm.teacher_diagnostics(
                    normalized_observations, actions
                )
                terrain_group = int(teacher_diagnostics["terrain_group"][env_idx, 0].cpu())
                terrain_names = ("blind", "gap", "stairs", "boxes", "slope")
                diagnostics = {
                    "terrain": terrain_names[terrain_group],
                    "teacher_disagreement": float(
                        teacher_diagnostics["teacher_disagreement"][env_idx, 0].cpu()
                    ),
                    "student_depth_error": float(
                        teacher_diagnostics["student_depth_error"][env_idx, 0].cpu()
                    ),
                    "criticality": float(teacher_diagnostics["criticality"][env_idx, 0].cpu()),
                    "importance": float(teacher_diagnostics["importance"][env_idx, 0].cpu()),
                }
            _show_debug_depth_attention(
                observations,
                attention,
                depth_slice=depth_slice,
                image_shape=image_shape,
                frame_offset=frame_offset,
                env_idx=env_idx,
                scale_up_vis=scale_up_vis,
                component_name=component_name,
                diagnostics=diagnostics,
            )
        return actions

    return debug_policy


def _resolve_rollout_steps(cfg: PlayConfig) -> int | None:
    if cfg.max_steps is not None:
        return cfg.max_steps
    if cfg.viewer == "none":
        return cfg.video_length if cfg.video else 300
    return None


def _force_viewer_realtime_1x(viewer) -> None:
    """Set viewer playback speed to 1x at startup."""
    multipliers = list(getattr(viewer, "SPEED_MULTIPLIERS", ()))
    if len(multipliers) == 0:
        return
    if 1.0 in multipliers:
        speed_index = multipliers.index(1.0)
    else:
        speed_index = min(range(len(multipliers)), key=lambda i: abs(multipliers[i] - 1.0))
    viewer._speed_index = int(speed_index)
    viewer._time_multiplier = float(multipliers[speed_index])


def _patch_world_free_camera(viewer: NativeMujocoViewer) -> None:
    cfg = getattr(viewer, "cfg", None)
    if cfg is None or not hasattr(cfg, "OriginType"):
        return
    if cfg.origin_type != cfg.OriginType.WORLD:
        return
    if not hasattr(viewer, "_setup_camera") or not hasattr(viewer, "_set_camera_world"):
        return

    original_setup_camera = viewer._setup_camera

    def _wrapped_setup_camera() -> None:
        original_setup_camera()
        if getattr(viewer, "viewer", None) is not None:
            viewer._set_camera_world()

    viewer._setup_camera = _wrapped_setup_camera


def _resolve_tracking_motion(_task_id: str, cfg: PlayConfig, env_cfg) -> None:
    is_tracking_task = "motion" in env_cfg.commands and isinstance(env_cfg.commands["motion"], MotionCommandCfg)
    if not is_tracking_task:
        return

    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    if cfg.motion_file is not None:
        motion_path = Path(cfg.motion_file).expanduser().resolve()
        validate_tracking_motion_file(motion_path)
        motion_cmd.motion_file = str(motion_path)
        return

    if cfg.registry_name:
        registry_name = cfg.registry_name
        if ":" not in registry_name:
            registry_name = registry_name + ":latest"
        import wandb

        api = wandb.Api()
        artifact = api.artifact(registry_name)
        motion_path = (Path(artifact.download()) / "motion.npz").resolve()
        validate_tracking_motion_file(motion_path)
        motion_cmd.motion_file = str(motion_path)
        return

    configured_motion = str(getattr(motion_cmd, "motion_file", "")).strip()
    if configured_motion:
        configured_path = Path(configured_motion).expanduser().resolve()
        validate_tracking_motion_file(configured_path)
        motion_cmd.motion_file = str(configured_path)
        print(f"[INFO] Using motion file from env config: {configured_path}")
        return

    raise ValueError("Tracking play requires a motion file.\n  --motion-file /path/to/motion.npz")


def _build_dummy_policy(agent_mode: str, action_shape: tuple[int, ...], device: str):
    if agent_mode == "zero":

        def zero_policy(_obs: torch.Tensor) -> torch.Tensor:
            return torch.zeros(action_shape, device=device)

        return zero_policy

    def random_policy(_obs: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.rand(action_shape, device=device) - 1.0

    return random_policy


def _resolve_checkpoint(
    task_id: str,
    cfg: PlayConfig,
    agent_cfg,
) -> Path:
    if cfg.checkpoint_file is not None:
        checkpoint = Path(cfg.checkpoint_file).expanduser().resolve()
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint

    log_root_path = Path("logs") / "instinct_rl" / agent_cfg.experiment_name
    run_regex = cfg.load_run if cfg.load_run not in (None, "") else agent_cfg.load_run
    if run_regex in (None, ""):
        run_regex = ".*"
    checkpoint_regex = cfg.checkpoint_pattern if cfg.checkpoint_pattern is not None else agent_cfg.load_checkpoint
    if checkpoint_regex in (None, ""):
        checkpoint_regex = "model_.*.pt"

    if not log_root_path.exists():
        raise ValueError(f"Log path does not exist: {log_root_path}")

    candidate_runs: list[Path] = []
    for run in log_root_path.iterdir():
        if not run.is_dir():
            continue
        if run.name == "wandb_checkpoints":
            continue
        # Keep play artifacts out of auto checkpoint lookup by default.
        if run_regex == ".*" and run.name == "_play":
            continue
        if re.match(run_regex, run.name):
            candidate_runs.append(run)

    if len(candidate_runs) == 0:
        raise ValueError(f"No run directories found in {log_root_path} matching '{run_regex}'")
    candidate_runs.sort()

    for run_path in reversed(candidate_runs):
        checkpoints = [
            file.name for file in run_path.iterdir() if file.is_file() and re.match(checkpoint_regex, file.name)
        ]
        if len(checkpoints) == 0:
            continue
        checkpoints.sort(key=lambda name: f"{name:0>15}")
        checkpoint = run_path / checkpoints[-1]
        print(f"[INFO] Auto-selected checkpoint for {task_id}: {checkpoint}")
        return checkpoint

    raise ValueError(
        "No checkpoint file found in matching runs.\n"
        f"  log_path: {log_root_path}\n"
        f"  run_regex: {run_regex}\n"
        f"  checkpoint_regex: {checkpoint_regex}"
    )


def _resolve_video_dir(
    *,
    cfg: PlayConfig,
    task_id: str,
    agent_cfg,
    checkpoint: Path | None,
) -> Path:
    if cfg.video_dir is not None:
        return Path(cfg.video_dir).expanduser().resolve()
    if checkpoint is not None:
        return checkpoint.parent / "videos" / "play"
    return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / task_id / "videos" / "play"


def _resolve_onnx_output_dir(
    *,
    cfg: PlayConfig,
    task_id: str,
    agent_cfg,
    checkpoint: Path | None,
) -> Path:
    if cfg.onnx_output_dir is not None:
        return Path(cfg.onnx_output_dir).expanduser().resolve()
    if checkpoint is not None:
        return checkpoint.parent / "exported"
    return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / task_id / "exported"


def _resolve_onnx_model_dir(
    *,
    cfg: PlayConfig,
    agent_cfg,
    checkpoint: Path | None,
) -> Path:
    if cfg.onnx_model_dir is not None:
        return Path(cfg.onnx_model_dir).expanduser().resolve()
    if checkpoint is not None:
        return checkpoint.parent / "exported"
    if cfg.load_run:
        load_run = Path(cfg.load_run).expanduser()
        if load_run.is_absolute():
            return load_run.resolve() / "exported"
        return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / cfg.load_run / "exported"
    run_name = str(getattr(agent_cfg, "run_name", "") or "")
    return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / f"{run_name}_play" / "exported"


def _build_parkour_onnx_policy(
    *,
    vec_env: InstinctRlVecEnvWrapper,
    agent_cfg,
    model_dir: Path,
):
    from instinct_rl.utils.utils import get_subobs_by_components, get_subobs_size

    from instinct_mj.tasks.parkour.scripts.onnxer import load_parkour_onnx_model

    encoder_path = model_dir / "0-depth_encoder.onnx"
    actor_path = model_dir / "actor.onnx"
    missing_files = [str(path) for path in (encoder_path, actor_path) if not path.exists()]
    if missing_files:
        missing_lines = "\n".join(f"  - {path}" for path in missing_files)
        raise FileNotFoundError(f"Missing ONNX model files:\n{missing_lines}")

    obs_segments = vec_env.get_obs_format()["policy"]
    if "depth_image" not in obs_segments:
        raise ValueError("Parkour ONNX inference requires `depth_image` in policy observations.")

    depth_components = agent_cfg.policy.encoder_configs.depth_encoder.component_names

    proprio_components = [
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "velocity_commands",
        "joint_pos",
        "joint_vel",
        "actions",
    ]
    return load_parkour_onnx_model(
        model_dir=str(model_dir),
        get_subobs_func=lambda obs: get_subobs_by_components(
            obs,
            depth_components,
            obs_segments,
            temporal=True,
        ),
        depth_shape=obs_segments["depth_image"],
        proprio_slice=slice(
            0,
            get_subobs_size(obs_segments, proprio_components),
        ),
    )


def _export_policy_to_onnx(
    *,
    runner,
    vec_env: InstinctRlVecEnvWrapper,
    task_id: str,
    export_dir: Path,
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    observations, _ = vec_env.get_observations()
    runner.export_as_onnx(obs=observations, export_model_dir=str(export_dir))

    metadata = {
        "task_id": task_id,
        "obs_format": vec_env.get_obs_format(),
        "num_actions": vec_env.num_actions,
        "num_rewards": vec_env.num_rewards,
    }
    metadata_path = export_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[INFO] Exported ONNX artifacts to: {export_dir}")


def _run_headless_rollout(
    env: _ViewerEnvAdapter,
    policy,
    *,
    num_steps: int | None,
    eval_summary: bool = False,
    eval_gap_diagnostics: bool = False,
) -> None:
    steps = num_steps if num_steps is not None else 300
    observations = env.get_observations()
    episode_values: dict[str, float] = {}
    rough_sums = torch.zeros(4, device=env.device)
    rough_count = 0
    recovery_upright_sum = 0.0
    recovery_steps = 0
    gap_fall_x: list[torch.Tensor] = []
    if eval_gap_diagnostics:
        gap_cfg = env.unwrapped.scene.terrain.cfg.terrain_generator.sub_terrains["square_gaps"]
        near_edge_x = 0.5 * gap_cfg.platform_width
        far_edge_x = near_edge_x + max(gap_cfg.gap_distance_range)
    for _ in range(steps):
        with torch.no_grad():
            if eval_gap_diagnostics:
                unwrapped = env.unwrapped
                command = unwrapped.command_manager.get_term("base_velocity")
                gap_mask = command.terrain_name_indices["square_gaps"].clone()
                gap_mask &= ~command.is_standing_env & ~command.random_velocity_indices
                robot = unwrapped.scene["robot"]
                gap_x = (robot.data.root_link_pos_w[:, 0] - unwrapped.scene.terrain.env_origins[:, 0]).clone()
            actions = policy(observations)
            observations, _, dones, infos = env.step(actions)
            if eval_gap_diagnostics:
                terminations = unwrapped.termination_manager
                fell = torch.zeros_like(gap_mask)
                for name in ("base_contact", "bad_orientation", "root_height", "gap_ankle_below_ground"):
                    if name in terminations.active_terms:
                        fell |= terminations.get_term(name)
                failed = gap_mask & dones.bool() & fell
                if torch.any(failed):
                    gap_fall_x.append(gap_x[failed].cpu())
            if eval_summary:
                unwrapped = env.unwrapped
                command = unwrapped.command_manager.get_term("base_velocity")
                recovery_mask = getattr(unwrapped.termination_manager, "_recovery_env_mask", None)
                if recovery_mask is not None and torch.any(recovery_mask):
                    from instinct_mj.tasks.locomotion.mdp.blind_amp_metrics import recovery_upright_fraction
                    recovery_upright_sum += float(recovery_upright_fraction(unwrapped)[0])
                    recovery_steps += 1
                rough_mask = command.terrain_name_indices.get("perlin_rough")
                if rough_mask is not None and torch.any(rough_mask):
                    robot = unwrapped.scene["robot"]
                    velocity = robot.data.root_link_lin_vel_b
                    angular = robot.data.root_link_ang_vel_b
                    target = command.vel_command_b
                    error = velocity[:, :2] - target[:, :2]
                    rough_sums[0] += error[rough_mask, 0].abs().sum()
                    rough_sums[1] += error[rough_mask, 1].abs().sum()
                    rough_sums[2] += (angular[rough_mask, 2] - target[rough_mask, 2]).abs().sum()
                    rough_sums[3] += ((error[rough_mask] ** 2).sum(dim=-1)).sqrt().sum()
                    rough_count += int(rough_mask.sum())
            if eval_summary and isinstance(infos, dict):
                log_infos = infos.get("log", infos)
                if not isinstance(log_infos, dict):
                    log_infos = {}
                for key, value in log_infos.items():
                    if not str(key).startswith(("Episode_Monitor/", "Episode_Reward/", "Episode_Metrics/")):
                        continue
                    if isinstance(value, torch.Tensor):
                        values = value.detach().flatten().cpu().tolist()
                    elif isinstance(value, (int, float)):
                        values = [float(value)]
                    else:
                        continue
                    valid_values = [item for item in values if item == item and abs(item) != float("inf")]
                    if valid_values:
                        episode_values[str(key)] = statistics.mean(valid_values)
    if eval_summary:
        print(f"[EVAL] steps={steps}")
        print(f"[EVAL] recovery_upright={recovery_upright_sum / recovery_steps:.6f} recovery_steps={recovery_steps}" if recovery_steps else "[EVAL] recovery_upright=nan recovery_steps=0")
        monitor = env.unwrapped.monitor_manager.active_terms.get("parkour")
        if monitor is not None:
            for terrain_name, counts in monitor._totals.items():
                episodes = counts["episodes"]
                if episodes:
                    print(
                        f"[EVAL] {terrain_name}_success={counts['success'] / episodes:.6f} "
                        f"fall={counts['fall'] / episodes:.6f} episodes={int(episodes)}"
                    )
        if rough_count:
            for name, value in zip(("rough_vx_mae", "rough_vy_mae", "rough_yaw_mae", "rough_xy_mae"), rough_sums / rough_count):
                print(f"[EVAL] {name}={float(value):.6f}")
        for key in sorted(episode_values):
            print(f"[EVAL] {key}={episode_values[key]:.6f}")
    if eval_gap_diagnostics:
        if gap_fall_x:
            fall_x = torch.cat(gap_fall_x)
            quartiles = torch.quantile(fall_x, torch.tensor([0.25, 0.5, 0.75]))
            print(
                f"[GAP] falls={fall_x.numel()} base_x_relative_to_terrain_origin_m "
                f"q25={quartiles[0]:.3f} median={quartiles[1]:.3f} q75={quartiles[2]:.3f} "
                f"before_near_edge={(fall_x < near_edge_x).sum().item()} "
                f"near_trench={((fall_x >= near_edge_x) & (fall_x < far_edge_x)).sum().item()} "
                f"beyond_widest_trench={(fall_x >= far_edge_x).sum().item()}"
            )
        else:
            print("[GAP] falls=0")


def run_play(task_id: str, cfg: PlayConfig) -> None:
    if InstinctRlVecEnvWrapper is None:
        raise ImportError(
            "InstinctRlVecEnvWrapper is unavailable. Please install runtime deps:\n"
            '  pip install -e "git+https://github.com/mujocolab/mjlab.git#egg=mjlab"\n'
            '  pip install -e "git+https://github.com/project-instinct/instinct_rl.git#egg=instinct_rl"'
        )
    configure_torch_backends()
    viewer_backend = _resolve_viewer_backend(cfg.viewer)
    # Native viewer should use glfw; headless/video paths should use egl.
    if viewer_backend == "native":
        os.environ["MUJOCO_GL"] = "glfw"
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")

    env_cfg = load_env_cfg(task_id, play=True)
    if cfg.eval_policy != "student" and "Hybrid-Student" not in task_id:
        raise ValueError("Teacher evaluation requires the hybrid student task.")
    if cfg.eval_summary:
        env_cfg.seed = 42
    agent_cfg = load_instinct_rl_cfg(task_id)
    device = _resolve_device(cfg.device)
    checkpoint: Path | None = None
    debug_depth_image = cfg.debug_depth_image or cfg.debug_lock_env_camera

    if cfg.debug_lock_env_camera:
        _enable_env_camera_lock(env_cfg, env_idx=cfg.debug_depth_env_idx)

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if cfg.no_debug_vis or viewer_backend != "native" or not has_display:
        _disable_headless_debug_visualization(env_cfg)
    debug_overlay_requested = (
        cfg.debug_camera_vis
        or debug_depth_image
        or cfg.debug_attention
        or cfg.debug_terrain_scan_vis
        or cfg.debug_foot_scan_vis
        or cfg.debug_virtual_edge_vis
        or cfg.debug_volume_points_vis
    )
    if debug_overlay_requested:
        if viewer_backend != "native" or not has_display:
            raise ValueError("Debug visualization requires `--viewer native` with DISPLAY/WAYLAND_DISPLAY.")
        if cfg.debug_camera_vis or debug_depth_image or cfg.debug_attention:
            _enable_camera_debug_visualization(env_cfg)
        if cfg.debug_terrain_scan_vis:
            _enable_terrain_scan_debug_visualization(env_cfg, show_rays=cfg.debug_scan_rays)
        if cfg.debug_foot_scan_vis:
            _enable_foot_scan_debug_visualization(env_cfg, show_rays=cfg.debug_scan_rays)
        if cfg.debug_volume_points_vis:
            volume_sensor = next(
                (sensor for sensor in env_cfg.scene.sensors if sensor.name == "leg_volume_points"),
                None,
            )
            if volume_sensor is None:
                raise ValueError("Volume points visualization requires the leg_volume_points sensor.")
            volume_sensor.debug_vis = True
            print("[INFO] Foot volume points enabled: green=outside, red=inside virtual obstacles.")

    if cfg.num_envs is not None:
        env_cfg.scene.num_envs = cfg.num_envs
    if cfg.debug_lock_env_camera:
        env_cfg.viewer.env_idx = min(max(0, int(env_cfg.viewer.env_idx)), int(env_cfg.scene.num_envs) - 1)
    if cfg.video_height is not None:
        env_cfg.viewer.height = cfg.video_height
    if cfg.video_width is not None:
        env_cfg.viewer.width = cfg.video_width
    if cfg.no_terminations:
        env_cfg.terminations = {}
        print("[INFO] All terminations are disabled for play.")

    _resolve_tracking_motion(task_id, cfg, env_cfg)
    if cfg.use_onnx and "Parkour" not in task_id:
        raise ValueError("`--use-onnx` currently only supports parkour tasks.")
    if cfg.use_onnx and cfg.agent != "trained":
        raise ValueError("`--use-onnx` only supports `--agent trained`.")

    if cfg.agent == "trained":
        if cfg.no_resume:
            if cfg.export_onnx:
                raise ValueError("`--no-resume` cannot be combined with `--export-onnx`.")
            if not cfg.use_onnx:
                raise ValueError("`--no-resume` with `--agent trained` requires `--use-onnx True`.")
            print("[INFO] No-resume mode is enabled. Skip checkpoint loading and use ONNX policy.")
        else:
            checkpoint = _resolve_checkpoint(task_id, cfg, agent_cfg)
    elif cfg.export_onnx:
        raise ValueError("`--export-onnx` only supports `--agent trained`.")

    env = InstinctRlEnv(
        cfg=env_cfg,
        device=device,
        render_mode="rgb_array" if cfg.video else None,
    )
    if cfg.debug_virtual_edge_vis:
        _enable_virtual_edge_debug_visualization(env)
    if cfg.video:
        video_dir = _resolve_video_dir(
            cfg=cfg,
            task_id=task_id,
            agent_cfg=agent_cfg,
            checkpoint=checkpoint,
        )
        env = VideoRecorder(
            env,
            video_folder=video_dir,
            step_trigger=lambda step: step == 0,
            video_length=cfg.video_length,
            disable_logger=True,
            name_prefix=task_id.replace("/", "_"),
        )
        print(f"[INFO] Recording play video to: {video_dir}")

    vec_env = InstinctRlVecEnvWrapper(
        env,
        policy_group=agent_cfg.policy_observation_group,
        critic_group=agent_cfg.critic_observation_group,
    )

    viewer_env = _ViewerEnvAdapter(vec_env)

    actor_critic = None
    if cfg.agent in {"zero", "random"}:
        policy = _build_dummy_policy(cfg.agent, (vec_env.num_envs, vec_env.num_actions), device)
    else:
        runner = None
        if checkpoint is not None or cfg.export_onnx:
            runner_cls = load_runner_cls(task_id) or OnPolicyRunner
            agent_cfg_dict = agent_cfg.to_dict()
            runner = runner_cls(
                vec_env,
                agent_cfg_dict,
                log_dir=None,
                device=device,
            )

        if checkpoint is not None:
            if runner is None:
                raise RuntimeError("Runner is not initialized.")
            runner.load(str(checkpoint))
            print(f"[INFO] Loaded checkpoint: {checkpoint}")

        if cfg.export_onnx:
            if checkpoint is None:
                raise RuntimeError("checkpoint must be provided when export_onnx is enabled.")
            if runner is None:
                raise RuntimeError("Runner is not initialized.")
            onnx_output_dir = _resolve_onnx_output_dir(
                cfg=cfg,
                task_id=task_id,
                agent_cfg=agent_cfg,
                checkpoint=checkpoint,
            )
            _export_policy_to_onnx(
                runner=runner,
                vec_env=vec_env,
                task_id=task_id,
                export_dir=onnx_output_dir,
            )

        if cfg.use_onnx:
            onnx_model_dir = _resolve_onnx_model_dir(
                cfg=cfg,
                agent_cfg=agent_cfg,
                checkpoint=checkpoint,
            )
            policy = _build_parkour_onnx_policy(
                vec_env=vec_env,
                agent_cfg=agent_cfg,
                model_dir=onnx_model_dir,
            )
            print(f"[INFO] Loaded ONNX policy from: {onnx_model_dir}")
        else:
            if runner is None:
                raise RuntimeError("Runner is not initialized.")
            policy = runner.get_inference_policy(device=device)
            actor_critic = runner.alg.actor_critic
            if cfg.eval_policy != "student":
                normalizer = runner.normalizers.get("policy")
                teacher_index = 0 if cfg.eval_policy == "blind" else 1

                def teacher_policy(observations: torch.Tensor) -> torch.Tensor:
                    normalized = normalizer(observations) if normalizer is not None else observations
                    return runner.alg._teacher_actions(normalized)[teacher_index]

                policy = teacher_policy
            if getattr(actor_critic, "is_recurrent", False):
                viewer_env.set_policy_reset(actor_critic.reset)

    debug_depth_viewer_holder = {"viewer": None}

    def _debug_depth_env_idx() -> int:
        viewer = debug_depth_viewer_holder["viewer"]
        if cfg.debug_depth_follow_viewer and viewer is not None:
            return int(getattr(viewer, "env_idx", cfg.debug_depth_env_idx))
        return cfg.debug_depth_env_idx

    if cfg.depth_ablation != "normal":
        if cfg.agent != "trained" or cfg.use_onnx:
            raise ValueError("Depth ablation requires a trained PyTorch policy and does not support ONNX.")
        policy = _wrap_policy_with_depth_ablation(
            policy,
            vec_env=vec_env,
            mode=cfg.depth_ablation,
            log_interval=cfg.depth_ablation_log_interval,
        )

    if debug_depth_image:
        policy = _wrap_policy_with_depth_debug(
            policy,
            vec_env=vec_env,
            env_idx_getter=_debug_depth_env_idx,
            scale_up_vis=cfg.debug_depth_scale,
        )
    if cfg.debug_attention:
        if actor_critic is None:
            raise ValueError("Attention debug requires a trained PyTorch policy, not a dummy or ONNX policy.")
        if getattr(actor_critic, "recurrent_depth", False) or getattr(actor_critic, "teacher_depth_encoder", False):
            raise ValueError("Attention visualization is unavailable for depth policies without attention.")
        if not hasattr(actor_critic, "last_attention"):
            raise ValueError("Attention debug requires a policy exposing `last_attention`.")
        policy = _wrap_policy_with_attention_debug(
            policy,
            actor_critic=actor_critic,
            vec_env=vec_env,
            env_idx_getter=_debug_depth_env_idx,
            scale_up_vis=cfg.debug_depth_scale,
            teacher_algorithm=runner.alg,
            policy_normalizer=runner.normalizers.get("policy"),
        )

    rollout_steps = _resolve_rollout_steps(cfg)

    if viewer_backend == "native":
        viewer = NativeMujocoViewer(viewer_env, policy)
        if cfg.debug_lock_env_camera:
            _install_native_env_camera_lock_keys(viewer)
            print(
                "[INFO] Native viewer camera locked to selected env. "
                "Press `[` / `]` to switch env; the depth window follows it."
            )
        if _enable_native_show_all_envs_for_terrain_scan(
            viewer,
            enabled=cfg.debug_terrain_scan_vis or cfg.debug_foot_scan_vis or cfg.debug_volume_points_vis,
            num_envs=viewer_env.num_envs,
        ):
            print("[INFO] Showing sensor debug overlays for all environments. Press `A` to toggle.")
        debug_depth_viewer_holder["viewer"] = viewer
        _patch_world_free_camera(viewer)
        _force_viewer_realtime_1x(viewer)
        viewer.run(num_steps=rollout_steps)
    elif viewer_backend == "viser":
        viewer = ViserPlayViewer(viewer_env, policy)
        debug_depth_viewer_holder["viewer"] = getattr(viewer, "_scene", None)
        _force_viewer_realtime_1x(viewer)
        viewer.run(num_steps=rollout_steps)
    elif viewer_backend == "none":
        _run_headless_rollout(
            viewer_env,
            policy,
            num_steps=rollout_steps,
            eval_summary=cfg.eval_summary,
            eval_gap_diagnostics=cfg.eval_gap_diagnostics,
        )
    else:
        raise RuntimeError(f"Unsupported viewer backend: {viewer_backend}")

    viewer_env.close()


def main() -> None:
    all_tasks = list_tasks()
    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )

    args = tyro.cli(
        PlayConfig,
        args=remaining_args,
        default=PlayConfig(),
        prog=sys.argv[0] + f" {chosen_task}",
        config=mjlab.TYRO_FLAGS,
    )
    run_play(chosen_task, args)


if __name__ == "__main__":
    main()
