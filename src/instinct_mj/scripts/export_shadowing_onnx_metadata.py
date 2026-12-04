#!/usr/bin/env python3
"""Export InstinctMJ G1 shadowing checkpoints with deployment metadata.

This script reads an InstinctMJ training run directory, rebuilds the actor from
the saved ``params/agent.yaml`` / checkpoint, and writes:

* actor.onnx
* policy_normalizer.npz
* metadata.json

The ONNX file also gets custom metadata, so downstream runtimes do not have to
guess joint order, PD gains, action scales, root frame, or observation layout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import mujoco
import numpy as np
import onnx
import torch
import yaml


INSTINCT_ROOT = Path("/home/ustc/robot/humanoid/InstinctMJ")
INSTINCT_SRC = INSTINCT_ROOT / "src"
INSTINCT_RL_SRC = INSTINCT_SRC / "instinct-rl"
for _path in (INSTINCT_SRC, INSTINCT_RL_SRC):
    if _path.as_posix() not in sys.path:
        sys.path.insert(0, _path.as_posix())

from instinct_mj.assets.unitree_g1 import G1_MJCF_PATH  # noqa: E402
from instinct_rl.modules import build_actor_critic  # noqa: E402


KNOWN_MOTION_ROOTS = [
    Path("/home/ustc/robot/humanoid/LAFAN1_Retargeting_Dataset/g1_instinctmj"),
    Path("/data1/peterq/g1_instinctmj"),
]


@dataclass(frozen=True)
class ExportSpec:
    policy_name: str
    run_dir: Path
    checkpoint: Path
    fallback_motion_files: tuple[str, ...]


DEFAULT_EXPORTS = [
    ExportSpec(
        policy_name="InstinctMJ_WholebodyWalk_20260624",
        run_dir=Path("/home/ustc/robot/humanoid/InstinctMJ/logs/instinct_rl/g1_shadowing/2026-06-24_14-06-28_wholebody_walk"),
        checkpoint=Path(
            "/home/ustc/robot/humanoid/InstinctMJ/logs/instinct_rl/g1_shadowing/2026-06-24_14-06-28_wholebody_walk/model_24000.pt"
        ),
        fallback_motion_files=(
            "walk1_subject1_retargeted.npz",
            "walk1_subject2_retargeted.npz",
            "walk1_subject5_retargeted.npz",
            "walk2_subject1_retargeted.npz",
            "walk2_subject3_retargeted.npz",
            "walk2_subject4_retargeted.npz",
            "walk3_subject1_retargeted.npz",
            "walk3_subject2_retargeted.npz",
            "walk3_subject3_retargeted.npz",
        ),
    ),
    ExportSpec(
        policy_name="InstinctMJ_Walk1Subject2_20260624",
        run_dir=Path("/home/ustc/robot/humanoid/InstinctMJ/logs/instinct_rl/g1_shadowing/2026-06-24_17-26-50_walk1subject2"),
        checkpoint=Path(
            "/home/ustc/robot/humanoid/InstinctMJ/logs/instinct_rl/g1_shadowing/2026-06-24_17-26-50_walk1subject2/model_22000.pt"
        ),
        fallback_motion_files=("walk1_subject2_retargeted.npz",),
    ),
]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.unsafe_load(f)
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in {path}, got {type(data).__name__}")
    return data


def _joint_names_from_mjcf(xml_path: str | Path) -> list[str]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    names: list[str] = []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name == "floating_base_joint":
            continue
        names.append(str(name))
    return names


def _root_body_from_mjcf(xml_path: str | Path) -> str:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    for body_id in range(1, model.nbody):
        parent_id = int(model.body_parentid[body_id])
        parent_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_id)
        if parent_name == "world":
            return str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id))
    raise RuntimeError(f"Could not find floating root body in {xml_path}")


def _pattern_value(patterns: dict[str, float], joint_name: str, default: float = 0.0) -> float:
    value = default
    for pattern, pattern_value in patterns.items():
        if pattern == joint_name or re.fullmatch(pattern, joint_name):
            value = float(pattern_value)
    return value


def _resolve_pattern_map(raw_map: dict[str, Any], joint_names: list[str], default: float = 0.0) -> list[float]:
    return [_pattern_value({str(k): float(v) for k, v in raw_map.items()}, name, default=default) for name in joint_names]


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _resolve_actuator_values(env_cfg: dict[str, Any], joint_names: list[str], field: str) -> list[float]:
    values = [0.0] * len(joint_names)
    actuators = (
        env_cfg.get("scene", {})
        .get("entities", {})
        .get("robot", {})
        .get("articulation", {})
        .get("actuators", [])
    )
    for actuator in actuators:
        target_exprs = _get_attr_or_key(actuator, "target_names_expr", ())
        value = _get_attr_or_key(actuator, field, None)
        if value is None:
            continue
        for idx, joint_name in enumerate(joint_names):
            if any(expr == joint_name or re.fullmatch(str(expr), joint_name) for expr in target_exprs):
                values[idx] = float(value)
    return values


def _find_motion_reference_cfg(env_cfg: dict[str, Any]) -> dict[str, Any]:
    for sensor_cfg in env_cfg.get("scene", {}).get("sensors", []):
        if isinstance(sensor_cfg, dict) and sensor_cfg.get("name") == "motion_reference":
            return sensor_cfg
    raise KeyError("Could not find scene.sensors[name=motion_reference] in env config")


def _selected_motion_filenames(motion_ref_cfg: dict[str, Any], spec: ExportSpec) -> list[str]:
    selected: list[str] = []
    for buffer_cfg in motion_ref_cfg.get("motion_buffers", {}).values():
        selection_path = buffer_cfg.get("filtered_motion_selection_filepath")
        if selection_path and Path(selection_path).is_file():
            selection_cfg = _load_yaml(Path(selection_path))
            selected.extend(str(item) for item in selection_cfg.get("selected_files", []))
    if not selected:
        selected = list(spec.fallback_motion_files)
    return selected


def _resolve_motion_files(
    env_cfg: dict[str, Any],
    spec: ExportSpec,
    motion_data_root: Path | None,
) -> list[Path]:
    motion_ref_cfg = _find_motion_reference_cfg(env_cfg)
    filenames = _selected_motion_filenames(motion_ref_cfg, spec)

    roots: list[Path] = []
    if motion_data_root is not None:
        roots.append(motion_data_root)
    for buffer_cfg in motion_ref_cfg.get("motion_buffers", {}).values():
        if buffer_cfg.get("path"):
            roots.append(Path(str(buffer_cfg["path"])))
    roots.extend(KNOWN_MOTION_ROOTS)

    resolved: list[Path] = []
    missing: list[str] = []
    for name in filenames:
        candidates = [Path(name)] if Path(name).is_absolute() else []
        candidates.extend(root / name for root in roots)
        found = next((path for path in candidates if path.is_file()), None)
        if found is None:
            missing.append(name)
        else:
            resolved.append(found.resolve())

    if missing:
        raise FileNotFoundError(f"Could not resolve motion files: {missing}")
    return resolved


def _obs_format_from_env(env_cfg: dict[str, Any], num_joints: int) -> OrderedDict[str, OrderedDict[str, tuple[int, ...]]]:
    motion_ref_cfg = _find_motion_reference_cfg(env_cfg)
    num_ref_frames = int(motion_ref_cfg.get("num_frames", 10))
    policy_terms = env_cfg["observations"]["policy"]["terms"]
    term_shapes: dict[str, tuple[int, ...]] = {
        "joint_pos_ref": (num_ref_frames, num_joints),
        "joint_vel_ref": (num_ref_frames, num_joints),
        "position_ref": (num_ref_frames, 3),
        "position_b_ref": (num_ref_frames, 3),
        "rotation_ref": (num_ref_frames, 6),
        "projected_gravity": (3,),
        "base_ang_vel": (3,),
        "joint_pos": (num_joints,),
        "joint_vel": (num_joints,),
        "last_action": (num_joints,),
    }
    policy_obs = OrderedDict()
    for term_name in policy_terms.keys():
        if term_name not in term_shapes:
            raise KeyError(f"No export shape rule for observation term: {term_name}")
        policy_obs[term_name] = term_shapes[term_name]
    return OrderedDict([("policy", policy_obs), ("critic", OrderedDict())])


def _json_safe(data: Any) -> Any:
    if isinstance(data, OrderedDict):
        return {k: _json_safe(v) for k, v in data.items()}
    if isinstance(data, dict):
        return {str(k): _json_safe(v) for k, v in data.items()}
    if isinstance(data, tuple):
        return [_json_safe(v) for v in data]
    if isinstance(data, list):
        return [_json_safe(v) for v in data]
    if isinstance(data, Path):
        return data.as_posix()
    if isinstance(data, np.ndarray):
        return data.tolist()
    return data


def _comma(values: list[Any]) -> str:
    return ",".join(str(v) for v in values)


def _save_normalizer(path: Path, normalizer_state: dict[str, torch.Tensor]) -> None:
    np.savez(
        path,
        mean=normalizer_state["_mean"].detach().cpu().numpy(),
        std=normalizer_state["_std"].detach().cpu().numpy(),
        var=normalizer_state["_var"].detach().cpu().numpy(),
        count=normalizer_state["count"].detach().cpu().numpy(),
        eps=np.asarray(1e-2, dtype=np.float32),
        until=np.asarray(-1, dtype=np.int64),
    )


def _copy_motion_files(motion_files: list[Path], motion_output_root: Path | None) -> list[Path]:
    if motion_output_root is None:
        return motion_files
    motion_output_root.mkdir(parents=True, exist_ok=True)
    copied = []
    for src in motion_files:
        dst = motion_output_root / src.name
        if not dst.exists() or src.stat().st_size != dst.stat().st_size:
            shutil.copy2(src, dst)
        copied.append(dst.resolve())
    return copied


def _write_onnx_metadata(onnx_path: Path, metadata: dict[str, Any]) -> None:
    model = onnx.load(onnx_path)
    metadata_props = {
        "export_format": "instinct_shadowing_actor_v2",
        "policy_name": metadata["policy_name"],
        "source_run": metadata["source_run"],
        "checkpoint": metadata["checkpoint"],
        "checkpoint_iter": str(metadata["checkpoint_iter"]),
        "root_body_name": metadata["root_body_name"],
        "root_frame": metadata["root_frame"],
        "mjcf_path": metadata["mjcf_path"],
        "urdf_path": metadata["urdf_path"],
        "joint_names": _comma(metadata["joint_names"]),
        "default_joint_pos": _comma(metadata["default_joint_pos"]),
        "joint_stiffness": _comma(metadata["joint_stiffness"]),
        "joint_damping": _comma(metadata["joint_damping"]),
        "torque_limits": _comma(metadata["torque_limits"]),
        "action_scale": _comma(metadata["action_scale"]),
        "observation_names": _comma(metadata["observation_names"]),
        "obs_format_json": json.dumps(metadata["obs_format"], separators=(",", ":")),
        "motion_files_json": json.dumps(metadata["motion_files"], separators=(",", ":")),
        "num_reference_frames": str(metadata["num_reference_frames"]),
        "control_dt": str(metadata["control_dt"]),
        "normalizer_file": "policy_normalizer.npz",
        "base_ang_vel_frame": metadata["obs_semantics"]["base_ang_vel"],
    }
    onnx.helper.set_model_props(model, metadata_props)
    onnx.save(model, onnx_path)


def _export_one(
    spec: ExportSpec,
    output_dir: Path,
    motion_files_for_metadata: list[Path],
    agent_cfg: dict[str, Any],
    env_cfg: dict[str, Any],
    checkpoint: dict[str, Any],
    obs_format: OrderedDict[str, OrderedDict[str, tuple[int, ...]]],
    joint_names: list[str],
    metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    policy_cfg = dict(agent_cfg["policy"])
    class_name = policy_cfg.pop("class_name")
    actor_critic = build_actor_critic(
        class_name,
        policy_cfg,
        obs_format,
        num_actions=len(joint_names),
        num_rewards=1,
    )
    actor_state_dict = {
        key.removeprefix("actor."): value
        for key, value in checkpoint["model_state_dict"].items()
        if key.startswith("actor.")
    }
    actor_critic.actor.load_state_dict(actor_state_dict, strict=True)
    actor_critic.actor.eval()

    normalizer_state = checkpoint["policy_normalizer_state_dict"]
    obs_dim = int(normalizer_state["_mean"].reshape(-1).shape[0])
    dummy_obs = torch.zeros(1, obs_dim, dtype=torch.float32)

    onnx_path = output_dir / "actor.onnx"
    with torch.no_grad():
        torch.onnx.export(
            actor_critic.actor,
            dummy_obs,
            onnx_path,
            input_names=["input"],
            output_names=["output"],
            opset_version=18,
            external_data=False,
        )

    _save_normalizer(output_dir / "policy_normalizer.npz", normalizer_state)

    metadata = dict(metadata)
    metadata["motion_files"] = [path.as_posix() for path in motion_files_for_metadata]
    (output_dir / "metadata.json").write_text(
        json.dumps(_json_safe(metadata), indent=2),
        encoding="utf-8",
    )
    _write_onnx_metadata(onnx_path, metadata)
    print(f"[OK] {spec.policy_name}: exported to {output_dir}")


def _build_metadata(
    spec: ExportSpec,
    agent_cfg: dict[str, Any],
    env_cfg: dict[str, Any],
    checkpoint: dict[str, Any],
    obs_format: OrderedDict[str, OrderedDict[str, tuple[int, ...]]],
    joint_names: list[str],
    motion_files: list[Path],
) -> dict[str, Any]:
    motion_ref_cfg = _find_motion_reference_cfg(env_cfg)
    init_joint_pos = (
        env_cfg.get("scene", {})
        .get("entities", {})
        .get("robot", {})
        .get("init_state", {})
        .get("joint_pos", {})
    )
    default_joint_pos = _resolve_pattern_map(init_joint_pos, joint_names, default=0.0)
    action_scale = _resolve_pattern_map(env_cfg["actions"]["joint_pos"]["scale"], joint_names, default=0.0)
    stiffness = _resolve_actuator_values(env_cfg, joint_names, "stiffness")
    damping = _resolve_actuator_values(env_cfg, joint_names, "damping")
    torque_limits = _resolve_actuator_values(env_cfg, joint_names, "effort_limit")

    obs_names = list(obs_format["policy"].keys())
    obs_dim = int(checkpoint["policy_normalizer_state_dict"]["_mean"].reshape(-1).shape[0])
    expected_obs_dim = int(sum(np.prod(shape) for shape in obs_format["policy"].values()))
    if obs_dim != expected_obs_dim:
        raise ValueError(f"Normalizer obs dim {obs_dim} does not match obs_format dim {expected_obs_dim}")

    return {
        "export_format": "instinct_shadowing_actor_v2",
        "policy_name": spec.policy_name,
        "source_run": spec.run_dir.as_posix(),
        "checkpoint": spec.checkpoint.as_posix(),
        "checkpoint_iter": int(checkpoint["iter"]),
        "agent_cfg_file": (spec.run_dir / "params/agent.yaml").as_posix(),
        "env_cfg_file": (spec.run_dir / "params/env.yaml").as_posix(),
        "actor_class": agent_cfg["policy"]["class_name"],
        "actor_cfg": agent_cfg["policy"],
        "normalizer": {
            "class_name": agent_cfg.get("normalizers", {}).get("policy", {}).get("class_name", "EmpiricalNormalization"),
            "eps": 1e-2,
            "input_dim": obs_dim,
        },
        "obs_format": obs_format,
        "observation_names": obs_names,
        "obs_semantics": {
            "joint_pos_ref": "reference joint positions minus default_joint_pos, policy joint order",
            "joint_vel_ref": "reference joint velocities, policy joint order",
            "position_ref": "reference root positions in the first reference root frame",
            "rotation_ref": "reference root orientation relative to current robot root, tan-normal representation",
            "projected_gravity": "gravity projected into root_link body frame",
            "base_ang_vel": "root_link angular velocity in root_link body frame (mjlab root_link_ang_vel_b)",
            "joint_pos": "current joint positions minus default_joint_pos, policy joint order",
            "joint_vel": "current joint velocities, policy joint order",
            "last_action": "previous raw actor action before action_scale/default offset",
        },
        "joint_names": joint_names,
        "default_joint_pos": default_joint_pos,
        "joint_stiffness": stiffness,
        "joint_damping": damping,
        "torque_limits": torque_limits,
        "action_scale": action_scale,
        "num_actions": len(joint_names),
        "num_reference_frames": int(motion_ref_cfg.get("num_frames", 10)),
        "frame_interval_s": float(motion_ref_cfg.get("frame_interval_s", 0.02)),
        "update_period": float(motion_ref_cfg.get("update_period", 0.02)),
        "control_dt": float(env_cfg.get("sim", {}).get("dt", 0.005)) * int(env_cfg.get("decimation", 4)),
        "root_body_name": _root_body_from_mjcf(G1_MJCF_PATH),
        "root_frame": "torso_link floating root, body frame for proprioceptive angular velocity",
        "mjcf_path": G1_MJCF_PATH,
        "urdf_path": str(motion_ref_cfg.get("robot_model_path", "")),
        "link_of_interests": motion_ref_cfg.get("link_of_interests", []),
        "motion_files": [path.as_posix() for path in motion_files],
        "motion_source": {
            "motion_target_framerate": next(iter(motion_ref_cfg.get("motion_buffers", {}).values())).get(
                "motion_target_framerate", None
            )
            if motion_ref_cfg.get("motion_buffers")
            else None,
            "assumed_file_framerate": next(iter(motion_ref_cfg.get("motion_buffers", {}).values())).get(
                "assumed_file_framerate", None
            )
            if motion_ref_cfg.get("motion_buffers")
            else None,
            "motion_start_from_middle_range": next(iter(motion_ref_cfg.get("motion_buffers", {}).values())).get(
                "motion_start_from_middle_range", None
            )
            if motion_ref_cfg.get("motion_buffers")
            else None,
        },
    }


def export_spec(
    spec: ExportSpec,
    output_root: Path,
    motion_data_root: Path | None,
    robojudo_output_root: Path | None,
    robojudo_motion_root: Path | None,
) -> None:
    if not spec.run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {spec.run_dir}")
    if not spec.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {spec.checkpoint}")

    agent_cfg = _load_yaml(spec.run_dir / "params/agent.yaml")
    env_cfg = _load_yaml(spec.run_dir / "params/env.yaml")
    checkpoint = torch.load(spec.checkpoint, map_location="cpu", weights_only=True)

    joint_names = _joint_names_from_mjcf(G1_MJCF_PATH)
    obs_format = _obs_format_from_env(env_cfg, len(joint_names))
    motion_files = _resolve_motion_files(env_cfg, spec, motion_data_root)
    metadata = _build_metadata(spec, agent_cfg, env_cfg, checkpoint, obs_format, joint_names, motion_files)

    _export_one(
        spec,
        output_root / spec.policy_name,
        motion_files,
        agent_cfg,
        env_cfg,
        checkpoint,
        obs_format,
        joint_names,
        metadata,
    )

    if robojudo_output_root is not None:
        copied_motion_files = _copy_motion_files(motion_files, robojudo_motion_root)
        _export_one(
            spec,
            robojudo_output_root / spec.policy_name,
            copied_motion_files,
            agent_cfg,
            env_cfg,
            checkpoint,
            obs_format,
            joint_names,
            metadata,
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/home/ustc/robot/humanoid/InstinctMJ/exports/instinct_shadowing"),
    )
    parser.add_argument(
        "--motion-data-root",
        type=Path,
        default=Path("/home/ustc/robot/humanoid/LAFAN1_Retargeting_Dataset/g1_instinctmj"),
    )
    parser.add_argument("--robojudo-output-root", type=Path, default=None)
    parser.add_argument("--robojudo-motion-root", type=Path, default=None)
    parser.add_argument(
        "--only",
        choices=[spec.policy_name for spec in DEFAULT_EXPORTS],
        action="append",
        help="Export only the selected policy name. Can be passed multiple times.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    specs = DEFAULT_EXPORTS
    if args.only:
        wanted = set(args.only)
        specs = [spec for spec in DEFAULT_EXPORTS if spec.policy_name in wanted]
    for spec in specs:
        export_spec(
            spec,
            args.output_root.resolve(),
            args.motion_data_root.resolve() if args.motion_data_root else None,
            args.robojudo_output_root.resolve() if args.robojudo_output_root else None,
            args.robojudo_motion_root.resolve() if args.robojudo_motion_root else None,
        )


if __name__ == "__main__":
    main()
