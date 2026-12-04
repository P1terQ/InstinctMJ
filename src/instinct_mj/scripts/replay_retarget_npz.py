"""Replay an InstinctMJ/BeyondMimic retargeted npz on the G1 MJCF.

This is a pure motion-data viewer: it does not create an RL environment, load a
policy, run PD control, or step dynamics. Each frame writes root pose and joint
positions directly into MuJoCo qpos, then runs forward kinematics.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mujoco
import mujoco.viewer
import numpy as np


REQUIRED_FIELDS = ("framerate", "joint_names", "joint_pos", "base_pos_w", "base_quat_w")


@dataclass(frozen=True)
class RetargetedMotion:
    path: Path
    framerate: float
    joint_names: list[str]
    joint_pos: np.ndarray
    base_pos_w: np.ndarray
    base_quat_w: np.ndarray

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos.shape[0])


@dataclass(frozen=True)
class JointQposMap:
    qpos_addrs: np.ndarray
    motion_cols: np.ndarray
    mapped_joint_names: list[str]
    missing_model_joints: list[str]
    ignored_motion_joints: list[str]


def _default_mjcf_path() -> Path:
    try:
        from instinct_mj.assets.unitree_g1 import G1_MJCF_PATH

        return Path(G1_MJCF_PATH)
    except ImportError:
        # When this file is copied into instinct_mj/scripts, parents[1] is instinct_mj.
        return (
            Path(__file__).resolve().parents[1]
            / "assets"
            / "resources"
            / "unitree_g1"
            / "xml"
            / "g1_29dof_torsobase_popsicle.xml"
        )


def _as_joint_names(value: object) -> list[str]:
    if isinstance(value, np.ndarray):
        return [str(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    raise TypeError(f"Unsupported joint_names payload type: {type(value)!r}")


def _load_motion(path: Path) -> RetargetedMotion:
    if not path.is_file():
        raise FileNotFoundError(f"Motion file does not exist: {path}")

    with np.load(path, allow_pickle=True) as payload:
        missing = [field for field in REQUIRED_FIELDS if field not in payload.files]
        if missing:
            raise ValueError(f"{path} is missing required fields: {missing}")

        framerate = float(np.asarray(payload["framerate"]).item())
        joint_names = _as_joint_names(payload["joint_names"])
        joint_pos = np.asarray(payload["joint_pos"], dtype=np.float64)
        base_pos_w = np.asarray(payload["base_pos_w"], dtype=np.float64)
        base_quat_w = np.asarray(payload["base_quat_w"], dtype=np.float64)

    if framerate <= 0.0:
        raise ValueError(f"framerate must be positive, got {framerate}")
    if joint_pos.ndim != 2:
        raise ValueError(f"joint_pos must have shape [frames, joints], got {joint_pos.shape}")
    if base_pos_w.shape != (joint_pos.shape[0], 3):
        raise ValueError(f"base_pos_w must have shape [{joint_pos.shape[0]}, 3], got {base_pos_w.shape}")
    if base_quat_w.shape != (joint_pos.shape[0], 4):
        raise ValueError(f"base_quat_w must have shape [{joint_pos.shape[0]}, 4], got {base_quat_w.shape}")
    if len(joint_names) != joint_pos.shape[1]:
        raise ValueError(
            f"joint_names count ({len(joint_names)}) does not match joint_pos columns ({joint_pos.shape[1]})"
        )

    quat_norm = np.linalg.norm(base_quat_w, axis=1, keepdims=True)
    if np.any(quat_norm < 1e-8):
        bad = int(np.where((quat_norm[:, 0] < 1e-8))[0][0])
        raise ValueError(f"base_quat_w contains a near-zero quaternion at frame {bad}")
    base_quat_w = base_quat_w / quat_norm

    return RetargetedMotion(
        path=path,
        framerate=framerate,
        joint_names=joint_names,
        joint_pos=joint_pos,
        base_pos_w=base_pos_w,
        base_quat_w=base_quat_w,
    )


def _quat_to_mujoco_wxyz(quat: np.ndarray, quat_format: str) -> np.ndarray:
    if quat_format == "wxyz":
        return quat
    if quat_format == "xyzw":
        return quat[[3, 0, 1, 2]]
    raise ValueError(f"Unsupported quaternion format: {quat_format}")


def _joint_qpos_width(model: mujoco.MjModel, joint_id: int) -> int:
    joint_type = model.jnt_type[joint_id]
    if joint_type == mujoco.mjtJoint.mjJNT_FREE:
        return 7
    if joint_type == mujoco.mjtJoint.mjJNT_BALL:
        return 4
    return 1


def _model_nonfree_joint_names(model: mujoco.MjModel) -> list[str]:
    joint_names: list[str] = []
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name is not None:
            joint_names.append(name)
    return joint_names


def _find_free_joint_qpos_addr(model: mujoco.MjModel) -> int:
    free_joint_ids = [
        joint_id for joint_id in range(model.njnt) if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE
    ]
    if len(free_joint_ids) != 1:
        raise ValueError(f"Expected exactly one free joint in the MJCF, found {len(free_joint_ids)}")
    return int(model.jnt_qposadr[free_joint_ids[0]])


def _build_joint_qpos_map(
    model: mujoco.MjModel,
    motion_joint_names: Sequence[str],
    *,
    allow_missing_joints: bool,
) -> JointQposMap:
    motion_index_by_name = {name: idx for idx, name in enumerate(motion_joint_names)}
    if len(motion_index_by_name) != len(motion_joint_names):
        duplicates = sorted({name for name in motion_joint_names if motion_joint_names.count(name) > 1})
        raise ValueError(f"motion joint_names contains duplicate entries: {duplicates}")

    model_joint_names = _model_nonfree_joint_names(model)
    missing_model_joints = [name for name in model_joint_names if name not in motion_index_by_name]
    if missing_model_joints and not allow_missing_joints:
        raise ValueError(
            "Motion file does not contain all G1 model joints. Missing: "
            f"{missing_model_joints}. Use --allow-missing-joints to replay with zeros for missing joints."
        )

    qpos_addrs: list[int] = []
    motion_cols: list[int] = []
    mapped_joint_names: list[str] = []
    for joint_name in model_joint_names:
        if joint_name not in motion_index_by_name:
            continue
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if _joint_qpos_width(model, joint_id) != 1:
            raise ValueError(f"Only 1-DoF joints are supported for replay, got {joint_name}")
        qpos_addrs.append(int(model.jnt_qposadr[joint_id]))
        motion_cols.append(motion_index_by_name[joint_name])
        mapped_joint_names.append(joint_name)

    model_joint_name_set = set(model_joint_names)
    ignored_motion_joints = [
        name for name in motion_joint_names if name not in model_joint_name_set and name != "floating_base_joint"
    ]

    return JointQposMap(
        qpos_addrs=np.asarray(qpos_addrs, dtype=np.int64),
        motion_cols=np.asarray(motion_cols, dtype=np.int64),
        mapped_joint_names=mapped_joint_names,
        missing_model_joints=missing_model_joints,
        ignored_motion_joints=ignored_motion_joints,
    )


def _load_model(mjcf_path: Path, *, add_ground: bool) -> mujoco.MjModel:
    if not mjcf_path.is_file():
        raise FileNotFoundError(f"MJCF file does not exist: {mjcf_path}")

    spec = mujoco.MjSpec.from_file(str(mjcf_path))
    if add_ground:
        spec.worldbody.add_geom(
            name="replay_ground",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(20.0, 20.0, 0.05),
            pos=(0.0, 0.0, 0.0),
            rgba=(0.78, 0.78, 0.74, 1.0),
            contype=0,
            conaffinity=0,
        )

    # The robot MJCF is intentionally a model-only asset and has no scene
    # lighting. Add the same basic headlight/fill setup used by the viewers so
    # replayed motion is readable without requiring a separate scene XML.
    spec.visual.headlight.ambient[:] = (0.28, 0.28, 0.28)
    spec.visual.headlight.diffuse[:] = (0.42, 0.42, 0.42)
    spec.visual.headlight.specular[:] = (0.10, 0.10, 0.10)
    light = spec.worldbody.add_light(
        name="replay_fill_light",
        pos=(1.0, -2.0, 4.0),
        dir=(0.0, 0.0, -1.0),
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=1,
    )
    light.ambient[:] = (0.12, 0.12, 0.12)
    light.diffuse[:] = (0.24, 0.24, 0.24)
    return spec.compile()


def _resolve_frame_range(num_frames: int, start_frame: int, end_frame: int | None) -> tuple[int, int]:
    if start_frame < 0 or start_frame >= num_frames:
        raise ValueError(f"--start-frame must be in [0, {num_frames - 1}], got {start_frame}")
    end = num_frames if end_frame is None else end_frame
    if end <= start_frame or end > num_frames:
        raise ValueError(f"--end-frame must be in ({start_frame}, {num_frames}], got {end}")
    return start_frame, end


def _write_frame_to_qpos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    motion: RetargetedMotion,
    joint_map: JointQposMap,
    free_qpos_addr: int,
    frame: int,
    root_xy_offset: tuple[float, float],
    height_offset: float,
    quat_format: str,
) -> None:
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0

    root_pos = motion.base_pos_w[frame].copy()
    root_pos[0] += root_xy_offset[0]
    root_pos[1] += root_xy_offset[1]
    root_pos[2] += height_offset

    data.qpos[free_qpos_addr : free_qpos_addr + 3] = root_pos
    data.qpos[free_qpos_addr + 3 : free_qpos_addr + 7] = _quat_to_mujoco_wxyz(
        motion.base_quat_w[frame],
        quat_format,
    )
    data.qpos[joint_map.qpos_addrs] = motion.joint_pos[frame, joint_map.motion_cols]
    data.time = frame / motion.framerate
    mujoco.mj_forward(model, data)


def _parse_xy_offset(value: str) -> tuple[float, float]:
    pieces = [piece.strip() for piece in value.split(",")]
    if len(pieces) != 2:
        raise argparse.ArgumentTypeError("expected two comma-separated floats, for example: 0.0,1.0")
    try:
        return float(pieces[0]), float(pieces[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _configure_camera(
    viewer: mujoco.viewer.Handle,
    initial_root_pos: np.ndarray,
    *,
    distance: float,
    azimuth: float,
    elevation: float,
) -> None:
    viewer.cam.lookat[:] = initial_root_pos
    viewer.cam.distance = distance
    viewer.cam.azimuth = azimuth
    viewer.cam.elevation = elevation


def _print_summary(motion: RetargetedMotion, model: mujoco.MjModel, joint_map: JointQposMap) -> None:
    duration = motion.num_frames / motion.framerate
    print(f"[INFO] Motion: {motion.path}")
    print(f"[INFO] Frames: {motion.num_frames}, framerate: {motion.framerate:.3f} Hz, duration: {duration:.2f}s")
    print(f"[INFO] MJCF nq={model.nq}, nv={model.nv}, joints={model.njnt}")
    print(f"[INFO] Mapped joints: {len(joint_map.mapped_joint_names)}")
    if joint_map.missing_model_joints:
        print(f"[WARN] Missing model joints kept at zero: {joint_map.missing_model_joints}")
    if joint_map.ignored_motion_joints:
        print(f"[WARN] Ignored motion joints not present in MJCF: {joint_map.ignored_motion_joints}")


def _check_only(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    motion: RetargetedMotion,
    joint_map: JointQposMap,
    free_qpos_addr: int,
    start_frame: int,
    end_frame: int,
    root_xy_offset: tuple[float, float],
    height_offset: float,
    quat_format: str,
    check_frames: int,
) -> None:
    frames = np.linspace(start_frame, end_frame - 1, num=min(check_frames, end_frame - start_frame), dtype=np.int64)
    for frame in frames.tolist():
        _write_frame_to_qpos(
            model,
            data,
            motion,
            joint_map,
            free_qpos_addr,
            frame,
            root_xy_offset,
            height_offset,
            quat_format,
        )
    print(f"[INFO] Check-only replay wrote {len(frames)} frame(s) successfully.")


def run(args: argparse.Namespace) -> None:
    motion = _load_motion(Path(args.filepath).expanduser().resolve())
    model = _load_model(Path(args.mjcf).expanduser().resolve(), add_ground=not args.no_ground)
    data = mujoco.MjData(model)
    joint_map = _build_joint_qpos_map(model, motion.joint_names, allow_missing_joints=args.allow_missing_joints)
    free_qpos_addr = _find_free_joint_qpos_addr(model)
    start_frame, end_frame = _resolve_frame_range(motion.num_frames, args.start_frame, args.end_frame)

    _print_summary(motion, model, joint_map)
    if args.print_joints:
        print("[INFO] Motion joints:")
        for idx, joint_name in enumerate(motion.joint_names):
            print(f"  {idx:02d}: {joint_name}")

    if args.check_only:
        _check_only(
            model,
            data,
            motion,
            joint_map,
            free_qpos_addr,
            start_frame,
            end_frame,
            args.root_xy_offset,
            args.height_offset,
            args.quat_format,
            args.check_frames,
        )
        return

    if os.name == "posix" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("[WARN] DISPLAY/WAYLAND_DISPLAY is not set. Native MuJoCo viewer may fail on this machine.")

    playback_fps = args.fps if args.fps is not None else motion.framerate
    if playback_fps <= 0.0:
        raise ValueError(f"Playback fps must be positive, got {playback_fps}")
    if args.speed <= 0.0:
        raise ValueError(f"--speed must be positive, got {args.speed}")
    frame_dt = 1.0 / (playback_fps * args.speed)

    frame = start_frame
    _write_frame_to_qpos(
        model,
        data,
        motion,
        joint_map,
        free_qpos_addr,
        frame,
        args.root_xy_offset,
        args.height_offset,
        args.quat_format,
    )

    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=not args.hide_ui,
        show_right_ui=not args.hide_ui,
    ) as viewer:
        _configure_camera(
            viewer,
            data.qpos[free_qpos_addr : free_qpos_addr + 3],
            distance=args.camera_distance,
            azimuth=args.camera_azimuth,
            elevation=args.camera_elevation,
        )
        viewer.sync()

        while viewer.is_running():
            tic = time.perf_counter()
            _write_frame_to_qpos(
                model,
                data,
                motion,
                joint_map,
                free_qpos_addr,
                frame,
                args.root_xy_offset,
                args.height_offset,
                args.quat_format,
            )
            if args.follow_root:
                viewer.cam.lookat[:] = data.qpos[free_qpos_addr : free_qpos_addr + 3]
            viewer.sync()

            frame += 1
            if frame >= end_frame:
                if args.loop:
                    frame = start_frame
                elif args.hold_last:
                    frame = end_frame - 1
                else:
                    break

            sleep_s = frame_dt - (time.perf_counter() - tic)
            if sleep_s > 0.0:
                time.sleep(sleep_s)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pure replay for InstinctMJ/BeyondMimic retargeted npz motion files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--filepath",
        required=True,
        help="Path to a retargeted npz with framerate/joint_names/joint_pos/base_pos_w/base_quat_w.",
    )
    parser.add_argument("--mjcf", default=str(_default_mjcf_path()), help="MJCF path to replay on.")
    parser.add_argument("--start-frame", type=int, default=0, help="First frame to replay.")
    parser.add_argument("--end-frame", type=int, default=None, help="Exclusive end frame. Defaults to all frames.")
    parser.add_argument("--fps", type=float, default=None, help="Playback FPS override. Defaults to motion framerate.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument("--loop", action="store_true", help="Loop after the last selected frame.")
    parser.add_argument("--hold-last", action=argparse.BooleanOptionalAction, default=True, help="Hold final frame.")
    parser.add_argument("--no-ground", action="store_true", help="Do not add a visual ground plane.")
    parser.add_argument(
        "--allow-missing-joints",
        action="store_true",
        help="Allow missing MJCF joints and keep those qpos entries at zero.",
    )
    parser.add_argument(
        "--root-xy-offset",
        type=_parse_xy_offset,
        default=(0.0, 0.0),
        help="Offset added to root x,y as 'x,y'.",
    )
    parser.add_argument("--height-offset", type=float, default=0.0, help="Offset added to root z.")
    parser.add_argument(
        "--quat-format",
        choices=("xyzw", "wxyz"),
        default="xyzw",
        help=(
            "Quaternion convention stored in base_quat_w. PBHC-derived files use xyzw even if the field name says "
            "base_quat_w; MuJoCo qpos always receives wxyz."
        ),
    )
    parser.add_argument("--follow-root", action=argparse.BooleanOptionalAction, default=True, help="Camera follows root.")
    parser.add_argument("--camera-distance", type=float, default=3.0, help="Initial camera distance.")
    parser.add_argument("--camera-azimuth", type=float, default=135.0, help="Initial camera azimuth.")
    parser.add_argument("--camera-elevation", type=float, default=-20.0, help="Initial camera elevation.")
    parser.add_argument("--hide-ui", action="store_true", help="Hide MuJoCo viewer side panels.")
    parser.add_argument("--print-joints", action="store_true", help="Print motion joint names before replay.")
    parser.add_argument("--check-only", action="store_true", help="Validate mapping and write sample frames without GUI.")
    parser.add_argument("--check-frames", type=int, default=5, help="Number of sample frames for --check-only.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
