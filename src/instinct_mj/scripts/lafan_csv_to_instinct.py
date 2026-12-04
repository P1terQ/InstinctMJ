"""Convert LAFAN1 Retargeting Dataset G1 CSV files to InstinctMJ motion npz files."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

G1_LAFAN_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

EXPECTED_G1_CSV_COLUMNS = 7 + len(G1_LAFAN_JOINT_NAMES)


def _default_output_path(src: Path) -> Path:
    if src.is_file():
        return src.with_name(f"{src.stem}_retargeted.npz")
    return src.with_name(f"{src.name}_instinctmj")


def convert_csv_file(src_file: Path, dst_file: Path, framerate: float, overwrite: bool = False) -> None:
    if dst_file.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {dst_file}. Use --overwrite to replace it.")

    raw = np.loadtxt(src_file, delimiter=",", dtype=np.float32)
    if raw.ndim == 1:
        raw = raw[None, :]
    if raw.ndim != 2 or raw.shape[1] != EXPECTED_G1_CSV_COLUMNS:
        raise ValueError(
            f"{src_file} has shape {raw.shape}; expected [T, {EXPECTED_G1_CSV_COLUMNS}] for G1 LAFAN CSV."
        )

    base_pos_w = raw[:, :3].astype(np.float32)
    base_quat_xyzw = raw[:, 3:7].astype(np.float32)
    base_quat_w = base_quat_xyzw[:, [3, 0, 1, 2]].astype(np.float32)
    joint_pos = raw[:, 7:].astype(np.float32)

    dst_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dst_file,
        framerate=np.asarray(framerate, dtype=np.float32),
        joint_names=np.asarray(G1_LAFAN_JOINT_NAMES),
        joint_pos=joint_pos,
        base_pos_w=base_pos_w,
        base_quat_w=base_quat_w,
    )


def _iter_csv_files(src: Path) -> list[Path]:
    if src.is_file():
        if src.suffix.lower() != ".csv":
            raise ValueError(f"Input file must be a .csv file: {src}")
        return [src]
    return sorted(path for path in src.rglob("*.csv") if path.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert LAFAN1 Retargeting Dataset G1 CSV files to InstinctMJ *_retargeted.npz files.",
    )
    parser.add_argument("--src", required=True, help="Input G1 CSV file or directory containing CSV files.")
    parser.add_argument(
        "--dst",
        default=None,
        help=(
            "Output npz file or output directory. Defaults to '<src_stem>_retargeted.npz' for a file "
            "or '<src_dir>_instinctmj' for a directory."
        ),
    )
    parser.add_argument("--framerate", type=float, default=30.0, help="Framerate stored in output npz files.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    args = parser.parse_args()

    src = Path(os.path.expanduser(args.src)).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input path does not exist: {src}")

    dst = Path(os.path.expanduser(args.dst)).resolve() if args.dst is not None else _default_output_path(src)
    csv_files = _iter_csv_files(src)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under: {src}")

    converted = 0
    for csv_file in csv_files:
        if src.is_file():
            dst_file = dst
        else:
            rel_path = csv_file.relative_to(src)
            dst_file = (dst / rel_path).with_name(f"{rel_path.stem}_retargeted.npz")
        convert_csv_file(csv_file, dst_file, framerate=args.framerate, overwrite=args.overwrite)
        converted += 1

    print(f"Converted {converted} file(s).")
    print(f"Output: {dst}")


if __name__ == "__main__":
    main()
