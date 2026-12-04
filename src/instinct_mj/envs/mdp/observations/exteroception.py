from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import cv2
import torch
from mjlab.managers import ManagerTermBase, ManagerTermBaseCfg, SceneEntityCfg
from mjlab.utils.lab_api import math as math_utils

from instinct_mj.envs.mdp.events.randomization import _randomize_prop_by_op
from instinct_mj.utils.buffers.async_delay_buffer import AsyncDelayBuffer

from .body import planar_pose_delta

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.envs import ManagerBasedRlEnv as ManagerBasedEnv
    from mjlab.sensor import CameraSensor as Camera
    from mjlab.sensor import CameraSensor as TiledCamera
    from mjlab.sensor import RayCastSensor as RayCasterCamera

    from instinct_mj.sensors.grouped_ray_caster import GroupedRayCasterCamera
    from instinct_mj.sensors.noisy_camera import NoisyGroupedRayCasterCamera


def _debug_visualize_image(
    image: torch.Tensor,
    scale_up_vis: int = 5,
    window_name: str = "vis_image",
) -> None:
    """Visualize images in a cv2 window for debugging purposes.

    This function normalizes images to [0, 255], handles different channel configurations,
    scales them up for better visualization, and displays them in an OpenCV window.

    Args:
        images: Image tensor in shape (H, W)
        scale_up_vis: The factor to scale up the image for better visualization if the
            resolution is too low. Defaults to 5.
        window_name: The name of the OpenCV window. Defaults to "vis_image".
    """
    # automatically normalize images to [0, 255]
    img = (image * 255.0 / image.max()).cpu().numpy().astype("uint8")  # (H, W)
    # Scale up the image for better visualization
    img = cv2.resize(img, (img.shape[1] * scale_up_vis, img.shape[0] * scale_up_vis), interpolation=cv2.INTER_AREA)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, img)
    cv2.waitKey(1)


def visualizable_image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("camera"),
    data_type: str = "rgb",
    debug_vis: bool = False,
    scale_up_vis: int = 5,
    history_skip_frames: int = 0,
) -> torch.Tensor:
    """Images of a specific datatype from the camera sensor.

    If the flag :attr:`normalize` is True, post-processing of the images are performed based on their
    data-types:

    - "rgb": Scales the image to (0, 1) and subtracts with the mean of the current image batch.
    - "depth" or "distance_to_camera" or "distance_to_plane": Replaces infinity values with zero.

    Args:
        env: The environment the cameras are placed within.
        sensor_cfg: The desired sensor to read from. Defaults to SceneEntityCfg("camera").
        data_type: The data type to pull from the desired camera. Defaults to "rgb".
        convert_perspective_to_orthogonal: Whether to orthogonalize perspective depth images.
            This is used only when the data type is "distance_to_camera". Defaults to False.
        normalize: Whether to normalize the images. This depends on the selected data type.
            Defaults to True.
        debug_vis: Whether to visualize the images in an animated cv2 window. Defaults to False.
        scale_up_vis: The factor to scale up the image for better visualization if the resolution is too low. Defaults to 5.
        history_skip_frames: The number of frames to skip to downsample the history data.
            For example, if the input sequence is 0,1,2,3,4,5,6; and history_skip_frames is 2,
            the output sequence will be 0,3,6. NOTE: This is only supported when 'history' is in the data_type.
            Defaults to 0. NOTE: It is recommended to set the camera update_period to env_step_dt.

    Returns:
        The images produced at the last time-step
    """
    # extract the used quantities (to enable type-hinting)
    sensor: TiledCamera | Camera | RayCasterCamera | GroupedRayCasterCamera | NoisyGroupedRayCasterCamera = (
        env.scene.sensors[sensor_cfg.name]
    )

    # obtain the input image
    images = sensor.data.output[data_type].clone()  # (N, H, W, C) or (N, history, H, W, C)
    if "history" in data_type:
        # NOTE: Only depth-related data types with history are supported. where C = 1.
        images = images.squeeze(
            -1
        )  # (N, history, H, W, C) -> (N, history, H, W), images[:, -1] shall be the latest frame.
        if history_skip_frames > 0:
            images = images[:, ::history_skip_frames, :, :]
    else:
        images = images.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)

    # rgb/depth image normalization
    # NOTE: rgb image is not tested yet.

    if debug_vis:
        # (N, C, H, W) -> (C, H, N, W) -> (C*H, N*W)
        # Show the processed policy-input image (InstinctLab convention: black=near, white=far)
        _debug_visualize_image(
            images.permute(1, 2, 0, 3).flatten(start_dim=0, end_dim=1).flatten(start_dim=1, end_dim=2),
            scale_up_vis,
            window_name="depth_image",
        )
    return images


def camera_pose_b(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("camera"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return the current camera pose relative to the robot root frame."""
    sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    camera_pos_b, camera_quat_b = math_utils.subtract_frame_transforms(
        asset.data.root_link_pos_w,
        asset.data.root_link_quat_w,
        sensor.data.pos_w,
        sensor.data.quat_w_world,
    )
    return torch.cat((camera_pos_b, camera_quat_b), dim=-1)


class pose_aligned_depth_packet(ManagerTermBase):
    """Delay depth together with its capture geometry and emit current-frame alignment metadata."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedEnv):
        super().__init__(env)
        self.sensor_cfg = cfg.params.get("sensor_cfg", SceneEntityCfg("camera"))
        self.asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self.data_type = cfg.params.get("data_type", "distance_to_image_plane_noised")
        self.latency_steps = cfg.params.get("latency_steps", (4, 7))
        self.latency_resampling_time_s = float(cfg.params.get("latency_resampling_time_s", 5.0))

        min_latency, max_latency = self.latency_steps
        if min_latency < 0 or max_latency < min_latency:
            raise ValueError(f"Invalid depth latency range: {self.latency_steps}")

        self.sensor: NoisyGroupedRayCasterCamera = env.scene.sensors[self.sensor_cfg.name]
        self.asset = env.scene[self.asset_cfg.name]
        self._depth_size = self.sensor.data.output[self.data_type][0].numel()
        self._raw_frame_index = self._depth_size
        self._raw_root_pos_slice = slice(self._raw_frame_index + 1, self._raw_frame_index + 4)
        self._raw_root_quat_slice = slice(self._raw_frame_index + 4, self._raw_frame_index + 8)
        self._raw_gravity_slice = slice(self._raw_frame_index + 8, self._raw_frame_index + 11)
        self._raw_camera_pose_slice = slice(self._raw_frame_index + 11, self._raw_frame_index + 18)

        raw_packet_size = self._depth_size + 18
        self._cached_capture_packet = torch.zeros(
            (env.num_envs, raw_packet_size),
            dtype=self.sensor.data.output[self.data_type].dtype,
            device=env.device,
        )
        self._cached_capture_packet[:, : self._depth_size] = 1.0
        self._cached_capture_packet[:, self._raw_frame_index] = -1.0
        self._cached_capture_packet[:, self._raw_root_quat_slice.start] = 1.0
        self._cached_capture_packet[:, self._raw_gravity_slice.stop - 1] = -1.0
        self._cached_capture_packet[:, self._raw_camera_pose_slice.start + 3] = 1.0

        self._delay_buffer = AsyncDelayBuffer(max_latency, env.num_envs, env.device)
        self._last_delivered_frame = -torch.ones(env.num_envs, dtype=torch.long, device=env.device)
        self._steps_since_latency_sample = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._latency_resampling_steps = max(1, round(self.latency_resampling_time_s / env.step_dt))
        self._all_env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
        self._sample_latency(self._all_env_ids)

    def _sample_latency(self, env_ids: torch.Tensor) -> None:
        min_latency, max_latency = self.latency_steps
        sampled = torch.randint(
            min_latency,
            max_latency + 1,
            (env_ids.numel(),),
            dtype=torch.int,
            device=self.device,
        )
        self._delay_buffer.set_time_lag(sampled, env_ids)
        self._steps_since_latency_sample[env_ids] = 0

    def _resolve_env_ids(self, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
        if env_ids is None:
            return self._all_env_ids
        if isinstance(env_ids, slice):
            return self._all_env_ids[env_ids]
        return env_ids.to(device=self.device, dtype=torch.long)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        resolved_ids = self._resolve_env_ids(env_ids)
        self._delay_buffer.reset(resolved_ids)
        self._last_delivered_frame[resolved_ids] = -1
        self._cached_capture_packet[resolved_ids] = 0.0
        self._cached_capture_packet[resolved_ids, : self._depth_size] = 1.0
        self._cached_capture_packet[resolved_ids, self._raw_frame_index] = -1.0
        self._cached_capture_packet[resolved_ids, self._raw_root_quat_slice.start] = 1.0
        self._cached_capture_packet[resolved_ids, self._raw_gravity_slice.stop - 1] = -1.0
        self._cached_capture_packet[resolved_ids, self._raw_camera_pose_slice.start + 3] = 1.0
        self._sample_latency(resolved_ids)

    def _raw_capture_packet(self) -> torch.Tensor:
        depth = self.sensor.data.output[self.data_type].reshape(self.num_envs, -1)
        depth = torch.nan_to_num(depth, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        root_pos_w = self.asset.data.root_link_pos_w
        root_quat_w = self.asset.data.root_link_quat_w
        camera_pos_b, camera_quat_b = math_utils.subtract_frame_transforms(
            root_pos_w,
            root_quat_w,
            self.sensor.data.pos_w,
            self.sensor.data.quat_w_world,
        )
        capture_packet = torch.cat(
            (
                depth,
                self.sensor.frame.to(depth.dtype).unsqueeze(-1),
                root_pos_w,
                root_quat_w,
                self.asset.data.projected_gravity_b,
                camera_pos_b,
                camera_quat_b,
            ),
            dim=-1,
        )
        valid_refresh = self.sensor.refresh_mask & torch.isfinite(
            capture_packet[:, self._raw_root_pos_slice.start :]
        ).all(dim=-1)
        refresh_ids = valid_refresh.nonzero(as_tuple=False).squeeze(-1)
        if refresh_ids.numel() > 0:
            self._cached_capture_packet[refresh_ids] = capture_packet[refresh_ids]
        return self._cached_capture_packet

    def __call__(
        self,
        env: ManagerBasedEnv,
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("camera"),
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        data_type: str = "distance_to_image_plane_noised",
        latency_steps: tuple[int, int] = (4, 7),
        latency_resampling_time_s: float = 5.0,
    ) -> torch.Tensor:
        del env, sensor_cfg, asset_cfg, data_type, latency_steps, latency_resampling_time_s
        raw_packet = self._raw_capture_packet()
        delayed_packet = self._delay_buffer.compute(raw_packet)
        delivered_frame = delayed_packet[:, self._raw_frame_index].round().to(torch.long)
        fresh = (delivered_frame >= 0) & (delivered_frame > self._last_delivered_frame)
        self._last_delivered_frame[fresh] = delivered_frame[fresh]

        self._steps_since_latency_sample += 1
        resample_ids = (self._steps_since_latency_sample >= self._latency_resampling_steps).nonzero(
            as_tuple=False
        ).squeeze(-1)
        if resample_ids.numel() > 0:
            self._sample_latency(resample_ids)

        capture_to_current = planar_pose_delta(
            delayed_packet[:, self._raw_root_pos_slice],
            delayed_packet[:, self._raw_root_quat_slice],
            self.asset.data.root_link_pos_w,
            self.asset.data.root_link_quat_w,
        )
        capture_to_current[delivered_frame < 0] = 0.0
        return torch.cat(
            (
                delayed_packet[:, : self._depth_size],
                fresh.to(delayed_packet.dtype).unsqueeze(-1),
                capture_to_current,
                delayed_packet[:, self._raw_gravity_slice],
                delayed_packet[:, self._raw_camera_pose_slice],
            ),
            dim=-1,
        )


class delayed_visualizable_image(ManagerTermBase):
    """A callable class that could sample delayed images from camera sensor that has history data. This is initially
    designed to use NoisyGroupedRayCasterCamera. The output shape will always be (N, num_output_frames, H, W) for now.
    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedEnv):
        super().__init__(env)
        self.sensor_cfg = cfg.params.get("sensor_cfg", SceneEntityCfg("camera"))
        self.data_type = cfg.params["data_type"]  # must provide the data_type, must have "history" in the data_type
        assert "history" in self.data_type, "data_type must have 'history' in it"
        self.sensor: NoisyGroupedRayCasterCamera = env.scene.sensors[self.sensor_cfg.name]
        self.delayed_frame_ranges = cfg.params.get("delayed_frame_ranges", (0, 0))  # (min_delay, max_delay)
        # not recommended for gaussian distribution, but it is supported.
        self.delayed_frame_distribution: Literal["uniform", "log_uniform"] = cfg.params.get(
            "delayed_frame_distribution", "uniform"
        )
        self._num_delayed_frames = torch.zeros(env.num_envs, device=env.device)  # depending on the sensor update period
        self.history_skip_frames = max(cfg.params.get("history_skip_frames", 1), 1)
        # if greater than 0, the output data from this observation term will have history dimension, else no history dimension.
        self.num_output_frames = max(cfg.params.get("num_output_frames", 0), 1)
        assert len(self.sensor.data.output[self.data_type].shape) >= 5, (
            f"sensor data of type {self.data_type} should have (N, history, H, W, C) shape, but got"
            f" {self.sensor.data.output[self.data_type].shape}"
        )
        self.sensor_history_length = self.sensor.data.output[self.data_type].shape[1]

        # build frame offset based on num_output_frames and history_skip_frames
        # use reverse order because [:, -1] gets the latest frame in sensor data. frame_offset[0] should be the largest
        # to return the oldest frame in the output.
        self.frame_offset = torch.flip(
            torch.arange(
                0,
                self.num_output_frames * self.history_skip_frames,
                self.history_skip_frames,
                device=env.device,
            ),
            dims=(0,),
        )  # (num_output_frames,)

        self.check_delay_bounds()

    def check_delay_bounds(self) -> None:
        """
        Check if the delayed frame ranges are within the bounds of the sensor history length.
        If not, raise an error.
        """
        max_delayed_frames = self.delayed_frame_ranges[1]
        frames_needed_if_no_delay = (self.num_output_frames - 1) * self.history_skip_frames + 1
        if (frames_needed_if_no_delay + max_delayed_frames) > self.sensor_history_length:
            raise ValueError(
                "The delayed frame ranges are too large for the sensor history length. The maximum delayed frames is"
                f" {max_delayed_frames}, but the frames needed if no delay is {frames_needed_if_no_delay}, which is"
                f" {frames_needed_if_no_delay + max_delayed_frames}."
            )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """
        Reset the delayed frame ranges.
        """
        if env_ids is None:
            env_ids = slice(None)
        self._num_delayed_frames[env_ids] = _randomize_prop_by_op(
            self._num_delayed_frames[env_ids].unsqueeze(-1),
            self.delayed_frame_ranges,
            None,
            slice(None),
            operation="abs",
            distribution=self.delayed_frame_distribution,
        ).squeeze(
            -1
        )  # (N,)

    def __call__(
        self,
        env: ManagerBasedEnv,
        data_type: str,
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("camera"),
        history_skip_frames: int = 0,
        num_output_frames: int = 0,
        delayed_frame_ranges: tuple[int, int] = (0, 0),
        delayed_frame_distribution: Literal["uniform", "log_uniform"] = "uniform",
        debug_vis: bool = False,
        scale_up_vis: int = 5,
    ) -> torch.Tensor:
        """
        Get the delayed frames from the sensor data.
        """
        # obtain the input image
        images = self.sensor.data.output[self.data_type].clone()  # (N, history, H, W, C)
        # NOTE: Only depth-related data types with history are supported for now. where C = 1.
        images = images.squeeze(
            -1
        )  # (N, history, H, W, C) -> (N, history, H, W), images[:, -1] shall be the latest frame.
        # get the delayed frames
        frame_indices = (
            self.sensor_history_length - self.frame_offset.unsqueeze(0) - self._num_delayed_frames.unsqueeze(1) - 1
        )  # (N, num_output_frames)
        frame_indices = frame_indices.to(torch.long)
        # final safety check to avoid frame_indices being out of bounds
        assert (frame_indices >= 0).all(), f"frame_indices should be non-negative, but got {frame_indices}"
        assert (
            frame_indices < self.sensor_history_length
        ).all(), f"frame_indices should be less than the sensor history length {self.sensor_history_length}"
        # Use advanced indexing: create batch indices and use them together with frame_indices
        batch_indices = (
            torch.arange(images.shape[0], device=images.device)
            .unsqueeze(1)
            .expand(-1, frame_indices.shape[1])
            .to(torch.long)
        )
        delayed_frames = images[batch_indices, frame_indices]  # (N, num_output_frames, H, W)
        if debug_vis:
            # (N, num_output_frames, H, W) -> (num_output_frames, H, N, W) -> (num_output_frames * H, N * W)
            _debug_visualize_image(
                delayed_frames.permute(1, 2, 0, 3).flatten(start_dim=0, end_dim=1).flatten(start_dim=1, end_dim=2),
                scale_up_vis,
            )
        return delayed_frames  # still delayed_frames[:, -1] shall be the latest frame.
