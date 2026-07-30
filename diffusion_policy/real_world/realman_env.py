from __future__ import annotations

import os
import sys
import time
import yaml
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Mapping, Union


def _prepend_aloha_python_paths() -> None:
    aloha_root = Path(os.environ.get("ALOHA_ROOT", "/home/tongji/aloha")).expanduser()
    paths = [
        aloha_root / "shadow_camera" / "src",
        aloha_root / "shadow_rm_aloha" / "src",
        aloha_root,
    ]
    for path in reversed(paths):
        path_str = str(path)
        if path.exists() and path_str not in sys.path:
            sys.path.insert(0, path_str)


_prepend_aloha_python_paths()

from RealMan_Control.realman_arm import RmArm
from RealMan_Control.realsense import RealSenseCamera


LOGGER = logging.getLogger(__name__)


class RealmanEnv:
    """
    Minimal real-robot environment wrapper for Realman双臂系统。
    仅实现 DiffusionPolicy 在线推理所需的接口。
    """

    def __init__(
        self,
        config_path: Union[str, Path],
        output_dir: Union[str, Path],
        camera_keys: Optional[List[str]] = None,
        arm_axis: Optional[int] = None,
        debug: bool = False,
    ) -> None:
        config_path = Path(config_path).expanduser().resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"Realman config 不存在: {config_path}")
        with open(config_path, "r") as f:
            self._cfg = yaml.safe_load(f)

        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # arms
        left_cfg_path = self._resolve_arm_config(self._cfg.get("rm_left_arm"), "rm_left_arm")
        right_cfg_path = self._resolve_arm_config(self._cfg.get("rm_right_arm"), "rm_right_arm")
        self.left_arm = RmArm(left_cfg_path)
        self.right_arm = RmArm(right_cfg_path)

        self.arm_axis = arm_axis if arm_axis is not None else self._cfg.get("arm_axis", 6)
        if self.arm_axis <= 0:
            raise ValueError(f"arm_axis 必须为正整数，当前 {self.arm_axis}")

        self.init_left = np.array(self._cfg.get("init_left_arm_angle", [0] * (self.arm_axis + 1)), dtype=float)
        self.init_right = np.array(self._cfg.get("init_right_arm_angle", [0] * (self.arm_axis + 1)), dtype=float)
        self.max_joint_delta_deg = self._cfg.get("max_joint_delta_deg")
        self.max_gripper_delta = self._cfg.get("max_gripper_delta")

        # cameras
        default_order = ["cam_high", "cam_left", "cam_low", "cam_right"]
        self.camera_keys = camera_keys if camera_keys is not None else default_order
        camera_cfg_map = self._cfg.get("cameras")
        if camera_cfg_map is None:
            camera_cfg_map = {
                "cam_high": self._cfg.get("head_camera"),
                "cam_low": self._cfg.get("bottom_camera"),
                "cam_left": self._cfg.get("left_camera"),
                "cam_right": self._cfg.get("right_camera"),
            }
        self.cameras: Dict[str, RealSenseCamera] = dict()
        for key in self.camera_keys:
            cfg = camera_cfg_map.get(key)
            if cfg is None:
                raise KeyError(f"在 Realman 配置中找不到相机 {key}")
            if isinstance(cfg, str):
                cfg = {"serial": cfg}
            serial = cfg.get("serial_num") or cfg.get("serial")
            camera = RealSenseCamera(serial_num=serial)
            color_res = cfg.get("color_resolution")
            depth_res = cfg.get("depth_resolution")
            if color_res is not None and depth_res is not None:
                camera.set_resolution(color_res, depth_res)
            fps = cfg.get("fps")
            if fps is not None:
                camera.set_frame_rate(fps, cfg.get("depth_fps", 15))
            camera.start_camera()
            self.cameras[key] = camera

        self.prev_joint = None
        self.prev_time = None
        self.debug = debug
        self.last_observation_debug: Optional[Dict[str, object]] = None
        self.last_step_debug: Optional[Dict[str, object]] = None
        self.control_step_idx = 0

        # EMA 动作平滑。默认关闭，避免在真机低频控制时引入额外滞后。
        self.last_action = None
        self.ema_alpha = float(self._cfg.get("ema_alpha", 1.0))
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError(
                f"ema_alpha 必须在 (0, 1] 区间内，当前 {self.ema_alpha}"
            )
        self.gripper_command_interval = max(
            1, int(self._cfg.get("gripper_command_interval", 1))
        )
        self.gripper_deadband = max(0.0, float(self._cfg.get("gripper_deadband", 0.0)))
        self.last_left_gripper_cmd: Optional[float] = None
        self.last_right_gripper_cmd: Optional[float] = None

    def close(self) -> None:
        for camera in self.cameras.values():
            try:
                camera.stop_camera()
            except Exception:
                pass

    def reset(self) -> None:
        LOGGER.info("Resetting Realman arms to initial pose")
        print("[DEBUG] Moving Left Arm...")
        self.left_arm.set_joint_position(self.init_left[: self.arm_axis])
        print("[DEBUG] Moving Right Arm...")
        self.right_arm.set_joint_position(self.init_right[: self.arm_axis])
        print("[DEBUG] Moving Left Gripper...")
        self.left_arm.set_gripper_position(np.array([self.init_left[self.arm_axis]]))
        print("[DEBUG] Moving Right Gripper...")
        self.right_arm.set_gripper_position(np.array([self.init_right[self.arm_axis]]))
        print("[DEBUG] Sleeping...")
        time.sleep(1.0)
        self.prev_joint = None
        self.prev_time = None
        self.last_action = None
        self.last_observation_debug = None
        self.last_step_debug = None
        self.control_step_idx = 0
        self.last_left_gripper_cmd = float(np.clip(self.init_left[self.arm_axis], 0.0, 1.0))
        self.last_right_gripper_cmd = float(np.clip(self.init_right[self.arm_axis], 0.0, 1.0))
        print("[DEBUG] Reset Done!")

    def _collect_joint(self) -> Dict[str, np.ndarray]:
        left_pos_dict = self.left_arm.get_joint_angle()
        right_pos_dict = self.right_arm.get_joint_angle()
        left_vel_dict = self.left_arm.get_joint_velocity()
        right_vel_dict = self.right_arm.get_joint_velocity()
        left_eff_dict = self.left_arm.get_joint_effort()
        right_eff_dict = self.right_arm.get_joint_effort()

        def dict_to_array(
            d: Mapping[str, Union[float, int, None]], *, to_radians: bool
        ) -> np.ndarray:
            joints_list = [float(d.get(f"joint_{i+1}", 0.0) or 0.0) for i in range(self.arm_axis)]
            gripper_val = float(d.get("gripper", 0.0) or 0.0)
            if to_radians:
                joints_list = [np.deg2rad(val) for val in joints_list]
                # gripper_val = np.deg2rad(gripper_val) # 修复：夹爪数值不应进行角度转弧度
            return np.array(joints_list + [gripper_val], dtype=np.float32)

        left_pos = dict_to_array(left_pos_dict, to_radians=True)
        right_pos = dict_to_array(right_pos_dict, to_radians=True)
        left_vel = dict_to_array(left_vel_dict, to_radians=True)
        right_vel = dict_to_array(right_vel_dict, to_radians=True)
        left_eff = dict_to_array(left_eff_dict, to_radians=False)
        right_eff = dict_to_array(right_eff_dict, to_radians=False)

        joint = np.concatenate([left_pos[:-1], left_pos[-1:], right_pos[:-1], right_pos[-1:]], axis=0)
        vel = np.concatenate([left_vel[:-1], left_vel[-1:], right_vel[:-1], right_vel[-1:]], axis=0)
        effort = np.concatenate([left_eff[:-1], left_eff[-1:], right_eff[:-1], right_eff[-1:]], axis=0)

        # fallback velocity if API returns zeros
        now = time.time()
        if self.prev_joint is not None and self.prev_time is not None and now > self.prev_time:
            est_vel = (joint - self.prev_joint) / (now - self.prev_time)
            # prefer API velocity when non-zero, otherwise use estimate
            mask = np.isfinite(vel)
            vel = np.where(mask, vel, est_vel)
        self.prev_joint = joint.copy()
        self.prev_time = now

        return {
            "joint": joint.astype(np.float32),
            "velocity": vel.astype(np.float32),
            "effort": effort.astype(np.float32),
        }

    def _collect_images(self) -> tuple[Dict[str, np.ndarray], Dict[str, float]]:
        imgs: Dict[str, np.ndarray] = dict()
        camera_ms: Dict[str, float] = dict()
        for key, camera in self.cameras.items():
            cam_start = time.perf_counter()
            color_img, *_ = camera.read_frame(is_color=True, is_depth=False, is_colorized_depth=False, is_point_cloud=False)
            if color_img is None:
                raise RuntimeError(f"未能从相机 {key} 获取图像")
            imgs[key] = color_img.copy()
            camera_ms[key] = (time.perf_counter() - cam_start) * 1000.0
        return imgs, camera_ms

    def get_observation(self) -> Dict[str, object]:
        obs_start = time.perf_counter()
        joint_start = time.perf_counter()
        joint_info = self._collect_joint()
        joint_ms = (time.perf_counter() - joint_start) * 1000.0
        image_start = time.perf_counter()
        images, camera_ms = self._collect_images()
        image_ms = (time.perf_counter() - image_start) * 1000.0
        total_ms = (time.perf_counter() - obs_start) * 1000.0
        self.last_observation_debug = {
            "joint_ms": joint_ms,
            "image_ms": image_ms,
            "total_ms": total_ms,
            "camera_ms": camera_ms,
        }
        return {
            "robot_joint": joint_info["joint"],
            "robot_joint_vel": joint_info["velocity"],
            "robot_joint_effort": joint_info["effort"],
            "images": images,
        }

    def step(self, action: np.ndarray) -> None:
        raw_action = np.asarray(action, dtype=float)
        if raw_action.shape[-1] != (self.arm_axis * 2 + 2):
            raise ValueError(
                f"期待 {self.arm_axis * 2 + 2} 维动作，当前 {raw_action.shape[-1]}"
            )

        # ===【新增】EMA 平滑滤波 (在转角度之前做) ===
        # 这可以防止模型输出的微小高频抖动传导给电机
        ema_applied = self.last_action is not None
        action = raw_action.copy()
        if self.last_action is not None:
            action = self.ema_alpha * action + (1 - self.ema_alpha) * self.last_action
        # ========================================

        # 对绝对关节命令做每步限幅，避免策略第一步猛冲把目标甩出视野。
        limit_applied = False
        if self.prev_joint is not None:
            current_action = np.asarray(self.prev_joint, dtype=float)
            limited_action = action.copy()

            if self.max_joint_delta_deg is not None:
                joint_delta_limit = np.deg2rad(float(self.max_joint_delta_deg))
                joint_indices = [
                    idx for idx in range(self.arm_axis * 2 + 2)
                    if idx not in (self.arm_axis, self.arm_axis * 2 + 1)
                ]
                joint_delta = limited_action[joint_indices] - current_action[joint_indices]
                clipped_joint_delta = np.clip(joint_delta, -joint_delta_limit, joint_delta_limit)
                limit_applied = limit_applied or (not np.allclose(joint_delta, clipped_joint_delta))
                limited_action[joint_indices] = current_action[joint_indices] + clipped_joint_delta

            if self.max_gripper_delta is not None:
                gripper_delta_limit = float(self.max_gripper_delta)
                gripper_indices = (self.arm_axis, self.arm_axis * 2 + 1)
                for idx in gripper_indices:
                    delta = limited_action[idx] - current_action[idx]
                    clipped_delta = float(np.clip(delta, -gripper_delta_limit, gripper_delta_limit))
                    limit_applied = limit_applied or (not np.isclose(delta, clipped_delta))
                    limited_action[idx] = current_action[idx] + clipped_delta

            action = limited_action

        self.last_action = action.copy()

        # 左臂关节 (索引 0~5)
        left_joint = np.degrees(action[0:self.arm_axis])

        # 右臂关节 (索引 7~12)
        right_joint = np.degrees(action[self.arm_axis + 1 : self.arm_axis * 2 + 1])


         # 左臂夹爪 (索引 6)
        # left_gripper = np.array([action[self.arm_axis]])
        # 右臂夹爪 (索引 13)
        # right_gripper = np.array([action[self.arm_axis * 2 + 1]])
        raw_left_gripper = float(np.clip(action[self.arm_axis], 0.0, 1.0))
        raw_right_gripper = float(np.clip(action[self.arm_axis * 2 + 1], 0.0, 1.0))

        # realman_arm.py 会在 set_gripper_position() 内部再乘 1000，
        # 因此这里应直接传 [0, 1] 归一化开口度，而不是先映射到 100mm。
        left_gripper_cmd = raw_left_gripper
        right_gripper_cmd = raw_right_gripper
        force_gripper_refresh = (
            self.control_step_idx % self.gripper_command_interval == 0
        )
        left_gripper_sent = self._should_send_gripper(
            left_gripper_cmd,
            self.last_left_gripper_cmd,
            force_gripper_refresh,
        )
        right_gripper_sent = self._should_send_gripper(
            right_gripper_cmd,
            self.last_right_gripper_cmd,
            force_gripper_refresh,
        )

        self.last_step_debug = {
            "raw_action": raw_action.copy(),
            "executed_action": action.copy(),
            "ema_applied": ema_applied,
            "ema_alpha": float(self.ema_alpha),
            "limit_applied": limit_applied,
            "max_joint_delta_deg": self.max_joint_delta_deg,
            "max_gripper_delta": self.max_gripper_delta,
            "left_joint_deg": left_joint.copy(),
            "right_joint_deg": right_joint.copy(),
            "left_gripper_norm": float(raw_left_gripper),
            "right_gripper_norm": float(raw_right_gripper),
            "left_gripper_cmd_norm": left_gripper_cmd,
            "right_gripper_cmd_norm": right_gripper_cmd,
            "left_gripper_driver_units": int(round(left_gripper_cmd * 1000.0)),
            "right_gripper_driver_units": int(round(right_gripper_cmd * 1000.0)),
            "left_gripper_sent": left_gripper_sent,
            "right_gripper_sent": right_gripper_sent,
            "gripper_command_interval": self.gripper_command_interval,
            "gripper_deadband": self.gripper_deadband,
            "control_step_idx": self.control_step_idx,
        }

        self.left_arm.set_joint_canfd_position(left_joint)
        self.right_arm.set_joint_canfd_position(right_joint)

        if left_gripper_sent:
            self.left_arm.set_gripper_position(left_gripper_cmd)
            self.last_left_gripper_cmd = left_gripper_cmd
        if right_gripper_sent:
            self.right_arm.set_gripper_position(right_gripper_cmd)
            self.last_right_gripper_cmd = right_gripper_cmd
        self.control_step_idx += 1
        # self.left_arm.set_gripper_position(left_gripper)
        # self.right_arm.set_gripper_position(right_gripper)

    def _should_send_gripper(
        self,
        command: float,
        last_command: Optional[float],
        force_refresh: bool,
    ) -> bool:
        if last_command is None:
            return True
        if force_refresh:
            return True
        return abs(command - last_command) >= self.gripper_deadband

    @staticmethod
    def _resolve_arm_config(entry, name: str) -> str:
        if entry is None:
            raise KeyError(f"Realman 配置缺少 {name}")
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict):
            for key in ("config", "path", "file"):
                if key in entry:
                    return entry[key]
        raise ValueError(f"{name} 配置无法解析: {entry}")
