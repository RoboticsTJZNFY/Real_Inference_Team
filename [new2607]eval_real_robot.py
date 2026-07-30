"""
Usage:
(robodiff)$ python eval_real_robot.py -i <ckpt_path> -o <save_dir> --robot_ip <ip_of_ur5>

================ Human in control ==============
Robot movement:
Move your SpaceMouse to move the robot EEF (locked in xy plane).
Press SpaceMouse right button to unlock z axis.
Press SpaceMouse left button to enable rotation axes.

Recording control:
Click the opencv window (make sure it's in focus).
Press "C" to start evaluation (hand control over to policy).
Press "Q" to exit program.

================ Policy in control ==============
Make sure you can hit the robot hardware emergency-stop button quickly! 

Recording control:
Press "S" to stop evaluation and gain control back.
"""

# %%
import time
import csv
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast
from multiprocessing.managers import SharedMemoryManager
import click
import cv2
import numpy as np
import torch
import dill
import hydra
import pathlib
import skvideo.io
from omegaconf import OmegaConf
import scipy.spatial.transform as st
from diffusion_policy.real_world.real_env import RealEnv
try:
    from diffusion_policy.real_world.spacemouse_shared_memory import Spacemouse
except (ImportError, OSError):
    Spacemouse = None
from diffusion_policy.common.precise_sleep import precise_wait
from diffusion_policy.real_world.real_inference_util import (
    get_real_obs_resolution, 
    get_real_obs_dict)
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.common.cv2_util import get_image_transform

OmegaConf.register_new_resolver("eval", eval, replace=True)


def _to_realman_debug_vector(arr: object, arm_axis: int) -> np.ndarray:
    out = np.asarray(arr, dtype=float).copy()
    out[:arm_axis] = np.degrees(out[:arm_axis])
    right_joint_slice = slice(arm_axis + 1, arm_axis * 2 + 1)
    out[right_joint_slice] = np.degrees(out[right_joint_slice])
    return out


def _format_debug_vector(arr: np.ndarray) -> str:
    return "[" + ", ".join(f"{x:.3f}" for x in np.asarray(arr, dtype=float)) + "]"


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _predict_action_chunk(
    *,
    policy: BaseImagePolicy,
    obs_dict: Mapping[str, torch.Tensor],
    action_offset: int,
    steps_per_inference: int,
) -> Tuple[np.ndarray, float]:
    infer_start = time.perf_counter()
    with torch.no_grad():
        result = policy.predict_action(cast(Dict[str, torch.Tensor], obs_dict))
        action_seq = result["action"][0].detach().cpu().numpy()
    infer_ms = (time.perf_counter() - infer_start) * 1000.0

    start_idx = action_offset
    end_idx = start_idx + steps_per_inference
    return action_seq[start_idx:end_idx], infer_ms


class ActionChunkManager:
    """
    Smooths the handoff between successive policy action chunks.

    Realman inference runs a synchronous control loop: the policy predicts a
    short sequence, then the loop consumes it one action at a time. If we switch
    directly from the tail of one chunk to the head of the next, diffusion noise
    and observation latency can create visible pull-back at chunk boundaries.
    This manager keeps a small overlap, blends chunk boundaries, and optionally
    limits command velocity/acceleration before actions reach the robot driver.
    """

    def __init__(
        self,
        *,
        action_dim: int,
        arm_axis: int,
        steps_per_inference: int,
        config: Optional[Mapping[str, Any]] = None,
    ) -> None:
        config = dict(config or {})
        self.enabled = bool(config.get("enabled", False))
        self.async_inference = bool(config.get("async_inference", self.enabled))
        self.action_dim = int(action_dim)
        self.arm_axis = int(arm_axis)
        self.steps_per_inference = int(steps_per_inference)

        self.replan_threshold = int(config.get("replan_threshold", 0))
        self.blend_steps = int(config.get("blend_steps", 0))
        self.transition_steps = int(config.get("transition_steps", self.blend_steps))
        self.preserve_old_actions = bool(config.get("preserve_old_actions", True))
        self.max_queue_steps = int(config.get("max_queue_steps", self.steps_per_inference))
        self.max_joint_delta = self._deg_to_rad_or_none(config.get("max_joint_delta_deg"))
        self.max_joint_accel = self._deg_to_rad_or_none(config.get("max_joint_accel_deg"))
        self.max_gripper_delta = self._float_or_none(config.get("max_gripper_delta"))
        self.max_gripper_accel = self._float_or_none(config.get("max_gripper_accel"))

        if not self.enabled:
            self.replan_threshold = 0
            self.blend_steps = 0
            self.transition_steps = 0
            self.max_joint_delta = None
            self.max_joint_accel = None
            self.max_gripper_delta = None
            self.max_gripper_accel = None
            self.async_inference = False
            self.preserve_old_actions = False

        self.replan_threshold = max(0, min(self.replan_threshold, self.steps_per_inference - 1))
        self.blend_steps = max(0, self.blend_steps)
        self.transition_steps = max(0, self.transition_steps)
        self.max_queue_steps = max(1, self.max_queue_steps)

        self._queue: List[np.ndarray] = []
        self._last_output: Optional[np.ndarray] = None
        self._last_delta: Optional[np.ndarray] = None
        self.last_update_debug: Dict[str, Any] = {}
        self.last_emit_debug: Dict[str, Any] = {}

    @property
    def pending_count(self) -> int:
        return len(self._queue)

    @property
    def mode(self) -> str:
        return "chunk_manager" if self.enabled else "fifo"

    def should_infer(self) -> bool:
        if not self._queue:
            return True
        return self.enabled and len(self._queue) <= self.replan_threshold

    def update(self, action_seq: np.ndarray, skip_steps: Optional[int] = None) -> None:
        action_seq = np.asarray(action_seq, dtype=float)
        if action_seq.ndim != 2 or action_seq.shape[-1] != self.action_dim:
            raise ValueError(
                f"期待 action chunk 形状为 (N, {self.action_dim})，当前 {action_seq.shape}"
            )
        if len(action_seq) == 0:
            self.last_update_debug = {
                "update_applied": False,
                "reason": "empty_action_seq",
            }
            return

        old_queue = [a.copy() for a in self._queue]
        reference = old_queue[0] if old_queue else self._last_output
        raw_first_delta_deg = self._max_abs_joint_delta_deg(reference, action_seq[0])

        if not self.enabled:
            self._queue = [a.copy() for a in action_seq]
            self.last_update_debug = {
                "update_applied": True,
                "blend_applied": False,
                "transition_applied": False,
                "old_pending": len(old_queue),
                "new_chunk": len(action_seq),
                "raw_first_delta_deg": raw_first_delta_deg,
                "queued_first_delta_deg": raw_first_delta_deg,
            }
            return

        new_queue = [a.copy() for a in action_seq]
        if self.preserve_old_actions:
            skip = len(old_queue) if skip_steps is None else max(0, int(skip_steps))
            skip_applied = min(skip, len(new_queue) - 1)
            tail = [a.copy() for a in new_queue[skip_applied:]]
            if not tail:
                tail = [new_queue[-1].copy()]

            seam_anchor = old_queue[-1] if old_queue else self._last_output
            raw_seam_delta_deg = self._max_abs_joint_delta_deg(seam_anchor, tail[0])
            transition = 0
            transition_applied = False
            if seam_anchor is not None:
                transition = min(self.transition_steps, len(tail))
                if transition > 0:
                    for idx in range(transition):
                        weight = self._smoothstep((idx + 1) / (transition + 1))
                        tail[idx] = (1.0 - weight) * seam_anchor + weight * tail[idx]
                    transition_applied = True

            self._queue = (old_queue + tail)[: self.max_queue_steps]
            queued_first_delta_deg = self._max_abs_joint_delta_deg(reference, self._queue[0])
            queued_seam_delta_deg = self._max_abs_joint_delta_deg(
                seam_anchor,
                self._queue[len(old_queue)] if len(self._queue) > len(old_queue) else None,
            )
            self.last_update_debug = {
                "update_applied": True,
                "blend_applied": False,
                "transition_applied": transition_applied,
                "old_pending": len(old_queue),
                "old_preserved": len(old_queue),
                "new_chunk": len(action_seq),
                "skip_steps": skip,
                "skip_steps_applied": skip_applied,
                "blend_steps_applied": 0,
                "transition_steps_applied": transition if transition_applied else 0,
                "raw_first_delta_deg": raw_first_delta_deg,
                "queued_first_delta_deg": queued_first_delta_deg,
                "raw_seam_delta_deg": raw_seam_delta_deg,
                "queued_seam_delta_deg": queued_seam_delta_deg,
                "queue_len_after_update": len(self._queue),
            }
            return

        overlap = min(self.blend_steps, len(old_queue), len(new_queue))
        blend_applied = overlap > 0
        if blend_applied:
            for idx in range(overlap):
                weight = self._smoothstep((idx + 1) / (overlap + 1))
                new_queue[idx] = (1.0 - weight) * old_queue[idx] + weight * new_queue[idx]

        transition = 0
        transition_applied = False
        if not old_queue and self._last_output is not None and self.transition_steps > 1:
            transition = min(self.transition_steps, len(new_queue))
            if transition > 1:
                target = new_queue[transition - 1].copy()
                for idx in range(transition):
                    weight = self._smoothstep((idx + 1) / transition)
                    new_queue[idx] = (1.0 - weight) * self._last_output + weight * target
                transition_applied = True

        self._queue = new_queue
        queued_first_delta_deg = self._max_abs_joint_delta_deg(reference, self._queue[0])
        self.last_update_debug = {
            "update_applied": True,
            "blend_applied": blend_applied,
            "transition_applied": transition_applied,
            "old_pending": len(old_queue),
            "new_chunk": len(action_seq),
            "blend_steps_applied": overlap,
            "transition_steps_applied": transition if transition_applied else 0,
            "raw_first_delta_deg": raw_first_delta_deg,
            "queued_first_delta_deg": queued_first_delta_deg,
            "raw_seam_delta_deg": raw_first_delta_deg,
            "queued_seam_delta_deg": queued_first_delta_deg,
            "queue_len_after_update": len(self._queue),
        }

    def pop(self) -> np.ndarray:
        if not self._queue:
            raise RuntimeError("ActionChunkManager 队列为空，无法 pop 动作")

        raw_action = self._queue.pop(0)
        action, limit_debug = self._apply_limits(raw_action)

        emitted_delta_deg = self._max_abs_joint_delta_deg(self._last_output, action)
        if self._last_output is None:
            self._last_delta = None
        else:
            self._last_delta = action - self._last_output
        self._last_output = action.copy()

        self.last_emit_debug = {
            "limit_applied": limit_debug["limit_applied"],
            "velocity_limit_applied": limit_debug["velocity_limit_applied"],
            "accel_limit_applied": limit_debug["accel_limit_applied"],
            "emitted_delta_deg": emitted_delta_deg,
            "pending_after_pop": len(self._queue),
        }
        return action

    def _apply_limits(self, raw_action: np.ndarray) -> Tuple[np.ndarray, Dict[str, bool]]:
        action = raw_action.copy()
        velocity_limit_applied = False
        accel_limit_applied = False

        if not self.enabled or self._last_output is None:
            return action, {
                "limit_applied": False,
                "velocity_limit_applied": False,
                "accel_limit_applied": False,
            }

        delta = action - self._last_output
        limited_delta = delta.copy()

        if self.max_joint_accel is not None and self._last_delta is not None:
            joint_accel = limited_delta[self.joint_indices] - self._last_delta[self.joint_indices]
            clipped_accel = np.clip(joint_accel, -self.max_joint_accel, self.max_joint_accel)
            accel_limit_applied = accel_limit_applied or (
                not np.allclose(joint_accel, clipped_accel)
            )
            limited_delta[self.joint_indices] = (
                self._last_delta[self.joint_indices] + clipped_accel
            )

        if self.max_joint_delta is not None:
            joint_delta = limited_delta[self.joint_indices]
            clipped_joint_delta = np.clip(joint_delta, -self.max_joint_delta, self.max_joint_delta)
            velocity_limit_applied = velocity_limit_applied or (
                not np.allclose(joint_delta, clipped_joint_delta)
            )
            limited_delta[self.joint_indices] = clipped_joint_delta

        if self.max_gripper_accel is not None and self._last_delta is not None:
            gripper_accel = (
                limited_delta[self.gripper_indices] - self._last_delta[self.gripper_indices]
            )
            clipped_gripper_accel = np.clip(
                gripper_accel, -self.max_gripper_accel, self.max_gripper_accel
            )
            accel_limit_applied = accel_limit_applied or (
                not np.allclose(gripper_accel, clipped_gripper_accel)
            )
            limited_delta[self.gripper_indices] = (
                self._last_delta[self.gripper_indices] + clipped_gripper_accel
            )

        if self.max_gripper_delta is not None:
            gripper_delta = limited_delta[self.gripper_indices]
            clipped_gripper_delta = np.clip(
                gripper_delta, -self.max_gripper_delta, self.max_gripper_delta
            )
            velocity_limit_applied = velocity_limit_applied or (
                not np.allclose(gripper_delta, clipped_gripper_delta)
            )
            limited_delta[self.gripper_indices] = clipped_gripper_delta

        action = self._last_output + limited_delta
        action[self.gripper_indices] = np.clip(action[self.gripper_indices], 0.0, 1.0)
        return action, {
            "limit_applied": velocity_limit_applied or accel_limit_applied,
            "velocity_limit_applied": velocity_limit_applied,
            "accel_limit_applied": accel_limit_applied,
        }

    @property
    def joint_indices(self) -> Sequence[int]:
        return [
            idx for idx in range(self.action_dim)
            if idx not in (self.arm_axis, self.arm_axis * 2 + 1)
        ]

    @property
    def gripper_indices(self) -> Sequence[int]:
        return [self.arm_axis, self.arm_axis * 2 + 1]

    def _max_abs_joint_delta_deg(
        self,
        reference: Optional[np.ndarray],
        action: Optional[np.ndarray],
    ) -> float:
        if reference is None or action is None:
            return 0.0
        delta = np.asarray(action, dtype=float) - np.asarray(reference, dtype=float)
        return float(np.max(np.abs(np.degrees(delta[self.joint_indices]))))

    @staticmethod
    def _smoothstep(x: float) -> float:
        x = float(np.clip(x, 0.0, 1.0))
        return x * x * (3.0 - 2.0 * x)

    @staticmethod
    def _deg_to_rad_or_none(value: object) -> Optional[float]:
        if value is None:
            return None
        return float(np.deg2rad(float(value)))

    @staticmethod
    def _float_or_none(value: object) -> Optional[float]:
        if value is None:
            return None
        return float(value)


def run_realman(
    policy: BaseImagePolicy,
    device: torch.device,
    cfg: OmegaConf,
    output: str,
    realman_config: str,
    camera_order: str,
    steps_per_inference: int,
    max_duration: float,
    frequency: float,
    realman_max_steps: int,
    realman_log_csv: bool,
    realman_debug: bool,
    realman_debug_every: int,
    action_offset: int,
    delta_action: bool,
    init_joints: bool,
) -> None:
    if realman_config is None:
        raise click.UsageError("--realman_config 必须在 robot_type=realman 时提供")
    if delta_action:
        raise NotImplementedError("当前 Realman 推理不支持 delta_action 模式")

    from diffusion_policy.real_world.realman_env import RealmanEnv

    camera_keys = [name.strip() for name in camera_order.split(",") if name.strip()]
    if not camera_keys:
        raise ValueError("camera_order 至少包含一个有效相机名称")

    output_path = pathlib.Path(output).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    env = RealmanEnv(
        config_path=realman_config,
        output_dir=output_path,
        camera_keys=camera_keys,
        debug=realman_debug,
    )
    if init_joints:
        env.reset()
    else:
        print("Skipping Realman joint reset. Use -j/--init_joints to reset before inference.")

    n_obs_steps = cfg.n_obs_steps
    dt = 1.0 / frequency
    shape_meta = cfg.task.shape_meta
    obs_meta = shape_meta["obs"]
    include_effort = "robot_joint_effort" in obs_meta

    joint_buffer = deque(maxlen=n_obs_steps)
    vel_buffer = deque(maxlen=n_obs_steps)
    effort_buffer = deque(maxlen=n_obs_steps)
    image_buffer = {key: deque(maxlen=n_obs_steps) for key in camera_keys}

    print("Collecting initial observations for Realman...")
    while len(joint_buffer) < n_obs_steps:
        obs_raw = env.get_observation()
        joint_buffer.append(obs_raw["robot_joint"])
        vel_buffer.append(obs_raw["robot_joint_vel"])
        if include_effort:
            effort_buffer.append(obs_raw["robot_joint_effort"])
        for key in camera_keys:
            image_buffer[key].append(obs_raw["images"][key])
        time.sleep(dt)

    policy.reset()
    chunk_manager = ActionChunkManager(
        action_dim=env.arm_axis * 2 + 2,
        arm_axis=env.arm_axis,
        steps_per_inference=steps_per_inference,
        config=cast(Mapping[str, Any], getattr(env, "_cfg", {}).get("chunk_manager", {})),
    )
    print(
        "Realman action chunk mode: "
        f"{chunk_manager.mode}, "
        f"async_inference={chunk_manager.async_inference}, "
        f"preserve_old_actions={chunk_manager.preserve_old_actions}, "
        f"replan_threshold={chunk_manager.replan_threshold}, "
        f"blend_steps={chunk_manager.blend_steps}, "
        f"transition_steps={chunk_manager.transition_steps}"
    )
    inference_executor: Optional[ThreadPoolExecutor] = None
    inference_future: Optional[Future] = None
    inference_submit_pending: Optional[int] = None
    if chunk_manager.async_inference:
        inference_executor = ThreadPoolExecutor(max_workers=1)

    step_count = 0
    t_start = time.time()
    last_status_print = t_start
    last_inference_ms = 0.0
    actual_fps_ema = 0.0

    csv_writer = None
    csv_file = None
    if realman_log_csv:
        csv_file = open(output_path / "realman_actions.csv", "w", newline="")
        csv_writer = csv.writer(csv_file)
        header = ["timestep"]
        header.extend(
            [
                "left_joint_1",
                "left_joint_2",
                "left_joint_3",
                "left_joint_4",
                "left_joint_5",
                "left_joint_6",
                "left_gripper",
                "right_joint_1",
                "right_joint_2",
                "right_joint_3",
                "right_joint_4",
                "right_joint_5",
                "right_joint_6",
                "right_gripper",
            ]
        )
        csv_writer.writerow(header)

    try:
        while step_count < realman_max_steps and (time.time() - t_start) < max_duration:
            iter_start = time.time()
            iter_perf_start = time.perf_counter()
            obs_start = time.perf_counter()
            obs_raw = env.get_observation()
            obs_ms = (time.perf_counter() - obs_start) * 1000.0
            joint_buffer.append(obs_raw["robot_joint"])
            vel_buffer.append(obs_raw["robot_joint_vel"])
            if include_effort:
                effort_buffer.append(obs_raw["robot_joint_effort"])
            for key in camera_keys:
                image_buffer[key].append(obs_raw["images"][key])

            prep_start = time.perf_counter()
            env_obs = {
                "robot_joint": np.stack(list(joint_buffer), axis=0),
                "robot_joint_vel": np.stack(list(vel_buffer), axis=0),
            }
            if include_effort:
                env_obs["robot_joint_effort"] = np.stack(list(effort_buffer), axis=0)
            for idx, key in enumerate(camera_keys):
                env_obs[f"camera_{idx}"] = np.stack(list(image_buffer[key]), axis=0)

            obs_dict_np = get_real_obs_dict(env_obs, shape_meta=shape_meta)

            # 将 numpy 数据转为 Tensor 并移动到 GPU
            obs_dict = dict_apply(
                obs_dict_np, lambda x: torch.from_numpy(x).unsqueeze(0).to(device)
            )
            prep_ms = (time.perf_counter() - prep_start) * 1000.0

            did_infer = False
            submitted_infer = False
            infer_ms = 0.0
            chunk_debug: Dict[str, Any] = {}
            if inference_executor is None:
                if chunk_manager.should_infer():
                    did_infer = True
                    action_seq, infer_ms = _predict_action_chunk(
                        policy=policy,
                        obs_dict=obs_dict,
                        action_offset=action_offset,
                        steps_per_inference=steps_per_inference,
                    )
                    last_inference_ms = infer_ms
                    if action_seq.shape[0] == 0:
                        continue
                    chunk_manager.update(action_seq)
                    chunk_debug.update(chunk_manager.last_update_debug)
            else:
                if inference_future is not None and inference_future.done():
                    did_infer = True
                    action_seq, infer_ms = inference_future.result()
                    skip_steps = inference_submit_pending
                    inference_future = None
                    inference_submit_pending = None
                    last_inference_ms = infer_ms
                    if action_seq.shape[0] == 0:
                        continue
                    chunk_manager.update(action_seq, skip_steps=skip_steps)
                    chunk_debug.update(chunk_manager.last_update_debug)

                if chunk_manager.should_infer() and inference_future is None:
                    inference_submit_pending = chunk_manager.pending_count
                    inference_future = inference_executor.submit(
                        _predict_action_chunk,
                        policy=policy,
                        obs_dict=obs_dict,
                        action_offset=action_offset,
                        steps_per_inference=steps_per_inference,
                    )
                    submitted_infer = True

                if chunk_manager.pending_count == 0:
                    if inference_future is None:
                        inference_submit_pending = chunk_manager.pending_count
                        inference_future = inference_executor.submit(
                            _predict_action_chunk,
                            policy=policy,
                            obs_dict=obs_dict,
                            action_offset=action_offset,
                            steps_per_inference=steps_per_inference,
                        )
                        submitted_infer = True
                    did_infer = True
                    action_seq, infer_ms = inference_future.result()
                    skip_steps = inference_submit_pending
                    inference_future = None
                    inference_submit_pending = None
                    last_inference_ms = infer_ms
                    if action_seq.shape[0] == 0:
                        continue
                    chunk_manager.update(action_seq, skip_steps=skip_steps)
                    chunk_debug.update(chunk_manager.last_update_debug)

            # 取出 manager 平滑后的下一个动作，可以直接传给 env.step
            action = chunk_manager.pop()
            chunk_debug.update(chunk_manager.last_emit_debug)
            step_start = time.perf_counter()
            env.step(action)
            step_ms = (time.perf_counter() - step_start) * 1000.0
            
            if csv_writer is not None:
                log_action = action.copy()
                # 两个机械臂的关节都以角度记录，夹爪保持 [0, 1] 原始值。
                log_action[: env.arm_axis] = np.degrees(log_action[: env.arm_axis])
                right_joint_slice = slice(env.arm_axis + 1, env.arm_axis * 2 + 1)
                log_action[right_joint_slice] = np.degrees(log_action[right_joint_slice])
                csv_writer.writerow([step_count] + log_action.tolist())

            compute_ms = (time.perf_counter() - iter_perf_start) * 1000.0
            cycle_target = iter_start + dt
            sleep_s = max(0.0, cycle_target - time.time())
            sleep_ms = sleep_s * 1000.0
            overrun_ms = max(0.0, compute_ms - dt * 1000.0)
            precise_wait(cycle_target, time_func=time.time)
            cycle_time = time.time() - iter_start
            actual_fps = 1.0 / max(cycle_time, 1e-6)
            if actual_fps_ema == 0.0:
                actual_fps_ema = actual_fps
            else:
                actual_fps_ema = 0.9 * actual_fps_ema + 0.1 * actual_fps

            if realman_debug and (
                step_count < 3 or ((step_count + 1) % max(1, realman_debug_every) == 0)
            ):
                obs_debug = cast(Mapping[str, object], env.last_observation_debug or {})
                step_debug = cast(Mapping[str, object], env.last_step_debug or {})
                obs_joint_dbg = _to_realman_debug_vector(obs_raw["robot_joint"], env.arm_axis)
                obs_vel_dbg = _to_realman_debug_vector(obs_raw["robot_joint_vel"], env.arm_axis)
                raw_action_dbg = _to_realman_debug_vector(action, env.arm_axis)
                executed_action_dbg = _to_realman_debug_vector(
                    step_debug.get("executed_action", action), env.arm_axis
                )
                delta_dbg = executed_action_dbg - obs_joint_dbg
                left_delta = delta_dbg[: env.arm_axis]
                right_delta = delta_dbg[env.arm_axis + 1 : env.arm_axis * 2 + 1]
                camera_ms = cast(Mapping[str, object], obs_debug.get("camera_ms", {}))
                camera_ms_str = ", ".join(
                    f"{key}={_safe_float(val):.1f}"
                    for key, val in camera_ms.items()
                )
                print(
                    f"[TimingDebug] step={step_count} "
                    f"target_dt_ms={dt * 1000.0:.1f} "
                    f"obs_ms={obs_ms:.1f} "
                    f"joint_ms={_safe_float(obs_debug.get('joint_ms', 0.0)):.1f} "
                    f"image_ms={_safe_float(obs_debug.get('image_ms', 0.0)):.1f} "
                    f"prep_ms={prep_ms:.1f} "
                    f"infer_ms={infer_ms:.1f} "
                    f"step_ms={step_ms:.1f} "
                    f"sleep_ms={sleep_ms:.1f} "
                    f"overrun_ms={overrun_ms:.1f} "
                    f"actual_fps={actual_fps_ema:.2f} "
                    f"did_infer={int(did_infer)} "
                    f"submitted_infer={int(submitted_infer)} "
                    f"infer_pending={int(inference_future is not None)} "
                    f"pending={chunk_manager.pending_count} "
                    f"chunk_mode={chunk_manager.mode} "
                    f"chunk_blend={int(_safe_float(chunk_debug.get('blend_steps_applied', 0.0)))} "
                    f"chunk_transition={int(_safe_float(chunk_debug.get('transition_steps_applied', 0.0)))} "
                    f"chunk_limit={int(bool(chunk_debug.get('limit_applied', False)))} "
                    f"chunk_keep={int(_safe_float(chunk_debug.get('old_preserved', 0.0)))} "
                    f"chunk_skip={int(_safe_float(chunk_debug.get('skip_steps_applied', 0.0)))} "
                    f"chunk_raw_jump_deg={_safe_float(chunk_debug.get('raw_first_delta_deg', 0.0)):.3f} "
                    f"chunk_queue_jump_deg={_safe_float(chunk_debug.get('queued_first_delta_deg', 0.0)):.3f} "
                    f"chunk_raw_seam_deg={_safe_float(chunk_debug.get('raw_seam_delta_deg', 0.0)):.3f} "
                    f"chunk_queue_seam_deg={_safe_float(chunk_debug.get('queued_seam_delta_deg', 0.0)):.3f} "
                    f"chunk_emit_delta_deg={_safe_float(chunk_debug.get('emitted_delta_deg', 0.0)):.3f} "
                    f"camera_ms=({camera_ms_str})"
                )
                print(
                    f"[ObsDebug] step={step_count} "
                    f"L_joint_deg={_format_debug_vector(obs_joint_dbg[: env.arm_axis])} "
                    f"R_joint_deg={_format_debug_vector(obs_joint_dbg[env.arm_axis + 1 : env.arm_axis * 2 + 1])} "
                    f"L_gripper={obs_joint_dbg[env.arm_axis]:.3f} "
                    f"R_gripper={obs_joint_dbg[env.arm_axis * 2 + 1]:.3f} "
                    f"L_vel_norm={np.linalg.norm(obs_vel_dbg[: env.arm_axis]):.3f} "
                    f"R_vel_norm={np.linalg.norm(obs_vel_dbg[env.arm_axis + 1 : env.arm_axis * 2 + 1]):.3f}"
                )
                print(
                    f"[CmdDebug] step={step_count} "
                    f"raw_L_deg={_format_debug_vector(raw_action_dbg[: env.arm_axis])} "
                    f"raw_R_deg={_format_debug_vector(raw_action_dbg[env.arm_axis + 1 : env.arm_axis * 2 + 1])} "
                    f"raw_gripper=(L={raw_action_dbg[env.arm_axis]:.3f}, R={raw_action_dbg[env.arm_axis * 2 + 1]:.3f}) "
                    f"exec_gripper_norm=(L={_safe_float(step_debug.get('left_gripper_cmd_norm', 0.0)):.3f}, R={_safe_float(step_debug.get('right_gripper_cmd_norm', 0.0)):.3f}) "
                    f"driver_units=(L={int(_safe_float(step_debug.get('left_gripper_driver_units', 0.0)))}, R={int(_safe_float(step_debug.get('right_gripper_driver_units', 0.0)))}) "
                    f"gripper_sent=(L={int(bool(step_debug.get('left_gripper_sent', False)))}, R={int(bool(step_debug.get('right_gripper_sent', False)))}) "
                    f"ema_applied={step_debug.get('ema_applied', False)} "
                    f"max_abs_delta_deg=(L={np.max(np.abs(left_delta)):.3f}, R={np.max(np.abs(right_delta)):.3f})"
                )

            now = time.time()
            if now - last_status_print >= 1.0:
                print(
                    f"[Status] step={step_count} "
                    f"target_fps={frequency:.1f} "
                    f"actual_fps={actual_fps_ema:.2f} "
                    f"infer_ms={last_inference_ms:.1f} "
                    f"pending={chunk_manager.pending_count} "
                    f"gripper=(L={action[6]:.3f}, R={action[13]:.3f})"
                )
                last_status_print = now
            step_count += 1

    except KeyboardInterrupt:
        print("Realman evaluation interrupted by user.")
    finally:
        env.close()
        if inference_executor is not None:
            inference_executor.shutdown(wait=True)
        if csv_file is not None:
            csv_file.close()
        print(f"Realman evaluation finished. Executed {step_count} steps.")

@click.command()
@click.option('--input', '-i', required=True, help='Path to checkpoint')
@click.option('--output', '-o', required=True, help='Directory to save recording')
@click.option('--robot-type', '--robot_type', type=click.Choice(['ur5', 'realman']), default='ur5', help='Robot platform choice.')
@click.option('--robot-ip', '--robot_ip', '-ri', default=None, help="UR5's IP address e.g. 192.168.0.204")
@click.option('--realman-config', '--realman_config', default=None, help='Realman config YAML when robot_type=realman.')
@click.option('--realman-camera-order', '--realman_camera_order', default='cam_high,cam_left,cam_low,cam_right', help='Camera order for Realman.')
@click.option('--realman-max-steps', '--realman_max_steps', default=400, type=int, help='Max control steps for Realman evaluation.')
@click.option('--realman-log-csv', '--realman_log_csv', is_flag=True, default=False, help='Record executed actions/qpos to CSV when using Realman.')
@click.option('--realman-debug', '--realman_debug', is_flag=True, default=False, help='Print per-step timing/action diagnostics for Realman inference.')
@click.option('--realman-debug-every', '--realman_debug_every', default=10, type=int, help='Print detailed Realman diagnostics every N steps.')
@click.option('--match_dataset', '-m', default=None, help='Dataset used to overlay and adjust initial condition')
@click.option('--match_episode', '-me', default=None, type=int, help='Match specific episode from the match dataset')
@click.option('--vis_camera_idx', default=0, type=int, help="Which RealSense camera to visualize.")
@click.option('--init_joints', '-j', is_flag=True, default=False, help="Whether to initialize robot joint configuration in the beginning.")
@click.option('--steps-per-inference', '--steps_per_inference', '-si', default=6, type=int, help="Action horizon for inference.")
@click.option('--max-duration', '--max_duration', '-md', default=60, help='Max duration for each epoch in seconds.')
@click.option('--frequency', '-f', default=10, type=float, help="Control frequency in Hz.")
@click.option('--command-latency', '--command_latency', '-cl', default=0.01, type=float, help="Latency between receiving SapceMouse command to executing on Robot in Sec.")
def main(input, output, robot_type, robot_ip, realman_config, realman_camera_order,
    realman_max_steps, realman_log_csv, realman_debug, realman_debug_every,
    match_dataset, match_episode,
    vis_camera_idx, init_joints, 
    steps_per_inference, max_duration,
    frequency, command_latency):
    # load match_dataset
    match_camera_idx = 0
    episode_first_frame_map = dict()
    if match_dataset is not None:
        match_dir = pathlib.Path(match_dataset)
        match_video_dir = match_dir.joinpath('videos')
        for vid_dir in match_video_dir.glob("*/"):
            episode_idx = int(vid_dir.stem)
            match_video_path = vid_dir.joinpath(f'{match_camera_idx}.mp4')
            if match_video_path.exists():
                frames = skvideo.io.vread(
                    str(match_video_path), num_frames=1)
                episode_first_frame_map[episode_idx] = frames[0]
    print(f"Loaded initial frame for {len(episode_first_frame_map)} episodes")
    
    # load checkpoint
    ckpt_path = input
    payload = torch.load(open(ckpt_path, 'rb'), pickle_module=dill)
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    # hacks for method-specific setup.
    action_offset = 0
    delta_action = False
    policy_target = str(getattr(cfg, '_target_', '')).lower()
    is_diffusion_policy = (
        'diffusion' in str(cfg.name).lower()
        or 'traindiffusionunet' in policy_target
    )

    if is_diffusion_policy:
        # diffusion model
        policy: BaseImagePolicy
        policy = workspace.model
        if cfg.training.use_ema:
            policy = workspace.ema_model

        device = torch.device('cuda')
        policy.eval().to(device)

        # set inference params
        policy.num_inference_steps = 50 # DDIM inference iterations
        policy.n_action_steps = cfg.n_action_steps
        if steps_per_inference > policy.n_action_steps:
            raise click.UsageError(
                f"--steps_per_inference={steps_per_inference} 超过训练配置的 "
                f"n_action_steps={policy.n_action_steps}"
            )

    elif 'robomimic' in cfg.name:
        # BCRNN model
        policy: BaseImagePolicy
        policy = workspace.model

        device = torch.device('cuda')
        policy.eval().to(device)

        # BCRNN always has action horizon of 1
        steps_per_inference = 1
        action_offset = cfg.n_latency_steps
        delta_action = cfg.task.dataset.get('delta_action', False)

    elif 'ibc' in cfg.name:
        policy: BaseImagePolicy
        policy = workspace.model
        policy.pred_n_iter = 5
        policy.pred_n_samples = 4096

        device = torch.device('cuda')
        policy.eval().to(device)
        steps_per_inference = 1
        action_offset = 1
        delta_action = cfg.task.dataset.get('delta_action', False)
    else:
        raise RuntimeError("Unsupported policy type: ", cfg.name)

    # setup experiment
    dt = 1/frequency

    obs_res = get_real_obs_resolution(cfg.task.shape_meta)
    n_obs_steps = cfg.n_obs_steps
    print("n_obs_steps: ", n_obs_steps)
    print("steps_per_inference:", steps_per_inference)
    print("action_offset:", action_offset)

    if robot_type == 'ur5' and robot_ip is None:
        raise click.UsageError("--robot_ip 必须在 robot_type=ur5 时提供")

    if robot_type == 'realman':
        run_realman(
            policy=policy,
            device=device,
            cfg=cfg,
            output=output,
            realman_config=realman_config,
            camera_order=realman_camera_order,
            steps_per_inference=steps_per_inference,
            max_duration=max_duration,
            frequency=frequency,
            realman_max_steps=realman_max_steps,
            realman_log_csv=realman_log_csv,
            realman_debug=realman_debug,
            realman_debug_every=realman_debug_every,
            action_offset=action_offset,
            delta_action=delta_action,
            init_joints=init_joints,
        )
        return


    if Spacemouse is None:
        raise RuntimeError(
            "SpaceMouse support requires the 'spnav' Python package and the native "
            "'libspnav' shared library to be installed. Install libspnav (e.g. "
            "`sudo apt-get install spacenavd libspnav-dev`) or run with "
            "`--robot-type realman` which does not require SpaceMouse."
        )

    with SharedMemoryManager() as shm_manager:
        with Spacemouse(shm_manager=shm_manager) as sm, RealEnv(
            output_dir=output, 
            robot_ip=robot_ip, 
            frequency=frequency,
            n_obs_steps=n_obs_steps,
            obs_image_resolution=obs_res,
            obs_float32=True,
            init_joints=init_joints,
            enable_multi_cam_vis=True,
            record_raw_video=True,
            # number of threads per camera view for video recording (H.264)
            thread_per_video=3,
            # video recording quality, lower is better (but slower).
            video_crf=21,
            shm_manager=shm_manager) as env:
            cv2.setNumThreads(1)

            # Should be the same as demo
            # realsense exposure
            env.realsense.set_exposure(exposure=120, gain=0)
            # realsense white balance
            env.realsense.set_white_balance(white_balance=5900)

            print("Waiting for realsense")
            time.sleep(1.0)

            print("Warming up policy inference")
            obs = env.get_obs()
            with torch.no_grad():
                policy.reset()
                obs_dict_np = get_real_obs_dict(
                    env_obs=obs, shape_meta=cfg.task.shape_meta)
                obs_dict = dict_apply(obs_dict_np, 
                    lambda x: torch.from_numpy(x).unsqueeze(0).to(device))
                result = policy.predict_action(obs_dict)
                action = result['action'][0].detach().to('cpu').numpy()
                assert action.shape[-1] == 2
                del result

            print('Ready!')
            while True:
                # ========= human control loop ==========
                print("Human in control!")
                state = env.get_robot_state()
                target_pose = state['TargetTCPPose']
                t_start = time.monotonic()
                iter_idx = 0
                while True:
                    # calculate timing
                    t_cycle_end = t_start + (iter_idx + 1) * dt
                    t_sample = t_cycle_end - command_latency
                    t_command_target = t_cycle_end + dt

                    # pump obs
                    obs = env.get_obs()

                    # visualize
                    episode_id = env.replay_buffer.n_episodes
                    vis_img = obs[f'camera_{vis_camera_idx}'][-1]
                    match_episode_id = episode_id
                    if match_episode is not None:
                        match_episode_id = match_episode
                    if match_episode_id in episode_first_frame_map:
                        match_img = episode_first_frame_map[match_episode_id]
                        ih, iw, _ = match_img.shape
                        oh, ow, _ = vis_img.shape
                        tf = get_image_transform(
                            input_res=(iw, ih), 
                            output_res=(ow, oh), 
                            bgr_to_rgb=False)
                        match_img = tf(match_img).astype(np.float32) / 255
                        vis_img = np.minimum(vis_img, match_img)

                    text = f'Episode: {episode_id}'
                    cv2.putText(
                        vis_img,
                        text,
                        (10,20),
                        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                        fontScale=0.5,
                        thickness=1,
                        color=(255,255,255)
                    )
                    cv2.imshow('default', vis_img[...,::-1])
                    key_stroke = cv2.pollKey()
                    if key_stroke == ord('q'):
                        # Exit program
                        env.end_episode()
                        # Daemon 线程会自动退出，无需显式停止
                        exit(0)
                    elif key_stroke == ord('c'):
                        # Exit human control loop
                        # hand control over to the policy
                        break

                    precise_wait(t_sample)
                    # get teleop command
                    sm_state = sm.get_motion_state_transformed()
                    # print(sm_state)
                    dpos = sm_state[:3] * (env.max_pos_speed / frequency)
                    drot_xyz = sm_state[3:] * (env.max_rot_speed / frequency)
  
                    if not sm.is_button_pressed(0):
                        # translation mode
                        drot_xyz[:] = 0
                    else:
                        dpos[:] = 0
                    if not sm.is_button_pressed(1):
                        # 2D translation mode
                        dpos[2] = 0    

                    drot = st.Rotation.from_euler('xyz', drot_xyz)
                    target_pose[:3] += dpos
                    target_pose[3:] = (drot * st.Rotation.from_rotvec(
                        target_pose[3:])).as_rotvec()
                    # clip target pose
                    target_pose[:2] = np.clip(target_pose[:2], [0.25, -0.45], [0.77, 0.40])

                    # execute teleop command
                    env.exec_actions(
                        actions=[target_pose], 
                        timestamps=[t_command_target-time.monotonic()+time.time()])
                    precise_wait(t_cycle_end)
                    iter_idx += 1
                
                # ========== policy control loop ==============
                try:
                    # start episode
                    policy.reset()
                    start_delay = 1.0
                    eval_t_start = time.time() + start_delay
                    t_start = time.monotonic() + start_delay
                    env.start_episode(eval_t_start)
                    # wait for 1/30 sec to get the closest frame actually
                    # reduces overall latency
                    frame_latency = 1/30
                    precise_wait(eval_t_start - frame_latency, time_func=time.time)
                    print("Started!")
                    iter_idx = 0
                    term_area_start_timestamp = float('inf')
                    perv_target_pose = None
                    while True:
                        # calculate timing
                        t_cycle_end = t_start + (iter_idx + steps_per_inference) * dt

                        # get obs
                        print('get_obs')
                        obs = env.get_obs()
                        obs_timestamps = obs['timestamp']
                        print(f'Obs latency {time.time() - obs_timestamps[-1]}')

                        # run inference
                        with torch.no_grad():
                            s = time.time()
                            obs_dict_np = get_real_obs_dict(
                                env_obs=obs, shape_meta=cfg.task.shape_meta)
                            obs_dict = dict_apply(obs_dict_np, 
                                lambda x: torch.from_numpy(x).unsqueeze(0).to(device))
                            result = policy.predict_action(obs_dict)
                            # this action starts from the first obs step
                            action = result['action'][0].detach().to('cpu').numpy()
                            print('Inference latency:', time.time() - s)
                        
                        # convert policy action to env actions
                        if delta_action:
                            assert len(action) == 1
                            if perv_target_pose is None:
                                perv_target_pose = obs['robot_eef_pose'][-1]
                            this_target_pose = perv_target_pose.copy()
                            this_target_pose[[0,1]] += action[-1]
                            perv_target_pose = this_target_pose
                            this_target_poses = np.expand_dims(this_target_pose, axis=0)
                        else:
                            this_target_poses = np.zeros((len(action), len(target_pose)), dtype=np.float64)
                            this_target_poses[:] = target_pose
                            this_target_poses[:,[0,1]] = action

                        # deal with timing
                        # the same step actions are always the target for
                        action_timestamps = (np.arange(len(action), dtype=np.float64) + action_offset
                            ) * dt + obs_timestamps[-1]
                        action_exec_latency = 0.01
                        curr_time = time.time()
                        is_new = action_timestamps > (curr_time + action_exec_latency)
                        if np.sum(is_new) == 0:
                            # exceeded time budget, still do something
                            this_target_poses = this_target_poses[[-1]]
                            # schedule on next available step
                            next_step_idx = int(np.ceil((curr_time - eval_t_start) / dt))
                            action_timestamp = eval_t_start + (next_step_idx) * dt
                            print('Over budget', action_timestamp - curr_time)
                            action_timestamps = np.array([action_timestamp])
                        else:
                            this_target_poses = this_target_poses[is_new]
                            action_timestamps = action_timestamps[is_new]

                        # clip actions
                        this_target_poses[:,:2] = np.clip(
                            this_target_poses[:,:2], [0.25, -0.45], [0.77, 0.40])

                        # execute actions
                        env.exec_actions(
                            actions=this_target_poses,
                            timestamps=action_timestamps
                        )
                        print(f"Submitted {len(this_target_poses)} steps of actions.")

                        # visualize
                        episode_id = env.replay_buffer.n_episodes
                        vis_img = obs[f'camera_{vis_camera_idx}'][-1]
                        text = 'Episode: {}, Time: {:.1f}'.format(
                            episode_id, time.monotonic() - t_start
                        )
                        cv2.putText(
                            vis_img,
                            text,
                            (10,20),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=0.5,
                            thickness=1,
                            color=(255,255,255)
                        )
                        cv2.imshow('default', vis_img[...,::-1])
                        # 仅用于保持 OpenCV 窗口响应，逻辑已移交 pynput
                        key_stroke = cv2.pollKey()
                        
                        if key_stroke == ord('s'):
                            # Stop episode
                            # Hand control back to human
                            env.end_episode()
                            print('Stopped.')
                            break

                        # auto termination
                        terminate = False
                        if time.monotonic() - t_start > max_duration:
                            terminate = True
                            print('Terminated by the timeout!')

                        term_pose = np.array([ 3.40948500e-01,  2.17721816e-01,  4.59076878e-02,  2.22014183e+00, -2.22184883e+00, -4.07186655e-04])
                        curr_pose = obs['robot_eef_pose'][-1]
                        dist = np.linalg.norm((curr_pose - term_pose)[:2], axis=-1)
                        if dist < 0.03:
                            # in termination area
                            curr_timestamp = obs['timestamp'][-1]
                            if term_area_start_timestamp > curr_timestamp:
                                term_area_start_timestamp = curr_timestamp
                            else:
                                term_area_time = curr_timestamp - term_area_start_timestamp
                                if term_area_time > 0.5:
                                    terminate = True
                                    print('Terminated by the policy!')
                        else:
                            # out of the area
                            term_area_start_timestamp = float('inf')

                        if terminate:
                            env.end_episode()
                            break

                        # wait for execution
                        precise_wait(t_cycle_end - frame_latency)
                        iter_idx += steps_per_inference

                except KeyboardInterrupt:
                    print("Interrupted!")
                    # stop robot.
                    env.end_episode()
                
                print("Stopped.")



# %%
if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("KeyboardInterrupt")
