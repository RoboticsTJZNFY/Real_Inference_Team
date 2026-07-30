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
from typing import List, Mapping, cast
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
    pending_actions: List[np.ndarray] = []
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
            infer_ms = 0.0
            if not pending_actions:
                did_infer = True
                with torch.no_grad():
                    infer_start = time.perf_counter()
                    result = policy.predict_action(obs_dict)
                    infer_ms = (time.perf_counter() - infer_start) * 1000.0
                    last_inference_ms = infer_ms
                    action_seq = result["action"][0].detach().cpu().numpy()
                
                start_idx = action_offset
                end_idx = start_idx + steps_per_inference
                action_seq = action_seq[start_idx:end_idx]
                
                if action_seq.shape[0] == 0:
                    continue
                
                # 将 (N, 7) 的数组拆分成 N 个 (7,) 的一维数组存入列表
                pending_actions = [a for a in action_seq]

            # 取出列表中的第一个动作，它是 (7,) 维度，可以直接传给 env.step
            action = pending_actions.pop(0)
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
            sleep_s = max(0.0, dt - compute_ms / 1000.0)
            sleep_ms = sleep_s * 1000.0
            overrun_ms = max(0.0, compute_ms - dt * 1000.0)
            time.sleep(sleep_s)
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
                    f"pending={len(pending_actions)} "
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
                    f"gripper=(L={action[6]:.3f}, R={action[13]:.3f})"
                )
                last_status_print = now
            step_count += 1

    except KeyboardInterrupt:
        print("Realman evaluation interrupted by user.")
    finally:
        env.close()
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
    # Experiment names may be overridden during training, so also identify
    # diffusion checkpoints from their workspace class.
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
