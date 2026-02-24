# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

########################################################################################
# Utilities
########################################################################################

import logging
import time
import traceback
from contextlib import nullcontext
from copy import copy
from functools import cache

import rerun as rr
import torch
from deepdiff import DeepDiff
from termcolor import colored
import numpy as np

from lerobot.common.datasets.image_writer import safe_stop_image_writer
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.utils import get_features_from_robot
from lerobot.common.policies.pretrained import PreTrainedPolicy
from lerobot.common.robot_devices.robots.utils import Robot
from lerobot.common.robot_devices.utils import busy_wait
from lerobot.common.utils.utils import get_safe_torch_device, has_method

# Import extra sensor function for observation integration
from lerobot.scripts.utils import get_latest_extra_sensor_observation

# Import the radar processing function from the library
import sys
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library')
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/featureMapCreator')
sys.path.append('/home/intern2/MSRA_robotic_wireless/library')
sys.path.append('/home/intern2/MSRA_robotic_wireless/featureMapCreator')
sys.path.append('/home/${PC_USER}/MSRA_robotic_wireless/library')
sys.path.append('/home/${PC_USER}/MSRA_robotic_wireless/featureMapCreator')
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library')
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/featureMapCreator')
from mmWaveRadar.realtime_2D_plot import get_2D_feature_map
from synthesize_feature_map_from_radar import az_el_beammap, get_ant_space_map, calculate_range_fft, get_2D_feature_map_amp, image_to_world, pixel_angles_and_range, synthesize_radar_feature_map_fast, overlay_radar_amplitude_on_frame, from_mask_to_angle, rotate_and_crop_image
from synthesize_feature_map_for_depth import overlay_depth_to_rgb, overlay_depth_or_thermal
from ifxradarsdk.fmcw import DeviceFmcw
from ifxradarsdk.fmcw.types import FmcwSimpleSequenceConfig, FmcwSequenceChirp
from mmWaveRadar.get_radar_profiles import get_range_angle_map

from lerobot.common.datasets.extra_sensor_utils import process_radar_arm_data
from PIL import Image
import cv2
import os


global need_masks
need_masks = False
global track_masks
track_masks = np.zeros((508, 1017), dtype=bool)  # Initialize with empty array


def log_control_info(robot: Robot, dt_s, episode_index=None, frame_index=None, fps=None):
    log_items = []
    if episode_index is not None:
        log_items.append(f"ep:{episode_index}")
    if frame_index is not None:
        log_items.append(f"frame:{frame_index}")

    def log_dt(shortname, dt_val_s):
        nonlocal log_items, fps
        info_str = f"{shortname}:{dt_val_s * 1000:5.2f} ({1 / dt_val_s:3.1f}hz)"
        if fps is not None:
            actual_fps = 1 / dt_val_s
            if actual_fps < fps - 1:
                info_str = colored(info_str, "yellow")
        log_items.append(info_str)

    # total step time displayed in milliseconds and its frequency
    log_dt("dt", dt_s)

    # TODO(aliberts): move robot-specific logs logic in robot.print_logs()
    if not robot.robot_type.startswith("stretch"):
        for name in robot.leader_arms:
            key = f"read_leader_{name}_pos_dt_s"
            if key in robot.logs:
                log_dt("dtRlead", robot.logs[key])

        for name in robot.follower_arms:
            key = f"write_follower_{name}_goal_pos_dt_s"
            if key in robot.logs:
                log_dt("dtWfoll", robot.logs[key])

            key = f"read_follower_{name}_pos_dt_s"
            if key in robot.logs:
                log_dt("dtRfoll", robot.logs[key])

        for name in robot.cameras:
            key = f"read_camera_{name}_dt_s"
            if key in robot.logs:
                log_dt(f"dtR{name}", robot.logs[key])

    info_str = " ".join(log_items)
    logging.info(info_str)


@cache
def is_headless():
    """Detects if python is running without a monitor."""
    try:
        import pynput  # noqa

        return False
    except Exception:
        print(
            "Error trying to import pynput. Switching to headless mode. "
            "As a result, the video stream from the cameras won't be shown, "
            "and you won't be able to change the control flow with keyboards. "
            "For more info, see traceback below.\n"
        )
        traceback.print_exc()
        print()
        return True


def predict_action(observation, policy, device, use_amp):
    observation = copy(observation)
    # try:
    #     observation['observation.images.audio'] = observation['observation.images.top'].clone()
    # except Exception as e:
    #     print(f"Error copying audio image: {e}")
    for key, value in observation.items():
        if isinstance(value, np.ndarray):
            print(f"key {key} is numpy array, shape {value.shape}, dtype {value.dtype}, min {np.min(value)}, max {np.max(value)}")
        else:
            print(f"key {key} is {type(value)}")
    
    with (
        torch.inference_mode(),
        torch.autocast(device_type=device.type) if device.type == "cuda" and use_amp else nullcontext(),
    ):
        # Convert to pytorch format: channel first and float32 in [0,1] with batch dimension
        for name in observation:
            # Skip all observations that are not tensors (e.g. text)
            if not isinstance(observation[name], torch.Tensor):
                continue

            if "image" in name:
                observation[name] = observation[name].type(torch.float32) / 255
                observation[name] = observation[name].permute(2, 0, 1).contiguous()
            observation[name] = observation[name].unsqueeze(0)
            observation[name] = observation[name].to(device)
            print(f"key {name} after processing is tensor, shape {observation[name].shape}, dtype {observation[name].dtype}, min {torch.min(observation[name])}, max {torch.max(observation[name])}")

        # Compute the next action with the policy
        # based on the current observation
        action = policy.select_action(observation)
        print(f"Action predicted: shape {action.shape}, dtype {action.dtype}, min {torch.min(action)}, max {torch.max(action)}")
        # Remove batch dimension
        action = action.squeeze(0)

        # Move to cpu, if not already the case
        action = action.to("cpu")

    return action


def init_keyboard_listener():
    # Allow to exit early while recording an episode or resetting the environment,
    # by tapping the right arrow key '->'. This might require a sudo permission
    # to allow your terminal to monitor keyboard events.
    events = {}
    events["exit_early"] = False
    events["rerecord_episode"] = False
    events["stop_recording"] = False

    if is_headless():
        logging.warning(
            "Headless environment detected. On-screen cameras display and keyboard inputs will not be available."
        )
        listener = None
        return listener, events

    # Only import pynput if not in a headless environment
    from pynput import keyboard

    def on_press(key):
        try:
            if key == keyboard.Key.right:
                print("Right arrow key pressed. Exiting loop...")
                events["exit_early"] = True
            elif key == keyboard.Key.left:
                print("Left arrow key pressed. Exiting loop and rerecord the last episode...")
                events["rerecord_episode"] = True
                events["exit_early"] = True
            elif key == keyboard.Key.esc:
                print("Escape key pressed. Stopping data recording...")
                events["stop_recording"] = True
                events["exit_early"] = True
        except Exception as e:
            print(f"Error handling key press: {e}")

    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    return listener, events


def warmup_record(
    robot,
    events,
    enable_teleoperation,
    warmup_time_s,
    display_data,
    fps,
):
    control_loop(
        robot=robot,
        control_time_s=warmup_time_s,
        display_data=display_data,
        events=events,
        fps=fps,
        teleoperate=enable_teleoperation,
    )


def record_episode(
    robot,
    dataset,
    events,
    episode_time_s,
    display_data,
    policy,
    fps,
    single_task,
    flag_extra_sensors=False,
    extra_sensor_type=None,
    mask_generator=None,
    crop=False,
):
    control_loop(
        robot=robot,
        control_time_s=episode_time_s,
        display_data=display_data,
        dataset=dataset,
        events=events,
        policy=policy,
        fps=fps,
        teleoperate=policy is None,
        single_task=single_task,
        flag_extra_sensors=flag_extra_sensors,
        extra_sensor_type=extra_sensor_type,
        mask_generator=mask_generator,
        crop=crop,
    )

def obtain_extra_sensor_observations(
    observation=None,
    teleoperate=False,
    crop=False,
):
    extra_sensor_obs = get_latest_extra_sensor_observation()
    # print('extra sensor observations', extra_sensor_obs)
    if extra_sensor_obs is not None:
        # Add each sensor's data directly to the observation dictionary
        # Using keys like "observation.images.{sensor_type}" for image sensors
        # and "pressure" for pressure sensor (which has different saving location)
        for sensor_key, sensor_path in extra_sensor_obs.items():
            observation[sensor_key] = sensor_path
        # print(f"Added extra sensor data for {len(extra_sensor_obs)} sensors: {list(extra_sensor_obs.keys())}")
    else:
        print("No extra sensor data available")
    
    if teleoperate:
        observation_extra_sensor = None
    else:
        observation_extra_sensor = copy.deepcopy(observation)
        if extra_sensor_obs is not None:
            # TODO: add overlay for thermal, depth, and acoustic
            top_img_path = observation['observation.images.top']
            print('top_img_path', top_img_path)
            top_image = Image.open(top_img_path)
            top_image = rotate_and_crop_image(top_image, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55)
            top_image = np.array(top_image.convert("RGB"))
            for sensor_key, sensor_path in extra_sensor_obs.items():
                if sensor_key == 'pressure' and sensor_path.endswith('.npy'):
                    # Load pressure, extract [2:4], assign to 'observation.pressure'
                    for _ in range(5):
                        try:
                            pressure_data = np.load(sensor_path)
                            break
                        except Exception:
                            time.sleep(0.05)
                    else:
                        raise IOError(f"Couldn't load npy file {sensor_path} after 5 attempts")
                    pressure_tensor = torch.from_numpy(pressure_data[1:3])
                    observation_extra_sensor['observation.pressure'] = pressure_tensor
                elif sensor_key == 'observation.images.radar' and sensor_path.endswith('.npy'):
                    for _ in range(5):
                        try:
                            data = np.load(sensor_path)
                            break
                        except Exception:
                            time.sleep(0.05)
                    else:
                        raise IOError(f"Couldn't load npy file {sensor_path} after 5 attempts")
                    # 1. load reference raw data
                    episode_number = int((sensor_path.split('/')[-2])[-5:])  # Extract episode number from the path
                    ref_raw_path = os.path.join(sensor_path.split('images')[0], 'radar_ref_episode_' + str(episode_number) + '.npy')
                    ref_raw_data = np.load(ref_raw_path)
                    print(f"Reference raw data loaded from {ref_raw_path}, shape: {ref_raw_data.shape}, dtype: {ref_raw_data.dtype}")
                    radar_data = (radar_data - ref_raw_data)
                    if 'observation.masks' in observation and observation['observation.masks'] is not None:
                        print('use the masks to synthesize the feature map')
                        radar_feature_map = get_2D_feature_map_amp(calculate_range_fft(radar_data), range_bins=np.arange(18, 23, 1))
                        radar_feature_map = np.clip(radar_feature_map, 15e3, 2e9)
                        feat_map, az, el = synthesize_radar_feature_map_fast(track_masks, radar_feature_map, min_value=0, cmap_name='viridis')
                        
                        radar_overlay = overlay_radar_amplitude_on_frame(top_image, feat_map, track_masks)
                        img_processed = radar_overlay
                    else:
                        # Process radar data to 2D feature map using library function
                        img = get_2D_feature_map(data, range_bins=np.arange(0, 10), auto_scale=True, log_scale=False)
                        # Scale image 4x larger
                        scale = 4
                        img_large = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                        # Flip image (as in original code)
                        img_processed = cv2.flip(img_large, 0)
                    tensor = torch.from_numpy(img_processed)
                    observation_extra_sensor['observation.images.radar'] = tensor
                elif sensor_key == 'observation.images.radar_arm' and sensor_path.endswith('.npy'):
                    for _ in range(5):
                        try:
                            data = np.load(sensor_path)
                            break
                        except Exception:
                            time.sleep(0.05)
                    else:
                        raise IOError(f"Couldn't load npy file {sensor_path} after 5 attempts")
                    ref_raw_infineon = np.load('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library/mmWaveRadar/ref_raw_infineon.npy')
                    config = FmcwSimpleSequenceConfig(
                        frame_repetition_time_s = 1.0 / 30,
                        chirp_repetition_time_s= 500e-6,
                        num_chirps            = 4,
                        tdm_mimo              = True,
                        chirp = FmcwSequenceChirp(
                            start_frequency_Hz = 58e9,
                            end_frequency_Hz   = 63e9,
                            sample_rate_Hz     = 1e6,
                            num_samples        = 64,
                            rx_mask            = 0b1111,  # 4 RX
                            tx_mask            = 0b11,    # 2 TX
                            tx_power_level     = 10,
                            lp_cutoff_Hz       = int(500e3),
                            hp_cutoff_Hz       = int(5e3),
                            if_gain_dB         = 33,
                        ),
                    )
                    frame = np.array(data) - ref_raw_infineon

                    frame_formatted = np.stack([frame[0,2], frame[0,0], frame[0,1],
                                                frame[1,3]], axis=0)
                    beam_range_energy = get_range_angle_map(frame_formatted, config, 45, 60)
                    fmap = beam_range_energy[0:32, :]

                    clipped = np.clip(fmap, -50, -16)
                    normed = ((clipped - (-50)) / (-16 - (-50)) * 255).astype(np.uint8)
                    colored = cv2.applyColorMap(normed, cv2.COLORMAP_JET)
                    # Scale up the radar image
                    scale = 8  # 8x larger
                    img_large = cv2.resize(colored, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                    img_large = cv2.flip((cv2.flip(img_large, 0)), 1)
                    tensor = torch.from_numpy(img_large)
                    observation_extra_sensor['observation.images.radar_arm'] = tensor
                elif sensor_key == 'observation.images.depth' and sensor_path.endswith('.png'):
                    for _ in range(5):
                        if crop:
                            print('Crop depth image to remove unrelated areas')
                            img = Image.open(sensor_path)
                            img = rotate_and_crop_image(img, angle=0, x0_rel=0.19, x1_rel=1, y0_rel=0.03, y1_rel=0.83)
                            img = img.transpose(Image.FLIP_LEFT_RIGHT)
                            img = img.convert("RGB")
                        else:
                            img = cv2.imread(sensor_path)
                        if img is not None:          # success
                            break
                        time.sleep(0.05)            # wait and retry
                    else:
                        raise IOError(f"Couldn't read {sensor_path} after 5 attempts")
                    tensor = torch.from_numpy(np.array(img))
                    observation_extra_sensor['observation.images.depth'] = tensor
                elif sensor_key == 'observation.images.thermal' and sensor_path.endswith('.png'):
                    for _ in range(5):
                        img = cv2.imread(sensor_path)
                        img = overlay_depth_or_thermal(img, top_image, track_masks, img_type='thermal')
                        if img is not None:          # success
                            break
                        time.sleep(0.05)            # wait and retry
                    else:
                        raise IOError(f"Couldn't read {sensor_path} after 5 attempts")
                    tensor = torch.from_numpy(np.array(img))
                    observation_extra_sensor['observation.images.thermal'] = tensor


    return observation, observation_extra_sensor

@safe_stop_image_writer
def control_loop(
    robot,
    control_time_s=None,
    teleoperate=False,
    display_data=False,
    dataset: LeRobotDataset | None = None,
    events=None,
    policy: PreTrainedPolicy = None,
    fps: int | None = None,
    single_task: str | None = None,
    flag_extra_sensors=False,
    extra_sensor_type=None,
    mask_generator=None,
    crop=False,
):
    # TODO(rcadene): Add option to record logs
    if not robot.is_connected:
        robot.connect()

    if events is None:
        events = {"exit_early": False}

    if control_time_s is None:
        control_time_s = float("inf")

    if teleoperate and policy is not None:
        raise ValueError("When `teleoperate` is True, `policy` should be None.")

    if dataset is not None and single_task is None:
        raise ValueError("You need to provide a task as argument in `single_task`.")

    if dataset is not None and fps is not None and dataset.fps != fps:
        raise ValueError(f"The dataset fps should be equal to requested fps ({dataset['fps']} != {fps}).")

    timestamp = 0
    start_episode_t = time.perf_counter()

    # Controls starts, if policy is given it needs cleaning up
    if policy is not None:
        policy.reset()

    while timestamp < control_time_s:
        start_loop_t = time.perf_counter()

        if teleoperate:
            observation, action = robot.teleop_step(record_data=True)
            # Add extra sensor data to observation if enabled
            if flag_extra_sensors:
                observation, _ = obtain_extra_sensor_observations(observation, teleoperate)
        else:
            observation = robot.capture_observation()
            if mask_generator is not None and "observation.images.top" in observation:
                if need_masks:
                    # Process the top image with the mask generator
                    top_image = observation["observation.images.top"].numpy()
                    # Convert to PIL Image for SAM2 processing
                    pil_image = Image.fromarray(top_image)
                    # Generate masks using the SAM2 mask generator
                    masks = mask_generator.generate(pil_image)
                    image = rotate_and_crop_image(image, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55) # crop to focus on the pad such that the segmentation results make more sense
                    image = np.array(image.convert("RGB"))
                    print(f"Image size after cropping: {image.shape}")
                    masks = mask_generator.generate(image)
                    masks = sorted(masks, key=lambda x: x['bbox'][1], reverse=False) # sorted by y coordinate of bbox
                    # select the effective two masks
                    for mask in masks:
                        if mask['area'] > 20000 and mask['bbox'][1] < 400 and mask['bbox'][1] > 50: # some thresholding to filter out small masks
                            print(f"Mask area: {mask['area']}, bbox: {mask['bbox']}")
                            segments = mask.get("segmentation", None)
                            track_masks = np.logical_or(track_masks, segments)
                    print(f'track_masks shape: {track_masks.shape}')
                    need_masks = False
                else:
                    assert np.sum(track_masks) > 0, "track_masks should be initialized before use"
                observation["observation.masks"] = track_masks

            action = None
            observation["task"] = [single_task]
            observation["robot_type"] = [policy.robot_type] if hasattr(policy, "robot_type") else [""]
            if policy is not None:
                # Add extra sensor data to observation if enabled
                if flag_extra_sensors:
                    observation, observation_extra_sensor = obtain_extra_sensor_observations(observation, teleoperate, crop)
                    # debug: print all keys in observation_extra_sensor
                    print(f"DEBUG: Extra sensor observation keys: {list(observation_extra_sensor.keys())}")
                    # TODO: string in observation (read + converting) -> numpy in observation
                    print('Start predicting action with extra sensor data for one inference time')
                    pred_action = predict_action(
                        observation_extra_sensor, policy, get_safe_torch_device(policy.config.device), policy.config.use_amp
                    )
                    print('Finished predicting action with extra sensor data for one inference time')
                else:
                    # TODO: string in observation (read + converting) -> numpy in observation
                    pred_action = predict_action(
                        observation, policy, get_safe_torch_device(policy.config.device), policy.config.use_amp
                    )
                # Action can eventually be clipped using `max_relative_target`,
                # so action actually sent is saved in the dataset.
                action = robot.send_action(pred_action)
                # Convert action to float32 to match dataset feature dtype
                if isinstance(action, torch.Tensor):
                    action = action.to(torch.float32)
                action = {"action": action}
        


        
        # time_obs_loop = time.perf_counter() - start_loop_t
        time_obs_epi = time.perf_counter() - start_episode_t
        # print(f"delay after getting observation: {time_obs_loop:.4f} s")


        if dataset is not None:
            observation_for_dataset = {k: v for k, v in observation.items() if k not in ["task", "robot_type"]}
            frame = {**observation_for_dataset, **action, "task": single_task, "real_timestamp": time_obs_epi}
            dataset.add_frame(frame)
        
        # print(f"delay after add_frame(): {time.perf_counter() - start_loop_t:.4f} s")

        # TODO(Steven): This should be more general (for RemoteRobot instead of checking the name, but anyways it will change soon)
        if (display_data and not is_headless()) or (display_data and robot.robot_type.startswith("lekiwi")):
            if action is not None:
                for k, v in action.items():
                    for i, vv in enumerate(v):
                        rr.log(f"sent_{k}_{i}", rr.Scalar(vv.numpy()))

            image_keys = [key for key in observation if "image" in key]
            for key in image_keys:
                rr.log(key, rr.Image(observation[key].numpy()), static=True)

        if fps is not None:
            dt_s = time.perf_counter() - start_loop_t
            print(f"Control loop dt: {dt_s * 1000:.2f} ms, ({(1 / fps - dt_s)*1000:.1f} ms busy wait)")
            busy_wait(1 / fps - dt_s) # Busy wait to control FPS??

        dt_s = time.perf_counter() - start_loop_t
        log_control_info(robot, dt_s, fps=fps)

        timestamp = time.perf_counter() - start_episode_t
        if events["exit_early"]:
            events["exit_early"] = False
            break


def reset_environment(robot, events, reset_time_s, fps):
    # TODO(rcadene): refactor warmup_record and reset_environment
    if has_method(robot, "teleop_safety_stop"):
        robot.teleop_safety_stop()

    control_loop(
        robot=robot,
        control_time_s=reset_time_s,
        events=events,
        fps=fps,
        teleoperate=True,
    )


def stop_recording(robot, listener, display_data):
    robot.disconnect()

    if not is_headless() and listener is not None:
        listener.stop()


def sanity_check_dataset_name(repo_id, policy_cfg):
    _, dataset_name = repo_id.split("/")
    # either repo_id doesnt start with "eval_" and there is no policy
    # or repo_id starts with "eval_" and there is a policy

    # Check if dataset_name starts with "eval_" but policy is missing
    if dataset_name.startswith("eval_") and policy_cfg is None:
        raise ValueError(
            f"Your dataset name begins with 'eval_' ({dataset_name}), but no policy is provided ({policy_cfg.type})."
        )

    # Check if dataset_name does not start with "eval_" but policy is provided
    if not dataset_name.startswith("eval_") and policy_cfg is not None:
        raise ValueError(
            f"Your dataset name does not begin with 'eval_' ({dataset_name}), but a policy is provided ({policy_cfg.type})."
        )


def sanity_check_dataset_robot_compatibility(
    dataset: LeRobotDataset, robot: Robot, fps: int, use_videos: bool
) -> None:
    fields = [
        ("robot_type", dataset.meta.robot_type, robot.robot_type),
        ("fps", dataset.fps, fps),
        ("features", dataset.features, get_features_from_robot(robot, use_videos)),
    ]

    mismatches = []
    for field, dataset_value, present_value in fields:
        diff = DeepDiff(dataset_value, present_value, exclude_regex_paths=[r".*\['info'\]$"])
        if diff:
            mismatches.append(f"{field}: expected {present_value}, got {dataset_value}")

    if mismatches:
        raise ValueError(
            "Dataset metadata compatibility check failed with mismatches:\n" + "\n".join(mismatches)
        )
