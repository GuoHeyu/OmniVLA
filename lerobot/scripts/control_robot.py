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
"""
Utilities to control a robot.

Useful to record a dataset, replay a recorded episode, run the policy on your robot
and record an evaluation dataset, and to recalibrate your robot if needed.

Examples of usage:

- Recalibrate your robot:
```bash
python lerobot/scripts/control_robot.py \
    --robot.type=so100 \
    --control.type=calibrate
```

- Reset both leader and follower arms to rest position:
```bash
python lerobot/scripts/control_robot.py \
    --robot.type=so100 \
    --control.type=reset_position
```

- Reset specific arms to zero position:
```bash
python lerobot/scripts/control_robot.py \
    --robot.type=so100 \
    --control.type=reset_position \
    --control.arms='["main_follower", "main_leader"]' \
    --control.position_type=zero
```

- Unlimited teleoperation at highest frequency (~200 Hz is expected), to exit with CTRL+C:
```bash
python lerobot/scripts/control_robot.py \
    --robot.type=so100 \
    --robot.cameras='{}' \
    --control.type=teleoperate

# Add the cameras from the robot definition to visualize them:
python lerobot/scripts/control_robot.py \
    --robot.type=so100 \
    --control.type=teleoperate
```

- Unlimited teleoperation at a limited frequency of 30 Hz, to simulate data recording frequency:
```bash
python lerobot/scripts/control_robot.py \
    --robot.type=so100 \
    --control.type=teleoperate \
    --control.fps=30
```

- Record one episode in order to test replay:
```bash
python lerobot/scripts/control_robot.py \
    --robot.type=so100 \
    --control.type=record \
    --control.fps=30 \
    --control.single_task="Grasp a lego block and put it in the bin." \
    --control.repo_id=$USER/koch_test \
    --control.num_episodes=1 \
    --control.push_to_hub=True
```

- Visualize dataset:
```bash
python lerobot/scripts/visualize_dataset.py \
    --repo-id $USER/koch_test \
    --episode-index 0
```

- Replay this test episode:
```bash
python lerobot/scripts/control_robot.py replay \
    --robot.type=so100 \
    --control.type=replay \
    --control.fps=30 \
    --control.repo_id=$USER/koch_test \
    --control.episode=0
```

- Record a full dataset in order to train a policy, with 2 seconds of warmup,
30 seconds of recording for each episode, and 10 seconds to reset the environment in between episodes:
```bash
python lerobot/scripts/control_robot.py record \
    --robot.type=so100 \
    --control.type=record \
    --control.fps 30 \
    --control.repo_id=$USER/koch_pick_place_lego \
    --control.num_episodes=50 \
    --control.warmup_time_s=2 \
    --control.episode_time_s=30 \
    --control.reset_time_s=10
```

- For remote controlled robots like LeKiwi, run this script on the robot edge device (e.g. RaspBerryPi):
```bash
python lerobot/scripts/control_robot.py \
  --robot.type=lekiwi \
  --control.type=remote_robot
```

**NOTE**: You can use your keyboard to control data recording flow.
- Tap right arrow key '->' to early exit while recording an episode and go to resseting the environment.
- Tap right arrow key '->' to early exit while resetting the environment and got to recording the next episode.
- Tap left arrow key '<-' to early exit and re-record the current episode.
- Tap escape key 'esc' to stop the data recording.
This might require a sudo permission to allow your terminal to monitor keyboard events.

**NOTE**: You can resume/continue data recording by running the same data recording command and adding `--control.resume=true`.

**NOTE**: Extra sensor data collection can be controlled by the `extra_sensor_type` parameter.
Available sensor types: ['pressure', 'thermal', 'video', 'depth', 'radar', 'radar_arm']
- Pass `None` (default) to collect all sensors
- Pass a list of sensor names to collect only specific sensors, e.g., `['pressure', 'thermal']`
Example usage:
```python
record(robot, cfg, flag_extra_sensors=True, extra_sensor_type=['pressure', 'thermal'])  # Only pressure & thermal
record(robot, cfg, flag_extra_sensors=True, extra_sensor_type=['video', 'depth'])       # Only video & depth
record(robot, cfg, flag_extra_sensors=True, extra_sensor_type=None)                     # All sensors
```

- Train on this dataset with the ACT policy:
```bash
python lerobot/scripts/train.py \
  --dataset.repo_id=${HF_USER}/koch_pick_place_lego \
  --policy.type=act \
  --output_dir=outputs/train/act_koch_pick_place_lego \
  --job_name=act_koch_pick_place_lego \
  --device=cuda \
  --wandb.enable=true
```

- Run the pretrained policy on the robot:
```bash
python lerobot/scripts/control_robot.py \
    --robot.type=so100 \
    --control.type=record \
    --control.fps=30 \
    --control.single_task="Grasp a lego block and put it in the bin." \
    --control.repo_id=$USER/eval_act_koch_pick_place_lego \
    --control.num_episodes=10 \
    --control.warmup_time_s=2 \
    --control.episode_time_s=30 \
    --control.reset_time_s=10 \
    --control.push_to_hub=true \
    --control.policy.path=outputs/train/act_koch_pick_place_lego/checkpoints/080000/pretrained_model
```
"""

import logging
import os
import time
from dataclasses import asdict
from pprint import pformat
import pickle
import numpy as np
import shutil
from lerobot.scripts.utils import extra_sensor_warmup, start_extra_sensor_collection
from lerobot.scripts.record_mmwave_ref import record_mmwave_ref

import rerun as rr

# from safetensors.torch import load_file, save_file
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.policies.factory import make_policy
from lerobot.common.robot_devices.control_configs import (
    CalibrateControlConfig,
    ControlConfig,
    ControlPipelineConfig,
    RecordControlConfig,
    RemoteRobotConfig,
    ReplayControlConfig,
    ResetPositionControlConfig,
    TeleoperateControlConfig,
)
from lerobot.common.robot_devices.control_utils import (
    control_loop,
    init_keyboard_listener,
    is_headless,
    log_control_info,
    record_episode,
    reset_environment,
    sanity_check_dataset_name,
    sanity_check_dataset_robot_compatibility,
    stop_recording,
    warmup_record,
)
from lerobot.common.robot_devices.robots.utils import Robot, make_robot_from_config
from lerobot.common.robot_devices.utils import busy_wait, safe_disconnect
from lerobot.common.utils.utils import has_method, init_logging, log_say
from lerobot.configs import parser
from lerobot.scripts.utils import (
    record_recovery, 
    record_pickle_move, 
    generate_hf_upload_commands,
    extra_sensor_warmup,
    start_extra_sensor_collection,
    cleanup_global_sensor_processes,
    cleanup_episode_sensor_resources,
    get_episode_details
)
from library.acoustic.test_acoustic_services import kill_processes_on_port_linux

########################################################################################
# Control modes
########################################################################################


@safe_disconnect
def calibrate(robot: Robot, cfg: CalibrateControlConfig):
    # TODO(aliberts): move this code in robots' classes
    if robot.robot_type.startswith("stretch"):
        if not robot.is_connected:
            robot.connect()
        if not robot.is_homed():
            robot.home()
        return

    arms = robot.available_arms if cfg.arms is None else cfg.arms
    unknown_arms = [arm_id for arm_id in arms if arm_id not in robot.available_arms]
    available_arms_str = " ".join(robot.available_arms)
    unknown_arms_str = " ".join(unknown_arms)

    if arms is None or len(arms) == 0:
        raise ValueError(
            "No arm provided. Use `--arms` as argument with one or more available arms.\n"
            f"For instance, to recalibrate all arms add: `--arms {available_arms_str}`"
        )

    if len(unknown_arms) > 0:
        raise ValueError(
            f"Unknown arms provided ('{unknown_arms_str}'). Available arms are `{available_arms_str}`."
        )

    for arm_id in arms:
        arm_calib_path = robot.calibration_dir / f"{arm_id}.json"
        if arm_calib_path.exists():
            print(f"Removing '{arm_calib_path}'")
            arm_calib_path.unlink()
        else:
            print(f"Calibration file not found '{arm_calib_path}'")

    if robot.is_connected:
        robot.disconnect()

    if robot.robot_type.startswith("lekiwi") and "main_follower" in arms:
        print("Calibrating only the lekiwi follower arm 'main_follower'...")
        robot.calibrate_follower()
        return

    if robot.robot_type.startswith("lekiwi") and "main_leader" in arms:
        print("Calibrating only the lekiwi leader arm 'main_leader'...")
        robot.calibrate_leader()
        return

    # Calling `connect` automatically runs calibration
    # when the calibration file is missing
    robot.connect()
    robot.disconnect()
    print("Calibration is done! You can now teleoperate and record datasets!")


@safe_disconnect
def reset_position(robot: Robot, cfg: ResetPositionControlConfig):
    """Reset both leader and follower arms to their initial/calibrated position.
    
    This function moves arms to predefined positions based on their calibration data:
    - "zero": moves to zero position (0 degrees for all joints)
    - "rest": moves to rest position (safe aligned position)
    - "home": moves to home position (same as rest for most robots)
    """
    import json
    import numpy as np
    from pathlib import Path
    # Determine which arms to reset
    arms = robot.available_arms if cfg.arms is None else cfg.arms
    
    # Validate arms
    unknown_arms = [arm_id for arm_id in arms if arm_id not in robot.available_arms]
    available_arms_str = " ".join(robot.available_arms)
    
    if len(unknown_arms) > 0:
        unknown_arms_str = " ".join(unknown_arms)
        raise ValueError(
            f"Unknown arms provided ('{unknown_arms_str}'). Available arms are `{available_arms_str}`."
        )

    if not robot.is_connected:
        robot.connect()

    print(f"Resetting arms {arms} to {cfg.position_type} position...")

    # Load calibration data and move arms to specified position
    for arm_id in arms:
        print(f"Resetting arm '{arm_id}'...")
        try:
            if arm_id == "main_follower":
                target_positions = np.array([0, 195.38086, 180.70312, 69.521484, -9.755859, -0.21961933], dtype=np.float32)
            elif arm_id == "main_leader":
                target_positions = np.array([8.7890625e-02, 1.9555664e+02, 1.8096680e+02, 6.9257812e+01, -1.0019531e+01, -1.8535681e-01], dtype=np.float32)
            else:
                raise ValueError(f"Unsupported arm_id: {arm_id}. Only 'main_follower' and 'main_leader' are supported.")
            print(f"Target positions for {arm_id}: {target_positions}, shape: {target_positions.shape}")
            # Get the appropriate arm (follower or leader)
            if arm_id.endswith("_follower") or arm_id in robot.follower_arms:
                if arm_id in robot.follower_arms:
                    arm_bus = robot.follower_arms[arm_id]
                else:
                    # Handle cases where arm_id might be like "main_follower" but key is "main"
                    arm_key = arm_id.replace("_follower", "")
                    if arm_key in robot.follower_arms:
                        arm_bus = robot.follower_arms[arm_key]
                    else:
                        print(f"Warning: Could not find follower arm '{arm_id}' in robot.follower_arms")
                        continue
            elif arm_id.endswith("_leader") or arm_id in robot.leader_arms:
                if arm_id in robot.leader_arms:
                    arm_bus = robot.leader_arms[arm_id]
                else:
                    # Handle cases where arm_id might be like "main_leader" but key is "main"
                    arm_key = arm_id.replace("_leader", "")
                    if arm_key in robot.leader_arms:
                        arm_bus = robot.leader_arms[arm_key]
                    else:
                        print(f"Warning: Could not find leader arm '{arm_id}' in robot.leader_arms")
                        continue
            else:
                # Try to find the arm in either follower or leader arms
                if arm_id in robot.follower_arms:
                    arm_bus = robot.follower_arms[arm_id]
                elif arm_id in robot.leader_arms:
                    arm_bus = robot.leader_arms[arm_id]
                else:
                    print(f"Warning: Could not find arm '{arm_id}' in robot arms")
                    continue
            
            # Move arm to target position
            print(f"Moving arm '{arm_id}' to {cfg.position_type} position...")
            print(f"Target positions: {target_positions}")
            
            # Read current position before movement
            current_pos_before = arm_bus.read("Present_Position")
            print(f"Current position before movement: {current_pos_before}")
            # Send the goal position
            arm_bus.write("Goal_Position", target_positions)
            del arm_bus
        except Exception as e:
            print(f"Error resetting arm '{arm_id}': {e}")
            continue
    robot.disconnect()
    del robot
    print(f"Position reset complete for arms: {arms}")


@safe_disconnect
def teleoperate(robot: Robot, cfg: TeleoperateControlConfig):
    control_loop(
        robot,
        control_time_s=cfg.teleop_time_s,
        fps=cfg.fps,
        teleoperate=True,
        display_data=cfg.display_data,
    )


@safe_disconnect
def record(
    robot: Robot,
    cfg: RecordControlConfig,
    recorded_episodes_list: list[int] = [0],
    flag_extra_sensors: bool = False,
    extra_sensor_type: list[str] = None,
    need_mmwave_ref: bool = False,
    crop: bool = False,
) -> LeRobotDataset:
    # TODO(rcadene): Add option to record logs
    cfg.num_image_writer_processes = 12
    cfg.num_image_writer_threads_per_camera = 8
    if cfg.resume:
        dataset = LeRobotDataset(
            cfg.repo_id,
            root=cfg.root,
        )
        if len(robot.cameras) > 0:
            dataset.start_image_writer(
                num_processes=cfg.num_image_writer_processes,
                num_threads=cfg.num_image_writer_threads_per_camera * len(robot.cameras),
            )
        sanity_check_dataset_robot_compatibility(dataset, robot, cfg.fps, cfg.video)
    else:
        # Create empty dataset or load existing saved episodes
        sanity_check_dataset_name(cfg.repo_id, cfg.policy)
        dataset = LeRobotDataset.create(
            cfg.repo_id,
            cfg.fps,
            root=cfg.root,
            robot=robot,
            use_videos=cfg.video,
            image_writer_processes=cfg.num_image_writer_processes,
            image_writer_threads=cfg.num_image_writer_threads_per_camera * len(robot.cameras),
        )
    
    print("Dataset Metadata:", dataset.meta)
    # Load pretrained policy
    policy = None if cfg.policy is None else make_policy(cfg.policy, ds_meta=dataset.meta)

    if not robot.is_connected:
        robot.connect()

    listener, events = init_keyboard_listener()

    # Execute a few seconds without recording to:
    # 1. teleoperate the robot to move it in starting position if no policy provided,
    # 2. give times to the robot devices to connect and start synchronizing,
    # 3. place the cameras windows on screen
    enable_teleoperation = policy is None
    # log_say("Warmup record", cfg.play_sounds)
    warmup_record(robot, events, enable_teleoperation, cfg.warmup_time_s, cfg.display_data, cfg.fps)
    
    # Extra sensor warmup - creates global processes for reuse
    if flag_extra_sensors:
        try:
            if need_mmwave_ref:
                print("Starting mmWave radar reference recording...")
                ref_radar_path = record_mmwave_ref(str(dataset.root), recorded_episodes_list[0], ref_wnd_size=10)
                print("mmWave radar reference recording completed.")
                logging.info("============ mmWave radar reference recording completed ============")
                logging.info("======================= put the drink now ==========================")
                # log_say("Cheers", cfg.play_sounds)
            extra_sensor_warmup(cfg.warmup_time_s, str(dataset.root), extra_sensor_type, recalibrate_thermal=cfg.re_thermal, ref_radar_path=ref_radar_path)
            print("Extra sensor warmup completed successfully - global processes ready for reuse")
        except Exception as e:
            print(f"Extra sensor warmup failed: {e}")
            # Continue without extra sensors rather than failing entirely
            flag_extra_sensors = False
            print("Continuing without extra sensor collection")

    if has_method(robot, "teleop_safety_stop"):
        robot.teleop_safety_stop()
    
    # Control the episode index of the buffer to add data to arbitrary number
    episode_idx = 0
    current_episode = recorded_episodes_list[episode_idx]
    
    ## Main Episode Recording Loop -- One episode at a time
    while True:

        if episode_idx >= len(recorded_episodes_list):
            break
        current_episode = recorded_episodes_list[episode_idx]
        dataset.episode_buffer["episode_index"] = current_episode

        if current_episode >= cfg.num_episodes:
            print(f"Reached maximum number of episodes: {cfg.num_episodes}. Stopping recording.")
            break
        
        # # take an 'ENTER' to continue:
        # log_say(f"Press enter to start", cfg.play_sounds)
        # input("Press 'ENTER' to continue...")
        log_say(f"Start!", cfg.play_sounds)
        
        # Start extra sensor data collection for this episode using global processes
        if flag_extra_sensors:
            try:
                start_extra_sensor_collection(cfg.episode_time_s, current_episode, str(dataset.root), extra_sensor_type, fps=cfg.fps)
                print(f"Extra sensor collection setup completed for episode {current_episode}")
            except RuntimeError as e:
                print(f"Extra sensor collection failed for episode {current_episode}: {e}")
                print("Continuing without extra sensors for this episode (no retry)")
            except Exception as e:
                print(f"Unexpected error in extra sensor collection: {e}")
                print("Continuing without extra sensors for this episode")
        
        record_episode(
            robot=robot,
            dataset=dataset,
            events=events,
            episode_time_s=cfg.episode_time_s,
            display_data=cfg.display_data,
            policy=policy,
            fps=cfg.fps,
            single_task=cfg.single_task,
            flag_extra_sensors=flag_extra_sensors,
            extra_sensor_type=extra_sensor_type,
            mask_generator=None,
            crop=crop,
        )

        # daily_object, box_region, position = get_episode_details(current_episode+1)
        # log_say(f"Next Episode {current_episode+1}, Object is {(daily_object)}, Box in region {(box_region)}, Position: {position}", cfg.play_sounds)

        # deploy, location = get_episode_details(current_episode+1, task='ringing phone')
        # log_say(f"Next Episode {current_episode+1}, Deploy is {(deploy)}, Location: {location}", cfg.play_sounds)


        # Execute a few seconds without recording to give time to manually reset the environment
        # Current code logic doesn't allow to teleoperate during this time.
        # TODO(rcadene): add an option to enable teleoperation during reset
        # Skip reset for the last episode to be recorded
        if not events["stop_recording"] and (
            (current_episode < cfg.num_episodes - 1) or events["rerecord_episode"]
        ):
            # log_say("Reset the environment", cfg.play_sounds)
            logging.info("Resetting the environment for the next episode")
            reset_environment(robot, events, cfg.reset_time_s, cfg.fps)

        if events["rerecord_episode"]:
            # log_say("Re-record episode", cfg.play_sounds)
            logging.info("Re-recording the current episode")
            events["rerecord_episode"] = False
            events["exit_early"] = False
            dataset.clear_episode_buffer()
            continue
        
        filepath = dataset.root / f"episode_buffer_{current_episode}.pkl"
        print(filepath)
        with open(filepath, "wb") as f:
            pickle.dump(dataset.episode_buffer, f)
        for key, value in dataset.episode_buffer.items():
            if isinstance(value, str):
                print(f"{key}: {value}")
            elif isinstance(value, list) and all(isinstance(item, str) and (item.endswith(".png") or item.endswith(".npy")) for item in value):
                file_type = "PNGs" if all(item.endswith(".png") for item in value) else "NPYs" if all(item.endswith(".npy") for item in value) else "Mixed files"
                print(f"{key}: list of {file_type}, size = {len(value)}")

        # Clean up episode-specific sensor resources
        if flag_extra_sensors:
            try:
                cleanup_episode_sensor_resources()
                print(f"Episode {current_episode} sensor resources cleaned up")
            except Exception as e:
                print(f"Error cleaning up episode sensor resources: {e}")

        # Check data image writer queue size while waiting...
        print(f"Current image writer queue size: {dataset.image_writer.queue.qsize()}")
        while dataset.image_writer.queue.qsize() > 0:
            time.sleep(1)
        time.sleep(3) # sleep an extra 3 seconds for good saving

        # Collect camera PNG files (main robot cameras only)
        camera_keys = ["observation.images.arm", "observation.images.front", "observation.images.top"]
        png_files = []
        
        for key, data in dataset.episode_buffer.items():
            if key in camera_keys and isinstance(data, list):
                for item in data:
                    if isinstance(item, str) and item.endswith(".png") and os.path.exists(item):
                        with open(item, "rb") as img_f:
                            png_bytes = img_f.read()
                        png_files.append({"path": item, "data": png_bytes, "camera": key})
        
        print(len(png_files), "Camera PNG files found in episode buffer")
        
        # Save camera PNG files to separate pickle file
        png_pickle_path = dataset.root / f"episode_pngs_{current_episode}.pkl"
        with open(png_pickle_path, "wb") as f:
            pickle.dump(png_files, f)
        
        if flag_extra_sensors:
            # Collect extra sensor data (all other sensors including thermal, depth, radar, etc.)
            extra_sensor_files = []
            extra_sensor_keys = []
            
            for key, data in dataset.episode_buffer.items():
                # Include any observation.images keys that are NOT main cameras, plus other extra sensor data
                if (key.startswith("observation.images.") and key not in camera_keys) or \
                key.startswith("extra_sensor_") or \
                key in ["pressure", "thermal", "depth", "radar", "radar_arm", "acoustic"]:
                    print(key, data[0] if isinstance(data, list) else data)
                    
                    extra_sensor_keys.append(key)
                    if isinstance(data, list):
                        for item in data:
                            if isinstance(item, str) and (item.endswith(".png") or item.endswith(".npy")) and os.path.exists(item):
                                with open(item, "rb") as sensor_f:
                                    sensor_bytes = sensor_f.read()
                                extra_sensor_files.append({
                                    "path": item, 
                                    "data": sensor_bytes, 
                                    "sensor_type": key,
                                    "file_type": "png" if item.endswith(".png") else "npy"
                                })
                                
                                # For thermal and depth sensors with PNG files, also check for corresponding NPY files
                                if (key in ["thermal", "depth", "acoustic"] or
                                    (key.startswith("observation.images.") and any(sensor in key for sensor in ["thermal", "depth", "acoustic"]))):
                                    if item.endswith(".png"):
                                        npy_item = item.replace(".png", ".npy")
                                        if os.path.exists(npy_item):
                                            with open(npy_item, "rb") as npy_f:
                                                npy_bytes = npy_f.read()
                                            extra_sensor_files.append({
                                                "path": npy_item,
                                                "data": npy_bytes,
                                                "sensor_type": key,
                                                "file_type": "npy"
                                            })
            
            print(f"{len(extra_sensor_files)} Extra sensor files found for keys: {extra_sensor_keys}")
            
            # Save extra sensor files to separate pickle file
            extra_sensor_pickle_path = dataset.root / f"episode_extra_sensors_{current_episode}.pkl"
            with open(extra_sensor_pickle_path, "wb") as f:
                pickle.dump(extra_sensor_files, f)

        dataset.episode_buffer = dataset.create_episode_buffer()
         
        # dataset.save_episode()

        print(f"Episode {current_episode} recorded")
        
        
        logging.info(f"Resetting robot arms position")
        reset = True
        arms = ['main_follower', 'main_leader'] # first look at if the follower can be reset, if not, skip resetting both arms (use teleoperation & reset_position to move them manually)
        for arm_id in arms:
            if arm_id == "main_follower":
                target_positions = np.array([0, 195.38086, 180.70312, 69.521484, -9.755859, -0.21961933], dtype=np.float32)
            elif arm_id == "main_leader":
                target_positions = np.array([8.7890625e-02, 1.9555664e+02, 1.8096680e+02, 6.9257812e+01, -1.0019531e+01, -1.8535681e-01], dtype=np.float32)
            else:
                raise ValueError(f"Unsupported arm_id: {arm_id}. Only 'main_follower' and 'main_leader' are supported.")
            # Get the appropriate arm (follower or leader)
            if arm_id.endswith("_follower") or arm_id in robot.follower_arms:
                if arm_id in robot.follower_arms:
                    arm_bus = robot.follower_arms[arm_id]
                else:
                    # Handle cases where arm_id might be like "main_follower" but key is "main"
                    arm_key = arm_id.replace("_follower", "")
                    if arm_key in robot.follower_arms:
                        arm_bus = robot.follower_arms[arm_key]
                    else:
                        print(f"Warning: Could not find follower arm '{arm_id}' in robot.follower_arms")
                        continue
            elif arm_id.endswith("_leader") or arm_id in robot.leader_arms:
                if arm_id in robot.leader_arms:
                    arm_bus = robot.leader_arms[arm_id]
                else:
                    # Handle cases where arm_id might be like "main_leader" but key is "main"
                    arm_key = arm_id.replace("_leader", "")
                    if arm_key in robot.leader_arms:
                        arm_bus = robot.leader_arms[arm_key]
                    else:
                        print(f"Warning: Could not find leader arm '{arm_id}' in robot.leader_arms")
                        continue
            else:
                # Try to find the arm in either follower or leader arms
                if arm_id in robot.follower_arms:
                    arm_bus = robot.follower_arms[arm_id]
                elif arm_id in robot.leader_arms:
                    arm_bus = robot.leader_arms[arm_id]
                else:
                    print(f"Warning: Could not find arm '{arm_id}' in robot arms")
                    continue
            
            # Move arm to target position
            current_position = arm_bus.read("Present_Position")
            # calculate the difference between current and target positions
            difference = np.sum(np.abs(target_positions - current_position))
            print(f"Current position for arm '{arm_id}': {current_position}, difference to target: {difference}")
            if difference < 100:
                logging.info(f"Moving arm '{arm_id}' to initial position...")            
                # Send the goal position
                if reset:
                    arm_bus.write("Goal_Position", target_positions)
            else:
                reset = False
                logging.info(f'Skip moving arm to protect motor from damage. Please use teleoperation to move arm "{arm_id}" to initial position manually.')

        print(f"Arms {arms} reset to rest position after episode {current_episode}")
        episode_idx += 1

        if events["stop_recording"]:
            break
        
        # time.sleep(15)
    # log_say("Stop recording", cfg.play_sounds, blocking=True)
    logging.info("Stopping recording")
    stop_recording(robot, listener, cfg.display_data)

    # Clean up global sensor processes when recording is complete
    if flag_extra_sensors:
        try:
            cleanup_global_sensor_processes()
            print("Global sensor processes cleaned up successfully")
            # log_say("Global sensor processes cleaned up", cfg.play_sounds)
            logging.info("Global sensor processes cleaned up successfully")
        except Exception as e:
            print(f"Error cleaning up global sensor processes: {e}")

    if cfg.push_to_hub:
        print("Pushing dataset to Hugging Face Hub...")
        dataset.push_to_hub(tags=cfg.tags, private=cfg.private)

    log_say("Congratulations! We finished ONE EPISODE", cfg.play_sounds)
    logging.info("Exiting record mode")
    return dataset


@safe_disconnect
def replay(
    robot: Robot,
    cfg: ReplayControlConfig,
):
    # TODO(rcadene, aliberts): refactor with control_loop, once `dataset` is an instance of LeRobotDataset
    # TODO(rcadene): Add option to record logs

    dataset = LeRobotDataset(cfg.repo_id, root=cfg.root, episodes=[cfg.episode])
    actions = dataset.hf_dataset.select_columns("action")

    if not robot.is_connected:
        robot.connect()

    log_say("Replaying episode", cfg.play_sounds, blocking=True)
    for idx in range(dataset.num_frames):
        start_episode_t = time.perf_counter()

        action = actions[idx]["action"]
        robot.send_action(action)

        dt_s = time.perf_counter() - start_episode_t
        busy_wait(1 / cfg.fps - dt_s)

        dt_s = time.perf_counter() - start_episode_t
        log_control_info(robot, dt_s, fps=cfg.fps)


def _init_rerun(control_config: ControlConfig, session_name: str = "lerobot_control_loop") -> None:
    """Initializes the Rerun SDK for visualizing the control loop.

    Args:
        control_config: Configuration determining data display and robot type.
        session_name: Rerun session name. Defaults to "lerobot_control_loop".

    Raises:
        ValueError: If viewer IP is missing for non-remote configurations with display enabled.
    """
    if (control_config.display_data and not is_headless()) or (
        control_config.display_data and isinstance(control_config, RemoteRobotConfig)
    ):
        # Configure Rerun flush batch size default to 8KB if not set
        batch_size = os.getenv("RERUN_FLUSH_NUM_BYTES", "8000")
        os.environ["RERUN_FLUSH_NUM_BYTES"] = batch_size

        # Initialize Rerun based on configuration
        rr.init(session_name)
        if isinstance(control_config, RemoteRobotConfig):
            viewer_ip = control_config.viewer_ip
            viewer_port = control_config.viewer_port
            if not viewer_ip or not viewer_port:
                raise ValueError(
                    "Viewer IP & Port are required for remote config. Set via config file/CLI or disable control_config.display_data."
                )
            logging.info(f"Connecting to viewer at {viewer_ip}:{viewer_port}")
            rr.connect_tcp(f"{viewer_ip}:{viewer_port}")
        else:
            # Get memory limit for rerun viewer parameters
            memory_limit = os.getenv("LEROBOT_RERUN_MEMORY_LIMIT", "10%")
            rr.spawn(memory_limit=memory_limit)


@parser.wrap()
def control_robot(cfg: ControlPipelineConfig):
    init_logging()
    logging.info(pformat(asdict(cfg)))

    robot = make_robot_from_config(cfg.robot)

    # # save robot into a pickle file for further use:
    # with open("robot.pkl", "wb") as f:
    #     pickle.dump(robot, f)
    
    # # load robot from pkl
    # with open("robot.pkl", "rb") as f:
    #     robot = pickle.load(f)

    extra_sensor_type_list=[
        "pressure",  # remote
        "thermal",   # remote
        "depth",     # remote
        "radar",     # remote
        "radar_arm",  # local
        "acoustic",   # local
    ]

    if isinstance(cfg.control, CalibrateControlConfig):
        calibrate(robot, cfg.control)
    elif isinstance(cfg.control, ResetPositionControlConfig):
        reset_position(robot, cfg.control)
    elif isinstance(cfg.control, TeleoperateControlConfig):
        _init_rerun(control_config=cfg.control, session_name="lerobot_control_loop_teleop")
        teleoperate(robot, cfg.control)
    elif isinstance(cfg.control, RecordControlConfig):
        _init_rerun(control_config=cfg.control, session_name="lerobot_control_loop_record")
        folder_name = cfg.control.repo_id
        folder_name = '/home/${PC_USER}/.cache/huggingface/lerobot/' + folder_name
        if os.path.exists(folder_name):
            ref_radar_list = [f for f in os.listdir(folder_name) if f.endswith('.npy') and f.startswith('radar_ref')]
            if len(ref_radar_list) == 0:
                current_episode = 0
            else:
                latest_ref_mmwave_file = sorted(
                    ref_radar_list,
                    key=lambda x: os.path.getmtime(os.path.join(folder_name, x))
                )[-1]
                latest_episode = int(latest_ref_mmwave_file.split('_')[-1].split('.')[0])   
                current_episode = latest_episode + 1
        else:
            current_episode = 0
        # current_episode = 0
        print(f"Starting recording from episode {current_episode}")
        if current_episode == cfg.control.num_episodes:
            kill_processes_on_port_linux(5555) # kill service for acoustic
        # daily_object, box_region, position = get_episode_details(current_episode)
        # log_say(f"Episode {current_episode}, Object is {(daily_object)}, Box in region {(box_region)}, Position: {position}", cfg.control.play_sounds)
        # cfg.control.single_task = f"Grasp the {daily_object} up then put it into container."
        
        # deploy, location = get_episode_details(current_episode, task='ringing phone')
        # log_say(f"Episode {current_episode}, Deploy is {(deploy)}, Location: {location}", cfg.control.play_sounds)
        log_say(f"Episode {current_episode}", cfg.control.play_sounds)

        # record(robot, cfg.control, recorded_episodes_list=[current_episode], flag_extra_sensors=True, extra_sensor_type=extra_sensor_type_list, need_mmwave_ref=True)
        
        kill_processes_on_port_linux(5555) # kill service for acoustic
        record_recovery(robot, cfg.control, recorded_episodes_list = [i for i in range(0, current_episode)], flag_extra_sensors=True, extra_sensor_type=extra_sensor_type_list, synthesize=cfg.control.synthesize, crop=cfg.control.crop)
        # record_pickle_move(robot, cfg.control)
        # generate_hf_upload_commands(robot, cfg.control)

    elif isinstance(cfg.control, ReplayControlConfig):
        replay(robot, cfg.control)
    elif isinstance(cfg.control, RemoteRobotConfig):
        from lerobot.common.robot_devices.robots.lekiwi_remote import run_lekiwi

        _init_rerun(control_config=cfg.control, session_name="lerobot_control_loop_remote")
        run_lekiwi(cfg.robot)

    if robot.is_connected:
        # Disconnect manually to avoid a "Core dump" during process
        # termination due to camera threads not properly exiting.
        log_say("Disconnecting robot", cfg.control.play_sounds)
        robot.disconnect()


if __name__ == "__main__":
    control_robot()
