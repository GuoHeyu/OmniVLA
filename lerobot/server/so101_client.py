import time
import logging
from dataclasses import asdict
from pprint import pformat
import sys
import copy
import signal
import shutil
from PIL import Image

import cv2
import gym
import numpy as np
import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.robot_devices.cameras.opencv import OpenCVCameraConfig
from lerobot.common.robot_devices.robots.utils import make_robot_from_config
from lerobot.common.robot_devices.utils import busy_wait
from lerobot.common.robot_devices.control_configs import ControlPipelineConfig
from lerobot.common.utils.utils import init_logging, log_say
from lerobot.configs import parser
from lerobot.server.grounded_sam2_client import send_frame_npy, end_session, start_session
from lerobot.common.datasets.extra_sensor_utils import enlarge_mask

from utils.server import PolicyClient

# Import extra sensor function for observation integration
from lerobot.scripts.utils import (
    get_latest_extra_sensor_observation,
    extra_sensor_warmup,
    start_extra_sensor_collection,
    cleanup_episode_sensor_resources,
    cleanup_global_sensor_processes
)

# Import the radar processing function from the library
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library')
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/featureMapCreator')
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library')
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/featureMapCreator')
from mmWaveRadar.realtime_2D_plot import get_2D_feature_map, get_range_angle_map_3D
from lerobot.common.datasets.extra_sensor_utils import process_radar_arm_data
from lerobot.scripts.record_mmwave_ref import record_mmwave_ref
from mmWaveRadar.realtime_2D_plot import get_2D_feature_map
from synthesize_feature_map_from_radar import az_el_beammap, get_ant_space_map, calculate_range_fft, get_2D_feature_map_amp, image_to_world, pixel_angles_and_range, synthesize_radar_feature_map_fast, overlay_radar_amplitude_on_frame, from_mask_to_angle, rotate_and_crop_cv2, overlay_acoustic_feature_on_frame
from synthesize_feature_map_for_depth import overlay_depth_to_rgb, overlay_depth_or_thermal
from ifxradarsdk.fmcw import DeviceFmcw
from ifxradarsdk.fmcw.types import FmcwSimpleSequenceConfig, FmcwSequenceChirp
from mmWaveRadar.get_radar_profiles import get_range_angle_map
import os
from concurrent.futures import ProcessPoolExecutor

def save_images(img_dict, folder):
    for name, img in img_dict.items():
        if name == "observation.pressure":
            continue
        if isinstance(img, np.ndarray):
            # create a sub-folder using name:
            os.makedirs(os.path.join(folder, name), exist_ok=True)
            if img.ndim == 2:
                img_to_save = img
            elif img.ndim == 3 and img.shape[2] == 3:
                img_to_save = img
            else:
                print(f"Unsupported image shape for {name}: {img.shape}")
                continue
            # Convert RGB to BGR before saving
            img_bgr = cv2.cvtColor(img_to_save, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(folder, name, f"{int(time.time()*1000)}.png"), img_bgr)
        else:
            print(f"Skipping {name}, not a numpy array")

class SO101Env(gym.Env):
    def __init__(
        self,
        robot,
        root_dir=None,
        synthesize=False,
        crop=False,
        overlay=False, # if overlay, crop and overlay the thermal & depth image
        prompt='red drink.',
        detection_interval=20,
        episode=0,
        mmwave_only_first_frame=False,
    ):
        super().__init__()
        # initialize a processorexcutor for saving images and extra sensor data
        self.save_executor = ProcessPoolExecutor(max_workers=4)
        self.robot = robot
        self.camera_names = list(robot.cameras.keys()) if hasattr(robot, 'cameras') else []
        self.episode = episode
        self.init_pos = None
        self.synthesize = synthesize
        self.crop = crop
        self.root_dir = root_dir
        self.overlay = overlay
        if self.synthesize:
            # self.session_id = start_session(prompt=prompt, detection_interval=detection_interval, device="cuda", host="127.0.0.1", port=8808)
            self.session_id = start_session(prompt=prompt, detection_interval=detection_interval, device="cuda")
        self.track_masks = None
        self.update_mask_interval = 10  # frames # TODO: make it configurable via config
        self.track_mask_index = 0
        self.ref_raw_infineon = np.load('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library/mmWaveRadar/ref_raw_infineon.npy')
        self.ref_radar_data = np.load(os.path.join(self.root_dir, f'radar_ref_episode_{episode}.npy'))
        print(f"Loaded radar reference data from {os.path.join(self.root_dir, f'radar_ref_episode_{episode}.npy')}")
        self.img_folder = os.path.join(self.root_dir, f'images_episode_{episode:03d}')
        # save current calibration file for replication
        os.makedirs(self.img_folder, exist_ok=True)
        shutil.copy('/home/${PC_USER}/Projects/MSRA_robotic_wireless/.cache/calibration/so101/main_follower.json', os.path.join(self.img_folder, 'main_follower.json'))
        self.mmwave_only_first_frame = mmwave_only_first_frame
        self.feat_map = None
        self.radar_max_val = None
        # create a cv2 window to show the top image with radar overlay
        # cv2.namedWindow("Radar debug", cv2.WINDOW_NORMAL)
        # cv2.namedWindow("Radar debug feature map", cv2.WINDOW_NORMAL)

        self.infineon_config = FmcwSimpleSequenceConfig(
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

    def get_observation(self, flag_extra_sensors=False, extra_sensor_type_list=None):
        raw_observation = self.robot.capture_observation()
        
        # Convert tensor to numpy array properly
        state_tensor = raw_observation["observation.state"]
        if hasattr(state_tensor, 'cpu'):
            # If it's a PyTorch tensor, convert to numpy
            state = state_tensor.cpu().numpy()
        else:
            # If it's already a numpy array
            state = np.array(state_tensor)
            
        observation = {'observation.state': state}

        # if self.synthesize and self.track_masks is None:
        #     self.track_masks = np.load('./track_masks_for_test.npy')
        #     print(f'track_masks shape: {self.track_masks.shape}')

        # Handle images
        for camera_name in self.camera_names:
            # Get the image data
            image_data = raw_observation[f"observation.images.{camera_name}"]
            
            # Convert tensor to numpy array if needed
            if hasattr(image_data, 'cpu'):
                # If it's a PyTorch tensor, convert to numpy
                image_np = image_data.cpu().numpy()
            else:
                # If it's already a numpy array
                image_np = np.array(image_data)

            if camera_name == 'top':
                top_image = image_np.copy()
                top_image_bgr = cv2.cvtColor(top_image, cv2.COLOR_RGB2BGR)
                if self.crop:
                    # If crop is enabled, crop the image to focus on the pad
                    image_np = rotate_and_crop_cv2(top_image, angle=0, x0_rel=0.18, x1_rel=0.77, y0_rel=0.07, y1_rel=0.85)
                    top_image_crop = image_np.copy()
                if self.synthesize:
                    self.track_mask_index = (self.track_mask_index + 1) % self.update_mask_interval
                    if self.track_masks is None or self.track_mask_index == 0:
                        seg_start_time = time.perf_counter()
                        top_image_seg = rotate_and_crop_cv2(top_image, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55)
                        # # covert to RGB for SAM2
                        # top_image_seg = cv2.cvtColor(top_image_seg, cv2.COLOR_BGR2RGB)
                        mask_seg = send_frame_npy(self.session_id, top_image_seg)
                        self.track_masks = enlarge_mask(mask_seg)
                        seg_end_time = time.perf_counter()
                        print(f"Segmentation took {seg_end_time - seg_start_time:.2f} seconds")
            # if camera_name == 'front':
            #     # show the arm camera image in a cv2 window
            #     cv2.imshow("Arm camera", image_np[:, :, ::-1])  # Convert RGB to BGR for display
            #     cv2.waitKey(1)

            # Ensure the image is in the right format for OpenCV (H, W, C) and uint8
            if image_np.dtype != np.uint8:
                # Convert to uint8 if needed (assuming values are in 0-1 range)
                if image_np.max() <= 1.0:
                    image_np = (image_np * 255).astype(np.uint8)
                else:
                    image_np = image_np.astype(np.uint8)
            
            observation[f"observation.images.{camera_name}"] = image_np

        # Add extra sensor data if enabled
        if flag_extra_sensors:
            extra_sensor_obs = get_latest_extra_sensor_observation()
            # print('extra sensor observations', extra_sensor_obs)
            if extra_sensor_obs is not None:
                # Add each sensor's data directly to the observation dictionary
                # Using keys like "observation.images.{sensor_type}" for image sensors
                # and "pressure" for pressure sensor (which has different saving location)
                for sensor_key, sensor_path in extra_sensor_obs.items():
                    if sensor_key.split('observation.images.')[-1] not in extra_sensor_type_list:
                        continue  
                    observation[sensor_key] = sensor_path
                # Process sensor data into proper format directly into observation
                for sensor_key, sensor_path in extra_sensor_obs.items():
                    if sensor_key.split('observation.images.')[-1] not in extra_sensor_type_list:
                        continue  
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
                        observation['observation.pressure'] = pressure_tensor.cpu().numpy()
                    elif sensor_key == 'observation.images.radar' and sensor_path.endswith('.npy'):
                        for _ in range(5):
                            try:
                                data = np.load(sensor_path)
                                print(f"Loaded radar data from {sensor_path}, shape: {data.shape}, data min: {data.min()}, max: {data.max()}, mean: {data.mean()}")
                                break
                            except Exception:
                                print(f"Failed to load {sensor_path}, retrying...")
                                time.sleep(0.01)
                        else:
                            raise IOError(f"Couldn't load npy file {sensor_path} after 5 attempts")
                        data = data - self.ref_radar_data
                                                
                        if self.overlay:
                            if self.mmwave_only_first_frame:
                                if self.feat_map is None:
                                    radar_feature_map = get_2D_feature_map_amp(calculate_range_fft(data), range_bins=np.arange(18, 23, 1))
                                    # radar_feature_map = np.clip(radar_feature_map, 15e3, 2e9)
                                    self.radar_max_val = max(np.max(radar_feature_map)*0.8, 1e8)
                                    self.feat_map = synthesize_radar_feature_map_fast(self.track_masks, radar_feature_map, min_value=0)
                                img_processed = overlay_radar_amplitude_on_frame(cv2.cvtColor(top_image_crop, cv2.COLOR_RGB2BGR), self.feat_map, self.track_masks, max_val=self.radar_max_val)
                            else:
                                radar_feature_map = get_2D_feature_map_amp(calculate_range_fft(data), range_bins=np.arange(18, 23, 1))
                                print("Radar min/max:", np.max(radar_feature_map), np.min(radar_feature_map), np.mean(radar_feature_map))
                                

                                radar_feature_map = np.clip(radar_feature_map, 15e3, 2e9)


                                # convert it to 0-255 and save it as a image with cv2
                                # radar_feature_map_img = (radar_feature_map - np.min(radar_feature_map)) / (np.max(radar_feature_map) - np.min(radar_feature_map)) * 255
                                # radar_feature_map_img = radar_feature_map_img.astype(np.uint8)

                                # cv2.imshow("Radar debug feature map", radar_feature_map_img)
                                # cv2.waitKey(1)

                                # initialize all 0s masks
                                # self.track_masks = np.ones((843, 1133), dtype=self.track_masks.dtype)
                                feat_map = synthesize_radar_feature_map_fast(self.track_masks, radar_feature_map, min_value=0)
                                img_processed = overlay_radar_amplitude_on_frame(cv2.cvtColor(top_image_crop, cv2.COLOR_RGB2BGR), feat_map, self.track_masks, max_val=max(np.max(radar_feature_map)*0.8, 1e8))

                                # cv2.imshow("Radar debug", img_processed)
                                # cv2.waitKey(1)

                            print(f"Synthesized Radar feature map shape: {img_processed.shape}")
                            # cv2.imwrite(sensor_path.replace('.npy', '_synthesized.png'), radar_feature_map)
                        else:
                            # Process radar data to 2D feature map using library function
                            img = get_2D_feature_map(
                                data, range_bins=np.arange(18, 23),
                                auto_scale=True, log_scale=False)
                            img_processed = cv2.flip(cv2.resize(img, None, fx=4, fy=4,
                                                interpolation=cv2.INTER_NEAREST), 0)
                            print(f"Raw Radar feature map shape: {img_processed.shape}")
                        img_processed = cv2.cvtColor(img_processed, cv2.COLOR_BGR2RGB)
                        observation['observation.images.radar'] = img_processed
                    elif sensor_key == 'observation.images.radar_arm' and sensor_path.endswith('.npy'):
                        for _ in range(5):
                            try:
                                data = np.load(sensor_path)
                                break
                            except Exception:
                                time.sleep(0.01)
                        else:
                            raise IOError(f"Couldn't load npy file {sensor_path} after 5 attempts")
                        # @ Correct implementation
                        frame = np.array(data) - self.ref_raw_infineon
                        frame_formatted = np.stack([frame[0,2], frame[0,0], frame[0,1],
                                                    frame[1,3]], axis=0)
                        beam_range_energy = get_range_angle_map(frame_formatted, self.infineon_config, 45, 60)
                        fmap = beam_range_energy[0:32, :]
                        # Normalize the feature map
                        clipped = np.clip(fmap, -50, -16)
                        normed = ((clipped - (-50)) / (-16 - (-50)) * 255).astype(np.uint8)
                        colored = cv2.applyColorMap(normed, cv2.COLORMAP_JET)
                        # Scale up the radar image
                        scale = 8  # 8x larger
                        img_large = cv2.resize(colored, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                        img_processed = cv2.flip((cv2.flip(img_large, 0)), 1)
                        # Resize to 224x224 for consistency
                        img_resized = cv2.resize(img_processed, (224, 224))
                        observation['observation.images.radar_arm'] = img_resized
                    elif sensor_key == 'observation.images.depth' and sensor_path.endswith('.png'):
                        for _ in range(5):
                            img = cv2.imread(sensor_path)
                            if img is not None:          # success
                                break
                            time.sleep(0.01)            # wait and retry
                        else:
                            raise IOError(f"Couldn't read {sensor_path} after 5 attempts")
                        if self.crop:
                            # If crop is enabled, crop the image to focus on the pad
                            img = rotate_and_crop_cv2(img, angle=0, x0_rel=0.19, x1_rel=1, y0_rel=0.03, y1_rel=0.83)
                            img = cv2.flip(img, 1) 
                            if self.overlay:
                                img = overlay_depth_or_thermal(img, top_image_bgr, self.track_masks, img_type='depth')
                                # cv2.imwrite(sensor_path.replace('.png', '_overlay.png'), img)
                                print(f"Cropped depth shape: {img.shape}")
                                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        # Resize to 224x224 for consistency
                        observation['observation.images.depth'] = img
                    elif sensor_key == 'observation.images.thermal' and sensor_path.endswith('.png'):
                        for _ in range(5):
                            img = cv2.imread(sensor_path)
                            if img is not None:          # success
                                break
                            time.sleep(0.01)            # wait and retry
                        else:
                            raise IOError(f"Couldn't read {sensor_path} after 5 attempts")
                        if self.overlay:
                            # # change top_image to BGR
                            # top_image = cv2.cvtColor(top_image, cv2.COLOR_RGB2BGR)
                            img = overlay_depth_or_thermal(img, top_image_bgr, self.track_masks, img_type='thermal')
                            # cv2.imwrite(sensor_path.replace('.png', '_overlay.png'), img)
                            # print(f"Saved overlaid thermal image to {sensor_path}")
                            print(f"Overlay thermal shape: {img.shape}")
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        observation['observation.images.thermal'] = img
                    elif sensor_key == 'observation.images.acoustic':
                        # correct way to load and postprocess acoustic image
                        start_time = time.perf_counter() 
                        for _ in range(5):
                            try:
                                acoustic_raw = np.load(sensor_path)
                                break
                            except Exception:
                                time.sleep(0.01)
                        else:
                            raise IOError(f"Couldn't load npy file {sensor_path} after 5 attempts")
                        # Enlarge the acoustic image for better visualization
                        enlarged = cv2.resize(acoustic_raw, (1600, 1600), interpolation=cv2.INTER_CUBIC)
                        flipped = cv2.flip(enlarged, 1)
                        colored = cv2.cvtColor(flipped.astype(np.uint8), cv2.COLOR_GRAY2BGR)
                        colored = cv2.applyColorMap(colored, cv2.COLORMAP_COOL)
                        acoustic_feat = rotate_and_crop_cv2(colored, angle=30,
                                                            x0_rel=0.3, x1_rel=0.62,
                                                            y0_rel=.35, y1_rel=.72)
                        if self.overlay and self.track_masks is not None:
                            img_processed = overlay_acoustic_feature_on_frame(cv2.cvtColor(top_image_crop, cv2.COLOR_RGB2BGR), acoustic_feat, self.track_masks)
                        else:
                            img_processed = acoustic_feat
                        img_processed = cv2.cvtColor(img_processed, cv2.COLOR_BGR2RGB)
                        observation['observation.images.audio'] = img_processed
                        print(f"Acoustic feature shape: {img_processed.shape}")
                        end_time = time.perf_counter()
                        print(f"Acoustic processing time: {1000 * (end_time - start_time):.2f} milliseconds")

                        # # for previous dataset which do not have acoustic features
                        # observation['observation.images.audio'] = observation['observation.images.top']
            else:
                print("No extra sensor data available")

        self.save_executor.submit(save_images, copy.deepcopy(observation), self.img_folder)
        
        for key, item in observation.items():
            if key == 'observation.state' or key == 'observation.pressure' or key == 'observation.images.thermal':
                continue
            if isinstance(item, np.ndarray) and item.ndim == 3:
                # Resize image to 224x224
                item = cv2.resize(item, (224, 224))
                observation[key] = item
        return observation
    
    def reset(self, flag_extra_sensors=False, extra_sensor_type_list=None):
        if not self.robot.is_connected:
            self.robot.connect()
            
        if self.init_pos is None:
            init_observation = self.get_observation(flag_extra_sensors, extra_sensor_type_list)
            self.init_pos = init_observation['observation.state']
        else:
            self.robot.send_action(self.init_pos)
            init_observation = self.get_observation(flag_extra_sensors, extra_sensor_type_list)
        return init_observation
    
    def step(self, action, flag_extra_sensors=False, extra_sensor_type_list=None):
        self.robot.send_action(action)

    def close(self):
        # Wait for all image saving tasks to complete and shutdown executor
        if hasattr(self, 'save_executor'):
            print("Waiting for image saving tasks to complete...")
            self.save_executor.shutdown(wait=True)
            print("Image saving tasks completed.")
        
        if hasattr(self, 'session_id'):
            end_session(self.session_id)
        self.robot.disconnect()


@parser.wrap()
def control_robot(cfg: ControlPipelineConfig):
    init_logging()
    logging.info(pformat(asdict(cfg)))

    # Ensure robot type is set to so101
    robot = make_robot_from_config(cfg.robot)
    
    # Set image writer parameters same as record function
    cfg.control.num_image_writer_processes = 12
    cfg.control.num_image_writer_threads_per_camera = 8
    
    # Create a dataset for sensor initialization (following record function pattern exactly)
    temp_dataset = LeRobotDataset.create(
        cfg.control.repo_id,  # Use same repo_id from config
        fps=cfg.control.fps,
        root=cfg.control.root,  # Use same root from config
        robot=robot,
        use_videos=cfg.control.video,  # Use same video setting from config
        image_writer_processes=cfg.control.num_image_writer_processes,
        image_writer_threads=cfg.control.num_image_writer_threads_per_camera * len(robot.cameras),
    )
    
    folder_name = temp_dataset.root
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
    
    # Move images folder to episode-specific name
    if current_episode > 0:
        try:
            images_src = os.path.join(str(folder_name), "images")
            images_dst = os.path.join(str(folder_name), f"images_episode_{(current_episode-1):03d}")
            if os.path.exists(images_src):
                print(f"Moving images folder from {images_src} to {images_dst}...")
                shutil.move(images_src, images_dst)
                print(f"Successfully moved images folder to {images_dst}")
            else:
                print(f"Images folder {images_src} does not exist, skipping move operation")
        except Exception as e:
            print(f"Error moving images folder: {e}")
            logging.error(f"Error moving images folder: {e}")
    
    # Variables for cleanup
    env = None
    flag_extra_sensors = False
    
    # Signal handler for graceful shutdown
    def signal_handler(signum, frame):
        print("\nReceived Ctrl+C signal. Starting graceful shutdown...")
        raise KeyboardInterrupt()
    
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        need_mmwave_ref = True
        if need_mmwave_ref:
            print("Starting mmWave radar reference recording...")
            ref_radar_path = record_mmwave_ref(str(temp_dataset.root), current_episode, ref_wnd_size=100)
            print("mmWave radar reference recording completed. Saved to ", str(temp_dataset.root))
            logging.info("============ mmWave radar reference recording completed ============")
            logging.info("======================= put the drink now ==========================")
            log_say("cheers", play_sounds=True)

        re_thermal = cfg.control.re_thermal
        # Initialize the SO101 environment with the configured robot
        env = SO101Env(robot=robot, root_dir=str(temp_dataset.root), synthesize=cfg.control.synthesize, crop=cfg.control.crop, overlay=cfg.control.overlay, prompt=cfg.control.prompt, detection_interval=cfg.control.detection_interval, episode=current_episode, mmwave_only_first_frame=True)

        extra_sensor_type_list=[
            # "pressure",
            # "thermal", 
            # "depth", 
            "radar", 
            # "radar_arm" ,
            # "acoustic"
        ]
        flag_extra_sensors=True
        prompt = cfg.control.prompt

        # Extra sensor warmup - creates global processes for reuse (following record function pattern)
        if flag_extra_sensors:
            try:
                extra_sensor_warmup(cfg.control.warmup_time_s, str(temp_dataset.root), extra_sensor_type_list, recalibrate_thermal=re_thermal, ref_radar_path=ref_radar_path)
                print("Extra sensor warmup completed successfully - global processes ready for reuse")
            except Exception as e:
                print(f"Extra sensor warmup failed: {e}")
                # Continue without extra sensors rather than failing entirely
                flag_extra_sensors = False
                print("Continuing without extra sensor collection")

        # Use context manager for proper cleanup
        with PolicyClient(server_host='10.168.231.76', server_port=12346) as client:
        # with PolicyClient(server_host='127.0.0.1', server_port=12346) as client:
            # Get model path from server
            model_path = client.get_model_path()
            print(f"Connected to server using model: {model_path}")
            
            # create a log entry for the model being used saved in the dataset folder, if not already exists
            model_log_path = os.path.join(str(temp_dataset.root), 'model_used.txt')
            if not os.path.exists(model_log_path):
                with open(model_log_path, 'w') as f:
                    f.write(f"Model used: {model_path}\n")
                    f.write(f"Episode number: {current_episode}\n")
            else:
                with open(model_log_path, 'r') as f:
                    existing_content = f.read()
                if f"Episode number: {current_episode}\n" not in existing_content:
                    with open(model_log_path, 'a') as f:
                        f.write(f"Model used: {model_path}\n")
                        f.write(f"Episode number: {current_episode}\n")


            
            # Start extra sensor data collection (following record function pattern)
            if flag_extra_sensors:
                try:
                    start_extra_sensor_collection(cfg.control.episode_time_s, 0, str(temp_dataset.root), extra_sensor_type_list, fps=cfg.control.fps, recalibrate_thermal=re_thermal)
                    print("Extra sensor collection setup completed")
                except RuntimeError as e:
                    print(f"Extra sensor collection failed: {e}")
                    print("Continuing without extra sensors")
                    flag_extra_sensors = False
                except Exception as e:
                    print(f"Unexpected error in extra sensor collection: {e}")
                    print("Continuing without extra sensors")
                    flag_extra_sensors = False
            
            o = env.reset(flag_extra_sensors=flag_extra_sensors, extra_sensor_type_list=extra_sensor_type_list)
            # Manually add task and robot_type to the observation
            o['task'] = prompt
            o['robot_type'] = [""]
            busy_wait(1)
            
            timestamp = 0
            start_episode_t = time.perf_counter()
            fps = cfg.control.fps
            action_idx = 0
            while timestamp < cfg.control.episode_time_s:
                start_loop_t = time.perf_counter()

                o = env.get_observation(flag_extra_sensors=flag_extra_sensors,
                                        extra_sensor_type_list=extra_sensor_type_list)
                
                
                # Manually add task and robot_type to the observation
                o['task'] = prompt
                o['robot_type'] = [""]

                action = client.get_action(o)

                # Create act as a (6) torch tensor
                act = torch.tensor(action, dtype=torch.float32)  # shape: (6,)
                print(f"The action is {act}")
                    
                env.step(act, flag_extra_sensors=flag_extra_sensors, extra_sensor_type_list=extra_sensor_type_list)

                if fps is not None:
                    dt_s = time.perf_counter() - start_loop_t
                    actual_fps = 1 / dt_s if dt_s > 0 else 0
                    print(f"Loop time: {dt_s*1000:.2f}ms, Actual FPS: {actual_fps:.1f}, Target FPS: {fps}")
                    print("=" * 80)
                    busy_wait(1 / fps - dt_s)

                timestamp = time.perf_counter() - start_episode_t
    
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received. Starting graceful shutdown...")
    
    except Exception as e:
        print(f"Unexpected error occurred: {e}")
        logging.error(f"Unexpected error: {e}")
    
    finally:
        # Clean up sensor resources (following record function pattern)
        if flag_extra_sensors:
            try:
                cleanup_episode_sensor_resources()
                print("Episode sensor resources cleaned up")
            except Exception as e:
                print(f"Error cleaning up episode sensor resources: {e}")
            
            try:
                cleanup_global_sensor_processes()
                print("Global sensor processes cleaned up successfully")
            except Exception as e:
                print(f"Error cleaning up global sensor processes: {e}")
        
        # Properly close environment and wait for image saving to complete
        if env is not None:
            env.close()
        
        print("Graceful shutdown completed.")


if __name__ == "__main__":
    control_robot()

