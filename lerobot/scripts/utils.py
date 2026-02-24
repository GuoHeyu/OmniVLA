import os
import pickle
import shutil
import time
import signal
import threading
from queue import Queue, Empty
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import paramiko
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import cv2
# from safetensors.torch import load_file, save_file
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.robot_devices.control_configs import (
    RecordControlConfig,
)
from lerobot.common.robot_devices.robots.utils import Robot
from lerobot.common.robot_devices.utils import safe_disconnect
from lerobot.common.robot_devices.robots.configs import So101RobotConfig

# Import sensor modules from library
from library.mmWaveRadar.Rhino_Radar_TR44_threading import RadarReader
from library.mmWaveRadar.Infineon_Radar_threading import RadarTR24Sampler
# from library.depthCamera_SDK.depth_threading import DepthReader
from library.Camera.rgb_camera_threading import VideoReader
from library.Camera.find_usb_camera import find_video_devices_by_name
from library.client import ThermalReaderClient
from library.pressureSensor.readPressure_SC import PressureReaderClient
from library.acoustic.acoustic_service import AcousticSampler
from library.acoustic.test_acoustic_services import kill_processes_on_port_linux, start_server_process
from library.depthCamera_SDK.depth_SC import DepthClientThread as DepthReader
from library.mmWaveRadar.Rhino_Radar_SC import RadarClientThread
from library.multiSensorCollectorSaver_client import DataSaver, save_raw, save_colormap, save_thermal_frame_hq

# Global variables for sensor infrastructure
_global_sensor_processes = None
_global_sensor_infrastructure = None
_global_observation_queue = None
_global_observation_process = None
_global_data_saver = None
_global_episode_dir = None
_global_collection_metadata = None
_global_save_executor = None  # Global ProcessPoolExecutor for save operations
_global_sensor_counters = defaultdict(int)  # Global counter for sensor frames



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


def get_episode_details(episode_num, task='daily objects'):
    if task == 'daily objects':
        objects = ['screwdriver', 'bandage', 'marker pen', 'phone']
        box_regions = [1, 2, 3, 4, 5]
        positions = ['on the box', 'off the box']

        # Total number of episodes
        total_episodes = len(objects) * len(box_regions) * len(positions) * 5  # 5 repetitions

        if episode_num < 0 or episode_num >= total_episodes:
            print("Invalid episode number. Please provide a number between 0 and", total_episodes - 1)
            return

        # Determine the corresponding object, box region, and position
        episode_index = episode_num
        object_index = episode_index // (len(box_regions) * len(positions) * 5)
        box_region_index = (episode_index // (len(positions) * 5)) % len(box_regions)
        position_index = (episode_index // 5) % len(positions)

        daily_object = objects[object_index]
        box_region = box_regions[box_region_index]
        position = positions[position_index]

        # Print the details
        return daily_object, box_region, position
    elif task == 'ringing phone':
        deploys = ['abc', 'acb', 'bac', 'bca', 'cba', 'cab']
        locations = ['left', 'middle', 'right']
        repeats = 10

        total_episodes = len(deploys) * len(locations) * repeats  # 180

        if episode_num < 0 or episode_num >= total_episodes:
            print("Invalid episode number. Please provide a number between 0 and", total_episodes - 1)
            return

        # Break down episode_num into indices
        deploy_index = episode_num // (len(locations) * repeats)
        location_index = (episode_num // repeats) % len(locations)
        repeat_index = episode_num % repeats

        deploy = deploys[deploy_index]
        location = locations[location_index]
        return deploy, location
    else:
        raise ValueError(f"Unknown task: {task}")


@safe_disconnect
def record_recovery(
    robot: Robot,
    cfg: RecordControlConfig,
    recorded_episodes_list: list[int] = [0],
    flag_extra_sensors: bool = False,
    extra_sensor_type: list[str] = None,
    synthesize: bool = False,
    crop: bool = False,
) -> LeRobotDataset:
    mask_generator = None

    # cfg.num_image_writer_processes = 2
    # cfg.num_image_writer_threads_per_camera = 4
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

    # Execute a few seconds without recording to:
    # 1. teleoperate the robot to move it in starting position if no policy provided,
    # 2. give times to the robot devices to connect and start synchronizing,
    # 3. place the cameras windows on screen

    episode_idx = 0
    recorded_episodes = recorded_episodes_list[episode_idx]

    pickle_files = []
    for filename in os.listdir(dataset.root):
        if filename.endswith(".pkl") and filename.startswith("episode_buffer_"):
            episode_num = int(filename[len("episode_buffer_"):-len(".pkl")])
            if episode_num in recorded_episodes_list:
                pickle_files.append(os.path.join(dataset.root, filename))
    pickle_files.sort(key=lambda x: int(os.path.basename(x)[len("episode_buffer_"):-len(".pkl")]))  # Ensure order
    for pickle_file in pickle_files:
        recorded_episodes = recorded_episodes_list[episode_idx]
        print(f"\n=== Processing Episode {recorded_episodes} ===")
        print(f"Episode buffer file: {pickle_file}")
        
        with open(pickle_file, "rb") as f:
            dataset.episode_buffer = pickle.load(f)
        
        for key, item in dataset.episode_buffer.items():
            if key.startswith("observation.images"):
                dataset.episode_buffer[key] = [i.replace('${PC_USER}/.cache', '${PC_USER}/.cache') for i in item]
                # dataset.episode_buffer[key] = [i.replace('${HF_USER}/cold_drink_example_3/', '${HF_USER}/cold_drink_example_3_new/') for i in item]
                dataset.episode_buffer[key] = [i.replace('${HF_USER}/cold_drink_example_2/', '${HF_USER}/cold_drink_prev_50/').replace('${HF_USER}/cold_drink_example_3/', '${HF_USER}/cold_drink_150/') for i in item]
                print(f"Restored {key} data for episode {recorded_episodes}")
            if "pressure" in key:
                dataset.episode_buffer[key] = [i.replace('${PC_USER}/.cache', '${PC_USER}/.cache') for i in item]
                # dataset.episode_buffer[key] = [i.replace('${HF_USER}/cold_drink_example_3/', '${HF_USER}/cold_drink_example_3_new/') for i in item]
                dataset.episode_buffer[key] = [i.replace('${HF_USER}/cold_drink_example_2/', '${HF_USER}/cold_drink_prev_50/').replace('${HF_USER}/cold_drink_example_3/', '${HF_USER}/cold_drink_150/') for i in item]
                print(f"Restored {key} data for episode {recorded_episodes}")
                print(dataset.episode_buffer[key][0])

        # Restore camera PNG files
        png_pickle_path = pickle_file.replace("episode_buffer_", "episode_pngs_")
        if os.path.exists(png_pickle_path):
            with open(png_pickle_path, "rb") as pf:
                png_files = pickle.load(pf)
                print(len(png_files), "Camera PNG files found in pickle")
            for png_info in png_files:
                png_path = png_info["path"]
                
                # replace '${PC_USER}/.cache' with '${PC_USER}/.cache'
                png_path = png_info["path"].replace('${PC_USER}/.cache', '${PC_USER}/.cache')
                # png_path = png_info["path"].replace('${HF_USER}/cold_drink_example_3/', '${HF_USER}/cold_drink_example_3_new/')
                png_path = png_info["path"].replace('${HF_USER}/cold_drink_example_2/', '${HF_USER}/cold_drink_prev_50/').replace('${HF_USER}/cold_drink_example_3/', '${HF_USER}/cold_drink_150/')

                png_bytes = png_info["data"]
                camera_type = png_info.get("camera", "unknown")
                # Write the PNG bytes back to the original path
                os.makedirs(os.path.dirname(png_path), exist_ok=True)
                with open(png_path, "wb") as out_f:
                    out_f.write(png_bytes)
                # print(f"Restored camera {camera_type} PNG: {png_path}")
        
        # Handle extra sensor files if they exist
        if flag_extra_sensors:
            extra_sensor_pickle_path = pickle_file.replace("episode_buffer_", "episode_extra_sensors_")
            if os.path.exists(extra_sensor_pickle_path):
                with open(extra_sensor_pickle_path, "rb") as esf:
                    extra_sensor_files = pickle.load(esf)
                    print(len(extra_sensor_files), "Extra sensor files found in pickle")
                
                for sensor_info in extra_sensor_files:
                    sensor_path = sensor_info["path"]
                    # replace '${PC_USER}/.cache' with '${PC_USER}/.cache'
                    sensor_path = sensor_info["path"].replace('${PC_USER}/.cache', '${PC_USER}/.cache')
                    # sensor_path = sensor_info["path"].replace('${HF_USER}/cold_drink_example_3/', '${HF_USER}/cold_drink_example_3_new/')
                    sensor_path = sensor_info["path"].replace('${HF_USER}/cold_drink_example_2/', '${HF_USER}/cold_drink_prev_50/').replace('${HF_USER}/cold_drink_example_3/', '${HF_USER}/cold_drink_150/')

                    sensor_bytes = sensor_info["data"]
                    sensor_type = sensor_info.get("sensor_type", "unknown")
                    file_type = sensor_info.get("file_type", "unknown")
                    
                    # Write the sensor bytes back to the original path
                    os.makedirs(os.path.dirname(sensor_path), exist_ok=True)
                    with open(sensor_path, "wb") as out_f:
                        out_f.write(sensor_bytes)
                    
                    # print(f"Restored {sensor_type} {file_type}: {sensor_path}")
                
                print(f"Successfully restored extra sensor data for episode {recorded_episodes}")
            else:
                print(f"No extra sensor pickle file found: {extra_sensor_pickle_path}")
        
                    
        # Debug: Show episode buffer contents
        print("Episode buffer contents:")
        for key, value in dataset.episode_buffer.items():
            if isinstance(value, str):
                print(f"  {key}: (str) '{value}'")
            elif isinstance(value, list):
                if all(isinstance(item, str) and item.endswith(".png") for item in value):
                    if len(value) > 0:
                        print(f"  {key}: list of PNGs, size = {len(value)}, first value = {value[0]}, last value = {value[-1]}")
                    else:
                        print(f"  {key}: list of PNGs, size = 0 (empty list)")
                elif all(isinstance(item, str) and item.endswith(".npy") for item in value):
                    print(f"  {key}: list of NPYs, size = {len(value)}")
                    # Print array size for each NPY file
                    import numpy as np
                    for i, npy_path in enumerate(value[:5]):  # Show first 5 files to avoid too much output
                        try:
                            if os.path.exists(npy_path):
                                arr = np.load(npy_path)
                                print(f"    [{i}] {os.path.basename(npy_path)}: shape={arr.shape}, size={arr.size}, dtype={arr.dtype}")
                            else:
                                print(f"    [{i}] {os.path.basename(npy_path)}: FILE NOT FOUND")
                        except Exception as e:
                            print(f"    [{i}] {os.path.basename(npy_path)}: ERROR loading - {e}")
                    if len(value) > 5:
                        print(f"    ... and {len(value) - 5} more NPY files")
                else:
                    # Check if list contains numpy arrays
                    if len(value) > 0 and hasattr(value[0], 'shape') and hasattr(value[0], 'dtype'):
                        print(f"  {key}: list of numpy arrays, size = {len(value)}")
                        # Show details for first few items
                        for i, item in enumerate(value[:3]):  # Show first 3 items
                            if hasattr(item, 'shape') and hasattr(item, 'dtype'):
                                print(f"    [{i}] shape={item.shape}, dtype={item.dtype}")
                            else:
                                print(f"    [{i}] {type(item).__name__}")
                        if len(value) > 3:
                            print(f"    ... and {len(value) - 3} more items")
                    else:
                        print(f"  {key}: list of mixed types, size = {len(value)}")

        print(f"episode_buffer keys: {list(dataset.episode_buffer.keys())}")
        for key, value in dataset.episode_buffer.items():
            if isinstance(value, list):
                if len(value) > 0:
                    item_type = type(value[0]).__name__
                    print(f"  {key}: (list) length={len(value)}, item_type={item_type}")
                else:
                    print(f"  {key}: (list) length=0, empty list")
            elif hasattr(value, 'shape'):  # numpy arrays, tensors
                print(f"  {key}: ({type(value).__name__}) shape={getattr(value, 'shape', 'no_shape')}, dtype={getattr(value, 'dtype', 'no_dtype')}")
            elif isinstance(value, str):
                print(f"  {key}: (str) '{value[:50]}{'...' if len(value) > 50 else ''}'")
            elif isinstance(value, (int, float, bool)):
                print(f"  {key}: ({type(value).__name__}) {value}")
            else:
                print(f"  {key}: ({type(value).__name__}) {str(value)[:50]}{'...' if len(str(value)) > 50 else ''}")
        print("=== End Updated episode_buffer Contents ===\n")
        
        dataset.save_episode(flag_extra_sensors=flag_extra_sensors, 
                             extra_sensor_type=extra_sensor_type, 
                             synthesize=synthesize, crop=crop, 
                             mask_generator=mask_generator, prompt=cfg.prompt)
        

        print(f"Episode {recorded_episodes} processed")
        episode_idx += 1


    # log_say("Stop recording", cfg.play_sounds, blocking=True)

    if cfg.push_to_hub:
        dataset.push_to_hub(tags=cfg.tags, private=cfg.private)

    # log_say("Exiting", cfg.play_sounds)
    return dataset

@safe_disconnect
def record_pickle_move_all(
    robot: Robot,
    cfg: RecordControlConfig,
):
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
    root_path = dataset.root
    files_in_root = os.listdir(root_path)
    print(f"Root directory: {root_path}")
    print(f"Files in root: {files_in_root}")
    
    # Get parent directory and check all sibling folders
    parent_dir = root_path.parent
    print(f"Parent directory: {parent_dir}")
    
    # Get all directories in parent folder
    sibling_dirs = []
    for item in os.listdir(parent_dir):
        item_path = parent_dir / item
        if os.path.isdir(item_path) and not item.endswith('_pickle'):
            sibling_dirs.append(item_path)
    
    print(f"Found {len(sibling_dirs)} sibling directories to process: {[str(d) for d in sibling_dirs]}")
    
    # Process each sibling directory (including current root)
    for current_dir in sibling_dirs:
        pickle_folder = str(current_dir) + '_pickle'
        
        # Skip if pickle folder already exists
        if os.path.exists(pickle_folder):
            print(f"Skipping {current_dir} - pickle folder already exists: {pickle_folder}")
            continue
            
        # Check if directory has any pickle files to move
        pickle_files_found = []
        if os.path.exists(current_dir):
            for filename in os.listdir(current_dir):
                if filename.endswith(".pkl") and filename.startswith("episode_buffer_"):
                    pickle_files_found.append(filename)
        
        if not pickle_files_found:
            print(f"Skipping {current_dir} - no pickle files found")
            continue
            
        # Create pickle backup folder and move files
        os.makedirs(pickle_folder, exist_ok=True)
        print(f"Created pickle folder: {pickle_folder}")
        
        moved_files = []
        for filename in pickle_files_found:
            # Move pickle file to backup folder
            src_path = os.path.join(current_dir, filename)
            dst_path = os.path.join(pickle_folder, filename)
            shutil.move(src_path, dst_path)
            moved_files.append(filename)
            print(f"Moved {filename} from {current_dir} to {pickle_folder}")
            
            # Also move corresponding PNG pickle file if it exists
            png_pickle_name = filename.replace("episode_buffer_", "episode_pngs_")
            png_src_path = os.path.join(current_dir, png_pickle_name)
            if os.path.exists(png_src_path):
                png_dst_path = os.path.join(pickle_folder, png_pickle_name)
                shutil.move(png_src_path, png_dst_path)
                print(f"Moved {png_pickle_name} from {current_dir} to {pickle_folder}")
        
        print(f"Processed {current_dir}: {len(moved_files)} episode buffer files moved to {pickle_folder}")
    
    print("Finished processing all sibling directories")
    return True 


@safe_disconnect
def record_pickle_move(
    robot: Robot,
    cfg: RecordControlConfig,
):
    sanity_check_dataset_name(cfg.repo_id, cfg.policy)
    # Use cfg.root directly instead of creating dataset
    # cfg.root should be something like: /home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/grasp_3_cam_3_test10
    root_path = Path(cfg.root) if cfg.root else None
    
    # If cfg.root is not set, construct it from repo_id (fallback)
    if not root_path or not root_path.exists():
        from pathlib import Path
        import os
        hf_user, dataset_name = cfg.repo_id.split("/")
        cache_dir = Path(os.path.expanduser("~/.cache/huggingface/lerobot"))
        root_path = cache_dir / hf_user / dataset_name
    
    print(f"Using root path: {root_path}")
    
    if not root_path.exists():
        print(f"Root directory does not exist: {root_path}")
        return False
        
    files_in_root = os.listdir(root_path)
    print(f"Root directory: {root_path}")
    print(f"Files in root: {files_in_root}")
    
    # Process only the root directory
    pickle_folder = str(root_path) + '_pickle'
    
    # Skip if pickle folder already exists
    if os.path.exists(pickle_folder):
        print(f"Skipping - pickle folder already exists: {pickle_folder}")
        return True
    
    # Check if directory has any pickle files to move
    pickle_files_found = []
    for filename in files_in_root:
        if filename.endswith(".pkl") and filename.startswith("episode_buffer_"):
            pickle_files_found.append(filename)
    
    if not pickle_files_found:
        print(f"No pickle files found in root directory")
        return True
    
    # Create pickle backup folder and move files
    os.makedirs(pickle_folder, exist_ok=True)
    print(f"Created pickle folder: {pickle_folder}")
    
    moved_files = []
    for filename in pickle_files_found:
        # Move pickle file to backup folder
        src_path = os.path.join(root_path, filename)
        dst_path = os.path.join(pickle_folder, filename)
        shutil.move(src_path, dst_path)
        moved_files.append(filename)
        print(f"Moved {filename} to {pickle_folder}")
        
        # Also move corresponding PNG pickle file if it exists
        png_pickle_name = filename.replace("episode_buffer_", "episode_pngs_")
        png_src_path = os.path.join(root_path, png_pickle_name)
        if os.path.exists(png_src_path):
            png_dst_path = os.path.join(pickle_folder, png_pickle_name)
            shutil.move(png_src_path, png_dst_path)
            print(f"Moved {png_pickle_name} to {pickle_folder}")
            
        # Also move corresponding extra sensors pickle file if it exists
        extra_sensors_pickle_name = filename.replace("episode_buffer_", "episode_extra_sensors_")
        extra_sensors_src_path = os.path.join(root_path, extra_sensors_pickle_name)
        if os.path.exists(extra_sensors_src_path):
            extra_sensors_dst_path = os.path.join(pickle_folder, extra_sensors_pickle_name)
            shutil.move(extra_sensors_src_path, extra_sensors_dst_path)
            print(f"Moved {extra_sensors_pickle_name} to {pickle_folder}")
    
    print(f"Processed root directory: {len(moved_files)} episode buffer files moved to {pickle_folder}")
    return True 


def generate_hf_upload_commands(
        robot: Robot,
        cfg: RecordControlConfig):
    """Generate Hugging Face upload commands for all dataset folders under HF_USER directory"""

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
    
    # Get the base cache directory
    base_cache_dir = dataset.root.parent  # This should be something like ~/.cache/huggingface/lerobot/
    
    # Extract HF_USER from repo_id (format: HF_USER/dataset_name)
    if '/' in cfg.repo_id:
        hf_user = cfg.repo_id.split('/')[0]
    else:
        print("Error: repo_id should be in format 'HF_USER/dataset_name'")
        return
    
    user_dir = base_cache_dir
    
    if not user_dir.exists():
        print(f"Error: User directory {user_dir} does not exist")
        return
    
    print(f"Scanning directory: {user_dir}")
    print(f"HF User: {hf_user}")
    print("\n" + "="*80)
    print("HUGGING FACE UPLOAD COMMANDS")
    print("="*80)
    
    commands = []
    
    # Get all directories in the user folder
    for item in os.listdir(user_dir):
        item_path = user_dir / item
        
        # Skip if not a directory or if it's a pickle backup folder
        if not os.path.isdir(item_path) or item.endswith('_pickle'):
            continue
            
        # Check if it looks like a dataset (has meta folder or data files)
        meta_dir = item_path / "meta"
        data_dir = item_path / "data"
        
        if meta_dir.exists() or data_dir.exists():
            # Generate the upload command
            repo_name = f"{hf_user}/{item}"
            local_path = str(item_path)
            
            command = f"huggingface-cli upload {repo_name} {local_path} --repo-type dataset"
            commands.append(command)
            
            print(f"# Dataset: {item}")
            print(command)
            print()
    
    print("="*80)
    print(f"Total datasets found: {len(commands)}")
    print("="*80)
    
    # Also create a batch script file
    script_path = user_dir / "upload_all_datasets.sh"
    with open(script_path, 'w') as f:
        f.write("#!/bin/bash\n")
        f.write(f"# Auto-generated upload script for {hf_user} datasets\n")
        f.write("# Generated by LeRobot control_robot.py\n\n")
        
        for i, command in enumerate(commands, 1):
            f.write(f"echo \"Uploading dataset {i}/{len(commands)}...\"\n")
            f.write(f"{command}\n")
            f.write("echo \"Upload completed.\"\n")
            f.write("echo \"\"\n\n")
        
        f.write("echo \"All uploads completed!\"\n")
    
    print(f"\nBatch upload script saved to: {script_path}")
    print("To run all uploads, execute:")
    print(f"chmod +x {script_path} && {script_path}")
    
    return commands

def _setup_sensor_infrastructure(extra_sensor_type: list[str] = None, recalibrate_thermal: bool = True, ref_radar_path=None):
    """Common setup for sensor infrastructure used by both warmup and collection."""
    
    # Check if thermal or pressure sensors are requested
    needs_ssh = False
    if extra_sensor_type is None or any(sensor in extra_sensor_type for sensor in ['thermal', 'pressure', 'radar', 'depth']):
        needs_ssh = True
    
    # SSH connection to Pi for thermal camera server
    HOST = So101RobotConfig.raspberry_pi
    USERNAME = "pi"
    PASSWORD = "wireless"
    ssh = None
    if needs_ssh:
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(HOST, username=USERNAME, password=PASSWORD)
        print(f"Connected to Pi at {HOST} via SSH")

        if recalibrate_thermal:
            prep_cmd = (
                "kill $(lsof -t -i :1830) &\n"
                "kill $(lsof -t -i :8002) & \n"
                "kill -9 $(lsof -t /dev/v4l/by-id/usb-Xinfrared_T2S+_A_003C2-HFNL1044-video-index0) & \n"
                "kill $(lsof -t -i :9012) & \n"
                "kill -9 $(lsof -t /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0) & \n"
                "kill -9 $(lsof -t /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0) & \n"
                "kill $(lsof -t -i :10020) &\n"
                "kill -9 $(lsof -t /dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0) & \n"
            )

            run_cmd = (
                "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/thermalCamera/thermal_server.py --port 8002 > ~/out1.txt & \n"
                "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/depthCamera_SDK/depth_SC.py server --port 1830 > ~/out4.txt & \n"
                "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/pressureSensor/readPressure_SC.py server --host 0.0.0.0 --serial-port /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0 --port 9012 > ~/out2.txt & \n"
                "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/mmWaveRadar/Rhino_Radar_SC.py server --host 0.0.0.0 --serial-port /dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0 --port 10020 > ~/out3.txt & \n"
            )
        else:
            prep_cmd = (
                "kill $(lsof -t -i :1830) &\n"
                "kill $(lsof -t -i :9012) & \n"
                "kill -9 $(lsof -t /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0) & \n"
                "kill -9 $(lsof -t /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0) & \n"
                "kill $(lsof -t -i :10020) &\n"
                "kill -9 $(lsof -t /dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0) & \n"
            )

            run_cmd = (
                "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/depthCamera_SDK/depth_SC.py server --port 1830 > ~/out4.txt & \n"
                "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/pressureSensor/readPressure_SC.py server --host 0.0.0.0 --serial-port /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0 --port 9012 > ~/out2.txt & \n"
                "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/mmWaveRadar/Rhino_Radar_SC.py server --host 0.0.0.0 --serial-port /dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0 --port 10020 > ~/out3.txt & \n"
            )

        print(f"Running remote prep command: {prep_cmd}")
        ssh.exec_command(prep_cmd)
        time.sleep(2)  # Wait for prep command to finish
        print(f"Running remote process command: {run_cmd}")
        ssh.exec_command(run_cmd)
        if recalibrate_thermal:
            kill_processes_on_port_linux(5555) 
            start_server_process('/dev/ttyUSB0', 115200, '127.0.0.1', 5555) # also restart the service for acoustic
            time.sleep(8)  # Give servers time to start
        else:
            time.sleep(3)

    if not needs_ssh and recalibrate_thermal and 'acoustic' in extra_sensor_type:
        kill_processes_on_port_linux(5555) 
        start_server_process('/dev/ttyUSB0', 115200, '127.0.0.1', 5555)
        time.sleep(8)  # Give acoustic server time to start

    # Create multiprocessing queue and stop event
    q = mp.Queue(maxsize=2048*15)
    stop_event = mp.Event()
    
    # Sensor configuration - create all available sensors first
    print(f"using ref radar path: {ref_radar_path}")
    all_sensors_specs = [
        ("acoustic", AcousticSampler, (q, "127.0.0.1", 5555, 10, False, 15)), # data collection saving, only save bytes
        ("pressure", PressureReaderClient, (HOST, 9012, q)),
        ("thermal", ThermalReaderClient, (HOST, 8002, q)),
        ("depth", DepthReader, (HOST, 1830, q, None, False)),
        ("radar", RadarClientThread, (HOST, 10020, q, None, 5, False, 20, 15e3, 5e8, False, False, ref_radar_path)),  # Radar client thread
        ("radar_arm", RadarTR24Sampler, (q, 30, None, "/dev/serial/by-id/usb-Infineon_IFX_CDC-if00", False, 5)),  # Infineon radar sampler
    ]
    
    # Filter sensors based on extra_sensor_type parameter
    if extra_sensor_type is None:
        # If no specific sensors requested, use all sensors (backward compatibility)
        sensors_specs = [(cls, init_args) for _, cls, init_args in all_sensors_specs]
        print("Using all available sensors: pressure, thermal, depth, radar, radar_arm, acoustic")
    else:
        # Only include requested sensors
        sensors_specs = []
        available_sensor_names = [name for name, _, _ in all_sensors_specs]
        
        for sensor_name in extra_sensor_type:
            if sensor_name not in available_sensor_names:
                print(f"Warning: Unknown sensor type '{sensor_name}'. Available sensors: {available_sensor_names}")
                continue
            
            # Find the matching sensor spec
            for name, cls, init_args in all_sensors_specs:
                if name == sensor_name:
                    sensors_specs.append((cls, init_args))
                    break
        
        if not sensors_specs:
            raise ValueError(f"No valid sensors found in {extra_sensor_type}. Available sensors: {available_sensor_names}")
        
        sensor_names = [name for name in extra_sensor_type if name in available_sensor_names]
        print(f"Using selected sensors: {sensor_names}")
    
    return ssh, q, stop_event, sensors_specs


def _start_sensor_processes(sensors_specs, stop_event, worker_func_name):
    """Start sensor processes with the specified worker function."""
    processes = []
    print("Starting the processes")
    
    for cls, init_args in sensors_specs:
        def sensor_worker(reader_class, init_args, stop_event):
            reader = reader_class(*init_args)
            reader.start()
            try:
                while not stop_event.is_set():
                    time.sleep(0.1)
            except Exception as e:
                print(f"[{reader_class.__name__}] Error in {worker_func_name}: {e}")
            finally:
                reader.stop()
                if hasattr(reader, 'join'):
                    reader.join(timeout=2.0)
        
        p = mp.Process(
            target=sensor_worker,
            args=(cls, init_args, stop_event),
            name=f"{cls.__name__}-{worker_func_name}-proc"
        )
        if cls.__name__ == "RadarTR24Sampler":
            time.sleep(3)  # Infineon radar initialization delay
        p.start()
        processes.append(p)
    
    return processes


def _cleanup_sensor_infrastructure(ssh, stop_event, processes):
    """Clean up sensor infrastructure."""
    # Signal all processes to stop
    stop_event.set()
    
    # Terminate sensor processes
    for p in processes:
        if p.is_alive():
            p.terminate()
            p.join(timeout=1.0)
    
    # Close SSH connection
    if ssh is not None:
        try:
            ssh.close()
        except:
            pass


class SensorInfrastructure:
    """Context manager for sensor infrastructure to share between warmup and collection."""
    def __init__(self, extra_sensor_type: list[str] = None):
        self.ssh = None
        self.q = None
        self.stop_event = None
        self.sensors_specs = None
        self.is_initialized = False
        self.extra_sensor_type = extra_sensor_type
    
    def __enter__(self):
        if not self.is_initialized:
            self.ssh, self.q, self.stop_event, self.sensors_specs = _setup_sensor_infrastructure(self.extra_sensor_type)
            self.is_initialized = True
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.is_initialized:
            # Note: processes will be cleaned up by individual functions
            if self.ssh is not None:
                try:
                    self.ssh.close()
                except:
                    pass


def _check_processes_health(processes):
    """Check if all sensor processes are alive and healthy."""
    if not processes:
        return False, "No processes found"
    
    dead_processes = []
    for p in processes:
        if not p.is_alive():
            dead_processes.append(p.name)
    
    if dead_processes:
        return False, f"Dead processes found: {dead_processes}"
    
    return True, "All processes healthy"


def extra_sensor_warmup(warmup_time_s: float, dataset_root: str, extra_sensor_type: list[str] = None, sensor_infra=None, recalibrate_thermal=True, ref_radar_path=None):
    """Warm up extra sensors before recording episodes and store processes globally."""
    global _global_sensor_processes, _global_sensor_infrastructure
    
    print(f"Starting extra sensor warmup for {warmup_time_s} seconds...")
    
    # Use provided infrastructure or create new one
    if sensor_infra is None:
        ssh, q, stop_event, sensors_specs = _setup_sensor_infrastructure(extra_sensor_type, recalibrate_thermal=recalibrate_thermal, ref_radar_path=ref_radar_path)
        cleanup_needed = True
    else:
        ssh, q, stop_event, sensors_specs = sensor_infra.ssh, sensor_infra.q, sensor_infra.stop_event, sensor_infra.sensors_specs
        cleanup_needed = False

    
    try:
        # Start sensor processes
        processes = _start_sensor_processes(sensors_specs, stop_event, "warmup")
        print("All sensor processes started for warmup")
        
        # Let sensors warm up for specified time
        start_time = time.time()
        sample_count = 0
        
        while (time.time() - start_time) < warmup_time_s:
            try:
                samp = q.get(timeout=0.2)
                sample_count += 1
                if sample_count % 50 == 0:  # Print status every 50 samples
                    elapsed = time.time() - start_time
                    remaining = warmup_time_s - elapsed
                    print(f"Warmup progress: {elapsed:.1f}s/{warmup_time_s}s, {sample_count} samples received, {remaining:.1f}s remaining")
            except Empty:
                continue
        
        print(f"Sensor warmup completed. Total samples received: {sample_count}")
        
        # Check process health before storing globally
        health_ok, health_msg = _check_processes_health(processes)
        if not health_ok:
            raise RuntimeError(f"Sensor processes unhealthy after warmup: {health_msg}")
        
        # Store processes and infrastructure globally for reuse
        _global_sensor_processes = processes
        if sensor_infra is None:
            # Create infrastructure object for reuse
            infra = SensorInfrastructure()
            infra.ssh, infra.q, infra.stop_event, infra.sensors_specs = ssh, q, stop_event, sensors_specs
            infra.is_initialized = True
            _global_sensor_infrastructure = infra
            return infra
        else:
            _global_sensor_infrastructure = sensor_infra
        
        print("Sensor processes stored globally for reuse")
        
    except Exception as e:
        print(f"Error during sensor warmup: {e}")
        # Clean up on error
        if 'processes' in locals():
            stop_event.set()
            for p in processes:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1.0)
        
        if cleanup_needed and 'ssh' in locals():
            _cleanup_sensor_infrastructure(ssh, stop_event, [])
        
        # Reset global variables on error
        _global_sensor_processes = None
        _global_sensor_infrastructure = None
        raise  # Re-raise the exception
        
    print("Extra sensor warmup completed successfully")


def start_extra_sensor_collection(episode_time_s: float, episode_index: int, dataset_root: str, extra_sensor_type: list[str] = None, sensor_infra=None, fps: int = 30, recalibrate_thermal=True) -> None:
    """Start data collection for extra sensors using global processes from warmup or create new ones."""
    global _global_sensor_processes, _global_sensor_infrastructure, _global_observation_queue, _global_data_saver, _global_episode_dir, _global_collection_metadata, _global_save_executor
    
    # Initialize global save executor if not already created
    if _global_save_executor is None:
        _global_save_executor = ProcessPoolExecutor(max_workers=8) # TODO: test with more workers
    
    print(f"Starting extra sensor collection for episode {episode_index}, duration: {episode_time_s}s")
    
    # Create observation queue for real-time sensor data
    # -- Each episode will have its own observation queue -- 
    _global_observation_queue = mp.Queue(maxsize=1)  # Keep recent observations
    
    # Create episode-specific directory
    episode_dir = Path(dataset_root)
    episode_dir.mkdir(parents=True, exist_ok=True)
    _global_episode_dir = episode_dir
    
    # Initialize data saver for on-demand saving
    _global_data_saver = DataSaver(episode_dir)
    
    # Check if we can use global processes from warmup
    use_global_processes = False
    if _global_sensor_processes and _global_sensor_infrastructure:
        health_ok, health_msg = _check_processes_health(_global_sensor_processes)
        if health_ok:
            print("Using healthy global sensor processes from warmup")
            use_global_processes = True
            processes = _global_sensor_processes
            ssh = _global_sensor_infrastructure.ssh
            q = _global_sensor_infrastructure.q
            stop_event = _global_sensor_infrastructure.stop_event
            sensors_specs = _global_sensor_infrastructure.sensors_specs
            cleanup_needed = False
        else:
            print(f"Global processes unhealthy ({health_msg}), cleaning up and creating new ones")
            # Clean up unhealthy global processes
            try:
                _global_sensor_infrastructure.stop_event.set()
                for p in _global_sensor_processes:
                    if p.is_alive():
                        p.terminate()
                        p.join(timeout=1.0)
                if _global_sensor_infrastructure.ssh is not None:
                    _global_sensor_infrastructure.ssh.close()
            except:
                pass
            _global_sensor_processes = None
            _global_sensor_infrastructure = None
            raise RuntimeError(f"Global sensor processes from warmup are unhealthy: {health_msg}")
    
    if not use_global_processes:
        # Use provided infrastructure or create new one
        if sensor_infra is None:
            ssh, q, stop_event, sensors_specs = _setup_sensor_infrastructure(extra_sensor_type, recalibrate_thermal)
            cleanup_needed = True
        else:
            ssh, q, stop_event, sensors_specs = sensor_infra.ssh, sensor_infra.q, sensor_infra.stop_event, sensor_infra.sensors_specs
            cleanup_needed = False
    
    try:
        # Start sensor processes if not using global ones
        if not use_global_processes:
            processes = _start_sensor_processes(sensors_specs, stop_event, "collection")
        
        # Extract expected sensor names from the configured sensors
        expected_sensors = _extract_sensor_names_from_specs(sensors_specs)
        print(f"Expected sensors for aggregation: {expected_sensors}")
        
        # Store collection metadata for lifecycle management
        collection_start_time = time.time()
        collection_duration = episode_time_s + 5.0  # Add 5s buffer
        
        # Start observation aggregator process (instead of thread)
        observation_aggregator_stop = mp.Event()
        _global_observation_process = mp.Process(
            target=_observation_aggregator,
            args=(q, _global_observation_queue, observation_aggregator_stop, expected_sensors, fps+30, collection_start_time, collection_duration),
            name="observation_aggregator_process"
        )
        _global_observation_process.start()
        
        print(f"Starting data collection for episode {episode_index}")
        _global_collection_metadata = {
            'start_time': collection_start_time,
            'duration': collection_duration,
            'episode_index': episode_index
        }
        
        print(f"Collection duration: {collection_duration}s (episode: {episode_time_s}s + 5s buffer)")
        print(f"Sensor collection is now running asynchronously for episode {episode_index}")
        # No blocking wait - collection runs in background via observation aggregator
        
    except Exception as e:
        print(f"Error during episode {episode_index} data collection setup: {e}")
        # Clean up on setup failure
        try:
            if 'observation_aggregator_stop' in locals():
                observation_aggregator_stop.set()
            if '_global_observation_process' in globals() and _global_observation_process and _global_observation_process.is_alive():
                _global_observation_process.terminate()
                _global_observation_process.join(timeout=2.0)
            if _global_data_saver:
                _global_data_saver.close()
                _global_data_saver = None
        except:
            pass
        raise  # Re-raise the exception

from queue import Full, Empty
def put_latest(q, item):
    while True:
        try:
            q.put_nowait(item)   # try to put the new observation
            return True
        except Full:
            # queue has 1 item (maxsize=1): drop it, then retry
            try:
                q.get_nowait()
            except Empty:
                pass

def _observation_aggregator(sensor_queue, observation_queue, stop_event, expected_sensors, fps=30, collection_start_time=None, collection_duration=None):
    """Aggregate sensor data into observation frames for real-time use at fixed frame rate."""
    
    current_observation = {}
    received_sensors = set()
    
    # Frame rate settings from cfg.fps
    FRAME_RATE = fps  # Hz
    FRAME_INTERVAL = 1.0 / FRAME_RATE  # seconds
    
    print(f"Observation aggregator running at {FRAME_RATE} FPS (interval: {FRAME_INTERVAL:.3f}s)")
    if collection_start_time and collection_duration:
        print(f"Collection will run for {collection_duration:.1f}s (started at {collection_start_time})")
    
    last_frame_time = time.time()

    while not stop_event.is_set():
        current_time = time.time()
        
        # Check if collection duration has been exceeded
        if collection_start_time is not None and collection_duration is not None:
            elapsed_time = current_time - collection_start_time
            if elapsed_time > collection_duration:
                print(f"Collection duration exceeded ({elapsed_time:.1f}s > {collection_duration:.1f}s), stopping aggregator")
                break
        
        # Continuously update sensor data as new samples arrive
        try:
            # Non-blocking check for new sensor data untill no data left in the queue, so break out with the newest data
            while True:
                try:
                    samp = sensor_queue.get_nowait()
                    sensor_name = samp.sensor
                    
                    # Update the latest data for this sensor (replace old with new)
                    print("Updating sensor data for:", sensor_name, " data min max:", None if samp.data is None else (samp.data.min(), samp.data.max()), " ts:", samp.ts_ns)
                    current_observation[f"extra_sensor_{sensor_name}"] = {
                        "data": samp.data,
                        "timestamp": samp.ts_ns,
                        "sensor_type": sensor_name,
                        "raw_sample": samp  # Store the raw sample for potential saving
                    }
                    
                    # Track which sensors we have data for
                    received_sensors.add(sensor_name)
                    
                except Empty:
                    # No more samples available right now
                    break
                    
        except Exception as e:
            print(f"Error reading from sensor queue: {e}")
        
        # Check if it's time to send a new observation frame
        time_since_last_frame = current_time - last_frame_time
        
        if time_since_last_frame >= FRAME_INTERVAL:
            # Only send observation if we have data from all expected sensors
            if received_sensors == expected_sensors:
                try:
                    # Create observation frame with all current sensor data
                    obs_frame = {
                        "extra_sensors": dict(current_observation),
                        "aggregation_timestamp": current_time,
                        "sensors_available": list(received_sensors),
                        "frame_rate": FRAME_RATE
                    }

                    # Print out observation summary
                    print(f"Sending observation ({received_sensors}) frame at {current_time}:")
                    for sensor_name, sensor_data in current_observation.items():
                        print(f"  - {sensor_name}: {sensor_data['data'].shape} min: {sensor_data['data'].min()}, max: {sensor_data['data'].max()}, ts: {sensor_data['timestamp']}")

                    ok = put_latest(observation_queue, obs_frame)
                    if not ok:
                        print("Warning: failed to enqueue latest observation")
                    # # Put newest observation first, then remove oldest ones if queue is full
                    # observation_queue.put_nowait(obs_frame)
                    
                    # # Remove oldest observations if queue exceeds capacity
                    # while observation_queue.qsize() > observation_queue._maxsize:
                    #     print(f"Warning!! Observation queue full ({observation_queue.qsize()}), removing oldest observation")
                    #     try:
                    #         observation_queue.get_nowait()  # Remove oldest (FIFO)
                    #     except Exception as e:
                    #         print(f"Error removing oldest observation from queue: {e}")
                    #     except Empty:
                    #         break
                    # print(f"Aggregated observation with sensors: {received_sensors} at time {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} (FPS: {1.0/time_since_last_frame:.1f})")
                    # print(f"Current observation queue size: {observation_queue.qsize()}")
                    
                    last_frame_time = current_time
                    
                except Exception as e:
                    print(f"Error putting observation to queue: {e}")
            else:
                # Don't send incomplete observations, but still update timing
                missing_sensors = expected_sensors - received_sensors
                if len(missing_sensors) > 0:
                    print(f"Waiting for sensors: {missing_sensors}, have: {received_sensors}")
                last_frame_time = current_time
        
        # Small sleep to prevent excessive CPU usage
        time.sleep(0.001)  # 1ms sleep


def get_latest_extra_sensor_observation():
    """
    Get the file paths where the latest extra sensor data is stored.
    
    This function performs non-blocking sensor data saving and returns file paths.
    The actual file saving happens asynchronously to avoid blocking the caller.
    
    Returns:
        dict: A dictionary mapping sensor names to their file paths, e.g.:
              {
                  "observation.images.video": "/path/to/images/observation.images.video/episode_000000/frame_000001.png",
                  "observation.images.thermal": "/path/to/images/observation.images.thermal/episode_000000/frame_000001.png",
                  "observation.images.depth": "/path/to/images/observation.images.depth/episode_000000/frame_000001.png",
                  "observation.images.radar": "/path/to/images/observation.images.radar/episode_000000/frame_000001.npy",
                  "observation.images.radar_arm": "/path/to/images/observation.images.radar_arm/episode_000000/frame_000001.npy",
                  "pressure": "/path/to/pressure/episode_000000/frame_000001.npy"
              }
        None: If no observation is available or an error occurs
    """
    global _global_observation_queue, _global_data_saver, _global_episode_dir, _global_collection_metadata

    print(f"Retrieving latest extra sensor observation data... {time.time()}")
    
    if _global_observation_queue is None:
        return None
    
    # Check if collection period has ended
    if _global_collection_metadata:
        current_time = time.time()
        elapsed = current_time - _global_collection_metadata['start_time']
        if elapsed > _global_collection_metadata['duration']:
            print(f"Collection period ended for episode {_global_collection_metadata['episode_index']} "
                  f"(elapsed: {elapsed:.1f}s, duration: {_global_collection_metadata['duration']:.1f}s)")
            # Clear metadata to indicate collection period has ended
            _global_collection_metadata = None
            # Note: we don't cleanup global processes here as they may be reused for next episode
    
    latest_obs = None
    try:
        # latest_obs = _global_observation_queue.get()
        # while True:
        #     try:
        #         latest_obs = _global_observation_queue.get()
        #     except Empty:
        #         break
        qsize = _global_observation_queue.qsize()
        if qsize <= 1:
            latest_obs = _global_observation_queue.get()
        else:
            print(f"Observation queue size: {qsize}, draining to get latest observation")
            for i in range(qsize - 1):
                # Drain the queue to get the latest observation
                obs = _global_observation_queue.get_nowait()
                if obs is not None:
                    latest_obs = obs  # Keep the last valid observation
        # Get the newest observation (drain the queue to get latest)
        print(f"Got latest obs, current queue size: {_global_observation_queue.qsize()}")

    except:
        pass
    
    # print(f"Latest observation retrieved: {latest_obs['sensors_available'] if latest_obs is not None else None} at time {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
    # If we got an observation and have data saver available, save the data (non-blocking) and get file paths
    if latest_obs is not None and _global_data_saver is not None and _global_episode_dir is not None and _global_save_executor is not None:
        print(f"Saving latest observation data for episode")
        cur_time = time.perf_counter()
        try:
            sensor_types = ["pressure", "thermal", "depth", "radar", "radar_arm", "acoustic"]
            for sensor_type in sensor_types:
                _global_sensor_counters[sensor_type] += 1

            # Create a snapshot of the current counter values
            counter_snapshot = dict(_global_sensor_counters)
            
            # Get file paths synchronously (this is fast since it just generates paths)
            file_paths = get_sensor_file_paths(counter_snapshot)

            # Save data asynchronously using global executor
            _global_save_executor.submit(_save_observation_data, latest_obs, counter_snapshot,_global_collection_metadata['episode_index'])
            return file_paths
        
        except Exception as e:
            print(f"Error saving observation data: {e}")
            return None
    
    return None


def _save_observation_data(obs_frame, _local_sensor_counters, local_episode_index):
    """Save the observation data to disk on-demand (non-blocking)."""
    global _global_data_saver, _global_episode_dir
    
    if not _global_data_saver or not _global_episode_dir:
        print(f"Returned! _global_data_saver: {_global_data_saver}, _global_episode_dir: {_global_episode_dir}")
        return
    
    # Get episode index from metadata
    episode_index = local_episode_index
    
    extra_sensors = obs_frame.get("extra_sensors", {})

    print(f"Saving observation data for episode {episode_index}, sensors: {list(extra_sensors.keys())}")
    print(f"Current counters: {_local_sensor_counters}")

    # Increment counters for each sensor type first

    for sensor_key, sensor_data in extra_sensors.items():
        if sensor_key.startswith("extra_sensor_"):
            sensor_type = sensor_data.get("sensor_type")
            raw_sample = sensor_data.get("raw_sample")
            
            if sensor_type and raw_sample:
                # Use current index for this sensor (already incremented by get_sensor_file_paths)
                idx = _local_sensor_counters[sensor_type] - 1
                
                # Log timestamp
                _global_data_saver._log_timestamp(idx, sensor_type, raw_sample.ts_ns)
                
                # Save data based on sensor type using LeRobot format
                try:
                    if sensor_type in ("radar", 'radar_arm', "pressure", "acoustic"):
                        save_raw_lerobot_format(sensor_type, idx, raw_sample.data, str(_global_episode_dir), episode_index)
                    else:
                        save_raw_lerobot_format(sensor_type, idx, raw_sample.data, str(_global_episode_dir), episode_index)
                        save_colormap_lerobot_format(sensor_type, idx, raw_sample.data, str(_global_episode_dir), episode_index)
                    print(f"Saved raw {sensor_type} data for episode {episode_index}, index {idx}")

                    
                except Exception as e:
                    print(f"Error saving {sensor_type} data: {e}")


def get_sensor_file_paths(_local_sensor_counters):
    """Get the file paths where the latest sensor data should be stored."""
    global _global_episode_dir, _global_collection_metadata
    
    if not _global_episode_dir or not _global_collection_metadata:
        return None
    
    # Get episode index from metadata
    episode_index = _global_collection_metadata.get('episode_index', 0)
    

    
    file_paths = {}
    sensor_types = ["pressure", "thermal", "depth", "radar", "radar_arm", "acoustic"]
    print(f"Generating file paths for episode {episode_index} with counters: {_local_sensor_counters}")
    for sensor_type in sensor_types:
        if sensor_type in _local_sensor_counters:
            # Get the latest index (subtract 1 since counter was incremented after saving)
            idx = _local_sensor_counters[sensor_type] - 1
            print(f"Latest index for {sensor_type}: {idx}")
            
            if idx >= 0:  # Make sure we have at least one saved file
                try:
                    # Generate the file path based on sensor type
                    root = Path(_global_episode_dir)
                    
                    if sensor_type == "pressure":
                        # Pressure sensor saves in parent folder of images
                        parent_dir = root.parent if root.name == "extra_sensor_data" else root
                        d = parent_dir / "pressure" / f"episode_{episode_index:06d}"
                        out_path = d / f"frame_{idx:06d}.npy"
                        file_paths["pressure"] = str(out_path)
                    else:
                        # Other sensors save in images/observation.images.{sensor_name}/episode_xxxxxx format
                        d = root / "images" / f"observation.images.{sensor_type}" / f"episode_{episode_index:06d}"
                        
                        if sensor_type == "video":
                            out_path = d / f"frame_{idx:06d}.png"
                        elif sensor_type in ("radar", "radar_arm", "acoustic"):
                            out_path = d / f"frame_{idx:06d}.npy"
                        else:  # thermal, depth
                            out_path = d / f"frame_{idx:06d}.png"
                        
                        file_paths[f"observation.images.{sensor_type}"] = str(out_path)
                        
                except Exception as e:
                    print(f"Error generating file path for {sensor_type}: {e}")
    
    return file_paths if file_paths else None


def cleanup_global_sensor_processes():
    """Clean up global sensor processes when done with all episodes."""
    global _global_sensor_processes, _global_sensor_infrastructure, _global_observation_queue, _global_observation_process, _global_data_saver, _global_episode_dir, _global_collection_metadata, _global_save_executor

        
    os.system(f"powershell.exe -Command 'C:\\Users\\${PC_USER}\\Projects\\wirelessRobot\\Free-Camera.ps1 -Kill'")  # Stop the free camera script if running
    
    if _global_sensor_processes and _global_sensor_infrastructure:
        print("Cleaning up global sensor processes")
        try:
            _global_sensor_infrastructure.stop_event.set()
            for p in _global_sensor_processes:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1.0)
            if _global_sensor_infrastructure.ssh is not None:
                _global_sensor_infrastructure.ssh.close()
        except Exception as e:
            print(f"Error during global cleanup: {e}")
        finally:
            _global_sensor_processes = None
            _global_sensor_infrastructure = None
            _global_observation_queue = None
            _global_collection_metadata = None
            
            # Also cleanup observation aggregator process
            if _global_observation_process and _global_observation_process.is_alive():
                try:
                    _global_observation_process.terminate()
                    _global_observation_process.join(timeout=2.0)
                except Exception as e:
                    print(f"Error cleaning up observation process: {e}")
            _global_observation_process = None
            
            # Cleanup data saver
            if _global_data_saver:
                try:
                    _global_data_saver.close()
                except Exception as e:
                    print(f"Error closing data saver: {e}")
                _global_data_saver = None
            
            _global_episode_dir = None
            
            # Cleanup save executor
            if _global_save_executor:
                try:
                    _global_save_executor.shutdown(wait=True)
                except Exception as e:
                    print(f"Error shutting down save executor: {e}")
                _global_save_executor = None
            
            print("Global sensor cleanup completed")

def cleanup_episode_sensor_resources():
    """Clean up resources specific to the current episode's sensor collection."""
    global _global_observation_process, _global_data_saver, _global_episode_dir, _global_collection_metadata, _global_observation_queue
    
    print("Cleaning up episode-specific sensor resources")
    
    # Stop observation aggregator process
    try:
        if _global_observation_process and _global_observation_process.is_alive():
            _global_observation_process.terminate()
            _global_observation_process.join(timeout=2.0)
    except Exception as e:
        print(f"Error stopping observation aggregator: {e}")
    finally:
        _global_observation_process = None
    
    # Close data saver
    try:
        if _global_data_saver:
            _global_data_saver.close()
    except Exception as e:
        print(f"Error closing data saver: {e}")
    finally:
        _global_data_saver = None
    
    # Clear episode-specific variables
    _global_episode_dir = None
    _global_collection_metadata = None
    _global_observation_queue = None
    
    # Reset global sensor counters for next episode
    _global_sensor_counters.clear()
    
    print("Episode sensor resource cleanup completed")

def save_raw_lerobot_format(sensor: str, idx: int, frame, root: str, episode_index: int):
    """Save sensor data in LeRobot dataset format."""
    root = Path(root)
    
    if sensor == "pressure":
        # Pressure sensor saves in parent folder of images
        parent_dir = root.parent if root.name == "extra_sensor_data" else root
        d = parent_dir / "pressure" / f"episode_{episode_index:06d}"
    else:
        # Other sensors save in images/observation.images.{sensor_name}/episode_xxxxxx format
        d = root / "images" / f"observation.images.{sensor}" / f"episode_{episode_index:06d}"
    
    d.mkdir(parents=True, exist_ok=True)
    
    if sensor == "video":
        out_path = d / f"frame_{idx:06d}.png"
        cv2.imwrite(str(out_path), cv2.flip(frame, 0))
    elif sensor == "acoustic":
        out_path = d / f"frame_{idx:06d}.npy"
        np.save(str(out_path), frame)
    else:
        # Default: save as numpy
        out_path = d / f"frame_{idx:06d}.npy"
        np.save(str(out_path), frame)


def save_colormap_lerobot_format(sensor: str, idx: int, frame, root: str, episode_index: int):
    """Save sensor data with colormap in LeRobot dataset format."""
    import numpy as np
    import cv2
    
    root = Path(root)
    
    # Visual sensors save in images/observation.images.{sensor_name}/episode_xxxxxx format
    d = root / "images" / f"observation.images.{sensor}" / f"episode_{episode_index:06d}"
    d.mkdir(parents=True, exist_ok=True)
    
    if sensor == "depth":
        data = frame
        # Manually clip depth values between 500mm and 1000mm
        clipped_data = np.clip(data, 700, 1200)
        # Normalize the clipped data to 0-255 range
        norm = cv2.normalize(
            clipped_data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        img = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        out_path = d / f"frame_{idx:06d}.png"
        cv2.imwrite(str(out_path), cv2.flip(img, 0))
    elif sensor == "thermal":
        # Use high-quality thermal saving with proper colormap
        out_path = d / f"frame_{idx:06d}.png"
        save_thermal_frame_hq(frame, str(out_path), colormap='inferno', save=True)

def _extract_sensor_names_from_specs(sensors_specs):
    """Extract sensor names from sensor specifications."""
    # Map class names to sensor names
    class_to_sensor_map = {
        'AcousticSampler': 'acoustic',
        'PressureReaderClient': 'pressure',
        'ThermalReaderClient': 'thermal', 
        'DepthReader': 'depth',
        'DepthClientThread': 'depth',
        'RadarClientThread': 'radar',
        'RadarTR24Sampler': 'radar_arm',
        'VideoReader': 'video'  # Support video even if currently commented out
    }
    sensor_names = set()
    for cls, init_args in sensors_specs:
        class_name = cls.__name__
        if class_name in class_to_sensor_map:
            sensor_names.add(class_to_sensor_map[class_name])
        else:
            print(f"Warning: Unknown sensor class {class_name}")
    
    return sensor_names

