#!/usr/bin/env python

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

import numpy as np
import datasets
import cv2
import os
import shutil
from pathlib import Path
from lerobot.common.datasets.utils import hf_transform_to_torch
from lerobot.server.grounded_sam2_client import send_frame_npy, end_session, start_session
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import io
import struct
import cv2
from PIL import Image, ImageFile
# Import the radar processing function from the library
import sys
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library')
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/featureMapCreator')
sys.path.append('/home/${PC_USER}/MSRA_robotic_wireless/library')
sys.path.append('/home/${PC_USER}/MSRA_robotic_wireless/featureMapCreator')
sys.path.append('/home/intern2/MSRA_robotic_wireless/library')
sys.path.append('/home/intern2/MSRA_robotic_wireless/featureMapCreator')
from mmWaveRadar.realtime_2D_plot import get_2D_feature_map, get_range_angle_map_3D
from synthesize_feature_map_from_radar import az_el_beammap, get_ant_space_map, calculate_range_fft, get_2D_feature_map_amp, image_to_world, pixel_angles_and_range, synthesize_radar_feature_map_fast, overlay_radar_amplitude_on_frame, overlay_acoustic_feature_on_frame, from_mask_to_angle, rotate_and_crop_image, rotate_and_crop_cv2
from synthesize_feature_map_for_depth import overlay_depth_to_rgb, overlay_depth_or_thermal
from ifxradarsdk.fmcw import DeviceFmcw
from ifxradarsdk.fmcw.types import FmcwSimpleSequenceConfig, FmcwSequenceChirp
from mmWaveRadar.get_radar_profiles import get_range_angle_map
from acoustic.decode_bytes import decode_rgb565

from PIL import Image
import matplotlib.cm as cm


def handle_pressure_sensor_data(episode_buffer: dict, hf_dataset: datasets.Dataset, hf_features: datasets.Features, 
                               flag_extra_sensors: bool, extra_sensor_type: list[str], meta_info: dict = None) -> tuple[dict, datasets.Dataset]:
    """
    Handle pressure sensor data processing and HuggingFace features schema updates.
    
    Args:
        episode_buffer (dict): The episode buffer containing frame data
        hf_dataset (datasets.Dataset): The HuggingFace dataset
        hf_features (datasets.Features): Current HuggingFace features
        flag_extra_sensors (bool): Flag indicating whether extra sensors are used
        extra_sensor_type (list[str]): List of extra sensor types to handle
        meta_info (dict, optional): Metadata info dictionary to update features
        
    Returns:
        tuple[dict, datasets.Dataset]: Updated episode_buffer and hf_dataset
    """
    # Handle extra sensors - specifically pressure sensor
    if flag_extra_sensors and extra_sensor_type and "pressure" in extra_sensor_type:
        print('pressure sensor detected, processing pressure data...')
        if "pressure" in episode_buffer:
            # Load pressure data from numpy file
            pressure_file_path = episode_buffer["pressure"]
            print(len(pressure_file_path), "pressure files found in episode_buffer")
            # If it's a list of file paths, load each one
            try:
                pressure_arrays = []
                for path in pressure_file_path:
                    pressure_data = np.load(path)
                    pressure_arrays.append(pressure_data[2:4])
                
                # Stack all pressure data
                combined_pressure = np.stack(pressure_arrays)
                print(f"Loaded {len(pressure_arrays)} pressure data files")
                print(f"Combined pressure data shape: {combined_pressure.shape}, dtype: {combined_pressure.dtype}")
                
                # Add pressure data as observation.pressure
                episode_buffer["observation.pressure"] = combined_pressure
                
                # Delete the pressure item (file paths)
                del episode_buffer["pressure"]
                
                print(f"Added observation.pressure to episode_buffer and removed pressure file paths")
            except Exception as e:
                print(f"Error loading pressure data from files: {e}")
                
        # Update HuggingFace features if new sensor data was added
        if "observation.pressure" in episode_buffer:
            # Get current HF features as a mutable dict
            current_hf_features = dict(hf_features)
            
            # Remove the old pressure feature if it exists
            if "pressure" in current_hf_features:
                del current_hf_features["pressure"]
                print("Removed 'pressure' from HF features")
            
            # Add observation.pressure feature if it doesn't exist
            if "observation.pressure" not in current_hf_features:
                # Determine the shape and create appropriate HF feature
                pressure_shape = episode_buffer["observation.pressure"].shape
                pressure_dtype = episode_buffer["observation.pressure"].dtype
                
                # Create a datasets.Array feature for the pressure data
                if pressure_dtype == np.float64:
                    dtype_str = "float64"
                elif pressure_dtype == np.float32:
                    dtype_str = "float32"
                elif pressure_dtype == np.uint32:
                    dtype_str = "uint32"
                elif pressure_dtype == np.int32:
                    dtype_str = "int32"
                elif pressure_dtype == np.uint64:
                    dtype_str = "uint64"
                elif pressure_dtype == np.int64:
                    dtype_str = "int64"
                else:
                    dtype_str = str(pressure_dtype)
                
                # Add the new feature - assuming pressure data has shape (num_frames, sensor_dimensions)
                if len(pressure_shape) >= 2:
                    feature_shape = pressure_shape[1:]  # Remove the first dimension (number of frames)
                else:
                    feature_shape = (pressure_shape[0],) if len(pressure_shape) == 1 else ()
                
                # Use Sequence feature like other array features (e.g., action)
                if len(feature_shape) >= 1:
                    current_hf_features["observation.pressure"] = datasets.Sequence(
                        feature=datasets.Value(dtype=dtype_str), 
                        length=feature_shape[0]
                    )
                else:
                    current_hf_features["observation.pressure"] = datasets.Value(dtype_str)
                
                # Update the dataset's hf_features and handle the old pressure column
                if "pressure" in hf_dataset.column_names:
                    # Remove the old pressure column entirely since it contains file paths (strings)
                    # and we want to replace it with actual numerical data
                    hf_dataset = hf_dataset.remove_columns(["pressure"])
                    print("Removed old 'pressure' column (contained file paths)")
                
                # Handle empty dataset case - create dummy row for all columns
                if len(hf_dataset) == 0:
                    print("Dataset is empty - need to add dummy row for all columns including observation.pressure")
                    # Create a dummy row with appropriate data for all columns
                    dummy_row = {}
                    pressure_sample_shape = episode_buffer["observation.pressure"][0].shape
                    pressure_dtype = episode_buffer["observation.pressure"].dtype
                    
                    # Add dummy data for all existing columns
                    for col_name, feature in current_hf_features.items():
                        if col_name == "observation.pressure":
                            # Add dummy pressure data with correct shape and dtype
                            dummy_row[col_name] = [np.zeros(pressure_sample_shape, dtype=pressure_dtype)]
                        elif hasattr(feature, 'length') and hasattr(feature, 'feature'):
                            # Sequence type - create dummy array
                            dummy_row[col_name] = [np.zeros(feature.length, dtype=np.float32)]
                        else:
                            # Scalar value - create dummy scalar
                            dummy_row[col_name] = [0]
                    
                    # Create new dataset with dummy row
                    hf_dataset = datasets.Dataset.from_dict(dummy_row, features=datasets.Features(current_hf_features))
                    print(f"Created dataset with dummy row containing all columns including observation.pressure with shape {pressure_sample_shape}")
                    
                    # Remove the dummy row to have an empty dataset with correct schema
                    hf_dataset = hf_dataset.select([])  # Select no rows, keeping only the schema
                    print("Removed dummy row - dataset is now empty but has correct schema")
                    
                    # Skip the cast since we already created with correct features
                    hf_dataset.set_transform(hf_transform_to_torch)
                    print(f"Dataset features after creation: {list(hf_dataset.features.keys())}")
                    print(f"Added observation.pressure to HF features with shape {feature_shape} and dtype {dtype_str}")
                    print(f"Updated HF features keys: {list(current_hf_features.keys())}")
                else:
                    # Cast to new features schema (this updates hf_features)
                    hf_dataset = hf_dataset.cast(datasets.Features(current_hf_features))
                    print(f"Cast dataset to new features schema - hf_features now updated")
                    
                    print(f"Added observation.pressure to HF features with shape {feature_shape} and dtype {dtype_str}")
                    print(f"Updated HF features keys: {list(current_hf_features.keys())}")

    # Update metadata features if pressure sensor data was processed and meta_info is provided
    if (flag_extra_sensors and extra_sensor_type and "pressure" in extra_sensor_type and 
        "observation.pressure" in episode_buffer and meta_info is not None):
        # Update the features to reflect the new pressure sensor format
        if "pressure" in meta_info["features"]:
            del meta_info["features"]["pressure"]
        
        meta_info["features"]["observation.pressure"] = {
            "dtype": "uint32", 
            "shape": (2,), 
            "names": None,
            "info": None,
        }
        print("Updated metadata features: removed 'pressure', added 'observation.pressure'")

    return episode_buffer, hf_dataset


def handle_radar_sensor_data(episode_buffer: dict, hf_dataset: datasets.Dataset, hf_features: datasets.Features, 
                           flag_extra_sensors: bool, extra_sensor_type: list[str], meta_info: dict = None, synthesize=False, masks: np.ndarray = None) -> tuple[dict, datasets.Dataset]:
    """
    Handle radar sensor data processing - convert raw radar npy files to individual PNG image files.
    
    Args:
        episode_buffer (dict): The episode buffer containing frame data
        hf_dataset (datasets.Dataset): The HuggingFace dataset
        hf_features (datasets.Features): Current HuggingFace features
        flag_extra_sensors (bool): Flag indicating whether extra sensors are used
        extra_sensor_type (list[str]): List of extra sensor types to handle
        meta_info (dict, optional): Metadata info dictionary to update features
        synthesize (bool): If True, apply the radar feature map to rbg images
        
    Returns:
        tuple[dict, datasets.Dataset]: Updated episode_buffer and hf_dataset
    """
    # Handle extra sensors - specifically radar sensor
    if flag_extra_sensors and extra_sensor_type and "radar" in extra_sensor_type:
        print('')
        print('radar sensor detected, processing radar data...')
        radar_image_paths = []  # Initialize outside the try block
        if "observation.images.radar" in episode_buffer:
            # Load radar data from numpy file
            radar_file_paths = episode_buffer["observation.images.radar"]
            print(f"{len(radar_file_paths)} radar files found in episode_buffer")
            print(radar_file_paths[0])
            episode_number = int((radar_file_paths[0].split('/')[-2])[-5:])  # Extract episode number from the path
            ref_raw_path = os.path.join(radar_file_paths[0].split('images')[0], 'radar_ref_episode_' + str(episode_number) + '.npy')
            if not os.path.exists(ref_raw_path):
                ref_raw_data = np.zeros((4, 4, 64)) # Fallback to zero array if reference file does not exist
            else:
                ref_raw_data = np.load(ref_raw_path)
            print(f"Reference raw data loaded from {ref_raw_path}, shape: {ref_raw_data.shape}, dtype: {ref_raw_data.dtype}")
            
            # get RBG images from top camera
            if synthesize and "observation.images.top" in episode_buffer:
                top_rgb_paths = episode_buffer["observation.images.top"]
            #     image = Image.open(top_rgb_paths[0])
            #     image_seg = rotate_and_crop_image(image, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55) # crop to focus on the pad such that the segmentation results make more sense
            #     image_seg = np.array(image_seg.convert("RGB"))
            #     image_bg = rotate_and_crop_image(image, angle=0, x0_rel=0.18, x1_rel=0.77, y0_rel=0.07, y1_rel=0.85)
            #     image_bg = np.array(image_bg.convert("RGB"))
            #     print(f"Image size after cropping: {image_seg.shape}")
            #     track_masks = np.zeros((image_seg.shape[0], image_seg.shape[1]), dtype=bool)
            #     masks = mask_generator.generate(image_seg)
            #     masks = sorted(masks, key=lambda x: x['bbox'][1], reverse=False) # sorted by y coordinate of bbox
            #     # select the effective two masks
            #     for mask in masks:
            #         if mask['area'] > 5000 and mask['bbox'][1] < 400 and mask['bbox'][1] > 50: # some thresholding to filter out small masks
            #             print(f"Mask area: {mask['area']}, bbox: {mask['bbox']}")
            #             segments = mask.get("segmentation", None)
            #             track_masks = np.logical_or(track_masks, segments)
            #     W, H = image.size
            #     x0_s, y0_s = 0.20, 0.08
            #     x0_b, y0_b = 0.18, 0.07
            #     # compute pixel‐offsets
            #     off_x = int((x0_s - x0_b) * W)
            #     off_y = int((y0_s - y0_b) * H)

            #     mh, mw = track_masks.shape[:2]
            #     bh, bw = image_bg.shape[:2]

            #     # make empty mask
            #     mask_bg = np.zeros((bh, bw), dtype=track_masks.dtype)
            #     mask_bg[off_y:off_y+mh, off_x:off_x+mw] = track_masks # paste the smaller mask onto the background mask
            #     track_masks = mask_bg
            #     print(f'track_masks shape: {track_masks.shape}')
            try:
                def handle_one(idx_path):
                    idx, path = idx_path
                    path = Path(path)

                    radar  = np.load(path) - ref_raw_data

                    if synthesize:
                        track_masks = masks[idx] if masks is not None else np.ones((radar.shape[0], radar.shape[1]), dtype=bool)
                        fmap = get_2D_feature_map_amp(
                                calculate_range_fft(radar),
                                range_bins=np.arange(18, 23))
                        # fmap = np.clip(fmap, 15e3, 2e9)

                        feat_map = synthesize_radar_feature_map_fast(
                                            track_masks, fmap, 0)

                        img = cv2.imread(top_rgb_paths[idx])
                        img = rotate_and_crop_cv2(img, angle=0,
                                                x0_rel=.18, x1_rel=.77,
                                                y0_rel=.07, y1_rel=.85)

                        out = overlay_radar_amplitude_on_frame(img, feat_map, track_masks, max(np.max(fmap)*0.8, 1e8))
                    else:
                        img = get_2D_feature_map(
                                radar, range_bins=np.arange(18, 23),
                                auto_scale=True, log_scale=False)
                        out = cv2.flip(cv2.resize(img, None, fx=4, fy=4,
                                                interpolation=cv2.INTER_NEAREST), 0)

                    out_path = path.with_suffix('.png')
                    cv2.imwrite(out_path.as_posix(), out)
                    return out_path.as_posix()
                # -------- run in parallel ---------
                with ThreadPoolExecutor() as pool:          # swap to ProcessPoolExecutor if Python-heavy
                    radar_image_paths = list(pool.map(handle_one,
                                                    enumerate(radar_file_paths)))

                
                # Replace radar file paths with processed image paths
                episode_buffer["observation.images.radar"] = radar_image_paths
                
                print(f"Added observation.images.radar with {len(radar_image_paths)} processed image paths to episode_buffer")
            except Exception as e:
                print(f"Error processing radar data from files: {e}")
        

    # Update metadata features if radar sensor data was processed and meta_info is provided
    if (flag_extra_sensors and extra_sensor_type and "radar" in extra_sensor_type and 
        "observation.images.radar" in episode_buffer and meta_info is not None):
        # Update the features to reflect the new radar sensor format
        print(meta_info["features"])
        if "radar" in meta_info["features"]:
            del meta_info["features"]["radar"]
        
        # Get image dimensions from the first processed radar image
        if radar_image_paths:
            first_img = cv2.imread(radar_image_paths[0])
            if first_img is not None:
                height, width, channels = first_img.shape
                meta_info["features"]["observation.images.radar"] = {
                    "dtype": "video", 
                    "shape": (height, width, channels), 
                    "names": ["height", "width", "channels"],
                    "info": None,
                }
            else:
                # Fallback if image can't be read
                meta_info["features"]["observation.images.radar"] = {
                    "dtype": "image", 
                    "shape": None, 
                    "names": None,
                    "info": None,
                }
        else:
            # Fallback if no images were processed
            meta_info["features"]["observation.images.radar"] = {
                "dtype": "image", 
                "shape": None, 
                "names": None,
                "info": None,
            }
        print(meta_info["features"])
        print("Updated metadata features: removed 'radar', added 'observation.images.radar' as image type")

    return episode_buffer, hf_dataset


def process_radar_arm_data(radar_arm_data: np.ndarray, num_beams: int = 91, max_angle_degrees: int = 90, 
                          method: str = 'dbf', range_resolution_m: float = 0.234375, 
                          min_range_m: float = 0.5, max_range_m: float = 15.0) -> tuple[np.ndarray, float, float]:
    """
    Legacy
    Process radar arm data using custom antenna space map and return visualization image and target angles.
    
    Args:
        radar_arm_data (np.ndarray): Raw radar data from arm-mounted sensor
        num_beams (int): Number of beams for angle processing
        max_angle_degrees (int): Maximum angle in degrees
        method (str): Processing method ('dbf', 'music', 'esprit')
        range_resolution_m (float): Range resolution in meters
        min_range_m (float): Minimum range in meters
        max_range_m (float): Maximum range in meters
        
    Returns:
        tuple[np.ndarray, float, float]: Processed image, azimuth angle, elevation angle
    """
    # Custom antenna space map for radar arm
    ant_space_map = np.array([
        [1,1], [1,2], [1,0], [0,2],
        [2,2], [2,3], [2,1], [1,3]
    ])
    # TODO: subtract the NULL background to remove self-interference
    ref_raw_infineon = np.load('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library/mmWaveRadar/ref_raw_infineon.npy')
    radar_arm_data = np.array(radar_arm_data)
    radar_arm_data -= ref_raw_infineon
    # Elevation * Azimuth * Range
    Ele_azi_range_energy = get_range_angle_map_3D(radar_arm_data, ant_space_map, num_beams, max_angle_degrees, method)
    min_bin_idx = int(min_range_m / range_resolution_m)
    Ele_azi_range_energy = Ele_azi_range_energy[:,:,min_bin_idx:]
    Ele_azi_range_energy -= np.max(Ele_azi_range_energy)
    Ele_azi_range = np.argmax(Ele_azi_range_energy, axis=2) * range_resolution_m + min_range_m
    Ele_azi_range[Ele_azi_range == min_range_m] = max_range_m

    # Find nearest target angle
    _, idx = np.unravel_index(Ele_azi_range.argmax(), Ele_azi_range.shape)
    azi_angle_degrees = np.linspace(-max_angle_degrees, max_angle_degrees, num_beams)[idx]
    ele_angle_degrees = np.linspace(-max_angle_degrees, max_angle_degrees, num_beams)[idx // num_beams]
    
    # Convert the processed data to a visualization image
    # Normalize for visualization
    vis_data = Ele_azi_range.copy()
    vis_data = (vis_data - np.min(vis_data)) / (np.max(vis_data) - np.min(vis_data))
    vis_data = (vis_data * 255).astype(np.uint8)
    
    # Apply colormap
    img = cv2.applyColorMap(vis_data, cv2.COLORMAP_JET)
    
    return img, azi_angle_degrees, ele_angle_degrees


def handle_radar_arm_sensor_data(episode_buffer: dict, hf_dataset: datasets.Dataset, hf_features: datasets.Features, 
                                flag_extra_sensors: bool, extra_sensor_type: list[str], meta_info: dict = None) -> tuple[dict, datasets.Dataset]:
    """
    Handle radar arm sensor data processing - convert raw radar npy files to individual PNG image files.
    Similar to handle_radar_sensor_data but specifically for arm-mounted radar sensors.
    
    Args:
        episode_buffer (dict): The episode buffer containing frame data
        hf_dataset (datasets.Dataset): The HuggingFace dataset
        hf_features (datasets.Features): Current HuggingFace features
        flag_extra_sensors (bool): Flag indicating whether extra sensors are used
        extra_sensor_type (list[str]): List of extra sensor types to handle
        meta_info (dict, optional): Metadata info dictionary to update features
        
    Returns:
        tuple[dict, datasets.Dataset]: Updated episode_buffer and hf_dataset
    """
    # Handle extra sensors - specifically radar arm sensor
    if flag_extra_sensors and extra_sensor_type and "radar_arm" in extra_sensor_type:
        print('')
        print('radar arm sensor detected, processing radar arm data...')
        radar_arm_image_paths = []  # Initialize outside the try block
        if "observation.images.radar_arm" in episode_buffer:
            # Load radar arm data from numpy file
            radar_arm_file_paths = episode_buffer["observation.images.radar_arm"]
            print(f"{len(radar_arm_file_paths)} radar arm files found in episode_buffer")
            try:
                ref_raw_infineon = np.load('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library/mmWaveRadar/ref_raw_infineon.npy')
            except Exception as e:
                ref_raw_infineon = np.load('/home/${PC_USER}/MSRA_robotic_wireless/library/mmWaveRadar/ref_raw_infineon.npy')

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
            try:
                def handle_file(path):
                    path = Path(path)
                    frame = np.load(path) - ref_raw_infineon

                    f = np.stack([frame[0,2], frame[0,0], frame[0,1], frame[1,3]], axis=0)
                    fmap = get_range_angle_map(f, config, 45, 60)[0:32, :]

                    img = cv2.applyColorMap(
                            ((np.clip(fmap, -50, -16) + 50) / (-16 + 50) * 255).astype(np.uint8),
                            cv2.COLORMAP_JET)

                    img = cv2.flip(cv2.resize(img, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST),
                                0)[:, ::-1]        # flip twice

                    out_path = path.with_suffix('.png')
                    cv2.imwrite(out_path.as_posix(), img)
                    return out_path.as_posix()
                with ThreadPoolExecutor() as pool:           # swap to ProcessPool if CPU-bound
                    radar_arm_image_paths = list(pool.map(handle_file, radar_arm_file_paths))
                
                # Replace radar arm file paths with processed image paths
                episode_buffer["observation.images.radar_arm"] = radar_arm_image_paths
                
                print(f"Added observation.images.radar_arm with {len(radar_arm_image_paths)} processed image paths to episode_buffer")
            except Exception as e:
                print(f"Error processing radar arm data from files: {e}")
                

    # Update metadata features if radar arm sensor data was processed and meta_info is provided
    if (flag_extra_sensors and extra_sensor_type and "radar_arm" in extra_sensor_type and 
        "observation.images.radar_arm" in episode_buffer and meta_info is not None):
        # Update the features to reflect the new radar arm sensor format
        print(meta_info["features"])
        if "radar_arm" in meta_info["features"]:
            del meta_info["features"]["radar_arm"]
        
        # Get image dimensions from the first processed radar arm image
        if radar_arm_image_paths:
            first_img = cv2.imread(radar_arm_image_paths[0])
            if first_img is not None:
                height, width, channels = first_img.shape
                meta_info["features"]["observation.images.radar_arm"] = {
                    "dtype": "video", 
                    "shape": (height, width, channels), 
                    "names": ["height", "width", "channels"],
                    "info": None,
                }
            else:
                # Fallback if image can't be read
                meta_info["features"]["observation.images.radar_arm"] = {
                    "dtype": "image", 
                    "shape": None, 
                    "names": None,
                    "info": None,
                }
        else:
            # Fallback if no images were processed
            meta_info["features"]["observation.images.radar_arm"] = {
                "dtype": "image", 
                "shape": None, 
                "names": None,
                "info": None,
            }
        print(meta_info["features"])
        print("Updated metadata features: removed 'radar_arm', added 'observation.images.radar_arm' as image type")

    return episode_buffer, hf_dataset

def handle_acoustic_data(episode_buffer: dict, hf_dataset: datasets.Dataset, hf_features: datasets.Features, 
                        flag_extra_sensors: bool, extra_sensor_type: list[str], meta_info: dict = None, synthesize=False, masks: np.ndarray = None) -> tuple[dict, datasets.Dataset]:
    # Handle extra sensors - specifically acoustic sensor
    if flag_extra_sensors and extra_sensor_type and "acoustic" in extra_sensor_type:
        print('')
        print('acoustic sensor detected, processing acoustic data...')
        acoustic_image_paths = []  # Initialize outside the try block
        top_rgb_paths = episode_buffer["observation.images.top"]
        if "observation.images.acoustic" in episode_buffer:
            # Load acoustic data from numpy file
            acoustic_file_paths = episode_buffer["observation.images.acoustic"]
            print(f"{len(acoustic_file_paths)} acoustic files found in episode_buffer")
            try:
                def handle_file(idx_path):
                    idx, path = idx_path
                    path = Path(path)
                    acoustic_raw = np.load(path)
                    enlarged = cv2.resize(acoustic_raw, (1600, 1600), interpolation=cv2.INTER_CUBIC)
                    flipped = cv2.flip(enlarged, 1)
                    colored = cv2.cvtColor(flipped.astype(np.uint8), cv2.COLOR_GRAY2BGR)
                    colored = cv2.applyColorMap(colored, cv2.COLORMAP_COOL)
                    acoustic_feat = rotate_and_crop_cv2(colored, angle=30,
                                                        x0_rel=0.3, x1_rel=0.62,
                                                        y0_rel=.35, y1_rel=.72)
                    if synthesize:
                        top_img = cv2.imread(top_rgb_paths[idx])
                        top_img = rotate_and_crop_cv2(top_img, angle=0,
                                                x0_rel=.18, x1_rel=.77,
                                                y0_rel=.07, y1_rel=.85)
                        track_masks = masks[idx] if masks is not None else np.ones((top_img.shape[0], top_img.shape[1]), dtype=bool)
                        out = overlay_acoustic_feature_on_frame(top_img, acoustic_feat, track_masks)
                    else:
                        out = acoustic_feat
                    out_path = path.with_suffix('.png')
                    cv2.imwrite(out_path.as_posix(), out)
                    return out_path.as_posix()
                with ThreadPoolExecutor() as pool:           # swap to ProcessPool if CPU-bound
                    acoustic_image_paths = list(pool.map(handle_file, enumerate(acoustic_file_paths)))

                # Replace radar arm file paths with processed image paths
                episode_buffer["observation.images.acoustic"] = acoustic_image_paths

                print(f"Added observation.images.acoustic with {len(acoustic_image_paths)} processed image paths to episode_buffer")
            except Exception as e:
                print(f"Error processing acoustic data from files: {e}")

    # Update metadata features if acoustic sensor data was processed and meta_info is provided
    if (flag_extra_sensors and extra_sensor_type and "acoustic" in extra_sensor_type and 
        "observation.images.acoustic" in episode_buffer and meta_info is not None):
        # Update the features to reflect the new acoustic sensor format
        print(meta_info["features"])
        if "acoustic" in meta_info["features"]:
            del meta_info["features"]["acoustic"]

        # Get image dimensions from the first processed acoustic image
        if acoustic_image_paths:
            first_img = cv2.imread(acoustic_image_paths[0])
            if first_img is not None:
                height, width, channels = first_img.shape
                meta_info["features"]["observation.images.acoustic"] = {
                    "dtype": "video", 
                    "shape": (height, width, channels), 
                    "names": ["height", "width", "channels"],
                    "info": None,
                }
            else:
                # Fallback if image can't be read
                meta_info["features"]["observation.images.acoustic"] = {
                    "dtype": "image", 
                    "shape": None, 
                    "names": None,
                    "info": None,
                }
        else:
            # Fallback if no images were processed
            meta_info["features"]["observation.images.acoustic"] = {
                "dtype": "image", 
                "shape": None, 
                "names": None,
                "info": None,
            }
        print(meta_info["features"])
        print("Updated metadata features: removed 'acoustic', added 'observation.images.acoustic' as image type")

    return episode_buffer, hf_dataset


def handle_thermal_sensor_data(episode_buffer: dict, hf_dataset: datasets.Dataset, hf_features: datasets.Features, 
                              flag_extra_sensors: bool, extra_sensor_type: list[str], meta_info: dict = None, synthesize=False, masks: np.ndarray = None) -> tuple[dict, datasets.Dataset]:
    """
    Handle thermal sensor data processing - only updates metadata for thermal sensor images.
    
    Args:
        episode_buffer (dict): The episode buffer containing frame data
        hf_dataset (datasets.Dataset): The HuggingFace dataset
        hf_features (datasets.Features): Current HuggingFace features
        flag_extra_sensors (bool): Flag indicating whether extra sensors are used
        extra_sensor_type (list[str]): List of extra sensor types to handle
        meta_info (dict, optional): Metadata info dictionary to update features
        
    Returns:
        tuple[dict, datasets.Dataset]: Updated episode_buffer and hf_dataset
    """
    # Handle extra sensors - specifically thermal sensor
    if flag_extra_sensors and extra_sensor_type and "thermal" in extra_sensor_type:
        print('')
        print('thermal sensor detected, processing thermal metadata...')
        thermal_image_paths = []  # Initialize for metadata processing
        
        if "observation.images.thermal" in episode_buffer:
            thermal_paths = episode_buffer["observation.images.thermal"]
            print(f"{len(thermal_paths)} thermal paths found in episode_buffer")
            
            # Check if paths contain .png files, if not search for them
            has_png_files = any(path.endswith('.png') for path in thermal_paths)
            
            if has_png_files:
                # If paths already contain PNG files, use them as-is
                thermal_image_paths = thermal_paths
                print(f"Using existing PNG paths: {len(thermal_image_paths)} thermal PNG files")
                if synthesize and masks is not None:
                    # Overlay thermal images on RGB frames using masks
                    top_rgb_paths = episode_buffer["observation.images.top"]

                    def handle_one(idx_path):
                        idx, path = idx_path
                        track_masks = masks[idx]
                        path = Path(path)
                        thermal_img = cv2.imread(path.as_posix())
                        frame = cv2.imread(top_rgb_paths[idx])

                        overlaid = overlay_depth_or_thermal(thermal_img, frame, track_masks, img_type='thermal')
                        out_path = path.with_suffix('.png')
                        cv2.imwrite(out_path.as_posix(), overlaid)
                        return out_path.as_posix()
                    
                    # -------- run in parallel ---------
                    with ThreadPoolExecutor() as pool:          # swap to ProcessPoolExecutor if Python-heavy
                        thermal_image_paths = list(pool.map(handle_one,
                                                        enumerate(thermal_image_paths)))
            else:
                # Clear the list and search for all PNG files
                thermal_image_paths = []
                for path in thermal_paths:
                    path_obj = Path(path)
                    if path_obj.is_dir():
                        png_files = list(path_obj.glob('*.png'))
                        thermal_image_paths.extend([str(f) for f in png_files])
                    elif path_obj.is_file():
                        # If it's a file but not PNG, look in its directory
                        png_files = list(path_obj.parent.glob('*.png'))
                        thermal_image_paths.extend([str(f) for f in png_files])
                print(f"Found {len(thermal_image_paths)} thermal PNG files")
            
            # Update episode buffer with PNG file paths
            episode_buffer["observation.images.thermal"] = thermal_image_paths

    # Update metadata features if thermal sensor data was processed and meta_info is provided
    if (flag_extra_sensors and extra_sensor_type and "thermal" in extra_sensor_type and 
        "observation.images.thermal" in episode_buffer and meta_info is not None):
        # Update the features to reflect the new thermal sensor format
        print(meta_info["features"])
        if "thermal" in meta_info["features"]:
            del meta_info["features"]["thermal"]
        
        # Get image dimensions from the first thermal image
        if thermal_image_paths:
            first_img = cv2.imread(thermal_image_paths[0])
            if first_img is not None:
                height, width, channels = first_img.shape
                meta_info["features"]["observation.images.thermal"] = {
                    "dtype": "video", 
                    "shape": (height, width, channels), 
                    "names": ["height", "width", "channels"],
                    "info": None,
                }
            else:
                # Fallback if image can't be read
                meta_info["features"]["observation.images.thermal"] = {
                    "dtype": "video", 
                    "shape": None, 
                    "names": None,
                    "info": None,
                }
        else:
            # Fallback if no images were processed
            meta_info["features"]["observation.images.thermal"] = {
                "dtype": "video", 
                "shape": None, 
                "names": None,
                "info": None,
            }
        print(meta_info["features"])
        print("Updated metadata features: removed 'thermal', added 'observation.images.thermal' as video type")

    return episode_buffer, hf_dataset


def handle_depth_sensor_data(episode_buffer: dict, hf_dataset: datasets.Dataset, hf_features: datasets.Features, 
                            flag_extra_sensors: bool, extra_sensor_type: list[str], meta_info: dict = None, crop: bool = False, synthesize: bool =False, masks: np.ndarray = None) -> tuple[dict, datasets.Dataset]:
    """
    Handle depth sensor data processing - only updates metadata for depth sensor images.
    
    Args:
        episode_buffer (dict): The episode buffer containing frame data
        hf_dataset (datasets.Dataset): The HuggingFace dataset
        hf_features (datasets.Features): Current HuggingFace features
        flag_extra_sensors (bool): Flag indicating whether extra sensors are used
        extra_sensor_type (list[str]): List of extra sensor types to handle
        meta_info (dict, optional): Metadata info dictionary to update features
        
    Returns:
        tuple[dict, datasets.Dataset]: Updated episode_buffer and hf_dataset
    """
    # Handle extra sensors - specifically depth sensor
    if flag_extra_sensors and extra_sensor_type and "depth" in extra_sensor_type:
        print('')
        print('depth sensor detected, processing depth metadata...')
        depth_image_paths = []  # Initialize for metadata processing
        
        if "observation.images.depth" in episode_buffer:
            depth_paths = episode_buffer["observation.images.depth"]
            print(f"{len(depth_paths)} depth paths found in episode_buffer")
            
            # Check if paths contain .png files, if not search for them
            has_png_files = any(path.endswith('.png') for path in depth_paths)
            
            if has_png_files:
                # If paths already contain PNG files, use them as-is
                depth_image_paths = depth_paths
                print(f"Using existing PNG paths: {len(depth_image_paths)} depth PNG files")
                if crop:
                    top_rgb_paths = episode_buffer["observation.images.top"]
                    # depth_image_paths = [path.replace("png", '.npy') for path in depth_image_paths]
                    h0, w0 = cv2.imread(depth_image_paths[0]).shape[:2]
                    x0, y0 = int(0.19 * w0), int(0.03 * h0)
                    x1, y1 = w0, int(0.83 * h0)
                    def fast_crop(path) -> None:
                        idx, path = path
                        if masks is not None:
                            track_masks = masks[idx]
                        img = cv2.imread(path)                  # BGR
                        if img is None:
                            print(f"bad read: {path}")
                            return
                        crop = img[y0:y1, x0:x1]
                        depth_img = cv2.flip(crop, 1) 
                        if not synthesize:
                            cv2.imwrite(path, depth_img)
                        else:
                            top_img = cv2.imread(top_rgb_paths[idx])
                            # Overlay thermal images on RGB frames using mask:
                            overlaid = overlay_depth_or_thermal(depth_img, top_img, track_masks, img_type='depth')
                            cv2.imwrite(path, overlaid)
                    
                    # --- fire-and-forget crop on a thread pool --------------------------
                    with ThreadPoolExecutor() as pool:
                        list(pool.map(fast_crop, enumerate(depth_image_paths)))
            else:
                # Clear the list and search for all PNG files
                depth_image_paths = []
                for path in depth_paths:
                    path_obj = Path(path)
                    if path_obj.is_dir():
                        png_files = list(path_obj.glob('*.png'))
                        depth_image_paths.extend([str(f) for f in png_files])
                    elif path_obj.is_file():
                        # If it's a file but not PNG, look in its directory
                        png_files = list(path_obj.parent.glob('*.png'))
                        depth_image_paths.extend([str(f) for f in png_files])
                print(f"Found {len(depth_image_paths)} depth PNG files")
            
            # Update episode buffer with PNG file paths
            episode_buffer["observation.images.depth"] = depth_image_paths

    # Update metadata features if depth sensor data was processed and meta_info is provided
    if (flag_extra_sensors and extra_sensor_type and "depth" in extra_sensor_type and 
        "observation.images.depth" in episode_buffer and meta_info is not None):
        # Update the features to reflect the new depth sensor format
        print(meta_info["features"])
        if "depth" in meta_info["features"]:
            del meta_info["features"]["depth"]
        
        # Get image dimensions from the first depth image
        if depth_image_paths:
            first_img = cv2.imread(depth_image_paths[0])
            if first_img is not None:
                height, width, channels = first_img.shape
                meta_info["features"]["observation.images.depth"] = {
                    "dtype": "video", 
                    "shape": (height, width, channels), 
                    "names": ["height", "width", "channels"],
                    "info": None,
                }
            else:
                # Fallback if image can't be read
                meta_info["features"]["observation.images.depth"] = {
                    "dtype": "video", 
                    "shape": None, 
                    "names": None,
                    "info": None,
                }
        else:
            # Fallback if no images were processed
            meta_info["features"]["observation.images.depth"] = {
                "dtype": "video", 
                "shape": None, 
                "names": None,
                "info": None,
            }
        print(meta_info["features"])
        print("Updated metadata features: removed 'depth', added 'observation.images.depth' as video type")

    return episode_buffer, hf_dataset

def read_png_ihdr(path):
    with open(path, "rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            return None  # not a PNG
        length = struct.unpack(">I", f.read(4))[0]
        chunk_type = f.read(4)
        if chunk_type != b'IHDR' or length != 13:
            return None
        ihdr = f.read(13)
        width, height = struct.unpack(">II", ihdr[:8])
        return int(width), int(height)

def crop_or_zero_bottom_band(img_bgr, action="zero", var_thresh=2.0, min_band=4):
    """
    action: "crop" to remove low-variance gray band, or "zero" to zero-fill it.
    var_thresh: per-row variance threshold below which a row is considered 'flat/gray'
    min_band: require at least this many consecutive flat rows at the bottom to act
    """
    h, w = img_bgr.shape[:2]
    # Compute per-row variance (on luminance)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    row_vars = gray.var(axis=1)

    # Find how many rows from bottom are 'flat'
    flat = row_vars < var_thresh
    run = 0
    for i in range(h-1, -1, -1):
        if flat[i]:
            run += 1
        else:
            break

    if run >= min_band:
        if action == "crop":
            return img_bgr[:h-run, ...]
        elif action == "zero":
            img_bgr[h-run:, ...] = 0
            return img_bgr

    return img_bgr  # nothing to do

# 4) If the image is truly truncated (fewer rows than intended), pad zeros to the intended height
def pad_to_intended_height(img_bgr, intended_hw):
    if intended_hw is None:
        return img_bgr
    intended_w, intended_h = intended_hw
    h, w = img_bgr.shape[:2]
    if w != intended_w or h >= intended_h:
        # Only pad if width matches and we're short on rows
        return img_bgr
    ch = img_bgr.shape[2] if img_bgr.ndim == 3 else 1
    pad = np.zeros((intended_h - h, w, ch), dtype=img_bgr.dtype)
    return np.vstack([img_bgr, pad])

def safe_png_read(fname, intended_hw):
    img_bgr = cv2.imread(fname, cv2.IMREAD_COLOR)
    if img_bgr is not None and intended_hw is None:
        intended_hw = read_png_ihdr(fname)
        return img_bgr, intended_hw
    elif img_bgr is not None:
        return img_bgr
    else:
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        with open(fname, "rb") as f:
            data = f.read()
        pil_img = Image.open(io.BytesIO(data))
        pil_img.load()  # force load now (honors LOAD_TRUNCATED_IMAGES)

        # Convert to BGR (like cv2.imread) if RGB; keep alpha if present
        if pil_img.mode in ["RGB", "RGBA"]:
            arr = np.array(pil_img)
            if arr.ndim == 3 and arr.shape[2] == 4:
                # RGBA -> BGRA
                arr = arr[:, :, [2,1,0,3]]
            elif arr.ndim == 3 and arr.shape[2] == 3:
                # RGB -> BGR
                arr = arr[:, :, ::-1]
        else:
            # Convert other modes (L, P, etc.) to BGR
            pil_rgb = pil_img.convert("RGB")
            arr = np.array(pil_rgb)[:, :, ::-1]
        img_bgr = pad_to_intended_height(arr, intended_hw)
        cv2.imwrite(fname, img_bgr)
        return img_bgr

def enlarge_mask(mask: np.ndarray) -> np.ndarray:
    """
    During segmentation, only the pad area is segmented, so we need to enlarge the mask to cover the range as the cropped RGB
    """
    assert mask.shape == (508, 1017), f"Expected mask shape (508, 1017), got {mask.shape}"
    mask_bg = np.zeros((843, 1133), dtype=mask.dtype)
    y0, y1, x0, x1, sy0, sx0 = 10, 518, 38, 1055, 0, 0,
    mask_bg[y0:y1, x0:x1] = mask[sy0:sy0+(y1-y0), sx0:sx0+(x1-x0)]
    return mask_bg

def synthesize_mask_for_sensors(episode_buffer: dict, masks: np.ndarray = None, prompt='red drink') -> None:
    if "observation.images.top" in episode_buffer:
        top_paths = episode_buffer["observation.images.top"]
        bgr = cv2.imread(top_paths[0], cv2.IMREAD_COLOR)
        seg_bgr = rotate_and_crop_cv2(bgr, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55)
        bg_bgr  = rotate_and_crop_cv2(bgr, angle=0, x0_rel=0.18, x1_rel=0.77, y0_rel=0.07, y1_rel=0.85)

        # offsets computed from the ORIGINAL full image size (cv2 is HxW)
        H_full, W_full = bgr.shape[:2]
        x0_s, y0_s = 0.20, 0.08
        x0_b, y0_b = 0.18, 0.07
        off_x = int((x0_s - x0_b) * W_full)
        off_y = int((y0_s - y0_b) * H_full)

        mh, mw = seg_bgr.shape[:2]
        bh, bw = bg_bgr.shape[:2]
        intended_hw = None

        if masks is None:
            masks = np.zeros((len(top_paths), bh, bw), dtype=bool)
            session_id = start_session(prompt=prompt, detection_interval=20, device="cuda")
            print(f"Started session {session_id}")
            for idx, fname in enumerate(top_paths):
                if intended_hw is None:
                    img_bgr, intended_hw = safe_png_read(fname, None)
                else:
                    img_bgr = safe_png_read(fname, intended_hw)
                seg_bgr = rotate_and_crop_cv2(img_bgr, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55)
                seg_rgb = cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2RGB)
                # frame_idx, mask, meta = send_frame(session_id, seg_rgb, want_meta=True)
                mask = send_frame_npy(session_id, seg_rgb)
                mask_bg = np.zeros((bh, bw), dtype=mask.dtype)
                y0 = max(0, off_y); x0 = max(0, off_x)
                y1 = min(bh, off_y + mh); x1 = min(bw, off_x + mw)
                sy0 = max(0, -off_y); sx0 = max(0, -off_x)
                if (y1 > y0) and (x1 > x0):
                    mask_bg[y0:y1, x0:x1] = mask[sy0:sy0+(y1-y0), sx0:sx0+(x1-x0)]
                masks[idx] = mask_bg
                print(f"frame {idx+1}/{len(top_paths)} processed, mask: {np.sum(mask_bg)} pixels")
                # print(f"Processed frame {idx+1}/{len(top_paths)}: mask shape {mask_bg.shape}")
            end_session(session_id)
            print(f"Session {session_id} ended, masks synthesized for {len(top_paths)} frames.")
    return masks

def handle_top_camera_data(episode_buffer: dict, hf_dataset: datasets.Dataset, hf_features: datasets.Features, 
                            flag_extra_sensors: bool, extra_sensor_type: list[str], meta_info: dict = None) -> tuple[dict, datasets.Dataset]:
    """
    Handle top camera data processing - crop and update metadata for top camera images.
    
    Args:
        episode_buffer (dict): The episode buffer containing frame data
        hf_dataset (datasets.Dataset): The HuggingFace dataset
        hf_features (datasets.Features): Current HuggingFace features
        flag_extra_sensors (bool): Flag indicating whether extra sensors are used
        extra_sensor_type (list[str]): List of extra sensor types to handle
        meta_info (dict, optional): Metadata info dictionary to update features
        
    Returns:
        tuple[dict, datasets.Dataset]: Updated episode_buffer and hf_dataset
    """
    
    if "observation.images.top" in episode_buffer:
        top_paths = episode_buffer["observation.images.top"]
        print(f"{len(top_paths)} top camera paths found in episode_buffer")
        
        # Check if paths contain .png files, if not search for them
        has_png_files = any(path.endswith('.png') for path in top_paths)
        
        if has_png_files:
            # If paths already contain PNG files, use them as-is
            top_image_paths = top_paths
            h0, w0 = cv2.imread(top_image_paths[0]).shape[:2]
            x0, y0 = int(0.18 * w0), int(0.07 * h0)
            x1, y1 = int(0.77 * w0), int(0.85 * h0)
            def fast_crop(path) -> None:
                img = cv2.imread(path)                  # BGR
                if img is None:
                    print(f"bad read: {path}")
                    return
                crop = img[y0:y1, x0:x1]
                cv2.imwrite(path, crop)
            with ThreadPoolExecutor() as pool:
                list(pool.map(fast_crop, top_image_paths))
        
        # Update episode buffer with PNG file paths
        episode_buffer["observation.images.top"] = top_image_paths

    # Update metadata features if depth sensor data was processed and meta_info is provided
    if "observation.images.top" in episode_buffer and meta_info is not None:
        # Update the features to reflect the new depth sensor format
        print(meta_info["features"])
        if "top" in meta_info["features"]:
            del meta_info["features"]["top"]
        
        # Get image dimensions from the first depth image
        if top_image_paths:
            first_img = cv2.imread(top_image_paths[0])
            if first_img is not None:
                height, width, channels = first_img.shape
                meta_info["features"]["observation.images.top"] = {
                    "dtype": "video", 
                    "shape": (height, width, channels), 
                    "names": ["height", "width", "channels"],
                    "info": None,
                }
            else:
                # Fallback if image can't be read
                meta_info["features"]["observation.images.top"] = {
                    "dtype": "video", 
                    "shape": None, 
                    "names": None,
                    "info": None,
                }
        else:
            # Fallback if no images were processed
            meta_info["features"]["observation.images.top"] = {
                "dtype": "video", 
                "shape": None, 
                "names": None,
                "info": None,
            }
        print(meta_info["features"])
        print("Updated metadata features: removed 'top', added 'observation.images.top' as video type")
    return episode_buffer, hf_dataset


def copy_npy_files_to_video_folders(root_path: Path, episode_index: int, sensor_types: list[str], 
                                   chunks_size: int = 1000, flag_extra_sensors: bool = False) -> None:
    """
    Copy individual NPY files for radar, radar_arm, depth, and thermal sensors to their corresponding video folders.
    This function preserves the original NPY files in their original locations and creates copies in video folders.
    
    Args:
        root_path (Path): Root path of the dataset
        episode_index (int): Current episode index
        sensor_types (list[str]): List of extra sensor types to handle
        chunks_size (int): Size of episode chunks for folder organization
        flag_extra_sensors (bool): Flag indicating whether extra sensors are used
    """
    if not flag_extra_sensors or not sensor_types:
        return
    
    print(f"Copying individual NPY files for episode {episode_index} to video folders...")
    
    # Mapping of sensor types to their video folder names
    sensor_mappings = {
        'radar': 'observation.images.radar',
        'radar_arm': 'observation.images.radar_arm',
        'depth': 'observation.images.depth',
        'thermal': 'observation.images.thermal'
    }
    
    # Get episode chunk for video folder structure
    episode_chunk = episode_index // chunks_size
    
    # Look for NPY files in the images directory for this episode
    images_dir = root_path / "images"
    if not images_dir.exists():
        print(f"Images directory {images_dir} does not exist, skipping NPY file copying")
        return
    
    for sensor_type in sensor_types:
        if sensor_type not in sensor_mappings:
            continue
            
        video_folder = sensor_mappings[sensor_type]
        
        print(f"Processing {sensor_type} sensor NPY files for episode {episode_index}...")
        
        # Create video folder structure
        video_dir = root_path / "videos" / f"chunk-{episode_chunk:03d}" / video_folder / f"episode_{episode_index:06d}"
        video_dir.mkdir(parents=True, exist_ok=True)
        
        # Look for NPY files in the sensor-specific image directory
        sensor_image_dir = images_dir / video_folder / f"episode_{episode_index:06d}"
        
        npy_files_copied = 0
        if sensor_image_dir.exists():
            # Find all NPY files in the sensor directory
            npy_files = list(sensor_image_dir.glob('*.npy'))
            
            for npy_file in npy_files:
                # Create individual NPY file name based on frame index
                frame_match = npy_file.stem.split('_')[-1] if '_' in npy_file.stem else npy_file.stem
                if frame_match.isdigit():
                    dest_npy_name = f"frame_{int(frame_match):06d}.npy"
                else:
                    dest_npy_name = npy_file.name
                dest_npy_path = video_dir / dest_npy_name
                
                try:
                    # Copy individual NPY file (preserving original)
                    shutil.copy2(npy_file, dest_npy_path)
                    npy_files_copied += 1
                except Exception as e:
                    print(f"Error copying {npy_file} to {dest_npy_path}: {e}")
        
        # Also check for NPY files directly in episode directory (alternative structure)
        episode_dir = images_dir / f"episode_{episode_index:06d}"
        if episode_dir.exists():
            sensor_npy_files = list(episode_dir.glob(f'{sensor_type}*.npy'))
            sensor_npy_files.extend(list(episode_dir.glob(f'*{sensor_type}*.npy')))
            
            for npy_file in sensor_npy_files:
                # Create descriptive NPY file name
                dest_npy_name = f"{sensor_type}_{npy_file.name}"
                dest_npy_path = video_dir / dest_npy_name
                
                try:
                    # Copy individual NPY file (preserving original)
                    shutil.copy2(npy_file, dest_npy_path)
                    npy_files_copied += 1
                except Exception as e:
                    print(f"Error copying {npy_file} to {dest_npy_path}: {e}")
        
        if npy_files_copied > 0:
            print(f"Successfully copied {npy_files_copied} individual NPY files for {sensor_type} sensor to {video_dir}")
        else:
            print(f"No individual NPY files found for {sensor_type} sensor in episode {episode_index}")
    
    print("Finished copying individual NPY files to video folders (originals preserved)")
