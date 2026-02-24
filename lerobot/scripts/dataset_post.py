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

"""
Script to post-process LeRobot dataset folders.

This script supports six modes:

1. MERGE MODE: Merge multiple dataset folders by:
   - Copying and renaming parquet files in data folder according to the order
   - Copying and renaming mp4 files in videos folder according to the order  
   - In meta folder:
     * tasks.jsonl: merge unique tasks and assign proper task indices
     * info.json: merge specified items and update counts
     * episodes.jsonl and episodes_stats.jsonl: merge and reorder
   - Automatically fixes count values in episodes_stats.jsonl to reflect actual frame counts
   - Automatically fixes index, episode_index, and task_index columns during merge
   - Handles different task indices by assigning unique indices to different tasks

2. AUDIO MODE: Create audio videos from top video folder:
   - Copy top videos to a new audio folder
   - Update info.json and episodes_stats.jsonl to include audio modality

3. ACOUSTIC MODE: Rename acoustic videos to audio videos:
   - Rename existing acoustic video folders to audio
   - Update info.json and episodes_stats.jsonl to reflect the rename

4. ANALYSIS MODE: Analyze parquet files in a dataset folder:
   - Shows total number of parquet files and episodes
   - Displays episode lengths and statistics  
   - Lists column names in the dataset

5. FIX MODE: Fix timestamp values in parquet files:
   - Reads FPS from meta/info.json
   - Updates timestamp column using formula: (1/FPS + 0.01) * frame_index
   - Preserves all other data intact

6. SLICE MODE: Slice dataset to include only the first N episodes:
   - Copy only first N episodes from data and videos folders
   - Slice episodes.jsonl and episodes_stats.jsonl to first N episodes
   - Keep tasks.jsonl unchanged
   - Update info.json counts accordingly

7. AUDIO FIX MODE: Fix audio video dimensions:
   - Check all videos in observation.images.audio folders
   - Resize videos that don't match [3, 842, 1132] dimensions
   - Report video indices that were resized

8. SHORTEN MODE: Shorten dataset by removing initial static frames:
   - Analyze all parquet files to detect when significant movement begins
   - Remove frames before movement starts from parquet files and videos
   - Update meta files with new frame counts
   - Significantly reduces dataset size by discarding static initialization phases

Usage:
    # Merge mode - merge multiple datasets
    python lerobot/scripts/dataset_post.py merge \
        --input_folder_list /path/to/first/dataset /path/to/second/dataset /path/to/third/dataset \
        --output_folder /path/to/merged/dataset
    
    # Audio mode  
    python lerobot/scripts/dataset_post.py audio \
        --input_folder /path/to/input/dataset \
        --output_folder /path/to/output/dataset
    
    # Acoustic mode
    python lerobot/scripts/dataset_post.py acoustic \
        --input_folder /path/to/input/dataset \
        --output_folder /path/to/output/dataset
    
    # Acoustic mode (in-place modification)
    python lerobot/scripts/dataset_post.py acoustic \
        --input_folder /path/to/dataset
    
    # Analysis mode
    python lerobot/scripts/dataset_post.py analysis \
        --input_folder /path/to/dataset
    
    # Fix mode
    python lerobot/scripts/dataset_post.py fix \
        --input_folder /path/to/input/dataset \
        --output_folder /path/to/output/dataset
    
    # Slice mode
    python lerobot/scripts/dataset_post.py slice \
        --input_folder /path/to/input/dataset \
        --output_folder /path/to/output/dataset \
        --num_episodes 50
    
    # Audio fix mode
    python lerobot/scripts/dataset_post.py audiofix \
        --input_folder /path/to/dataset
    
    # Shorten mode
    python lerobot/scripts/dataset_post.py shorten \
        --input_folder /path/to/input/dataset \
        --output_folder /path/to/shortened/dataset
"""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Any

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import mediapy as mp
    MEDIAPY_AVAILABLE = True
except ImportError:
    MEDIAPY_AVAILABLE = False


def load_json(file_path: Path) -> Dict[str, Any]:
    """Load JSON file."""
    with open(file_path, 'r') as f:
        return json.load(f)


def save_json(data: Dict[str, Any], file_path: Path) -> None:
    """Save data to JSON file."""
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)


def load_jsonl(file_path: Path) -> List[Dict[str, Any]]:
    """Load JSONL file."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict[str, Any]], file_path: Path) -> None:
    """Save data to JSONL file."""
    with open(file_path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')


def fix_count_values(stats_dict: Dict[str, Any]) -> None:
    """Fix count values in statistics to reflect actual frame counts instead of hardcoded 100."""
    # Get the actual frame count from a reliable source (like timestamp or action count)
    actual_count = None
    for key in ["timestamp", "action", "frame_index"]:
        if key in stats_dict and "count" in stats_dict[key]:
            actual_count = stats_dict[key]["count"][0]
            break
    
    if actual_count is None:
        return  # Can't determine actual count
    
    # Fix count values for image observations
    for key in stats_dict:
        if key.startswith("observation.images."):
            if "count" in stats_dict[key]:
                stats_dict[key]["count"] = [actual_count]


def fix_count_values_with_index_info(stats_dict: Dict[str, Any], start_index: int, end_index: int, episode_length: int) -> None:
    """Fix count values and index statistics in episode stats."""
    # First apply the standard count fixes
    fix_count_values(stats_dict)
    
    # Fix the index column statistics to reflect the global continuous indexing
    if "index" in stats_dict:
        stats_dict["index"]["min"] = [start_index]
        stats_dict["index"]["max"] = [end_index]
        stats_dict["index"]["mean"] = [(start_index + end_index) / 2.0]
        stats_dict["index"]["count"] = [episode_length]
        # Calculate standard deviation for continuous index range
        if episode_length > 1:
            stats_dict["index"]["std"] = [episode_length / (2 * (3**0.5))]  # Approximation for uniform distribution
        else:
            stats_dict["index"]["std"] = [0.0]


def trim_video_with_mediapy(input_video_path: Path, output_video_path: Path, start_frame: int) -> bool:
    """
    Trim video using mediapy for precise frame-level control.
    
    Args:
        input_video_path: Path to input video file
        output_video_path: Path to output video file  
        start_frame: Frame index to start from (0-based)
        
    Returns:
        bool: True if successful, False otherwise
    """
    if not MEDIAPY_AVAILABLE:
        print("Warning: mediapy not available, falling back to copying original video")
        return False
        
    try:
        import mediapy as mp
        
        # Read the video
        video_frames = mp.read_video(str(input_video_path))
        
        # Check if start_frame is valid
        if start_frame >= len(video_frames):
            print(f"Warning: start_frame {start_frame} >= video length {len(video_frames)}, copying original")
            return False
            
        if start_frame <= 0:
            print(f"Warning: start_frame {start_frame} <= 0, copying original")
            return False
            
        # Trim the video by slicing frames
        trimmed_frames = video_frames[start_frame:]
        
        # Write the trimmed video
        # Get original video metadata for FPS and codec
        if CV2_AVAILABLE:
            import cv2
            cap = cv2.VideoCapture(str(input_video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 30.0
            
            # Get codec information
            fourcc = cap.get(cv2.CAP_PROP_FOURCC)
            codec_name = "".join([chr((int(fourcc) >> 8 * i) & 0xFF) for i in range(4)]) if fourcc != 0 else "unknown"
            
            cap.release()
            print(f"Original video codec: {codec_name} (fourcc: {int(fourcc)})")
            
            # Always preserve original codec when possible
            if codec_name.strip() and codec_name.strip() != "unknown":
                try:
                    # Use OpenCV to write with original codec to preserve format
                    output_path_str = str(output_video_path)
                    
                    # Use the original fourcc value directly
                    fourcc_writer = int(fourcc)
                    height, width = trimmed_frames[0].shape[:2]
                    
                    out = cv2.VideoWriter(output_path_str, fourcc_writer, fps, (width, height))
                    
                    if out.isOpened():
                        for frame in trimmed_frames:
                            # Convert RGB to BGR for OpenCV
                            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                            out.write(frame_bgr)
                        
                        out.release()
                        print(f"Preserved original codec '{codec_name}' in output video")
                    else:
                        print(f"Failed to open VideoWriter with original codec '{codec_name}', falling back to MediaPy")
                        # Fallback to MediaPy
                        mp.write_video(str(output_video_path), trimmed_frames, fps=fps)
                        print(f"Used MediaPy default codec (H.264) for output video")
                except Exception as e:
                    print(f"Error preserving original codec '{codec_name}': {e}, falling back to MediaPy")
                    # Fallback to MediaPy
                    mp.write_video(str(output_video_path), trimmed_frames, fps=fps)
                    print(f"Used MediaPy default codec (H.264) for output video")
            else:
                # Use MediaPy for unknown codecs
                mp.write_video(str(output_video_path), trimmed_frames, fps=fps)
                print(f"Used MediaPy default codec (H.264) for unknown codec")
        else:
            fps = 30.0  # Default FPS if cv2 not available
            codec_name = "unknown"
            # Fallback to MediaPy
            mp.write_video(str(output_video_path), trimmed_frames, fps=fps)
            print("Used MediaPy default codec (cv2 not available)")
        
        print(f"Successfully trimmed video: {len(video_frames)} -> {len(trimmed_frames)} frames (removed {start_frame} frames)")
        return True
        
    except Exception as e:
        print(f"Error trimming video with mediapy: {e}")
        return False


def copy_and_rename_parquet_files(input_folder_list: List[Path], output_folder: Path) -> Dict[str, int]:
    """Copy and rename parquet files from data folders with proper index handling."""
    print("Copying and renaming parquet files...")
    
    if not PANDAS_AVAILABLE:
        print("ERROR: pandas is required for parquet processing. Please install it with: pip install pandas")
        return
    
    output_data_dir = output_folder / "data"
    output_data_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all parquet files from all folders
    all_parquet_files = []
    for folder_idx, input_folder in enumerate(input_folder_list):
        parquet_files = list((input_folder / "data").rglob("*.parquet"))
        
        # Sort files by episode index within each folder
        def get_episode_index(file_path):
            filename = file_path.stem
            # Extract episode index from filename like "episode_000075.parquet"
            return int(filename.split('_')[-1])
        
        parquet_files.sort(key=get_episode_index)
        
        # Store with folder index for tracking
        for file_path in parquet_files:
            episode_idx = get_episode_index(file_path)
            all_parquet_files.append((episode_idx, file_path, folder_idx))
    
    # Sort all files by folder index first, then by episode index within folder
    all_parquet_files.sort(key=lambda x: (x[2], x[0]))  # (folder_idx, episode_idx)
    
    # Check task indices and task content from all datasets
    all_unique_tasks = {}  # task_content -> new_task_index
    task_info_list = []
    
    for folder_idx, input_folder in enumerate(input_folder_list):
        # Get all tasks from meta/tasks.jsonl for this dataset
        tasks_file = input_folder / "meta" / "tasks.jsonl"
        dataset_tasks = []
        
        if tasks_file.exists():
            try:
                tasks = load_jsonl(tasks_file)
                for task in tasks:
                    task_content = task.get('task', '')
                    if task_content and task_content not in all_unique_tasks:
                        # Assign new task index for this unique task
                        all_unique_tasks[task_content] = len(all_unique_tasks)
                    dataset_tasks.append(task_content)
            except Exception:
                pass
        
        task_info_list.append({
            'folder_idx': folder_idx,
            'dataset_tasks': dataset_tasks,
            'input_folder': input_folder
        })
        
        print(f"Dataset {folder_idx + 1}: found {len(dataset_tasks)} tasks")
        for i, task in enumerate(dataset_tasks[:3]):  # Show first 3 tasks
            print(f"  Task {i}: '{task[:50]}{'...' if len(task) > 50 else ''}'")
        if len(dataset_tasks) > 3:
            print(f"  ... and {len(dataset_tasks) - 3} more tasks")
    
    print(f"\nTotal unique tasks found across all datasets: {len(all_unique_tasks)}")
    for task_content, task_idx in sorted(all_unique_tasks.items(), key=lambda x: x[1]):
        print(f"  Task {task_idx}: '{task_content[:50]}{'...' if len(task_content) > 50 else ''}'")
    
    # Now we need to map each episode to its correct task index
    # We'll do this by reading the task_index from parquet files and mapping to new indices
    # Now we need to map each episode to its correct task index
    # We'll do this by reading the task_index from parquet files and mapping to new indices
    
    # Create task mapping for each dataset: old_task_index -> new_task_index
    dataset_task_mappings = []
    for folder_idx, input_folder in enumerate(input_folder_list):
        tasks_file = input_folder / "meta" / "tasks.jsonl"
        task_mapping = {}
        
        if tasks_file.exists():
            try:
                tasks = load_jsonl(tasks_file)
                for task in tasks:
                    old_task_index = task.get('task_index', 0)
                    task_content = task.get('task', '')
                    if task_content in all_unique_tasks:
                        new_task_index = all_unique_tasks[task_content]
                        task_mapping[old_task_index] = new_task_index
            except Exception:
                pass
        
        dataset_task_mappings.append(task_mapping)
        print(f"Dataset {folder_idx + 1} task mapping: {task_mapping}")
    
    # Process files with proper reindexing
    current_global_index = 0
    new_episode_idx = 0
    
    for original_episode_idx, file_path, folder_idx in all_parquet_files:
        try:
            # Read the original file
            df = pd.read_parquet(file_path)
            episode_length = len(df)
            
            # Get task index mapping for this folder
            task_mapping = dataset_task_mappings[folder_idx]
            
            # Fix indices
            if 'index' in df.columns:
                df['index'] = range(current_global_index, current_global_index + episode_length)
            
            if 'episode_index' in df.columns:
                df['episode_index'] = new_episode_idx
            
            # Map old task_index to new task_index
            if 'task_index' in df.columns and task_mapping:
                old_task_index = df['task_index'].iloc[0]
                if old_task_index in task_mapping:
                    new_task_index = task_mapping[old_task_index]
                    df['task_index'] = new_task_index
                else:
                    # Fallback: use folder index as task index
                    df['task_index'] = folder_idx
            
            # Save to output
            chunk_dir = output_data_dir / f"chunk-{new_episode_idx // 1000:03d}"
            chunk_dir.mkdir(exist_ok=True)
            
            new_filename = f"episode_{new_episode_idx:06d}.parquet"
            output_path = chunk_dir / new_filename
            
            df.to_parquet(output_path, index=False)
            
            # Create shortened path for display
            input_short = str(file_path).split('/')[-4:]  # Get last 4 parts of path
            output_short = str(output_path).split('/')[-4:]  # Get last 4 parts of path
            input_display = '/'.join(input_short).replace('episode_', '').replace('.parquet', '.parquet')
            output_display = '/'.join(output_short).replace('episode_', '').replace('.parquet', '.parquet')
            
            if new_episode_idx < 5 or new_episode_idx % 25 == 0:
                task_info = f", task: {df['task_index'].iloc[0] if 'task_index' in df.columns else 'N/A'}"
                print(f"{input_display} -> {output_display} (idx: {current_global_index}-{current_global_index + episode_length - 1}{task_info})")
            
            current_global_index += episode_length
            new_episode_idx += 1
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            # Fallback to simple copy
            chunk_dir = output_data_dir / f"chunk-{new_episode_idx // 1000:03d}"
            chunk_dir.mkdir(exist_ok=True)
            
            new_filename = f"episode_{new_episode_idx:06d}.parquet"
            output_path = chunk_dir / new_filename
            
            shutil.copy2(file_path, output_path)
            new_episode_idx += 1
    
    return {
        'total_episodes': new_episode_idx,
        'total_frames': current_global_index
    }


def copy_and_rename_video_files(input_folder_list: List[Path], output_folder: Path) -> Dict[str, int]:
    """Copy and rename video files from videos folders."""
    print("Copying and renaming video files...")
    
    output_videos_dir = output_folder / "videos"
    output_videos_dir.mkdir(parents=True, exist_ok=True)
    
    # Dictionary to store videos by type: {video_type: [(episode_idx, video_file, folder_idx), ...]}
    videos_by_type = {}
    
    # Process all input folders
    for folder_idx, input_folder in enumerate(input_folder_list):
        videos_dir = input_folder / "videos"
        
        if videos_dir.exists():
            for chunk_dir in sorted(videos_dir.iterdir()):
                if chunk_dir.is_dir():
                    for video_type_dir in chunk_dir.iterdir():
                        if video_type_dir.is_dir():
                            video_type = video_type_dir.name
                            if video_type not in videos_by_type:
                                videos_by_type[video_type] = []
                            
                            video_files = sorted(video_type_dir.glob("*.mp4"))
                            for video_file in video_files:
                                # Get episode index from filename
                                episode_idx = int(video_file.stem.split('_')[-1])
                                videos_by_type[video_type].append((episode_idx, video_file, folder_idx))
    
    # Process each video type separately
    for video_type, videos in videos_by_type.items():
        print(f"Processing video type: {video_type}")
        
        # Group videos by folder index
        videos_by_folder = {}
        for episode_idx, video_file, folder_idx in videos:
            if folder_idx not in videos_by_folder:
                videos_by_folder[folder_idx] = []
            videos_by_folder[folder_idx].append((episode_idx, video_file))
        
        # Sort videos within each folder and calculate adjustments
        all_videos_for_type = []
        episode_offset = 0
        
        for folder_idx in sorted(videos_by_folder.keys()):
            folder_videos = videos_by_folder[folder_idx]
            folder_videos.sort(key=lambda x: x[0])  # Sort by episode index
            
            # Calculate the minimum episode index in this folder
            min_episode_in_folder = min(v[0] for v in folder_videos) if folder_videos else 0
            
            # Adjust episode indices for this folder
            for episode_idx, video_file in folder_videos:
                adjusted_idx = episode_idx - min_episode_in_folder + episode_offset
                all_videos_for_type.append((adjusted_idx, video_file, folder_idx))
            
            # Update offset for next folder
            if folder_videos:
                max_episode_in_folder = max(v[0] for v in folder_videos)
                episode_offset += (max_episode_in_folder - min_episode_in_folder + 1)
        
        # Sort all videos by adjusted episode index
        all_videos_for_type.sort(key=lambda x: x[0])
        
        # Copy videos with sequential episode indices for this type
        for new_episode_idx, (original_episode_idx, video_file, folder_idx) in enumerate(all_videos_for_type):
            # Create output directory structure
            output_chunk_dir = output_videos_dir / f"chunk-{new_episode_idx // 1000:03d}"
            output_video_type_dir = output_chunk_dir / video_type
            output_video_type_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy with new name
            new_filename = f"episode_{new_episode_idx:06d}.mp4"
            output_path = output_video_type_dir / new_filename
            shutil.copy2(video_file, output_path)
            
            # Create shortened path for display
            input_parts = str(video_file).split('/')
            input_chunk = input_parts[-3]  # chunk-000
            input_video_type = video_type.replace('observation.images.', '')  # radar, arm, etc.
            input_episode = video_file.stem.replace('episode_', '')  # 000150 -> 0150
            input_display = f"{folder_idx + 1}/{input_chunk}/{input_video_type}/{input_episode}.mp4"
            
            # Create output display path  
            output_chunk = str(output_path).split('/')[-3]  # chunk-001
            output_video_type = video_type.replace('observation.images.', 'o')  # radar -> oradar, arm -> oarm, etc.
            output_episode = output_path.stem.replace('episode_', '')  # 001056 -> 1056
            output_display = f"total/{output_chunk}/{output_video_type}/{output_episode}.mp4"
            
            print(f"{input_display} -> {output_display}")
    
    # Calculate total videos processed and episode count
    total_videos_processed = sum(len(videos) for videos in videos_by_type.values())
    
    # Get the actual number of unique episodes processed
    all_episode_indices = set()
    for videos in videos_by_type.values():
        for adjusted_idx, _, _ in videos:
            all_episode_indices.add(adjusted_idx)
    
    unique_episodes_count = len(all_episode_indices)
    max_episode_processed = max(all_episode_indices) if all_episode_indices else 0
    
    print(f"Video processing summary:")
    print(f"  Video types found: {list(videos_by_type.keys())}")
    print(f"  Videos per type: {[len(videos) for videos in videos_by_type.values()]}")
    print(f"  Total videos: {total_videos_processed}")
    print(f"  Unique episodes: {unique_episodes_count}")
    print(f"  Max episode index: {max_episode_processed}")
    
    return {
        'total_videos': total_videos_processed,
        'total_episodes': unique_episodes_count,
        'max_episode_index': max_episode_processed,
        'video_types': list(videos_by_type.keys())
    }


def merge_meta_files(input_folder_list: List[Path], output_folder: Path, actual_counts: Dict[str, int]) -> None:
    """Merge meta files from multiple input folders."""
    print("Merging meta files...")
    
    output_meta_dir = output_folder / "meta"
    output_meta_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect ALL tasks from all datasets
    all_unique_tasks = {}  # task_content -> task_info
    task_index = 0
    
    for folder_idx, input_folder in enumerate(input_folder_list):
        tasks_file = input_folder / "meta" / "tasks.jsonl"
        
        if tasks_file.exists():
            try:
                tasks = load_jsonl(tasks_file)
                print(f"Dataset {folder_idx + 1}: found {len(tasks)} tasks")
                
                for task in tasks:
                    task_content = task.get('task', '')
                    if task_content and task_content not in all_unique_tasks:
                        # Assign new task index for this unique task
                        task_copy = task.copy()
                        task_copy['task_index'] = task_index
                        all_unique_tasks[task_content] = task_copy
                        task_index += 1
                        
            except Exception as e:
                print(f"Error reading tasks from {tasks_file}: {e}")
    
    # Save merged tasks.jsonl
    if all_unique_tasks:
        merged_tasks = list(all_unique_tasks.values())
        merged_tasks.sort(key=lambda x: x.get('task_index', 0))
        save_jsonl(merged_tasks, output_meta_dir / "tasks.jsonl")
        print(f"Merged tasks.jsonl with {len(merged_tasks)} unique tasks")
        
        # Print all tasks for verification
        for task in merged_tasks:
            task_content = task.get('task', '')
            task_idx = task.get('task_index', 0)
            print(f"  Task {task_idx}: '{task_content[:50]}{'...' if len(task_content) > 50 else ''}'")
    else:
        # Fallback: copy from first available folder
        for input_folder in input_folder_list:
            tasks_file = input_folder / "meta" / "tasks.jsonl"
            if tasks_file.exists():
                shutil.copy2(tasks_file, output_meta_dir / "tasks.jsonl")
                print("Copied tasks.jsonl from first available dataset")
                break
    
    # 2. Merge info.json - use actual counts from processing
    info_files = [folder / "meta" / "info.json" for folder in input_folder_list]
    available_info_files = [f for f in info_files if f.exists()]
    
    if available_info_files:
        # Load the first info file as base
        merged_info = load_json(available_info_files[0])
        
        # Use actual counts from video/parquet processing instead of metadata
        total_episodes = actual_counts.get('total_episodes', 0)
        total_frames = actual_counts.get('total_frames', 0)  # This should be passed from parquet processing
        total_videos = actual_counts.get('total_videos', 0)
        
        print(f"Using actual counts: episodes={total_episodes}, videos={total_videos}, frames={total_frames}")
        
        # Update merged info
        merged_info["total_episodes"] = total_episodes
        merged_info["total_frames"] = total_frames
        merged_info["total_videos"] = total_videos
        merged_info["total_tasks"] = len(all_unique_tasks) if all_unique_tasks else len(input_folder_list)
        
        # Update total_chunks based on new total_episodes
        chunks_size = merged_info.get("chunks_size", 1000)
        merged_info["total_chunks"] = (total_episodes - 1) // chunks_size + 1
        
        # Update splits
        merged_info["splits"] = {
            "train": f"0:{total_episodes}"
        }
        
        save_json(merged_info, output_meta_dir / "info.json")
        print("Merged info.json")
    
    # 3. Merge episodes.jsonl
    all_episodes = []
    episode_offset = 0
    
    for folder_idx, input_folder in enumerate(input_folder_list):
        episodes_file = input_folder / "meta" / "episodes.jsonl"
        
        if episodes_file.exists():
            try:
                episodes = load_jsonl(episodes_file)
                
                # Find min episode index in this dataset
                if episodes:
                    min_episode_idx = min(ep["episode_index"] for ep in episodes)
                    
                    # Adjust episode indices
                    for episode in episodes:
                        episode["episode_index"] = episode["episode_index"] - min_episode_idx + episode_offset
                    
                    all_episodes.extend(episodes)
                    episode_offset += len(episodes)
                    
            except Exception as e:
                print(f"Error processing episodes.jsonl from folder {folder_idx + 1}: {e}")
    
    if all_episodes:
        # Sort and reindex from 0
        all_episodes.sort(key=lambda x: x["episode_index"])
        for i, episode in enumerate(all_episodes):
            episode["episode_index"] = i
        
        save_jsonl(all_episodes, output_meta_dir / "episodes.jsonl")
        print("Merged episodes.jsonl")
    
    # 4. Merge episodes_stats.jsonl
    all_stats = []
    episode_offset = 0
    
    # Create task mapping for episodes_stats: we need to map old task indices to new ones
    # This will be done when processing parquet files, so episodes_stats task_index will be updated accordingly
    
    for folder_idx, input_folder in enumerate(input_folder_list):
        stats_file = input_folder / "meta" / "episodes_stats.jsonl"
        
        if stats_file.exists():
            try:
                stats = load_jsonl(stats_file)
                
                # Find min episode index in this dataset
                if stats:
                    min_episode_idx = min(stat["episode_index"] for stat in stats)
                    
                    # Adjust episode indices - task_index will be fixed by parquet processing
                    for stat in stats:
                        stat["episode_index"] = stat["episode_index"] - min_episode_idx + episode_offset
                        
                        # Fix count values for image observations
                        if "stats" in stat:
                            fix_count_values(stat["stats"])
                    
                    all_stats.extend(stats)
                    episode_offset += len(stats)
                    
            except Exception as e:
                print(f"Error processing episodes_stats.jsonl from folder {folder_idx + 1}: {e}")
    
    if all_stats:
        # Sort and reindex from 0
        all_stats.sort(key=lambda x: x["episode_index"])
        for i, stat in enumerate(all_stats):
            stat["episode_index"] = i
        
        save_jsonl(all_stats, output_meta_dir / "episodes_stats.jsonl")
        print("Merged episodes_stats.jsonl")


def create_audio_from_top(input_folder: Path, output_folder: Path) -> None:
    """Create audio video folder by copying from top video folder."""
    print("Creating audio videos from top videos...")
    
    # Handle in-place modification (same input and output folder)
    if input_folder.resolve() == output_folder.resolve():
        print("In-place audio creation - modifying existing dataset")
        videos_dir = input_folder / "videos"
    else:
        # Copy the entire input folder structure to output
        if output_folder.exists():
            shutil.rmtree(output_folder)
        shutil.copytree(input_folder, output_folder)
        videos_dir = output_folder / "videos"
    
    if not videos_dir.exists():
        print("No videos directory found in input folder")
        return
    
    # Find the top video folders and copy them as audio
    for chunk_dir in videos_dir.iterdir():
        if chunk_dir.is_dir() and chunk_dir.name.startswith('chunk-'):
            top_dir = chunk_dir / "observation.images.top"
            if top_dir.exists():
                audio_dir = chunk_dir / "observation.images.audio"
                if audio_dir.exists():
                    shutil.rmtree(audio_dir)
                
                # Copy top videos to audio folder
                shutil.copytree(top_dir, audio_dir)
                print(f"Copied {top_dir.name} -> {audio_dir.name} in {chunk_dir.name}")
    
    # Update info.json
    update_info_for_audio(input_folder if input_folder.resolve() == output_folder.resolve() else output_folder)
    
    # Update episodes_stats.jsonl
    update_episodes_stats_for_audio(input_folder if input_folder.resolve() == output_folder.resolve() else output_folder)


def update_info_for_audio(output_folder: Path) -> None:
    """Update info.json to include audio modality."""
    info_file = output_folder / "meta" / "info.json"
    if not info_file.exists():
        print("info.json not found, skipping update")
        return
    
    info = load_json(info_file)
    
    # Add audio feature based on top feature
    if "observation.images.top" in info.get("features", {}):
        top_feature = info["features"]["observation.images.top"].copy()
        info["features"]["observation.images.audio"] = top_feature
        
        # Update total_videos count (add number of episodes for audio)
        if "total_videos" in info and "total_episodes" in info:
            info["total_videos"] += info["total_episodes"]
        
        save_json(info, info_file)
        print("Updated info.json with audio modality")


def update_episodes_stats_for_audio(output_folder: Path) -> None:
    """Update episodes_stats.jsonl to include audio statistics."""
    stats_file = output_folder / "meta" / "episodes_stats.jsonl"
    if not stats_file.exists():
        print("episodes_stats.jsonl not found, skipping update")
        return
    
    stats_data = load_jsonl(stats_file)
    
    # Update each episode's stats to include audio
    for episode_stats in stats_data:
        if "stats" in episode_stats:
            stats = episode_stats["stats"]
            # Copy top image stats as audio stats if they exist
            if "observation.images.top" in stats:
                stats["observation.images.audio"] = stats["observation.images.top"].copy()
            
            # Fix count values for all image observations
            fix_count_values(stats)
    
    save_jsonl(stats_data, stats_file)
    print("Updated episodes_stats.jsonl with audio statistics")


def rename_acoustic_to_audio(input_folder: Path, output_folder: Path) -> None:
    """Rename acoustic video folders to audio video folders."""
    print("Renaming acoustic videos to audio videos...")
    
    # Handle in-place modification (same input and output folder)
    if input_folder.resolve() == output_folder.resolve():
        print("In-place acoustic renaming - modifying existing dataset")
        videos_dir = input_folder / "videos"
    else:
        # Copy the entire input folder structure to output
        if output_folder.exists():
            shutil.rmtree(output_folder)
        shutil.copytree(input_folder, output_folder)
        videos_dir = output_folder / "videos"
    
    if not videos_dir.exists():
        print("No videos directory found in input folder")
        return
    
    # Find the acoustic video folders and rename them to audio
    for chunk_dir in videos_dir.iterdir():
        if chunk_dir.is_dir() and chunk_dir.name.startswith('chunk-'):
            acoustic_dir = chunk_dir / "observation.images.acoustic"
            if acoustic_dir.exists():
                audio_dir = chunk_dir / "observation.images.audio"
                
                # Remove existing audio directory if it exists
                if audio_dir.exists():
                    shutil.rmtree(audio_dir)
                
                # Rename acoustic to audio
                acoustic_dir.rename(audio_dir)
                print(f"Renamed {acoustic_dir.name} -> {audio_dir.name} in {chunk_dir.name}")
    
    # Update info.json
    update_info_for_acoustic_rename(input_folder if input_folder.resolve() == output_folder.resolve() else output_folder)
    
    # Update episodes_stats.jsonl
    update_episodes_stats_for_acoustic_rename(input_folder if input_folder.resolve() == output_folder.resolve() else output_folder)


def update_info_for_acoustic_rename(output_folder: Path) -> None:
    """Update info.json to rename acoustic modality to audio."""
    info_file = output_folder / "meta" / "info.json"
    if not info_file.exists():
        print("info.json not found, skipping update")
        return
    
    info = load_json(info_file)
    
    # Rename acoustic feature to audio feature
    if "observation.images.acoustic" in info.get("features", {}):
        acoustic_feature = info["features"]["observation.images.acoustic"]
        info["features"]["observation.images.audio"] = acoustic_feature
        del info["features"]["observation.images.acoustic"]
        
        save_json(info, info_file)
        print("Updated info.json: renamed acoustic modality to audio")


def update_episodes_stats_for_acoustic_rename(output_folder: Path) -> None:
    """Update episodes_stats.jsonl to rename acoustic statistics to audio."""
    stats_file = output_folder / "meta" / "episodes_stats.jsonl"
    if not stats_file.exists():
        print("episodes_stats.jsonl not found, skipping update")
        return
    
    stats_data = load_jsonl(stats_file)
    
    # Update each episode's stats to rename acoustic to audio
    for episode_stats in stats_data:
        if "stats" in episode_stats:
            stats = episode_stats["stats"]
            # Rename acoustic stats to audio stats if they exist
            if "observation.images.acoustic" in stats:
                stats["observation.images.audio"] = stats["observation.images.acoustic"]
                del stats["observation.images.acoustic"]
            
            # Fix count values for all image observations
            fix_count_values(stats)
    
    save_jsonl(stats_data, stats_file)
    print("Updated episodes_stats.jsonl: renamed acoustic statistics to audio")


def fix_timestamps(input_folder: Path, output_folder: Path) -> None:
    """Fix timestamp values and reorganize index ranges in parquet files based on FPS from meta/info.json."""
    print("Fixing timestamp values and reorganizing index ranges...")
    
    if not PANDAS_AVAILABLE:
        print("ERROR: pandas is required for fix mode. Please install it with: pip install pandas")
        return
    
    # Read FPS from meta/info.json
    info_file = input_folder / "meta" / "info.json"
    if not info_file.exists():
        print("ERROR: meta/info.json not found")
        return
    
    info = load_json(info_file)
    fps = info.get("fps")
    if fps is None:
        print("ERROR: FPS not found in meta/info.json")
        return
    
    print(f"Using FPS: {fps}")
    print(f"Timestamp formula: (1/{fps} + 0.01) * frame_index = {1/fps + 0.01:.6f} * frame_index")
    
    # Handle in-place modification (same input and output folder)
    if input_folder.resolve() == output_folder.resolve():
        print("In-place timestamp fixing - modifying existing dataset")
        work_folder = input_folder
    else:
        # Copy the entire input folder structure to output first
        if output_folder.exists():
            shutil.rmtree(output_folder)
        shutil.copytree(input_folder, output_folder)
        work_folder = output_folder
        print(f"Copied dataset to: {work_folder}")
    
    # Get all parquet files
    data_dir = work_folder / "data"
    if not data_dir.exists():
        print("ERROR: No 'data' folder found in the dataset")
        return
    
    parquet_files = list(data_dir.rglob("*.parquet"))
    # Sort by episode index to ensure proper order
    parquet_files.sort(key=lambda x: int(x.stem.split('_')[-1]))
    
    if not parquet_files:
        print("No parquet files found")
        return
    
    print(f"Processing {len(parquet_files)} parquet files...")
    
    # Calculate timestamp increment
    timestamp_increment = 1.0 / fps
    
    processed_count = 0
    current_global_index = 0  # Track continuous global index
    
    for parquet_file in parquet_files:
        try:
            # Read the parquet file
            df = pd.read_parquet(parquet_file)
            episode_length = len(df)
            
            # Check if timestamp column exists
            if 'timestamp' not in df.columns:
                print(f"Warning: No 'timestamp' column in {parquet_file.name}, skipping")
                continue
            
            # Check if frame_index column exists
            if 'frame_index' not in df.columns:
                print(f"Warning: No 'frame_index' column in {parquet_file.name}, using row index")
                df['frame_index'] = range(len(df))
            
            # Reorganize index column to be continuous across all episodes
            if 'index' in df.columns:
                df['index'] = range(current_global_index, current_global_index + episode_length)
            
            # Fix timestamps using the formula: (1/FPS + 0.01) * frame_index
            df['timestamp'] = df['frame_index'] * timestamp_increment
            
            # Save the modified parquet file
            df.to_parquet(parquet_file, index=False)
            
            processed_count += 1
            
            # Show progress for every 25th file or first 5 files
            if processed_count <= 5 or processed_count % 25 == 0:
                episode_idx = int(parquet_file.stem.split('_')[-1])
                frames = len(df)
                first_ts = df['timestamp'].iloc[0]
                last_ts = df['timestamp'].iloc[-1]
                index_start = current_global_index
                index_end = current_global_index + episode_length - 1
                print(f"Episode {episode_idx:06d}: {frames} frames, timestamps: {first_ts:.6f} to {last_ts:.6f}, index: {index_start}-{index_end}")
            
            # Update global index for next episode
            current_global_index += episode_length
            
        except Exception as e:
            print(f"Error processing {parquet_file}: {e}")
    
    print(f"\nFixed timestamps and reorganized indices in {processed_count}/{len(parquet_files)} parquet files")
    print(f"Total frames processed: {current_global_index}")
    print("Timestamp fixing and index reorganization completed successfully!")


def analyze_dataset(input_folder: Path) -> None:
    """Analyze parquet files in a dataset folder."""
    print(f"Analyzing dataset folder: {input_folder}")
    print("Analyzing parquet files...")
    
    if not PANDAS_AVAILABLE:
        print("ERROR: pandas is required for analysis mode. Please install it with: pip install pandas")
        return
    
    # Check if data folder exists
    data_dir = input_folder / "data"
    if not data_dir.exists():
        print("ERROR: No 'data' folder found in the dataset")
        return
    
    # Get all parquet files
    parquet_files = list(data_dir.rglob("*.parquet"))
    parquet_files.sort()
    
    if not parquet_files:
        print("No parquet files found")
        return
    
    print(f"Total parquet files: {len(parquet_files)}")
    
    # Columns to analyze in detail
    target_columns = ['timestamp', 'real_timestamp', 'frame_index', 'episode_index', 'index', 'task_index']
    
    # Files to analyze: every 100 files, plus first and last
    files_to_analyze = []
    
    # First file
    files_to_analyze.append((0, "First"))
    
    # Every 100th file
    for i in range(100, len(parquet_files), 100):
        files_to_analyze.append((i, f"File {i}"))
    
    # Last file (if not already included)
    last_idx = len(parquet_files) - 1
    if last_idx > 0 and last_idx not in [idx for idx, _ in files_to_analyze]:
        files_to_analyze.append((last_idx, "Last"))
    
    # Analyze each selected file
    for file_idx, file_label in files_to_analyze:
        try:
            parquet_file = parquet_files[file_idx]
            df = pd.read_parquet(parquet_file)
            episode_idx = int(parquet_file.stem.split('_')[-1])
            
            print(f"\n=== {file_label} file (Episode {episode_idx:06d}) ===")
            
            for col in target_columns:
                if col in df.columns:
                    values = df[col].values
                    print(f"{col}: {values[0]}, {values[1]} ... {values[-2]}, {values[-1]}")
                else:
                    print(f"{col}: NOT FOUND")
        
        except Exception as e:
            print(f"Error reading file {file_idx}: {e}")
    
    print("\nAnalysis completed!")


def slice_dataset(input_folder: Path, output_folder: Path, num_episodes: int, last: bool = False) -> None:
    """Slice dataset to include the first N or last N episodes."""
    if last:
        print(f"Slicing dataset to last {num_episodes} episodes...")
    else:
        print(f"Slicing dataset to first {num_episodes} episodes...")
    
    if not PANDAS_AVAILABLE:
        print("ERROR: pandas is required for slice mode. Please install it with: pip install pandas")
        return
    
    # Create output folder structure
    output_folder.mkdir(parents=True, exist_ok=True)
    (output_folder / "data").mkdir(parents=True, exist_ok=True)
    (output_folder / "videos").mkdir(parents=True, exist_ok=True)
    (output_folder / "meta").mkdir(parents=True, exist_ok=True)
    
    # Get all parquet files first to determine total episodes
    data_dir = input_folder / "data"
    if not data_dir.exists():
        print("ERROR: No 'data' folder found in the dataset")
        return
    
    all_parquet_files = list(data_dir.rglob("*.parquet"))
    all_parquet_files.sort(key=lambda x: int(x.stem.split('_')[-1]))  # Sort by episode index
    
    if not all_parquet_files:
        print("No parquet files found")
        return
    
    total_available_episodes = len(all_parquet_files)
    print(f"Total available episodes: {total_available_episodes}")
    
    if num_episodes > total_available_episodes:
        print(f"Warning: Requested {num_episodes} episodes, but only {total_available_episodes} available. Using all episodes.")
        num_episodes = total_available_episodes
    
    # Determine which episodes to include
    if last:
        # For last N episodes, start from (total - N) and go to end
        start_episode_idx = total_available_episodes - num_episodes
        episodes_to_include = set(range(start_episode_idx, total_available_episodes))
        print(f"Including episodes {start_episode_idx} to {total_available_episodes - 1}")
    else:
        # For first N episodes, start from 0 to N-1
        episodes_to_include = set(range(num_episodes))
        print(f"Including episodes 0 to {num_episodes - 1}")
    
    # 1. Copy parquet files for selected episodes
    print("Copying parquet files...")
    output_data_dir = output_folder / "data"
    
    episodes_copied = 0
    total_frames = 0
    new_episode_mapping = {}  # original_episode_idx -> new_episode_idx
    
    for parquet_file in all_parquet_files:
        episode_idx = int(parquet_file.stem.split('_')[-1])
        
        if episode_idx not in episodes_to_include:
            continue
            
        # Read parquet file to count frames
        try:
            df = pd.read_parquet(parquet_file)
            total_frames += len(df)
        except Exception as e:
            print(f"Error reading {parquet_file}: {e}")
            continue
        
        # Map original episode index to new sequential index
        new_episode_mapping[episode_idx] = episodes_copied
        
        # Create output chunk directory using new episode index
        output_chunk_dir = output_data_dir / f"chunk-{episodes_copied // 1000:03d}"
        output_chunk_dir.mkdir(exist_ok=True)
        
        # Copy parquet file with new sequential name
        new_filename = f"episode_{episodes_copied:06d}.parquet"
        output_path = output_chunk_dir / new_filename
        shutil.copy2(parquet_file, output_path)
        
        episodes_copied += 1
        
        if episodes_copied <= 5 or episodes_copied % 25 == 0:
            print(f"Copied episode {episode_idx:06d} -> {episodes_copied-1:06d} ({len(df)} frames)")
    
    print(f"Copied {episodes_copied} parquet files with {total_frames} total frames")
    
    # 2. Copy video files for selected episodes
    print("Copying video files...")
    videos_dir = input_folder / "videos"
    output_videos_dir = output_folder / "videos"
    
    if videos_dir.exists():
        total_videos = 0
        
        for chunk_dir in sorted(videos_dir.iterdir()):
            if chunk_dir.is_dir() and chunk_dir.name.startswith('chunk-'):
                
                for video_type_dir in chunk_dir.iterdir():
                    if video_type_dir.is_dir():
                        video_files = sorted(video_type_dir.glob("*.mp4"))
                        
                        for video_file in video_files:
                            episode_idx = int(video_file.stem.split('_')[-1])
                            
                            if episode_idx not in episodes_to_include:
                                continue
                            
                            # Get the new episode index
                            new_episode_idx = new_episode_mapping[episode_idx]
                            
                            # Create output directory structure using new episode index
                            output_chunk_dir = output_videos_dir / f"chunk-{new_episode_idx // 1000:03d}"
                            output_video_type_dir = output_chunk_dir / video_type_dir.name
                            output_video_type_dir.mkdir(parents=True, exist_ok=True)
                            
                            # Copy with new sequential episode name
                            new_filename = f"episode_{new_episode_idx:06d}.mp4"
                            output_path = output_video_type_dir / new_filename
                            shutil.copy2(video_file, output_path)
                            total_videos += 1
        
        print(f"Copied {total_videos} video files")
    
    # 3. Process meta files
    print("Processing meta files...")
    meta_dir = input_folder / "meta"
    output_meta_dir = output_folder / "meta"
    
    if meta_dir.exists():
        # Copy tasks.jsonl unchanged
        tasks_file = meta_dir / "tasks.jsonl"
        if tasks_file.exists():
            shutil.copy2(tasks_file, output_meta_dir / "tasks.jsonl")
            print("Copied tasks.jsonl")
        
        # Slice episodes.jsonl and remap episode indices
        episodes_file = meta_dir / "episodes.jsonl"
        if episodes_file.exists():
            try:
                episodes = load_jsonl(episodes_file)
                sliced_episodes = []
                for ep in episodes:
                    original_idx = ep.get("episode_index", 0)
                    if original_idx in episodes_to_include:
                        # Remap to new sequential index
                        ep["episode_index"] = new_episode_mapping[original_idx]
                        sliced_episodes.append(ep)
                
                # Sort by new episode index
                sliced_episodes.sort(key=lambda x: x["episode_index"])
                save_jsonl(sliced_episodes, output_meta_dir / "episodes.jsonl")
                print(f"Sliced episodes.jsonl: {len(sliced_episodes)} episodes")
            except Exception as e:
                print(f"Error processing episodes.jsonl: {e}")
        
        # Slice episodes_stats.jsonl and remap episode indices
        stats_file = meta_dir / "episodes_stats.jsonl"
        if stats_file.exists():
            try:
                stats = load_jsonl(stats_file)
                sliced_stats = []
                for stat in stats:
                    original_idx = stat.get("episode_index", 0)
                    if original_idx in episodes_to_include:
                        # Remap to new sequential index
                        stat["episode_index"] = new_episode_mapping[original_idx]
                        sliced_stats.append(stat)
                
                # Sort by new episode index
                sliced_stats.sort(key=lambda x: x["episode_index"])
                save_jsonl(sliced_stats, output_meta_dir / "episodes_stats.jsonl")
                print(f"Sliced episodes_stats.jsonl: {len(sliced_stats)} episodes")
            except Exception as e:
                print(f"Error processing episodes_stats.jsonl: {e}")
                save_jsonl(sliced_stats, output_meta_dir / "episodes_stats.jsonl")
                print(f"Sliced episodes_stats.jsonl: {len(sliced_stats)} episodes")
            except Exception as e:
                print(f"Error processing episodes_stats.jsonl: {e}")
        
        # Update info.json
        info_file = meta_dir / "info.json"
        if info_file.exists():
            try:
                info = load_json(info_file)
                
                # Update counts
                info["total_episodes"] = num_episodes
                info["total_frames"] = total_frames
                if 'total_videos' in locals():
                    info["total_videos"] = total_videos
                
                # Update total_chunks based on new total_episodes
                chunks_size = info.get("chunks_size", 1000)
                info["total_chunks"] = (num_episodes - 1) // chunks_size + 1
                
                # Update splits
                info["splits"] = {
                    "train": f"0:{num_episodes}"
                }
                
                save_json(info, output_meta_dir / "info.json")
                print("Updated info.json with new counts")
            except Exception as e:
                print(f"Error processing info.json: {e}")


def fix_audio_video_dimensions(input_folder: Path) -> None:
    """Fix audio video dimensions to [3, 842, 1132]."""
    print("Fixing audio video dimensions...")
    
    if not CV2_AVAILABLE:
        print("ERROR: OpenCV (cv2) is required for audio fix mode. Please install it with: pip install opencv-python")
        return
    
    # Target dimensions: [3, 842, 1132] -> height=842, width=1132, channels=3
    target_height = 842
    target_width = 1132
    
    videos_dir = input_folder / "videos"
    if not videos_dir.exists():
        print("No videos directory found in input folder")
        return
    
    total_checked = 0
    total_resized = 0
    resized_videos = []
    
    # Process all chunk directories
    for chunk_dir in sorted(videos_dir.iterdir()):
        if chunk_dir.is_dir() and chunk_dir.name.startswith('chunk-'):
            audio_dir = chunk_dir / "observation.images.audio"
            
            if not audio_dir.exists():
                continue
            
            print(f"Processing {chunk_dir.name}/observation.images.audio...")
            
            # Get all video files in this audio directory
            video_files = sorted(audio_dir.glob("*.mp4"))
            
            for video_file in video_files:
                try:
                    # Extract episode index from filename
                    episode_idx = int(video_file.stem.split('_')[-1])
                    
                    # Open video to check dimensions
                    cap = cv2.VideoCapture(str(video_file))
                    
                    if not cap.isOpened():
                        print(f"Warning: Cannot open video file {video_file}")
                        continue
                    
                    # Get video properties
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    
                    total_checked += 1
                    
                    # Check if dimensions match target [3, 842, 1132]
                    if height != target_height or width != target_width:
                        print(f"Episode {episode_idx:06d}: Current size [{height}, {width}] -> Resizing to [{target_height}, {target_width}]")
                        
                        # Read all frames
                        frames = []
                        while True:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            # Resize frame
                            resized_frame = cv2.resize(frame, (target_width, target_height))
                            frames.append(resized_frame)
                        
                        cap.release()
                        
                        # Write resized video
                        if frames:
                            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                            out = cv2.VideoWriter(str(video_file), fourcc, fps, (target_width, target_height))
                            
                            for frame in frames:
                                out.write(frame)
                            
                            out.release()
                            
                            total_resized += 1
                            resized_videos.append(episode_idx)
                            
                            # Verify the resize worked
                            verify_cap = cv2.VideoCapture(str(video_file))
                            new_width = int(verify_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            new_height = int(verify_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                            verify_cap.release()
                            
                            if new_height == target_height and new_width == target_width:
                                print(f"  ✓ Successfully resized episode {episode_idx:06d}")
                            else:
                                print(f"  ✗ Failed to resize episode {episode_idx:06d} - final size: [{new_height}, {new_width}]")
                    else:
                        cap.release()
                        if total_checked <= 5 or total_checked % 50 == 0:
                            print(f"Episode {episode_idx:06d}: Size correct [{height}, {width}] ✓")
                
                except Exception as e:
                    print(f"Error processing episode {episode_idx:06d}: {e}")
                    if 'cap' in locals():
                        cap.release()
    
    print(f"\nAudio video dimension fix completed!")
    print(f"Total videos checked: {total_checked}")
    print(f"Total videos resized: {total_resized}")
    
    if resized_videos:
        print(f"Resized video indices: {resized_videos}")
    else:
        print("All videos already had correct dimensions!")


def shorten_dataset_by_movement(input_folder: Path, output_folder: Path) -> None:
    """Shorten dataset by removing initial frames before significant movement begins."""
    print("Shortening dataset by removing initial static frames...")
    
    if not PANDAS_AVAILABLE:
        print("ERROR: pandas is required for shorten mode. Please install it with: pip install pandas")
        return
    
    if not NUMPY_AVAILABLE:
        print("ERROR: numpy is required for shorten mode. Please install it with: pip install numpy")
        return
    
    # Create output folder structure
    output_folder.mkdir(parents=True, exist_ok=True)
    (output_folder / "data").mkdir(parents=True, exist_ok=True)
    (output_folder / "videos").mkdir(parents=True, exist_ok=True)
    (output_folder / "meta").mkdir(parents=True, exist_ok=True)
    
    # Check if data folder exists
    data_dir = input_folder / "data"
    if not data_dir.exists():
        print("ERROR: No 'data' folder found in the dataset")
        return
    
    # Get all parquet files
    parquet_files = list(data_dir.rglob("*.parquet"))
    parquet_files.sort(key=lambda x: int(x.stem.split('_')[-1]))  # Sort by episode index
    
    if not parquet_files:
        print("No parquet files found")
        return
    
    print(f"Processing {len(parquet_files)} episodes...")
    
    movement_start_frames = {}  # episode_idx -> movement_start_frame
    shortened_episodes = []
    total_original_frames = 0
    total_shortened_frames = 0
    
    # Step 1: Analyze each episode to find movement start frame
    for parquet_file in parquet_files:
        try:
            # Read the parquet file
            df = pd.read_parquet(parquet_file)
            episode_idx = int(parquet_file.stem.split('_')[-1])
            total_original_frames += len(df)
            
            # Check if action column exists
            if 'action' not in df.columns:
                print(f"Warning: No 'action' column in episode {episode_idx:06d}, copying entire episode")
                movement_start_frames[episode_idx] = 0
                continue
            
            # Convert actions to numpy array for easier processing
            actions = np.array([np.array(action) for action in df['action']])
            
            if len(actions) < 2:
                movement_start_frames[episode_idx] = 0
                continue
            
            # Calculate differences relative to the first action (baseline)
            first_action = actions[0]
            action_diffs = np.linalg.norm(actions - first_action, axis=1)
            
            # Define movement threshold
            threshold = 0.1  # Absolute threshold for significant movement
            
            # Find first frame where movement exceeds threshold
            significant_frames = np.where(action_diffs > threshold)[0]
            
            if len(significant_frames) > 0:
                movement_start_frame = significant_frames[0]
            else:
                movement_start_frame = 0  # No significant movement detected, keep entire episode
            
            movement_start_frames[episode_idx] = movement_start_frame
            
            if episode_idx < 5:  # Show first 5 episodes
                print(f"Episode {episode_idx:06d}: Movement starts at frame {movement_start_frame}, "
                      f"shortening from {len(df)} to {len(df) - movement_start_frame} frames")
            
        except Exception as e:
            print(f"Error analyzing episode {episode_idx:06d}: {e}")
            movement_start_frames[episode_idx] = 0
    
    # Step 2: Process parquet files - shorten and save
    print("\nShortening parquet files...")
    current_global_index = 0
    
    for parquet_file in parquet_files:
        try:
            df = pd.read_parquet(parquet_file)
            episode_idx = int(parquet_file.stem.split('_')[-1])
            movement_start_frame = movement_start_frames[episode_idx]
            
            # Shorten the dataframe by removing initial frames
            if movement_start_frame > 0:
                df_shortened = df.iloc[movement_start_frame:].copy()
                
                # Reset frame_index to start from 0
                if 'frame_index' in df_shortened.columns:
                    df_shortened['frame_index'] = range(len(df_shortened))
                
                # Reset timestamp to start from 0 (adjust for removed frames)
                if 'timestamp' in df_shortened.columns:
                    # Calculate the time offset based on FPS
                    info_file = input_folder / "meta" / "info.json"
                    fps = 30  # Default FPS
                    if info_file.exists():
                        try:
                            info = load_json(info_file)
                            fps = info.get("fps", 30)
                        except:
                            pass
                    
                    # Recalculate timestamps starting from 0
                    df_shortened['timestamp'] = df_shortened['frame_index'] / fps
                
                # Update global index to be continuous
                if 'index' in df_shortened.columns:
                    df_shortened['index'] = range(current_global_index, current_global_index + len(df_shortened))
            else:
                df_shortened = df.copy()
                if 'index' in df_shortened.columns:
                    df_shortened['index'] = range(current_global_index, current_global_index + len(df_shortened))
            
            # Save shortened parquet file
            output_chunk_dir = output_folder / "data" / f"chunk-{episode_idx // 1000:03d}"
            output_chunk_dir.mkdir(parents=True, exist_ok=True)
            
            output_path = output_chunk_dir / f"episode_{episode_idx:06d}.parquet"
            df_shortened.to_parquet(output_path, index=False)
            
            total_shortened_frames += len(df_shortened)
            current_global_index += len(df_shortened)
            
            shortened_episodes.append({
                'episode_idx': episode_idx,
                'original_frames': len(df),
                'shortened_frames': len(df_shortened),
                'frames_removed': movement_start_frame
            })
            
        except Exception as e:
            print(f"Error processing parquet for episode {episode_idx:06d}: {e}")
    
    # Step 3: Process video files - shorten videos
    print("Shortening video files...")
    
    # Create a lookup dictionary for episode info
    episode_info_lookup = {ep['episode_idx']: ep for ep in shortened_episodes}
    
    videos_dir = input_folder / "videos"
    output_videos_dir = output_folder / "videos"
    
    if videos_dir.exists():
        total_videos_processed = 0
        
        for chunk_dir in sorted(videos_dir.iterdir()):
            if chunk_dir.is_dir() and chunk_dir.name.startswith('chunk-'):
                for video_type_dir in chunk_dir.iterdir():
                    if video_type_dir.is_dir():
                        video_files = sorted(video_type_dir.glob("*.mp4"))
                        
                        for video_file in video_files:
                            try:
                                episode_idx = int(video_file.stem.split('_')[-1])
                                movement_start_frame = movement_start_frames.get(episode_idx, 0)
                                
                                # Create output directory
                                output_chunk_dir = output_videos_dir / chunk_dir.name
                                output_video_type_dir = output_chunk_dir / video_type_dir.name
                                output_video_type_dir.mkdir(parents=True, exist_ok=True)
                                
                                output_video_path = output_video_type_dir / video_file.name
                                
                                if movement_start_frame > 0:
                                    # Get expected shortened frame count for validation
                                    expected_frames = 0
                                    if episode_idx in episode_info_lookup:
                                        expected_frames = episode_info_lookup[episode_idx]['shortened_frames']
                                    
                                    # Try to trim video using mediapy for precise frame control
                                    trimming_success = trim_video_with_mediapy(video_file, output_video_path, movement_start_frame)
                                    
                                    if trimming_success:
                                        # Verify the trimmed video has expected frame count
                                        if MEDIAPY_AVAILABLE and expected_frames > 0:
                                            try:
                                                trimmed_video = mp.read_video(str(output_video_path))
                                                actual_frames = len(trimmed_video)
                                                
                                                if abs(actual_frames - expected_frames) > 1:  # Allow 1 frame tolerance
                                                    print(f"Warning: Episode {episode_idx:06d} frame count mismatch - expected: {expected_frames}, actual: {actual_frames}")
                                                else:
                                                    print(f"Episode {episode_idx:06d}: Frame count verified - {actual_frames} frames")
                                            except Exception as e:
                                                print(f"Warning: Could not verify frame count for episode {episode_idx:06d}: {e}")
                                        
                                        total_videos_processed += 1
                                    else:
                                        # Fallback: copy original video if mediapy fails
                                        print(f"Mediapy trimming failed for episode {episode_idx:06d}, copying original video")
                                        shutil.copy2(video_file, output_video_path)
                                        total_videos_processed += 1
                                else:
                                    # No shortening needed, copy original
                                    shutil.copy2(video_file, output_video_path)
                                    total_videos_processed += 1
                                    
                            except Exception as e:
                                print(f"Error processing video for episode {episode_idx:06d}: {e}")
                                # Fallback: copy original video
                                try:
                                    shutil.copy2(video_file, output_video_path)
                                    total_videos_processed += 1
                                except Exception as copy_error:
                                    print(f"Failed to copy original video for episode {episode_idx:06d}: {copy_error}")
        
        print(f"Processed {total_videos_processed} video files")
    
    # Step 4: Update meta files
    print("Updating meta files...")
    meta_dir = input_folder / "meta"
    output_meta_dir = output_folder / "meta"
    
    if meta_dir.exists():
        # Copy tasks.jsonl unchanged
        tasks_file = meta_dir / "tasks.jsonl"
        if tasks_file.exists():
            shutil.copy2(tasks_file, output_meta_dir / "tasks.jsonl")
        
        # Update info.json
        info_file = meta_dir / "info.json"
        if info_file.exists():
            try:
                info = load_json(info_file)
                info["total_frames"] = total_shortened_frames
                # Keep other fields the same
                save_json(info, output_meta_dir / "info.json")
                print("Updated info.json with new frame count")
            except Exception as e:
                print(f"Error updating info.json: {e}")
        
        # Update episodes.jsonl and episodes_stats.jsonl
        episodes_file = meta_dir / "episodes.jsonl"
        stats_file = meta_dir / "episodes_stats.jsonl"
        
        if episodes_file.exists():
            try:
                episodes = load_jsonl(episodes_file)
                # Update episode lengths with new frame counts
                for episode in episodes:
                    episode_idx = episode.get("episode_index", 0)
                    if episode_idx < len(shortened_episodes):
                        shortened_info = shortened_episodes[episode_idx]
                        new_frame_count = shortened_info['shortened_frames']
                        
                        # Update the length field in episode
                        if "length" in episode:
                            episode["length"] = new_frame_count
                            
                save_jsonl(episodes, output_meta_dir / "episodes.jsonl")
                print("Updated episodes.jsonl with new episode lengths")
            except Exception as e:
                print(f"Error processing episodes.jsonl: {e}")
        
        if stats_file.exists():
            try:
                stats = load_jsonl(stats_file)
                # Update episode stats with new frame counts
                for stat in stats:
                    episode_idx = stat.get("episode_index", 0)
                    if episode_idx < len(shortened_episodes):
                        shortened_info = shortened_episodes[episode_idx]
                        new_frame_count = shortened_info['shortened_frames']
                        
                        # Update frame counts in stats
                        if "stats" in stat:
                            for key in stat["stats"]:
                                if "count" in stat["stats"][key]:
                                    stat["stats"][key]["count"] = [new_frame_count]
                
                save_jsonl(stats, output_meta_dir / "episodes_stats.jsonl")
                print("Updated episodes_stats.jsonl with new frame counts")
            except Exception as e:
                print(f"Error updating episodes_stats.jsonl: {e}")
    
    # Summary
    frames_removed = total_original_frames - total_shortened_frames
    reduction_percentage = (frames_removed / total_original_frames) * 100 if total_original_frames > 0 else 0
    
    print(f"\n{'='*80}")
    print(f"SHORTENING SUMMARY:")
    print(f"Total episodes processed: {len(shortened_episodes)}")
    print(f"Original total frames: {total_original_frames}")
    print(f"Shortened total frames: {total_shortened_frames}")
    print(f"Frames removed: {frames_removed}")
    print(f"Size reduction: {reduction_percentage:.1f}%")
    print(f"Output saved to: {output_folder}")
    print(f"{'='*80}")


def find_significant_movement_frame(input_folder: Path) -> None:
    """Analyze all parquet files to find when significant movement begins in actions."""
    print("Analyzing action movement patterns across all episodes...")
    
    if not PANDAS_AVAILABLE:
        print("ERROR: pandas is required for shorten mode. Please install it with: pip install pandas")
        return
    
    if not NUMPY_AVAILABLE:
        print("ERROR: numpy is required for shorten mode. Please install it with: pip install numpy")
        return
    
    # Check if data folder exists
    data_dir = input_folder / "data"
    if not data_dir.exists():
        print("ERROR: No 'data' folder found in the dataset")
        return
    
    # Get all parquet files
    parquet_files = list(data_dir.rglob("*.parquet"))
    parquet_files.sort(key=lambda x: int(x.stem.split('_')[-1]))  # Sort by episode index
    
    if not parquet_files:
        print("No parquet files found")
        return
    
    print(f"Analyzing {len(parquet_files)} parquet files for movement patterns...")
    
    movement_results = []
    
    for parquet_file in parquet_files:
        try:
            # Read the parquet file
            df = pd.read_parquet(parquet_file)
            episode_idx = int(parquet_file.stem.split('_')[-1])
            
            # Check if action column exists
            if 'action' not in df.columns:
                print(f"Warning: No 'action' column in episode {episode_idx:06d}, skipping")
                continue
            
            # Convert actions to numpy array for easier processing
            actions = np.array([np.array(action) for action in df['action']])
            
            # Calculate movement as L2 norm of differences between consecutive frames
            if len(actions) < 2:
                movement_results.append((episode_idx, -1, 0, len(actions)))
                continue
            
            # Calculate differences relative to the first action (baseline)
            first_action = actions[0]
            action_diffs = np.linalg.norm(actions - first_action, axis=1)
            
            # Define movement threshold as absolute value
            # This threshold can be adjusted based on your specific needs
            threshold = 0.1 # Absolute threshold for significant movement
            
            # Find first frame where movement exceeds threshold
            significant_frames = np.where(action_diffs > threshold)[0]
            
            if len(significant_frames) > 0:
                movement_frame = significant_frames[0]  # Direct frame index since we compare to first action
                max_movement = np.max(action_diffs)
            else:
                movement_frame = -1  # No significant movement detected
                max_movement = np.max(action_diffs) if len(action_diffs) > 0 else 0
            
            movement_results.append((episode_idx, movement_frame, max_movement, len(actions)))
            
        except Exception as e:
            print(f"Error processing episode {episode_idx:06d}: {e}")
            continue
    
    # Display results
    print(f"\n{'='*80}")
    print(f"{'Episode':<10} {'Movement Frame':<15} {'Max Movement':<15} {'Total Frames':<12} {'Status'}")
    print(f"{'='*80}")
    
    episodes_with_movement = 0
    total_movement_frames = []
    total_frame_counts = []
    
    for episode_idx, movement_frame, max_movement, total_frames in movement_results:
        total_frame_counts.append(total_frames)
        
        if movement_frame == -1:
            status = "Static"
        else:
            status = f"{movement_frame/total_frames*100:.1f}% through"
            episodes_with_movement += 1
            total_movement_frames.append(movement_frame)
        
        print(f"{episode_idx:<10} {movement_frame if movement_frame != -1 else 'None':<15} "
              f"{max_movement:<15.6f} {total_frames:<12} {status}")
    
    # Summary statistics
    print(f"\n{'='*80}")
    print(f"SUMMARY:")
    print(f"Total episodes analyzed: {len(movement_results)}")
    print(f"Episodes with significant movement: {episodes_with_movement}")
    print(f"Episodes without significant movement: {len(movement_results) - episodes_with_movement}")
    
    if total_movement_frames:
        avg_movement_frame = np.mean(total_movement_frames)
        median_movement_frame = np.median(total_movement_frames)
        avg_total_frames = np.mean(total_frame_counts)
        avg_ratio = avg_movement_frame / avg_total_frames
        
        print(f"Average movement start frame: {avg_movement_frame:.1f}")
        print(f"Median movement start frame: {median_movement_frame:.1f}")
        print(f"Average total frames per episode: {avg_total_frames:.1f}")
        print(f"Average movement start ratio: {avg_ratio:.3f} ({avg_ratio*100:.1f}%)")
        print(f"Earliest movement start: frame {min(total_movement_frames)}")
        print(f"Latest movement start: frame {max(total_movement_frames)}")
    
    print(f"{'='*80}")


def main():
    parser = argparse.ArgumentParser(description="Post-process LeRobot dataset folders")
    subparsers = parser.add_subparsers(dest="mode", help="Processing mode")
    
    # Merge mode
    merge_parser = subparsers.add_parser("merge", help="Merge multiple dataset folders")
    merge_parser.add_argument(
        "--input_folder_list",
        type=str,
        nargs='+',
        required=True,
        help="List of paths to input dataset folders to merge"
    )
    merge_parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Path to the output merged dataset folder"
    )
    
    # Audio mode
    audio_parser = subparsers.add_parser("audio", help="Create audio videos from top videos")
    audio_parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Path to the input dataset folder"
    )
    audio_parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Path to the output dataset folder"
    )
    
    # Acoustic mode
    acoustic_parser = subparsers.add_parser("acoustic", help="Rename acoustic videos to audio videos")
    acoustic_parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Path to the input dataset folder"
    )
    acoustic_parser.add_argument(
        "--output_folder",
        type=str,
        required=False,
        help="Path to the output dataset folder (optional, defaults to input folder for in-place modification)"
    )
    
    # Analysis mode
    analysis_parser = subparsers.add_parser("analysis", help="Analyze parquet files in a dataset")
    analysis_parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Path to the dataset folder to analyze"
    )
    
    # Fix mode
    fix_parser = subparsers.add_parser("fix", help="Fix timestamp values in parquet files")
    fix_parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Path to the input dataset folder"
    )
    fix_parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Path to the output dataset folder"
    )
    
    # Slice mode
    slice_parser = subparsers.add_parser("slice", help="Slice dataset to include first N or last N episodes")
    slice_parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Path to the input dataset folder"
    )
    slice_parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Path to the output dataset folder"
    )
    slice_parser.add_argument(
        "--num_episodes",
        type=int,
        required=True,
        help="Number of episodes to include"
    )
    slice_parser.add_argument(
        "--last",
        action="store_true",
        help="Slice the last N episodes instead of the first N episodes"
    )
    
    # Audio fix mode
    audiofix_parser = subparsers.add_parser("audiofix", help="Fix audio video dimensions to [3, 842, 1132]")
    audiofix_parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Path to the dataset folder"
    )
    
    # Shorten mode
    shorten_parser = subparsers.add_parser("shorten", help="Shorten dataset by removing initial static frames before significant movement")
    shorten_parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Path to the input dataset folder"
    )
    shorten_parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Path to the output shortened dataset folder"
    )
    
    args = parser.parse_args()
    
    if args.mode == "merge":
        input_folder_list = [Path(folder) for folder in args.input_folder_list]
        output_folder = Path(args.output_folder)
        
        # Validate input folders
        for i, input_folder in enumerate(input_folder_list):
            if not input_folder.exists():
                raise ValueError(f"Input folder {i + 1} does not exist: {input_folder}")
        
        # Create output folder
        output_folder.mkdir(parents=True, exist_ok=True)
        
        print(f"Merging {len(input_folder_list)} datasets:")
        for i, input_folder in enumerate(input_folder_list):
            print(f"  Input {i + 1}: {input_folder}")
        print(f"  Output:  {output_folder}")
        print()
        
        # Merge the datasets in correct order: videos -> parquet -> meta
        video_counts = copy_and_rename_video_files(input_folder_list, output_folder)
        parquet_counts = copy_and_rename_parquet_files(input_folder_list, output_folder)
        
        # Combine actual counts from processing
        actual_counts = {
            'total_episodes': parquet_counts['total_episodes'],
            'total_frames': parquet_counts['total_frames'],
            'total_videos': video_counts['total_videos']
        }
        
        merge_meta_files(input_folder_list, output_folder, actual_counts)
        
        # Automatically fix timestamps after merging
        print("\nFixing timestamps in merged dataset...")
        fix_timestamps(output_folder, output_folder)
        
        print("\nDataset merge completed successfully!")
    
    elif args.mode == "audio":
        input_folder = Path(args.input_folder)
        output_folder = Path(args.output_folder)
        
        # Validate input folder
        if not input_folder.exists():
            raise ValueError(f"Input folder does not exist: {input_folder}")
        
        print(f"Creating audio videos:")
        print(f"  Input:  {input_folder}")
        print(f"  Output: {output_folder}")
        print()
        
        # Create audio videos
        create_audio_from_top(input_folder, output_folder)
        
        print("\nAudio video creation completed successfully!")
    
    elif args.mode == "acoustic":
        input_folder = Path(args.input_folder)
        output_folder = Path(args.output_folder) if args.output_folder else input_folder
        
        # Validate input folder
        if not input_folder.exists():
            raise ValueError(f"Input folder does not exist: {input_folder}")
        
        if input_folder.resolve() == output_folder.resolve():
            print(f"Renaming acoustic videos to audio (in-place):")
            print(f"  Folder: {input_folder}")
        else:
            print(f"Renaming acoustic videos to audio:")
            print(f"  Input:  {input_folder}")
            print(f"  Output: {output_folder}")
        print()
        
        # Rename acoustic videos to audio
        rename_acoustic_to_audio(input_folder, output_folder)
        
        print("\nAcoustic to audio renaming completed successfully!")
    
    elif args.mode == "analysis":
        input_folder = Path(args.input_folder)
        
        # Validate input folder
        if not input_folder.exists():
            raise ValueError(f"Input folder does not exist: {input_folder}")
        
        # Analyze the dataset
        analyze_dataset(input_folder)
    
    elif args.mode == "fix":
        input_folder = Path(args.input_folder)
        output_folder = Path(args.output_folder)
        
        # Validate input folder
        if not input_folder.exists():
            raise ValueError(f"Input folder does not exist: {input_folder}")
        
        print(f"Fixing timestamps:")
        print(f"  Input:  {input_folder}")
        print(f"  Output: {output_folder}")
        print()
        
        # Fix timestamps
        fix_timestamps(input_folder, output_folder)
    
    elif args.mode == "slice":
        input_folder = Path(args.input_folder)
        output_folder = Path(args.output_folder)
        num_episodes = args.num_episodes
        
        # Validate input folder
        if not input_folder.exists():
            raise ValueError(f"Input folder does not exist: {input_folder}")
        
        # Validate episode number
        if num_episodes <= 0:
            raise ValueError(f"Number of episodes must be positive: {num_episodes}")
        
        print(f"Slicing dataset:")
        print(f"  Input:  {input_folder}")
        print(f"  Output: {output_folder}")
        if args.last:
            print(f"  Episodes: last {num_episodes}")
        else:
            print(f"  Episodes: first {num_episodes}")
        print()
        
        # Slice the dataset
        slice_dataset(input_folder, output_folder, num_episodes, args.last)
        
        print("\nDataset slicing completed successfully!")
    
    elif args.mode == "audiofix":
        input_folder = Path(args.input_folder)
        
        # Validate input folder
        if not input_folder.exists():
            raise ValueError(f"Input folder does not exist: {input_folder}")
        
        print(f"Fixing audio video dimensions:")
        print(f"  Input: {input_folder}")
        print()
        
        # Fix audio video dimensions
        fix_audio_video_dimensions(input_folder)
        
        print("\nAudio video dimension fix completed successfully!")
    
    elif args.mode == "shorten":
        input_folder = Path(args.input_folder)
        output_folder = Path(args.output_folder)
        
        # Validate input folder
        if not input_folder.exists():
            raise ValueError(f"Input folder does not exist: {input_folder}")
        
        print(f"Shortening dataset:")
        print(f"  Input:  {input_folder}")
        print(f"  Output: {output_folder}")
        print()
        
        # Shorten the dataset
        shorten_dataset_by_movement(input_folder, output_folder)
        
        print("\nDataset shortening completed successfully!")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
