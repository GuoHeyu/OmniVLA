# ******************************************************************************
#  Copyright (c) 2023 Orbbec 3D Technology, Inc
#  
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.  
#  You may obtain a copy of the License at
#  
#      http:# www.apache.org/licenses/LICENSE-2.0
#  
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
# ******************************************************************************
import os
import time
from queue import Queue
from datetime import datetime
from pathlib import Path
import json

import cv2
import numpy as np

from pyorbbecsdk import Config
from pyorbbecsdk import OBSensorType
from pyorbbecsdk import Pipeline, FrameSet

# Global variables
depth_frames_queue = Queue()
MAX_QUEUE_SIZE = 50
stop_saving = False
frame_count = 0

# Configuration
SAVE_FORMAT = "both"  # "images", "video", or "both"
SAVE_RAW_DATA = True  # Save raw depth data as .npy files
SAVE_IMAGES = True    # Save depth images as .png files
SAVE_VIDEO = True     # Save depth video as .mp4 file
VIDEO_FPS = 30
VIDEO_CODEC = cv2.VideoWriter_fourcc(*'avc1')  # AVC1 (H.264) codec

# Create save directory with timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
save_dir = Path(f"depth_data_{timestamp}")
save_dir.mkdir(exist_ok=True)

# Video writer (will be initialized when first frame arrives)
video_writer = None
video_path = save_dir / f"depth_video_{timestamp}.mp4"

# Metadata for the session
session_metadata = {
    "session_id": timestamp,
    "start_time": None,
    "end_time": None,
    "total_frames": 0,
    "frame_rate": VIDEO_FPS,
    "save_settings": {
        "raw_data": SAVE_RAW_DATA,
        "images": SAVE_IMAGES,
        "video": SAVE_VIDEO
    },
    "depth_profile": None
}


def on_new_frame_callback(frame: FrameSet):
    """Callback function for new frames from the depth camera"""
    global depth_frames_queue, stop_saving
    
    if frame is None or stop_saving:
        return
        
    depth_frame = frame.get_depth_frame()
    if depth_frame is None:
        return
        
    # Drop oldest frame if queue is full
    if depth_frames_queue.qsize() >= MAX_QUEUE_SIZE:
        try:
            depth_frames_queue.get_nowait()
        except:
            pass
            
    # Add timestamp to frame data
    frame_data = {
        'frame': depth_frame,
        'timestamp': time.time(),
        'datetime': datetime.now()
    }
    
    depth_frames_queue.put(frame_data)


def save_frames():
    """Process and save frames from the queue"""
    global depth_frames_queue, stop_saving, frame_count, video_writer, session_metadata
    
    print(f"💾 Starting data saving to: {save_dir}")
    print(f"📊 Save settings - Raw: {SAVE_RAW_DATA}, Images: {SAVE_IMAGES}, Video: {SAVE_VIDEO}")
    
    session_metadata["start_time"] = time.time()
    
    while not stop_saving:
        frame_data = None
        
        # Get frame from queue
        if not depth_frames_queue.empty():
            try:
                frame_data = depth_frames_queue.get_nowait()
            except:
                continue
                
        if frame_data is None:
            time.sleep(0.001)  # Short sleep to prevent busy waiting
            continue
            
        depth_frame = frame_data['frame']
        timestamp = frame_data['timestamp']
        frame_datetime = frame_data['datetime']
        
        # Extract frame properties
        height = depth_frame.get_height()
        width = depth_frame.get_width()
        scale = depth_frame.get_depth_scale()
        
        # Convert to numpy array
        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_data = depth_data.reshape((height, width))
        
        # Apply scale to get real depth values in millimeters
        depth_data_mm = depth_data.astype(np.float32) * scale
        
        # Calculate center distance
        center_y = int(height / 2)
        center_x = int(width / 2)
        center_distance = depth_data_mm[center_y, center_x]
        
        frame_count += 1
        
        # Print progress every 30 frames
        if frame_count % 30 == 0:
            print(f"📸 Frame {frame_count:05d} - Center distance: {center_distance:.1f}mm - {frame_datetime.strftime('%H:%M:%S.%f')[:-3]}")
        
        # Save raw depth data as numpy array
        if SAVE_RAW_DATA:
            raw_filename = save_dir / f"depth_raw_{frame_count:06d}_{timestamp:.6f}.npy"
            np.save(raw_filename, depth_data_mm)
        
        # Save depth image
        if SAVE_IMAGES:
            # Normalize depth data for visualization
            depth_normalized = cv2.normalize(depth_data_mm, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            
            img_filename = save_dir / f"depth_img_{frame_count:06d}_{timestamp:.6f}.png"
            cv2.imwrite(str(img_filename), depth_colored)
        
        # Save to video
        if SAVE_VIDEO:
            # Initialize video writer with first frame
            if video_writer is None:
                video_writer = cv2.VideoWriter(
                    str(video_path), 
                    VIDEO_CODEC, 
                    VIDEO_FPS, 
                    (width, height)
                )
                print(f"🎥 Video writer initialized: {video_path}")
            
            # Normalize and colorize for video
            depth_normalized = cv2.normalize(depth_data_mm, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            
            video_writer.write(depth_colored)
    
    # Finalize session
    session_metadata["end_time"] = time.time()
    session_metadata["total_frames"] = frame_count
    
    # Save session metadata
    metadata_path = save_dir / f"session_metadata_{timestamp}.json"
    with open(metadata_path, 'w') as f:
        json.dump(session_metadata, f, indent=2)
    
    print(f"📋 Session metadata saved to: {metadata_path}")
    print(f"✅ Data saving completed. Total frames: {frame_count}")


def main():
    """Main function to start depth camera and data saving"""
    global stop_saving, video_writer, session_metadata
    
    config = Config()
    pipeline = Pipeline()
    
    print("🎥 Orbbec Depth Data Saver")
    print("=" * 40)
    
    try:
        # Configure depth sensor
        profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        if profile_list is None:
            raise Exception("No depth sensor profiles available")
            
        depth_profile = profile_list.get_default_video_stream_profile()
        if depth_profile is None:
            raise Exception("No default depth profile available")
            
        print(f"📊 Depth profile: {depth_profile}")
        session_metadata["depth_profile"] = str(depth_profile)
        
        config.enable_stream(depth_profile)
        
        # Start pipeline with callback
        pipeline.start(config, lambda frames: on_new_frame_callback(frames))
        print("🚀 Pipeline started successfully!")
        
        # Start saving frames
        print("💾 Starting data collection. Press Ctrl+C to stop...")
        save_frames()
        
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
        stop_saving = True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        stop_saving = True
        
    finally:
        # Cleanup
        try:
            pipeline.stop()
            print("🔌 Pipeline stopped")
            
            if video_writer is not None:
                video_writer.release()
                print(f"🎥 Video saved to: {video_path}")
                
        except Exception as e:
            print(f"⚠️ Cleanup error: {e}")
    
    print(f"📁 All data saved to directory: {save_dir}")


if __name__ == "__main__":
    main()
