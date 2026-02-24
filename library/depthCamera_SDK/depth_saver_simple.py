# ******************************************************************************
#  Based on depth_viewer_callback.py - Modified for data saving only
#  No rendering, saves depth data to disk
# ******************************************************************************
import os
import time
from queue import Queue
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pyorbbecsdk import Config
from pyorbbecsdk import OBSensorType
from pyorbbecsdk import Pipeline, FrameSet

# Global variables
depth_frames_queue = Queue()
MAX_QUEUE_SIZE = 30
stop_saving = False

# Save configuration
SAVE_AS_IMAGES = False   # Save as PNG images
SAVE_AS_VIDEO = True    # Save as video file
SAVE_RAW_NUMPY = False   # Save raw data as .npy files

# Create timestamped directory
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
save_dir = Path(f"depth_capture_{timestamp}")
save_dir.mkdir(exist_ok=True)

print(f"Data will be saved to: {save_dir}")

# Video writer (initialized later)
video_writer = None
frame_count = 0


def on_new_frame_callback(frame: FrameSet):
    """Callback for new depth frames - same structure as original"""
    if frame is None:
        return
    depth_frame = frame.get_depth_frame()
    if depth_frame is None:
        return
    if depth_frames_queue.qsize() >= MAX_QUEUE_SIZE:
        depth_frames_queue.get()
    depth_frames_queue.put(depth_frame)


def save_depth_data():
    """Process and save depth frames instead of rendering"""
    global depth_frames_queue, stop_saving, video_writer, frame_count
    
    while not stop_saving:
        depth_frame = None
        if not depth_frames_queue.empty():
            depth_frame = depth_frames_queue.get()
        if depth_frame is None:
            continue
            
        # Process frame data
        height = depth_frame.get_height()
        width = depth_frame.get_width()
        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_data = depth_data.reshape((height, width))
        scale = depth_frame.get_depth_scale()

        # Convert to real depth values (in mm)
        depth_data_mm = depth_data.astype(np.float32) * scale
        
        # Calculate center distance
        center_y = int(height / 2)
        center_x = int(width / 2)
        center_distance = depth_data_mm[center_y, center_x]
        
        frame_count += 1
        current_time = time.time()
        
        # Print progress every 30 frames
        if frame_count % 30 == 0:
            print(f"Saved frame {frame_count}, center distance: {center_distance:.1f}mm")
        
        # Save raw numpy data
        if SAVE_RAW_NUMPY:
            raw_file = save_dir / f"depth_{frame_count:06d}_{current_time:.6f}.npy"
            np.save(raw_file, depth_data_mm)
        
        # Save as colored image
        if SAVE_AS_IMAGES:
            # Normalize and colorize depth data
            depth_normalized = cv2.normalize(depth_data_mm, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_image = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            
            img_file = save_dir / f"depth_img_{frame_count:06d}.png"
            cv2.imwrite(str(img_file), depth_image)
        
        # Save to video
        if SAVE_AS_VIDEO:
            # Initialize video writer on first frame
            if video_writer is None:
                video_path = save_dir / f"depth_video_{timestamp}.mp4"
                fourcc = cv2.VideoWriter_fourcc(*'avc1')  # AVC1 (H.264) codec
                video_writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (width, height))
                print(f"Started video recording: {video_path}")
            
            # Normalize and colorize for video
            depth_normalized = cv2.normalize(depth_data_mm, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_image = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            video_writer.write(depth_image)


def main():
    """Main function - modified from original to save instead of render"""
    config = Config()
    pipeline = Pipeline()
    global stop_saving, video_writer
    
    print("Orbbec Depth Data Saver (No Display)")
    print("=" * 45)
    
    try:
        # Same sensor setup as original
        profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        assert profile_list is not None
        depth_profile = profile_list.get_default_video_stream_profile()
        assert depth_profile is not None
        print("depth profile: ", depth_profile)
        config.enable_stream(depth_profile)
    except Exception as e:
        print(f"Error setting up camera: {e}")
        return
    
    # Start pipeline with same callback as original
    pipeline.start(config, lambda frames: on_new_frame_callback(frames))
    print("Pipeline started - collecting and saving data...")
    print("Press Ctrl+C to stop data collection")
    
    try:
        # Replace rendering with saving
        save_depth_data()
    except KeyboardInterrupt:
        print("\nStopping data collection...")
        stop_saving = True
    
    # Cleanup
    pipeline.stop()
    
    if video_writer is not None:
        video_writer.release()
        print("🎥 Video file saved and closed")
    
    print(f"Data collection completed!")
    print(f"{frame_count} frames saved to: {save_dir}")
    print(f"Saved formats:")
    if SAVE_RAW_NUMPY:
        print(f"   - Raw depth data (.npy files)")
    if SAVE_AS_IMAGES:
        print(f"   - Depth images (.png files)")
    if SAVE_AS_VIDEO:
        print(f"   - Depth video (.mp4 file)")


if __name__ == "__main__":
    main()
