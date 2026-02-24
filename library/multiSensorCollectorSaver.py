#!/usr/bin/env python3
import time
import signal
import argparse
import threading
from queue import Queue, Empty
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import cv2
import numpy as np
import matplotlib.pyplot as plt

import datetime as dt_mod  # for human-readable timestamps
from mmWaveRadar.Rhino_Radar_TR44_threading import RadarReader, Sample as RadarSample
from depthCamera_SDK.depth_threading import DepthReader, Sample as DepthSample
from Camera.rgb_camera_threading import VideoReader, Sample as VideoSample
from thermalCamera.thermal_threading import ThermalReader, Sample as ThermalSample
from mmWaveRadar.test_serial_ports import test_serial_ports
from Camera.find_usb_camera import find_video_devices_by_name

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp


def sink(sample):
    """Simple demo sink – print one line with human-readable timestamp."""
    # convert nanoseconds to datetime
    dt = dt_mod.datetime.fromtimestamp(sample.ts_ns / 1e9)
    # format with millisecond precision
    timestr = dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    print(f"{sample.sensor:7s}  t={timestr}  shape={sample.data.shape}")


def save_raw(sensor: str, idx: int, frame: np.ndarray, root: str):
    """I/O-bound saving: raw numpy for radar, direct PNG for video."""
    root = Path(root)
    d = root / sensor
    d.mkdir(parents=True, exist_ok=True)
    if sensor == "radar":
        out_path = d / f"{idx:06d}.npy"
        np.save(str(out_path), frame)
    else:
        # sensor == "video"
        out_path = d / f"{idx:06d}.png"
        cv2.imwrite(str(out_path), cv2.flip(frame, 0))


def save_colormap(sensor: str, idx: int, frame: np.ndarray, root: str):
    """CPU-bound saving: normalize+colormap for depth and thermal."""
    root = Path(root)
    d = root / sensor
    d.mkdir(parents=True, exist_ok=True)
    
    if sensor == "depth":
        data = frame
        norm = cv2.normalize(
            data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        img = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        out_path = d / f"{idx:06d}.png"
        cv2.imwrite(str(out_path), cv2.flip(img, 0))
    elif sensor == "thermal":
        # Use high-quality thermal saving
        out_path = d / f"{idx:06d}.png"
        save_thermal_frame_hq(frame, str(out_path))

def save_thermal_frame_hq(frame: np.ndarray, filepath: str, colormap='inferno'):
    """
    Save thermal frame as image without borders, colorbar, or white edges.
    Only saves the main thermal image data with proper colormap applied.
    
    Args:
        frame: numpy array containing temperature data (shape: 192, 256)
        filepath: output file path
        colormap: matplotlib colormap name to use
    """
    # Auto-adjust color scale based on frame data
    frame_min = np.min(frame)
    frame_max = np.max(frame)
    
    # Add small margin for better visualization
    margin = (frame_max - frame_min) * 0.05
    temp_min = frame_min - margin
    temp_max = frame_max + margin
    
    # Normalize the frame to 0-1 range for colormap application
    if temp_max > temp_min:
        normalized_frame = (frame - temp_min) / (temp_max - temp_min)
    else:
        normalized_frame = np.zeros_like(frame)
    
    # Clamp values to [0, 1] range
    normalized_frame = np.clip(normalized_frame, 0, 1)
    
    # Apply colormap to get RGB image
    cmap = plt.get_cmap(colormap)
    colored_frame = cmap(normalized_frame)
    
    # Convert to 8-bit RGB (remove alpha channel if present)
    if colored_frame.shape[-1] == 4:  # RGBA
        colored_frame = colored_frame[:, :, :3]  # Remove alpha channel
    
    # Convert to 8-bit integers
    colored_frame = (colored_frame * 255).astype(np.uint8)
    
    # Convert from RGB to BGR for OpenCV
    colored_frame_bgr = cv2.cvtColor(colored_frame, cv2.COLOR_RGB2BGR)
    
    # Save the image directly without any borders or extra elements
    cv2.imwrite(filepath, colored_frame_bgr)

def sensor_worker(reader_class, init_args, stop_event):
    """
    Runs inside its own process. 
    - reader_class: one of VideoReader, DepthReader, RadarReader, etc.
    - init_args: args tuple to pass to the constructor (including the shared out_q).
    - stop_event: multiprocessing.Event that tells us to shut down.
    """
    reader = reader_class(*init_args)
    reader.start()
    try:
        while not stop_event.is_set():
            try:
                time.sleep(0.1)
            except KeyboardInterrupt:
                # Handle Ctrl+C gracefully in child process
                print(f"[{reader_class.__name__}] KeyboardInterrupt received, stopping...")
                break
    except Exception as e:
        print(f"[{reader_class.__name__}] Error in sensor_worker: {e}")
    finally:
        reader.stop()
        if hasattr(reader, 'join'):
            reader.join(timeout=2.0)
        print(f"[{reader_class.__name__}] Sensor worker stopped")


class DataSaver:
    """
    Handles saving of sensor data into timestamped sessions,
    separates by sensor type, and logs timestamps.
    """
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        # Open a single timestamp file in append-text mode, line-buffered
        self._ts_file = (self.root / "timestamps.txt").open("a", buffering=1)
        self._counters = defaultdict(int)
        self._lock = threading.Lock()

    def close(self):
        self._ts_file.close()

    def _log_timestamp(self, idx: int, sensor: str, ts_ns: int):
        # convert nanoseconds to datetime
        dt = dt_mod.datetime.fromtimestamp(ts_ns / 1e9)
        # format with millisecond precision
        timestr = dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        # write idx, sensor, and human-readable timestamp
        self._ts_file.write(f"{idx:06d},{sensor},{timestr}\n")


def main(duration: float = None):
    q: mp.Queue = mp.Queue(maxsize=2048)
    stop_event = mp.Event()
    
    cam_idx_rgb = int(find_video_devices_by_name("2K USB Camera")[0][-1])

    # running radar in the main process
    sensors_specs = [
        # (Class, constructor‐args)
        (VideoReader,  (cam_idx_rgb, q, 1920, 1080, 30)),
        (DepthReader,  (q,)),                     # ~30 fps
        # (ThermalReader, (q, True, None, None, 30)),
    ]
    # spawn one process per sensor
    processes = []
    for cls, init_args in sensors_specs:
        p = mp.Process(
            target=sensor_worker,
            args=(cls, init_args, stop_event),
            name=f"{cls.__name__}-proc"
        )
        p.start()
        processes.append(p)
    
    radar_reader = RadarReader(port=None, out_q=q)
    radar_reader.start()


    # create session dir & saver, same as before
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path(f"./sensor_data/session_{ts}")
    session_dir.mkdir(parents=True, exist_ok=True)

    saver = DataSaver(session_dir)
    counters = defaultdict(int)

    # use thread/process pools for writing
    io_pool  = ThreadPoolExecutor(max_workers=2)
    cpu_pool = ProcessPoolExecutor(max_workers=2)

    start_time = time.time()
    try:
        while True:
            # check for duration expiry
            if duration and (time.time() - start_time) >= duration:
                print("\nDuration reached. Exiting loop…")
                break

            # grab next sample
            try:
                samp = q.get(timeout=0.2)
            except Empty:
                continue

            sensor = samp.sensor
            idx = counters[sensor]
            counters[sensor] += 1

            saver._log_timestamp(idx, sensor, samp.ts_ns)

            # dispatch saves
            if sensor in ("radar", "video"):
                io_pool.submit(save_raw, sensor, idx, samp.data, str(session_dir))
            else:
                cpu_pool.submit(save_colormap, sensor, idx, samp.data, str(session_dir))

    except KeyboardInterrupt:
        print("\nCtrl+C received — shutting down…")
    finally:
        # signal all workers to stop
        stop_event.set()

        # stop radar thread
        radar_reader.stop()
        radar_reader.join(timeout=1.0)

        # terminate child processes
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)

        # cancel pending I/O & CPU tasks
        io_pool.shutdown(wait=True)
        cpu_pool.shutdown(wait=True)

        saver.close()
        print("Shutdown complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-sensor data collector with saving capabilities"
    )
    parser.add_argument(
        "--duration", type=float, default=None,
        help="Total data collection time in seconds"
    )
    args = parser.parse_args()
    main(args.duration)
