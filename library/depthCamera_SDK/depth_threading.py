# sensors/depth.py
"""
DepthReader - pushes time-stamped depth images from an Orbbec camera
into a user-supplied Queue, exactly like RadarReader.

Usage (inside collector.py):
    from sensors.depth import DepthReader
    depth_reader = DepthReader(out_q, max_queue=8)
"""

import time, threading
from queue import Queue
from dataclasses import dataclass
from typing import Optional

import numpy as np
from pyorbbecsdk import Config, OBSensorType, Pipeline, FrameSet

# ─────────────────────────────────────────────────────────────────────
@dataclass
class Sample:
    ts_ns:  int
    sensor: str           = "depth"
    data:   np.ndarray    = None      # (400, 640)

# ─────────────────────────────────────────────────────────────────────
class DepthReader(threading.Thread):
    """
    Reads depth frames in a background thread and emits Sample objects
    shaped (400, 640) float32 (millimetres).
    """

    def __init__(self,
                 out_q: Queue,
                 alpha: float = 0.5,
                 max_queue: int = 8):
        super().__init__(name="DepthReader", daemon=True)
        self.out_q       = out_q
        self.alpha       = alpha        # temporal filter factor
        self.max_queue   = max_queue
        self._prev       = None         # for temporal filter
        self._stop_event   = threading.Event()
        self._pipe: Optional[Pipeline] = None

    def stop(self): self._stop_event.set()
    def stopped(self): return self._stop_event.is_set()

    def run(self):
        config = Config()
        self._pipe = pipeline = Pipeline()

        try:
            profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            assert profile_list is not None
            depth_profile = profile_list.get_default_video_stream_profile()
            assert depth_profile is not None
            print("depth profile: ", depth_profile)
            config.enable_stream(depth_profile)
        except Exception as e:
            print(e)
            return

        pipeline.start(config, lambda frames: self._on_new_frames(frames))      # callback style

        # keep thread alive until stop requested
        while not self._stop_event.is_set():
            try:
                time.sleep(0.1)  # sleep to reduce CPU usage
                pass
            except KeyboardInterrupt:
                self._stop_event.set()
                pipeline.stop()
        pipeline.stop()

    def _on_new_frames(self, frames: FrameSet):
        if frames is None or self.stopped():        # early exit
            return

        depth_frame = frames.get_depth_frame()
        if depth_frame is None:
            return

        height = depth_frame.get_height()
        width = depth_frame.get_width()
        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_data = depth_data.reshape((height, width))
        scale = depth_frame.get_depth_scale()

        depth_data = depth_data.astype(np.float32) * scale
        center_y = int(height / 2)
        center_x = int(width / 2)
        center_distance = depth_data[center_y, center_x]
        # print("center distance: ", center_distance)

        # try non-blocking put; drop oldest if queue is full
        try:
            self.out_q.put_nowait(Sample(time.time_ns(), "depth", depth_data))
        except:
            # queue full – discard oldest and insert newest to keep it fresh
            try: self.out_q.get_nowait()
            except: pass
            self.out_q.put_nowait(Sample(time.time_ns(), "depth", depth_data))


# ─────────────────────────────────────────────────────────────────────
# Stand-alone smoke test
#     sudo python -m depthCamera_SDK.depth_threading
if __name__ == "__main__":
    import sys
    from queue import Queue, Empty

    q = Queue()
    dr = DepthReader(q)
    dr.start()
    frame_count = 0
    t0 = None
    try:
        while True:
            try:
                samp = q.get(timeout=0.5)
                frame_count += 1
                print(f"depth shape = {samp.data.shape}, mean = {samp.data.mean():.1f} mm "
                      f"{samp.data[100:150, 320]}")
                if t0 is None:
                    t0 = time.perf_counter()
            except Empty:
                pass

            # Check elapsed time every iteration, not just after a frame
            if t0 is not None and time.perf_counter() - t0 >= 10:
                elapsed = time.perf_counter() - t0
                fps = frame_count / elapsed
                print(f"Captured {frame_count} frames in {elapsed:.2f} seconds. FPS: {fps:.2f}")
                break
    finally:
        dr.stop()
        dr.join()