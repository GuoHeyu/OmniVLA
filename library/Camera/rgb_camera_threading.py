import cv2
import time
import threading
from queue import Queue
from dataclasses import dataclass
import numpy as np
from pathlib import Path

def get_camera_index_from_unix_port(port: Path) -> int:
    return int(str(port.resolve()).removeprefix("/dev/video"))

@dataclass
class Sample:
    """
    ts_ns : int         # timestamp in nanoseconds
    sensor: str         # sensor name, e.g., 'video'
    data  : np.ndarray  # the captured frame
    """
    ts_ns: int
    sensor: str
    data: np.ndarray

class VideoReader(threading.Thread):
    """
    Threaded video capture class. Reads frames from a USB/CSIC camera,
    wraps each in a Sample, and pushes to an output queue.

    Args:
        cam_idx (int): camera index for cv2.VideoCapture
        out_q (Queue): queue to put Sample objects into
        width (int): desired frame width
        height (int): desired frame height
        fps (int): capture frame rate hint
    """
    def __init__(
        self,
        cam_idx: int,
        out_q: Queue,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30
    ):
        super().__init__(name="VideoReader", daemon=True)
        self.cam_idx = cam_idx
        self.q = out_q
        self.width = width
        self.height = height
        self.fps = fps
        self._stop_event = threading.Event()

    def stop(self) -> None:
        """Signal the thread to stop capturing."""
        self._stop_event.set()

    def run(self) -> None:
        """Capture loop: open camera, read frames, and enqueue Sample objects."""
        
        # cap = cv2.VideoCapture("http://localhost:8090/feed.mjpg")  # Use this tool to disable auto focus of both cameras: https://github.com/PatBQc/SeriousWebcamSettings
        # cap = cv2.VideoCapture("/dev/v4l/by-id/usb-SN0002_2K_USB_Camera_46435000_P030300_SN0002-video-index0") # top
        self.port = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB2.0_CAM1_USB2.0_CAM1-video-index0" # arm
        # self.port = "/dev/v4l/by-id/usb-SN0002_2K_USB_Camera_46435000_P030D00_SN0002-video-index0" # front
        # self.port = "/dev/v4l/by-id/usb-SN0002_2K_USB_Camera_46435000_P030300_SN0002-video-index0" # top (video 6)
        self.cam_idx = get_camera_index_from_unix_port(Path(self.port))
        print(f"[VideoReader] Using camera index: {self.cam_idx}")
        cap = cv2.VideoCapture(self.cam_idx)

        # cap = cv2.VideoCapture("/dev/v4l/by-id/usb-SN0002_2K_USB_Camera_46435000_P030D00_SN0002-video-index0") # front   
        
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")) # Only MJPG support 30FPS at 2K resolution
        # apply resolution and fps settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not cap.isOpened():
            print(f"[VideoReader] Failed to open camera index {self.cam_idx}")
            return

        print(f"[VideoReader] Started on camera {self.cam_idx}: {self.width}x{self.height}@{self.fps}fps")
        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    if self._stop_event.is_set():
                        break
                    continue
                ts = time.time_ns()
                # frame = cv2.flip(frame, 0)
                # enqueue a copy to avoid overwrite
                try:
                    self.q.put(Sample(ts, "video", frame.copy()))
                except Exception as e:
                    if self._stop_event.is_set():
                        break
                    print(f"[VideoReader] Error putting frame to queue: {e}")
        except Exception as e:
            print(f"[VideoReader] Error in capture loop: {e}")
        finally:
            cap.release()
            print(f"[VideoReader] Camera {self.cam_idx} released.")


if __name__ == "__main__":
    """
    Smoke test for VideoReader:
    Usage:
        cd /home/msrawireless/MSRA_robotic_wireless/library/
        python -m Camera.rgb_camera_threading
    - Captures for ~5 seconds and prints frame shapes
    """
    from queue import Queue, Empty
    import time
    # Try relative import first, fall back to absolute
    try:
        from .find_usb_camera import find_video_devices_by_name
    except ImportError:
        from find_usb_camera import find_video_devices_by_name

    # cam_idx = int(find_video_devices_by_name("2K USB Camera")[0][-1])
    cam_idx = 0

    # Start reader
    q = Queue()
    vr = VideoReader(cam_idx=cam_idx, out_q=q, width=1920, height=1080, fps=30)
    vr.start()

    # Wait for the first frame
    print("Waiting for first frame...")
    while True:
        try:
            s = q.get(timeout=1)
            print(f"First frame received: shape={s.data.shape}, ts={s.ts_ns}")
            break
        except Empty:
            pass

    # Now start timing
    frame_count = 1
    t_start = time.time()

    cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
    try:
        while True:
            # Break if 5 seconds have passed since t_start
            if time.time() - t_start >= 100000:
                break
            try:
                s = q.get(timeout=1)
                frame_count += 1
                # print(f"Frame received: shape={s.data.shape}, ts={s.ts_ns}")
                cv2.imshow("Video", s.data)
                if s.data is not None:
                    print(f"Frame {frame_count} received: shape={s.data.shape}, ts={s.ts_ns}")
                else:
                    print(f"Frame {frame_count} received: None")
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            except Empty:
                pass
    finally:
        elapsed = time.time() - t_start
        fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"Captured {frame_count} frames in {elapsed:.2f} seconds ({fps:.2f} FPS)")
        vr.stop()
        vr.join()
        cv2.destroyAllWindows()
