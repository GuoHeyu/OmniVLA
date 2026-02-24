# rgb_camera_threading_three_save.py
import cv2
import time
import threading
import signal
from queue import Queue, Empty
from dataclasses import dataclass
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from datetime import datetime
from PIL import Image


def rotate_and_crop_cv2(img, *,
                        angle=0.0,
                        x0_rel=0.06, x1_rel=0.75,
                        y0_rel=0.11, y1_rel=0.56):
    """Rotate (if angle != 0) and crop an image.
       Returns in the same format (PIL or NumPy BGR) it received.
    """
    # ── normalise to NumPy/BGR ───────────────────────────────────────────────
    pil_in = isinstance(img, Image.Image)
    if pil_in:
        img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    h, w = img.shape[:2]

    # ── fast-path: skip rotation when angle is zero-ish ─────────────────────
    if abs(angle) > 1e-3:
        # rotation matrix about the centre
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)

        # expand canvas so nothing gets clipped (PIL’s expand=True behaviour)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)

        # shift the image to the new centre
        M[0, 2] += (new_w / 2) - w / 2
        M[1, 2] += (new_h / 2) - h / 2

        img = cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_LINEAR)
        h, w = img.shape[:2]

    # ── crop ────────────────────────────────────────────────────────────────
    x0, x1 = int(x0_rel * w), int(x1_rel * w)
    y0, y1 = int(y0_rel * h), int(y1_rel * h)
    img = img[y0:y1, x0:x1]

    # ── convert back if needed ──────────────────────────────────────────────
    if pil_in:
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    return img


# ---------- Utils / Models ----------
def get_camera_index_from_unix_port(port: Path) -> int:
    return int(str(port.resolve()).removeprefix("/dev/video"))

@dataclass
class Sample:
    ts_ns: int
    sensor: str
    data: np.ndarray

# ---------- Video Reader ----------
class VideoReader(threading.Thread):
    """
    Threaded video capture for a single camera.
    Pushes Sample into out_q until stop_event is set.
    """
    def __init__(
        self,
        name: str,
        cam_idx: Optional[int],
        dev_path: Optional[str],
        out_q: Queue,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        stop_event: Optional[threading.Event] = None
    ):
        super().__init__(name=f"VideoReader-{name}", daemon=True)
        self.reader_name = name
        self.q = out_q
        self.width = width
        self.height = height
        self.fps = fps
        self._stop_event = stop_event or threading.Event()
        self.cam_idx = cam_idx
        self.dev_path = dev_path
        self._cap = None

        # stats
        self.frames = 0
        self.t0 = None
        self.last_fps = 0.0

    def stop(self) -> None:
        self._stop_event.set()

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if self.dev_path:
            try:
                idx = get_camera_index_from_unix_port(Path(self.dev_path))
            except Exception:
                cap = cv2.VideoCapture(self.dev_path)
                return cap if cap.isOpened() else None
        else:
            idx = self.cam_idx if self.cam_idx is not None else 0

        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        # MJPG to keep 2K@30 viable on many UVC cams
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        return cap

    def run(self) -> None:
        self._cap = self._open_capture()
        if self._cap is None or not self._cap.isOpened():
            print(f"[{self.reader_name}] Failed to open camera (idx={self.cam_idx}, path={self.dev_path})")
            return

        print(f"[{self.reader_name}] Started: {self.width}x{self.height}@{self.fps}fps")
        self.t0 = time.time()
        try:
            while not self._stop_event.is_set():
                ok, frame = self._cap.read()
                if not ok:
                    time.sleep(0.002)
                    continue
                ts = time.time_ns()
                self.frames += 1
                try:
                    # Drop if GUI can't keep up (keeps FPS test honest)
                    self.q.put_nowait(Sample(ts, self.reader_name, frame))
                except Exception:
                    pass

                # quick moving FPS calc (every ~1s)
                t = time.time()
                if t - self.t0 >= 1.0:
                    self.last_fps = self.frames / (t - self.t0)
                    self.t0 = t
                    self.frames = 0
        except Exception as e:
            print(f"[{self.reader_name}] Error: {e}")
        finally:
            try:
                self._cap.release()
            except Exception:
                pass
            print(f"[{self.reader_name}] Stopped.")

# ---------- Image Saver ----------
class ImageSaver(threading.Thread):
    """
    Asynchronous saver that writes frames to disk without blocking capture.
    Consumes tuples (cam_name, ts_ns, frame, run_id).
    """
    def __init__(self, base_dir: Path, stop_event: threading.Event, max_queue: int = 500):
        super().__init__(name="ImageSaver", daemon=True)
        self.stop_event = stop_event
        self.q: Queue[Tuple[str, int, np.ndarray, str]] = Queue(maxsize=max_queue)
        self.base = base_dir
        self.base.mkdir(parents=True, exist_ok=True)
        self.saved_count: Dict[str, int] = {}
        self.lock = threading.Lock()

    def enqueue(self, cam: str, ts_ns: int, frame: np.ndarray, run_id: str):
        try:
            self.q.put_nowait((cam, ts_ns, frame.copy(), run_id))
        except Exception:
            # Queue full -> drop to avoid backpressure on FPS
            pass

    def run(self):
        while not self.stop_event.is_set():
            try:
                cam, ts_ns, frame, run_id = self.q.get(timeout=0.1)
            except Empty:
                continue
            try:
                # Folder per run, per camera
                out_dir = self.base / f"run_{run_id}" / cam
                out_dir.mkdir(parents=True, exist_ok=True)
                # Filename: camera_ts.jpg
                fn = out_dir / f"{cam}_{ts_ns}.jpg"
                # In ImageSaver.run() and final drain loop, replace the encoding section:
                ok, buf = cv2.imencode(".png", frame)   # PNG encoding (lossless)
                if ok:
                    with open(fn.with_suffix(".png"), "wb") as f:
                        f.write(buf.tobytes())
                    with self.lock:
                        self.saved_count[cam] = self.saved_count.get(cam, 0) + 1
            except Exception as e:
                print(f"[ImageSaver] Save error: {e}")

        # Drain remaining quickly on exit
        while True:
            try:
                cam, ts_ns, frame, run_id = self.q.get_nowait()
            except Empty:
                break
            try:
                out_dir = self.base / f"run_{run_id}" / cam
                out_dir.mkdir(parents=True, exist_ok=True)
                fn = out_dir / f"{cam}_{ts_ns}.jpg"
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    with open(fn, "wb") as f:
                        f.write(buf.tobytes())
                    with self.lock:
                        self.saved_count[cam] = self.saved_count.get(cam, 0) + 1
            except Exception:
                pass
        print("[ImageSaver] Stopped.")

# ---------- Multi-camera runner ----------
class MultiCamRunner:
    def __init__(
        self,
        cams: List[Dict],
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        save_base: Path = Path("./captures"),
        burst_count: int = 100
    ):
        self.stop_event = threading.Event()
        self.gui_queues: Dict[str, Queue] = {}
        self.readers: Dict[str, VideoReader] = {}
        self.perf_total_frames: Dict[str, int] = {}
        self.perf_start_time: Dict[str, float] = {}

        # Saving controls
        self.saver = ImageSaver(save_base, self.stop_event, max_queue=1000)
        self.save_enabled = False
        self.burst_remaining: Dict[str, int] = {}
        self.burst_default = burst_count
        self.current_run_id = None  # set when saving toggled on

        for cam in cams:
            name = cam["name"]
            self.gui_queues[name] = Queue(maxsize=5)
            reader = VideoReader(
                name=name,
                cam_idx=cam.get("cam_idx"),
                dev_path=cam.get("dev_path"),
                out_q=self.gui_queues[name],
                width=width, height=height, fps=fps,
                stop_event=self.stop_event
            )
            self.readers[name] = reader
            self.perf_total_frames[name] = 0
            self.perf_start_time[name] = time.time()
            self.burst_remaining[name] = 0

    def start(self):
        self.saver.start()
        for r in self.readers.values():
            r.start()

    def stop(self):
        self.stop_event.set()
        for r in self.readers.values():
            r.join(timeout=2.0)
        self.saver.join(timeout=3.0)
        cv2.destroyAllWindows()

    def _toggle_saving(self):
        self.save_enabled = not self.save_enabled
        if self.save_enabled and self.current_run_id is None:
            # New run folder
            self.current_run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            print(f"[SAVE] Started continuous saving -> captures/run_{self.current_run_id}")
        elif not self.save_enabled:
            print(f"[SAVE] Stopped continuous saving.")

    def _submit_burst(self):
        for name in self.readers.keys():
            self.burst_remaining[name] += self.burst_default
        # ensure a run id exists for bursts
        if self.current_run_id is None:
            self.current_run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"[SAVE] Burst submitted: +{self.burst_default} frames per camera (total queued targets: "
              f"{ {k:v for k,v in self.burst_remaining.items()} }) -> captures/run_{self.current_run_id}")

    def run(self):
        self.start()
        # Prepare windows
        for name in self.readers.keys():
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)

        try:
            while not self.stop_event.is_set():
                for name, q in self.gui_queues.items():
                    try:
                        s = q.get_nowait()
                    except Empty:
                        continue

                    self.perf_total_frames[name] += 1

                    # Draw quick FPS overlay
                    fps_txt = f"{self.readers[name].last_fps:.1f} FPS"
                    frame = s.data
                    try:
                        cv2.putText(frame, fps_txt, (12, 32),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                    except Exception:
                        pass
                    if name == "Top":
                        frame = rotate_and_crop_cv2(frame, angle=0,
                                                    x0_rel=.18, x1_rel=.77,
                                                    y0_rel=.07, y1_rel=.85)
                    cv2.imshow(name, frame)

                    # Decide whether to save this frame (non-blocking enqueue)
                    should_save = self.save_enabled or (self.burst_remaining[name] > 0)
                    if should_save and self.current_run_id is not None:
                        self.saver.enqueue(name, s.ts_ns, frame, self.current_run_id)
                        if self.burst_remaining[name] > 0:
                            self.burst_remaining[name] -= 1

                # Global key handler
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'):
                    self.stop_event.set()
                elif k == ord('s'):
                    self._toggle_saving()
                elif k == ord('b'):
                    self._submit_burst()

                time.sleep(0.001)
        except KeyboardInterrupt:
            self.stop_event.set()
        finally:
            # Final per-camera stats
            print("\n=== Session summary ===")
            for name in self.readers.keys():
                dt = max(1e-6, time.time() - self.perf_start_time[name])
                total = self.perf_total_frames[name]
                print(f"[{name}] {total} frames over {dt:.2f}s -> {total/dt:.2f} FPS")

            # Saver stats
            with self.saver.lock:
                saved = dict(self.saver.saved_count)
            if self.current_run_id:
                print(f"[SAVE] Output root: captures/run_{self.current_run_id}")
            if saved:
                for cam, cnt in saved.items():
                    print(f"[SAVE] {cam}: {cnt} files")
            else:
                print("[SAVE] No files written.")
            self.stop()

def main():
    # Replace these with your three devices (/dev/v4l/by-id/... recommended) OR set cam_idx.
    CAMS = [
        { "name": "Front", "dev_path": "/dev/v4l/by-id/usb-SN0002_2K_USB_Camera_46435000_P030D00_SN0002-video-index0", "cam_idx": None },
        { "name": "Top",   "dev_path": "/dev/v4l/by-id/usb-SN0002_2K_USB_Camera_46435000_P030300_SN0002-video-index0", "cam_idx": None },
        { "name": "Arm",   "dev_path": "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB2.0_CAM1_USB2.0_CAM1-video-index0", "cam_idx": None },
    ]

    runner = MultiCamRunner(
        CAMS,
        width=1920, height=1080, fps=30,
        save_base=Path("./captures"),
        burst_count=100  # frames per camera when pressing 'b'
    )

    # Ctrl+C support
    def _sigint_handler(sig, frame):
        runner.stop_event.set()
    signal.signal(signal.SIGINT, _sigint_handler)

    runner.run()

if __name__ == "__main__":
    main()
