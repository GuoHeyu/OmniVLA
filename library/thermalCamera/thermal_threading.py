import cv2
import time
import threading
import sys
import os
from queue import Queue
from dataclasses import dataclass
import numpy as np
from datetime import datetime

# # Add the thermal camera path to sys.path
# thermal_camera_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../library/thermalCamera'))
# if thermal_camera_path not in sys.path:
#     sys.path.append(thermal_camera_path)

# import irpythermal

# Try relative import first, fall back to absolute
try:
    from . import irpythermal
except ImportError:
    import irpythermal

@dataclass
class Sample:
    """
    ts_ns : int         # timestamp in nanoseconds
    sensor: str         # sensor name, e.g., 'thermal'
    data  : any         # the captured temperature frame or raw data
    """
    ts_ns: int
    sensor: str
    data: any

class ThermalReader(threading.Thread):
    """
    Threaded thermal camera reader. Captures temperature frames
    and pushes Sample objects into an output queue.

    Args:
        out_q (Queue): queue to put Sample objects into
        rawcam (bool): if True, use raw camera mode
        device_path (str): path or index for cv2.VideoCapture
        offset (float): fixed offset for temperature data
        fps (int): target frame rate for reading (we need to set to 30 to have a FPS of 25)
    """
    def __init__(
        self,
        out_q: Queue,
        rawcam: bool = True,
        device_path: str = None,
        offset: float = None,
        fps: int = 30
    ):
        super().__init__(name="ThermalReader", daemon=True)
        self.q = out_q
        self.fps = fps
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.clear()  # paused

        # Initialize thermal camera with proper parameters
        camera_kwargs = {}
        if rawcam:
            camera_kwargs["camera_raw"] = True
        if device_path:
            cv2_cam = cv2.VideoCapture(device_path)
            camera_kwargs["video_dev"] = cv2_cam
        if offset:
            camera_kwargs["fixed_offset"] = offset
            
        self.camera = irpythermal.Camera(**camera_kwargs)

    def pause(self):
        """Stop producing frames (without tearing down the device)."""
        self._pause_event.clear()

    def resume(self):
        """Start producing frames."""
        self._pause_event.set()

    def stop(self) -> None:
        """Signal the thread to stop capturing."""
        self._stop_event.set()
        # also wake the run loop if we're paused
        self._pause_event.set()

    def run(self) -> None:
        """Capture loop: grab thermal frames and enqueue Sample objects."""
        print(f"[ThermalReader] Started: fps={self.fps}")
        try:
            while not self._stop_event.is_set():
                if not self._pause_event.is_set():
                    try:
                        while True:
                            self.q.get_nowait()
                    except Exception:
                        pass
                    # Sleep lightly and re-check pause/stop flags
                    self._pause_event.wait(0.1)
                    continue
                # Get processed temperature frame using get_frame()
                frame = self.camera.get_frame()
                ts = time.time_ns()
                self.q.put(Sample(ts, "thermal", frame))
                # throttle to target fps
                time.sleep(1.0 / self.fps)
        except Exception as e:
            print(f"[ThermalReader] Error in capture loop: {e}")
        finally:
            # clean up camera resource
            try:
                self.camera.release()
                print("[ThermalReader] Camera released successfully")
            except Exception as e:
                print(f"[ThermalReader] Error releasing camera: {e}")
            print("[ThermalReader] Stopped.")

def save_thermal_frame(frame, filename=None, colormap='inferno'):
    """
    Fast thermal frame saving using OpenCV and NumPy (much faster than matplotlib)
    
    Args:
        frame: numpy array containing temperature data
        filename: output filename (if None, generates timestamp-based name)
        colormap: colormap name ('inferno', 'hot', 'jet', 'gray', etc.)
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"thermal_frame_{timestamp}.png"
    
    # Normalize frame to 0-255 range
    frame_min = np.min(frame)
    frame_max = np.max(frame)
    
    if frame_max > frame_min:
        # Normalize to 0-255
        normalized = ((frame - frame_min) / (frame_max - frame_min) * 255).astype(np.uint8)
    else:
        # Handle edge case where all values are the same
        normalized = np.zeros_like(frame, dtype=np.uint8)
    
    # Apply colormap using OpenCV
    if colormap == 'inferno':
        # Inferno-like colormap using OpenCV
        colored_frame = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    elif colormap == 'hot':
        colored_frame = cv2.applyColorMap(normalized, cv2.COLORMAP_HOT)
    elif colormap == 'jet':
        colored_frame = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    elif colormap == 'viridis':
        colored_frame = cv2.applyColorMap(normalized, cv2.COLORMAP_VIRIDIS)
    elif colormap == 'plasma':
        colored_frame = cv2.applyColorMap(normalized, cv2.COLORMAP_PLASMA)
    elif colormap == 'gray':
        colored_frame = cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)
    else:
        # Default to inferno if unknown colormap
        colored_frame = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    
    # Save using OpenCV (much faster than matplotlib)
    success = cv2.imwrite(filename, colored_frame)
    
    if success:
        print(f"Saved thermal frame: {filename} (temp range: {frame_min:.2f} - {frame_max:.2f}°C)")
    else:
        print(f"Failed to save thermal frame: {filename}")
    
    return filename

if __name__ == "__main__":
    # Simple test of ThermalReader with frame saving
    # cd /home/msrawireless/MSRA_robotic_wireless/library/
    # sudo /home/msrawireless/anaconda3/envs/lerobot/bin/python -m thermalCamera.thermal_threading
    from queue import Queue
    q = Queue()

    tr = ThermalReader(q, rawcam=True, device_path=None, offset=None, fps=30)
    tr.start()
    t0 = time.time()
    frame_count = 0
    save_interval = 1e7  # Save every 25 frames (approximately 1 second at 25 FPS)
    
    try:
        print("Starting thermal camera test for 5 seconds...")
        print(f"Will save frames every {save_interval} frames...")
        
        while time.time() - t0 < 5:
            try:
                samp = q.get(timeout=1)
                frame_count += 1
                
                # Display frame info
                print(f"{samp.sensor} frame {frame_count}: shape={samp.data.shape}, "
                      f"temp_range=[{samp.data.min():.2f}, {samp.data.max():.2f}]°C")
                
                # Save frame periodically
                if frame_count % save_interval == 0:
                    filename = f"thermal_frame_{frame_count:03d}.png"
                    save_thermal_frame(samp.data, filename)
                
            except:
                print("No frame received (timeout)")
                break
                
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        tr.stop()
        tr.join()
        elapsed = time.time() - t0
        fps_actual = frame_count / elapsed if elapsed > 0 else 0
        print(f"Captured {frame_count} frames in {elapsed:.2f} seconds (FPS: {fps_actual:.2f})")
        
        # Save the last frame as well
        if frame_count > 0:
            # Get the last frame from queue if available
            try:
                last_samp = q.get_nowait()
                save_thermal_frame(last_samp.data, "thermal_frame_last.png")
            except:
                pass
        
        print("Test completed. Check the saved thermal frame images.")
