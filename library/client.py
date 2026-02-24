#!/usr/bin/env python3
import socket
import struct
import threading
import queue
import io
import numpy as np
import argparse
import time

from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
import paramiko

# Try relative import first, fall back to absolute
try:
    from .thermalCamera.thermal_threading import save_thermal_frame
except ImportError:
    from thermalCamera.thermal_threading import save_thermal_frame

from dataclasses import dataclass

# — Configuration —
PI_IP   = "10.42.0.2"   # ← your Pi’s Ethernet IP
PI_PORT = 8002            # ← must match server port
USERNAME = "pi"
PASSWORD = "wireless"

# — Thread‐safe queue and shutdown event —
frame_q    = queue.Queue(maxsize=64)
stop_event = threading.Event()

@dataclass
class Sample:
    ts_ns:  int
    sensor: str           = "thermal"
    data:   np.ndarray    = None

class ThermalReaderClient(threading.Thread):
    """
    Connects to the Pi, receives raw numpy blobs, decodes them,
    and enqueues the numpy arrays for saving.
    """
    def __init__(self, ip, port, out_q, _stop_evt=None):
        super().__init__(daemon=True)
        self.ip       = ip
        self.port     = port
        self.out_q    = out_q
        if _stop_evt is None:
            self._stop_evt = threading.Event()
        else:
            self._stop_evt = _stop_evt

    def stop(self):
        """Signal the thread to stop receiving frames."""
        self._stop_evt.set()

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((self.ip, self.port))
        print(f"[Receiver] Connected to {self.ip}:{self.port}")

        buf       = b""
        hdr_size  = struct.calcsize(">I")
        try:
            while not self._stop_evt.is_set():
                # 1) Read the 4-byte length header
                while len(buf) < hdr_size:
                    pkt = sock.recv(4096)
                    if not pkt:
                        raise ConnectionError("Server closed connection")
                    buf += pkt
                payload_len = struct.unpack(">I", buf[:hdr_size])[0]
                buf = buf[hdr_size:]

                # 2) Read the full numpy blob
                while len(buf) < payload_len:
                    buf += sock.recv(4096)
                blob, buf = buf[:payload_len], buf[payload_len:]

                # 3) Decode to numpy array and enqueue
                arr = np.load(io.BytesIO(blob), allow_pickle=False)
                        # try non-blocking put; drop oldest if queue is full
                try:
                    self.out_q.put_nowait(Sample(time.time_ns(), "thermal", arr))
                except:
                    # queue full – discard oldest and insert newest to keep it fresh
                    try: self.out_q.get_nowait()
                    except: pass
                    self.out_q.put_nowait(Sample(time.time_ns(), "thermal", arr))

        except Exception as e:
            print(f"[Receiver] Error: {e}")
        finally:
            sock.close()
            print("[Receiver] Stopped")


def dispatch_save(arr, idx):
    """
    Called in worker process: saves one frame using the existing function.
    """
    filename = THERMAL_DIR / f"thermal_frame_{idx:03d}.png"
    save_thermal_frame(arr, str(filename))


class FrameDispatcher(threading.Thread):
    """
    Pulls arrays off the queue and submits them to cpu_pool for saving.
    """
    def __init__(self, in_q, cpu_pool, _stop_evt):
        super().__init__(daemon=True)
        self.in_q     = in_q
        self.cpu_pool = cpu_pool
        self._stop_evt = _stop_evt
        self.counter  = 0

    def run(self):
        while not (self._stop_evt.is_set() and self.in_q.empty()):
            try:
                samp = self.in_q.get(timeout=0.5)
                arr = samp.data
            except queue.Empty:
                continue

            # Submit to the CPU‐bound pool for saving
            # self.cpu_pool.submit(dispatch_save, arr, self.counter)
            print(f"Received and reload a frame: {arr.shape}, {self.counter}. Max: {np.max(arr)}, Min: {np.min(arr)}")
            self.counter += 1

        print(f"[Dispatcher] Stopped after scheduling {self.counter} frames")


if __name__ == "__main__":
    # — Prepare session directories —
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    BASE_DIR    = Path("sensor_data") / f"session_{ts}"
    THERMAL_DIR = BASE_DIR / "thermal"
    THERMAL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Thermal camera client with duration control")
    parser.add_argument("--duration", type=float, default=None, 
                       help="Duration in seconds to run before auto-exit (default: run until Ctrl+C)")
    args = parser.parse_args()
    
    # Record start time for FPS calculation
    start_time = time.time()
    
    # 1) Create a pool of worker processes for CPU‐bound image colormap
    cpu_pool = ProcessPoolExecutor(max_workers=4)

    # 2) Start the receiver and dispatcher threads
    receiver   = ThermalReaderClient(PI_IP, PI_PORT, frame_q, stop_event)
    dispatcher = FrameDispatcher(frame_q, cpu_pool, stop_event)
    receiver.start()
    dispatcher.start()

    if args.duration:
        print(f"Streaming & saving with cpu_pool for {args.duration} seconds… Press Ctrl+C to quit early.")
    else:
        print("Streaming & saving with cpu_pool… Press Ctrl+C to quit.")
    
    try:
        # Keep main thread alive until receiver exits, user interrupts, or duration reached
        if args.duration:
            end_time = start_time + args.duration
            while receiver.is_alive() and time.time() < end_time:
                remaining_time = end_time - time.time()
                receiver.join(timeout=min(1, remaining_time))
            
            # If duration reached, signal shutdown
            if time.time() >= end_time:
                print(f"\n[Main] Duration of {args.duration} seconds reached")
                stop_event.set()
        else:
            while receiver.is_alive():
                receiver.join(timeout=1)
    except KeyboardInterrupt:
        print("\n[Main] Shutdown signal received")
        stop_event.set()
    
    # Record end time
    end_time = time.time()
    total_duration = end_time - start_time
    # Calculate and display FPS
    total_frames = dispatcher.counter
    fps = total_frames / total_duration if total_duration > 0 else 0
    
    # Wait for threads to finish
    receiver.join()
    dispatcher.join()

    # 3) Wait for all dispatched save tasks to complete
    cpu_pool.shutdown(wait=True)
    
    
    print(f"Session completed:")
    print(f"  Total frames: {total_frames}")
    print(f"  Total duration: {total_duration:.2f} seconds")
    print(f"  Average FPS: {fps:.2f}")
    print("All frames saved. Exiting.")
