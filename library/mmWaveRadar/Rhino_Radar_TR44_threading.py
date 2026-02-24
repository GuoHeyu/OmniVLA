# sensors/radar.py
import logging
import time, serial, threading
import numpy as np
from queue import Queue
from typing import Optional
from dataclasses import dataclass
import traceback
import cv2
import io
import struct
import socket

# Try relative import first, fall back to absolute
try:
    from .test_serial_ports import test_serial_ports
    from .offline_2D_plot import calculate_range_fft, get_2D_feature_map
except ImportError:
    from test_serial_ports import test_serial_ports
    try:
        from offline_2D_plot import calculate_range_fft, get_2D_feature_map
    except ImportError:
        # Fallback for when running as standalone
        calculate_range_fft = None
        get_2D_feature_map = None

@dataclass
class Sample:
    ts_ns:  int
    sensor: str
    data:   np.ndarray        # sup-frame

class RadarReader(threading.Thread):
    N_TX, N_RX, N_ADC = 4, 4, 64
    FRAME_SZ = N_TX * N_RX * N_ADC
    BYTES    = FRAME_SZ * 2
    HDR, TAIL = b'\xA1\xA1', b'\xB1\xB1'

    def __init__(
        self, 
        port: None, 
        out_q: Queue, 
        baud=3_000_000,
        window_size: int = 5,
        showFigure: bool = False,
        visStep: int = 10,
        imgMin: float = 10e3,
        imgMax: float = 5e8,
        verbose: bool = False,
        decibel: bool = False
    ):
        super().__init__(name="RadarReader", daemon=True)
        self.baud, self.q = baud, out_q
        self.port = test_serial_ports() if port is None else str(port)

        self._stop_event = threading.Event()
        self._buf  = bytearray()

        # Visualization parameters
        self.window_size = window_size
        self.range_bins = np.arange(15, 25, 1)
        self.window_data = None
        self.wnd_idx = 0
        self.showFigure = showFigure
        self.visStep = visStep
        self.imgMin = imgMin
        self.imgMax = imgMax
        self._frame_count = 0
        self.verbose = verbose
        self.decibel = decibel

        # Try to load reference FFT
        try:
            self.ref_fft = np.load('./library/mmWaveRadar/ref_range_fft.npy')
        except (FileNotFoundError, ValueError):
            try:
                self.ref_fft = np.load('./mmWaveRadar/ref_range_fft.npy')
            except (FileNotFoundError, ValueError):
                self.ref_fft = None
                if verbose:
                    print("Warning: Could not load reference FFT file")

    def stop(self): self._stop_event.set()
    def run(self):
        try:
            with serial.Serial(self.port, self.baud, timeout=1) as ser:
                ser.write(b"scan start\n")
                while not self._stop_event.is_set():
                    self._buf.extend(ser.read(ser.in_waiting or 1))
                    h = self._buf.find(self.HDR)
                    if h == -1: continue
                    t = self._buf.find(self.TAIL, h+2)
                    if t == -1: continue
                    frame = self._buf[h+2:t]; del self._buf[:t+2]
                    if len(frame) != self.BYTES: continue

                    f = (np.frombuffer(frame, dtype=np.int16)
                        .reshape(self.N_TX, self.N_RX, self.N_ADC))  # (4 TX, 4 RX, 64 ADC)
                    sample = Sample(time.time_ns(), "radar", f.copy())
                    self.q.put(sample)

                    # --- visualization ---
                    if self.showFigure and calculate_range_fft is not None:
                        self._frame_count += 1

                        fft = calculate_range_fft(f.flatten())
                        # allocate window buffer on first go
                        if self.window_data is None:
                            self.window_data = np.zeros(
                                (self.window_size,) + fft.shape, dtype=fft.dtype
                            )
                        self.window_data[self.wnd_idx] = fft
                        self.wnd_idx = (self.wnd_idx + 1) % self.window_size

                        if self._frame_count % self.visStep == 0:
                            mean_fft = self.window_data.mean(axis=0)
                            if self.ref_fft is not None:
                                mean_fft = mean_fft - self.ref_fft
                            
                            img = get_2D_feature_map(mean_fft, range_bins=self.range_bins)
                            if self.decibel:
                                img = 10 * np.log10(img + 1e-6)
                            if self.verbose:
                                print(f"Frame {self._frame_count}: ts={sample.ts_ns}, vmin={img.min():.1f}, vmax={img.max():.1f}, shape={img.shape}")
                            
                            # clip & normalize to 0–255
                            clipped = np.clip(img, self.imgMin, self.imgMax)
                            normed = ((clipped - self.imgMin)
                                      / (self.imgMax - self.imgMin)
                                      * 255).astype(np.uint8)
                            colored = cv2.applyColorMap(normed, cv2.COLORMAP_JET)
                            
                            # Scale up the radar image
                            scale = 8  # 8x larger
                            img_large = cv2.resize(colored, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                            img_large = cv2.flip(img_large, 0)  # flip vertically
                            h, w = img_large.shape[:2]
                            
                            # x‑label at bottom center
                            cv2.putText(
                                img_large,
                                "Azimuth",
                                (w//2 - 30, h - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (255, 255, 255),
                                1,
                            )

                            # y‑label on left (horizontal text—cv2 can't easily rotate fonts)
                            cv2.putText(
                                img_large,
                                "Elevation",
                                (10, h//2),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (255, 255, 255),
                                1,
                            )
                            cv2.imshow("Radar Top Azimuth-Elevation Plot", img_large)
                            cv2.waitKey(1)

                ser.write(b"scan stop\n")
        except serial.SerialException:
            logging.warning("Lost serial port %s - retrying in 1 s", self.port)
            time.sleep(1)
        finally:
            if self.showFigure:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    """
    Stand-alone smoke-test:
      $ cd /home/msrawireless/MSRA_robotic_wireless/library
      $ sudo /home/msrawireless/anaconda3/envs/lerobot/bin/python -m mmWaveRadar.Rhino_Radar_TR44_threading /dev/ttyUSB1
    Collects for ~3 s, prints the mean of each sup-frame, then exits.
    
    To enable real-time visualization, pass --viz flag:
      $ python -m mmWaveRadar.Rhino_Radar_TR44_threading --viz
    """
    import sys, time
    from queue import Queue, Empty
    import argparse

    parser = argparse.ArgumentParser(description='Radar Real-time Visualization Example')
    parser.add_argument('--port', type=str, default='COM6', 
                        help='Serial port (e.g., COM3 on Windows, /dev/ttyUSB0 on Linux)')
    parser.add_argument('--duration', type=int, default=30, 
                        help='Duration to run in seconds (default: 30)')
    parser.add_argument('--window-size', type=int, default=5,
                        help='Moving window size for averaging (default: 5)')
    parser.add_argument('--vis-step', type=int, default=5,
                        help='Update visualization every N frames (default: 5)')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose output')
    parser.add_argument('--no-viz', action='store_true',
                        help='Disable visualization (data collection only)')
    parser.add_argument('--decibel', action='store_true', default=True,
                        help='Use decibel scale for visualization')
    
    args = parser.parse_args()

    # Create queue for radar data
    q = Queue()
    
    # Create RadarReader with visualization parameters
    rd = RadarReader(
        port=args.port,
        out_q=q,
        window_size=args.window_size,
        showFigure=not args.no_viz,
        visStep=args.vis_step,
        imgMin=10e3,
        imgMax=5e8,
        verbose=args.verbose,
        decibel=args.decibel
    )
    
    print(f"Starting RadarReader with:")
    print(f"  Port: {rd.port}")
    print(f"  Visualization: {'ON' if not args.no_viz else 'OFF'}")
    print(f"  Window size: {args.window_size}")
    print(f"  Vis step: {args.vis_step}")
    print(f"  Duration: {args.duration}s")
    
    if not args.no_viz:
        print("Press 'q' in the radar window or Ctrl+C to exit early")
    
    rd.start()
    
    t0 = time.time()
    frame_count = 0
    
    try:
        while True:
            elapsed = time.time() - t0
            if elapsed >= args.duration:
                break
                
            try:
                s = q.get(timeout=0.5)
                frame_count += 1
                
                if args.verbose or args.no_viz:
                    print(f"Frame {frame_count}: mean={s.data.mean():.1f}, "
                          f"shape={s.data.shape}, elapsed={elapsed:.1f}s")
                    
            except Empty:
                pass
            
            # Check for 'q' key press in OpenCV window
            if not args.no_viz and cv2.waitKey(1) & 0xFF == ord('q'):
                print("Exit requested via 'q' key")
                break
                
    except KeyboardInterrupt:
        print("\nStopping radar reader...")
    finally:
        elapsed = time.time() - t0
        fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"\nResults:")
        print(f"  Frames collected: {frame_count}")
        print(f"  Total time: {elapsed:.2f}s")
        print(f"  Average FPS: {fps:.2f}")
        
        rd.stop()
        rd.join()
        
        if not args.no_viz:
            cv2.destroyAllWindows()
