#!/usr/bin/env python3
"""
Enhanced Rhino_Radar_TR44_threading.py with TCP server/client modes.

Usage:
  # On Raspberry Pi (server):
  python Rhino_Radar_TR44_threading.py server --serial-port /dev/ttyUSB1 --baud 3000000 --host 0.0.0.0 --port 9000

  # On localhost (client):
  python Rhino_Radar_TR44_threading.py client --host <PI_IP> --port 9000 [--duration 60]
"""
import logging
import time
import serial
import threading
import socket
import struct
import io
import numpy as np
import argparse
from queue import Queue, Empty
from dataclasses import dataclass
import cv2

# Try relative import first, fall back
try:
    from .test_serial_ports import test_serial_ports
except ImportError:
    from test_serial_ports import test_serial_ports

try:
    from mmWaveRadar.offline_2D_plot import calculate_range_fft, get_2D_feature_map
    from mmWaveRadar.get_radar_profiles import get_range_angle_map_for_Rhino
except ImportError:
    from library.mmWaveRadar.offline_2D_plot import calculate_range_fft, get_2D_feature_map
    from library.mmWaveRadar.get_radar_profiles import get_range_angle_map_for_Rhino

@dataclass
class Sample:
    ts_ns:  int
    sensor: str
    data:   np.ndarray

class RadarReader(threading.Thread):
    N_TX, N_RX, N_ADC = 4, 4, 64
    FRAME_SZ = N_TX * N_RX * N_ADC
    BYTES    = FRAME_SZ * 2
    HDR, TAIL = b'\xA1\xA1', b'\xB1\xB1'

    def __init__(self, port: str, out_q: Queue, baud: int = 3_000_000):
        super().__init__(name="RadarReader", daemon=True)
        self.baud = baud
        self.q    = out_q
        self.port = port or test_serial_ports()
        self._stop_event = threading.Event()
        self._buf = bytearray()

    def stop(self):
        self._stop_event.set()

    def run(self):
        while not self._stop_event.is_set():
            try:
                with serial.Serial(self.port, self.baud, timeout=1) as ser:
                    ser.write(b"scan start\n")
                    while not self._stop_event.is_set():
                        self._buf.extend(ser.read(ser.in_waiting or 1))
                        h = self._buf.find(self.HDR)
                        if h < 0:
                            continue
                        t = self._buf.find(self.TAIL, h+2)
                        if t < 0:
                            continue
                        frame = self._buf[h+2:t]
                        del self._buf[:t+2]
                        if len(frame) != self.BYTES:
                            continue
                        arr = np.frombuffer(frame, dtype=np.int16)
                        arr = arr.reshape(self.N_TX, self.N_RX, self.N_ADC)
                        self.q.put(Sample(time.time_ns(), 'radar', arr.copy()))
                    ser.write(b"scan stop\n")
            except serial.SerialException as e:
                print(f"serial exception {e}")
                logging.warning("Lost serial port %s, retrying…", self.port)
                time.sleep(0.001)
            except Exception as e:
                logging.error("RadarReader error: %s", e)
                break

class RadarClientThread(threading.Thread):
    """
    Receives numpy blobs over TCP, enqueues Samples, and optionally shows
    a moving-window 2D feature map.

    Args:
        ip (str): radar server IP
        port (int): radar server port
        out_q (Queue): where to put Sample objects
        stop_evt (Event): optional stop event
        window_size (int): how many past FFTs to average (default 10)
        showFigure (bool): pop up cv2 window (default False)
        visStep (int): only refresh display every visStep frames (default 10)
        imgMin (float): clip min value for display
        imgMax (float): clip max value for display
        verbose (bool): print debug info (default False)
        decibel (bool): convert feature map to dB scale (default False)
    """
    def __init__(
        self,
        ip,
        port,
        out_q,
        stop_evt=None,
        window_size: int = 5,
        showFigure: bool = False,
        visStep: int = 10,
        imgMin: float = 10e3,
        imgMax: float = 5e8,
        verbose: bool = False,
        decibel: bool = False,
        ref_radar_path: str = None,
    ):
        super().__init__(daemon=True)
        self.ip = ip
        self.port = port
        self.q = out_q
        self._stop = stop_evt or threading.Event()

        # moving-window & ref setup
        self.window_size = window_size
        self.range_bins = np.arange(18, 22, 1)
        self.window_data = None
        self.wnd_idx = 0
        if ref_radar_path is None:
            try:
                self.ref_raw = np.load('./library/mmWaveRadar/ref_range_fft.npy')
            except (FileNotFoundError, ValueError):
                self.ref_raw = np.load('./mmWaveRadar/ref_range_fft.npy')
        else:
            self.ref_raw = np.load(ref_radar_path)
        print(f"Loaded radar reference from {ref_radar_path}")
        # display params
        self.showFigure = showFigure
        self.visStep = visStep
        self.imgMin = imgMin
        self.imgMax = imgMax
        self._frame_count = 0
        self.verbose = verbose
        self.decibel = decibel

    def stop(self):
        self._stop.set()

    def get_range_azimuth_map(self, frame: np.ndarray) -> np.ndarray: # get a frame of shape (4TX, 4RX, 1Chirp, 64ADC)
        frame_formatted = np.stack([frame[0,3], frame[0,2], frame[0,1], frame[0,0],
                                    frame[3,3], frame[3,2], frame[3,1], frame[3,0]], axis=0)
        beam_range_energy = get_range_angle_map_for_Rhino(frame_formatted, num_samples=64, num_chirps=1, num_beams=45, max_angle_degrees=60)
        beam_range_energy = beam_range_energy[0:32, :]
        return beam_range_energy

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        print(f"Connecting to radar server at {self.ip}:{self.port}")
        sock.connect((self.ip, self.port))

        buf = b''
        hdr_sz = struct.calcsize(">I")

        try:
            while not self._stop.is_set():
                # 1) read 4-byte length
                while len(buf) < hdr_sz:
                    pkt = sock.recv(4096)
                    if not pkt:
                        return
                    buf += pkt
                size = struct.unpack(">I", buf[:hdr_sz])[0]
                buf = buf[hdr_sz:]
                # 2) read payload
                while len(buf) < size:
                    buf += sock.recv(4096)
                blob, buf = buf[:size], buf[size:]
                # 3) decode numpy and enqueue
                arr = np.load(io.BytesIO(blob), allow_pickle=False)
                sample = Sample(time.time_ns(), 'radar', arr)
                self.q.put(sample)

                # --- visualization ---
                if self.showFigure:
                    self._frame_count += 1
                    if self.ref_raw is not None:
                        arr = arr - self.ref_raw

                    fft = calculate_range_fft(arr)
                    # allocate window buffer on first go
                    if self.window_data is None:
                        self.window_data = np.zeros(
                            (self.window_size,) + fft.shape, dtype=fft.dtype
                        )
                    self.window_data[self.wnd_idx] = fft
                    self.wnd_idx = (self.wnd_idx + 1) % self.window_size

                    if self._frame_count % self.visStep == 0:
                        mean_fft = self.window_data.mean(axis=0)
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
                        scale = 2  # 2x larger
                        img_large = cv2.resize(colored, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                        img_large = cv2.flip(img_large, 0)  # flip vertically
                        # Set the window size to a larger fixed size (e.g., 800x600)
                        window_name = "Radar Top Azimuth-Elvation Plot"
                        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(window_name, 800, 600)
                        cv2.imshow(window_name, img_large)
                        cv2.waitKey(1)

        except Exception as e:
            logging.error("RadarClient error: %s", e)
        finally:
            sock.close()
            if self.showFigure:
                cv2.destroyAllWindows()


def server_main(args):
    q = Queue()
    reader = RadarReader(args.serial_port, q, args.baud)
    reader.start()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # allow instant reuse
        
        srv.bind((args.host, args.port))
        srv.listen(1)
        print(f"[Server] Listening on {args.host}:{args.port}")
        conn, addr = srv.accept()
        print(f"[Server] Client connected: {addr}")
        with conn:
            try:
                while True:
                    samp: Sample = q.get()
                    buf = io.BytesIO()
                    np.save(buf, samp.data, allow_pickle=False)
                    data = buf.getvalue()
                    header = struct.pack(">I", len(data))
                    conn.sendall(header)
                    conn.sendall(data)
            except Exception as e:
                print(f"[Server] Error: {e}")
            finally:
                reader.stop()
                reader.join()
                print("[Server] Shutdown")


def client_main(args):
    q = Queue()
    stop_evt = threading.Event()
    client = RadarClientThread(args.host, args.port, q, stop_evt, showFigure=False, visStep=5)
    client.start()
    start = time.time()
    frame_count = 0
    try:
        while True:
            try:
                samp = q.get(timeout=0.5)
            except Empty:
                if args.duration and (time.time() - start) >= args.duration:
                    break
                continue
            ts = time.time()
            print(f"[{ts:.3f}] radar frame shape={samp.data.shape}, mean={samp.data.mean():.1f}")
            frame_count += 1
            if args.duration and (time.time() - start) >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.time() - start
        fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"[Client] Exit. Frames: {frame_count}, Elapsed: {elapsed:.2f}s, FPS: {fps:.2f}")
        stop_evt.set()
        client.join()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Radar TCP server/client')
    sub = parser.add_subparsers(dest='mode', required=True)
    sv = sub.add_parser('server', help='Run as TCP server')
    sv.add_argument('--serial-port', default=None, help='Radar serial port')
    sv.add_argument('--baud', type=int, default=3_000_000, help='Serial baudrate')
    sv.add_argument('--host', default='10.42.0.2', help='Bind address')
    sv.add_argument('--port', type=int, default=10000, help='TCP port')
    cl = sub.add_parser('client', help='Run as TCP client')
    cl.add_argument('--host', default='10.42.0.2', help='Server IP')
    cl.add_argument('--port', type=int, default=10000, help='Server port')
    cl.add_argument('--duration', type=float, default=None, help='Run duration in seconds')
    args = parser.parse_args()
    if args.mode == 'server':
        server_main(args)
    else:
        client_main(args)
