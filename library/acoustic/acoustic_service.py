# this script open the serial port, waiting for the client connecting. 
# Once connected, send bytes. After disconnecting, pause sending, but keep the serial port alive
# This way avoid the cold starting delay

# acoustic_service.py
# Server: open serial once, broadcast frames to TCP clients.
# Client: connect to server, decode frames (no visualization inside class).

import argparse
import re
import socket
import threading
import time
from dataclasses import dataclass
from queue import Queue
from typing import List, Optional, Tuple
from collections import deque

import numpy as np
import cv2
import serial

from featureMapCreator.synthesize_feature_map_for_depth import rotate_and_crop_cv2

# ------------- Common helpers -------------

@dataclass
class Sample:
    ts_ns: int
    sensor: str
    data: any  # numpy array or raw bytes


HEADER_RE = re.compile(rb"IMG_START[: ](\d+)(?:[ \t]*\r?\n)?")
START_TAG = b"IMG_START"
END_TAG = b"IMG_END"

def decode_rgb565(payload: bytes, w: int, h: int, little_endian: bool) -> Optional[np.ndarray]:
    if len(payload) != w * h * 2:
        return None
    dt = "<u2" if little_endian else ">u2"
    pix = np.frombuffer(payload, dtype=dt).reshape(h, w)
    r = ((pix >> 11) & 0x1F).astype(np.uint16)
    g = ((pix >> 5)  & 0x3F).astype(np.uint16)
    b = ( pix        & 0x1F).astype(np.uint16)
    r = (r * 255 // 31).astype(np.uint8)
    g = (g * 255 // 63).astype(np.uint8)
    b = (b * 255 // 31).astype(np.uint8)
    return np.dstack([b, g, r])  # BGR for OpenCV

def decode_raw_gray8(payload: bytes, w: int, h: int) -> Optional[np.ndarray]:
    if len(payload) != w * h:
        return None
    img = np.frombuffer(payload, dtype=np.uint8).reshape(h, w)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

def decode_raw_rgb888(payload: bytes, w: int, h: int) -> Optional[np.ndarray]:
    if len(payload) != w * h * 3:
        return None
    img = np.frombuffer(payload, dtype=np.uint8).reshape(h, w, 3)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def decode_compressed(payload: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(payload, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

# -----------------------------------------
#                 SERVER
# -----------------------------------------

class SerialFeatureMapServer(threading.Thread):
    """
    Opens the serial port ONCE, parses frames (IMG_START:<len> ... IMG_END),
    and broadcasts them to TCP clients. If there are no clients connected,
    it reads and discards frames to keep the MCU happy (no cold start).
    """
    def __init__(
        self,
        serial_port: str,
        baud: int,
        listen_host: str = "127.0.0.1",
        listen_port: int = 5555,
        timeout_s: float = 0.05,
        name: str = "SerialFeatureMapServer",
    ):
        super().__init__(name=name, daemon=True)
        self.serial_port = serial_port
        self.baud = baud
        self.timeout_s = timeout_s
        self.listen_addr = (listen_host, listen_port)

        self._stop = threading.Event()
        self._clients: List[socket.socket] = []
        self._clients_lock = threading.Lock()
        self._last_payload: Optional[bytes] = None  # ring size 1

        self._ser: Optional[serial.Serial] = None
        self._acceptor: Optional[threading.Thread] = None

    def stop(self):
        self._stop.set()

    # --- networking helpers ---
    def _accept_loop(self, srv_sock: socket.socket):
        srv_sock.settimeout(0.5)
        print(f"[server] Listening on {self.listen_addr[0]}:{self.listen_addr[1]}")
        while not self._stop.is_set():
            try:
                conn, addr = srv_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(2.0)
            with self._clients_lock:
                self._clients.append(conn)
            print(f"[server] Client connected: {addr}")
            # Send the most recent frame immediately (if we have one)
            if self._last_payload is not None:
                try:
                    self._send_frame(conn, self._last_payload)
                except Exception:
                    self._drop_client(conn)

    def _broadcast(self, payload: bytes):
        # send to all clients; drop any broken
        dead = []
        with self._clients_lock:
            for c in self._clients:
                try:
                    self._send_frame(c, payload)
                except Exception:
                    dead.append(c)
            for c in dead:
                self._drop_client(c)

    def _drop_client(self, c: socket.socket):
        try:
            peer = c.getpeername()
        except Exception:
            peer = "?"
        try:
            c.close()
        finally:
            if c in self._clients:
                self._clients.remove(c)
        print(f"[server] Client disconnected: {peer}")

    @staticmethod
    def _send_frame(conn: socket.socket, payload: bytes):
        # keep the original framing so clients can reuse the same parser
        header = b"IMG_START:%d\r\n" % len(payload)
        tail = b"\r\nIMG_END\r\n"
        conn.sendall(header)
        conn.sendall(payload)
        conn.sendall(tail)

    # --- main thread ---
    def run(self):
        # Prepare TCP listener
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_sock.bind(self.listen_addr)
        srv_sock.listen(5)

        self._acceptor = threading.Thread(target=self._accept_loop, args=(srv_sock,), daemon=True)
        self._acceptor.start()

        # Open serial (keep DTR/RTS low to avoid resets)
        ser = serial.Serial()
        ser.port = self.serial_port
        ser.baudrate = self.baud
        ser.timeout = self.timeout_s
        ser.xonxoff = False
        ser.rtscts = False
        ser.dsrdtr = False
        ser.open()
        ser.setDTR(False)
        ser.setRTS(False)
        try:
            ser.reset_input_buffer()
            try:
                ser.set_buffer_size(rx_size=256000, tx_size=256000)
            except Exception:
                pass
            self._ser = ser
            print(f"[server] Serial open on {self.serial_port}@{self.baud}")

            buf = bytearray()
            need = None

            while not self._stop.is_set():
                chunk = ser.read(ser.in_waiting or 1)
                if chunk:
                    buf.extend(chunk)

                # find header
                if need is None:
                    i = buf.find(START_TAG)
                    if i != -1:
                        if i:
                            del buf[:i]
                        m = HEADER_RE.match(buf)
                        if m:
                            need = int(m.group(1))
                            del buf[:m.end()]
                            # remove whitespace before payload
                            while buf[:1] in (b' ', b'\t', b'\r', b'\n'):
                                del buf[:1]
                        else:
                            if len(buf) > 256:
                                buf[:] = buf[-256:]
                            continue

                if need is not None and len(buf) >= need:
                    payload = bytes(buf[:need])
                    del buf[:need]
                    # eat whitespace, END_TAG, whitespace
                    while buf[:1] in (b' ', b'\t', b'\r', b'\n'):
                        del buf[:1]
                    if buf.startswith(END_TAG):
                        del buf[:len(END_TAG)]
                    while buf[:1] in (b' ', b'\t', b'\r', b'\n'):
                        del buf[:1]

                    # remember last; broadcast only if we have clients
                    self._last_payload = payload
                    with self._clients_lock:
                        has_clients = len(self._clients) > 0
                    if has_clients:
                        self._broadcast(payload)
                    # reset for next frame
                    need = None

            print("[server] Stopping server loop...")
        finally:
            try:
                srv_sock.close()
            except Exception:
                pass
            try:
                if self._ser and self._ser.is_open:
                    self._ser.close()
            finally:
                self._ser = None
            print("[server] Closed.")

# -----------------------------------------
#                 CLIENT
# -----------------------------------------

class AcousticSampler(threading.Thread):
    """
    Connects to the SerialFeatureMapServer over TCP,
    receives framed payloads, decodes raw GRAY8 (no colormap),
    applies moving-average, and pushes Samples containing a (16,16) uint8 ndarray.
    """
    def __init__(
        self,
        out_q: Queue,
        host: str = "127.0.0.1",
        port: int = 5555,
        ma_window: int = 10,         # moving average window size (frames)
        showFig: bool = False,    # for data collection visualization
        visStep: int = 10,      # for data collection visualization
    ):
        super().__init__(name="AcousticSampler", daemon=True)
        self.q = out_q
        self.addr = (host, port)

        # fixed 16x16 gray
        self.w = 16
        self.h = 16
        self.sensor_name = "acoustic"

        # controls
        self._stop = threading.Event()
        self._pause = threading.Event(); self._pause.set()
        self._sock: Optional[socket.socket] = None

        # moving average buffers
        if ma_window <= 0:
            raise ValueError("ma_window must be >= 1")
        self.ma_window = ma_window
        self._ma_buf: deque[np.ndarray] = deque()  # store float32 frames
        self._ma_sum: Optional[np.ndarray] = None  # float32 running sum

        self.showFig = showFig
        self.visStep = visStep
        self.visIdx = 0

    # --- public controls ---
    def stop(self):   self._stop.set(); self._pause.set()
    def pause(self):  self._pause.clear()
    def resume(self): self._pause.set()

    def set_window(self, new_win: int):
        """Change MA window at runtime; resets the accumulator for simplicity."""
        if new_win <= 0:
            raise ValueError("new_win must be >= 1")
        self.ma_window = new_win
        self._ma_buf.clear()
        self._ma_sum = None

    # --- decoding: raw GRAY8 -> (H,W) uint8 without colormap ---
    def _decode_raw_gray8_2d(self, payload: bytes) -> Optional[np.ndarray]:
        req = self.w * self.h
        if len(payload) != req:
            return None
        arr = np.frombuffer(payload, dtype=np.uint8).reshape(self.h, self.w)
        return arr

    # --- moving average: O(1) per frame using running sum ---
    def _ma_add_and_get(self, frame_u8_2d: np.ndarray) -> np.ndarray:
        f = frame_u8_2d.astype(np.float32, copy=False)

        if self._ma_sum is None:
            self._ma_sum = np.zeros_like(f, dtype=np.float32)

        # enforce window cap manually (so we can subtract the oldest)
        if len(self._ma_buf) >= self.ma_window:
            oldest = self._ma_buf.popleft()
            self._ma_sum -= oldest

        self._ma_buf.append(f)
        self._ma_sum += f

        # average over the number of frames currently in buffer (handles warm-up)
        n = float(len(self._ma_buf))
        avg = (self._ma_sum / n * 2)

        # return uint8 without colormap
        return np.clip(np.rint(avg), 0, 255).astype(np.uint8)

    # --- main loop ---
    def run(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(5.0)
        s.connect(self.addr)
        s.settimeout(2.0)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = s
        print(f"[client] Connected to {self.addr[0]}:{self.addr[1]}")

        buf = bytearray()
        need = None
        try:
            while not self._stop.is_set():
                if not self._pause.is_set():
                    # paused: drain socket without enqueueing
                    try:
                        chunk = s.recv(4096)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    if len(buf) > 65536:
                        buf[:] = buf[-65536:]
                    continue

                # normal: parse frames
                try:
                    chunk = s.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    print("[client] Server closed connection.")
                    break
                buf.extend(chunk)

                # find header
                if need is None:
                    i = buf.find(START_TAG)
                    if i != -1:
                        if i:
                            del buf[:i]
                        m = HEADER_RE.match(buf)
                        if m:
                            need = int(m.group(1))
                            del buf[:m.end()]
                            # strip whitespace before payload (handles \r\n)
                            while buf[:1] in (b' ', b'\t', b'\r', b'\n'):
                                del buf[:1]
                        else:
                            if len(buf) > 256:
                                buf[:] = buf[-256:]
                            continue

                # have full payload?
                if need is not None and len(buf) >= need:
                    payload = bytes(buf[:need]); del buf[:need]
                    # strip whitespace, END_TAG, whitespace
                    while buf[:1] in (b' ', b'\t', b'\r', b'\n'):
                        del buf[:1]
                    if buf.startswith(END_TAG):
                        del buf[:len(END_TAG)]
                    while buf[:1] in (b' ', b'\t', b'\r', b'\n'):
                        del buf[:1]

                    # ---- decode as raw gray (2D), then moving-average ----
                    gray2d = self._decode_raw_gray8_2d(payload)
                    if gray2d is not None:
                        ma2d = self._ma_add_and_get(gray2d)   # (16,16) uint8
                        self.q.put(Sample(time.time_ns(), self.sensor_name, ma2d))
                        self.visIdx += 1
                    # else: silently drop malformed frame

                    need = None
                if self.showFig:
                    if self.visIdx >= self.visStep:
                        self.visIdx = 0
                        img = ma2d
                        if isinstance(img, (bytes, bytearray)) or img is None:
                            continue  # non-visual or decode failed

                        H, W = img.shape[:2]
                        # up = cv2.resize(img, (W*16, H*16), interpolation=cv2.INTER_NEAREST)
                        # up_flipped = cv2.flip(up, flipCode=1)
                        enlarged = cv2.resize(img, (1600, 1600), interpolation=cv2.INTER_CUBIC)
                        enlarged = cv2.flip(enlarged, 1)
                        acoustic_feat = rotate_and_crop_cv2(enlarged, angle=30,
                                    x0_rel=0.3, x1_rel=0.68,
                                    y0_rel=.35, y1_rel=.7)
                        acoustic_feat_resize = cv2.resize(acoustic_feat, (1133, 843), interpolation=cv2.INTER_CUBIC)
                        cv2.namedWindow("Viewer", cv2.WINDOW_NORMAL)
                        cv2.imshow("Viewer", acoustic_feat_resize)
                        cv2.waitKey(1)

        finally:
            try:
                s.close()
            except Exception:
                pass
            print("[client] Disconnected.")

# -----------------------------------------
#            CLI / Demo viewer
# -----------------------------------------

def run_server(args):
    server = SerialFeatureMapServer(
        serial_port=args.port,
        baud=args.baud,
        listen_host=args.listen.split(":")[0],
        listen_port=int(args.listen.split(":")[1]),
        timeout_s=0.05,
    )
    server.start()
    print("[server] Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        server.join()

def run_client(args):
    q = Queue(maxsize=8)
    sampler = AcousticSampler(
        out_q=q,
        host=args.connect.split(":")[0],
        port=int(args.connect.split(":")[1]),
        showFig=True,
        visStep=10,
        ma_window=20
    )
    sampler.start()

    print("[viewer] Press 'q' to quit.")
    t0 = time.time(); frames = 0
    try:
        while True:
            s = q.get(timeout=3.0)
            img = s.data
            if isinstance(img, (bytes, bytearray)) or img is None:
                continue
            print(f"[viewer] Got frame {s.ts_ns} from {s.sensor}, shape={img.shape}")
            # H, W = img.shape[:2]
            # up = cv2.resize(img, (W*16, H*16), interpolation=cv2.INTER_NEAREST)
            # cv2.imshow("Serial RGB565 (via server)", up)
            # cv2.waitKey(1)

            frames += 1
            now = time.time()
            if now - t0 >= 1.0:
                print(f"FPS: {frames/(now-t0):.2f}")
                frames = 0; t0 = now

            # if (cv2.waitKey(1) & 0xFF) == ord('q'):
            #     break
    except KeyboardInterrupt:
        pass
    finally:
        sampler.stop()
        sampler.join()
        cv2.destroyAllWindows()

def main():
    ap = argparse.ArgumentParser(description="Serial feature-map server & client")
    sub = ap.add_subparsers(dest="mode", required=True)

    aps = sub.add_parser("server", help="Start serial -> TCP server")
    aps.add_argument("--port", required=True, help="Serial port (e.g., COM21 or /dev/ttyUSB0)")
    aps.add_argument("--baud", type=int, default=115200)
    aps.add_argument("--listen", default="127.0.0.1:5555", help="host:port to listen on")
    aps.set_defaults(func=run_server)

    apc = sub.add_parser("client", help="Connect to server and view/measure FPS")
    apc.add_argument("--connect", default="127.0.0.1:5555", help="host:port to connect")
    apc.add_argument("--fmt", default="rgb565", choices=["rgb565", "raw_gray8", "raw_rgb888", "jpeg", "png", "bytes"])
    apc.add_argument("--w", type=int, default=16)
    apc.add_argument("--h", type=int, default=16)
    apc.set_defaults(func=run_client)

    args = ap.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()