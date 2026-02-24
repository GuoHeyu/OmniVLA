#!/usr/bin/env python3
"""
TCP server/client wrapper for Orbbec depth frames, following the
pattern used in Rhino_Radar_SC.py.

Usage examples
--------------
# On the machine with the Orbbec camera (server)
python depth_threading_SC.py server --host 0.0.0.0 --port 10010

# On any client machine (viewer/consumer)
python depth_threading_SC.py client --host <SERVER_IP> --port 10010 --show

Notes
-----
- Frames are transmitted as raw uint16 data with metadata (height, width, scale).
- Client performs conversion to float32 millimetres.
- Press Ctrl+C on either side to exit cleanly.
"""

import argparse
import io
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass
from queue import Queue, Empty
from typing import Optional

import numpy as np

# Optional visualization for client side
try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:  # pragma: no cover
    _HAS_CV2 = False

# ─────────────────────────────────────────────────────────────────────
# Copied/adapted from depth_threading.py
from dataclasses import dataclass

from pyorbbecsdk import Config, OBSensorType, Pipeline, FrameSet  # type: ignore


@dataclass
class Sample:
    ts_ns: int
    sensor: str = "depth"
    data: np.ndarray = None  # (H, W) float32 in millimetres


@dataclass
class RawDepthFrame:
    """Raw depth frame data with metadata for client-side processing"""
    ts_ns: int
    height: int
    width: int
    scale: float
    raw_data: np.ndarray  # uint16 raw depth data


class DepthReader(threading.Thread):
    """Reads depth frames in a background thread and emits RawDepthFrame objects."""

    def __init__(self, out_q: Queue, alpha: float = 0.5, max_queue: int = 8):
        super().__init__(name="DepthReader", daemon=True)
        self.out_q = out_q
        self.alpha = alpha
        self.max_queue = max_queue
        self._prev = None
        self._stop_event = threading.Event()
        self._pipe: Optional[Pipeline] = None

    def stop(self):
        self._stop_event.set()

    def stopped(self):
        return self._stop_event.is_set()

    def run(self):
        # If SDK is unavailable (e.g., on client), just idle
        if Pipeline is object:
            logging.error("pyorbbecsdk not available on this host.")
            return

        config = Config()
        self._pipe = pipeline = Pipeline()

        try:
            profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            assert profile_list is not None
            depth_profile = profile_list.get_default_video_stream_profile()
            assert depth_profile is not None
            print("[Depth] profile:", depth_profile)
            config.enable_stream(depth_profile)
        except Exception as e:
            print("[Depth] init error:", e)
            return

        pipeline.start(config, lambda frames: self._on_new_frames(frames))
        try:
            while not self._stop_event.is_set():
                time.sleep(0.05)
        finally:
            try:
                pipeline.stop()
            except Exception:
                pass

    def _on_new_frames(self, frames: "FrameSet"):
        if frames is None or self.stopped():
            return

        try:
            depth_frame = frames.get_depth_frame()
            if depth_frame is None:
                return

            h = depth_frame.get_height()
            w = depth_frame.get_width()
            scale = depth_frame.get_depth_scale()
            raw_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
            
            # Create raw frame object for transmission
            raw_frame = RawDepthFrame(
                ts_ns=time.time_ns(),
                height=h,
                width=w,
                scale=scale,
                raw_data=raw_data
            )

            # Non‑blocking put; drop oldest if full
            try:
                self.out_q.put_nowait(raw_frame)
            except Exception:
                try:
                    self.out_q.get_nowait()
                except Exception:
                    pass
                self.out_q.put_nowait(raw_frame)
        except Exception as e:
            logging.error("DepthReader frame error: %s", e)


# ─────────────────────────────────────────────────────────────────────
# TCP helpers

_HDR_FMT = ">I"  # 4‑byte big‑endian length
_HDR_SZ = struct.calcsize(_HDR_FMT)
_META_FMT = ">IIf"  # height, width, scale
_META_SZ = struct.calcsize(_META_FMT)


def send_raw_depth_frame(conn: socket.socket, frame: RawDepthFrame):
    """Send raw depth frame with metadata"""
    # Pack metadata: height, width, scale
    meta_data = struct.pack(_META_FMT, frame.height, frame.width, frame.scale)
    
    # Combine metadata and raw data
    payload = meta_data + frame.raw_data.tobytes()
    
    # Send with length header
    conn.sendall(struct.pack(_HDR_FMT, len(payload)))
    conn.sendall(payload)


def process_raw_depth_to_sample(frame: RawDepthFrame) -> Sample:
    """Convert raw depth frame to processed Sample on client side"""
    # Reshape and convert to millimetres
    depth_data = frame.raw_data.reshape((frame.height, frame.width))
    depth_data = depth_data.astype(np.float32) * frame.scale  # millimetres
    
    return Sample(frame.ts_ns, "depth", depth_data)


class DepthClientThread(threading.Thread):
    """Client: receives raw depth frames over TCP, processes them, and enqueues Samples."""

    def __init__(
        self,
        host: str,
        port: int,
        out_q,
        stop_evt: Optional[threading.Event] = None,
        verbose: bool = False,
    ):
        super().__init__(name="DepthClient", daemon=True)
        self.host = host
        self.port = port
        self.q = out_q
        self._stop = stop_evt or threading.Event()
        self.verbose = verbose
        self._frame_count = 0

    def stop(self):
        self._stop.set()

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        print(f"[Client] Connecting to {self.host}:{self.port}")
        sock.connect((self.host, self.port))
        buf = b""

        try:
            while not self._stop.is_set():
                # read header
                while len(buf) < _HDR_SZ:
                    pkt = sock.recv(4096)
                    if not pkt:
                        print("[Client] Server closed connection")
                        return
                    buf += pkt
                size = struct.unpack(_HDR_FMT, buf[:_HDR_SZ])[0]
                buf = buf[_HDR_SZ:]
                
                # read payload
                while len(buf) < size:
                    pkt = sock.recv(4096)
                    if not pkt:
                        print("[Client] Server closed connection")
                        return
                    buf += pkt
                payload, buf = buf[:size], buf[size:]

                # decode metadata
                height, width, scale = struct.unpack(_META_FMT, payload[:_META_SZ])
                raw_data_bytes = payload[_META_SZ:]
                raw_data = np.frombuffer(raw_data_bytes, dtype=np.uint16)
                
                # create raw frame and process on client side
                raw_frame = RawDepthFrame(
                    ts_ns=time.time_ns(),
                    height=height,
                    width=width,
                    scale=scale,
                    raw_data=raw_data
                )
                
                # Process raw frame to final sample
                samp = process_raw_depth_to_sample(raw_frame)
                self.q.put(samp)

                # visualization
                if self.verbose:
                    print(f"depth shape = {samp.data.shape}, mean = {samp.data.mean():.1f} mm "
                          f"scale = {scale:.6f}") 
        except Exception as e:
            logging.error("DepthClient error: %s", e)
        finally:
            try:
                sock.close()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────
# Modes


def server_main(args):
    q = Queue(maxsize=8)
    reader = DepthReader(q)
    reader.start()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((args.host, args.port))
        srv.listen(1)
        print(f"[Server] Listening on {args.host}:{args.port}")
        try:
            conn, addr = srv.accept()
            print(f"[Server] Client connected: {addr}")
            with conn:
                while True:
                    raw_frame: RawDepthFrame = q.get()
                    send_raw_depth_frame(conn, raw_frame)
                    ts = raw_frame.ts_ns / 1e9
                    ts_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts))
                    ms = int((ts % 1) * 1000)
                    print(f"[Server] Sent raw frame {ts_str}.{ms:03d} ({raw_frame.height}x{raw_frame.width}, scale={raw_frame.scale:.6f})")
        except KeyboardInterrupt:
            print("[Server] KeyboardInterrupt, shutting down…")
        except Exception as e:
            print(f"[Server] Error: {e}")
        finally:
            reader.stop()
            reader.join()
            print("[Server] Shutdown")


def client_main(args):
    q = Queue()
    stop_evt = threading.Event()
    client = DepthClientThread(
        args.host,
        args.port,
        q,
        stop_evt,
        verbose=args.print
    )
    client.start()

    start = time.time()
    try:
        while True:
            try:
                samp = q.get(timeout=0.5)
                if args.print:
                    h, w = samp.data.shape[:2]
                    center = samp.data[h // 2, w // 2]
                    print(f"[{time.time():.3f}] processed depth frame {h}x{w}, dtype={samp.data.dtype} center={center:.1f} mm, mean={samp.data.mean():.1f}")
            except Empty:
                pass
            if args.duration and (time.time() - start) >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        client.join()
        print("[Client] Exit")


# ─────────────────────────────────────────────────────────────────────
# CLI


def main():
    parser = argparse.ArgumentParser(description="Depth TCP server/client")
    sub = parser.add_subparsers(dest="mode", required=True)

    sv = sub.add_parser("server", help="Run as TCP server (with camera)")
    sv.add_argument("--host", default="0.0.0.0", help="Bind address")
    sv.add_argument("--port", type=int, default=1830, help="TCP port")

    cl = sub.add_parser("client", help="Run as TCP client")
    cl.add_argument("--host", default="10.42.0.2", help="Server IP")
    cl.add_argument("--port", type=int, default=1830, help="Server port")
    cl.add_argument("--duration", type=float, default=None, help="Run duration in seconds")
    cl.add_argument("--print", action="store_true", help="Print per-frame stats to stdout")

    args = parser.parse_args()
    if args.mode == "server":
        server_main(args)
    else:
        client_main(args)


if __name__ == "__main__":
    main()