# server.py
import socket
import struct
import threading
import time
import cv2
import numpy as np
from queue import Queue
from thermalCamera.thermal_threading import ThermalReader, Sample  
import io
import argparse

HOST = '0.0.0.0'            # bind to all interfaces on the Pi

def main(port):
    q = Queue()
    # start the thermal reader thread (rawcam=True gives float array)
    reader = ThermalReader(q, rawcam=True, device_path="/dev/v4l/by-id/usb-Xinfrared_T2S+_A_003C2-HFNL1044-video-index0", offset=None, fps=30)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # allow instant reuse
        srv.bind((HOST, PORT))
        srv.listen(1)
        print(f"[Server] Listening on port {PORT}…")
        conn, addr = srv.accept()
        print(f"[Server] Client connected: {addr}")
        with conn:
            reader.start()
            print(f"[Server] ThermalReader started ({reader.fps} FPS)")
            try:
                while True:
                    samp: Sample = q.get()
                    frame = samp.data  # numpy array, e.g. shape (H, W), dtype=float32
                    print(f"frame dtype: {frame.dtype}, shape: {frame.shape}")

                    # serialize via numpy .npy format into bytes
                    buf = io.BytesIO()
                    # allow_pickle=False for safety
                    np.save(buf, frame, allow_pickle=False)
                    data = buf.getvalue()

                    # send a 4-byte big-endian length header, then the payload
                    length = struct.pack(">I", len(data))
                    conn.sendall(length)
                    conn.sendall(data)

            except Exception as e:
                print(f"[Server] Error: {e}")
            finally:
                reader.stop(); reader.join()
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the thermal camera server.")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind the server to (default: 5000)")
    args = parser.parse_args()
    PORT = args.port
    main(PORT)
