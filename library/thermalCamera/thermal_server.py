# server.py
import socket
import struct
import numpy as np
from queue import Queue
from thermal_threading import ThermalReader, Sample  
import io
import argparse

HOST = '0.0.0.0'            # bind to all interfaces on the Pi

def serve_one_client(conn, addr, q, reader):
    print(f"[Server] Client connected: {addr}")

    # wake the camera
    reader.resume()

    # (optional) ensure we start fresh: drain any leftover frames
    try:
        while True:
            q.get_nowait()
    except Exception:
        pass

    try:
        with conn:
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            while True:
                samp: Sample = q.get()  # blocks for next fresh frame
                frame = samp.data

                buf = io.BytesIO()
                np.save(buf, frame, allow_pickle=False)
                payload = buf.getvalue()

                conn.sendall(struct.pack(">I", len(payload)))
                conn.sendall(payload)
    except (BrokenPipeError, ConnectionError, OSError) as e:
        print(f"[Server] Client {addr} disconnected: {e}")
    finally:
        # pause the camera immediately so it stops reading frames
        reader.pause()
        # drain queue so we don't keep stale frames between sessions
        try:
            while True:
                q.get_nowait()
        except Exception:
            pass
        print(f"[Server] Paused reader for {addr}; back to listening.")

def main(port, device_path, fps):
    q = Queue(maxsize=8)

    # Create ONE reader and start it paused (calibration done once)
    reader = ThermalReader(q, rawcam=True, device_path=device_path, offset=None, fps=fps)
    reader.start()
    reader.pause()  # ensure idle until a client connects

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((HOST, port))
        srv.listen(5)
        print(f"[Server] Listening on {HOST}:{port} … (reader initialized & paused)")

        try:
            while True:
                conn, addr = srv.accept()
                serve_one_client(conn, addr, q, reader)
        except KeyboardInterrupt:
            print("[Server] Shutting down (Ctrl+C)")
        finally:
            reader.stop()
            reader.join()
            print("[Server] Reader stopped. Goodbye.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thermal camera server (reusable reader).")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--device", type=str,
        default="/dev/v4l/by-id/usb-Xinfrared_T2S+_A_003C2-HFNL1044-video-index0")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    main(args.port, args.device, args.fps)
