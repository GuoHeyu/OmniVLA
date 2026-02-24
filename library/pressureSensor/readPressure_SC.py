#!/usr/bin/env python3
import serial
import socket
import struct
import threading
import queue
import io
import numpy as np
import argparse
import time
import csv
import os
from datetime import datetime

# --- Shared utilities for pressure frames ---
def bcd_to_int(bcd_bytes):
    return int(''.join(f"{(b >> 4) & 0xF}{b & 0xF}" for b in bcd_bytes))

def hex_to_int(hex_bytes):
    return (hex_bytes[0] << 8) + hex_bytes[1]

def calc_checksum(bytes_list):
    return (~sum(bytes_list) + 1) & 0xFF


def parse_frame(frame, mode='bcd'):
    """
    Parse a 12-byte pressure sensor frame:
      [0]=0xFF, [1]=cmd, [2]=len, [3:11]=4x2-byte values, [11]=checksum
    """
    checksum = calc_checksum(frame[1:-1])
    if checksum != frame[-1]:
        return None
    vals = []
    for i in range(4):
        offset = 3 + i*2
        raw = frame[offset:offset+2]
        v = bcd_to_int(raw) if mode=='bcd' else hex_to_int(raw)
        vals.append(v)
    return vals

# Sample container
class Sample:
    def __init__(self, ts_ns: int, sensor: str, data: np.ndarray):
        self.ts_ns = ts_ns
        self.sensor = sensor
        self.data = data

# --- Server: run on Raspberry Pi ---
def server_main(args):
    print(f"[Server] Starting pressure sensor server on {args.host}:{args.port}")
    print(f"[Server] Using serial port: {args.serial_port}")
    
    # Initialize serial with error handling
    ser = None
    try:
        ser = serial.Serial(args.serial_port, args.baud, timeout=0.1)  # Reduced timeout
        print(f"[Server] Serial port opened successfully")
    except Exception as e:
        print(f"[Server] Failed to open serial port {args.serial_port}: {e}")
        return
    
    # Configure sensor sampling rate
    interval_ms = max(100, min(60000, 1000 // args.fps))
    hb = (interval_ms >> 8) & 0xFF
    lb = interval_ms & 0xFF
    cmd = [0xFF, 0x82, 0x00, hb, lb]
    cmd.append(calc_checksum(cmd[1:]))
    
    try:
        ser.write(bytes(cmd))
        print(f"[Server] Serial configured for {args.fps} FPS ({interval_ms} ms interval)")
    except Exception as e:
        print(f"[Server] Failed to configure serial: {e}")
        ser.close()
        return

    buf = bytearray()
    FRAME_LEN = 12
    
    # Create socket with reuse options
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.settimeout(1.0)  # Non-blocking accept
    
    try:
        srv.bind((args.host, args.port))
        srv.listen(1)
        print(f"[Server] Listening on {args.host}:{args.port}")
        
        while True:  # Accept multiple connections
            conn = None
            try:
                print("[Server] Waiting for client connection...")
                conn, addr = srv.accept()
                print(f"[Server] Client connected from {addr}")
                conn.settimeout(0.1)  # Non-blocking send
                
                # Reset buffer for new connection
                buf.clear()
                frame_count = 0
                last_frame_time = time.time()
                
                while True:  # Handle this client connection
                    # Read from serial with timeout
                    try:
                        byte = ser.read(1)
                        if not byte:
                            # Check if we haven't received data for too long
                            if time.time() - last_frame_time > 5.0:
                                print("[Server] No serial data for 5 seconds, checking connection...")
                                last_frame_time = time.time()
                            continue
                            
                        buf += byte
                        
                        # Keep buffer size manageable
                        if len(buf) > FRAME_LEN * 2:  # Allow some buffer overflow
                            buf = buf[-FRAME_LEN:]
                            
                        # Process complete frames
                        if len(buf) == FRAME_LEN and buf[0] == 0xFF:
                            vals = parse_frame(buf)
                            if vals is not None:
                                frame_count += 1
                                last_frame_time = time.time()
                                if frame_count % 10 == 0:  # Print every 10th frame
                                    print(f"[Server] Frame {frame_count}: {vals}")
                                
                                # Send to client
                                try:
                                    arr = np.array(vals, dtype=np.uint32)
                                    mem = io.BytesIO()
                                    np.save(mem, arr, allow_pickle=False)
                                    data = mem.getvalue()
                                    header = struct.pack(">I", len(data))
                                    conn.sendall(header)
                                    conn.sendall(data)
                                except socket.timeout:
                                    print("[Server] Client send timeout, continuing...")
                                except (ConnectionResetError, BrokenPipeError):
                                    print("[Server] Client disconnected during send")
                                    break
                            else:
                                print(f"[Server] Invalid frame checksum: {[hex(b) for b in buf]}")
                            buf.clear()
                            
                    except serial.SerialException as e:
                        print(f"[Server] Serial error: {e}")
                        time.sleep(0.1)  # Brief pause before retry
                        continue
                        
            except socket.timeout:
                # Timeout on accept - continue to check for new connections
                continue
            except (ConnectionResetError, socket.error) as e:
                print(f"[Server] Connection error: {e}")
            finally:
                if conn:
                    try:
                        conn.close()
                    except:
                        pass
                    print("[Server] Client connection closed")
                    break
                    
    except KeyboardInterrupt:
        print("[Server] Shutdown requested")
    except Exception as e:
        print(f"[Server] Unexpected error: {e}")
    finally:
        try:
            srv.close()
        except:
            pass
        try:
            ser.close()
        except:
            pass
        print("[Server] Server shutdown complete")

# --- Client: run on localhost ---
class PressureReaderClient(threading.Thread):
    """Connects to the Pi, receives numpy blobs, decodes, and enqueues them."""
    def __init__(self, ip, port, out_q, stop_evt=None):
        super().__init__(daemon=True)
        self.ip = ip
        self.port = port
        self.out_q = out_q
        self._stop_evt = stop_evt or threading.Event()
        self.reconnect_delay = 1.0  # Start with 1 second delay
        self.max_reconnect_delay = 30.0

    def stop(self):
        self._stop_evt.set()

    def run(self):
        while not self._stop_evt.is_set():
            sock = None
            try:
                print(f"[Client] Connecting to {self.ip}:{self.port}")
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(5.0)  # Connection timeout
                sock.connect((self.ip, self.port))
                sock.settimeout(1.0)  # Receive timeout
                print(f"[Client] Connected to {self.ip}:{self.port}")
                
                # Reset reconnect delay on successful connection
                self.reconnect_delay = 1.0
                
                buf = b""
                hdr_size = struct.calcsize(">I")
                
                while not self._stop_evt.is_set():
                    try:
                        # 1) read length header
                        while len(buf) < hdr_size and not self._stop_evt.is_set():
                            try:
                                pkt = sock.recv(4096)
                                if not pkt:
                                    raise ConnectionError("Server closed connection")
                                buf += pkt
                            except socket.timeout:
                                continue  # Check stop event and retry
                                
                        if self._stop_evt.is_set():
                            break
                            
                        plen = struct.unpack(">I", buf[:hdr_size])[0]
                        buf = buf[hdr_size:]
                        
                        # Sanity check on payload length
                        if plen > 10000:  # Reasonable limit for pressure data
                            print(f"[Client] Suspicious payload length {plen}, resetting buffer")
                            buf = b""
                            continue
                            
                        # 2) read full payload
                        while len(buf) < plen and not self._stop_evt.is_set():
                            try:
                                remaining = plen - len(buf)
                                pkt = sock.recv(min(4096, remaining))
                                if not pkt:
                                    raise ConnectionError("Server closed during payload")
                                buf += pkt
                            except socket.timeout:
                                continue  # Check stop event and retry
                                
                        if self._stop_evt.is_set():
                            break
                            
                        payload, buf = buf[:plen], buf[plen:]
                        
                        # 3) decode numpy
                        try:
                            arr = np.load(io.BytesIO(payload), allow_pickle=False)
                            samp = Sample(ts_ns=time.time_ns(), sensor='pressure', data=arr)
                            
                            # Non-blocking put with timeout
                            try:
                                self.out_q.put(samp, timeout=0.1)
                            except queue.Full:
                                print("[Client] Output queue full, dropping sample")
                                
                        except Exception as e:
                            print(f"[Client] Failed to decode numpy data: {e}")
                            continue
                            
                    except (ConnectionError, ConnectionResetError, socket.error) as e:
                        print(f"[Client] Connection lost: {e}")
                        break
                        
            except (socket.timeout, ConnectionRefusedError, OSError) as e:
                print(f"[Client] Connection failed: {e}")
            except Exception as e:
                print(f"[Client] Unexpected error: {e}")
            finally:
                if sock:
                    try:
                        print("[Client] Closing socket")
                        sock.close()
                    except:
                        pass
                    break
                        
            # Reconnect logic
            if not self._stop_evt.is_set():
                print(f"[Client] Reconnecting in {self.reconnect_delay:.1f} seconds...")
                self._stop_evt.wait(self.reconnect_delay)
                # Exponential backoff, but cap at max delay
                self.reconnect_delay = min(self.reconnect_delay * 1.5, self.max_reconnect_delay)
                
        print("[Client] Stopped")
        if sock:
            print("[Client] Closing socket")
            sock.close()
            print("[Client] Socket closed")
        return 0


def client_main(args):
    q = queue.Queue()
    stop_evt = threading.Event()
    receiver = PressureReaderClient(args.host, args.port, q, stop_evt)
    receiver.start()

    start_time = time.time()
    try:
        pass
        while True:
            try:
                samp = q.get(timeout=0.5)
            except queue.Empty:
                if args.duration and (time.time() - start_time) >= args.duration:
                    break
                continue
            arr = samp.data
            ts_str = datetime.now().isoformat(sep=' ')
            vals = arr.tolist()
            print(f"[{ts_str}] Values: {vals}")
            if args.duration and (time.time() - start_time) >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        receiver.stop()
        receiver.join()
        print("[Client] Stopped receiving data")

# --- Entry point ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pressure sensor server/client")
    sub = parser.add_subparsers(dest='mode', required=True)
    # server mode
    ps = sub.add_parser('server', help='Run as pressure server on Raspberry Pi')
    ps.add_argument('--serial-port', default='/dev/ttyUSB2', help='Serial port')
    ps.add_argument('--baud', type=int, default=115200, help='Baud rate')
    ps.add_argument('--fps', type=int, default=10, help='Sampling rate (FPS)')
    ps.add_argument('--host', default='10.42.0.2', help='Bind address')
    ps.add_argument('--port', type=int, default=9000, help='TCP port')
    ps.add_argument('--debug', action='store_true', help='Enable debug output')
    ps.add_argument('--list-ports', action='store_true', help='List available serial ports and exit')
    # client mode
    pc = sub.add_parser('client', help='Run as pressure client on local host')
    pc.add_argument('--host', default='10.42.0.2', help='Server IP')
    pc.add_argument('--port', type=int, default=9000, help='Server port')
    pc.add_argument('--duration', type=float, default=None, help='Seconds to run (default: infinite)')
    pc.add_argument('--save', action='store_true', help='Save to CSV')
    pc.add_argument('--suffix', default='', help='Filename suffix for CSV')
    args = parser.parse_args()

    # Handle list-ports option
    if hasattr(args, 'list_ports') and args.list_ports:
        try:
            import serial.tools.list_ports
            ports = serial.tools.list_ports.comports()
            print("Available serial ports:")
            for port in ports:
                print(f"  {port.device} - {port.description}")
        except ImportError:
            print("pyserial not installed with list_ports support")
        exit(0)

    if args.mode == 'server':
        server_main(args)
    else:
        client_main(args)
