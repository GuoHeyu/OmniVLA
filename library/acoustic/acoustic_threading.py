# serial_feature_map.py
# Reusable sampler that reads framed payloads from a serial port and (optionally) decodes RGB565.
# Frame format on wire:  b"IMG_START:<LEN>" + <LEN bytes> + b"IMG_END" (+ optional CR/LF)
#
# Usage:
#   pip install pyserial opencv-python numpy
#   python serial_feature_map.py COM21 115200

import re
import sys
import time
import threading
from dataclasses import dataclass
from queue import Queue
from typing import Optional

import numpy as np
import cv2
import serial

# ---- Keep API/style consistent with your thermal_threading.py (Sample + threaded reader) ----
@dataclass
class Sample:
    ts_ns: int
    sensor: str
    data: any  # numpy array or raw bytes


class AcousticSampler(threading.Thread):
    """
    Threaded serial-frame reader.

    - Non-visual: only produces Sample objects into out_q.
    - Looks for headers like b'IMG_START:512' and reads exactly that many bytes.
    - Optional RGB565 -> BGR888 decode (set fmt='rgb565' + width/height).
    - Keeps DTR/RTS de-asserted so boards that reset on open keep running.

    Args:
        out_q: Queue to receive Sample(ts_ns, 'serial_img', ndarray)
        port: e.g. 'COM21' or '/dev/ttyUSB0'
        baud: e.g. 115200, 921600
        fmt: 'rgb565' | 'jpeg' | 'png' | 'raw_gray8' | 'raw_rgb888' | 'bytes'
        width, height: required for raw/rgb565 formats
        little_endian_rgb565: True if bytes are little-endian
        start_tag, end_tag: framing markers
        timeout_s: serial read timeout
    """
    def __init__(
        self,
        out_q: Queue,
        port: str,
        baud: int = 115200,
        fmt: str = "rgb565",
        width: Optional[int] = None,
        height: Optional[int] = None,
    ):
        super().__init__(name="AcousticSampler", daemon=True)
        self.q = out_q
        self.port = port
        self.baud = baud
        self.fmt = fmt.lower()
        self.width = width
        self.height = height
        self.le565 = False
        self.start_tag = b"IMG_START"
        self.end_tag = b"IMG_END"
        self.timeout_s = 0.05
        self.sensor_name = "acoustic"

        self._stop = threading.Event()
        self._pause = threading.Event()
        self._pause.set()  # start in running state

        # Compile once
        self._hdr_re = re.compile(rb"IMG_START[: ](\d+)(?:[ \t]*\r?\n)?")


        # Serial will be opened in run()
        self._ser: Optional[serial.Serial] = None

        # quick validation
        if self.fmt in ("rgb565", "raw_gray8", "raw_rgb888"):
            if not (self.width and self.height):
                raise ValueError(f"{self.fmt} requires width and height")

    # ---- lifecycle ----
    def pause(self):  self._pause.clear()
    def resume(self): self._pause.set()
    def stop(self):   self._stop.set(); self._pause.set()  # wake loop

    # ---- decoding helpers ----
    def _decode_rgb565(self, payload: bytes) -> Optional[np.ndarray]:
        if len(payload) != self.width * self.height * 2:
            return None
        dt = "<u2" if self.le565 else ">u2"
        pix = np.frombuffer(payload, dtype=dt).reshape(self.height, self.width)
        r = ((pix >> 11) & 0x1F).astype(np.uint16)
        g = ((pix >> 5)  & 0x3F).astype(np.uint16)
        b = ( pix        & 0x1F).astype(np.uint16)
        r = (r * 255 // 31).astype(np.uint8)
        g = (g * 255 // 63).astype(np.uint8)
        b = (b * 255 // 31).astype(np.uint8)
        return np.dstack([b, g, r])  # BGR for OpenCV

    def _decode_raw_gray8(self, payload: bytes) -> Optional[np.ndarray]:
        if len(payload) != self.width * self.height:
            return None
        img = np.frombuffer(payload, dtype=np.uint8).reshape(self.height, self.width)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def _decode_raw_rgb888(self, payload: bytes) -> Optional[np.ndarray]:
        if len(payload) != self.width * self.height * 3:
            return None
        img = np.frombuffer(payload, dtype=np.uint8).reshape(self.height, self.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def _decode_compressed(self, payload: bytes) -> Optional[np.ndarray]:
        arr = np.frombuffer(payload, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img

    def _payload_to_image(self, payload: bytes) -> any:
        if self.fmt == "rgb565":
            return self._decode_rgb565(payload)
        elif self.fmt == "raw_gray8":
            return self._decode_raw_gray8(payload)
        elif self.fmt == "raw_rgb888":
            return self._decode_raw_rgb888(payload)
        elif self.fmt in ("jpeg", "png"):
            return self._decode_compressed(payload)
        elif self.fmt == "bytes":
            return payload  # caller can decode
        else:
            return None

    # ---- main loop ----
    def run(self):
        buf = bytearray()
        need = None

        # open serial
        ser = serial.Serial()
        ser.port = self.port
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

            while not self._stop.is_set():
                if not self._pause.is_set():
                    # paused: drain small bursts to avoid stale frames
                    ser.read(ser.in_waiting or 1)
                    time.sleep(0.05)
                    continue

                # read whatever is available
                chunk = ser.read(ser.in_waiting or 1)
                if chunk:
                    buf.extend(chunk)

                # find header if we don't yet know length
                if need is None:
                    i = buf.find(self.start_tag)
                    if i != -1:
                        if i:
                            del buf[:i]
                        m = self._hdr_re.match(buf)
                        if m:
                            need = int(m.group(1))
                            del buf[:m.end()]
                        else:
                            # header incomplete; keep buffer bounded
                            if len(buf) > 256:
                                buf[:] = buf[-256:]
                            continue

                # have a target length and enough bytes?
                if need is not None and len(buf) >= need:
                    payload = bytes(buf[:need]); del buf[:need]

                    # eat trailing END_TAG and CR/LF
                    if buf.startswith(self.end_tag):
                        del buf[:len(self.end_tag)]
                    while buf[:1] in (b"\r", b"\n"):
                        del buf[:1]

                    ts = time.time_ns()
                    img_or_bytes = self._payload_to_image(payload)
                    self.q.put(Sample(ts, self.sensor_name, img_or_bytes))
                    need = None

        except Exception as e:
            print(f"[{self.name}] Error: {e}")
        finally:
            try:
                if self._ser and self._ser.is_open:
                    self._ser.close()
            finally:
                self._ser = None
            print(f"[{self.name}] Stopped.")


# ---------------------- Demo / Visualization & FPS (not used by the class) ----------------------
if __name__ == "__main__":
    """
    Example: read 16x16 RGB565 frames and visualize with cv2, printing FPS.
    Change fmt/size to match your firmware.
    """
    port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyUSB0"
    baud = int(sys.argv[2]) if len(sys.argv) > 2 else 115200

    W, H = 16, 16
    fmt = "raw_gray8"  # 'rgb565' | 'jpeg' | 'png' | 'raw_gray8' | 'raw_rgb888' | 'bytes'

    q = Queue(maxsize=8)
    sampler = AcousticSampler(
        out_q=q,
        port=port,
        baud=baud,
        fmt=fmt,
        width=W,
        height=H,
    )
    sampler.start()

    print(f"[main] Reading {fmt} frames from {port}@{baud}. Press 'q' to quit.")
    t0 = time.time(); frames = 0

    try:
        while True:
            samp: Sample = q.get(timeout=10.0)
            data = samp.data
            if data is None:
                continue

            # Visualization here (class itself does not show)
            if isinstance(data, (bytes, bytearray)):
                # if you chose fmt='bytes', decode here
                img = None
            else:
                img = data  # already BGR for cv2

            if img is not None:
                # upscale tiny feature maps for visibility
                up = cv2.resize(img, (W*16, H*16), interpolation=cv2.INTER_NEAREST)
                cv2.imshow("Serial Feature Map", up)
                cv2.waitKey(1)

            frames += 1
            now = time.time()
            if now - t0 >= 1.0:
                print(f"FPS: {frames/(now - t0):.2f}")
                frames = 0
                t0 = now

            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    except Exception as e:
        print("[main] Error:", e)
    finally:
        sampler.stop()
        sampler.join()
        cv2.destroyAllWindows()
        print("[main] Done.")
