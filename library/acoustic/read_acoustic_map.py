# serial_rgb565_viewer.py
import re, sys, time
import numpy as np
import cv2
import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM21"
BAUD = int(sys.argv[2]) if len(sys.argv) > 2 else 115200

# Your board’s frame format
W, H = 16, 16               # <- from your printout
RGB565_LITTLE_ENDIAN = False

START_TAG = b"IMG_START"    # expects: IMG_START:LEN
END_TAG   = b"IMG_END"
header_re = re.compile(rb"IMG_START[: ](\d+)(?:[ \t]*\r?\n)?")


def decode_rgb565(payload: bytes, w: int, h: int, little_endian: bool = True):
    """payload -> BGR888 image for cv2.imshow."""
    if len(payload) != w*h*2:
        return None
    dt = "<u2" if little_endian else ">u2"
    pix = np.frombuffer(payload, dtype=dt).reshape(h, w)

    # Expand 5/6/5 bits to 8-bit channels
    r = ((pix >> 11) & 0x1F).astype(np.uint16)
    g = ((pix >> 5)  & 0x3F).astype(np.uint16)
    b = ( pix        & 0x1F).astype(np.uint16)

    r = (r * 255 // 31).astype(np.uint8)
    g = (g * 255 // 63).astype(np.uint8)
    b = (b * 255 // 31).astype(np.uint8)

    # cv2 wants BGR order
    return np.dstack([b, g, r])

def open_serial(port, baud):
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.timeout = 0.05
    ser.xonxoff = False
    ser.rtscts  = False
    ser.dsrdtr  = False
    ser.open()
    ser.setDTR(False)
    ser.setRTS(False)
    try:
        ser.set_buffer_size(rx_size=256000, tx_size=256000)
    except Exception:
        pass
    return ser

def main():
    ser = open_serial(PORT, BAUD)
    print(f"Opened {ser.port} @ {ser.baudrate}. Waiting for frames… Press 'q' to quit.")

    buf = bytearray()
    need = None
    last = time.time(); frames = 0

    try:
        while True:
            buf.extend(ser.read(ser.in_waiting or 1))

            if need is None:
                i = buf.find(START_TAG)
                if i != -1:
                    if i: del buf[:i]
                    m = header_re.match(buf)
                    if m:
                        need = int(m.group(1))
                        del buf[:m.end()]
                        if need != W*H*2:
                            print(f"[WARN] Header length {need} ≠ W*H*2 ({W*H*2}). Using header.")
                    else:
                        if len(buf) > 256: buf[:] = buf[-256:]
                        continue

            if need is not None and len(buf) >= need:
                payload = bytes(buf[:need]); del buf[:need]

                # eat trailing END_TAG and CR/LF if present
                if buf.startswith(END_TAG): del buf[:len(END_TAG)]
                while buf[:1] in (b"\r", b"\n"): del buf[:1]

                img = decode_rgb565(payload, W, H, RGB565_LITTLE_ENDIAN)
                if img is None:
                    print(f"[WARN] Could not decode payload of {len(payload)} bytes.")
                else:
                    up = cv2.resize(img, (W*16, H*16), interpolation=cv2.INTER_NEAREST)
                    cv2.imshow("Serial RGB565", up)
                    cv2.waitKey(1)
                    frames += 1
                    now = time.time()
                    if now - last >= 1:
                        print(f"FPS: {frames/(now-last):.2f}")
                        frames = 0; last = now

                need = None

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        ser.close()
        cv2.destroyAllWindows()
        print("Closed.")

if __name__ == "__main__":
    main()
