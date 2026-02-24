import serial
import argparse
import time
import csv
import os
from datetime import datetime

parser = argparse.ArgumentParser(description='reading pressure sensor data')
parser.add_argument('--port', type=str, default='COM3', help='Serial port to use')
parser.add_argument('--baud', type=int, default=115200, help='Baud rate for serial communication')
parser.add_argument('--save', action='store_true', help='Save the data to file')
parser.add_argument('--suffix', type=str, default='', help='Suffix for filename')
parser.add_argument('--time', type=int, default=10, help='Duration time in seconds')
parser.add_argument('--fps', type=int, default=10, help='Frames per second for ADC sampling')

args = parser.parse_args()
PORT = args.port
BAUD = args.baud
SAVE = args.save
FPS = args.fps
SUFFIX = args.suffix
DURATION = args.time

def bcd_to_int(bcd_bytes):
    return int(''.join(f"{(b >> 4) & 0xF}{b & 0xF}" for b in bcd_bytes))

def hex_to_int(hex_bytes):
    return (hex_bytes[0] << 8) + hex_bytes[1]

def calc_checksum(bytes_list):
    return (~sum(bytes_list) + 1) & 0xFF

def parse_frame(frame, mode='bcd'):
    checksum = calc_checksum(frame[1:-1])
    if checksum != frame[-1]:
        return None
    sensor_values = []
    for i in range(4):  # 4 channels
        offset = 3 + i * 2
        data_bytes = frame[offset:offset+2]
        value = bcd_to_int(data_bytes) if mode == 'bcd' else hex_to_int(data_bytes)
        sensor_values.append(value)
    return sensor_values

def set_update_interval(ser, interval_ms: int):
    if not (100 <= interval_ms <= 60000):
        raise ValueError("Interval must be between 100 and 60000 ms")
    high_byte = (interval_ms >> 8) & 0xFF
    low_byte = interval_ms & 0xFF
    frame = [0xFF, 0x82, 0x00, high_byte, low_byte]
    checksum = calc_checksum(frame[1:])
    frame.append(checksum)
    ser.write(bytes(frame))
    print(f"Sent set upload interval command: interval = {interval_ms} ms")

def main():
    try:
        ser = serial.Serial(PORT, BAUD, timeout=1)
        buffer = bytearray()
        print("Connecting to sensors... Press Ctrl+C to exit.")
        set_update_interval(ser, 1000 // FPS)

        if SAVE:
            timestamp = time.strftime("%Y%m%d_%H%M")
            filename = f"pressure_data_{timestamp}{'_' + SUFFIX if SUFFIX else ''}.csv"
            os.makedirs("pressure_logs", exist_ok=True)
            log_dir = os.path.join(os.getcwd(), "./library/pressureSensor/pressure_logs")
            os.makedirs(log_dir, exist_ok=True)
            filepath = os.path.join(log_dir, filename)
            f = open(filepath, 'w', newline='')
            writer = csv.writer(f)
            writer.writerow(["timestamp", "sensor1", "sensor2", "sensor3", "sensor4"])

        start_time = time.time()
        while time.time() - start_time < DURATION:
            data = ser.read(1)
            if data:
                buffer += data
                if len(buffer) > 12:
                    buffer = buffer[-12:]
                if len(buffer) == 12 and buffer[0] == 0xFF:
                    values = parse_frame(buffer)
                    if values:
                        ts = time.time()
                        print(f"[{ts:.2f}] Sensor 1~4: {values}")
                        if SAVE:
                            writer.writerow([datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S.%f')]  + values)
                    buffer.clear()

    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting...")
    finally:
        if SAVE:
            f.close()
            print(f"Saved pressure data to {filepath}")
        try:
            ser.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
