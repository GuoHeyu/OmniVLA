import serial
import time
import numpy as np

def minimal_radar_reader(serialPortName):
    HEADER = b'\xA1\xA1'
    TAIL = b'\xB1\xB1'
    FRAME_SIZE = 1024  # number of uint16 values (4RX * 4 Chirps * 64 ADC)
    NUM_FRAMES = 120*10
    BYTES_PER_SAMPLE = 2
    TOTAL_PAYLOAD_BYTES = FRAME_SIZE * BYTES_PER_SAMPLE

    ser = serial.Serial(serialPortName, baudrate=3000000, timeout=1)
    buffer = b''
    collected_frames = np.zeros((NUM_FRAMES, FRAME_SIZE), dtype=np.int16)

    print("Sending 'scan start'...")
    ser.write(b'scan start\n')

    frame_count = 0
    print("Start reading radar frames...")

    start_time = time.time()  # Start timing

    while frame_count < NUM_FRAMES:
        n = ser.in_waiting
        if n:
            buffer += ser.read(n)

        header_idx = buffer.find(HEADER)
        tail_idx = buffer.find(TAIL, header_idx + len(HEADER))

        if header_idx != -1 and tail_idx != -1 and tail_idx > header_idx:
            frame_data = buffer[header_idx + len(HEADER):tail_idx]
            buffer = buffer[tail_idx + len(TAIL):]

            if len(frame_data) > TOTAL_PAYLOAD_BYTES:
                print(f"Frame {frame_count} has unexpected size: {len(frame_data)}")
                continue
            else:
                # print(f"Frame {frame_count} received with size: {len(frame_data)}")
                pass

            frame_array = np.frombuffer(frame_data, dtype=np.int16)
            collected_frames[frame_count] = frame_array
            frame_count += 1

            if frame_count % 100 == 0:
                print(f"Collected {frame_count}/{NUM_FRAMES} frames")
                print(f"Frames per second (FPS): {frame_count / (time.time() - start_time):.2f}")

    np.save(f"radar_frames_{frame_count}.npy", collected_frames[:frame_count])
    end_time = time.time()  # End timing

    elapsed_time = end_time - start_time
    fps = NUM_FRAMES / elapsed_time
    print(f"Elapsed time for {NUM_FRAMES} frames: {elapsed_time:.2f} seconds")
    print(f"Frames per second (FPS): {fps:.2f}")

    print("Sending 'scan stop'...")
    ser.write(b'scan stop\n')
    ser.close()

    # np.save("radar_frames.npy", collected_frames)
    # print("Saved 100 frames to radar_frames.npy. Done.")

if __name__ == '__main__':
    # minimal_radar_reader('/dev/ttyUSB2')
    minimal_radar_reader('COM8')