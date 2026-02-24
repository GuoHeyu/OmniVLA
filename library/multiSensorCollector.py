#!/usr/bin/env python3
# collector.py
import time, signal
from queue import Queue, Empty
import threading

from mmWaveRadar.Rhino_Radar_TR44_threading import RadarReader, Sample as RadarSample
from depthCamera_SDK.depth_threading import DepthReader, Sample as DepthSample

def sink(sample):
    """Simple demo sink – print one line."""
    print(f"{sample.sensor:7s}  t={sample.ts_ns}  shape={sample.data.shape}")

def main():
    q: Queue = Queue(maxsize=256)
    sensors = [
        RadarReader("/dev/ttyUSB2", q),
        DepthReader(q), # ~30 fps
    ]

    stop_event = threading.Event()
    # graceful Ctrl-C
    def cleanup(sig, frame):
        print("\nStopping…")
        stop_event.set()
        for s in sensors: s.stop()
    signal.signal(signal.SIGINT, cleanup)

    for s in sensors: s.start()

    while not stop_event.is_set():
        try:
            samp = q.get(timeout=0.2)
            sink(samp)
        except Empty:
            if stop_event.is_set():       # time to leave the loop
                break
            print("No samples received in the last 0.2 s")
            continue


if __name__ == "__main__":
    main()
