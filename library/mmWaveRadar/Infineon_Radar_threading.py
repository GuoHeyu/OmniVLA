#!/usr/bin/env python3
import threading
import time
from queue import Queue
from dataclasses import dataclass
import numpy as np
import cv2

from ifxradarsdk.fmcw import DeviceFmcw
from ifxradarsdk.fmcw.types import FmcwSimpleSequenceConfig, FmcwSequenceChirp
try:
    from mmWaveRadar.get_radar_profiles import get_range_angle_map
except ImportError:
    from library.mmWaveRadar.get_radar_profiles import get_range_angle_map

@dataclass
class Sample:
    """
    ts_ns : int            # timestamp in nanoseconds
    sensor: str            # sensor name, e.g., 'radar'
    data  : np.ndarray     # stacked frame: shape (2, RX, chirps, ADC)
    """
    ts_ns: int
    sensor: str
    data: np.ndarray


class RadarTR24Sampler(threading.Thread):
    """
    Threaded sampler for Infineon TR24 FMCW radar with optional real-time display.

    Args:
        out_q (Queue): queue to put Sample objects into
        fps (float): desired frame repetition rate in Hz (default 100)
        uuid (str): optional radar UUID; uses first available if None
        port (str): optional port
        showFigure (bool): whether to pop up a cv2 window (default False)
        visStep (int): only update display every visStep frames (default 10)
        imgMin (float): min value for clipping feature map (default 0.0)
        imgMax (float): max value for clipping feature map (default 1.0)
    """
    def __init__(
        self,
        out_q: Queue,
        fps: float = 100.0,
        uuid: str = None,
        port: str = None,
        showFigure: bool = False,
        visStep: int = 10,
        imgMin: float = -50.0,
        imgMax: float = -16.0,
    ) -> None:
        super().__init__(name="RadarTR24Sampler", daemon=True)
        self.q = out_q
        self.fps = fps
        self.uuid = uuid
        self.port = port
        self._stop_event = threading.Event()

        # display params
        self.showFigure = showFigure
        self.visStep = visStep
        self.imgMin = imgMin
        self.imgMax = imgMax
        self._frame_count = 0

        # build FMCW sequence config
        self.config = FmcwSimpleSequenceConfig(
            frame_repetition_time_s = 1.0 / self.fps,
            chirp_repetition_time_s= 500e-6,
            num_chirps            = 4,
            tdm_mimo              = True,
            chirp = FmcwSequenceChirp(
                start_frequency_Hz = 58e9,
                end_frequency_Hz   = 63e9,
                sample_rate_Hz     = 1e6,
                num_samples        = 64,
                rx_mask            = 0b1111,  # 4 RX
                tx_mask            = 0b11,    # 2 TX
                tx_power_level     = 10,
                lp_cutoff_Hz       = int(500e3),
                hp_cutoff_Hz       = int(5e3),
                if_gain_dB         = 33,
            ),
        )

        # Try loading reference data from multiple paths
        try:
            self.ref_raw_infineon = np.load('./library/mmWaveRadar/ref_raw_infineon.npy')
        except FileNotFoundError:
            try:
                self.ref_raw_infineon = np.load('./mmWaveRadar/ref_raw_infineon.npy')
            except FileNotFoundError:
                raise FileNotFoundError("Could not find ref_raw_infineon.npy in either ./library/mmWaveRadar/ or ./mmWaveRadar/")

    def stop(self) -> None:
        """Signal the thread to stop sampling."""
        self._stop_event.set()
    
    def get_feature_map(self, frame: np.ndarray) -> np.ndarray:
        frame -= self.ref_raw_infineon
        frame_formatted = np.stack([frame[0,2], frame[0,0], frame[0,1],
                                            frame[1,3]], axis=0)
        beam_range_energy = get_range_angle_map(frame_formatted, self.config, 45, 60)
        beam_range_energy = beam_range_energy[0:32, :]
        return beam_range_energy

    def run(self) -> None:
        """Open device, configure sequence, enqueue frames and optionally show them."""
        # open radar device
        max_retries = 5
        retry_count = 0
        radar_dev = None
        while retry_count < max_retries and not self._stop_event.is_set():
            try:
                radar_dev = DeviceFmcw(uuid=self.uuid, port=self.port)
                break
            except Exception as e:
                print(f"Failed to create radar device (attempt {retry_count + 1}/{max_retries}): {e}")
                retry_count += 1
                time.sleep(1)
        if radar_dev is None:
            raise RuntimeError("Unable to create radar device after 5 attempts.")

        sequence = radar_dev.create_simple_sequence(self.config)
        radar_dev.set_acquisition_sequence(sequence)

        # main loop
        while not self._stop_event.is_set():
            frame_list = radar_dev.get_next_frame()
            stacked = np.stack(frame_list, axis=0)  # (2TX,4RX,4Chirp,64ADC)
            timestamp = time.time_ns()
            self.q.put(Sample(timestamp, "radar_arm", stacked))

            # visualization
            if self.showFigure:
                self._frame_count += 1
                if self._frame_count % self.visStep == 0:
                    fmap = self.get_feature_map(stacked)  # assume returns 2D np array
                    print(f"Frame {self._frame_count}: ts={timestamp}, shape={fmap.shape}")
                    # clip & normalize
                    clipped = np.clip(fmap, self.imgMin, self.imgMax)
                    normed = ((clipped - self.imgMin) / (self.imgMax - self.imgMin) * 255).astype(np.uint8)
                    colored = cv2.applyColorMap(normed, cv2.COLORMAP_JET)
                    # Scale up the radar image
                    scale = 8  # 8x larger
                    img_large = cv2.resize(colored, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                    img_large = cv2.flip((cv2.flip(img_large, 0)), 1)
                    h, w = img_large.shape[:2]
                    # x‑label at bottom center
                    cv2.putText(
                        img_large,
                        "Azimuth",
                        (w//2 - 30, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )

                    # y‑label on left (horizontal text—cv2 can't easily rotate fonts)
                    cv2.putText(
                        img_large,
                        "Range",
                        (10, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )
                    cv2.imshow("Radar Arm Range-Azimuth Plot", img_large)
                    cv2.waitKey(1)

        # cleanup
        try:
            del radar_dev
        except Exception:
            pass
        if self.showFigure:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    # smoke test
    from queue import Queue, Empty
    import time as _t
    save = True
    save = False
    q = Queue()
    sampler = RadarTR24Sampler(q, fps=30.0, port="/dev/serial/by-id/usb-Infineon_IFX_CDC-if00", showFigure=True, visStep=5)
    sampler.start()
    t0 = _t.time()
    frame_count = 0
    all_frames = np.zeros((50*5, 2, 4, 4, 64), dtype=np.float32) if save else None
    try:
        while _t.time() - t0 < 1000:
            try:
                s = q.get(timeout=1)
                frame_count += 1
                print(f"Frame: ts={s.ts_ns}, shape={s.data.shape}")
                if save:
                    all_frames[(frame_count - 1)] = s.data
            except Empty:
                pass
    finally:
        elapsed = _t.time() - t0
        print(f"Captured {frame_count} frames in {elapsed:.2f} seconds. FPS: {frame_count / elapsed:.2f}")
        if save:
            np.save("infineon_radar_frames.npy", all_frames[:frame_count])
            print(f"Saved {frame_count} frames to infineon_radar_frames.npy")
        sampler.stop()
        sampler.join()
