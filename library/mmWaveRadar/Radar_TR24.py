import pprint
import numpy as np
import time
import multiprocessing as mp
import ctypes
import platform

from ifxradarsdk import get_version_full
from ifxradarsdk.fmcw import DeviceFmcw
from ifxradarsdk.fmcw.types import FmcwSimpleSequenceConfig, FmcwSequenceChirp

from mmWaveRadar.get_radar_profiles import *

# We use a separate thread to collect the radar data to a queue. 
# This is to avoid blocking the main thread.
# Also decouples the FPS of the radar and main GUI thread.
data_bf_size = 0 # inf
q_waitout = 2
radar_data_q = mp.Queue(maxsize=data_bf_size)


def num_rx_antennas_from_rx_mask(rx_mask):
    # popcount for rx_mask
    c = 0
    for i in range(8):
        if rx_mask & (1 << i):
            c += 1
    return c

radar_worker_flag = mp.Event() # flag to stop radar worker thread

# Solution from GPT-4 to prevent the win10 form putting the pupil worker into sleep.
# Define Windows API SetThreadExecutionState
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
def prevent_sleep():
    if platform.system() == "Windows":
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS |
            ES_SYSTEM_REQUIRED
        )


# Radar worker thread fetches frame from the radar device using radar SDK. 
def radar_worker_run(radar_data_q, radar_worker_flag, config, fps):
    # make sure this process keeps running,
    # otherwise the OS may put it to sleep for a short while to let other processes run.
    prevent_sleep()

    print("Radar worker running...")
    # Only one radar device now.
    radar_dev = DeviceFmcw(uuid="00323353-4834-4a57-3234-303333303131") # Radar device
    print("Radar uuid: " + radar_dev.get_board_uuid())

    # configure device
    sequence = radar_dev.create_simple_sequence(config)
    radar_dev.set_acquisition_sequence(sequence)

    print("radar worker finish config, start collecting...")

    frame_ct = 0
    cur_t = time.perf_counter()
    while True:
        if radar_worker_flag.is_set():
            break

        frame = radar_dev.get_next_frame()
        print(f"shape of frame: {(frame[0].shape)}, {(frame[1].shape)}")  # Debugging line to check frame shape
        frame_stamped = {"raw_frame": frame, "time_stamp": time.time()}
        radar_data_q.put(frame_stamped)
        print("Radar worker put a frame. Queue size: {}".format(radar_data_q.qsize()))

        frame_ct += 1
        if frame_ct % 200 == 0:
            print("radar worker fps = {}".format(200/ (time.perf_counter() - cur_t)))
            cur_t = time.perf_counter()

    del radar_dev
    radar_data_q.close()
    print("Radar worker stopped.")
    return

class Radar():
    def __init__(self, FPS = 100.0):

        # case 1 % BGT60ATR24C (face tracking config)
        #     DevConf = DeviceConfig(1e6, ... % sample_rate_Hz
        #                            15, ... % rx_mask
        #                            1, ... % tx_mask
        #                            7, ... % tx_power_level
        #                            28, ... % if_gain_dB
        #                            58e9, ... % start_frequency_Hz
        #                            63e9, ... % end_frequency_Hz
        #                            64, ... % num_samples_per_chirp
        #                            4, ... % num_chirps_per_frame
        #                            500e-6, ... % chirp_repetition_time_s
        #                            frame_rep_time, ... % frame_repetition_time_s
        #                            20000, ... % hp_cutoff_Hz
        #                            500000, ... % aaf_cutoff_Hz
        #                            1); % mimo_mode
    
        # fps = 5.0 # Matplotlib supports only around 5FPS
        fps = FPS
        # Notes;
        # 1. datasheet of TR24 shows 62GHz is max, but we can set 63Ghz?
        # 2. Mind the minimal detection range... Need to figure out suitable config.
        # 3. Mind the strange antenna mapping..
        config = FmcwSimpleSequenceConfig(
            frame_repetition_time_s= 1/fps,  # Frame repetition time 10ms, -- 100fps default.
            chirp_repetition_time_s=500e-6,  # Chirp repetition time (or pulse repetition time) of 0.5ms
            num_chirps=4,  # chirps per frame
            tdm_mimo=True,  # MIMO enabled
            chirp=FmcwSequenceChirp(
                start_frequency_Hz=58e9,  # start frequency: 60 GHz
                end_frequency_Hz=63e9,  # end frequency: 61.5 GHz ()
                sample_rate_Hz=1e6,  # ADC sample rate of 1MHz
                num_samples=64,  # 64 samples per chirp
                rx_mask=15,  # RX antennas all activated (1111)
                tx_mask=3,  # TX antenna 0&1 activated (11)
                tx_power_level=10,  # TX power level of 31
                lp_cutoff_Hz= int(500e3),  # Anti-aliasing cutoff frequency of 500kHz --> cut-off 95cm.
                hp_cutoff_Hz= int(5e3),  # 5kHz cutoff frequency for high-pass filter --> cut-off 0.95cm (the larger the more it limits short distance paths)
                if_gain_dB=33,  # 33dB if gain
            )
            # FmcwMetrics:
            # range_resolution_m: 0.029979243874549866
            # max_range_m: 0.9593358039855957
            # max_speed_m_s: 2.477623462677002
            # speed_resolution_m_s: 1.238811731338501
            # center_frequency_Hz: 60500000000.0
        )
        self.config = config

        device = DeviceFmcw() # Detect radar device

        print(f"Radar SDK Version: {get_version_full()}")
        print("Sensor: " + str(device.get_sensor_type()))

        # configure device
        sequence = device.create_simple_sequence(config)
        # device.set_acquisition_sequence(sequence)

        # get metrics and print them
        chirp_loop = sequence.loop.sub_sequence.contents
        metrics = device.metrics_from_sequence(chirp_loop)
        pprint.pprint(metrics)

        # get maximum range
        self.max_range_m = metrics.max_range_m
        self.range_resolution_m = metrics.range_resolution_m
        self.min_range_m = np.floor(0.5 / metrics.range_resolution_m) * \
             metrics.range_resolution_m 
        self.num_rx_antennas = num_rx_antennas_from_rx_mask(config.chirp.rx_mask)
        self.num_beams = 27  # number of beams
        self.max_angle_degrees = 60  # maximum angle, angle ranges from -40 to +40 degrees

        del device

        self.radar_worker = mp.Process(target=radar_worker_run, args=(radar_data_q, radar_worker_flag, config, fps))
        self.radar_worker.start()
        time.sleep(5) # wait for radar to start

    def __del__(self):
        global radar_worker_flag
        print("Stopping Radar worker...")
        radar_worker_flag.set()
        self.radar_worker.join(timeout=0.5)
        if self.radar_worker.is_alive():
            print("Radar worker is still running, killing it...")
            self.radar_worker.terminate()
            self.radar_worker.join()
        print("Radar object del done.")
    
    def live_range_angle_plot(self, flag_3D: bool = False):
        plot = LivePlot(self.max_angle_degrees, self.max_range_m, self.min_range_m, flag_3D=flag_3D)
        method = 'dbf'

        while not plot.is_closed():
            frame = self.get_next_frame()
            print(f"Received frame with shape: {frame.shape}")
            if not flag_3D:
                # frame_formatted = np.concatenate([frame[0][i:i+1, :,:] for i in ant_maps])
                frame_formatted = np.stack([frame[0][2], frame[0][0], frame[0][1],
                                            frame[1][3]], axis=0)
                # frame_formatted = np.stack([frame[0][3], frame[0][1], frame[1][0]],
                #                             axis=0)
                
                beam_range_energy = get_range_angle_map(frame_formatted, self.config, self.num_beams, self.max_angle_degrees)
                
                min_bin_idx = int(self.min_range_m /self.range_resolution_m)
                beam_range_energy = beam_range_energy[min_bin_idx:, :]
                beam_range_energy -= np.max(beam_range_energy)
                # Find dominant angle of target
                _, idx = np.unravel_index(beam_range_energy.argmax(), beam_range_energy.shape)
                angle_degrees = np.linspace(-self.max_angle_degrees, self.max_angle_degrees, self.num_beams)[idx]

                # And plot...
                print(f"Beam range energy example: {beam_range_energy[15, 0:13]}")
                plot.draw(beam_range_energy, f"Range-Angle map using DBF, angle={angle_degrees:+02.0f} degrees")
            else:
                # right and down space map for each antenna
                ant_space_map = np.array(
                    [[1,1],
                     [1,2],
                     [1,0],
                     [0,2],
                     [2,2],
                     [2,3],
                     [2,1],
                     [1,3]]
                )

                # Elevation * Azimuth * Range
                Ele_azi_range_energy = get_range_angle_map_3D(np.array(frame), ant_space_map, self.num_beams, self.max_angle_degrees,
                                                            method)
                min_bin_idx = int(self.min_range_m /self.range_resolution_m)
                Ele_azi_range_energy = Ele_azi_range_energy[:,:,min_bin_idx:]
                Ele_azi_range_energy -= np.max(Ele_azi_range_energy)
                Ele_azi_range = np.argmax(Ele_azi_range_energy, axis=2) * self.range_resolution_m + self.min_range_m
                Ele_azi_range[Ele_azi_range == self.min_range_m] = self.max_range_m

                # Find nearest target angle
                _, idx = np.unravel_index(Ele_azi_range.argmax(), Ele_azi_range.shape)
                azi_angle_degrees = np.linspace(-self.max_angle_degrees, self.max_angle_degrees, self.num_beams)[idx]
                ele_angle_degrees = np.linspace(-self.max_angle_degrees, self.max_angle_degrees, self.num_beams)[idx // self.num_beams]
                # And plot...
                plot.draw(Ele_azi_range, f"Azimuth-Elevation map using {method}, angle=({ele_angle_degrees:+02.0f},{azi_angle_degrees:+02.0f}) degrees")


        plot.close()

    def get_radar_frame_list(self):
        frame_list = []
        # frame has dimension num_rx_antennas x num_chirps_per_frame x num_samples_per_chirp
        frame_num = max(radar_data_q.qsize(), 1) # at least 1
        for _ in range(frame_num):
            try:
                radar_frame = radar_data_q.get(timeout=q_waitout)
            except Exception as e:
                print("Get radar frame failed. {} return now with list_len = {}/{}".format(e, len(frame_list), frame_num))
                return frame_list
            
            frame_list.append(radar_frame)
        return frame_list

    def get_next_frame(self, with_timestamp=False):
        # frame has dimension num_rx_antennas x num_chirps_per_frame x num_samples_per_chirp
        frame_num = radar_data_q.qsize()
        if frame_num == 0:
            print("Radar data queue is empty. waiting ...")
            frame = radar_data_q.get(timeout=q_waitout)
            if with_timestamp:
                return frame
            else:
                return frame["raw_frame"]

        # flush all frames in the queue, and return the last one
        while frame_num > 0:
            frame = radar_data_q.get(timeout=q_waitout) # This should not be blocked, otherwise radar fps is too low.
            frame_num -= 1
        if with_timestamp:
            return frame
        else:
            return frame["raw_frame"]

    def get_available_stamped_frames(self):
        # frame has dimension num_rx_antennas x num_chirps_per_frame x num_samples_per_chirp
        frame_num = radar_data_q.qsize()
        frame_list = []
        for i in range(frame_num):
            frame_list.append(radar_data_q.get(block=False)) # This should not be blocked, otherwise radar fps is too low.

        # frame_contents = self.device.get_next_frame()
        # frame = frame_contents[0]
        # return frame_contents
        return frame_list

    def live_range_and_phase_plots(self):
        draw = Draw(self.max_range_m, self.num_rx_antennas, self.config.chirp.num_samples)
        while draw.is_open():
            frame = self.get_next_frame()
            frame_formatted = frame[0]
            draw.draw(get_range_fft(frame_formatted, self.config))
        draw.close()

    # def live_phase_plots(self):
    #     draw = Draw(self.max_range_m, self.num_rx_antennas, self.config.chirp.num_samples)

    #     while draw.is_open():
    #         frame = self.get_next_frame()
            
    #         frame_formatted = frame[0]

    #         draw.draw(get_range_fft_phase(frame_formatted, self.config))

    #     draw.close()

if __name__ == "__main__":
    radar = Radar()

    radar.live_range_angle_plot(flag_3D=False)

    # radar.live_range_plots()
    # radar.live_range_and_phase_plots()

    # radar.live_range_and_phase_plots()
    del radar
