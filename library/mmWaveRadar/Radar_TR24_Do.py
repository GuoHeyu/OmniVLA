import pprint
import numpy as np
import time
import multiprocessing as mp
import ctypes

from get_radar_profiles import *

import serial
import serial.tools.list_ports
import sys
import math
import struct

# We use a separate thread to collect the radar data to a queue. 
# This is to avoid blocking the main thread.
# Also decouples the FPS of the radar and main GUI thread.
data_bf_size = 0 # inf
q_waitout = 2
radar_data_q = mp.Queue(maxsize=data_bf_size)

# Define Constants
data_ind = 1
N_Tx = 4
N_channel = 4
N_adc = 32
N_chirp = 32
N_sample = N_chirp*N_adc*N_channel
fdatas = np.zeros([N_channel, N_chirp, N_adc])
baudRate = 3000000
cmd_start = 'scan start\n'  # radar start command
cmd_stop = 'scan stop\n'  # radar stop command
temp_data = b''

# Define functions
def openRadar():
    global com_port, temp0
    # find valid serial port
    plist = list(serial.tools.list_ports.comports())
    if len(plist) <= 0:
        print("No serial ports found!")
        return False
    else:
        valid_serial = 0
        for i in range(0, len(plist)):
            port_list = plist[i]
            serialName = port_list[0]
            print("Found serial port:", serialName)
            
            # Check for common Linux serial port patterns
            if (serialName.startswith('/dev/ttyUSB') or 
                serialName.startswith('/dev/ttyACM') or 
                serialName.startswith('/dev/ttyS')):
                serialPort = serialName
                valid_serial = 1
                print("Using serial port:", serialPort)
                break
                
        if valid_serial == 0:
            print("No valid serial port found!")
            # Use the first available port as fallback
            if len(plist) > 0:
                serialPort = plist[0][0]
                print("Using fallback port:", serialPort)
                valid_serial = 1
            else:
                return False
        
        # Open serial port
        try:
            com_port = serial.Serial(port=serialPort, baudrate=baudRate, bytesize=8, parity='N', stopbits=1, timeout=20)
            com_port.close()
            if not com_port.isOpen():
                com_port.open()
            print("Serial port opened successfully")
        except Exception as e:
            print(f"Failed to open serial port: {e}")
            print("Hint: You may need to add your user to the 'dialout' group:")
            print("sudo usermod -a -G dialout $USER")
            print("Then log out and log back in.")
            return False
                
    # send command for start scan
    com_port.write(cmd_start.encode('utf-8'))  
    
    while 1:
        n = com_port.inWaiting()
        if n:
            temp0 = com_port.read(n)

            find_val = temp0.find(b'scan start')
            if find_val >= 0:
                break
    
    return True

def closeRadar():
    global com_port
    com_port.write(cmd_stop.encode('utf-8'))

radar_worker_flag = mp.Event() # flag to stop radar worker thread

# Solution from GPT-4 to prevent the win10 form putting the pupil worker into sleep.
# Define Windows API SetThreadExecutionState
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
def prevent_sleep():
    # Check if running on Windows
    import platform
    if platform.system() == 'Windows':
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS |
            ES_SYSTEM_REQUIRED
        )
    else:
        # On Linux/Unix systems, we don't need to prevent sleep for this use case
        # The process priority can be adjusted if needed
        pass


# Radar worker thread fetches frame from the radar device using radar SDK. 
def radar_worker_run(radar_data_q, radar_worker_flag):
    # make sure this process keeps running,
    # otherwise the OS may put it to sleep for a short while to let other processes run.
    prevent_sleep()

    print("Radar worker running...")
    # Only one radar device now.
    if not openRadar():
        print("Failed to open radar device. Exiting radar worker.")
        return

    print("radar worker finish config, start collecting...")

    global com_port, temp0, frame_ind, temp_data
    header_str = b'\xa1\xa1'
    tail_str = b'\xb1\xb1'
    tailInd = 0

    frame_ct = 0
    cur_t = time.perf_counter()

    idx_tx = 0

    frame = np.zeros([N_Tx, N_channel, N_chirp, N_adc])


    while True:
        if radar_worker_flag.is_set():
            break
        
        n = com_port.inWaiting()
        if n:
            while True:
                if n:
                    tempr = com_port.read(n)
                    temp_data = temp_data + tempr
                    headInd = temp_data.find(header_str)
                    if headInd > 0:
                        temp_data = temp_data[headInd:]
                    tailInd = temp_data.find(tail_str)
                    if tailInd > 0:
                        break
            temp0 = temp_data[0:tailInd+len(tail_str)]
            temp_data = temp_data[tailInd:]
            N_byte = 2
            temp1 = temp0[N_byte:tailInd]
            N = len(temp1)
            num_data = int(N/N_byte)
            for i in range(num_data): # int(N/N_byte)
                temp2 = temp1[N_byte*i:N_byte*(i+1)]
                dec_data = struct.unpack('h',temp2)
                chan_ind = math.floor(i / N_adc/N_chirp)
                chirp_ind = math.floor((i-chan_ind*N_adc*N_chirp) / N_adc)
                sample_ind = i - chan_ind*N_adc*N_chirp - chirp_ind*N_adc
                fdatas[chan_ind, chirp_ind, sample_ind] = dec_data[0]
        if idx_tx == N_Tx - 1:
            frame[idx_tx] = fdatas
            idx_tx = 0
        else:
            frame[idx_tx] = fdatas
            idx_tx += 1
            continue
        frame_stamped = {"raw_frame": frame, "time_stamp": time.time()}
        radar_data_q.put(frame_stamped)
        print("Radar worker put a frame. Queue size: {}".format(radar_data_q.qsize()))

        frame_ct += 1
        if frame_ct % 200 == 0:
            print("radar worker fps = {}".format(200/ (time.perf_counter() - cur_t)))
            cur_t = time.perf_counter()

    closeRadar()
    radar_data_q.close()
    print("Radar worker stopped.")
    return

class ChirpConfig:
    def __init__(self, num_samples):
        self.num_samples = num_samples

class Config:
    def __init__(self, num_samples, num_chirps):
        self.chirp = ChirpConfig(num_samples)
        self.num_chirps = num_chirps

class Radar():
    def __init__(self, FPS = 5.0):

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

        # get maximum range
        self.max_range_m = 22.5
        self.range_resolution_m = 0.0375
        self.num_rx_antennas = N_channel
        self.num_beams = 41  # number of beams
        self.max_angle_degrees = 40  # maximum angle, angle ranges from -40 to +40 degrees
        self.config = Config(N_adc, N_chirp)

        self.radar_worker = mp.Process(target=radar_worker_run, args=(radar_data_q, radar_worker_flag))
        self.radar_worker.start()
        time.sleep(10) # wait for radar to start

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
        plot = LivePlot(self.max_angle_degrees, self.max_range_m, flag_3D=flag_3D)
        method = 'dbf'  # 'dbf' or 'music'

        while not plot.is_closed():
            frame = self.get_next_frame()
            if not flag_3D:
                # permute and concat data from Rx antennas
                frame_formatted = np.concatenate([np.mean(frame[1:2], axis=0), frame[0]], axis=0)
                # frame_formatted = frame[0]
                beam_range_energy = get_range_angle_map(frame_formatted, self.config, self.num_beams, self.max_angle_degrees,
                                                        method)
                # Find dominant angle of target
                _, idx = np.unravel_index(beam_range_energy.argmax(), beam_range_energy.shape)
                angle_degrees = np.linspace(-self.max_angle_degrees, self.max_angle_degrees, self.num_beams)[idx]

                # And plot...
                plot.draw(beam_range_energy, f"Range-Angle map using {method}, angle={angle_degrees:+02.0f} degrees")
            else:
                # right and down space map for each antenna
                ant_space_map = np.zeros((16,2))
                for ant_idx in range(4):
                    ant_space_map[ant_idx, 0] = ant_idx + 4
                    ant_space_map[ant_idx+4, 0] = ant_idx
                    ant_space_map[ant_idx+8, 0] = ant_idx
                    ant_space_map[ant_idx+8, 1] = 1
                    ant_space_map[ant_idx+12, 0] = ant_idx
                    ant_space_map[ant_idx+12, 1] = 2

                # Elevation * Azimuth * Range
                Ele_azi_range_energy = get_range_angle_map_3D(frame, ant_space_map, self.num_beams, self.max_angle_degrees,
                                                            method)
                Ele_azi_range = np.argmax(Ele_azi_range_energy, axis=2) * self.range_resolution_m
                Ele_azi_range[Ele_azi_range == 0] = self.max_range_m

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
        time.sleep(0.05)  # wait a bit to let the radar worker thread to put data into the queue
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

    radar.live_range_angle_plot(flag_3D=True)
    # radar.live_range_and_phase_plots()

    # radar.live_range_and_phase_plots()
    del radar
