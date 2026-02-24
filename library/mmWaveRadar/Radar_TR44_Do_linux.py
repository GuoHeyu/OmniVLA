import pprint
import numpy as np
import time
import multiprocessing as mp
import ctypes
import argparse
import signal as signal_module

from mmWaveRadar.get_radar_profiles import *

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
def openRadar(serialPort='/dev/ttyUSB2'):
    global com_port, temp0
    print("Directly using serial port:", serialPort)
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
    try:
        if 'com_port' in globals() and com_port.is_open:
            com_port.write(cmd_stop.encode('utf-8'))
            print("Sent stop command to radar")
            time.sleep(0.5)  # Give radar time to process stop command
            com_port.close()
            print("Serial port closed")
    except Exception as e:
        print(f"Error closing radar: {e}")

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
def radar_worker_run(radar_data_q, radar_worker_flag, serialPort):
    # make sure this process keeps running,
    # otherwise the OS may put it to sleep for a short while to let other processes run.
    prevent_sleep()

    print("Radar worker running...")
    # Only one radar device now.
    if not openRadar(serialPort=serialPort):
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
        # print("Radar worker put a frame. Queue size: {}".format(radar_data_q.qsize()))

        frame_ct += 1
        if frame_ct % 100 == 0:
            print("radar worker fps = {}".format(100 / (time.perf_counter() - cur_t)))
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
    def __init__(self, FPS = 5.0, serialPort='/dev/ttyUSB2'):

        # ...existing code...

        # get maximum range
        self.max_range_m = 22.5
        self.range_resolution_m = 0.0375
        self.num_rx_antennas = N_channel
        self.num_beams = 41  # number of beams
        self.max_angle_degrees = 40  # maximum angle, angle ranges from -40 to +40 degrees
        self.config = Config(N_adc, N_chirp)

        self.radar_worker = mp.Process(target=radar_worker_run, args=(radar_data_q, radar_worker_flag, serialPort))
        self.radar_worker.start()
        time.sleep(20) # wait for radar to start

    def __del__(self):
        self.stop_radar()

    def stop_radar(self):
        """Gracefully stop the radar and clean up resources"""
        global radar_worker_flag
        print("Stopping Radar worker...")
        radar_worker_flag.set()
        
        # Give worker process a moment to call closeRadar() and clean up
        time.sleep(1.0)
        
        self.radar_worker.join(timeout=2.0)
        if self.radar_worker.is_alive():
            print("Radar worker is still running, killing it...")
            self.radar_worker.terminate()
            self.radar_worker.join()
        
        # Ensure closeRadar is called even if worker didn't exit cleanly
        try:
            closeRadar()
            print("Gracefully exit: closeRadar")
        except:
            print("closeRadar Failed.")
            pass  # May fail if already closed or com_port not available

            
        print("Radar object stopped.")
    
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
        time.sleep(0.10)  # wait a bit to let the radar worker thread to put data into the queue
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
    parser = argparse.ArgumentParser(description="Radar TR44 Do Linux")
    parser.add_argument('--serial_port', type=str, default='/dev/ttyUSB2', help='Serial port for radar (e.g., /dev/ttyUSB1)')
    args = parser.parse_args()

    # Set the serial port globally before Radar is used
    serialPort = args.serial_port

    radar = None

    def signal_handler(sig, frame):
        """Handle Ctrl+C gracefully"""
        print("\nCtrl+C detected! Gracefully shutting down radar...")
        if radar is not None:
            radar.stop_radar()
        sys.exit(0)

    # Register signal handler for Ctrl+C
    signal_module.signal(signal_module.SIGINT, signal_handler)

    try:
        radar = Radar(serialPort=serialPort)
        # radar.live_range_angle_plot(flag_3D=True)
        # radar.live_range_and_phase_plots()
    except KeyboardInterrupt:
        print("\nKeyboardInterrupt caught in main")
        if radar is not None:
            radar.stop_radar()
    except Exception as e:
        print(f"Error in main: {e}")
        if radar is not None:
            radar.stop_radar()
    finally:
        if radar is not None:
            radar.stop_radar()
