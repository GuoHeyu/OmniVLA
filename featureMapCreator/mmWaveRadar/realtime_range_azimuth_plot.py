import serial
import time
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from mmWaveRadar.helpers.DigitalBeamForming import *
from mmWaveRadar.helpers.DopplerAlgo import *
from mmWaveRadar.helpers.DistanceAlgo import *
from mmWaveRadar.helpers.dsp import *
from mmWaveRadar.test_serial_ports import test_serial_ports
from scipy.signal import hilbert

def get_range_angle_map_3D(frame_, ant_space_map=None, num_beams=41, max_angle_degrees=90,
                        method='dbf'):
    """
    Frame: (n_tx, n_rx, n_adc)
    """
    if ant_space_map is None:
        # right and down space map for each antenna
        ant_space_map = np.zeros((16, 2))
        for ant_idx in range(4):
            ant_space_map[ant_idx, 0] = (4-ant_idx)
            ant_space_map[ant_idx+4, 0] = (4-ant_idx)+4
            ant_space_map[ant_idx+8, 0] = (4-ant_idx)+4
            ant_space_map[ant_idx+4, 1] = 2
            ant_space_map[ant_idx+8, 1] = 1
            ant_space_map[ant_idx+12, 0] = (4-ant_idx)+4
            ant_space_map[ant_idx+12, 1] = 0
    
    # plt.scatter(ant_space_map[:, 0], ant_space_map[:, 1], marker='o')
    # for ant_idx in range(ant_space_map.shape[0]):
    #     plt.text(ant_space_map[ant_idx, 0], ant_space_map[ant_idx, 1], str(ant_idx), fontsize=9, ha='right', va='bottom')
    # plt.xlabel('Right Space (m)')
    # plt.ylabel('Down Space (m)')
    # plt.title('Antenna Space Map')
    # plt.grid()
    # plt.axis('equal')
    # plt.show()
    # exit(0)

    # output: Elevation * Azimuth * Range
    # frame: n_tx * n_rx * n_chirp * n_adc

    if len(frame_.shape) != 4:
        frame_ = frame_.reshape(frame_.shape[0], frame_.shape[1], 1, frame_.shape[2])

    frame = frame_.reshape(frame_.shape[0] * frame_.shape[1], frame_.shape[2], frame_.shape[3])

    if frame.dtype != np.complex128:
        frame_iq = hilbert(frame)
    else:
        frame_iq = frame

    # n_chirp * (n_tx * n_rx) * n_adc
    radar_cube = np.transpose(frame_iq, (1, 0, 2))
    n_range_bins = radar_cube.shape[2]
    n_trx = radar_cube.shape[1]

    angle_range = max_angle_degrees
    angle_res = 2 * angle_range / (num_beams - 1)
    n_angle_bins = num_beams

    # range_cube = np.zeros_like(radar_cube)
    # with objmode(range_cube='complex128[:,:,:]'):
    #     range_cube = np.fft.fft(radar_cube, axis=2)

    # n_adc * (n_tx * n_rx) * n_chirp
    range_cube = np.transpose(radar_cube, (2, 1, 0))
    range_cube = np.asarray(range_cube, dtype="complex128")

    range_cube_ = np.zeros((range_cube.shape[0], 
                            range_cube.shape[1], 
                            range_cube.shape[2]), 
                        dtype="complex128")
    
    # n_ele * n_azi * n_ant
    steering_vec = gen_steering_vec_3D(angle_range, angle_res, ant_space_map, n_trx)
    
    # n_ele * n_azi * n_range
    range_azimuth = np.zeros((n_angle_bins, n_angle_bins, n_range_bins), dtype="complex128")
    for r_idx in range(n_range_bins):
        range_cube_[r_idx] = range_cube[r_idx]
        steering_vec_ = steering_vec
        if method == 'music':
            range_azimuth[:,:,r_idx]    = aoa_music_3D(range_cube_[r_idx],
                                                steering_vec_)
        elif method == 'esprit':
            range_azimuth[:,:,r_idx]    = aoa_esprit(range_cube_[r_idx],
                                                    steering_vec_)
        elif method == 'dbf':
            range_azimuth[:,:,r_idx]    = aoa_bartlett_3D(range_cube_[r_idx],
                                                steering_vec_)
        else:
            raise ValueError('Unknown method')

    beam_range_energy = np.abs(range_azimuth)
        
    # # Maximum energy in Range-Angle map
    # max_energy = np.max(beam_range_energy)

    # Rescale map to better capture the peak The rescaling is done in a
    # way such that the maximum always has the same value, independent
    # on the original input peak. A proper peak search can greatly
    # improve this algorithm.
    # scale = 150
    # beam_range_energy = scale * (beam_range_energy / max_energy - 1)

    # beam_range_energy = 20 * np.log10(beam_range_energy / max_energy)

    return beam_range_energy  


def beamform_fft(snapshot, num_angle_bins=181):
    # Beamforming via FFT
    # snapshot: [num_antennas, num_range_bins]
    # FFT along antenna axis to get spatial spectrum
    bf_output = np.fft.fftshift(
        np.fft.fft(snapshot, n=num_angle_bins, axis=0),
        axes=0
    )
    return np.abs(bf_output)  # shape: [num_angle_bins, num_range_bins]


def minimal_radar_reader(serial_port, update_interval=10, num_angle_bins=91, history=1, log_scale=False):
    HEADER = b'\xA1\xA1'
    TAIL = b'\xB1\xB1'
    FRAME_SIZE = 1024            # samples per frame: 4 TX * 4 RX * 32 ADC
    BYTES_PER_SAMPLE = 2
    PAYLOAD_BYTES = FRAME_SIZE * BYTES_PER_SAMPLE

    N_TX = 4
    N_RX = 4
    N_ADC = 64

    # Set up serial
    ser = serial.Serial(serial_port, baudrate=3_000_000, timeout=1)
    buffer = b''

    # Prepare real-time dual polar plots
    plt.ion()
    fig, (ax_az, ax_el) = plt.subplots(1, 2, figsize=(14, 6), subplot_kw=dict(projection='polar'))

    # Azimuth plot (left) - horizontal scan (-90° to +90°)
    ax_az.set_thetamin(-90)
    ax_az.set_thetamax(90)
    ax_az.set_theta_zero_location('N')  # 0° at top
    ax_az.set_theta_direction(-1)       # angles increase clockwise
    ax_az.set_xticks(np.deg2rad(np.linspace(-90, 90, 7)))
    ax_az.set_xticklabels([f"{int(a)}°" for a in np.linspace(-90, 90, 7)])
    ax_az.set_ylim(0, N_ADC * 4)
    ax_az.set_title('Azimuth Range')

    # Elevation plot (right) - vertical scan (-90° to +90°)
    ax_el.set_thetamin(-90)
    ax_el.set_thetamax(90)
    ax_el.set_theta_zero_location('N')  # 0° at top
    ax_el.set_theta_direction(-1)       # angles increase clockwise
    ax_el.set_xticks(np.deg2rad(np.linspace(-90, 90, 7)))
    ax_el.set_xticklabels([f"{int(a)}°" for a in np.linspace(-90, 90, 7)])
    ax_el.set_ylim(0, N_ADC * 4)
    ax_el.set_title('Elevation Range')

    # Precompute angle and range grids for both plots
    theta = np.deg2rad(np.linspace(-90, 90, num_angle_bins))
    r = np.arange(0, N_ADC * 4, 4)

    Theta, Rho = np.meshgrid(theta, r, indexing='ij')

    # Buffers for recent min/max (separate for azimuth and elevation)
    recent_az_mins = deque(maxlen=history)
    recent_az_maxs = deque(maxlen=history)
    recent_el_mins = deque(maxlen=history)
    recent_el_maxs = deque(maxlen=history)

    # Initial blank plots
    init_map = np.zeros((num_angle_bins, N_ADC))

    mesh_az = ax_az.pcolormesh(Theta, Rho, init_map, shading='auto', cmap='jet')
    mesh_el = ax_el.pcolormesh(Theta, Rho, init_map, shading='auto', cmap='jet')
    
    fig.suptitle('Initializing...', fontsize=16)
    fig.tight_layout()
    plt.show()

    # Start radar
    ser.write(b'scan start\n')
    frame_count = 0
    start_time = time.time()

    print("Reading frames and updating dual azimuth/elevation fan-scan plots...")
    try:
        while True:
            # Read incoming bytes
            if ser.in_waiting:
                buffer += ser.read(ser.in_waiting)

            # Frame extraction
            hidx = buffer.find(HEADER)
            tidx = buffer.find(TAIL, hidx + 2)
            if hidx != -1 and tidx != -1 and tidx > hidx:
                payload = buffer[hidx+2:tidx]
                buffer = buffer[tidx+2:]

                if len(payload) != PAYLOAD_BYTES:
                    continue

                frame = np.frombuffer(payload, dtype=np.int16)
                frame_count += 1

                if frame_count % update_interval == 0:
                    # reshape and FFT
                    data3d = frame.reshape((N_TX, N_RX, N_ADC))
                    fft64 = np.fft.fft(data3d, axis=-1, n=N_ADC * 4)
                    range_fft = fft64[:, :, 0:N_ADC]

                    beam_range_energy = get_range_angle_map_3D(range_fft, None, num_angle_bins, 90, 'dbf')
                    print(f'beam_range_energy shape: {beam_range_energy.shape}')

                    # flat = range_fft.reshape((N_TX*N_RX, N_ADC))
                    # snapshot = flat[LINEAR_CH, :]

                    # Extract azimuth and elevation range data
                    az_range = np.max(beam_range_energy, axis=0)  # max across elevation angles
                    el_range = np.max(beam_range_energy, axis=1)  # max across azimuth angles
                    if log_scale:
                        az_range = 20 * np.log10(az_range + 1e-6)
                        el_range = 20 * np.log10(el_range + 1e-6)
                        color_map = 'twilight'
                    else:
                        color_map = 'magma'
                    
                    # Update min/max history for azimuth
                    current_az_min = az_range.min()
                    current_az_max = az_range.max()
                    # current_az_min = 0
                    # current_az_max = 10
                    recent_az_mins.append(current_az_min)
                    recent_az_maxs.append(current_az_max)
                    az_vmin = min(recent_az_mins)
                    az_vmax = max(recent_az_maxs)

                    
                    # Update min/max history for elevation
                    current_el_min = el_range.min()
                    current_el_max = el_range.max()
                    # current_el_min = 0
                    # current_el_max = 10

                    recent_el_mins.append(current_el_min)
                    recent_el_maxs.append(current_el_max)
                    el_vmin = min(recent_el_mins)
                    el_vmax = max(recent_el_maxs)

                    # Update azimuth polar plot (left)
                    ax_az.clear()
                    ax_az.set_thetamin(-90)
                    ax_az.set_thetamax(90)
                    ax_az.set_theta_zero_location('N')
                    ax_az.set_theta_direction(-1)
                    ax_az.set_xticks(np.deg2rad(np.linspace(-90, 90, 7)))
                    ax_az.set_xticklabels([f"{int(a)}°" for a in np.linspace(-90, 90, 7)])
                    ax_az.set_ylim(0, N_ADC * 4)
                    ax_az.set_xlabel('Range (cm)')
                    mesh_az = ax_az.pcolormesh(Theta, Rho, az_range, shading='auto', cmap=color_map, vmin=az_vmin, vmax=az_vmax)
                    ax_az.set_title(f'Azimuth Range')
                    
                    # Update elevation polar plot (right)
                    ax_el.clear()
                    ax_el.set_thetamin(-90)
                    ax_el.set_thetamax(90)
                    ax_el.set_theta_zero_location('N')
                    ax_el.set_theta_direction(-1)
                    ax_el.set_xticks(np.deg2rad(np.linspace(-90, 90, 7)))
                    ax_el.set_xticklabels([f"{int(a)}°" for a in np.linspace(-90, 90, 7)])
                    ax_el.set_ylim(0, N_ADC * 4)
                    ax_el.set_xlabel('Range (cm)')
                    mesh_el = ax_el.pcolormesh(Theta, Rho, el_range, shading='auto', cmap=color_map, vmin=el_vmin, vmax=el_vmax)
                    ax_el.set_title(f'Elevation Range')
                    
                    # Update main title and refresh display
                    fig.suptitle(f'mmWave Radar - Frame {frame_count}', fontsize=16)
                    fig.canvas.draw_idle()
                    plt.pause(0.001)

    except KeyboardInterrupt:
        pass

    finally:
        ser.write(b'scan stop\n')
        ser.close()
        elapsed = time.time() - start_time
        print(f"Stopped after {frame_count} frames in {elapsed:.1f}s")


if __name__ == '__main__':
    # get_range_angle_map_3D(np.random.rand(4, 4, 32, 64))  # Example usage
    minimal_radar_reader(test_serial_ports())  # change to your port
