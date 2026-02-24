import serial
import time
import numpy as np
import matplotlib.pyplot as plt
from mmWaveRadar.helpers.DigitalBeamForming import *
from mmWaveRadar.helpers.DopplerAlgo import *
from mmWaveRadar.helpers.DistanceAlgo import *
from mmWaveRadar.helpers.dsp import *
from scipy.signal import hilbert
import cv2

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
    # frame: (n_tx * n_rx) * n_chirp * n_adc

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


def get_2D_feature_map(frame, num_angle_bins=91, max_angle_degrees=90, method='dbf', 
                       range_bins=None, log_scale=False, auto_scale=True, v_min=None, v_max=None):
    """
    Convert 3D range-angle map to 2D feature map.
    
    Args:
        frame: (n_tx, n_rx, n_adc) radar data
        num_angle_bins: number of angle bins for azimuth and elevation
        max_angle_degrees: maximum angle in degrees for azimuth and elevation
        method: 'dbf', 'music', or 'esprit'
        range_bins: list of range bins to select (default is None, which selects all)
    Returns:
        2D feature map with shape (num_angle_bins, num_angle_bins)
    """
    if range_bins is None:
        range_bins = [0, 1, 2]  # Default to first three range bins

    (N_TX, N_RX, N_ADC) = frame.shape
    if N_TX != 4 or N_RX != 4 or N_ADC != 64:
        raise ValueError(f"Expected frame shape (4, 4, 64), got {frame.shape}")
    
    frame = frame * np.hanning(N_ADC)[np.newaxis, np.newaxis, :]
    fft64 = np.fft.fft(frame, axis=-1, n=N_ADC * 4)
    range_fft = fft64[:, :, :N_ADC]

    beam_range_energy = get_range_angle_map_3D(range_fft, None, num_angle_bins, 90, 'dbf')
    if log_scale:
        beam_range_energy = 10 * np.log10(beam_range_energy + 1e-6)

    # Update heatmaps
    beam_range_energy = np.sum(beam_range_energy[:, :, range_bins], axis=-1)

    # Scale to 0-255 for visualization
    if auto_scale:
        min_val = np.min(beam_range_energy)
        max_val = np.max(beam_range_energy)
    else:
        min_val = v_min if v_min is not None else np.min(beam_range_energy)
        max_val = v_max if v_max is not None else np.max(beam_range_energy)

    if max_val > min_val:
        # Normalize to 0-1
        scaled_map = (beam_range_energy - min_val) / (max_val - min_val)
    else:
        scaled_map = np.zeros_like(beam_range_energy)

    # Convert to 8-bit grayscale
    feature_map_gray = (scaled_map * 255).astype(np.uint8)

    # Apply colormap
    feature_map_color = cv2.applyColorMap(feature_map_gray, cv2.COLORMAP_JET)

    return feature_map_color


def minimal_radar_reader(serial_port, update_interval=4, num_angle_bins=91, log_scale=True):
    HEADER = b'\xA1\xA1'
    TAIL = b'\xB1\xB1'
    FRAME_SIZE = 1024
    BYTES_PER_SAMPLE = 2
    PAYLOAD_BYTES = FRAME_SIZE * BYTES_PER_SAMPLE
    N_TX, N_RX, N_ADC = 4, 4, 64

    ser = serial.Serial(serial_port, baudrate=3_000_000, timeout=1)

    # Prepare real-time 2D heatmaps for three range bins
    plt.ion()
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    # Precompute angle axes in degrees
    az_angles = np.linspace(-90, 90, num_angle_bins)
    el_angles = np.linspace(-90, 90, num_angle_bins)

    # Initialize images
    im_handles = []
    im = ax.imshow(np.zeros((num_angle_bins, num_angle_bins)),
                    extent=[-90, 90, -90, 90],
                    origin='lower',
                    aspect='auto',
                    cmap='jet')
    ax.set_xlabel('Azimuth Angle (°)')
    ax.set_ylabel('Elevation Angle (°)')
    im_handles.append(im)

    fig.suptitle('Initializing...', fontsize=16)
    fig.tight_layout()
    plt.show()

    ser.write(b'scan start\n')
    buffer = b''
    frame_count = 0
    start_time = time.time()

    print("Reading frames and updating 2D heatmaps...")
    try:
        while True:
            if ser.in_waiting:
                buffer += ser.read(ser.in_waiting)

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
                    data3d = frame.reshape((N_TX, N_RX, N_ADC))
                    # apply a hanning window to the ADC data
                    data3d = data3d * np.hanning(N_ADC)[np.newaxis, np.newaxis, :]
                    fft64 = np.fft.fft(data3d, axis=-1, n=N_ADC * 4)
                    range_fft = fft64[:, :, :N_ADC]

                    beam_range_energy = get_range_angle_map_3D(range_fft,None,num_angle_bins,90,'dbf')
                    if log_scale:
                        beam_range_energy = 10 * np.log10(beam_range_energy + 1e-6)

                    # Select three representative range bins: near, mid, far
                    total_bins = beam_range_energy.shape[2]
                    selected_bins = [0]

                    # Update heatmaps
                    beam_range_energy = np.sum(beam_range_energy[:, :, 5:10], axis=-1)
                    vmin = beam_range_energy.min()
                    vmax = beam_range_energy.max()
                    for im, r_bin, ax in zip(im_handles, selected_bins, [ax]):
                        im.set_data(beam_range_energy)
                        im.set_clim(200, 280)
                        ax.set_title(f'Range Bin {r_bin}')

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
    minimal_radar_reader('COM8')  # change to your port
