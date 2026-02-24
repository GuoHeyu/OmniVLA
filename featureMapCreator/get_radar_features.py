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

def get_range_angle_map_3D(frame_, ant_space_map=None, num_beams=41, max_angle_degrees=60,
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

def load_frame_and_calculate_2D_feature_map(frame_path, num_angle_bins=61, range_bins=np.arange(0, 30, 1)):
    frame = np.load(frame_path)
    data3d = frame.reshape((4, 4, 64))
    # apply a hanning window to the ADC data
    data3d = data3d * np.hanning(64)[np.newaxis, np.newaxis, :]
    fft64 = np.fft.fft(data3d, axis=-1, n=64 * 4)
    range_fft = fft64[:, :, :64]

    beam_range_energy = get_range_angle_map_3D(range_fft,None,num_angle_bins,60,'dbf')
    beam_range_energy = np.sum(beam_range_energy[:, :, range_bins], axis=-1)
    return beam_range_energy

if __name__ == "__main__":
    # Example usage:
    frame_path = "/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/blueberry_drink/observation.images.radar/episode_000000/frame_000058.npy"  # Replace with your actual frame path
    feature_map = load_frame_and_calculate_2D_feature_map(frame_path)
    print("Feature map shape:", feature_map.shape)
    plt.figure(figsize=(8, 6))
    plt.imshow(feature_map, cmap='hot', interpolation='nearest', extent=[-60, 60, -60, 60])
    plt.colorbar()
    plt.title('2D Feature Map')
    plt.savefig('/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/feature_map.png')