import serial
import time
import numpy as np
import matplotlib.pyplot as plt
try:
    from mmWaveRadar.helpers.DigitalBeamForming import *
    from mmWaveRadar.helpers.DopplerAlgo import *
    from mmWaveRadar.helpers.DistanceAlgo import *
    from mmWaveRadar.helpers.dsp import *
except ImportError:
    from library.mmWaveRadar.helpers.DigitalBeamForming import *
    from library.mmWaveRadar.helpers.DopplerAlgo import *
    from library.mmWaveRadar.helpers.DistanceAlgo import *
    from library.mmWaveRadar.helpers.dsp import *
from scipy.signal import hilbert
import cv2
from collections.abc import Iterable

def az_el_beammap(range_fft,
                  coords_xy,
                  fc_hz,
                  bin_sel,
                  az_grid_deg=np.arange(-30, 31, 1),   # 2° steps
                  el_grid_deg=np.arange(-30, 31, 1)):  # change to suit your FoV
    """
    Beam‑form a sparse 2‑D array.

    Parameters
    ----------
    range_fft   : ndarray, shape (N_CH, N_BIN), complex
        Range‑FFT result for one frame.
    coords_xy   : ndarray, shape (N_CH, 2), float (metres)
        Antenna X‑ and Y‑coordinates in the same units.
    fc_hz       : float
        Radar centre frequency in Hz.
    bin_sel     : int, slice or 1‑D index array
        Which range bin(s) to use.  If multiple bins are given they are averaged.
    az_grid_deg : 1‑D arraylike
        Azimuth grid (deg) – horizontal scan.
    el_grid_deg : 1‑D arraylike
        Elevation grid (deg) – vertical scan.

    Returns
    -------
    P           : ndarray, shape (len(el_grid_deg), len(az_grid_deg))
        Beam‑power for each (el, az) cell.
    az_grid_deg : 1‑D np.ndarray (returned for convenience)
    el_grid_deg : 1‑D np.ndarray
    """
    c   = 299_792_458.0
    lam = c / fc_hz
    k   = 2*np.pi / lam

    # ---- 1) snapshot for the desired range bin(s) ---------------------------
    snap = range_fft[:, bin_sel]
    if snap.ndim == 2:                      # user asked for several bins
        snap = snap.mean(axis=1)            # coherent integration
    # shape (N_CH,)

    # ---- 2) build angle grids ----------------------------------------------
    AZ, EL = np.deg2rad(np.meshgrid(az_grid_deg, el_grid_deg,
                                    indexing='xy'))  # AZ: (Nel, Naz)

    # ---- 3) steering matrix for *sparse* array ------------------------------
    X, Y = coords_xy.T                      # both (N_CH,)
    phase = k * (X[:, None, None] * np.cos(EL) * np.sin(AZ) +
                 Y[:, None, None] * np.sin(EL))
    A = np.exp(-1j * phase)                 # (N_CH, Nel, Naz)

    # ---- 4) classical (Bartlett) power --------------------------------------
    # tensordot → (Nel, Naz).  Equivalent to Σ_i conj(A_i)·snap_i
    P = np.abs(np.tensordot(np.conj(A), snap, axes=([0], [0])))**2
    return P, az_grid_deg, el_grid_deg

def range_azimuth_map(range_fft,
                      coords_xy,
                      fc_hz,
                      bin_sel,
                      az_grid_deg=np.arange(-60, 61, 2),
                      el_grid_deg=np.arange(-30, 31, 2)):
    c   = 299_792_458.0
    lam = c / fc_hz
    k   = 2*np.pi / lam

    # ---- 1) snapshot for the desired range bin(s) ---------------------------
    snap = range_fft[:, bin_sel]
    # shape (N_CH,N_BIN)

    # ---- 2) build angle grids ----------------------------------------------
    AZ, EL = np.deg2rad(np.meshgrid(az_grid_deg, el_grid_deg,
                                    indexing='xy'))  # AZ: (Nel, Naz)

    # ---- 3) steering matrix for *sparse* array ------------------------------
    X, Y = coords_xy.T                      # both (N_CH,)
    phase = k * (X[:, None, None] * np.cos(EL) * np.sin(AZ) +
                 Y[:, None, None] * np.sin(EL))
    A = np.exp(-1j * phase)                 # (N_CH, Nel, Naz)

    # ---- 4) classical (Bartlett) power --------------------------------------
    # tensordot → (Nel, Naz).  Equivalent to Σ_i conj(A_i)·snap_i
    range_azimuth = np.zeros((len(el_grid_deg), len(az_grid_deg), snap.shape[1]), dtype=np.float32) # el * az * range
    for i in range(snap.shape[1]):
        snap_i = snap[:, i]
        P_i = np.abs(np.tensordot(np.conj(A), snap_i, axes=([0], [0])))**2
        range_azimuth[:, :, i] = P_i
    return np.mean(range_azimuth, axis=0) # Average over elevation bins


def get_ant_space_map():
    """
    Get the antenna space map for the given frequency.
    The space map is defined as the right and down space for each antenna.
    """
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
    
    ant_space_map -= 4.5
    ant_space_map *= 2.5e-3  # Convert to meters
    # plt.scatter(ant_space_map[:, 0], ant_space_map[:, 1], marker='o')
    
    # for ant_idx in range(ant_space_map.shape[0]):
    #     plt.text(ant_space_map[ant_idx, 0], ant_space_map[ant_idx, 1], str(ant_idx), fontsize=9, ha='right', va='bottom')
    # plt.xlabel('Right Space (m)')
    # plt.ylabel('Down Space (m)')
    # plt.title('Antenna Space Map')
    # plt.grid()
    # plt.axis('equal')
    # plt.savefig('/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/antenna_space_map.png')
    # print("Antenna space map saved to /home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/antenna_space_map.png")
    # exit(0)

    return ant_space_map

def get_ant_space_map_tr24():
    """
    Get the antenna space map for the given frequency.
    The space map is defined as the right and down space for each antenna.
    """
    # right and down space map for each antenna
    ant_space_map = np.array(
        [[1,1],
            [1,2],
            [1,0],
            [0,2],
            [2,2],
            [2,3],
            [2,1],
            [1,3]], dtype=np.float32
    )
    
    # ant_space_map -= 2.5
    # ant_space_map *= 2.5e-3  # Convert to meters
    return ant_space_map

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


def plot_range_fft_results(frame_path, save_name='range_fft_results.png', need_fft=True):
    if isinstance(frame_path, str):
        frame = np.load(frame_path)
    else:
        frame = frame_path
    data3d = frame.reshape((4, 4, 64))
    if need_fft:
        data3d = data3d - np.mean(data3d, axis=-1, keepdims=True)  # Remove DC offset
        # apply a hanning window to the ADC data
        data3d = data3d * np.hanning(64)[np.newaxis, np.newaxis, :]
        fft64 = np.fft.fft(data3d, axis=-1, n=64 * 4)
        range_fft = fft64[:, :, :64]
    else:
        range_fft = data3d
    # given a (4, 4, 64) range_fft, plot the results
    n_tx, n_rx, n_adc = range_fft.shape
    plt.figure(figsize=(12, 8))
    for tx in range(n_tx):
        for rx in range(n_rx):
            plt.subplot(n_tx, n_rx, tx * n_rx + rx + 1)
            plt.plot(np.abs(range_fft[tx, rx, :]), label=f'TX{tx+1} RX{rx+1}')
            print(np.argmax(np.abs(range_fft[tx, rx, :])))
            plt.title(f'TX{tx+1} RX{rx+1}')
            plt.xlabel('Range Bin')
            plt.ylabel('Magnitude')
            plt.grid()
            plt.legend()
    plt.tight_layout()
    plt.savefig(save_name)
    plt.show()


def calculate_2D_feature_map_withRef(frame, range_bins=np.arange(0, 30, 1), return_fft=False, subtract_ref=False, ref_fft=None):
    data3d = frame.reshape((-1, 4, 4, 64))
    data3d = data3d - np.mean(data3d, axis=-1, keepdims=True)  # Remove DC offset
    # apply a hanning window to the ADC data
    data3d = data3d * np.hanning(64)[np.newaxis, np.newaxis, np.newaxis, :]
    fft64 = np.fft.fft(data3d, axis=-1, n=64 * 4)
    range_fft = fft64[..., :64]
    range_fft = range_fft.reshape((-1, 4, 4, 64))
    range_fft = np.mean(range_fft, axis=0)  # Average over TX and RX

    if return_fft:
        return range_fft
    if subtract_ref:
        if ref_fft is None:
            raise ValueError("ref_fft must be provided when subtract_ref is True")
        range_fft = range_fft - ref_fft

    ant_space_map = get_ant_space_map()
    P, az, el = az_el_beammap(range_fft.reshape(16, 64), ant_space_map, fc_hz=60e9, bin_sel=range_bins)
    return P

def calculate_range_fft(frame):
    data3d = frame.reshape((4, 4, 64))
    data3d = data3d - np.mean(data3d, axis=-1, keepdims=True)  # Remove DC offset
    # apply a hanning window to the ADC data
    data3d = data3d * np.hanning(64)[np.newaxis, np.newaxis, :]
    fft64 = np.fft.fft(data3d, axis=-1, n=64 * 4)
    range_fft = fft64[:, :, :64]
    return range_fft

def get_2D_feature_map(range_fft, range_bins=np.arange(20, 22, 1), range_azimuth=False):
    ant_space_map = get_ant_space_map()
    if not range_azimuth:
        P, az, el = az_el_beammap(range_fft.reshape(16, 64), ant_space_map, fc_hz=60e9, bin_sel=range_bins)
    else:
        P = range_azimuth_map(range_fft.reshape(16, 64), ant_space_map, fc_hz=60e9, bin_sel=range_bins)
    return np.flip(P, 0)

def calculate_range_fft_tr24(frame):
    data3d = frame.reshape((2, 4, 64))
    data3d = data3d - np.mean(data3d, axis=-1, keepdims=True)  # Remove DC offset
    # apply a hanning window to the ADC data
    data3d = data3d * np.hanning(64)[np.newaxis, np.newaxis, :]
    fft64 = np.fft.fft(data3d, axis=-1, n=64 * 4)
    range_fft = fft64[:, :, :64]
    return range_fft

def get_2D_feature_map_tr24(range_fft, range_bins=np.arange(20, 22, 1), range_azimuth=False):
    ant_space_map = get_ant_space_map_tr24()
    if not range_azimuth:
        P, az, el = az_el_beammap(range_fft.reshape(8, 64), ant_space_map, fc_hz=60.5e9, bin_sel=range_bins)
    else:
        P = range_azimuth_map(range_fft.reshape(8, 64), ant_space_map, fc_hz=60.5e9, bin_sel=range_bins)
    return P


def minimal_radar_reader(update_interval=4, num_angle_bins=61, log_scale=True):
    print("Starting minimal radar reader...")
    HEADER = b'\xA1\xA1'
    TAIL = b'\xB1\xB1'
    FRAME_SIZE = 1024
    BYTES_PER_SAMPLE = 2
    PAYLOAD_BYTES = FRAME_SIZE * BYTES_PER_SAMPLE
    N_TX, N_RX, N_ADC = 4, 4, 64

    # Prepare real-time 2D heatmaps for three range bins
    plt.ion()
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    # Precompute angle axes in degrees
    az_angles = np.linspace(-60, 60, num_angle_bins)
    el_angles = np.linspace(-60, 60, num_angle_bins)

    # Initialize images
    im_handles = []
    im = ax.imshow(np.zeros((num_angle_bins, num_angle_bins)),
                    extent=[-60, 60, -60, 60],
                    origin='lower',
                    aspect='auto',
                    cmap='jet')
    ax.set_xlabel('Azimuth Angle (°)')
    ax.set_ylabel('Elevation Angle (°)')
    im_handles.append(im)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Reflection Strength (dB)', rotation=270, labelpad=15)

    fig.suptitle('Initializing...', fontsize=16)
    fig.tight_layout()
    plt.show()

    buffer = b''
    frame_count = 0
    start_time = time.time()

    print("Reading frames and updating 2D heatmaps...")
    range_bins = np.arange(15, 25, 1)
    ref_range_fft = [calculate_2D_feature_map_withRef(np.load(f'../sensor_data/empty_desk_3/observation.images.radar/episode_000000/frame_{i:06d}.npy'), range_bins=range_bins, return_fft=True) 
                        for i in range(10, 150)]
    ref = np.mean(ref_range_fft, axis=0)
    np.save('./mmWaveRadar/ref_range_fft.npy', ref)
    global_vmax = 0
    global_vmin = 0
    print(f"Reference range FFT shape: {ref.shape}")
    try:
        while True:
            frame_count += 1
            # reshape and FFT
            if ref is not None:
                beam_range_energy = calculate_2D_feature_map_withRef(np.load(f'../sensor_data/two_box_top_left_3/observation.images.radar/episode_000000/frame_{frame_count:06d}.npy'), 
                                    range_bins=range_bins, subtract_ref=False, ref_fft=ref) # to true
                        
            if log_scale:
                beam_range_energy = 10 * np.log10(beam_range_energy + 1e-6)
                color_map = 'twilight'
            else:
                color_map = 'magma'
            vmin = beam_range_energy.min()
            vmax = beam_range_energy.max()
            if global_vmax < vmax:
                global_vmax = vmax
            if global_vmin > vmin:
                global_vmin = vmin
            print(f"Frame {frame_count}: vmin={vmin}, vmax={vmax}")
            for im, r_bin, ax in zip(im_handles, [0], [ax]):
                im.set_data(beam_range_energy)
                # im.set_cmap(color_map)
                # im.set_clim(10e3, 200385454)
                # im.set_clim(40, 108)
                im.set_clim(vmin, vmax)
                ax.set_title(f'Range Bin 0 to 20')
                # set colormap
                

            fig.suptitle(f'mmWave Radar - Frame {frame_count}', fontsize=16)
            fig.canvas.draw_idle()
            plt.pause(0.5)

    except KeyboardInterrupt:
        pass

    finally:
        elapsed = time.time() - start_time
        print(f"Stopped after {frame_count} frames in {elapsed:.1f}s")
        print(global_vmin, global_vmax)


if __name__ == '__main__':
    # # # minimal_radar_reader()
    # plot_range_fft_results('/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/two_box_top_left_3/images/observation.images.radar/episode_000000/frame_000100.npy', save_name='range_fft_results.png')

    # plot_range_fft_results('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library/mmWaveRadar/ref_range_fft.npy', save_name='range_fft_results.png', need_fft=False)

    frames = np.load('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library/mmWaveRadar/full_ref_range_fft.npy')
    print(frames.shape)
    frame_idx, n_tx, n_rx, n_adc = frames.shape
    plt.figure(figsize=(12, 8))
    for tx in range(n_tx):
        for rx in range(n_rx):
            plt.subplot(n_tx, n_rx, tx * n_rx + rx + 1)
            plt.plot(10*np.log10(np.abs(np.fft.fft(frames[100:, tx, rx, 21] ))[0:450]), label=f'TX{tx+1} RX{rx+1}')
            # plt.plot(np.abs((frames[0:, tx, rx, 21])), label=f'TX{tx+1} RX{rx+1}')
            plt.title(f'TX{tx+1} RX{rx+1}')
            plt.xlabel('Range Bin')
            plt.ylabel('Magnitude')
            plt.grid()
            plt.legend()
    plt.tight_layout()
    plt.show()
    
    # for i in range(0, 1000, 100):
        # plot_range_fft_results(frames[i], save_name=f'range_fft_results_{i}.png', need_fft=False)