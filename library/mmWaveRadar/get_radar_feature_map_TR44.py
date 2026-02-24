import numpy as np
import matplotlib.pyplot as plt
# from mmWaveRadar.helpers.fft_spectrum import compute_range_fft

def beamform_with_steering(snapshot, num_angle_bins=181, d=0.5, wavelength=1.0):
    M, R = snapshot.shape
    angles = np.linspace(-90, 90, num_angle_bins)
    azimuth_range_map = np.zeros((num_angle_bins, R), dtype=np.complex128)

    for i, theta in enumerate(np.deg2rad(angles)):
        # Steering vector: [M]
        steering = np.exp(-1j * 2 * np.pi * d * np.arange(M) * np.sin(theta) / wavelength)
        azimuth_range_map[i, :] = np.dot(steering.conj(), snapshot)
    
    return np.abs(azimuth_range_map)

def beamform_fft(snapshot, num_angle_bins=181):
    # snapshot: [num_antennas, num_range_bins]
    bf_output = np.fft.fftshift(np.fft.fft(snapshot, n=num_angle_bins, axis=0), axes=0)
    azimuth_range_map = np.abs(bf_output)
    return azimuth_range_map  # shape: [num_angle_bins, num_range_bins]


if __name__ == "__main__":
    radar = 'rhino'
    radar = 'infineon'
    if radar == 'rhino':
        radar_frame = np.load("./radar_frames_1200.npy")
        print("Radar frame shape:", radar_frame.shape) # (time, 1024)
        radar_frame = radar_frame.reshape((-1, 4, 4, 64)) # Reshape to (time, N_TX, N_RX, N_ADC)

    elif radar == 'infineon':
        radar_frame = np.load("./infineon_radar_frames.npy")
        print("Radar frame shape:", radar_frame.shape) # time, tx, rx, chirp, adc
        radar_frame = np.mean(radar_frame, axis=3) # average across chirps

    [time_index, N_TX, N_RX, N_ADC] = radar_frame.shape
    fft_scale_factor = 4  # Scale factor for FFT
    range_fft = np.fft.fft(radar_frame, axis=-1, n=N_ADC * fft_scale_factor)[:, :, :, 0:N_ADC//2*fft_scale_factor]
    print("Range FFT shape:", range_fft.shape) # (time, N_TX, N_RX, N_ADC)

    fig, axs = plt.subplots(N_TX, N_RX, figsize=(15, 10))
    for tx in range(N_TX):
        for rx in range(N_RX):
            ax = axs[tx, rx]
            im = ax.imshow(10*np.log10(np.abs(range_fft[:, tx, rx, :])), aspect='auto')
            ax.set_title(f'TX: {tx}, RX: {rx}')
            ax.set_xlabel('ADC Sample')
            ax.set_ylabel('Time')
            plt.colorbar(im, ax=ax)
    plt.suptitle('Radar Feature Map for All TX/RX')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    fig, axs = plt.subplots(N_TX, N_RX, figsize=(15, 10))
    for tx in range(N_TX):
        for rx in range(N_RX):
            ax = axs[tx, rx]
            ax.plot(10*np.log10(np.abs(range_fft[150, tx, rx, :])), label='w/ reflector')
            ax.plot(10*np.log10(np.abs(range_fft[-150, tx, rx, :])), label='w/o reflector')
            ax.set_title(f'TX: {tx}, RX: {rx}')
            ax.set_xlabel('ADC Sample')
            ax.set_ylabel('Amplitude (dB)')
            ax.legend()
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()