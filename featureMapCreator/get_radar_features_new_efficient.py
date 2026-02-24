import numpy as np
from mmWaveRadar.offline_2D_plot import calculate_2D_feature_map_withRef, calculate_range_fft, get_2D_feature_map
import matplotlib.pyplot as plt
import os

def plot_rng_fft_results(range_fft):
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
    plt.savefig('/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/range_fft_results_4FFT.png')


def load_frame_and_calculate_2D_feature_map(frame_path, range_bins=np.arange(10, 30, 1)):
    frame = np.load(frame_path)
    data3d = frame.reshape((4*4, 64))

    # Save the plot
    filename = frame_path.split('/')[-1].replace('.npy', '_feature_map.png')
    output_dir = '/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/feature_maps'
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, filename))
    print(f"Feature map saved to {os.path.join(output_dir, filename)}")
    return None

if __name__ == "__main__":
    ref_range_fft = np.load('/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/mmWaveRadar/ref_range_fft.npy')
    range_bins = np.arange(19, 23, 1)
    radar_moving_wnd_idx = 0
    radar_wnd_size = 5
    radar_window_data = np.zeros((radar_wnd_size, 4, 4, 64), dtype=np.complex128)
    for frame_idx in range(58, 158):  # Adjust the range as needed
        frame_path = f"/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/blueberry_drink/observation.images.radar/episode_000000/frame_{frame_idx:06d}.npy"
        radar_window_data[radar_moving_wnd_idx] = calculate_range_fft(np.load(frame_path))
        radar_moving_wnd_idx = (radar_moving_wnd_idx + 1) % radar_wnd_size
        radar_window_data_mean = np.mean(radar_window_data, axis=0)
        # radar_window_data_mean -= ref_range_fft
        img = get_2D_feature_map(radar_window_data_mean, range_bins=range_bins)
        filename = frame_path.split('/')[-1].replace('.npy', '_feature_map.png')
        plt.figure(figsize=(8, 6))
        plt.imshow(img, interpolation='nearest', extent=[-60, 60, -60, 60])
        plt.colorbar()
        plt.title('2D Feature Map')
        output_dir = '/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/feature_maps_raw'
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, filename))