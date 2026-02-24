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

# Matplotlib live plot from SDK, FPS too low
class LivePlot:
    def __init__(self, max_angle_degrees: float, max_range_m: float,
                 min_range_m: float = 0.0, flag_3D: bool = False):
        # max_angle_degrees: maximum supported speed
        # max_range_m:   maximum supported range
        self.h = None
        self.max_angle_degrees = max_angle_degrees
        self.max_range_m = max_range_m
        self.min_range_m = min_range_m
        self.flag_3D = flag_3D

        plt.ion()

        self._fig, self._ax = plt.subplots(nrows=1, ncols=1)
        if not flag_3D:
            self._fig.canvas.manager.set_window_title("Range-Angle-Map using Digital Beam Forming")
        else:
            self._fig.canvas.manager.set_window_title("Elevation-Azimuth-Map using DBF")
        self._fig.canvas.mpl_connect('close_event', self.close)
        self._is_window_open = True

    def _draw_first_time(self, data: np.ndarray):
        # First time draw
        
        if not self.flag_3D:
            minmin = max(np.min(data),-60)
            maxmax = 0

            self.h = self._ax.imshow(
                data,
                vmin=minmin, vmax=maxmax,
                cmap='viridis',
                extent=(-self.max_angle_degrees,
                        self.max_angle_degrees,
                        self.min_range_m,
                        self.max_range_m),
                origin='lower')

            self._ax.set_xlabel("angle (degrees)")
            self._ax.set_ylabel("distance (m)")
            self._ax.set_aspect("auto")
            self._fig.subplots_adjust(right=0.8)
            cbar_ax = self._fig.add_axes([0.85, 0.0, 0.03, 1])

            cbar = self._fig.colorbar(self.h, cax=cbar_ax)
            cbar.ax.set_ylabel("magnitude (dB)")
        else:
            minmin = 0
            maxmax = self.max_range_m

            self.h = self._ax.imshow(
                data,
                vmin=minmin, vmax=maxmax,
                cmap='viridis_r',
                extent=(-self.max_angle_degrees,
                        self.max_angle_degrees,
                        -self.max_angle_degrees,
                        self.max_angle_degrees),
                origin='lower')

            self._ax.set_xlabel("azimuth (degrees)")
            self._ax.set_ylabel("elevation (degrees)")
            self._ax.set_aspect("auto")

            self._fig.subplots_adjust(right=0.8)
            cbar_ax = self._fig.add_axes([0.85, 0.0, 0.03, 1])

            cbar = self._fig.colorbar(self.h, cax=cbar_ax)
            cbar.ax.set_ylabel("Distance (m)")

    def _draw_next_time(self, data: np.ndarray):
        # Update data for each antenna

        self.h.set_data(data)

    def draw(self, data: np.ndarray, title: str):
        if self._is_window_open:
            if self.h:
                self._draw_next_time(data)
            else:
                self._draw_first_time(data)
            self._ax.set_title(title)

            self._fig.canvas.draw_idle()
            self._fig.canvas.flush_events()

    def close(self, event=None):
        if not self.is_closed():
            self._is_window_open = False
            plt.close(self._fig)
            plt.close('all')
            print('Application closed!')

    def is_closed(self):
        return not self._is_window_open



class Draw:
    # Draws plots for data - each antenna is in separated plot

    def __init__(self, max_range_m, num_ant, num_samples):
        # max_range_m:  maximum supported range
        # num_ant:      number of available antennas

        self._num_ant = num_ant
        self._pln = []

        plt.ion()

        self._fig, self._axs = plt.subplots(nrows=1, ncols=num_ant, figsize=((num_ant + 1) // 2, 2))
        self._fig.canvas.manager.set_window_title("Range FFT")
        self._fig.set_size_inches(17 / 3 * num_ant, 4)

        self._dist_points = np.linspace(
            0,
            max_range_m,
            num_samples)

        self._fig.canvas.mpl_connect('close_event', self.close)
        self._is_window_open = True

    def _draw_first_time(self, data_all_antennas):
        # Create common plots as well scale it in same way
        # data_all_antennas: array of raw data for each antenna
        minmin = min([np.min(data) for data in data_all_antennas])
        maxmax = max([np.max(data) for data in data_all_antennas])

        for i_ant in range(self._num_ant):
            # This is a workaround: If there is only one plot then self._axs is
            # an object of the blass type AxesSubplot. However, if multiple
            # axes is available (if more than one RX antenna is activated),
            # then self._axs is an numpy.ndarray of AxesSubplot.
            # The code above gets in both cases the axis.
            if type(self._axs) == np.ndarray:
                ax = self._axs[i_ant]
            else:
                ax = self._axs

            data = data_all_antennas[i_ant]
            if len(data.shape) > 1:
                for i_chirp in range(data.shape[0]):
                    pln, = ax.plot(self._dist_points, data[i_chirp, :])
            else:
                pln, = ax.plot(self._dist_points, data)
            ax.set_ylim(minmin, 1.05 * maxmax)
            self._pln.append(pln)

            ax.set_xlabel("distance (m)")
            ax.set_ylabel("FFT magnitude")
            ax.set_title("Antenna #" + str(i_ant))
        self._fig.tight_layout()

    def _draw_next_time(self, data_all_antennas):
        # data_all_antennas: array of raw data for each antenna

        for i_ant in range(0, self._num_ant):
            data = data_all_antennas[i_ant]
            self._pln[i_ant].set_ydata(data)

    def draw(self, data_all_antennas):
        # Draw plots for all antennas
        # data_all_antennas: array of raw data for each antenna
        if self._is_window_open:
            if len(self._pln) == 0:  # handle the first run
                self._draw_first_time(data_all_antennas)
            else:
                self._draw_next_time(data_all_antennas)

            self._fig.canvas.draw_idle()
            self._fig.canvas.flush_events()

    def close(self, event=None):
        if self.is_open():
            self._is_window_open = False
            plt.close(self._fig)
            plt.close('all')  # Needed for Matplotlib ver: 3.4.0 and 3.4.1
            print('Application closed!')

    def is_open(self):
        return self._is_window_open


def get_range_angle_map_for_Rhino(frame, num_samples, num_chirps, num_beams, max_angle_degrees,
                                  method='dbf'):
    if method == 'dbf':
        num_rx_antennas = frame.shape[0]

        # Create objects for Range-Doppler, Digital Beam Forming, and plotting.
        doppler = DopplerAlgo(num_samples, num_chirps, num_rx_antennas)
        dbf = DigitalBeamForming(num_rx_antennas, num_beams=num_beams, max_angle_degrees=max_angle_degrees)

        rd_spectrum = np.zeros((num_samples, 2 * num_chirps, num_rx_antennas), dtype=complex)

        beam_range_energy = np.zeros((num_samples, num_beams))

        for i_ant in range(num_rx_antennas):  # For each antenna
            # Current RX antenna (num_samples_per_chirp x num_chirps_per_frame)
            mat = frame[i_ant, :, :]

            # Compute Doppler spectrum
            dfft_dbfs = doppler.compute_doppler_map(mat, i_ant)
            rd_spectrum[:, :, i_ant] = dfft_dbfs

        # Compute Range-Angle map
        rd_beam_formed = dbf.run(rd_spectrum)
        for i_beam in range(num_beams):
            doppler_i = rd_beam_formed[:, :, i_beam]
            beam_range_energy[:, i_beam] += np.linalg.norm(doppler_i, axis=1) / np.sqrt(num_beams)
    else:
        frame_iq = hilbert(frame)
        radar_cube = np.transpose(frame_iq, (1, 0, 2))
        n_range_bins = radar_cube.shape[2]
        n_rx = radar_cube.shape[1]
        n_chirps = radar_cube.shape[0]

        angle_range = max_angle_degrees
        angle_res = 2 * angle_range / (num_beams - 1)

        n_angle_bins = num_beams

        range_cube = np.zeros_like(radar_cube)
        with objmode(range_cube='complex128[:,:,:]'):
            range_cube = np.fft.fft(radar_cube, axis=2)
        range_cube = np.transpose(range_cube, (2, 1, 0))
        range_cube = np.asarray(range_cube, dtype="complex64")

        range_cube_ = np.zeros((range_cube.shape[0], 
                                range_cube.shape[1], 
                                range_cube.shape[2]), 
                            dtype="complex64")

        _ , steering_vec = gen_steering_vec(angle_range, angle_res, n_rx)

        range_azimuth = np.zeros((n_range_bins, n_angle_bins), dtype="complex64")
        for r_idx in range(n_range_bins):
            range_cube_[r_idx] = range_cube[r_idx]
            steering_vec_ = steering_vec
            if method == 'music':
                range_azimuth[r_idx, :]    = aoa_music(range_cube_[r_idx],
                                                    steering_vec_)
            elif method == 'esprit':
                range_azimuth[r_idx, :]    = aoa_esprit(range_cube_[r_idx],
                                                        steering_vec_)
            else:
                raise ValueError('Unknown method')

        beam_range_energy = np.abs(range_azimuth)
    beam_range_energy = 10 * np.log10(beam_range_energy)
    return beam_range_energy


def get_range_angle_map(frame, config, num_beams, max_angle_degrees,
                        method='dbf'):
    if method == 'dbf':
        num_rx_antennas = frame.shape[0]

        # Create objects for Range-Doppler, Digital Beam Forming, and plotting.
        doppler = DopplerAlgo(config.chirp.num_samples, config.num_chirps, num_rx_antennas)
        dbf = DigitalBeamForming(num_rx_antennas, num_beams=num_beams, max_angle_degrees=max_angle_degrees)

        rd_spectrum = np.zeros((config.chirp.num_samples, 2 * config.num_chirps, num_rx_antennas), dtype=complex)

        beam_range_energy = np.zeros((config.chirp.num_samples, num_beams))

        for i_ant in range(num_rx_antennas):  # For each antenna
            # Current RX antenna (num_samples_per_chirp x num_chirps_per_frame)
            mat = frame[i_ant, :, :]

            # Compute Doppler spectrum
            dfft_dbfs = doppler.compute_doppler_map(mat, i_ant)
            rd_spectrum[:, :, i_ant] = dfft_dbfs

        # Compute Range-Angle map
        rd_beam_formed = dbf.run(rd_spectrum)
        for i_beam in range(num_beams):
            doppler_i = rd_beam_formed[:, :, i_beam]
            beam_range_energy[:, i_beam] += np.linalg.norm(doppler_i, axis=1) / np.sqrt(num_beams)
    else:
        frame_iq = hilbert(frame)
        radar_cube = np.transpose(frame_iq, (1, 0, 2))
        n_range_bins = radar_cube.shape[2]
        n_rx = radar_cube.shape[1]
        n_chirps = radar_cube.shape[0]

        angle_range = max_angle_degrees
        angle_res = 2 * angle_range / (num_beams - 1)

        n_angle_bins = num_beams

        range_cube = np.zeros_like(radar_cube)
        with objmode(range_cube='complex128[:,:,:]'):
            range_cube = np.fft.fft(radar_cube, axis=2)
        range_cube = np.transpose(range_cube, (2, 1, 0))
        range_cube = np.asarray(range_cube, dtype="complex64")

        range_cube_ = np.zeros((range_cube.shape[0], 
                                range_cube.shape[1], 
                                range_cube.shape[2]), 
                            dtype="complex64")

        _ , steering_vec = gen_steering_vec(angle_range, angle_res, n_rx)

        range_azimuth = np.zeros((n_range_bins, n_angle_bins), dtype="complex64")
        for r_idx in range(n_range_bins):
            range_cube_[r_idx] = range_cube[r_idx]
            steering_vec_ = steering_vec
            if method == 'music':
                range_azimuth[r_idx, :]    = aoa_music(range_cube_[r_idx],
                                                    steering_vec_)
            elif method == 'esprit':
                range_azimuth[r_idx, :]    = aoa_esprit(range_cube_[r_idx],
                                                        steering_vec_)
            else:
                raise ValueError('Unknown method')

        beam_range_energy = np.abs(range_azimuth)
        
    # # Maximum energy in Range-Angle map
    # max_energy = np.max(beam_range_energy)

    # # Rescale map to better capture the peak The rescaling is done in a
    # # way such that the maximum always has the same value, independent
    # # on the original input peak. A proper peak search can greatly
    # # improve this algorithm.
    # # scale = 150
    # # beam_range_energy = scale * (beam_range_energy / max_energy - 1)
    # beam_range_energy = 10 * np.log10(beam_range_energy / max_energy)
    beam_range_energy = 10 * np.log10(beam_range_energy)


    return beam_range_energy

def get_range_angle_map_3D(frame_, ant_space_map, num_beams, max_angle_degrees,
                        method='dbf'):
    
    # output: Elevation * Azimuth * Range
    # frame: (n_tx * n_rx) * n_chirp * n_adc

    frame = frame_.reshape(frame_.shape[0] * frame_.shape[1], frame_.shape[2], frame_.shape[3])
    frame_iq = hilbert(frame)
    # n_chirp * (n_tx * n_rx) * n_adc
    radar_cube = np.transpose(frame_iq, (1, 0, 2))
    n_range_bins = radar_cube.shape[2]
    n_trx = radar_cube.shape[1]

    angle_range = max_angle_degrees
    angle_res = 2 * angle_range / (num_beams - 1)
    n_angle_bins = num_beams

    range_cube = np.zeros_like(radar_cube)
    with objmode(range_cube='complex128[:,:,:]'):
        range_cube = np.fft.fft(radar_cube, axis=2)
    # n_adc * (n_tx * n_rx) * n_chirp
    range_cube = np.transpose(range_cube, (2, 1, 0))
    range_cube = np.asarray(range_cube, dtype="complex64")

    range_cube_ = np.zeros((range_cube.shape[0], 
                            range_cube.shape[1], 
                            range_cube.shape[2]), 
                        dtype="complex64")
    
    # n_ele * n_azi * n_ant
    steering_vec = gen_steering_vec_3D(angle_range, angle_res, ant_space_map, n_trx)
    
    # n_ele * n_azi * n_range
    range_azimuth = np.zeros((n_angle_bins, n_angle_bins, n_range_bins), dtype="complex64")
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
        
    # Maximum energy in Range-Angle map
    max_energy = np.max(beam_range_energy)

    # Rescale map to better capture the peak The rescaling is done in a
    # way such that the maximum always has the same value, independent
    # on the original input peak. A proper peak search can greatly
    # improve this algorithm.
    # scale = 150
    # beam_range_energy = scale * (beam_range_energy / max_energy - 1)
    beam_range_energy = 10 * np.log10(beam_range_energy / max_energy)

    return beam_range_energy  

def get_range_fft(frame, config):
    num_rx_antennas = frame.shape[0]
    chirp = config.chirp
    num_chirps_per_frame = config.num_chirps
    algo = DistanceAlgo(chirp, num_chirps_per_frame)

    distance_data_all_antennas = []
    for i_ant in range(0, num_rx_antennas):  # for each antenna
        antenna_samples = frame[i_ant, :, :]
        distance_peak_m, distance_data, range_fft_raw = algo.compute_distance(antenna_samples)

        distance_data_all_antennas.append(distance_data)

    return distance_data_all_antennas

def get_range_fft_phase(frame, config):
    num_rx_antennas = frame.shape[0]
    chirp = config.chirp
    num_chirps_per_frame = config.num_chirps
    algo = DistanceAlgo(chirp, num_chirps_per_frame)

    distance_data_all_antennas = []
    for i_ant in range(0, num_rx_antennas):  # for each antenna
        antenna_samples = frame[i_ant, :, :]
        distance_peak_m, distance_data, range_fft_raw = algo.compute_distance(antenna_samples)

        distance_data_all_antennas.append(np.angle(range_fft_raw[0, :]))

    return distance_data_all_antennas
