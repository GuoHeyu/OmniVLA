# ===========================================================================
# Copyright (C) 2021 Infineon Technologies AG
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
# ===========================================================================

import numpy as np
import torch
from scipy import signal, constants


def fft_spectrum(mat, range_window):
    # Calculate fft spectrum
    # mat:          chirp data
    # range_window: window applied on input data before fft

    # received data 'mat' is in matrix form for a single receive antenna
    # each row contains 'num_samples' for a single chirp
    # total number of rows = 'num_chirps'

    # -------------------------------------------------
    # Step 1 - remove DC bias from samples
    # -------------------------------------------------
    [num_chirps, num_samples] = np.shape(mat)

    # helpful in zero padding for high resolution FFT.
    # compute row (chirp) averages
    avgs = np.average(mat, 1).reshape(num_chirps, 1)

    # de-bias values
    mat = mat - avgs
    # -------------------------------------------------
    # Step 2 - Windowing the Data
    # -------------------------------------------------
    mat = np.multiply(mat, range_window)

    # -------------------------------------------------
    # Step 3 - add zero padding here
    # -------------------------------------------------
    zp1 = np.pad(mat, ((0, 0), (0, num_samples)), 'constant')

    # -------------------------------------------------
    # Step 4 - Compute FFT for distance information
    # -------------------------------------------------
    range_fft = np.fft.fft(zp1) / num_samples

    # ignore the redundant info in negative spectrum
    # compensate energy by doubling magnitude
    range_fft = 2 * range_fft[:, range(int(num_samples))]

    return range_fft


def compute_range_fft(chirp_data):
    # Computes distance using chirp data
    # chirp_data: [num of channels x num of samples]

    num_samples = chirp_data.shape[-1] # number of samples should be the last dimension
    range_window = signal.windows.blackmanharris(num_samples).reshape(1, num_samples)

    # Step 1 - calculate range fft spectrum of the frame
    range_fft = fft_spectrum(chirp_data, range_window)

    # Step 2 - convert to absolute spectrum
    # range_fft_abs = np.abs(range_fft)

    # Step 3 - coherent integration of all chirps
    # distance_data = np.divide(range_fft_abs.sum(axis=0), self.num_chirps_per_frame)


    return range_fft


def apply_window_torch(chirp_data):
    # Apply window to chirp data along the last dimension
    # chirp_data: [num of channels x num of samples]

    num_samples = chirp_data.shape[-1] # number of samples should be the last dimension
    range_window = torch.tensor(signal.windows.blackmanharris(num_samples).reshape(1, num_samples))

    mat = torch.mul(chirp_data, range_window)
    return mat


def compute_range_fft_torch(chirp_data):
    # Computes distance using chirp data
    # chirp_data: [num of channels x num of samples]

    num_samples = chirp_data.shape[-1] # number of samples should be the last dimension
    range_window = torch.tensor(signal.windows.blackmanharris(num_samples).reshape(1, num_samples))

    mat = chirp_data

    # -------------------------------------------------
    # Step 1 - remove DC bias from samples
    # -------------------------------------------------
    [num_chirps, num_samples] = mat.shape

    # helpful in zero padding for high resolution FFT.
    # compute row (chirp) averages
    avgs = torch.mean(mat, 1).reshape(num_chirps, 1)

    # de-bias values
    mat = mat - avgs
    # -------------------------------------------------
    # Step 2 - Windowing the Data
    # -------------------------------------------------
    mat = torch.mul(mat, range_window)

    # -------------------------------------------------
    # Step 3 - add zero padding here
    # -------------------------------------------------
    # zp1 = torch.pad(mat, ((0, 0), (0, num_samples)), 'constant')
    zp1 = torch.nn.functional.pad(mat, (0, num_samples), 'constant', 0)

    # -------------------------------------------------
    # Step 4 - Compute FFT for distance information
    # -------------------------------------------------
    # range_fft = np.fft.fft(zp1) / num_samples
    range_fft = torch.fft.fft(zp1) / num_samples

    # ignore the redundant info in negative spectrum
    # compensate energy by doubling magnitude
    range_fft = 2 * range_fft[:, range(int(num_samples))]

    return range_fft
