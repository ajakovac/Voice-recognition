import numpy as np
import soundfile as sf
import sounddevice as sd
import matplotlib.pyplot as plt
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), '..')))
import resonators
from utils import *
import causality_detector
from scipy.ndimage import gaussian_filter1d
import logging

"""
Phoneme Learning project:
We use the resonator features to detect sections of the recording that contain speech, 
and then we analyze the structure of these sections to learn about the phonemes.

We choose that part that has enough energy in the resonator features, 
and then to compute the eigenvectors of the covariance matrix of the features in this part.
The eigenvectors with the largest eigenvalues should correspond to the most important features 
of the speech signal, which are likely to be related to the phonemes. To extract the phoneme information,
we create a projector from the top eigenvectors and analyze the distribution of the norms 
of the projections of the features.

v2:

We use a sample file containing vowels, recorded by me, to test the method.
The file is available in the repository as "recording.wav".

Here we collect relevant features in the form of projectors onto the top eigenvectors. To have the 
projector, we choose time slices of the recording that have enough energy in the resonator features,
and then we compute the eigenvectors of the covariance matrix of the features in these slices.
The projector is then constructed from the top eigenvectors.

Here we just collect the projectors for the different sections, and we will analyze them in the next step.
"""


with open("recording_resonators.npz", "rb") as f:
    data = np.load(f)
    Z = data['Z']
    times = data['times']

config = ResonatorConfig()
config.load("recording_resonators_config.npz")

t_slice = 0.1 # seconds
n_slice = int(t_slice * config.fs / config.hop)
overlap = 2 # number of slices to overlap, to have more projectors and more data for the analysis
if n_slice < Z.shape[1]:
    raise ValueError(f"Slice length is too short compared to the number of frequencies ({n_slice} < {Z.shape[1]})")


local_power = compute_local_power(Z, tau_index=3, freqs=config.freqs)
local_power /= np.max(local_power)
condition = local_power > 0.1
sections = []
status = False
for i in range(1, len(condition)):
    if condition[i] and not status:
        start_index = i
        status = True
    elif not condition[i] and status:
        end_index = i
        sections.append((start_index, end_index))
        status = False
if status:
    sections.append((start_index, len(times)-1))
print("Detected sections:")
for start, end in sections:
    print(f"Start: {times[start]:.2f} s, End: {times[end]:.2f} s")

data_sections = [Z[start:end, :, 2] for start, end in sections]
all_data = np.concatenate(data_sections, axis=0)

projectors = []
ndim = 15

features = []

for data in data_sections:
    for start in range(0, data.shape[0], n_slice//overlap):
        end = min(start + n_slice, data.shape[0])
        data_slice = data[start:end, :]
        M = data_slice.conj().T @ data_slice
        eigenvalues, eigenvectors = np.linalg.eigh(M)
        index = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[index]
        eigenvectors = eigenvectors[:, index]
        features.append(eigenvectors[:, :ndim])
features = np.array(features)
normalized_data = all_data / np.linalg.norm(all_data, axis=1, keepdims=True)
for index in range(0, len(features)):
    plt.plot(np.linalg.norm(normalized_data @features[index], axis=1))
plt.title(f"Norm of the projections onto the top {ndim} eigenvectors for different sections")
plt.xlabel("Time (frames)")
plt.ylabel("Norm of projection")

plt.show()

