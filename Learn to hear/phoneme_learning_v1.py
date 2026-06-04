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

v1:

We use a sample file containing vowels, recorded by me, to test the method.
The file is available in the repository as "recording.wav".

We use the first section (vowel 'A') to compute the eigenvectors,
and then we analyze the distribution of the norms of the projections of the features 
onto the top eigenvectors for all sections.

The result is that 15 eigenvectors are enough to capture the structure of the features in the sections.
"""


with open("recording_resonators.npz", "rb") as f:
    data = np.load(f)
    Z = data['Z']
    times = data['times']

config = ResonatorConfig()
config.load("recording_resonators_config.npz")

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

data = np.concatenate([Z[start:end, :, 2] for start, end in sections[:1]], axis=0)
M = data.conj().T @ data
eigenvalues, eigenvectors = np.linalg.eigh(M)
index = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[index]
eigenvectors = eigenvectors[:, index]

ndim = 15
plt.figure()

for nsec, (start, end) in enumerate(sections):
    data = Z[start:end, :, 2]
    normalized_data = data / np.linalg.norm(data, axis=1, keepdims=True)
    norms =np.linalg.norm(normalized_data @eigenvectors[:,:ndim], axis=1)
    plt.hist(norms, bins=50)
plt.title(f"Distribution of the norms of the projections onto the top {ndim} eigenvectors")
plt.xlabel("Norm of projection")
plt.ylabel("Count")
plt.grid(True)
plt.show() 
