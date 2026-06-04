import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), '..')))
from utils import *
import logging
import argparse

"""
Phoneme Learning project:
In this version we use the embedding of the original time series, and try to find patterns in it.
The patterns appear as projectors onto the top eigenvectors of the covariance matrix 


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

def power_from_audio(audio):
    return np.sum(audio**2) / len(audio)

logging.basicConfig(level=logging.INFO)

argparser = argparse.ArgumentParser(description='Vowel recognition using resonator banks.')
argparser.add_argument('--input', type=str, default="recording.wav", help='Input audio file')
args = argparser.parse_args()

logging.info(f"Starting processing of audio file: {args.input}")
try:
    audio, fs = sf.read(args.input)
except Exception as e:
    logging.error(f"Error reading audio file: {e}")

logging.info(f"Audio file '{args.input}' loaded successfully with sample rate {fs} Hz.")
config = ResonatorConfig()

numax = 7000 # maximum frequency to consider, in Hz
downsample_factor = config.fs // (2 * numax)
overlap = 20 # number of slices to overlap, to have more projectors and more data for the analysis

t_slice = 0.02 # seconds
n_slice = int(t_slice * config.fs//downsample_factor)

print(f"Downsample factor: {downsample_factor}")
print(f"Slice length: {t_slice} seconds, which corresponds to {n_slice} samples.")

samples = []

for sample_index in range(0, len(audio), n_slice//overlap):
    start_index = sample_index
    end_index = sample_index + n_slice
    if end_index > len(audio):
        break
    sample = audio[start_index:end_index]
    samples.append(sample)
samples = np.array(samples)

powers = [power_from_audio(sample) for sample in samples]
powers = np.array(powers)
powers /= np.max(powers)
magnitude_dbpowers = 20 * np.log10(powers + 1e-6)

sectors = []
threshold = -40 # dB
selected_indices = np.where(magnitude_dbpowers > threshold)[0]
last_selected_index = -100
for index in selected_indices:
    if index - last_selected_index > 1:
        sectors.append((index, index))
    else:
        sectors[-1] = (sectors[-1][0], index)
    last_selected_index = index
print("Detected sectors:")
for start, end in sectors:
    print(f"Start: {start :.2f} s, End: {end :.2f} s")
exit()
M = samples.conj().T @ samples
eigenvalues, eigenvectors = np.linalg.eigh(M)
index = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[index]
eigenvalues /= eigenvalues[0] # normalize by the largest eigenvalue
eigenvectors = eigenvectors[:, index]
#plt.figure(figsize=(10, 6))
#plt.plot(eigenvalues, marker='o')
#plt.yscale('log')
#plt.xlabel('Eigenvalue Index')
#plt.ylabel('Normalized Eigenvalue (log scale)')
#plt.title('Normalized Eigenvalues of the Covariance Matrix of Audio Samples')
#plt.show()

ndim = 2
top_eigenvectors = eigenvectors[:, :ndim]
points = samples @ top_eigenvectors
print(f"Shape of points: {points.shape}")
plt.figure(figsize=(10, 6))
plt.plot(points[:, 0], points[:, 1], marker='o', linestyle='')
plt.xlabel('Projection onto Eigenvector 1')
plt.ylabel('Projection onto Eigenvector 2')
plt.title('Projection of Audio Samples onto Top 2 Eigenvectors')
plt.grid(True)
plt.show()
