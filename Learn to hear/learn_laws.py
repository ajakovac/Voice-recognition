import numpy as np
import soundfile as sf
import sounddevice as sd
import matplotlib.pyplot as plt
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, '..')))
import resonators
import utils
import causality_detector
from scipy.ndimage import gaussian_filter1d
import argparse
import logging

show_control = {
    'data': False,
    'sections': False,
}

def compute_local_power(Z, tau_index, freqs):
    freqs = np.asarray(freqs)

    edges = np.empty(len(freqs) + 1)

    # internal geometric boundaries
    edges[1:-1] = np.sqrt(freqs[:-1] * freqs[1:])

    # extrapolate first and last boundaries
    ratio0 = freqs[1] / freqs[0]
    ratio1 = freqs[-1] / freqs[-2]

    edges[0] = freqs[0] / np.sqrt(ratio0)
    edges[-1] = freqs[-1] * np.sqrt(ratio1)

    df = np.diff(edges)
    return np.sum(np.abs(Z[:, :, tau_index])**2 * df[None, :], axis=1)

logging.basicConfig(level=logging.INFO)
logging.info("Loading resonator bank configuration...")
with open("recording_resonators.npz", "rb") as f:
    data = np.load(f)
    Z = data['Z']
    times = data['times']

config = utils.ResonatorConfig()
config.load("recording_resonators_config.npz")

if show_control['data']:
    fig, ax = utils.plot_channel(Z, config=config, f_index=30, tau_index=2)
    utils.plot_channel(Z, config=config, f_index=10, tau_index=2, ax=ax)
    plt.show()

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

if show_control['sections']:
    plt.figure(figsize=(10, 4))
    for start, end in sections:
        plt.axvspan(times[start], times[end], color='green', alpha=0.3)
    plt.plot(times, local_power)
    plt.show()

logging.info("Running causality detector on detected sections...")
data = Z[sections[0][0]:sections[0][1], :, 2]
cdet = causality_detector.CausalityDetector().set(data)
causality_matrix = []
for i in range(cdet.data.shape[1]):
    causality_matrix.append(cdet.binary_detect(anchor_index=i))
plt.plot(np.abs(causality_matrix[22]),'x-')
plt.plot(np.abs(causality_matrix[30]),'x-')
plt.plot(np.abs(causality_matrix[10]),'x-')
plt.show()