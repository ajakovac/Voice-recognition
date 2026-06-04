import soundfile as sf
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import sounddevice as sd
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Data_preparation.models import SpeechRecognitionConfig

"""
Utility functions for audio processing and visualization.
All functions use 'data' in the shape (time, frequency), 
'audio' as a 1D real array, and 'config' as an instance of SpeechRecognitionConfig.
"""

def find_maxima(data, xrange=None, nmax=None, threshold=None, interpolate=True):
    """Find local maxima in a 1D array, with optional interpolation and thresholding.
    Args:
        data: 1D array of values to analyze.
        xrange: Optional array of x-values corresponding to the data points. If None, indices are used.
        nmax: Maximum number of peaks to return. If None, all peaks are returned.
        threshold: Minimum value for a peak to be considered valid. If None, no threshold is applied.
        interpolate: Whether to use quadratic interpolation to find sub-sample peak positions.
    Returns:
        max_positions: Array of x-values where local maxima are located.
        max_values: Array of corresponding maximum values at those positions.   
    """
    if xrange is None:
        xrange=np.arange(len(data))
    ddata = data[1:]-data[:-1]
    max_indices = np.arange(len(ddata)-1)[np.logical_and(ddata[1:]*ddata[:-1]<=0,ddata[:-1]>0)]+1
    if len(max_indices)==0:
        return [],[]
    max_values = data[max_indices]

    if interpolate:
        T = np.array([xrange**2, xrange, np.ones(xrange.shape)]).T
        Islice = np.array([max_indices-1, max_indices, max_indices+1]).T
        coeff =np.array([np.linalg.inv(T[Ii])@data[Ii] for Ii in Islice])
        max_positions = -coeff[:,1]/(2*coeff[:,0])
        max_values = np.diag(coeff@np.array([max_positions**2, max_positions, np.ones(len(max_positions))]))
    else:
        max_positions = xrange[max_indices]

    if threshold is not None:
        max_positions = max_positions[max_values>threshold]
        max_values = max_values[max_values>threshold]
    ii = np.argsort(-max_values)
    if nmax is not None:
        ii = ii[:nmax]
    return max_positions[ii],max_values[ii]

def peaks(data, nmax=10, threshold=0):
    peaks = []
    for spectrum_data in data:
        peaks.append(find_maxima(spectrum_data, nmax=nmax, threshold=threshold))
    return peaks

def data_view(data, view):
    try:
        if view == 'power':
            return np.abs(data)**2
        if view == 'spectrum':
            return np.abs(data)
        elif view == 'phases':
            return np.angle(data)
        elif view == 'real':
            return np.real(data)
        elif view == 'imag':
            return np.imag(data)
        else:
            print(f'view {view} is not supported')
            return None
    except Exception as e:
        print(f'Error in view function: {e}')
        return None

class StatusBar:
    def __init__(self, total, accuracy=1):
        self.total = total
        self.accuracy = accuracy
        self.last_reported = 0

    def __call__(self, n, end='\r'):
        report = int(100 * n / self.total / self.accuracy)
        if report > self.last_reported:
            print(f"Processing: {report*self.accuracy}%", end=end)
            self.last_reported = report

def read_wav_mono(filename):
    """
    Read WAV file and convert to mono if needed.
    """
    audio, fs = sf.read(filename)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    return audio.astype(float), fs

def save_audio(filename, audio, sample_rate):
    """
    Save audio data to a WAV file.
    """
    sf.write(filename, audio, sample_rate)
    print(f"Audio saved to '{filename}' with sample rate {sample_rate} Hz.")

def record_audio(duration=5, sample_rate=44100):
    print(f"Recording audio for {duration} seconds at {sample_rate} Hz...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
    sd.wait()
    audio = audio.flatten()
    print("Recording complete.")
    return audio, sample_rate

def create_sound_monchrome(filename, frequency=440, duration=5, sample_rate=44100):
    print(f"Creating monochrome sound file '{filename}' with frequency {frequency} Hz, duration {duration} seconds at {sample_rate} Hz...")
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    audio = 0.5 * np.sin(2 * np.pi * frequency * t)
    return audio, sample_rate

def play_audio(audio, t1=0, t2=None, sample_rate=44100):
    if t2 is None:
        t2 = len(audio)/sample_rate
    n1 = max(int(t1*sample_rate), 0)
    n2 = min(int(t2*sample_rate), len(audio))
    audio = audio[n1:n2]
    channel_0_int16 = np.int16(audio / np.max(np.abs(audio)) * 32767)
    sd.play(channel_0_int16, samplerate=sample_rate)
    sd.wait()

def plot_audio(audio, t1=0, t2=None, sample_rate=44100, ax=None, **kwargs):
    if t2 is None:
        t2 = len(audio)/sample_rate
    n1 = max(int(t1*sample_rate), 0)
    n2 = min(int(t2*sample_rate), len(audio))
    audio = audio[n1:n2]
    t = np.arange(n2-n1)/sample_rate + t1

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, audio, **kwargs)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("amplitude")
    ax.grid(True)
    return ax.figure, ax

def magnitude_db(data, eps=1e-12):
    """
    Convert complex resonator output to decibel magnitude.
    """
    return 20 * np.log10(np.abs(data) + eps)

def plot_channel(data, config: SpeechRecognitionConfig, f_index=None, ax=None, **kwargs):
    """
    Plot magnitude of one resonator channel over time.
    """
    t = np.arange(data.shape[0])*config.hop / config.fs
    if f_index is None:
        f_index = data.shape[1] // 3
    y = np.abs(data[:, f_index])

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, y, **kwargs)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(f"amplitude of channel {f_index}")
    ax.grid(True)
    return ax.figure, ax

def plot_spectrum(data, config: SpeechRecognitionConfig, t=None, ax=None, **kwargs):
    """
    Plot magnitude spectrum of one resonator channel.
    """
    if t is None:
        time_index = data.shape[0] // 2
    else:
        time_index = int(t * config.fs) // config.hop

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    ax.plot(config.freqs, data[time_index], **kwargs)
    ax.set_xscale("log")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("magnitude (dB)")
    ax.grid(True)
    return ax.figure, ax

def plot_frequency_map(data, times, freqs, ax=None, **kwargs):
    """
    Plot |data| as a spectrogram with logarithmic frequency axis.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    alldata = data[:,1:]
    colors = ["white", "blue"]  # White for negative, black for positive
    cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", colors)
    X, Y = np.meshgrid(times, freqs[1:], indexing="ij")
    mesh = ax.pcolormesh(X,Y, alldata, shading='gouraud', cmap=cmap, **kwargs)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('frequency (Hz)')
    ax.set_yscale('log')
    fig.colorbar(mesh, ax=ax, label="magnitude (dB)")

    return fig, ax,mesh


def power_spectrum(data, freqs):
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
    return np.abs(data)**2 * df[None, :]

def compute_local_power(data, freqs):
    return np.sum(power_spectrum(data, freqs), axis=1)