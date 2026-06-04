import numpy as np
import matplotlib.pyplot as plt
import sounddevice as sd
import matplotlib.colors as mcolors

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Data_preparation.models import SpeechRecognitionConfig

def wavelet_connector(xrange, f = lambda z:1/(1+(2*z)**6)):
    if f(0) != 1 or f(0.5) != 0.5:
        raise ValueError('f(0) must be 1, f(0.5) must be 0.5')
    def window(x):
        if x<-1:
            return 0
        elif x<-0.5:
            return 1-f(x+1)
        elif x<0.5:
            return f(x)
        elif x<1:
            return 1-f(x-1)
        else:
            return 0
    NT = len(xrange)//2
    W_vector = np.array([ window(n/NT) for n in xrange])
    return W_vector

class STFT:
    def __init__(self, config: SpeechRecognitionConfig):
        self.fs     = config.fs
        self.t_int  = config.t_int
        self.N_step = config.hop
        
        self.dt = 1/self.fs
        self.t_step = self.N_step*self.dt
        self.N_T = int(self.t_int*self.fs)

        xrange = np.arange(-self.N_T, self.N_T)
        self.W_vector = wavelet_connector(xrange)
        config.freqs = np.fft.fftfreq(2*self.N_T, d=self.dt)[:self.N_T]

    def transform(self, amplitude):
        fourier_data = []
        window_times = []
        for ncenter in range(self.N_T, len(amplitude)-self.N_T, self.N_step):
            fourier_trf = self.dt*np.fft.fft(self.W_vector*amplitude[ncenter-self.N_T:ncenter+self.N_T])[:self.N_T]
            fourier_data.append(fourier_trf)
            window_times.append(ncenter/self.fs)
        fourier_data = np.array(fourier_data)
        window_times = np.array(window_times)
        return window_times, fourier_data
    
    def invert(self, fourier_data):
        amplitude=np.array([])
        for data_part in fourier_data:
            ftrec = np.concatenate( (data_part, [0], np.conj(data_part[1:][::-1]) ), axis=0)
            new_rec =  np.real(np.fft.ifft(ftrec)/self.dt)
            if len(amplitude)==0:
                amplitude = new_rec
            else:
                amplitude = np.concatenate( ( amplitude, np.zeros(self.N_step) ))
                add_data = np.concatenate( ( np.zeros(len(amplitude) -len(new_rec) ), new_rec ))
                amplitude += add_data
        amplitude/= self.N_T/self.N_step
        return amplitude

def transform_to_logscale(spectrogram, nu0=50, Nmodes_per_octave=24, Noctaves=8):
    Nalphas = Nmodes_per_octave*Noctaves
    frequencies = np.array([ nu0*2**(alpha/Nmodes_per_octave) for alpha in range(Nalphas)])
    amplitude_transofrmation_matrix = np.zeros((Nalphas, spectrogram.fourier_data.shape[1]))
    for i, f in enumerate(frequencies):
        idx = np.argmin(np.abs(f-spectrogram.frequencies))
        amplitude_transofrmation_matrix[i, idx] = 1
    log_spectrogram = amplitude_transofrmation_matrix @ spectrogram.fourier_data.T
    return log_spectrogram.T, frequencies


class Synthesizer:
    def __init__(self, config: SpeechRecognitionConfig):
        self.fs     = config.fs
        self.t_int           = config.t_int
        self.divide_step     = config.divide_step
        
        self.t_step = self.t_int/self.divide_step
        self.dt = 1/self.fs
        self.N_T = int(self.t_int*self.fs)
        self.N_step = int(self.t_step*self.fs)
        xrange = np.arange(-self.N_T, self.N_T)
        self.W_vector = wavelet_connector(xrange)
        self.norm = np.sum(self.W_vector**2)/len(xrange)
        self.frequencies = np.fft.fftfreq(2*self.N_T, d=self.dt)[:self.N_T]
        self.trange = np.arange(-self.N_T, self.N_T)/self.fs

    def synthesize(self, chord_list):
        self.data = np.array([])
        tail = None
        for chord_data in chord_list:
            new_element = np.zeros_like(self.trange, dtype=complex)
            for amplitude, frequency in chord_data:
                sine_wave = amplitude*np.exp(2j*np.pi*frequency*self.trange)*self.W_vector
                if tail is not None:
                    head = sine_wave[:self.N_step]
                    phase_diff = np.angle(np.sum(tail*np.conj(head)))
                    sine_wave *= np.exp(1j*phase_diff)
                new_element += sine_wave
            if tail is not None:
                self.data = np.concatenate( ( self.data, np.zeros(self.N_step, dtype=complex) ))
                add_data = np.concatenate( ( np.zeros(len(self.data) -len(new_element), dtype=complex), new_element ))
                self.data += add_data
            else:
                self.data = new_element
            tail = new_element[-self.N_step:]
        self.data /= self.divide_step
        return self.data