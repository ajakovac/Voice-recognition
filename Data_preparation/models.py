from dataclasses import dataclass, field
import numpy as np



@dataclass
class SpeechRecognitionConfig:

    # frequency range and resolution for the sampling frequencies
    f_min: float = 80
    f_max: float = 8000
    n_freqs: int = 96
    freqs: np.ndarray = field(init=False)

    # suggested timescales for speech processing:
    # 3ms for fine temporal structure, 10ms for pitch and formant tracking, 20ms for phonemes, 100ms for syllables
    t_int: float = 0.02 

    # sampling rate and hop size for the STFT
    fs: int = 44100
    hop: int = 160

    def __post_init__(self):
        self.freqs = np.geomspace(
            start=self.f_min,
            stop=self.f_max,
            num=self.n_freqs
        )
    
    # utility functions to save and load the configuration
    def save(self, filename):
        np.savez(filename, f_min=self.f_min, f_max=self.f_max, n_freqs=self.n_freqs, t_int=self.t_int, fs=self.fs, hop=self.hop)
    def load(self, filename):
        data = np.load(filename)
        self.f_min = data['f_min']
        self.f_max = data['f_max']
        self.n_freqs = data['n_freqs']
        self.t_int = data['t_int']
        self.fs = data['fs']
        self.hop = data['hop']
        self.freqs = np.geomspace(
            start=self.f_min,
            stop=self.f_max,
            num=self.n_freqs
        )