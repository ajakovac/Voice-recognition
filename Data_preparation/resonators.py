import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models import ResonatorConfig
from utils import StatusBar


class Resonators:
    def __init__(self, config: ResonatorConfig):
        self.taus = np.asarray(config.taus, dtype=float)
        self.freqs = np.asarray(config.freqs, dtype=float)
        self.fs = config.fs
        self.hop = config.hop

        self.n_freqs = len(self.freqs)
        self.n_taus = len(self.taus)

        omega = 2 * np.pi * self.freqs / self.fs

        # Rotation for demodulation: exp(-i omega n)
        self.rot = np.exp(-1j * omega)

        # Damping/memory factors
        self.r = np.exp(-1.0 / (self.fs * self.taus))

    def transform(self, x):
        x = np.asarray(x, dtype=float)

        n_samples = len(x)
        n_frames = 1 + (n_samples - 1) // self.hop

        Z = np.zeros(
            (n_frames, self.n_freqs, self.n_taus),
            dtype=np.complex128
        )
        times = np.arange(n_frames) * self.hop / self.fs

        z = np.zeros((self.n_freqs, self.n_taus), dtype=np.complex128)
        phase = np.ones(self.n_freqs, dtype=np.complex128)

        r = self.r[None, :]
        one_minus_r = 1.0 - r

        frame = 0

        status_bar = StatusBar(n_samples)

        for n in range(n_samples):
            status_bar(n)
            phase *= self.rot
            u = x[n] * phase[:, None]
            z = r * z + one_minus_r * u

            if n % self.hop == 0:
                Z[frame] = z
                frame += 1
        status_bar(n_samples, end='\n')
        return times, Z

