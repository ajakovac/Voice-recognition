import numpy as np
import soundfile as sf
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, '..')))
import resonators
import utils
import argparse
import logging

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

logging.info("Initializing resonator bank...")
config = utils.ResonatorConfig(fs=fs, hop=5)
bank = resonators.Resonators(config=config)
times, Z = bank.transform(audio)
logging.info(f"audio shape: {audio.shape}")
logging.info(f"Z shape: {Z.shape}")
logging.info("Meaning: Z[time, frequency, damping_time]")

with open("recording_resonators.npz", "wb") as f:
    np.savez(f, Z=Z, times=times)
config.save("recording_resonators_config.npz")
logging.info("Resonator bank output saved to 'recording_resonators.npz'.")