import numpy as np


class NoiseSuppressor:

    def __init__(self, sample_rate=16000):
        print("[NoiseSuppressor] Initialized.")

    def process(self, audio_chunk_bytes):
        return audio_chunk_bytes