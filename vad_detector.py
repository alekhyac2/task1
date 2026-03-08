import numpy as np


class VADDetector:

    def __init__(self, threshold=0.02):
        self.threshold = threshold
        print(f"[VADDetector] Initialized (Threshold: {threshold})")


    def is_speech(self, audio_chunk_bytes, sample_rate=16000):

        audio_np = np.frombuffer(
            audio_chunk_bytes,
            dtype=np.int16
        )

        rms = np.sqrt(
            np.mean(
                (audio_np.astype(np.float32) / 32767.0) ** 2
            )
        )

        return rms > self.threshold