import sounddevice as sd
import numpy as np
import queue


class AudioStreamer:

    def __init__(self, sample_rate=16000, frame_duration_ms=32):
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_size = int(self.sample_rate * (self.frame_duration_ms / 1000.0))
        self.audio_queue = queue.Queue()
        self.stream = None
        self.is_running = False


    def _audio_callback(self, indata, frames, time, status):
        if status:
            print(f"Audio Stream Status: {status}")

        audio_chunk = (indata[:, 0] * 32767).astype(np.int16)
        self.audio_queue.put(audio_chunk.tobytes())


    def start(self):
        if self.is_running:
            return

        print(f"[AudioStreamer] Starting stream...")

        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.frame_size,
            channels=1,
            dtype='float32',
            callback=self._audio_callback
        )

        self.stream.start()
        self.is_running = True


    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.is_running = False
            print("[AudioStreamer] Stream stopped.")


    def get_frame(self):
        if not self.audio_queue.empty():
            return self.audio_queue.get()
        return None


    def get_sample_rate(self):
        return self.sample_rate