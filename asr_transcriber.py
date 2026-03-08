import os         
import json        
from vosk import Model, KaldiRecognizer   
class ASRTranscriber:
    def __init__(self, sample_rate=16000):
        model_path = "model"
        if not os.path.exists(model_path):
            raise FileNotFoundError("Model folder not found!")
        print("[ASR] Loading Vosk Model...")
        self.model = Model(model_path)
        self.sample_rate = sample_rate
        print("[ASR] Model Loaded.")
    def process(self, audio_chunk_bytes):
        rec = KaldiRecognizer(self.model, self.sample_rate)
        rec.AcceptWaveform(audio_chunk_bytes)
        result = json.loads(rec.FinalResult())
        if result.get("text"):
            return {"transcription": result["text"]}
        return None