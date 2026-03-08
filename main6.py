import time
from audio_streamer import AudioStreamer
from noise_suppressor import NoiseSuppressor
from vad_detector import VADDetector
from asr_transcriber import ASRTranscriber
from rag_module import RAGSystem
from tts_module import TTSModule

print("Script started...")


def main():

    streamer = AudioStreamer(
        sample_rate=16000,
        frame_duration_ms=32
    )

    suppressor = NoiseSuppressor(
        sample_rate=16000
    )

    vad = VADDetector(
        threshold=0.02
    )

    asr = ASRTranscriber(
        sample_rate=16000
    )

    rag = RAGSystem()

    tts = TTSModule()

    try:

        streamer.start()

        print("\nListening... Ask a question (e.g., 'What is Python?').")
        print("Press Ctrl+C to stop.")

        while True:

            frame = streamer.get_frame()

            if frame:

                clean_frame = suppressor.process(frame)

                if vad.is_speech(
                    clean_frame,
                    sample_rate=streamer.get_sample_rate()
                ):

                    result = asr.process(clean_frame)

                    if result:

                        user_text = result['transcription']
                        print(f"\nUser said: {user_text}")

                        print("[RAG] Thinking...")
                        ai_response = rag.generate_response(user_text)

                        tts.speak(ai_response)

                        print("-" * 30)

            time.sleep(0.001)

    except KeyboardInterrupt:
        print("\nStopping...")

    except Exception as e:
        print(f"An error occurred: {e}")
        input("Press Enter to exit...")

    finally:
        streamer.stop()


if __name__ == "__main__":
    main()