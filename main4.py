import time
from audio_streamer import AudioStreamer
from noise_suppressor import NoiseSuppressor
from vad_detector import VADDetector
from asr_transcriber import ASRTranscriber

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

    try:

        streamer.start()

        print("Listening... Speak clearly to see transcription.")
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

                        print("\n--- TRANSCRIPTION ---")
                        print(f"Start: {result['start_time']:.2f}s | End: {result['end_time']:.2f}s")
                        print(f"Text: {result['transcription']}")
                        print("----------------------\n")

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