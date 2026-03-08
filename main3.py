import time
from audio_streamer import AudioStreamer
from noise_suppressor import NoiseSuppressor
from vad_detector import VADDetector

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

    try:

        streamer.start()

        print("Listening... (VAD ACTIVE: Only printing when you speak)")
        print("Press Ctrl+C to stop.")

        while True:

            frame = streamer.get_frame()

            if frame:

                clean_frame = suppressor.process(frame)

                if vad.is_speech(
                    clean_frame,
                    sample_rate=streamer.get_sample_rate()
                ):
                    print("🗣️ Speech Detected! (Sending to next stage...)")

                else:
                    pass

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