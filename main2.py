import time
from audio_streamer import AudioStreamer
from noise_suppressor import NoiseSuppressor

print("Script started...")

def main():

    streamer = AudioStreamer(
        sample_rate=16000,
        frame_duration_ms=30
    )

    suppressor = NoiseSuppressor(
        sample_rate=16000
    )

    try:

        streamer.start()

        print("Listening... (Noise Suppression ACTIVE)")
        print("Press Ctrl+C to stop.")

        while True:

            frame = streamer.get_frame()

            if frame:

                clean_frame = suppressor.process(frame)

                print(f"Processed: {len(clean_frame)} bytes (Noise Reduced)")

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