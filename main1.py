import time
from audio_streamer import AudioStreamer

print("Script started...")

def main():

    streamer = AudioStreamer(
        sample_rate=16000,
        frame_duration_ms=30
    )

    try:

        streamer.start()

        print("Listening... Speak into your microphone.")
        print("Press Ctrl+C to stop.")

        while True:

            frame = streamer.get_frame()

            if frame:
                print(f"Received audio chunk: {len(frame)} bytes")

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