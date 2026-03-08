import time
import sounddevice as sd
from audio_streamer import AudioStreamer
from noise_suppressor import NoiseSuppressor
from vad_detector import VADDetector
from asr_transcriber import ASRTranscriber
from rag_module import RAGSystem
from tts_module import TTSModule

print("--- VAANI-RAKSHA: VOICE ASSISTANT STARTING ---")

def main():
    # 1. Initialize all modules
    # We use a try-except block to catch initialization errors immediately
    try:
        print("Loading AI Models... Please wait.")
        streamer = AudioStreamer(sample_rate=16000, frame_duration_ms=32)
        suppressor = NoiseSuppressor(sample_rate=16000)
        vad = VADDetector(threshold=0.02)
        asr = ASRTranscriber(sample_rate=16000)
        rag = RAGSystem()
        tts = TTSModule()
        print("Models Loaded Successfully.")
        
    except Exception as e:
        print(f"Failed to load modules: {e}")
        return

    # State variables
    audio_buffer = []
    is_speaking = False
    silence_counter = 0
    # Calculate silence limit: 45 frames * 32ms = ~1.5 seconds of silence to trigger processing
    silence_limit = 45 

    print("\n[System Ready] I am listening. Speak into your microphone.")
    print("Press Ctrl+C to stop the program.")

    try:
        streamer.start()

        while True:
            frame = streamer.get_frame()

            if frame:
                # 2. Clean the audio (Noise Suppression)
                clean_frame = suppressor.process(frame)

                # 3. Check if user is speaking (Voice Activity Detection)
                if vad.is_speech(clean_frame, sample_rate=streamer.get_sample_rate()):
                    is_speaking = True
                    silence_counter = 0
                    audio_buffer.append(clean_frame)

                else:
                    # If we were speaking but now it's silent
                    if is_speaking:
                        audio_buffer.append(clean_frame)
                        silence_counter += 1

                        # If silence lasts long enough, assume sentence is finished
                        if silence_counter > silence_limit:
                            
                            # Process only if we have enough audio data (avoid empty triggers)
                            if len(audio_buffer) > 15:
                                full_audio = b''.join(audio_buffer)

                                print("\n[Processing] Transcribing your voice...")
                                result = asr.process(full_audio)

                                if result:
                                    user_text = result.get('transcription', '')
                                    
                                    # Only proceed if text is not empty
                                    if user_text and user_text.strip():
                                        print(f"👤 You: {user_text}")

                                        # 4. Generate AI Response
                                        print("🤖 AI Thinking...")
                                        ai_response = rag.generate_response(user_text)
                                        print(f"🤖 AI: {ai_response}")

                                        # 5. Speak the Response (Audio Output)
                                        tts.speak(ai_response)
                                        print("-" * 40)
                                    else:
                                        print("[System] Heard silence or empty text. Listening again...")

                            # Reset buffer and state
                            audio_buffer = []
                            is_speaking = False
                            silence_counter = 0

            # Small sleep to prevent CPU overuse
            time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n\n[System] Stopping... Goodbye!")

    except Exception as e:
        print(f"\n[Error] An unexpected error occurred: {e}")

    finally:
        streamer.stop()

if __name__ == "__main__":
    main()