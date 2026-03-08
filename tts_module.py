from gtts import gTTS
from pygame import mixer
import os
import random
import string


class TTSModule:

    def __init__(self):
        mixer.init()
        print("[TTS] Engine Initialized.")


    def speak(self, text):

        try:

            random_name = ''.join(
                random.choices(string.ascii_letters, k=5)
            )

            filename = f"voice_{random_name}.mp3"

            tts = gTTS(
                text=text,
                lang='en',
                slow=False
            )

            tts.save(filename)

            mixer.music.load(filename)
            mixer.music.play()

            while mixer.music.get_busy():
                pass

            os.remove(filename)

        except Exception as e:
            print(f"[TTS] Error: {e}")