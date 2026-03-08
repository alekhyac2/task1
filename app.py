import streamlit as st
import os
import asyncio
import edge_tts
import tempfile
from dotenv import load_dotenv
from openai import OpenAI
import openai
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# 1. CONFIGURATION & SETUP
# ==========================================
load_dotenv()

# --- API Keys ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
    GROQ_API_KEY = None  # No valid key

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# treat our specific placeholder value as missing; avoid accidentally
# discarding a legitimate key that happens to contain the substring "your".
if not OPENAI_API_KEY or OPENAI_API_KEY.strip() == "sk-your_actual_openai_key_here":
    OPENAI_API_KEY = None  # No valid key 

# ==========================================
# 2. CORE LOGIC CLASSES
# ==========================================

# --- TTS Function (Stand-alone for async) ---
async def generate_tts_audio(text, output_file):
    communicate = edge_tts.Communicate(text, "en-US-AriaNeural")
    await communicate.save(output_file)

# --- RAG Engine Class ---
class RAGEngine:
    def __init__(self):
        self.has_api = GROQ_API_KEY is not None and GROQ_API_KEY != "gsk_your_actual_groq_key_here"
        # record whether an OpenAI key is available (possibly used as fallback)
        self.has_openai = OPENAI_API_KEY is not None

        if self.has_api:
            try:
                self.llm = ChatOpenAI(
                    api_key=GROQ_API_KEY,
                    base_url="https://api.groq.com/openai/v1",
                    model="llama-3.1-8b-instant",
                    temperature=0.7  # More natural responses
                )

                self.prompt = ChatPromptTemplate.from_template(
                    "You are a helpful, knowledgeable voice assistant with access to device information.\n"
                    "Use the following context to answer questions accurately:\n{context}\n\n"
                    "Guidelines:\n"
                    "- Be conversational and friendly\n"
                    "- Provide detailed, helpful answers\n"
                    "- If the question is not covered by the context, use your general knowledge\n"
                    "- Keep responses concise but informative\n\n"
                    "Question: {question}\n"
                    "Answer:"
                )
                self.chain = self.prompt | self.llm | StrOutputParser()
            except Exception as e:
                print(f"API initialization failed: {e}")
                self.has_api = False
        else:
            if not self.has_openai:
                print("Running in demo mode - no API key configured")
            else:
                print("Groq API unavailable; will fall back to OpenAI for general queries.")

        # if we don't have Groq API but do have OpenAI key, configure openai
        if not self.has_api and OPENAI_API_KEY:
            openai.api_key = OPENAI_API_KEY


        # Enhanced Knowledge Base with comprehensive device information
        self.knowledge_base = [
            "The warranty period for the X100 device is 2 years from the date of purchase.",
            "To reset the device, hold the power button for 10 seconds until you see the reset light blink.",
            "The device supports both WiFi and Bluetooth connections. WiFi works on 2.4GHz and 5GHz bands.",
            "Battery life is approximately 8 hours on continuous use, or up to 2 weeks in standby mode.",
            "The device comes with a USB-C charging cable and a quick start guide.",
            "Software updates are available through the companion app or the device settings menu.",
            "The device has a built-in microphone and speaker for voice commands.",
            "Supported audio formats include MP3, WAV, and AAC files.",
            "The device is compatible with both Android and iOS devices via Bluetooth.",
            "Troubleshooting: If the device won't turn on, try charging it for at least 30 minutes first.",
            "Setup instructions: Unbox the device, connect the power cable, and follow the app setup wizard.",
            "Voice commands work best in quiet environments with clear pronunciation.",
            "The device supports multiple languages including English, Spanish, and French.",
            "Privacy features include local processing and optional cloud sync.",
            "Customer support is available 24/7 through the companion app or website."
        ]

    def get_response(self, query):
        # if Groq API available use RAG chain
        if self.has_api:
            try:
                context = "\n".join(self.knowledge_base)
                return self.chain.invoke({"context": context, "question": query})
            except Exception as e:
                print(f"API call failed: {e}")
                return self._get_demo_response(query)
        # if no Groq but OpenAI key present, delegate to OpenAI for general questions
        elif OPENAI_API_KEY:
            try:
                # use the new OpenAI client interface (>=1.0.0)
                client = OpenAI(api_key=OPENAI_API_KEY)
                resp = client.responses.create(
                    model="gpt-4o-mini",
                    input=query,
                    temperature=0.7,
                    max_output_tokens=200
                )
                # resp.output_text is a convenience property returning the text
                return resp.output_text.strip()
            except Exception as e:
                print(f"OpenAI call failed: {e}")
                return self._get_demo_response(query)
        else:
            # no API keys; attempt wikipedia lookup for general queries
            try:
                import wikipedia
                wiki_summary = wikipedia.summary(query, sentences=2)
                return wiki_summary
            except Exception:
                return self._get_demo_response(query)

    def _get_demo_response(self, query):
        """Enhanced demo responses for various types of questions"""
        query_lower = query.lower().strip()

        # Greetings (match whole words only)
        words = query_lower.replace("?", "").replace("!", "").split()
        if any(w in ["hello", "hi", "hey", "good", "goodmorning", "goodafternoon", "goodevening"] for w in words):
            return "Hello! I'm your voice assistant. I'm here to help you with information about your X100 device. What would you like to know?"

        # Device information
        elif any(word in query_lower for word in ["warranty", "guarantee"]):
            return "The X100 device comes with a 2-year warranty from the date of purchase. This covers manufacturing defects and hardware issues."

        elif any(word in query_lower for word in ["reset", "restart"]):
            return "To reset your X100 device: Hold the power button for 10 seconds until you see the reset light start blinking. The device will restart automatically."

        elif any(word in query_lower for word in ["battery", "power", "charge"]):
            return "The X100 device offers excellent battery life - approximately 8 hours of continuous use, or up to 2 weeks in standby mode. Use the included USB-C cable for charging."

        elif any(word in query_lower for word in ["wifi", "bluetooth", "connect"]):
            return "Your X100 device supports both WiFi (2.4GHz and 5GHz bands) and Bluetooth connections. It's compatible with Android and iOS devices."

        elif any(word in query_lower for word in ["setup", "install", "start"]):
            return "To set up your X100 device: 1) Unbox the device, 2) Connect the USB-C power cable, 3) Download the companion app, 4) Follow the in-app setup wizard."

        elif any(word in query_lower for word in ["troubleshoot", "problem", "issue", "not working"]):
            return "Common troubleshooting steps: 1) Ensure the device is charged (try charging for 30 minutes), 2) Check WiFi/Bluetooth connections, 3) Try resetting the device, 4) Update the software through the companion app."

        elif any(word in query_lower for word in ["update", "software", "firmware"]):
            return "Software updates for your X100 device are available through the companion app. Go to Settings > Updates to check for and install the latest version."

        elif any(word in query_lower for word in ["audio", "sound", "music", "formats"]):
            return "Your X100 device supports multiple audio formats including MP3, WAV, and AAC files. It has built-in speakers and microphone for voice commands."

        elif any(word in query_lower for word in ["language", "languages"]):
            return "The X100 device supports multiple languages including English, Spanish, and French. You can change the language in the device settings."

        elif any(word in query_lower for word in ["privacy", "security", "data"]):
            return "Your X100 device includes privacy features like local processing options and optional cloud sync. All voice data is processed securely."

        elif any(word in query_lower for word in ["support", "help", "contact"]):
            return "Customer support for your X100 device is available 24/7 through the companion app or our website. You can also check the included quick start guide."

        elif any(word in query_lower for word in ["voice", "microphone", "speak"]):
            return "Voice commands work best in quiet environments with clear pronunciation. Make sure you're within 3 feet of the device and speak naturally."

        # General questions about the assistant or unrelated topics
        elif any(word in query_lower for word in ["how are you", "how do you do"]):
            return "I'm doing well, thank you for asking! I'm here and ready to help you with your X100 device. How can I assist you today?"

        elif any(word in query_lower for word in ["thank you", "thanks"]):
            return "You're welcome! I'm glad I could help. Feel free to ask me anything else about your X100 device."

        elif any(word in query_lower for word in ["bye", "goodbye", "see you"]):
            return "Goodbye! Have a great day. Your X100 device is always here when you need it."

        # General technology / ML queries
        elif any(word in query_lower for word in ["machine learning", "ml", "ai", "artificial intelligence", "computer"]):
            return "I'm primarily focused on the X100 device. For general machine learning or AI topics, try searching online or asking a specialist."

        # Default response for unrecognized questions
        else:
            # Try to provide a helpful response based on keywords
            keywords = {
                "battery": "For battery issues, try charging the device for at least 30 minutes before use.",
                "charging": "Use the original charger that came with your device for best results.",
                "screen": "If the screen is not responding, try restarting the device or checking the connections.",
                "sound": "For audio issues, check the volume settings and ensure headphones are properly connected if using them.",
                "light": "The indicator light shows device status - solid green means ready, blinking means processing.",
                "manual": "You can find the user manual in the device box or download it from our website.",
                "setup": "To set up your device, follow the quick start guide that came with it.",
                "password": "For security questions, please contact our support team directly.",
                "problem": "I'm sorry you're experiencing issues. Try resetting the device first. If that doesn't help, please contact our support team.",
                "update": "To update your device software, connect it to the internet and go to Settings > System > Update.",
                "help": "I can help you with device setup, troubleshooting, warranty information, and general questions. What would you like to know?",
                "thank": "You're welcome! Is there anything else I can help you with?",
                "bye": "Goodbye! Have a great day!",
                "time": f"Current time is {__import__('datetime').datetime.now().strftime('%I:%M %p')} on {__import__('datetime').datetime.now().strftime('%A, %B %d, %Y')}.",
                "weather": "I'm sorry, I don't have access to current weather information. You can check a weather app or website for the latest forecast.",
            }

            for keyword, response in keywords.items():
                if keyword in query_lower:
                    return response

            # Final fallback - be helpful and engaging
            return f"I understand you're asking about '{query}'. While I'm running in demo mode, I can help with device support, basic calculations, and general questions. Try asking about warranty, setup, troubleshooting, or say 'help' to see what I can do!"
            keywords = {
                "battery": "For battery issues, try charging the device for at least 30 minutes before use.",
                "charging": "Use the original charger that came with your device for best results.",
                "screen": "If the screen is not responding, try restarting the device or checking the connections.",
                "sound": "For audio issues, check the volume settings and ensure headphones are properly connected if using them.",
                "light": "The indicator light shows device status - solid green means ready, blinking means processing.",
                "manual": "You can find the user manual in the device box or download it from our website.",
                "setup": "To set up your device, follow the quick start guide that came with it.",
                "password": "For security questions, please contact our support team directly.",
            }

            for keyword, response in keywords.items():
                if keyword in query_lower:
                    return response

            # Final fallback - be helpful and engaging
            return f"I understand you're asking about '{query}'. While I'm running in demo mode, I can help with device support, basic calculations, and general questions. Try asking about warranty, setup, troubleshooting, or say 'help' to see what I can do!"

# --- STT Client ---
try:
    from asr_transcriber import ASRTranscriber
    stt_client = ASRTranscriber(sample_rate=16000)
    stt_available = True
    print("Local STT (Vosk) loaded successfully - no API key required!")
except Exception as e:
    print(f" Local STT failed to load: {e}")
    stt_client = None
    stt_available = False

def main():
    st.set_page_config(page_title="Voice AI Assistant", page_icon="🤖")
    
    st.title("🤖 Voice AI Assistant")
    st.markdown("### Powered by Groq (Llama 3.1) & Edge-TTS")

    # Initialize Session State for Chat History
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Cache the RAG Engine so it doesn't reload every interaction
    @st.cache_resource
    def load_rag_engine():
        with st.spinner("Loading AI Models..."):
            return RAGEngine()

    rag_engine = load_rag_engine()

    # --- Sidebar for Settings ---
    with st.sidebar:
        st.header("Settings")

        # API Status Indicator
        if rag_engine.has_api and stt_available:
            st.success("✅ Full AI Mode: Voice + Text")
        elif rag_engine.has_api:
            st.warning("⚠️ Text Mode Only: Voice needs API key")
        elif rag_engine.has_openai:
            st.success("✅ Text Mode: using OpenAI fallback for general queries")
        else:
            st.info("ℹ️ Demo Mode: Limited responses")

        st.markdown("---")

        # Option to type or speak
        input_mode = st.radio("Input Mode", ["Voice 🎤", "Text ⌨️"], horizontal=True)
        st.markdown("---")
        st.write("### Chat History")
        # Display previous messages in sidebar
        for msg in st.session_state.messages[-5:]:  # Show last 5 messages
            if msg["role"] == "user":
                st.write(f"👤: {msg['content'][:50]}...")
            else:
                st.write(f"🤖: {msg['content'][:50]}...")

    # --- Main Interaction Area ---

    # 1. INPUT HANDLING
    user_input = None

    if input_mode == "Text ⌨️":
        user_input = st.chat_input("Type your message here...")
        
    else: # Voice Mode
        if stt_available:
            st.info("Click the microphone icon below to record.")
            # Streamlit Audio Widget
            audio_bytes = st.audio_input("Record your query")

            if audio_bytes:
                # Transcribe using local Vosk ASR (no API required!)
                with st.spinner("Transcribing with local AI..."):
                    try:
                        # Use the local ASR transcriber directly with audio bytes
                        result = stt_client.process(audio_bytes.getvalue())

                        if result and result.get("transcription"):
                            user_input = result["transcription"].strip()
                            if user_input:  # Only proceed if we got actual text
                                st.success(f"🎤 Heard: '{user_input}'")
                            else:
                                st.warning("🎤 No speech detected. Please speak clearly and try again.")
                                user_input = None
                        else:
                            st.warning("🎤 Could not transcribe audio. Please speak clearly and try again.")
                            user_input = None

                    except Exception as e:
                        st.error(f"❌ Local transcription failed: {str(e)}")
                        st.info("💡 Try using Text Mode instead, or check that your microphone is working.")
                        user_input = None
        else:
            st.error("🎤 **Voice Input Unavailable**")
            st.warning("Local speech recognition failed to load. This might be due to missing model files.")
            st.info("**Troubleshooting:**\n- Ensure the 'model' folder exists with Kaldi model files\n- Check that Vosk library is properly installed\n- Try restarting the app")
            st.success("✅ **Text Mode Works!** Switch to Text Mode above to continue chatting.")

    # 2. PROCESS & RESPOND
    if user_input:
        # Display User Message
        st.chat_message("user").markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Generate Response
        with st.spinner("Thinking..."):
            try:
                bot_response = rag_engine.get_response(user_input)
            except Exception as e:
                bot_response = f"Error generating response: {e}"

        # Display Bot Text Response
        st.chat_message("assistant").markdown(bot_response)
        st.session_state.messages.append({"role": "assistant", "content": bot_response})

        # Generate TTS Audio
        with st.spinner("Generating Voice..."):
            tts_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            try:
                asyncio.run(generate_tts_audio(bot_response, tts_file.name))
                
                # Play Audio in Streamlit
                st.audio(tts_file.name, format="audio/mp3")
            except Exception as e:
                st.error(f"TTS Error: {e}")

if __name__ == "__main__":
    main()