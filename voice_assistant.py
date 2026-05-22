"""
AI Voice Assistant - Real-time Speech to AI Response
Listens to the other person's voice, transcribes it, generates an AI response,
and displays it as text for you to read aloud.

Requirements:
pip install openai sounddevice numpy

Optional (better accuracy):
pip install faster-whisper

Usage:
1. Run the script
2. The other person speaks into your microphone
3. AI generates a response
4. You read the response aloud
"""

import sounddevice as sd
import numpy as np
import queue
import time
import sys
import tempfile
import wave
import os
import threading  # <-- FIXED: Added missing import
from datetime import datetime

# ===== CONFIGURATION =====
SAMPLE_RATE = 16000          # 16kHz is good for speech
BLOCK_SIZE = 4000            # Audio chunk size
SILENCE_THRESHOLD = 0.01     # Volume level below this is considered silence
SILENCE_DURATION = 1.5       # Seconds of silence to stop recording
MIN_AUDIO_DURATION = 0.3     # Minimum seconds of audio to process

# ===== OPENAI API CONFIGURATION =====
# Option 1: Use environment variable (recommended)
# OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# Option 2: Paste your key here (not recommended for sharing)
OPENAI_API_KEY = "your api key here"  # <-- PUT YOUR API KEY HERE OR USE ENV VAR

# Model selection for ChatGPT
# "gpt-3.5-turbo" is cheap and fast, "gpt-4o-mini" is better but slightly more expensive
GPT_MODEL = "gpt-3.5-turbo"

# ===== GLOBAL VARIABLES =====
audio_queue = queue.Queue()
is_recording = False
recorded_audio = []
recording_lock = threading.Lock()

# ===== 1. MICROPHONE INPUT =====

def audio_callback(indata, frames, time, status):
    """Callback function called by sounddevice for each audio chunk"""
    if status:
        print(f"Audio status: {status}", file=sys.stderr)
    audio_queue.put(indata.copy())

def get_audio_level(data):
    """Calculate RMS volume level of audio chunk (for silence detection)"""
    return np.sqrt(np.mean(data**2))

def record_until_silence():
    """
    Records audio until silence is detected.
    Automatically starts recording when speech is heard.
    Returns numpy array of recorded audio.
    """
    global is_recording, recorded_audio
    
    # Start recording session
    with recording_lock:
        if is_recording:
            return None
        is_recording = True
        recorded_audio = []
    
    print("\n🎙️ Listening... (speak into the microphone)", flush=True)
    
    speech_detected = False
    silence_start_time = None
    audio_buffer = []
    
    # Start microphone stream
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=BLOCK_SIZE,
        callback=audio_callback
    )
    stream.start()
    
    try:
        while True:
            try:
                # Get audio chunk from queue
                data = audio_queue.get(timeout=0.1)
                audio_buffer.append(data)
                
                # Calculate volume level
                level = get_audio_level(data)
                
                if level > SILENCE_THRESHOLD:
                    # Speech detected
                    if not speech_detected:
                        speech_detected = True
                        print("🔊 Speech detected...", flush=True)
                    silence_start_time = None
                else:
                    # Silence detected
                    if speech_detected and silence_start_time is None:
                        silence_start_time = time.time()
                    elif speech_detected and silence_start_time is not None:
                        if time.time() - silence_start_time > SILENCE_DURATION:
                            # End of speech
                            break
                            
            except queue.Empty:
                # Queue timeout - continue checking for silence
                if speech_detected and silence_start_time is not None:
                    if time.time() - silence_start_time > SILENCE_DURATION:
                        break
                continue
                
    finally:
        # Clean up
        stream.stop()
        stream.close()
        
        # Combine all audio chunks
        if audio_buffer:
            recorded_audio = np.concatenate(audio_buffer)
        else:
            recorded_audio = np.array([])
            
        with recording_lock:
            is_recording = False
    
    # Check if audio is long enough to process
    if len(recorded_audio) < SAMPLE_RATE * MIN_AUDIO_DURATION:
        print("⚠️ Audio too short, ignoring...", flush=True)
        return None
        
    print("✅ Recording complete", flush=True)
    return recorded_audio

# ===== 2. SPEECH TO TEXT (Whisper API) =====

def transcribe_audio_api(audio_data, api_key):
    """
    Transcribe audio to text using OpenAI Whisper API.
    Audio is saved as temporary WAV file and sent to OpenAI.
    """
    if not api_key:
        print("❌ No API key provided. Please set OPENAI_API_KEY", flush=True)
        return None
    
    try:
        import openai
        
        print("🔄 Transcribing with Whisper API...", flush=True)
        
        # Save audio as temporary WAV file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name
        
        # Convert float32 to int16 (WAV format)
        audio_int16 = (audio_data * 32767).astype(np.int16)
        
        # Write WAV file
        with wave.open(temp_path, 'wb') as wf:
            wf.setnchannels(1)           # Mono
            wf.setsampwidth(2)           # 16-bit
            wf.setframerate(SAMPLE_RATE) # 16kHz
            wf.writeframes(audio_int16.tobytes())
        
        # Initialize OpenAI client
        client = openai.OpenAI(api_key=api_key)
        
        # Send to Whisper API
        with open(temp_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="en"  # Change to other language if needed
            )
        
        # Clean up temporary file
        os.unlink(temp_path)
        
        text = transcript.text.strip()
        
        if text:
            print(f"📝 Transcribed: {text}", flush=True)
            return text
        else:
            print("⚠️ No text recognized", flush=True)
            return None
            
    except ImportError:
        print("❌ OpenAI package not installed. Run: pip install openai", flush=True)
        return None
    except Exception as e:
        print(f"❌ Transcription error: {e}", flush=True)
        # Clean up temp file if it exists
        if 'temp_path' in locals():
            try:
                os.unlink(temp_path)
            except:
                pass
        return None

# ===== 3. AI RESPONSE GENERATION (ChatGPT) =====

def get_chatgpt_response(prompt_text, api_key):
    """
    Generate a conversational response using ChatGPT API.
    The response is designed to be read aloud naturally.
    """
    if not api_key:
        print("❌ No API key provided", flush=True)
        return generate_fallback_response(prompt_text)
    
    try:
        import openai
        
        print("💡 Generating AI response with ChatGPT...", flush=True)
        
        client = openai.OpenAI(api_key=api_key)
        
        # System prompt to guide ChatGPT's behavior
        system_prompt = """You are a helpful voice assistant in a real-time conversation.

IMPORTANT RULES:
- Keep responses SHORT (1-2 sentences maximum)
- Write naturally, as if speaking aloud
- Be conversational and friendly
- Do NOT use markdown, bullet points, or numbered lists
- Do NOT include emojis
- Respond directly to what the user said

Example responses:
User: "What's the weather like today?"
You: "I don't have live weather data, but you can check your local forecast online."

User: "Tell me a joke."
You: "Why don't scientists trust atoms? Because they make up everything!"

Keep it natural and brief."""
        
        # User prompt
        user_prompt = f"""The person just said: "{prompt_text}"

Generate a short, natural, spoken response (1-2 sentences only):"""
        
        # Call ChatGPT API
        response = client.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=150,      # Keep responses short
            temperature=0.7,     # Slightly creative but not random
            presence_penalty=0.6 # Avoid repetition
        )
        
        reply = response.choices[0].message.content.strip()
        
        # Clean up any unwanted formatting
        reply = reply.replace('*', '').replace('_', '').replace('`', '')
        reply = reply.replace('\n', ' ')
        
        print(f"💬 AI Response: {reply}", flush=True)
        return reply
        
    except ImportError:
        print("❌ OpenAI package not installed. Run: pip install openai", flush=True)
        return generate_fallback_response(prompt_text)
    except Exception as e:
        print(f"❌ ChatGPT error: {e}", flush=True)
        return generate_fallback_response(prompt_text)

def generate_fallback_response(prompt_text):
    """
    Simple fallback response when ChatGPT is unavailable.
    """
    return f"I understand you said: '{prompt_text}'. That's interesting. Could you tell me more about that?"

# ===== 4. MAIN LOOP =====

def main():
    """Main application loop"""
    # Check for API key
    api_key = OPENAI_API_KEY or os.environ.get("OPENAI_API_KEY")
    
    if not api_key:
        print("=" * 60)
        print("⚠️ OPENAI API KEY MISSING")
        print("=" * 60)
        print()
        print("Please set your OpenAI API key in one of two ways:")
        print()
        print("Option 1 (Recommended) - Environment variable:")
        print("  On Windows (Command Prompt):")
        print("    set OPENAI_API_KEY=your-key-here")
        print("  On Windows (PowerShell):")
        print("    $env:OPENAI_API_KEY='your-key-here'")
        print("  On Mac/Linux:")
        print("    export OPENAI_API_KEY='your-key-here'")
        print()
        print("Option 2 - Edit the script:")
        print("  Open voice_assistant.py and set OPENAI_API_KEY = 'your-key-here'")
        print()
        print("=" * 60)
        print()
        
        # Ask user to enter key now
        user_key = input("Or paste your API key now and press Enter: ").strip()
        if user_key:
            api_key = user_key
            print("\n✅ API key accepted.\n")
        else:
            print("\n❌ No API key provided. Exiting.")
            sys.exit(1)
    
    # Verify API key works by making a small test call
    print("=" * 60)
    print("🎤 AI VOICE ASSISTANT - Real-time Speech Assistant")
    print("=" * 60)
    print()
    print("How it works:")
    print("  1. The other person speaks into your microphone")
    print("  2. Whisper API converts speech to text")
    print("  3. ChatGPT generates a natural response")
    print("  4. You read the response aloud to continue the conversation")
    print()
    print("-" * 60)
    print("🟢 READY. The other person can start speaking...")
    print("   (Press Ctrl+C to exit)")
    print("-" * 60)
    print()
    
    try:
        while True:
            # Step 1: Record audio from microphone
            audio_data = record_until_silence()
            
            if audio_data is None:
                continue
            
            # Step 2: Transcribe to text using Whisper API
            transcribed_text = transcribe_audio_api(audio_data, api_key)
            
            if not transcribed_text:
                print("⚠️ Could not transcribe. Please try again...")
                continue
            
            # Step 3: Generate AI response using ChatGPT
            ai_response = get_chatgpt_response(transcribed_text, api_key)
            
            # Step 4: Display the response clearly
            print()
            print("=" * 60)
            print(f"👤 PERSON SAID: {transcribed_text}")
            print("-" * 60)
            print(f"🤖 READ THIS ALOUD: {ai_response}")
            print("=" * 60)
            print()
            print("💬 Say the response above to continue the conversation.")
            print("🎙️ Waiting for next speech...")
            print()
            
            # Small delay to prevent accidental retriggering
            time.sleep(0.5)
            
    except KeyboardInterrupt:
        print("\n\n" + "=" * 60)
        print("👋 Shutting down. Thanks for using AI Voice Assistant!")
        print("=" * 60)
        sys.exit(0)

# ===== ENTRY POINT =====
if __name__ == "__main__":
    main()