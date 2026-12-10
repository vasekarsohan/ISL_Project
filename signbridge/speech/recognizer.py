"""Record microphone audio and recognize English speech."""


def get_microphones():
    """Return available microphone devices."""
    import sounddevice as sd

    devices = sd.query_devices()
    microphones = []

    for index, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            microphones.append({
                "index": index,
                "name": device["name"]
            })

    return microphones


def recognize_speech(duration=5, language="en-IN", device=None):
    """
    Record audio from the microphone and convert it into text.

    duration: Recording duration in seconds.
    language: Recognition language, default Indian English.
    device: Optional microphone device index.
    """

    try:
        import sounddevice as sd
        import speech_recognition as sr
    except ImportError as error:
        return {
            "success": False,
            "text": "",
            "error": f"Microphone dependencies are unavailable: {error}",
        }

    try:
        sample_rate = 16000

        print(f"Listening for {duration} seconds...")

        recording = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            device=device
        )

        sd.wait()

        audio_bytes = recording.tobytes()

        audio = sr.AudioData(
            audio_bytes,
            sample_rate,
            2
        )

        recognizer = sr.Recognizer()

        text = recognizer.recognize_google(
            audio,
            language=language
        )

        return {
            "success": True,
            "text": text.strip(),
            "error": None
        }

    except sr.UnknownValueError:
        return {
            "success": False,
            "text": "",
            "error": "Speech was not clear. Please speak again."
        }

    except sr.RequestError:
        return {
            "success": False,
            "text": "",
            "error": "Speech recognition service unavailable. Check your internet connection."
        }

    except Exception as e:
        return {
            "success": False,
            "text": "",
            "error": str(e)
        }
