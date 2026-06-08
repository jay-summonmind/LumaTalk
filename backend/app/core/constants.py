"""
Application Constants

Central place for:
- Status values
- Events
- Providers
- Emotions
- Defaults
"""


# ==================================================
# APPLICATION
# ==================================================

APP_NAME = "LumaTalk"


# ==================================================
# SESSION
# ==================================================

SESSION_CREATED = "created"
SESSION_ACTIVE = "active"
SESSION_CLOSED = "closed"


# ==================================================
# HEALTH
# ==================================================

STATUS_ONLINE = "online"
STATUS_OFFLINE = "offline"


# ==================================================
# VOICE
# ==================================================

VOICE_LISTENING = "listening"
VOICE_STOPPED = "stopped"


# ==================================================
# EMOTIONS
# ==================================================

EMOTION_NEUTRAL = "neutral"
EMOTION_HAPPY = "happy"
EMOTION_EXCITED = "excited"
EMOTION_SAD = "sad"
EMOTION_ANGRY = "angry"

SUPPORTED_EMOTIONS = [
    EMOTION_NEUTRAL,
    EMOTION_HAPPY,
    EMOTION_EXCITED,
    EMOTION_SAD,
    EMOTION_ANGRY,
]


# ==================================================
# STT PROVIDERS
# ==================================================

STT_DEEPGRAM = "deepgram"
STT_OPENAI = "openai"


# ==================================================
# LLM PROVIDERS
# ==================================================

LLM_OPENAI = "openai"
LLM_GPT5 = "gpt-5"
LLM_GPT4O = "gpt-4o"


# ==================================================
# TTS PROVIDERS
# ==================================================

TTS_CARTESIA = "cartesia"
TTS_ELEVENLABS = "elevenlabs"
TTS_OPENAI = "openai"


# ==================================================
# AVATAR PROVIDERS
# ==================================================

AVATAR_MUSETALK = "musetalk"
AVATAR_LIVEPORTRAIT = "liveportrait"


# ==================================================
# WEBSOCKET EVENTS
# ==================================================

EVENT_CONNECTED = "connected"
EVENT_DISCONNECTED = "disconnected"

EVENT_SESSION_CREATED = "session_created"

EVENT_TRANSCRIPTION = "transcription"

EVENT_LLM_RESPONSE = "llm_response"

EVENT_TTS_STARTED = "tts_started"
EVENT_TTS_COMPLETED = "tts_completed"

EVENT_AVATAR_STARTED = "avatar_started"
EVENT_AVATAR_COMPLETED = "avatar_completed"

EVENT_ERROR = "error"


# ==================================================
# DEFAULTS
# ==================================================

DEFAULT_LANGUAGE = "en"
DEFAULT_VOICE = "default"
DEFAULT_AVATAR = "default"
DEFAULT_SAMPLE_RATE = 16000