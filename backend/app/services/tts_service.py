from typing import Any, AsyncIterator

from app.core.config import settings
from app.core.openai_client import get_openai_client


class TTSService:
    """Text-to-speech service backed by OpenAI speech models."""

    EMOTION_VOICE_MAP = {
        "neutral": "alloy",
        "happy": "nova",
        "excited": "shimmer",
        "sad": "sage",
        "concerned": "verse",
    }
    EMOTION_INSTRUCTIONS = {
        "neutral": "Speak naturally, clearly, and conversationally.",
        "happy": "Speak warmly with a light, friendly smile in the tone.",
        "excited": "Speak with energetic but controlled enthusiasm.",
        "sad": "Speak gently and calmly with a compassionate tone.",
        "concerned": "Speak clearly and reassuringly with focused care.",
    }

    @staticmethod
    async def synthesize(
        text: str,
        voice: str = "default",
    ) -> dict[str, Any]:
        """Convert text into speech bytes."""
        audio = bytearray()
        async for chunk in TTSService.stream_synthesize(text, voice):
            audio.extend(chunk)

        return {
            "success": True,
            "voice": voice,
            "audio_url": None,
            "audio_bytes": bytes(audio),
            "provider": "openai",
            "model": settings.OPENAI_TTS_MODEL,
        }

    @staticmethod
    async def stream_synthesize(
        text: str,
        voice: str = "default",
    ) -> AsyncIterator[bytes]:
        """Yield audio bytes as they arrive from OpenAI."""
        client = get_openai_client()
        selected_voice = settings.OPENAI_TTS_VOICE if voice == "default" else voice
        selected_voice = TTSService.EMOTION_VOICE_MAP.get(selected_voice, selected_voice)
        request = {
            "model": settings.OPENAI_TTS_MODEL,
            "voice": selected_voice,
            "input": text,
            "response_format": "mp3",
        }
        if settings.OPENAI_TTS_MODEL.startswith("gpt-4o"):
            request["instructions"] = TTSService.EMOTION_INSTRUCTIONS.get(
                voice,
                TTSService.EMOTION_INSTRUCTIONS["neutral"],
            )

        async with client.audio.speech.with_streaming_response.create(
            **request,
        ) as response:
            async for chunk in response.iter_bytes(chunk_size=4096):
                if chunk:
                    yield chunk
