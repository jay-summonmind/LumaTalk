import shutil
import subprocess
import time
from typing import Any, AsyncIterator

from app.core.config import settings
from app.core.openai_client import get_openai_client


class TTSService:
    """Text-to-speech service backed by OpenAI speech models."""

    EMOTION_INSTRUCTIONS = {
        "neutral": (
            "Use a consistent natural female voice. Speak clearly and conversationally "
            "with smooth pacing, short human pauses only at punctuation, and no long gaps."
        ),
        "happy": (
            "Use a consistent natural female voice. Speak warmly with a light smile, "
            "smooth pacing, short human pauses only at punctuation, and no long gaps."
        ),
        "excited": (
            "Use a consistent natural female voice. Speak with controlled enthusiasm, "
            "smooth pacing, short human pauses only at punctuation, and no long gaps."
        ),
        "sad": (
            "Use a consistent natural female voice. Speak gently and calmly with smooth "
            "pacing, short human pauses only at punctuation, and no long gaps."
        ),
        "concerned": (
            "Use a consistent natural female voice. Speak clearly and reassuringly with "
            "smooth pacing, short human pauses only at punctuation, and no long gaps."
        ),
    }

    @staticmethod
    def trim_silence(audio_data: bytes) -> tuple[bytes, dict[str, Any]]:
        """Remove leading/trailing TTS silence without touching speech internals."""
        started = time.perf_counter()
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not audio_data:
            return audio_data, {
                "success": False,
                "elapsed_ms": 0,
                "reason": "ffmpeg_missing_or_empty_audio",
            }

        try:
            result = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    "pipe:0",
                    "-af",
                    (
                        "silenceremove="
                        "start_periods=1:start_duration=0.025:start_threshold=-46dB:"
                        "stop_periods=1:stop_duration=0.055:stop_threshold=-46dB"
                    ),
                    "-codec:a",
                    "libmp3lame",
                    "-q:a",
                    "2",
                    "-f",
                    "mp3",
                    "pipe:1",
                ],
                input=audio_data,
                capture_output=True,
                timeout=8,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return audio_data, {
                "success": False,
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                "reason": str(error),
            }

        if result.returncode != 0 or not result.stdout:
            return audio_data, {
                "success": False,
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                "reason": result.stderr.decode("utf-8", "ignore")[:180],
            }

        return result.stdout, {
            "success": True,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "input_bytes": len(audio_data),
            "output_bytes": len(result.stdout),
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
        selected_voice = settings.OPENAI_TTS_VOICE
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
