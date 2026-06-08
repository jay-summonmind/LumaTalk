from io import BytesIO
from typing import Any

from app.core.config import settings
from app.core.openai_client import get_openai_client


class STTService:
    """Speech-to-text service backed by OpenAI transcription models."""

    @staticmethod
    async def transcribe(
        audio_data: bytes,
        filename: str = "audio.webm",
        content_type: str = "audio/webm",
    ) -> dict[str, Any]:
        """Convert a completed audio clip into text."""
        if not audio_data:
            return {
                "success": False,
                "text": "",
                "language": "en",
                "confidence": 0.0,
                "error": "Audio payload is empty.",
            }

        client = get_openai_client()
        audio_file = BytesIO(audio_data)
        audio_file.name = filename

        transcription = await client.audio.transcriptions.create(
            model=settings.OPENAI_STT_MODEL,
            file=(filename, audio_file, content_type),
            response_format="json",
        )

        text = getattr(transcription, "text", "") or ""
        return {
            "success": bool(text),
            "text": text,
            "language": "en",
            "confidence": 1.0,
            "provider": "openai",
            "model": settings.OPENAI_STT_MODEL,
        }
