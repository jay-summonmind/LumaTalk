from typing import Any

from app.core.config import settings
from app.core.openai_client import get_openai_client


class LLMService:
    """Large language model service with streaming OpenAI chat output."""

    @staticmethod
    async def generate_response(
        message: str,
        session_id: str,
    ) -> dict[str, Any]:
        chunks = []
        async for chunk in LLMService.stream_response(message, session_id):
            chunks.append(chunk["chunk"])
        return {
            "success": True,
            "session_id": session_id,
            "response": "".join(chunks),
            "provider": "openai",
            "model": settings.OPENAI_CHAT_MODEL,
        }

    @staticmethod
    async def stream_response(
        message: str,
        session_id: str,
    ):
        """Yield text deltas as soon as OpenAI sends them."""
        client = get_openai_client()
        stream = await client.chat.completions.create(
            model=settings.OPENAI_CHAT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are LumaTalk, a concise realtime AI avatar assistant. "
                        "Reply naturally and keep responses suitable for spoken output."
                    ),
                },
                {"role": "user", "content": message},
            ],
            stream=True,
            temperature=0.7,
        )

        async for event in stream:
            delta = event.choices[0].delta.content
            if delta:
                yield {
                    "success": True,
                    "session_id": session_id,
                    "chunk": delta,
                    "provider": "openai",
                    "model": settings.OPENAI_CHAT_MODEL,
                }
