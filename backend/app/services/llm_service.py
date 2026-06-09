from typing import Any

from app.core.config import settings
from app.core.openai_client import get_openai_client


SYSTEM_PROMPT = (
    "You are LumaTalk, a concise realtime AI avatar assistant. "
    "Reply naturally and keep responses suitable for spoken output. "
    "Use the prior conversation when it is relevant."
)


class LLMService:
    """Large language model service with streaming OpenAI chat output."""

    MAX_HISTORY_MESSAGES = 16
    MAX_HISTORY_CHARS = 7000

    @staticmethod
    def _prepare_messages(
        message: str,
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        history_messages: list[dict[str, str]] = []
        total_chars = 0

        for item in reversed(history or []):
            role = item.get("role")
            content = (item.get("content") or "").strip()
            if role not in {"user", "assistant"} or not content:
                continue

            total_chars += len(content)
            if (
                len(history_messages) >= LLMService.MAX_HISTORY_MESSAGES
                or total_chars > LLMService.MAX_HISTORY_CHARS
            ):
                break
            history_messages.append({"role": role, "content": content})

        messages.extend(reversed(history_messages))
        messages.append({"role": "user", "content": message})
        return messages

    @staticmethod
    async def generate_response(
        message: str,
        session_id: str,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        chunks = []
        async for chunk in LLMService.stream_response(message, session_id, history):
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
        history: list[dict[str, str]] | None = None,
    ):
        """Yield text deltas as soon as OpenAI sends them."""
        client = get_openai_client()
        stream = await client.chat.completions.create(
            model=settings.OPENAI_CHAT_MODEL,
            messages=LLMService._prepare_messages(message, history),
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
