from datetime import datetime, timezone
from typing import Any


def utc_now() -> str:
    """
    Current UTC timestamp in ISO format.
    """

    return datetime.now(timezone.utc).isoformat()


def success_response(
    data: dict[str, Any] | None = None,
    message: str = "Success",
) -> dict[str, Any]:
    """
    Standard success response.
    """

    return {
        "success": True,
        "message": message,
        "timestamp": utc_now(),
        "data": data or {},
    }


def error_response(
    message: str = "Something went wrong",
) -> dict[str, Any]:
    """
    Standard error response.
    """

    return {
        "success": False,
        "message": message,
        "timestamp": utc_now(),
    }


def chunk_text(
    text: str,
    chunk_size: int = 20,
) -> list[str]:
    """
    Split text into word chunks.

    Future use:
    - LLM streaming
    - TTS streaming
    - Avatar streaming
    """

    words = text.split()

    return [
        " ".join(words[i : i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]