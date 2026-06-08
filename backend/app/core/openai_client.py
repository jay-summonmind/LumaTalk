from openai import AsyncOpenAI

from app.core.config import settings


class MissingOpenAIKeyError(RuntimeError):
    """Raised when a real OpenAI call is requested without an API key."""


def get_openai_client() -> AsyncOpenAI:
    # Keep client creation centralized so every OpenAI service uses the same guard.
    if not settings.OPENAI_API_KEY:
        raise MissingOpenAIKeyError("OPENAI_API_KEY is missing. Add it to backend/.env.")

    return AsyncOpenAI(api_key=settings.OPENAI_API_KEY)


def openai_key_configured() -> bool:
    # Used by health-style events without exposing the secret value.
    return bool(settings.OPENAI_API_KEY)
