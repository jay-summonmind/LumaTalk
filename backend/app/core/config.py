from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    """
    Application Settings

    Loads values from environment variables
    and .env file.
    """

    # App
    APP_NAME: str = "LumaTalk"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # API
    API_PREFIX: str = "/api"

    # OpenAI
    OPENAI_API_KEY: str = ""
    OPENAI_STT_MODEL: str = "gpt-4o-mini-transcribe"
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
    OPENAI_TTS_MODEL: str = "gpt-4o-mini-tts"
    OPENAI_TTS_VOICE: str = "alloy"

    # Deepgram
    DEEPGRAM_API_KEY: str = ""

    # Cartesia
    CARTESIA_API_KEY: str = ""

    # Redis
    REDIS_URL: str = "redis://localhost:6379"

    # Avatar
    AVATAR_PROVIDER: str = "musetalk"
    DEFAULT_EMOTION: str = "neutral"
    AVATAR_IMAGE_PATH: str = "app/assets/avatar/avatar.png"
    AVATAR_PUBLIC_URL: str = "/assets/avatar/avatar.png"
    AVATAR_OUTPUT_DIR: str = "app/assets/generated"
    AVATAR_OUTPUT_PUBLIC_URL: str = "/assets/generated"
    AVATAR_STREAM_PREBUFFER_MS: int = 300
    MUSETALK_FPS: int = 25
    MUSETALK_BATCH_SIZE: int = 4
    MUSETALK_AUDIO_PADDING_LEFT: int = 2
    MUSETALK_AUDIO_PADDING_RIGHT: int = 2
    MUSETALK_ROOT: str = str(PROJECT_ROOT / "avatar_engines" / "MuseTalk")
    LIVEPORTRAIT_ROOT: str = str(PROJECT_ROOT / "avatar_engines" / "LivePortrait")
    AVATAR_PYTHON: str = str(PROJECT_ROOT / "avatar_engines" / ".venv_musetalk" / "bin" / "python")
    LIVEPORTRAIT_PYTHON: str = str(
        PROJECT_ROOT / "avatar_engines" / ".venv_liveportrait" / "bin" / "python"
    )

    @field_validator("DEBUG", mode="before")
    @classmethod
    def parse_debug(cls, value):
        # Accept common deployment labels without crashing settings loading.
        if isinstance(value, str) and value.lower() in {
            "release",
            "prod",
            "production",
        }:
            return False

        return value

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
