from pydantic import BaseModel, Field


class AvatarGenerateResponse(BaseModel):
    success: bool
    session_id: str

    emotion: str = Field(
        default="neutral",
        description="Detected or assigned emotion",
    )

    video_url: str | None = Field(
        default=None,
        description="Generated avatar video URL",
    )

    frame_count: int = Field(
        default=0,
        ge=0,
    )

    provider: str = Field(
        default="none",
        description="Avatar generation provider",
    )


class AvatarFrameResponse(BaseModel):
    success: bool
    session_id: str

    emotion: str = Field(default="neutral")

    frame_index: int = Field(
        default=0,
        ge=0,
    )

    frame_data: str | None = Field(
        default=None,
        description="Future base64 frame or frame reference",
    )


class AvatarStatusResponse(BaseModel):
    success: bool
    session_id: str

    status: str = Field(
        default="processing",
    )

    progress: int = Field(
        default=0,
        ge=0,
        le=100,
    )

    image_url: str | None = None
    emotion: str = "neutral"
    musetalk_ready: bool = False
    liveportrait_ready: bool = False
    message: str = ""
