from pydantic import BaseModel, Field


class VoiceStartResponse(BaseModel):
    success: bool = True
    status: str = "listening"
    message: str = "Voice session started"


class VoiceStopResponse(BaseModel):
    success: bool = True
    status: str = "stopped"
    message: str = "Voice session stopped"


class VoiceTranscriptionResponse(BaseModel):
    success: bool
    text: str = Field(default="")
    language: str = Field(default="en")
    confidence: float = Field(default=1.0)