from fastapi import APIRouter

from app.schemas.voice import VoiceStartResponse, VoiceStopResponse

router = APIRouter(
    prefix="/api/voice",
    tags=["Voice"],
)


@router.post("/start", response_model=VoiceStartResponse)
async def start_voice_session() -> VoiceStartResponse:
    return VoiceStartResponse()


@router.post("/stop", response_model=VoiceStopResponse)
async def stop_voice_session() -> VoiceStopResponse:
    return VoiceStopResponse()
