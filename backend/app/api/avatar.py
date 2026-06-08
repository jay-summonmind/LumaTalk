from fastapi import APIRouter
from fastapi import HTTPException

from app.schemas.avatar import AvatarGenerateResponse, AvatarStatusResponse
from app.services.avatar_service import AvatarService

router = APIRouter(
    prefix="/api/avatar",
    tags=["Avatar"],
)


@router.post("/generate", response_model=AvatarGenerateResponse)
async def generate_avatar(
    session_id: str,
    emotion: str = "neutral",
) -> AvatarGenerateResponse:
    """
    Generate avatar response.

    Future:
    - MuseTalk
    - LivePortrait
    - Emotion Engine
    """

    return AvatarGenerateResponse(**await AvatarService.generate(
        session_id=session_id,
        emotion=emotion,
    ))


@router.get("/status/{session_id}", response_model=AvatarStatusResponse)
async def avatar_status(
    session_id: str,
) -> AvatarStatusResponse:
    """
    Get avatar generation status.
    """

    status = AvatarService.runtime_status()
    return AvatarStatusResponse(session_id=session_id, **status)


@router.get("/gpu")
async def avatar_gpu_status():
    """Report GPU readiness from the avatar worker environment."""
    result = AvatarService.verify_gpu_runtime()
    if not result["success"]:
        raise HTTPException(status_code=503, detail=result)
    return result
