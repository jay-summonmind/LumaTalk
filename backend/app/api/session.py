from fastapi import APIRouter

from app.schemas.session import SessionCreateResponse
from app.services.session_service import SessionService


router = APIRouter(
    prefix="/api/session",
    tags=["Session"],
)


@router.post(
    "/create",
    response_model=SessionCreateResponse,
    summary="Create Session",
    description="Creates a new conversation session.",
)
async def create_session() -> SessionCreateResponse:
    return SessionCreateResponse(**SessionService.create_session())
