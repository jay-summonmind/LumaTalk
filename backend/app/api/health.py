from datetime import datetime, timezone

from fastapi import APIRouter

from app.schemas.health import HealthResponse
from app.services.avatar_service import AvatarService

router = APIRouter(
    prefix="/api/health",
    tags=["Health"],
)


@router.get(
    "",
    response_model=HealthResponse,
    summary="Health Check",
    description="Returns backend health status.",
)
async def health_check() -> HealthResponse:
    try:
        gpu = AvatarService.verify_gpu_runtime()
    except Exception as error:
        gpu = {"success": False, "error": str(error)}

    return HealthResponse(
        success=True,
        status="online",
        service="LumaTalk Backend",
        version="1.0.0",
        timestamp=datetime.now(
            timezone.utc
        ).isoformat(),
        avatar=AvatarService.runtime_status(),
        gpu=gpu,
    )
