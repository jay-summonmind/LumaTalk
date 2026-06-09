from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    success: bool = True

    status: str = Field(
        default="online",
        description="Current service status",
    )

    service: str = Field(
        default="LumaTalk Backend",
        description="Service name",
    )

    version: str = Field(
        default="1.0.0",
        description="Application version",
    )

    timestamp: str = Field(
        ...,
        description="UTC timestamp",
    )

    avatar: dict | None = Field(
        default=None,
        description="Avatar engine readiness and fallback state",
    )

    gpu: dict | None = Field(
        default=None,
        description="CUDA/GPU runtime probe for avatar engines",
    )
