from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Session:
    """
    Conversation Session Model
    """

    session_id: str

    status: str = "created"

    created_at: str = field(
        default_factory=lambda: datetime.now(
            timezone.utc
        ).isoformat()
    )

    updated_at: str = field(
        default_factory=lambda: datetime.now(
            timezone.utc
        ).isoformat()
    )

    is_active: bool = True

    def activate(self) -> None:
        self.status = "active"
        self.updated_at = datetime.now(
            timezone.utc
        ).isoformat()

    def close(self) -> None:
        self.status = "closed"
        self.is_active = False
        self.updated_at = datetime.now(
            timezone.utc
        ).isoformat()