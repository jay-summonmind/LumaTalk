from secrets import token_urlsafe
from uuid import uuid4


def generate_session_id() -> str:
    """
    Generate unique session identifier.
    """

    return str(uuid4())


def generate_connection_token(length: int = 32) -> str:
    """
    Generate secure temporary token.

    Useful for:
    - WebSocket connections
    - Session validation
    - Temporary auth flows
    """

    return token_urlsafe(length)


def validate_session_id(session_id: str) -> bool:
    """
    Basic session validation.
    """

    if not session_id:
        return False

    if len(session_id.strip()) < 10:
        return False

    return True