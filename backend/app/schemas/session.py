from pydantic import BaseModel


class SessionCreateResponse(BaseModel):
    success: bool
    session_id: str
    status: str