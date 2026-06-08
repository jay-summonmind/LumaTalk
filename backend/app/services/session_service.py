from uuid import uuid4


class SessionService:

    @staticmethod
    def create_session():
        return {
            "success": True,
            "session_id": str(uuid4()),
            "status": "created",
        }