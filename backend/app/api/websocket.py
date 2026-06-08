import json
import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.realtime_pipeline import RealtimePipeline
from app.utils.logger import logger

router = APIRouter(
    tags=["WebSocket"],
)


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    Main realtime websocket endpoint for text and completed audio turns.
    """

    await websocket.accept()
    await RealtimePipeline.send_ready(websocket)

    logger.info("WebSocket connected")
    current_turn: asyncio.Task | None = None

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect()

            if "text" in message and message["text"] is not None:
                payload = message["text"]
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    data = {"type": "user.message", "text": payload}

                if data.get("type") == "user.message":
                    if current_turn and not current_turn.done():
                        current_turn.cancel()
                        try:
                            await current_turn
                        except asyncio.CancelledError:
                            pass

                    current_turn = asyncio.create_task(
                        RealtimePipeline.handle_text_message(
                            websocket,
                            data.get("text", ""),
                        )
                    )
                elif data.get("type") == "metrics.client":
                    logger.info(
                        "Client metric | session_id=%s | index=%s | name=%s | value=%s | details=%s",
                        data.get("session_id", ""),
                        data.get("index", ""),
                        data.get("name", ""),
                        data.get("value", ""),
                        data.get("details", {}),
                    )
                else:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": f"Unsupported message type: {data.get('type')}",
                        }
                    )

            elif "bytes" in message and message["bytes"] is not None:
                if current_turn and not current_turn.done():
                    current_turn.cancel()
                    try:
                        await current_turn
                    except asyncio.CancelledError:
                        pass

                current_turn = asyncio.create_task(
                    RealtimePipeline.handle_audio_message(
                        websocket,
                        message["bytes"],
                    )
                )

    except WebSocketDisconnect:
        if current_turn and not current_turn.done():
            current_turn.cancel()
        logger.info("WebSocket disconnected")

    except Exception as error:
        logger.error(f"WebSocket error: {error}")

        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "message": str(error),
                }
            )
        except Exception:
            pass
