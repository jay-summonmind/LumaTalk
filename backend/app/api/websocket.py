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
    send_lock = asyncio.Lock()

    async def _safe_send_json(payload: dict) -> bool:
        try:
            async with send_lock:
                await websocket.send_json(payload)
            return True
        except Exception:
            return False

    await RealtimePipeline.send_ready(websocket, send_lock)

    logger.info("WebSocket connected")
    current_turn: asyncio.Task | None = None
    keepalive_task: asyncio.Task | None = None
    conversation_history: list[dict[str, str]] = []
    history_lock = asyncio.Lock()

    def _sanitize_client_history(value: object) -> list[dict[str, str]]:
        if not isinstance(value, list):
            return []

        history: list[dict[str, str]] = []
        for item in value[-16:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role not in {"user", "assistant"} or not isinstance(content, str):
                continue
            content = content.strip()
            if content:
                history.append({"role": role, "content": content[:2000]})
        return history

    async def _keepalive():
        try:
            while True:
                await asyncio.sleep(20)
                # Lightweight application-level ping to keep proxies from idling.
                if not await _safe_send_json({"type": "ping"}):
                    break
        except asyncio.CancelledError:
            return

    async def _cancel_current_turn() -> None:
        if current_turn and not current_turn.done():
            current_turn.cancel()
            await asyncio.gather(current_turn, return_exceptions=True)

    async def _cancel_keepalive() -> None:
        if keepalive_task and not keepalive_task.done():
            keepalive_task.cancel()
            await asyncio.gather(keepalive_task, return_exceptions=True)

    try:
        # start keepalive to prevent idle timeouts in proxies/clients
        keepalive_task = asyncio.create_task(_keepalive())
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
                    await _cancel_current_turn()
                    client_history = _sanitize_client_history(data.get("history"))
                    if client_history:
                        async with history_lock:
                            conversation_history[:] = client_history

                    current_turn = asyncio.create_task(
                        RealtimePipeline.handle_text_message(
                            websocket,
                            data.get("text", ""),
                            send_lock,
                            conversation_history,
                            history_lock,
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
                    await _safe_send_json(
                        {
                            "type": "error",
                            "message": f"Unsupported message type: {data.get('type')}",
                        }
                    )

            elif "bytes" in message and message["bytes"] is not None:
                await _cancel_current_turn()

                current_turn = asyncio.create_task(
                    RealtimePipeline.handle_audio_message(
                        websocket,
                        message["bytes"],
                        send_lock,
                        conversation_history,
                        history_lock,
                    )
                )

    except WebSocketDisconnect as disconnect:
        await _cancel_current_turn()
        await _cancel_keepalive()
        logger.info("WebSocket disconnected | code=%s", getattr(disconnect, "code", "unknown"))

    except Exception as error:
        logger.error(f"WebSocket error: {error}")

        try:
            await _safe_send_json(
                {
                    "type": "error",
                    "message": str(error),
                }
            )
        except Exception:
            pass
        finally:
            await _cancel_current_turn()
            await _cancel_keepalive()
