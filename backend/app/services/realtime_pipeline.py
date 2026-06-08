import asyncio
import base64
from uuid import uuid4

from fastapi import WebSocket

from app.core.openai_client import MissingOpenAIKeyError, openai_key_configured
from app.services.avatar_service import AvatarService
from app.services.llm_service import LLMService
from app.services.stt_service import STTService
from app.services.tts_service import TTSService
from app.utils.streaming import SentenceBuffer


class RealtimePipeline:
    """Coordinates WebSocket input, GPT token streaming, and sentence-level TTS."""

    avatar_generation_lock = asyncio.Lock()

    @staticmethod
    async def send_ready(websocket: WebSocket) -> None:
        await websocket.send_json(
            {
                "type": "connection.ready",
                "openai_key_configured": openai_key_configured(),
                "avatar": AvatarService.runtime_status(),
                "accepted_input": ["user.message", "binary_audio"],
            }
        )

    @staticmethod
    async def handle_text_message(websocket: WebSocket, text: str) -> None:
        session_id = str(uuid4())
        await RealtimePipeline._run_turn(websocket, text.strip(), session_id)

    @staticmethod
    async def handle_audio_message(websocket: WebSocket, audio_data: bytes) -> None:
        session_id = str(uuid4())
        await websocket.send_json({"type": "stt.started", "session_id": session_id})

        result = await STTService.transcribe(audio_data)
        if not result["success"]:
            await websocket.send_json(
                {
                    "type": "error",
                    "session_id": session_id,
                    "message": result.get("error", "Unable to transcribe audio."),
                }
            )
            return

        await websocket.send_json(
            {
                "type": "stt.completed",
                "session_id": session_id,
                "text": result["text"],
            }
        )
        await RealtimePipeline._run_turn(websocket, result["text"], session_id)

    @staticmethod
    async def _run_turn(websocket: WebSocket, user_text: str, session_id: str) -> None:
        if not user_text:
            await websocket.send_json(
                {
                    "type": "error",
                    "session_id": session_id,
                    "message": "Message text is empty.",
                }
            )
            return

        send_lock = asyncio.Lock()
        tts_tasks: list[asyncio.Task[None]] = []
        sentences = SentenceBuffer()
        full_text: list[str] = []
        sentence_index = 0

        await websocket.send_json(
            {
                "type": "turn.started",
                "session_id": session_id,
                "text": user_text,
            }
        )
        await websocket.send_json(
            {
                "type": "avatar.status",
                "session_id": session_id,
                **AvatarService.runtime_status(),
            }
        )

        try:
            async for event in LLMService.stream_response(user_text, session_id):
                delta = event["chunk"]
                full_text.append(delta)

                async with send_lock:
                    await websocket.send_json(
                        {
                            "type": "assistant.delta",
                            "session_id": session_id,
                            "text": delta,
                        }
                    )

                for sentence in sentences.push(delta):
                    sentence_index += 1
                    tts_tasks.append(
                        asyncio.create_task(
                            RealtimePipeline._stream_sentence_audio(
                                websocket,
                                send_lock,
                                sentence,
                                session_id,
                                sentence_index,
                            )
                        )
                    )

            tail = sentences.flush()
            if tail:
                sentence_index += 1
                tts_tasks.append(
                    asyncio.create_task(
                        RealtimePipeline._stream_sentence_audio(
                            websocket,
                            send_lock,
                            tail,
                            session_id,
                            sentence_index,
                        )
                    )
                )

            if tts_tasks:
                await asyncio.gather(*tts_tasks)

            async with send_lock:
                await websocket.send_json(
                    {
                        "type": "turn.done",
                        "session_id": session_id,
                        "text": "".join(full_text),
                    }
                )

        except asyncio.CancelledError:
            async with send_lock:
                await websocket.send_json(
                    {
                        "type": "turn.cancelled",
                        "session_id": session_id,
                    }
                )
            raise
        except MissingOpenAIKeyError as error:
            await websocket.send_json(
                {
                    "type": "error",
                    "session_id": session_id,
                    "message": str(error),
                }
            )
        except Exception as error:
            await websocket.send_json(
                {
                    "type": "error",
                    "session_id": session_id,
                    "message": f"Realtime pipeline failed: {error}",
                }
            )

    @staticmethod
    async def _stream_sentence_audio(
        websocket: WebSocket,
        send_lock: asyncio.Lock,
        sentence: str,
        session_id: str,
        sentence_index: int,
    ) -> None:
        async with send_lock:
            await websocket.send_json(
                {
                    "type": "assistant.sentence",
                    "session_id": session_id,
                    "index": sentence_index,
                    "text": sentence,
                }
            )

        audio_bytes = bytearray()
        async for chunk in TTSService.stream_synthesize(sentence):
            audio_bytes.extend(chunk)

        if AvatarService.runtime_status()["musetalk_ready"]:
            stream_started = False
            stream_error = ""
            async with send_lock:
                await websocket.send_json(
                    {
                        "type": "avatar.status",
                        "session_id": session_id,
                        "status": "streaming_lipsync",
                        "message": "Streaming MuseTalk lip-sync frames.",
                        "musetalk_ready": True,
                        "frame_streaming_ready": True,
                    }
                )

            try:
                async with RealtimePipeline.avatar_generation_lock:
                    async for payload in AvatarService.stream_lipsync_frames(
                        session_id,
                        sentence_index,
                        bytes(audio_bytes),
                    ):
                        payload_type = payload.get("type")

                        if payload_type == "stream.started":
                            stream_started = True
                            async with send_lock:
                                await websocket.send_json(
                                    {
                                        "type": "avatar.stream.start",
                                        "session_id": session_id,
                                        "index": sentence_index,
                                        "fps": payload.get("fps", 25),
                                        "frame_count": payload.get("frame_count", 0),
                                        "format": "jpeg",
                                        "audio_format": "mp3",
                                        "audio": base64.b64encode(bytes(audio_bytes)).decode("ascii"),
                                    }
                                )
                            continue

                        if payload_type == "frame":
                            async with send_lock:
                                await websocket.send_json(
                                    {
                                        "type": "avatar.frame",
                                        "session_id": session_id,
                                        "index": sentence_index,
                                        "frame_index": payload.get("index", 0),
                                        "format": "jpeg",
                                        "image": payload.get("image", ""),
                                    }
                                )
                            continue

                        if payload_type == "result":
                            async with send_lock:
                                await websocket.send_json(
                                    {
                                        "type": "avatar.stream.done",
                                        "session_id": session_id,
                                        "index": sentence_index,
                                        "frames": payload.get("frames", 0),
                                        "elapsed_ms": payload.get("elapsed_ms", 0),
                                    }
                                )
                            return
            except Exception as error:
                stream_error = str(error)
                if stream_started:
                    async with send_lock:
                        await websocket.send_json(
                            {
                                "type": "avatar.stream.done",
                                "session_id": session_id,
                                "index": sentence_index,
                                "error": stream_error,
                            }
                        )

            async with send_lock:
                await websocket.send_json(
                    {
                        "type": "avatar.status",
                        "session_id": session_id,
                        "status": "lipsync_failed",
                        "message": stream_error or "MuseTalk frame streaming failed.",
                        "musetalk_ready": True,
                        "frame_streaming_ready": False,
                    }
                )

        encoded = base64.b64encode(bytes(audio_bytes)).decode("ascii")
        async with send_lock:
            await websocket.send_json(
                {
                    "type": "audio.chunk",
                    "session_id": session_id,
                    "index": sentence_index,
                    "format": "mp3",
                    "audio": encoded,
                }
            )

        async with send_lock:
            await websocket.send_json(
                {
                    "type": "audio.done",
                    "session_id": session_id,
                    "index": sentence_index,
                }
            )
