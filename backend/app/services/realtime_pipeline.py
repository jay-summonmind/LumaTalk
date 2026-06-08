import asyncio
import base64
import time
from uuid import uuid4

from fastapi import WebSocket

from app.core.config import settings
from app.core.openai_client import MissingOpenAIKeyError, openai_key_configured
from app.services.avatar_service import AvatarService
from app.services.emotion_service import EmotionService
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
        sentences = SentenceBuffer()
        full_text: list[str] = []
        sentence_index = 0
        turn_started = time.perf_counter()
        first_token_sent = False
        sentence_queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
        sentence_worker_count = 3
        avatar_order_condition = asyncio.Condition()
        avatar_order_state = {"next_index": 1}

        async def sentence_worker() -> None:
            while True:
                item = await sentence_queue.get()
                try:
                    if item is None:
                        return

                    index, sentence = item
                    await RealtimePipeline._stream_sentence_audio(
                        websocket,
                        send_lock,
                        sentence,
                        session_id,
                        index,
                        avatar_order_condition,
                        avatar_order_state,
                    )
                    async with send_lock:
                        await websocket.send_json(
                            {
                                "type": "assistant.playback.ready",
                                "session_id": session_id,
                                "index": index,
                            }
                        )
                finally:
                    sentence_queue.task_done()

        sentence_worker_tasks = [
            asyncio.create_task(sentence_worker()) for _ in range(sentence_worker_count)
        ]

        async def stop_sentence_worker() -> None:
            for task in sentence_worker_tasks:
                if not task.done():
                    task.cancel()

            await asyncio.gather(*sentence_worker_tasks, return_exceptions=True)

        await websocket.send_json(
            {
                "type": "turn.started",
                "session_id": session_id,
                "text": user_text,
                "started_at_ms": int(turn_started * 1000),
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
                    if not first_token_sent:
                        first_token_sent = True
                        await websocket.send_json(
                            {
                                "type": "metrics.server",
                                "session_id": session_id,
                                "name": "gpt_first_token_latency_ms",
                                "value": int((time.perf_counter() - turn_started) * 1000),
                            }
                        )

                    await websocket.send_json(
                        {
                            "type": "assistant.delta",
                            "session_id": session_id,
                            "text": delta,
                        }
                    )

                for sentence in sentences.push(delta):
                    sentence_index += 1
                    await sentence_queue.put((sentence_index, sentence))

            tail = sentences.flush()
            if tail:
                sentence_index += 1
                await sentence_queue.put((sentence_index, tail))

            for _ in sentence_worker_tasks:
                await sentence_queue.put(None)
            await sentence_queue.join()
            await asyncio.gather(*sentence_worker_tasks)

            emotion = EmotionService.detect("".join(full_text))
            async with send_lock:
                await websocket.send_json(
                    {
                        "type": "emotion.detected",
                        "session_id": session_id,
                        "emotion": emotion.label,
                        "confidence": emotion.confidence,
                    }
                )
                await websocket.send_json(
                    {
                        "type": "turn.done",
                        "session_id": session_id,
                        "text": "".join(full_text),
                        "emotion": emotion.label,
                    }
                )

        except asyncio.CancelledError:
            await stop_sentence_worker()
            async with send_lock:
                await websocket.send_json(
                    {
                        "type": "turn.cancelled",
                        "session_id": session_id,
                    }
            )
            raise
        except MissingOpenAIKeyError as error:
            await stop_sentence_worker()
            await websocket.send_json(
                {
                    "type": "error",
                    "session_id": session_id,
                    "message": str(error),
                }
            )
        except Exception as error:
            await stop_sentence_worker()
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
        avatar_order_condition: asyncio.Condition | None = None,
        avatar_order_state: dict[str, int] | None = None,
    ) -> None:
        emotion = EmotionService.detect(sentence)
        async with send_lock:
            await websocket.send_json(
                {
                    "type": "assistant.sentence",
                    "session_id": session_id,
                    "index": sentence_index,
                    "text": sentence,
                    "emotion": emotion.label,
                    "emotion_confidence": emotion.confidence,
                }
            )

        audio_bytes = bytearray()
        tts_started = time.perf_counter()
        first_audio_chunk = True
        async for chunk in TTSService.stream_synthesize(sentence, voice=emotion.label):
            if first_audio_chunk:
                first_audio_chunk = False
                async with send_lock:
                    await websocket.send_json(
                        {
                            "type": "metrics.server",
                            "session_id": session_id,
                            "index": sentence_index,
                            "name": "tts_first_audio_latency_ms",
                            "value": int((time.perf_counter() - tts_started) * 1000),
                        }
                    )
            audio_bytes.extend(chunk)

        encoded_audio = base64.b64encode(bytes(audio_bytes)).decode("ascii")
        runtime_status = AvatarService.runtime_status()
        order_claimed = False

        if avatar_order_condition and avatar_order_state is not None:
            async with avatar_order_condition:
                await avatar_order_condition.wait_for(
                    lambda: avatar_order_state["next_index"] == sentence_index
                )
                order_claimed = True

        try:
            if runtime_status["musetalk_ready"]:
                stream_started = False
                stream_error = ""
                avatar_started = time.perf_counter()
                async with send_lock:
                    await websocket.send_json(
                        {
                            "type": "avatar.status",
                            "session_id": session_id,
                            "status": "streaming_lipsync",
                            "message": "Streaming MuseTalk lip-sync frames.",
                            "emotion": emotion.label,
                            "musetalk_ready": True,
                            "liveportrait_ready": runtime_status["liveportrait_ready"],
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
                                            "prebuffer_ms": settings.AVATAR_STREAM_PREBUFFER_MS,
                                            "format": "jpeg",
                                            "audio_format": "mp3",
                                            "audio": encoded_audio,
                                            "audio_feature_ms": payload.get("audio_feature_ms", 0),
                                            "emotion": emotion.label,
                                        }
                                    )
                                continue

                            if payload_type == "frame":
                                if payload.get("index", 0) == 0:
                                    async with send_lock:
                                        await websocket.send_json(
                                            {
                                                "type": "metrics.server",
                                                "session_id": session_id,
                                                "index": sentence_index,
                                                "name": "avatar_first_frame_latency_ms",
                                                "value": int(
                                                    (time.perf_counter() - avatar_started) * 1000
                                                ),
                                            }
                                        )
                                async with send_lock:
                                    await websocket.send_json(
                                        {
                                            "type": "avatar.frame",
                                            "session_id": session_id,
                                            "index": sentence_index,
                                            "frame_index": payload.get("index", 0),
                                            "timestamp_ms": payload.get("timestamp_ms", 0),
                                            "format": "jpeg",
                                            "image": payload.get("image", ""),
                                            "emotion": emotion.label,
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
                            "emotion": emotion.label,
                            "musetalk_ready": True,
                            "liveportrait_ready": runtime_status["liveportrait_ready"],
                            "frame_streaming_ready": False,
                        }
                    )

            async with send_lock:
                await websocket.send_json(
                    {
                        "type": "audio.chunk",
                        "session_id": session_id,
                        "index": sentence_index,
                        "format": "mp3",
                        "audio": encoded_audio,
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
        finally:
            if order_claimed and avatar_order_condition and avatar_order_state is not None:
                async with avatar_order_condition:
                    avatar_order_state["next_index"] += 1
                    avatar_order_condition.notify_all()
