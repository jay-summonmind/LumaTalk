import asyncio
import base64
from dataclasses import dataclass
import time
from uuid import uuid4

from fastapi import WebSocket, WebSocketDisconnect

from app.core.config import settings
from app.core.openai_client import MissingOpenAIKeyError, openai_key_configured
from app.services.avatar_service import AvatarService
from app.services.emotion_service import EmotionService
from app.services.lip_sync_analysis_service import LipSyncAnalysisService
from app.services.llm_service import LLMService
from app.services.stt_service import STTService
from app.services.tts_service import TTSService
from app.utils.streaming import SentenceBuffer


async def safe_send_json(ws: WebSocket, payload: dict) -> bool:
    try:
        await ws.send_json(payload)
        return True
    except Exception:
        return False


ConversationHistory = list[dict[str, str]]


@dataclass(slots=True)
class SentenceAudio:
    index: int
    sentence: str
    speech_text: str
    emotion_label: str
    emotion_confidence: float
    speech_audio: bytes
    lip_sync_analysis: dict
    tts_first_audio_latency_ms: int | None


class RealtimePipeline:
    """Coordinates WebSocket input, GPT token streaming, and sentence-level TTS."""

    avatar_generation_lock = asyncio.Lock()

    @staticmethod
    async def send_ready(
        websocket: WebSocket,
        send_lock: asyncio.Lock | None = None,
    ) -> None:
        payload = {
            "type": "connection.ready",
            "openai_key_configured": openai_key_configured(),
            "avatar": AvatarService.runtime_status(),
            "accepted_input": ["user.message", "binary_audio"],
        }
        if send_lock is None:
            await safe_send_json(websocket, payload)
            return

        async with send_lock:
            await safe_send_json(websocket, payload)

    @staticmethod
    async def handle_text_message(
        websocket: WebSocket,
        text: str,
        send_lock: asyncio.Lock | None = None,
        conversation_history: ConversationHistory | None = None,
        history_lock: asyncio.Lock | None = None,
    ) -> None:
        session_id = str(uuid4())
        try:
            await RealtimePipeline._run_turn(
                websocket,
                text.strip(),
                session_id,
                send_lock,
                conversation_history,
                history_lock,
            )
        except WebSocketDisconnect:
            return

    @staticmethod
    async def handle_audio_message(
        websocket: WebSocket,
        audio_data: bytes,
        send_lock: asyncio.Lock | None = None,
        conversation_history: ConversationHistory | None = None,
        history_lock: asyncio.Lock | None = None,
    ) -> None:
        session_id = str(uuid4())
        async def _send(payload: dict) -> bool:
            if send_lock is None:
                return await safe_send_json(websocket, payload)

            async with send_lock:
                return await safe_send_json(websocket, payload)

        if not await _send({"type": "stt.started", "session_id": session_id}):
            return

        try:
            result = await STTService.transcribe(audio_data)
            if not result["success"]:
                await _send(
                    {
                        "type": "error",
                        "session_id": session_id,
                        "message": result.get("error", "Unable to transcribe audio."),
                    },
                )
                return

            if not await _send(
                {
                    "type": "stt.completed",
                    "session_id": session_id,
                    "text": result["text"],
                },
            ):
                return
            await RealtimePipeline._run_turn(
                websocket,
                result["text"],
                session_id,
                send_lock,
                conversation_history,
                history_lock,
            )
        except WebSocketDisconnect:
            return

    @staticmethod
    async def _run_turn(
        websocket: WebSocket,
        user_text: str,
        session_id: str,
        shared_send_lock: asyncio.Lock | None = None,
        conversation_history: ConversationHistory | None = None,
        history_lock: asyncio.Lock | None = None,
    ) -> None:
        if not user_text:
            await safe_send_json(
                websocket,
                {
                    "type": "error",
                    "session_id": session_id,
                    "message": "Message text is empty.",
                },
            )
            return

        send_lock = shared_send_lock or asyncio.Lock()
        async def _safe_send(payload: dict) -> bool:
            try:
                await websocket.send_json(payload)
                return True
            except Exception:
                return False
        full_text: list[str] = []
        history_snapshot: ConversationHistory = []
        turn_started = time.perf_counter()
        first_token_sent = False
        sentences = SentenceBuffer()
        next_sentence_index = 1
        sentence_queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
        avatar_queue: asyncio.Queue[SentenceAudio | None] = asyncio.Queue()
        sentence_worker_count = 1
        audio_order_condition = asyncio.Condition()
        audio_order_state = {"next_index": 1}
        avatar_order_condition = asyncio.Condition()
        avatar_order_state = {"next_index": 1}

        async def sentence_worker() -> None:
            while True:
                item = await sentence_queue.get()
                try:
                    if item is None:
                        return

                    index, sentence = item
                    async with audio_order_condition:
                        await audio_order_condition.wait_for(
                            lambda: audio_order_state["next_index"] == index
                        )
                        sentence_audio = await RealtimePipeline._stream_sentence_audio_segment(
                            websocket,
                            send_lock,
                            sentence,
                            session_id,
                            index,
                        )
                        audio_order_state["next_index"] += 1
                        audio_order_condition.notify_all()
                    await avatar_queue.put(sentence_audio)
                finally:
                    sentence_queue.task_done()

        async def avatar_worker() -> None:
            while True:
                item = await avatar_queue.get()
                try:
                    if item is None:
                        return

                    await RealtimePipeline._stream_sentence_avatar(
                        websocket,
                        send_lock,
                        item,
                        session_id,
                        avatar_order_condition,
                        avatar_order_state,
                    )
                finally:
                    avatar_queue.task_done()

        sentence_worker_tasks = [
            asyncio.create_task(sentence_worker()) for _ in range(sentence_worker_count)
        ]
        avatar_worker_task = asyncio.create_task(avatar_worker())

        async def stop_sentence_worker() -> None:
            for task in sentence_worker_tasks:
                if not task.done():
                    task.cancel()

            await asyncio.gather(*sentence_worker_tasks, return_exceptions=True)

        async def stop_avatar_worker() -> None:
            if not avatar_worker_task.done():
                avatar_worker_task.cancel()

            await asyncio.gather(avatar_worker_task, return_exceptions=True)

        async def wait_for_queue_drain(
            queue: asyncio.Queue,
            worker_tasks: list[asyncio.Task] | tuple[asyncio.Task, ...],
        ) -> None:
            join_task = asyncio.create_task(queue.join())
            worker_wait_task = asyncio.create_task(
                asyncio.wait(worker_tasks, return_when=asyncio.FIRST_EXCEPTION)
            )
            try:
                done, _ = await asyncio.wait(
                    {join_task, worker_wait_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if worker_wait_task in done:
                    completed_tasks, _ = worker_wait_task.result()
                    for task in completed_tasks:
                        exception = task.exception()
                        if exception:
                            raise exception

                await join_task
            finally:
                for task in (join_task, worker_wait_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(join_task, worker_wait_task, return_exceptions=True)

        async with send_lock:
            if not await _safe_send(
                {
                    "type": "turn.started",
                    "session_id": session_id,
                    "text": user_text,
                    "started_at_ms": int(turn_started * 1000),
                }
            ):
                raise WebSocketDisconnect()
            if not await _safe_send(
                {
                    "type": "avatar.status",
                    "session_id": session_id,
                    **AvatarService.runtime_status(),
                }
            ):
                raise WebSocketDisconnect()

        try:
            if conversation_history is not None:
                if history_lock is None:
                    history_snapshot = list(conversation_history)
                else:
                    async with history_lock:
                        history_snapshot = list(conversation_history)

            async for event in LLMService.stream_response(
                user_text,
                session_id,
                history_snapshot,
            ):
                delta = event["chunk"]
                full_text.append(delta)

                for sentence_text in sentences.push(delta):
                    await sentence_queue.put((next_sentence_index, sentence_text))
                    next_sentence_index += 1

                async with send_lock:
                    if not first_token_sent:
                        first_token_sent = True
                        if not await _safe_send(
                            {
                                "type": "metrics.server",
                                "session_id": session_id,
                                "name": "gpt_first_token_latency_ms",
                                "value": int((time.perf_counter() - turn_started) * 1000),
                            }
                        ):
                            raise WebSocketDisconnect()

                    if not await _safe_send(
                        {
                            "type": "assistant.delta",
                            "session_id": session_id,
                            "text": delta,
                        }
                    ):
                        raise WebSocketDisconnect()

            tail = sentences.flush()
            if tail:
                await sentence_queue.put((next_sentence_index, " ".join(tail.split())))
                next_sentence_index += 1

            assistant_text = "".join(full_text).strip()
            if assistant_text and next_sentence_index == 1:
                # fallback: no sentence flushed during streaming, enqueue full text
                await sentence_queue.put((1, assistant_text))

            for _ in sentence_worker_tasks:
                await sentence_queue.put(None)
            await wait_for_queue_drain(sentence_queue, sentence_worker_tasks)
            await asyncio.gather(*sentence_worker_tasks)

            emotion = EmotionService.detect("".join(full_text))
            async with send_lock:
                if not await _safe_send(
                    {
                        "type": "emotion.detected",
                        "session_id": session_id,
                        "emotion": emotion.label,
                        "confidence": emotion.confidence,
                    }
                ):
                    raise WebSocketDisconnect()
                if not await _safe_send(
                    {
                        "type": "turn.done",
                        "session_id": session_id,
                        "text": "".join(full_text),
                        "emotion": emotion.label,
                    }
                ):
                    raise WebSocketDisconnect()

            await avatar_queue.put(None)
            await wait_for_queue_drain(avatar_queue, (avatar_worker_task,))
            await asyncio.gather(avatar_worker_task)

            if conversation_history is not None:
                updated_turns = [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": "".join(full_text).strip()},
                ]
                if history_lock is None:
                    conversation_history.extend(updated_turns)
                    del conversation_history[:-LLMService.MAX_HISTORY_MESSAGES]
                else:
                    async with history_lock:
                        conversation_history.extend(updated_turns)
                        del conversation_history[:-LLMService.MAX_HISTORY_MESSAGES]

        except asyncio.CancelledError:
            await stop_sentence_worker()
            await stop_avatar_worker()
            async with send_lock:
                await _safe_send(
                    {
                        "type": "turn.cancelled",
                        "session_id": session_id,
                    }
                )
            raise
        except MissingOpenAIKeyError as error:
            await stop_sentence_worker()
            await stop_avatar_worker()
            async with send_lock:
                if not await _safe_send(
                    {
                        "type": "error",
                        "session_id": session_id,
                        "message": str(error),
                    }
                ):
                    raise WebSocketDisconnect()
        except Exception as error:
            await stop_sentence_worker()
            await stop_avatar_worker()
            async with send_lock:
                if not await _safe_send(
                    {
                        "type": "error",
                        "session_id": session_id,
                        "message": f"Realtime pipeline failed: {error}",
                    }
                ):
                    raise WebSocketDisconnect()

    @staticmethod
    async def _stream_sentence_audio_segment(
        websocket: WebSocket,
        send_lock: asyncio.Lock,
        sentence: str,
        session_id: str,
        sentence_index: int,
    ) -> SentenceAudio:
        emotion = EmotionService.detect(sentence)
        speech_text = " ".join(sentence.split())
        audio_bytes = bytearray()
        tts_started = time.perf_counter()
        tts_first_audio_latency_ms: int | None = None

        async with send_lock:
            if not await safe_send_json(
                websocket,
                {
                    "type": "assistant.sentence",
                    "session_id": session_id,
                    "index": sentence_index,
                    "text": sentence,
                    "emotion": emotion.label,
                    "emotion_confidence": emotion.confidence,
                },
            ):
                raise WebSocketDisconnect()

        async for chunk in TTSService.stream_synthesize(speech_text, voice=emotion.label):
            if tts_first_audio_latency_ms is None:
                tts_first_audio_latency_ms = int((time.perf_counter() - tts_started) * 1000)
                async with send_lock:
                    if not await safe_send_json(
                        websocket,
                        {
                            "type": "metrics.server",
                            "session_id": session_id,
                            "index": sentence_index,
                            "name": "tts_first_audio_latency_ms",
                            "value": tts_first_audio_latency_ms,
                        },
                    ):
                        raise WebSocketDisconnect()
            audio_bytes.extend(chunk)
            async with send_lock:
                if not await safe_send_json(
                    websocket,
                    {
                        "type": "audio.chunk",
                        "session_id": session_id,
                        "index": sentence_index,
                        "format": "mp3",
                        "audio": base64.b64encode(chunk).decode("ascii"),
                        "emotion": emotion.label,
                    },
                ):
                    raise WebSocketDisconnect()

        speech_audio = bytes(audio_bytes)
        lip_sync_analysis = await asyncio.to_thread(
            LipSyncAnalysisService.analyze,
            speech_audio,
            speech_text,
        )

        async with send_lock:
            if not await safe_send_json(
                websocket,
                {
                    "type": "viseme.queue",
                    "session_id": session_id,
                    "index": sentence_index,
                    "duration_ms": lip_sync_analysis["duration_ms"],
                    "visemes": lip_sync_analysis["visemes"],
                    "profile": lip_sync_analysis["profile"],
                },
            ):
                raise WebSocketDisconnect()
            if not await safe_send_json(
                websocket,
                {
                    "type": "metrics.server",
                    "session_id": session_id,
                    "index": sentence_index,
                    "name": "viseme_analysis_ms",
                    "value": lip_sync_analysis["profile"]["analysis_ms"],
                    "details": lip_sync_analysis["profile"],
                },
            ):
                raise WebSocketDisconnect()
            if not await safe_send_json(
                websocket,
                {
                    "type": "audio.done",
                    "session_id": session_id,
                    "index": sentence_index,
                    "format": "mp3",
                    "duration_ms": lip_sync_analysis["duration_ms"],
                    "emotion": emotion.label,
                },
            ):
                raise WebSocketDisconnect()
            if not await safe_send_json(
                websocket,
                {
                    "type": "assistant.playback.ready",
                    "session_id": session_id,
                    "index": sentence_index,
                },
            ):
                raise WebSocketDisconnect()

        return SentenceAudio(
            index=sentence_index,
            sentence=sentence,
            speech_text=speech_text,
            emotion_label=emotion.label,
            emotion_confidence=emotion.confidence,
            speech_audio=speech_audio,
            lip_sync_analysis=lip_sync_analysis,
            tts_first_audio_latency_ms=tts_first_audio_latency_ms,
        )

    @staticmethod
    async def _stream_sentence_avatar(
        websocket: WebSocket,
        send_lock: asyncio.Lock,
        sentence_audio: SentenceAudio,
        session_id: str,
        avatar_order_condition: asyncio.Condition | None = None,
        avatar_order_state: dict[str, int] | None = None,
    ) -> None:
        sentence_index = sentence_audio.index
        speech_audio = sentence_audio.speech_audio
        speech_text = sentence_audio.speech_text
        emotion_label = sentence_audio.emotion_label
        audio_profile = {
            "success": True,
            "elapsed_ms": 0,
            "reason": "preserved_original_tts_audio",
            "input_bytes": len(speech_audio),
            "output_bytes": len(speech_audio),
        }

        runtime_status = AvatarService.runtime_status()
        order_claimed = False

        async with send_lock:
            if not await safe_send_json(
                websocket,
                {
                    "type": "metrics.server",
                    "session_id": session_id,
                    "index": sentence_index,
                    "name": "tts_audio_preserve_ms",
                    "value": audio_profile["elapsed_ms"],
                    "details": audio_profile,
                },
            ):
                raise WebSocketDisconnect()

        if runtime_status["musetalk_ready"] and settings.AVATAR_LOW_LATENCY_AUDIO_DRIVEN:
            async with send_lock:
                if not await safe_send_json(
                    websocket,
                    {
                        "type": "avatar.status",
                        "session_id": session_id,
                        "status": "audio_driven_lipsync",
                        "message": "Playing audio immediately while lip-sync frames stream.",
                        "emotion": emotion_label,
                        "musetalk_ready": True,
                        "liveportrait_ready": runtime_status["liveportrait_ready"],
                        "frame_streaming_ready": False,
                    },
                ):
                    raise WebSocketDisconnect()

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

                async def send_stream_start_once(payload: dict | None = None) -> None:
                    nonlocal stream_started
                    if stream_started:
                        return

                    stream_started = True
                    async with send_lock:
                        if not await safe_send_json(
                            websocket,
                            {
                                "type": "avatar.stream.start",
                                "session_id": session_id,
                                "index": sentence_index,
                                "fps": (payload or {}).get("fps", settings.MUSETALK_FPS),
                                "frame_count": (payload or {}).get("frame_count", 0),
                                "prebuffer_ms": settings.AVATAR_STREAM_PREBUFFER_MS,
                                "format": "jpeg",
                                "audio_format": "mp3",
                                "audio_feature_ms": (payload or {}).get("audio_feature_ms", 0),
                                "emotion": emotion_label,
                            },
                        ):
                            raise WebSocketDisconnect()

                async with send_lock:
                    if not await safe_send_json(
                        websocket,
                        {
                            "type": "avatar.status",
                            "session_id": session_id,
                            "status": "streaming_lipsync",
                            "message": "Streaming MuseTalk lip-sync frames.",
                            "emotion": emotion_label,
                            "musetalk_ready": True,
                            "liveportrait_ready": runtime_status["liveportrait_ready"],
                            "frame_streaming_ready": True,
                        },
                    ):
                        raise WebSocketDisconnect()

                try:
                    async with RealtimePipeline.avatar_generation_lock:
                        async for payload in AvatarService.stream_lipsync_frames(
                            session_id,
                            sentence_index,
                            speech_audio,
                        ):
                            payload_type = payload.get("type")

                            if payload_type == "stream.started":
                                await send_stream_start_once(payload)
                                continue

                            if payload_type == "frame":
                                await send_stream_start_once(payload)
                                if payload.get("index", 0) == 0:
                                    async with send_lock:
                                        if not await safe_send_json(
                                            websocket,
                                            {
                                                "type": "metrics.server",
                                                "session_id": session_id,
                                                "index": sentence_index,
                                                "name": "avatar_first_frame_latency_ms",
                                                "value": int(
                                                    (time.perf_counter() - avatar_started) * 1000
                                                ),
                                            },
                                        ):
                                            raise WebSocketDisconnect()
                                async with send_lock:
                                    if not await safe_send_json(
                                        websocket,
                                        {
                                            "type": "avatar.frame",
                                            "session_id": session_id,
                                            "index": sentence_index,
                                            "frame_index": payload.get("index", 0),
                                            "timestamp_ms": payload.get("timestamp_ms", 0),
                                            "format": "jpeg",
                                            "image": payload.get("image", ""),
                                            "emotion": emotion_label,
                                        },
                                    ):
                                        raise WebSocketDisconnect()
                                continue

                            if payload_type == "result":
                                async with send_lock:
                                    if not await safe_send_json(
                                        websocket,
                                        {
                                            "type": "avatar.stream.done",
                                            "session_id": session_id,
                                            "index": sentence_index,
                                            "frames": payload.get("frames", 0),
                                            "elapsed_ms": payload.get("elapsed_ms", 0),
                                        },
                                    ):
                                        raise WebSocketDisconnect()
                                return
                except Exception as error:
                    stream_error = str(error)
                    if stream_started:
                        async with send_lock:
                            if not await safe_send_json(
                                websocket,
                                {
                                    "type": "avatar.stream.done",
                                    "session_id": session_id,
                                    "index": sentence_index,
                                    "error": stream_error,
                                },
                            ):
                                raise WebSocketDisconnect()

                if not await safe_send_json(
                    websocket,
                    {
                        "type": "avatar.status",
                        "session_id": session_id,
                        "status": "lipsync_failed",
                        "message": stream_error or "MuseTalk frame streaming failed.",
                        "emotion": emotion_label,
                        "musetalk_ready": True,
                        "liveportrait_ready": runtime_status["liveportrait_ready"],
                        "frame_streaming_ready": False,
                    },
                ):
                    raise WebSocketDisconnect()
        finally:
            if order_claimed and avatar_order_condition and avatar_order_state is not None:
                async with avatar_order_condition:
                    avatar_order_state["next_index"] += 1
                    avatar_order_condition.notify_all()
