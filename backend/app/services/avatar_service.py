import asyncio
import atexit
import os
import subprocess
import json
import signal
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator

from app.core.config import settings

BACKEND_ROOT = Path(__file__).resolve().parents[2]


def resolve_backend_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return BACKEND_ROOT / candidate


class AvatarService:
    """Avatar runtime checks and guarded access to local lip-sync engines."""

    _worker_process: subprocess.Popen | None = None
    _worker_lock = threading.Lock()
    _stale_workers_cleaned = False
    _worker_stderr: Any = None

    @staticmethod
    def runtime_status() -> dict[str, Any]:
        """Return real readiness without importing heavy GPU engines in the API process."""
        image_path = resolve_backend_path(settings.AVATAR_IMAGE_PATH)
        musetalk_root = Path(settings.MUSETALK_ROOT)
        liveportrait_root = Path(settings.LIVEPORTRAIT_ROOT)

        musetalk_files = [
            musetalk_root / "scripts" / "realtime_inference.py",
            musetalk_root / "models" / "musetalkV15" / "unet.pth",
            musetalk_root / "models" / "whisper" / "pytorch_model.bin",
            musetalk_root / "models" / "sd-vae" / "diffusion_pytorch_model.bin",
        ]
        liveportrait_files = [
            liveportrait_root / "src" / "live_portrait_pipeline.py",
            liveportrait_root
            / "pretrained_weights"
            / "liveportrait"
            / "base_models"
            / "spade_generator.pth",
            liveportrait_root
            / "pretrained_weights"
            / "liveportrait"
            / "retargeting_models"
            / "stitching_retargeting_module.pth",
        ]

        liveportrait_missing = [str(path) for path in liveportrait_files if not path.exists()]
        missing = AvatarService._missing_files(image_path, musetalk_files, liveportrait_files)
        musetalk_ready = all(path.exists() for path in musetalk_files)
        liveportrait_ready = all(path.exists() for path in liveportrait_files)
        status = "missing_asset"
        mode = "unavailable"
        progress = 0

        if image_path.exists() and musetalk_ready:
            status = "lipsync_ready"
            mode = "musetalk"
            progress = 100
        elif image_path.exists():
            status = "static_fallback"
            mode = "audio_reactive_static"
            progress = 35

        return {
            "success": True,
            "status": status,
            "mode": mode,
            "progress": progress,
            "image_url": settings.AVATAR_PUBLIC_URL if image_path.exists() else None,
            "emotion": settings.DEFAULT_EMOTION,
            "musetalk_ready": musetalk_ready,
            "liveportrait_ready": liveportrait_ready,
            "frame_streaming_ready": musetalk_ready,
            "missing_files": missing,
            "message": AvatarService._status_message(
                image_path.exists(),
                musetalk_ready,
                liveportrait_missing,
                missing,
            ),
        }

    @staticmethod
    def verify_gpu_runtime() -> dict[str, Any]:
        """Probe torch CUDA from both isolated avatar environments."""
        return {
            "musetalk": AvatarService._probe_python(settings.AVATAR_PYTHON),
            "liveportrait": AvatarService._probe_python(settings.LIVEPORTRAIT_PYTHON),
        }

    @staticmethod
    def _probe_python(python_path: str) -> dict[str, Any]:
        """Run a lightweight torch probe without loading avatar models."""
        command = [
            python_path,
            "-c",
            (
                "import torch; "
                "print(torch.__version__); "
                "print(torch.version.cuda); "
                "print(torch.cuda.is_available()); "
                "print(torch.backends.cudnn.is_available()); "
                "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
            ),
        ]
        env = os.environ.copy()
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
            check=False,
        )
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        return {
            "success": result.returncode == 0,
            "returncode": result.returncode,
            "python": python_path,
            "torch_version": lines[0] if len(lines) > 0 else "",
            "torch_cuda": lines[1] if len(lines) > 1 else "",
            "cuda_available": lines[2] == "True" if len(lines) > 2 else False,
            "cudnn_available": lines[3] == "True" if len(lines) > 3 else False,
            "device": lines[4] if len(lines) > 4 else "",
            "stderr": result.stderr.strip(),
        }

    @staticmethod
    async def generate(
        session_id: str,
        audio_data: bytes | None = None,
        emotion: str = "neutral",
    ) -> dict[str, Any]:
        """Reject fake generation until MuseTalk frame execution is fully verified."""
        status = AvatarService.runtime_status()
        if not status["musetalk_ready"]:
            return {
                "success": False,
                "session_id": session_id,
                "emotion": emotion,
                "video_url": None,
                "frame_count": 0,
                "provider": "musetalk",
                "error": "MuseTalk assets are not fully ready.",
            }

        if audio_data:
            result = AvatarService.generate_lipsync_clip(session_id, 0, audio_data)
            return {
                "success": result["success"],
                "session_id": session_id,
                "emotion": emotion,
                "video_url": result.get("video_url"),
                "frame_count": 0,
                "provider": "musetalk",
                "error": result.get("error"),
            }

        return {
            "success": False,
            "session_id": session_id,
            "emotion": emotion,
            "video_url": None,
            "frame_count": 0,
            "provider": "musetalk",
            "error": "Audio data is required for MuseTalk lip-sync generation.",
        }

    @staticmethod
    def generate_lipsync_clip(
        session_id: str,
        sentence_index: int,
        audio_data: bytes,
    ) -> dict[str, Any]:
        """Generate a real MuseTalk MP4 clip with embedded audio for one sentence."""
        status = AvatarService.runtime_status()
        if not status["musetalk_ready"]:
            return {
                "success": False,
                "error": status["message"],
                "provider": "musetalk",
            }

        if not audio_data:
            return {
                "success": False,
                "error": "No audio data was provided for lip-sync generation.",
                "provider": "musetalk",
            }

        output_root = resolve_backend_path(settings.AVATAR_OUTPUT_DIR).resolve()
        work_dir = output_root / session_id / f"sentence_{sentence_index:03d}"
        work_dir.mkdir(parents=True, exist_ok=True)

        audio_path = work_dir / "speech.mp3"
        config_path = work_dir / "inference.yaml"
        result_name = f"avatar_{sentence_index:03d}.mp4"
        audio_path.write_bytes(audio_data)
        config_path.write_text(
            "\n".join(
                [
                    "task_0:",
                    f' video_path: "{resolve_backend_path(settings.AVATAR_IMAGE_PATH).resolve()}"',
                    f' audio_path: "{audio_path.resolve()}"',
                    f' result_name: "{result_name}"',
                    "",
                ]
            ),
            encoding="utf-8",
        )

        started = time.perf_counter()
        video_path = work_dir / result_name
        try:
            worker_result = AvatarService._run_worker_job(
                audio_path=audio_path,
                output_name=result_name,
                target_path=video_path,
            )
        except Exception as error:
            return {
                "success": False,
                "error": str(error),
                "provider": "musetalk",
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
            }

        relative_path = video_path.relative_to(output_root)
        return {
            "success": worker_result["success"],
            "provider": "musetalk",
            "video_url": f"{settings.AVATAR_OUTPUT_PUBLIC_URL}/{relative_path.as_posix()}",
            "elapsed_ms": worker_result.get("elapsed_ms", 0),
            "bytes": video_path.stat().st_size if video_path.exists() else 0,
            "error": worker_result.get("error"),
        }

    @staticmethod
    def _run_worker_job(
        audio_path: Path,
        output_name: str,
        target_path: Path,
    ) -> dict[str, Any]:
        with AvatarService._worker_lock:
            process = AvatarService._ensure_worker()
            assert process.stdin is not None
            assert process.stdout is not None

            process.stdin.write(
                json.dumps(
                    {
                        "audio_path": str(audio_path.resolve()),
                        "output_name": output_name,
                        "target_path": str(target_path.resolve()),
                    }
                )
                + "\n"
            )
            process.stdin.flush()

            line = process.stdout.readline()
            if not line:
                AvatarService._worker_process = None
                raise RuntimeError("MuseTalk worker stopped before returning a result.")

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(
                    f"MuseTalk worker returned invalid JSON: {line[:160].strip()}"
                ) from error
            if not payload.get("success"):
                raise RuntimeError(payload.get("error", "MuseTalk worker failed."))

            return payload

    @staticmethod
    async def stream_lipsync_frames(
        session_id: str,
        sentence_index: int,
        audio_data: bytes,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield MuseTalk JPEG frames directly from the warm worker without writing a video."""
        status = AvatarService.runtime_status()
        if not status["musetalk_ready"]:
            raise RuntimeError(status["message"])

        if not audio_data:
            raise RuntimeError("No audio data was provided for lip-sync generation.")

        output_root = resolve_backend_path(settings.AVATAR_OUTPUT_DIR).resolve()
        work_dir = output_root / session_id / f"sentence_{sentence_index:03d}"
        work_dir.mkdir(parents=True, exist_ok=True)

        audio_path = work_dir / "speech.mp3"
        audio_path.write_bytes(
            AvatarService._audio_with_minimum_lipsync_duration(audio_data)
        )

        await asyncio.to_thread(AvatarService._worker_lock.acquire)
        try:
            process = await asyncio.to_thread(AvatarService._ensure_worker)
            assert process.stdin is not None
            assert process.stdout is not None

            process.stdin.write(
                json.dumps(
                    {
                        "type": "stream",
                        "audio_path": str(audio_path.resolve()),
                        "jpeg_quality": 82,
                    }
                )
                + "\n"
            )
            process.stdin.flush()

            while True:
                line = await asyncio.to_thread(process.stdout.readline)
                if not line:
                    AvatarService._worker_process = None
                    raise RuntimeError("MuseTalk worker stopped during frame streaming.")

                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(
                        f"MuseTalk worker returned invalid JSON: {line[:160].strip()}"
                    ) from error

                if payload.get("type") == "frame":
                    yield payload
                    continue

                if payload.get("type") == "stream.started":
                    yield payload
                    continue

                if payload.get("type") == "result":
                    if not payload.get("success"):
                        raise RuntimeError(payload.get("error", "MuseTalk worker failed."))
                    yield payload
                    break
        finally:
            AvatarService._worker_lock.release()

    @staticmethod
    def _audio_with_minimum_lipsync_duration(audio_data: bytes) -> bytes:
        """Pad very short speech for MuseTalk while keeping client playback untouched."""
        minimum_ms = max(0, settings.AVATAR_MIN_LIPSYNC_AUDIO_MS)
        if minimum_ms <= 0:
            return audio_data

        duration_ms = AvatarService._audio_duration_ms(audio_data)
        if duration_ms is None or duration_ms >= minimum_ms:
            return audio_data

        output_root = resolve_backend_path(settings.AVATAR_OUTPUT_DIR).resolve()
        temp_dir = output_root / "_audio_padding"
        temp_dir.mkdir(parents=True, exist_ok=True)
        token = f"{int(time.time() * 1000)}_{os.getpid()}_{threading.get_ident()}"
        input_path = temp_dir / f"{token}.mp3"
        output_path = temp_dir / f"{token}_padded.mp3"
        input_path.write_bytes(audio_data)

        try:
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(input_path),
                    "-af",
                    f"apad=whole_dur={minimum_ms / 1000:.3f}",
                    "-t",
                    f"{minimum_ms / 1000:.3f}",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if result.returncode != 0 or not output_path.exists():
                return audio_data

            return output_path.read_bytes()
        finally:
            input_path.unlink(missing_ok=True)
            output_path.unlink(missing_ok=True)

    @staticmethod
    def _audio_duration_ms(audio_data: bytes) -> int | None:
        output_root = resolve_backend_path(settings.AVATAR_OUTPUT_DIR).resolve()
        temp_dir = output_root / "_audio_probe"
        temp_dir.mkdir(parents=True, exist_ok=True)
        token = f"{int(time.time() * 1000)}_{os.getpid()}_{threading.get_ident()}"
        audio_path = temp_dir / f"{token}.mp3"
        audio_path.write_bytes(audio_data)

        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(audio_path),
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if result.returncode != 0:
                return None

            return int(float(result.stdout.strip()) * 1000)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None
        finally:
            audio_path.unlink(missing_ok=True)

    @staticmethod
    def _ensure_worker() -> subprocess.Popen:
        process = AvatarService._worker_process
        if process and process.poll() is None:
            return process

        output_root = resolve_backend_path(settings.AVATAR_OUTPUT_DIR).resolve()
        runtime_dir = output_root / "_musetalk_runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        AvatarService._cleanup_stale_workers()

        env = os.environ.copy()
        env["PYTHONPATH"] = "."
        env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("TORCH_CUDNN_V8_API_ENABLED", "1")
        env.setdefault("CUDA_MODULE_LOADING", "LAZY")
        command = [
            settings.AVATAR_PYTHON,
            "lumatalk_worker.py",
            "--avatar-image",
            str(resolve_backend_path(settings.AVATAR_IMAGE_PATH).resolve()),
            "--result-dir",
            str(runtime_dir),
            "--batch-size",
            str(settings.MUSETALK_BATCH_SIZE),
            "--bbox-shift",
            str(settings.MUSETALK_BBOX_SHIFT),
            "--fps",
            str(settings.MUSETALK_FPS),
            "--audio-padding-left",
            str(settings.MUSETALK_AUDIO_PADDING_LEFT),
            "--audio-padding-right",
            str(settings.MUSETALK_AUDIO_PADDING_RIGHT),
        ]
        AvatarService._close_worker_stderr()
        stderr_path = runtime_dir / "worker.stderr.log"
        AvatarService._worker_stderr = stderr_path.open("a", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=settings.MUSETALK_ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=AvatarService._worker_stderr,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        assert process.stdout is not None
        line = process.stdout.readline()
        if not line:
            AvatarService._worker_process = None
            raise RuntimeError("MuseTalk worker failed to start.")

        payload = json.loads(line)
        if payload.get("type") != "ready":
            AvatarService._worker_process = None
            raise RuntimeError(f"MuseTalk worker returned invalid startup payload: {payload}")

        AvatarService._worker_process = process
        return process

    @staticmethod
    def _cleanup_stale_workers() -> None:
        if AvatarService._stale_workers_cleaned:
            return

        AvatarService._stale_workers_cleaned = True
        result = subprocess.run(
            ["ps", "-eo", "pid=,args="],
            capture_output=True,
            text=True,
            check=False,
        )
        current_pid = os.getpid()
        avatar_image = str(resolve_backend_path(settings.AVATAR_IMAGE_PATH).resolve())
        stale_pids: list[int] = []
        for line in result.stdout.splitlines():
            if "lumatalk_worker.py" not in line or avatar_image not in line:
                continue
            raw_pid = line.strip().split(maxsplit=1)[0]
            try:
                pid = int(raw_pid)
            except ValueError:
                continue
            if pid == current_pid:
                continue
            stale_pids.append(pid)

        for pid in stale_pids:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except ProcessLookupError:
                continue
            except PermissionError:
                continue

        if stale_pids:
            time.sleep(1.5)

        for pid in stale_pids:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                continue
            except PermissionError:
                continue

    @staticmethod
    def _close_worker_stderr() -> None:
        stderr = AvatarService._worker_stderr
        if stderr and not stderr.closed:
            stderr.close()
        AvatarService._worker_stderr = None

    @staticmethod
    def shutdown_worker() -> None:
        process = AvatarService._worker_process
        AvatarService._worker_process = None
        if process and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except PermissionError:
                process.terminate()
        AvatarService._close_worker_stderr()

    @staticmethod
    async def stream_generate(
        session_id: str,
        emotion: str = "neutral",
    ):
        """Expose the current avatar still frame; no fake lip-sync frames are emitted."""
        status = AvatarService.runtime_status()
        if status["image_url"]:
            yield {
                "success": True,
                "session_id": session_id,
                "emotion": emotion,
                "frame_index": 0,
                "frame_url": status["image_url"],
                "provider": "static_avatar",
            }

    @staticmethod
    def _status_message(
        image_ready: bool,
        musetalk_ready: bool,
        liveportrait_missing: list[str],
        missing: list[str],
    ) -> str:
        if image_ready and musetalk_ready:
            if liveportrait_missing:
                return "MuseTalk lip-sync worker is ready; LivePortrait emotion weights are still missing."
            return "MuseTalk lip-sync worker is ready."

        if missing:
            preview = ", ".join(missing[:3])
            suffix = "..." if len(missing) > 3 else ""
            return f"Static avatar fallback active. Missing files: {preview}{suffix}"

        return "Avatar image and lip-sync model checkpoints are present."

    @staticmethod
    def _missing_files(
        image_path: Path,
        musetalk_files: list[Path],
        liveportrait_files: list[Path],
    ) -> list[str]:
        return [
            str(path)
            for path in [image_path, *musetalk_files, *liveportrait_files]
            if not path.exists()
        ]


atexit.register(AvatarService.shutdown_worker)
