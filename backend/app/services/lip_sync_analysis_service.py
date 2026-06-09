import math
import shutil
import subprocess
import sys
import time
from array import array
from typing import Any


class LipSyncAnalysisService:
    """Audio-clock lip-sync metadata generated from the actual TTS audio bytes."""

    sample_rate = 16_000
    window_ms = 20
    hop_ms = 10
    silence_rms = 0.012
    _torch_probe: dict[str, Any] | None = None

    _viseme_blendshapes: dict[str, dict[str, float]] = {
        "neutral": {
            "jawOpen": 0.0,
            "mouthClose": 0.65,
            "mouthFunnel": 0.0,
            "mouthPucker": 0.0,
            "mouthSmile": 0.0,
            "mouthWide": 0.0,
            "mouthPress": 0.0,
        },
        "BMP": {"jawOpen": 0.08, "mouthClose": 0.92, "mouthPress": 0.55},
        "FV": {"jawOpen": 0.18, "mouthClose": 0.25, "mouthFunnel": 0.12},
        "A": {"jawOpen": 0.62, "mouthWide": 0.16, "mouthClose": 0.0},
        "E": {"jawOpen": 0.32, "mouthWide": 0.58, "mouthSmile": 0.28},
        "O": {"jawOpen": 0.45, "mouthFunnel": 0.62, "mouthPucker": 0.3},
        "U": {"jawOpen": 0.28, "mouthFunnel": 0.74, "mouthPucker": 0.58},
        "DENTAL": {"jawOpen": 0.26, "mouthWide": 0.3, "mouthClose": 0.08},
        "KG": {"jawOpen": 0.38, "mouthWide": 0.12},
        "R": {"jawOpen": 0.28, "mouthFunnel": 0.35, "mouthPucker": 0.24},
        "CH": {"jawOpen": 0.34, "mouthFunnel": 0.28, "mouthWide": 0.22},
        "sil": {"jawOpen": 0.0, "mouthClose": 0.74},
    }

    @classmethod
    def analyze(cls, audio_data: bytes, transcript: str) -> dict[str, Any]:
        started = time.perf_counter()
        samples, decode_profile = cls._decode_to_pcm(audio_data)
        duration_ms = cls._duration_ms(samples)
        rms_started = time.perf_counter()
        rms_profile = cls._rms_windows(samples)
        rms_profile["analysis_ms"] = int((time.perf_counter() - rms_started) * 1000)
        # Pass samples to timestamping so advanced aligners can optionally be used
        visemes = cls._timestamp_visemes(transcript, duration_ms, rms_profile["windows"], samples)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        return {
            "duration_ms": duration_ms,
            "visemes": visemes,
            "profile": {
                "analysis_ms": elapsed_ms,
                "decode": decode_profile,
                "rms": {
                    key: value for key, value in rms_profile.items() if key != "windows"
                },
                "viseme_count": len(visemes),
                "sample_rate": cls.sample_rate,
            },
        }

    @classmethod
    def _decode_to_pcm(cls, audio_data: bytes) -> tuple[list[float], dict[str, Any]]:
        started = time.perf_counter()
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not audio_data:
            return [], {
                "success": False,
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                "error": "ffmpeg_missing_or_empty_audio",
            }

        try:
            result = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    "pipe:0",
                    "-f",
                    "s16le",
                    "-ac",
                    "1",
                    "-ar",
                    str(cls.sample_rate),
                    "pipe:1",
                ],
                input=audio_data,
                capture_output=True,
                timeout=20,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return [], {
                "success": False,
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                "error": str(error),
            }

        if result.returncode != 0 or not result.stdout:
            return [], {
                "success": False,
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                "error": result.stderr.decode("utf-8", "ignore")[:240],
            }

        pcm = array("h")
        pcm.frombytes(result.stdout)
        if sys.byteorder == "big":
            pcm.byteswap()

        return [sample / 32768.0 for sample in pcm], {
            "success": True,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "samples": len(pcm),
        }

    @classmethod
    def _duration_ms(cls, samples: list[float]) -> int:
        if not samples:
            return 0
        return max(1, int((len(samples) / cls.sample_rate) * 1000))

    @classmethod
    def _rms_windows(cls, samples: list[float]) -> dict[str, Any]:
        if not samples:
            return {
                "windows": [],
                "gpu_available": False,
                "device": "none",
                "backend": "none",
                "window_count": 0,
            }

        probe = cls._torch_status()
        if probe["cuda_available"]:
            try:
                return cls._rms_windows_torch(samples, probe)
            except Exception as error:
                probe = {**probe, "gpu_error": str(error)}

        windows = cls._rms_windows_cpu(samples)
        return {
            "windows": windows,
            "gpu_available": False,
            "device": probe.get("device", "cpu"),
            "backend": "cpu",
            "window_count": len(windows),
            "torch_cuda": probe.get("torch_cuda", ""),
            "gpu_error": probe.get("gpu_error", ""),
        }

    @classmethod
    def _rms_windows_cpu(cls, samples: list[float]) -> list[dict[str, float]]:
        window_size = max(1, int(cls.sample_rate * cls.window_ms / 1000))
        hop_size = max(1, int(cls.sample_rate * cls.hop_ms / 1000))
        windows: list[dict[str, float]] = []
        for start in range(0, max(1, len(samples) - window_size + 1), hop_size):
            chunk = samples[start : start + window_size]
            if not chunk:
                continue
            rms = math.sqrt(sum(sample * sample for sample in chunk) / len(chunk))
            windows.append(
                {
                    "time_ms": (start / cls.sample_rate) * 1000,
                    "rms": min(1.0, rms),
                }
            )
        return windows

    @classmethod
    def _rms_windows_torch(
        cls,
        samples: list[float],
        probe: dict[str, Any],
    ) -> dict[str, Any]:
        import torch  # type: ignore

        window_size = max(1, int(cls.sample_rate * cls.window_ms / 1000))
        hop_size = max(1, int(cls.sample_rate * cls.hop_ms / 1000))
        started = time.perf_counter()
        with torch.inference_mode():
            cpu_tensor = torch.tensor(samples, dtype=torch.float32, pin_memory=True)
            gpu_tensor = cpu_tensor.to("cuda", non_blocking=True)
            if gpu_tensor.numel() < window_size:
                frame_rms = torch.sqrt(torch.mean(gpu_tensor * gpu_tensor)).reshape(1)
            else:
                frames = gpu_tensor.unfold(0, window_size, hop_size)
                frame_rms = torch.sqrt(torch.mean(frames * frames, dim=1))
            rms_values = frame_rms.detach().cpu().tolist()

        windows = [
            {"time_ms": (index * hop_size / cls.sample_rate) * 1000, "rms": min(1.0, float(rms))}
            for index, rms in enumerate(rms_values)
        ]
        return {
            "windows": windows,
            "gpu_available": True,
            "device": probe.get("device", "cuda"),
            "backend": "torch_cuda",
            "torch_cuda": probe.get("torch_cuda", ""),
            "window_count": len(windows),
            "gpu_elapsed_ms": int((time.perf_counter() - started) * 1000),
            "mixed_precision": "safe_for_model_inference_not_rms",
            "pinned_memory": True,
            "non_blocking_transfer": True,
        }

    @classmethod
    def _torch_status(cls) -> dict[str, Any]:
        if cls._torch_probe is not None:
            return cls._torch_probe

        try:
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
            cls._torch_probe = {
                "cuda_available": cuda_available,
                "torch_cuda": str(torch.version.cuda or ""),
                "device": torch.cuda.get_device_name(0) if cuda_available else "cpu",
            }
        except Exception as error:
            cls._torch_probe = {
                "cuda_available": False,
                "torch_cuda": "",
                "device": "cpu",
                "gpu_error": str(error),
            }
        return cls._torch_probe

    @classmethod
    def _timestamp_visemes(
        cls,
        transcript: str,
        duration_ms: int,
        rms_windows: list[dict[str, float]],
        samples: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        if duration_ms <= 0:
            return []

        # Realtime playback must never wait on heavyweight aligners. We use the
        # final TTS duration plus audio RMS windows for timing/energy, and the
        # transcript for fast viseme selection.
        units = cls._text_to_viseme_units(transcript)
        if not units:
            return [
                cls._event(0, duration_ms, "sil", 0.0),
            ]

        total_weight = sum(weight for _, weight in units) or 1.0
        peak_rms = max((window["rms"] for window in rms_windows), default=0.0)
        speech_energy_floor = max(0.035, peak_rms * 0.38)
        cursor = 0.0
        events: list[dict[str, Any]] = []
        for index, (viseme, weight) in enumerate(units):
            end = duration_ms if index == len(units) - 1 else cursor + duration_ms * (weight / total_weight)
            start_ms = int(round(cursor))
            end_ms = max(start_ms + 12, int(round(end)))
            energy = cls._energy_at((start_ms + end_ms) / 2, rms_windows)
            if viseme == "sil":
                events.append(cls._event(start_ms, min(duration_ms, end_ms), "sil", energy))
            else:
                events.append(
                    cls._event(
                        start_ms,
                        min(duration_ms, end_ms),
                        viseme,
                        max(energy, speech_energy_floor),
                    )
                )
            cursor = end

        return cls._merge_neutral(events)

    @classmethod
    def _text_to_viseme_units(cls, transcript: str) -> list[tuple[str, float]]:
        import re

        units = []
        text = transcript.strip()
        if not text:
            return units

        # Tokenize into words and punctuation
        tokens = re.findall(r"\w+|[.,;:!?]", text.lower())

        def estimate_syllables(word: str) -> int:
            groups = re.findall(r"[aeiouy]+", word)
            return max(1, len(groups))

        for token in tokens:
            if token in ".!?":
                units.append(("sil", 3.4))
                continue
            if token in ",;:":
                units.append(("sil", 2.1))
                continue
            if token.isspace() or not token:
                units.append(("sil", 0.65))
                continue

            word_units: list[tuple[str, float]] = []
            position = 0
            while position < len(token):
                char = token[position]
                pair = token[position : position + 2]
                if pair in {"ch", "sh", "zh", "jh"}:
                    word_units.append(("CH", 0.46))
                    position += 2
                    continue
                if pair == "th":
                    word_units.append(("DENTAL", 0.42))
                    position += 2
                    continue
                if char in "pbm":
                    word_units.append(("BMP", 0.38))
                elif char in "fv":
                    word_units.append(("FV", 0.34))
                elif char in "tdnlszc":
                    word_units.append(("DENTAL", 0.32))
                elif char in "kgqx":
                    word_units.append(("KG", 0.34))
                elif char == "r":
                    word_units.append(("R", 0.34))
                elif char == "a":
                    word_units.append(("A", 0.72))
                elif char in "ei":
                    word_units.append(("E", 0.68))
                elif char == "o":
                    word_units.append(("O", 0.72))
                elif char in "uwy":
                    word_units.append(("U", 0.68))
                else:
                    word_units.append(("neutral", 0.24))
                position += 1

            syllables = estimate_syllables(token)
            target_weight = max(0.8, syllables * 1.15)
            source_weight = sum(weight for _, weight in word_units) or 1.0
            units.extend(
                (viseme, max(0.12, weight * target_weight / source_weight))
                for viseme, weight in cls._collapse_repeated_units(word_units)
            )
            units.append(("neutral", 0.12))

        return units

    @staticmethod
    def _collapse_repeated_units(units: list[tuple[str, float]]) -> list[tuple[str, float]]:
        collapsed: list[tuple[str, float]] = []
        for viseme, weight in units:
            if collapsed and collapsed[-1][0] == viseme:
                previous_viseme, previous_weight = collapsed[-1]
                collapsed[-1] = (previous_viseme, previous_weight + weight)
            else:
                collapsed.append((viseme, weight))
        return collapsed

    @classmethod
    def _units_from_audio_alignment(cls, samples: list[float], transcript: str) -> list[tuple[str, float]]:
        """
        Try to produce viseme units by running an audio aligner (if available).
        This method intentionally makes external dependencies optional — if required
        packages (like whisper or phonemizer) are not installed, it will raise
        and the caller will fall back to text heuristics.
        """
        # Try to use OpenAI/Whisper for word-level timestamps when available.
        try:
            import numpy as _np  # type: ignore
            try:
                import whisper  # type: ignore
            except Exception:
                raise

            # build a temporary waveform from samples
            audio = _np.array(samples, dtype=_np.float32)
            model = whisper.load_model("small")
            # use word_timestamps if supported; this call may differ between whisper forks
            result = model.transcribe(audio, word_timestamps=True, language="en")
            words = result.get("segments", [])
            units: list[tuple[str, float]] = []
            for segment in words:
                # each segment has text and start/end times (seconds)
                text = segment.get("text", "").strip()
                start_s = segment.get("start", 0.0)
                end_s = segment.get("end", start_s)
                dur_ms = max(1.0, (end_s - start_s) * 1000.0)
                # map word to syllables and produce per-syllable viseme entries
                # reuse text->viseme heuristics but with duration-aware weights
                syll_count = max(1, len([m for m in __import__("re").findall(r"[aeiouy]+", text.lower())]))
                per = dur_ms / syll_count
                # simple vowel mapping for each syllable
                for m in range(syll_count):
                    # pick a representative viseme for the syllable
                    if __import__("re").search(r"[aeiou]", text.lower()):
                        vowel = __import__("re").search(r"[aeiou]", text.lower()).group(0)
                        if vowel == "a":
                            units.append(("A", per))
                        elif vowel in "ei":
                            units.append(("E", per))
                        elif vowel == "o":
                            units.append(("O", per))
                        elif vowel in "uw":
                            units.append(("U", per))
                        else:
                            units.append(("neutral", per))
                    else:
                        units.append(("neutral", per))

            return units
        except Exception:
            # any failure -> surface to caller so fallback is used
            raise

    @classmethod
    def _energy_at(cls, time_ms: float, windows: list[dict[str, float]]) -> float:
        if not windows:
            return 0.5
        nearest = min(windows, key=lambda window: abs(window["time_ms"] - time_ms))
        return float(nearest["rms"])

    @classmethod
    def _event(cls, start_ms: int, end_ms: int, viseme: str, energy: float) -> dict[str, Any]:
        blendshapes = {
            **cls._viseme_blendshapes["neutral"],
            **cls._viseme_blendshapes.get(viseme, {}),
        }
        energy_gain = min(1.0, max(0.0, energy / 0.11))
        blendshapes["jawOpen"] = min(
            1.0,
            blendshapes.get("jawOpen", 0.0) * 0.55 + energy_gain * 0.55,
        )
        if viseme == "sil":
            blendshapes = cls._viseme_blendshapes["sil"]

        return {
            "start_ms": start_ms,
            "end_ms": max(start_ms, end_ms),
            "viseme": viseme,
            "energy": round(energy, 5),
            "blendshapes": {
                key: round(value, 4) for key, value in blendshapes.items()
            },
        }

    @staticmethod
    def _merge_neutral(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        for event in events:
            if (
                merged
                and event["viseme"] == "sil"
                and merged[-1]["viseme"] == "sil"
                and event["start_ms"] <= merged[-1]["end_ms"] + 35
            ):
                merged[-1]["end_ms"] = event["end_ms"]
                merged[-1]["energy"] = min(merged[-1]["energy"], event["energy"])
                continue
            merged.append(event)
        return merged
