#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.services.lip_sync_analysis_service import LipSyncAnalysisService


def main():
    if len(sys.argv) < 3:
        print("Usage: test_lipsync.py <audio_file> <transcript>")
        return
    audio_path = Path(sys.argv[1])
    transcript = sys.argv[2]
    if not audio_path.exists():
        print("Audio file not found:", audio_path)
        return

    audio_bytes = audio_path.read_bytes()
    result = LipSyncAnalysisService.analyze(audio_bytes, transcript)
    import json

    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
