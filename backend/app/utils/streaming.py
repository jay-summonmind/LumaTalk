import re


class SentenceBuffer:
    """Collect streamed text and release complete sentences for TTS."""

    def __init__(self) -> None:
        self._buffer = ""

    def push(self, text: str) -> list[str]:
        self._buffer += text
        sentences: list[str] = []

        while True:
            match = re.search(r"(.+?[.!?])(\s+|$)", self._buffer)
            if not match:
                break

            sentence = match.group(1).strip()
            if sentence:
                sentences.append(sentence)
            self._buffer = self._buffer[match.end() :]

        if not sentences and len(self._buffer) >= 120:
            split_at = max(
                self._buffer.rfind(",", 0, 120),
                self._buffer.rfind(";", 0, 120),
                self._buffer.rfind(" ", 80, 120),
            )
            if split_at > 0:
                sentence = self._buffer[:split_at].strip()
                if sentence:
                    sentences.append(sentence)
                self._buffer = self._buffer[split_at:].strip()

        return sentences

    def flush(self) -> str:
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining
