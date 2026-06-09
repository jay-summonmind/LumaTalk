import re


class SentenceBuffer:
    """Collect streamed text and release complete sentences for TTS."""

    _MIN_STREAM_SENTENCE_CHARS = 45
    _MAX_STREAM_SENTENCE_CHARS = 260
    _PHRASE_STREAM_CHARS = 140

    def __init__(self) -> None:
        self._buffer = ""
        self._pending_short = ""

    def _release_sentence(self, sentence: str, force: bool = False) -> list[str]:
        if not sentence:
            return []

        if (
            not force
            and not self._pending_short
            and len(sentence) < self._MIN_STREAM_SENTENCE_CHARS
        ):
            self._pending_short = sentence
            return []

        if self._pending_short:
            sentence = f"{self._pending_short} {sentence}".strip()
            self._pending_short = ""

        return self._split_long_sentence(sentence)

    def _split_long_sentence(self, sentence: str) -> list[str]:
        if len(sentence) <= self._MAX_STREAM_SENTENCE_CHARS:
            return [sentence]

        chunks: list[str] = []
        remaining = sentence.strip()
        while len(remaining) > self._MAX_STREAM_SENTENCE_CHARS:
            split_at = max(
                remaining.rfind(",", 0, self._MAX_STREAM_SENTENCE_CHARS),
                remaining.rfind(";", 0, self._MAX_STREAM_SENTENCE_CHARS),
                remaining.rfind(" and ", 0, self._MAX_STREAM_SENTENCE_CHARS),
                remaining.rfind(" but ", 0, self._MAX_STREAM_SENTENCE_CHARS),
                remaining.rfind(" ", 80, self._MAX_STREAM_SENTENCE_CHARS),
            )
            if split_at <= 0:
                split_at = self._MAX_STREAM_SENTENCE_CHARS

            chunk = remaining[:split_at].strip(" ,;")
            if chunk:
                chunks.append(chunk)
            remaining = remaining[split_at:].strip()

        if remaining:
            chunks.append(remaining)
        return chunks

    def push(self, text: str) -> list[str]:
        self._buffer += text
        sentences: list[str] = []

        while True:
            match = re.search(r"(.+?(?:[.!?]|\n+))(\s+|$)", self._buffer)
            if not match:
                break

            sentence = match.group(1).strip()
            sentences.extend(self._release_sentence(sentence))
            self._buffer = self._buffer[match.end() :]

        if not sentences and len(self._buffer) >= self._MAX_STREAM_SENTENCE_CHARS:
            split_at = max(
                self._buffer.rfind(",", 0, self._MAX_STREAM_SENTENCE_CHARS),
                self._buffer.rfind(";", 0, self._MAX_STREAM_SENTENCE_CHARS),
                self._buffer.rfind(" ", 80, self._MAX_STREAM_SENTENCE_CHARS),
            )
            if split_at > 0:
                sentence = self._buffer[:split_at].strip()
                sentences.extend(self._release_sentence(sentence, force=True))
                self._buffer = self._buffer[split_at:].strip()
        elif not sentences and len(self._buffer) >= self._PHRASE_STREAM_CHARS:
            split_at = max(
                self._buffer.rfind(",", 0, self._PHRASE_STREAM_CHARS),
                self._buffer.rfind(";", 0, self._PHRASE_STREAM_CHARS),
                self._buffer.rfind(" and ", 60, self._PHRASE_STREAM_CHARS),
                self._buffer.rfind(" but ", 60, self._PHRASE_STREAM_CHARS),
            )
            if split_at >= self._MIN_STREAM_SENTENCE_CHARS:
                sentence = self._buffer[:split_at].strip(" ,;")
                sentences.extend(self._release_sentence(sentence, force=True))
                self._buffer = self._buffer[split_at:].strip()

        return sentences

    def flush(self) -> str:
        remaining = self._buffer.strip()
        self._buffer = ""
        if self._pending_short:
            remaining = f"{self._pending_short} {remaining}".strip()
            self._pending_short = ""
        return remaining
