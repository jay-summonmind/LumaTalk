from dataclasses import dataclass


@dataclass(frozen=True)
class EmotionResult:
    label: str
    confidence: float


class EmotionService:
    """Small deterministic emotion classifier for routing voice and avatar cues.

    This intentionally stays lightweight and local so it cannot block realtime
    turns. It can be replaced by a model-backed classifier without changing the
    event contract.
    """

    _KEYWORDS = {
        "happy": {
            "great",
            "awesome",
            "good",
            "love",
            "happy",
            "thanks",
            "thank",
            "nice",
            "perfect",
            "excellent",
        },
        "sad": {
            "sad",
            "sorry",
            "upset",
            "hurt",
            "lonely",
            "bad",
            "cry",
            "lost",
        },
        "concerned": {
            "problem",
            "issue",
            "worried",
            "confused",
            "error",
            "bug",
            "fail",
            "broken",
            "help",
        },
        "excited": {
            "wow",
            "amazing",
            "excited",
            "launch",
            "ship",
            "finally",
            "yes",
        },
    }

    @classmethod
    def detect(cls, text: str) -> EmotionResult:
        normalized = text.lower()
        scores = {
            label: sum(1 for keyword in keywords if keyword in normalized)
            for label, keywords in cls._KEYWORDS.items()
        }
        label, score = max(scores.items(), key=lambda item: item[1])
        if score <= 0:
            return EmotionResult(label="neutral", confidence=0.5)

        return EmotionResult(label=label, confidence=min(0.95, 0.55 + score * 0.15))
