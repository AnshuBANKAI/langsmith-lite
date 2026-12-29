from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ScoreOutput:
    scorer_name: str
    value: float        # 0.0 to 1.0
    passed: bool
    reason: str | None = None


def exact_match(output: dict[str, Any], expected: dict[str, Any] | None) -> ScoreOutput:
    if not expected or "text" not in expected:
        return ScoreOutput("exact_match", 1.0, True, "no expected text")
    got = str(output.get("text", "")).strip().lower()
    exp = str(expected["text"]).strip().lower()
    ok = got == exp
    return ScoreOutput("exact_match", 1.0 if ok else 0.0, ok, None if ok else f"got={got!r}")


def contains_keywords(output: dict[str, Any], expected: dict[str, Any] | None) -> ScoreOutput:
    keywords = (expected or {}).get("must_include", [])
    if not keywords:
        return ScoreOutput("contains_keywords", 1.0, True, "no keywords configured")
    text = str(output.get("text", "")).lower()
    hits = [k for k in keywords if str(k).lower() in text]
    score = len(hits) / len(keywords)
    missing = [k for k in keywords if k not in hits]
    return ScoreOutput(
        "contains_keywords",
        round(score, 4),
        score == 1.0,
        None if not missing else f"missing={missing}",
    )


def json_valid(output: dict[str, Any], expected: dict[str, Any] | None) -> ScoreOutput:
    raw = str(output.get("text", "")).strip()
    try:
        parsed = json.loads(raw)
        required_keys = (expected or {}).get("required_keys", [])
        missing = [k for k in required_keys if k not in parsed]
        if missing:
            return ScoreOutput("json_valid", 0.5, False, f"missing keys={missing}")
        return ScoreOutput("json_valid", 1.0, True, "valid json")
    except json.JSONDecodeError as exc:
        return ScoreOutput("json_valid", 0.0, False, f"invalid json: {exc.msg}")


DEFAULT_SCORERS: list[Callable[[dict[str, Any], dict[str, Any] | None], ScoreOutput]] = [
    contains_keywords,
]