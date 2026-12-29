from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass

from google import genai
from google.genai import types


@dataclass(frozen=True)
class PairwiseJudgment:
    score_a: float          # 0.0, 0.5, or 1.0 averaged across both orders
    score_b: float
    position_consistent: bool
    reason: str
    judge_model: str


_RUBRIC_PROMPT = """You are an impartial evaluator. Compare Answer 1 and Answer 2 against the rubric.

User Input:
{input_text}

Reference / Expected (if any):
{expected_text}

Rubric:
{rubric}

Answer 1:
{ans_1}

Answer 2:
{ans_2}

Respond ONLY with valid JSON:
{{"winner": "1" | "2" | "tie", "reason": "<one short sentence>"}}"""


def _call_with_backoff(client: genai.Client, model: str, prompt: str, max_retries: int = 5) -> dict:
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            return json.loads(resp.text)
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                sleep_s = (2 ** attempt) + random.uniform(0.2, 1.0)
                time.sleep(sleep_s)
                continue
            raise
    raise RuntimeError(f"Judge call failed after {max_retries} retries due to rate limits")


def judge_pairwise_swapped(
    input_text: str,
    ans_a: str,
    ans_b: str,
    expected_text: str = "N/A",
    rubric: str = "Accuracy, completeness, and conciseness.",
    judge_model: str = "gemini-3.5-flash-lite",
    pacing_seconds: float = 4.2,  # ~14 RPM cap for free tier
) -> PairwiseJudgment:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    # Pass 1: A first, B second
    p1 = _RUBRIC_PROMPT.format(
        input_text=input_text, expected_text=expected_text,
        rubric=rubric, ans_1=ans_a, ans_2=ans_b,
    )
    r1 = _call_with_backoff(client, judge_model, p1)
    time.sleep(pacing_seconds)

    # Pass 2: B first, A second (swap positions)
    p2 = _RUBRIC_PROMPT.format(
        input_text=input_text, expected_text=expected_text,
        rubric=rubric, ans_1=ans_b, ans_2=ans_a,
    )
    r2 = _call_with_backoff(client, judge_model, p2)

    def to_ab_winner(res: dict, swapped: bool) -> str:
        w = str(res.get("winner", "tie")).strip()
        if w == "tie":
            return "tie"
        if not swapped:
            return "A" if w == "1" else "B"
        return "B" if w == "1" else "A"

    w1 = to_ab_winner(r1, swapped=False)
    w2 = to_ab_winner(r2, swapped=True)
    consistent = w1 == w2

    def winner_to_scores(w: str) -> tuple[float, float]:
        if w == "A":
            return 1.0, 0.0
        if w == "B":
            return 0.0, 1.0
        return 0.5, 0.5

    sa1, sb1 = winner_to_scores(w1)
    sa2, sb2 = winner_to_scores(w2)

    return PairwiseJudgment(
        score_a=(sa1 + sa2) / 2.0,
        score_b=(sb1 + sb2) / 2.0,
        position_consistent=consistent,
        reason=f"pass1={w1} ({r1.get('reason','')}); pass2={w2} ({r2.get('reason','')})",
        judge_model=judge_model,
    )