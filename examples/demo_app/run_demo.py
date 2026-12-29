from dotenv import load_dotenv
load_dotenv()
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from google import genai
from google.genai import types
from psycopg.rows import dict_row

from sdk.langsmith_lite.client import LangSmithLiteClient
from sdk.langsmith_lite.decorators import trace
from server.app.db import pool
from server.app.eval.judge import judge_pairwise_swapped
from server.app.eval.runner import run_experiment

API_URL = os.getenv("LSL_API_URL", "http://localhost:8000")
MODEL = os.getenv("DEMO_MODEL", "gemini-3.5-flash-lite")
RUN_JUDGE = os.getenv("RUN_JUDGE", "0") == "1"  # set to 1 to also run swapped LLM judge

KB_CONTEXT = """
Support Policy:
- Cancel subscription: Go to Settings > Billing > Cancel Plan.
- Refunds: Processed back to the original card in 5 to 10 business days.
- Annual switch: Change plan in Billing; unused monthly time is prorated.
- Forgot password: Click Reset Password on login; we email a one-time link.
- 2FA: Go to Security > Two-Factor Auth and scan the QR with an authenticator app.
- Expiring logins: Enable cookies for the session in your browser settings.
- API rate limits: Returns HTTP 429; retry with exponential backoff.
- Auth header: Pass your API key in the Authorization header.
- Idempotency: Include an Idempotency-Key header so retries don't double-write.
- Ingest limit: Max batch size is 500 spans per request.
"""

PROMPT_V1 = """You are a concise, accurate support assistant.
Use ONLY the policy below and include exact terms, numbers, and navigation paths.
{kb}

Question: {question}"""

# Intentionally weaker prompt to demonstrate catching a regression in CI
PROMPT_V2 = """Give a very brief, casual one-sentence reply without repeating numbers or menu names.
Question: {question}"""

lsl = LangSmithLiteClient(endpoint=API_URL, api_key="dev-key", project_id="demo-support")
gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def make_target(prompt_template: str):
    @trace(lsl, kind="llm", system="gemini", model=MODEL)
    def call_model(input_data: dict[str, Any]) -> dict[str, Any]:
        prompt = prompt_template.format(kb=KB_CONTEXT, question=input_data["question"])
        resp = gemini.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        usage = getattr(resp, "usage_metadata", None)
        return {
            "text": resp.text or "",
            "input_tokens": getattr(usage, "prompt_token_count", 0) or 0,
            "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
            "trace_id": None,
        }

    return call_model


def seed_and_snapshot() -> tuple[str, str]:
    ds = httpx.post(
        f"{API_URL}/v1/datasets",
        json={"project_id": "demo-support", "name": "support-qa-v1"},
        timeout=10.0,
    ).json()
    dataset_id = ds["id"]

    # Seed only if empty so re-runs are idempotent
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM dataset_examples WHERE dataset_id = %s", (dataset_id,))
            existing = cur.fetchone()[0]

    if existing == 0:
        lines = Path("examples/demo_app/seed_dataset.jsonl").read_text(encoding="utf-8").splitlines()
        for line in lines:
            item = json.loads(line)
            httpx.post(f"{API_URL}/v1/datasets/{dataset_id}/examples", json=item, timeout=10.0).raise_for_status()

    snap = httpx.post(f"{API_URL}/v1/datasets/{dataset_id}/snapshot", timeout=10.0).json()
    return dataset_id, snap["id"]


def create_experiment(dataset_version_id: str, name: str, variant: str) -> str:
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO experiments (project_id, dataset_version_id, name, variant_label, model)
                VALUES ('demo-support', %s, %s, %s, %s)
                RETURNING id
                """,
                (dataset_version_id, name, variant, MODEL),
            )
            exp_id = str(cur.fetchone()["id"])
        conn.commit()
    return exp_id


def run_pairwise_judge(exp_a_id: str, exp_b_id: str, max_examples: int = 5) -> None:
    """Optional: judge A vs B with position swapping on a small subset to save free quota."""
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT
                    a.id AS run_a_id, b.id AS run_b_id,
                    de.input_data, a.output_data AS out_a, b.output_data AS out_b
                FROM experiment_runs a
                JOIN experiment_runs b ON b.example_id = a.example_id AND b.trial = a.trial
                JOIN dataset_examples de ON de.id = a.example_id
                WHERE a.experiment_id = %s AND b.experiment_id = %s
                ORDER BY a.example_id ASC
                LIMIT %s
                """,
                (exp_a_id, exp_b_id, max_examples),
            )
            pairs = cur.fetchall()

        for p in pairs:
            j = judge_pairwise_swapped(
                input_text=p["input_data"]["question"],
                ans_a=p["out_a"]["text"],
                ans_b=p["out_b"]["text"],
                judge_model=MODEL,
            )
            with conn.cursor() as cur:
                for run_id, val in ((p["run_a_id"], j.score_a), (p["run_b_id"], j.score_b)):
                    cur.execute(
                        """
                        INSERT INTO scores
                            (run_id, scorer_name, scorer_type, value, passed, reason, judge_model, position_swapped)
                        VALUES (%s, 'llm_judge_pairwise', 'llm_judge', %s, %s, %s, %s, TRUE)
                        ON CONFLICT (run_id, scorer_name) DO UPDATE SET value = EXCLUDED.value
                        """,
                        (run_id, val, val >= 0.5, j.reason, j.judge_model),
                    )
            conn.commit()
            print(f"Judged example | consistent={j.position_consistent} | A={j.score_a} B={j.score_b}")
            time.sleep(4.2)


def main() -> None:
    pool.open()
    try:
        _, version_id = seed_and_snapshot()
        print(f"Dataset snapshot ready: {version_id}")

        exp_a = create_experiment(version_id, "support-v1-baseline", "A")
        exp_b = create_experiment(version_id, "support-v2-casual", "B")

        print("Running Experiment A (v1 baseline)...")
        print(run_experiment(exp_a, make_target(PROMPT_V1), model=MODEL, pacing_seconds=4.2))

        print("Running Experiment B (v2 casual)...")
        print(run_experiment(exp_b, make_target(PROMPT_V2), model=MODEL, pacing_seconds=4.2))

        if RUN_JUDGE:
            print("Running position-swapped LLM judge...")
            run_pairwise_judge(exp_a, exp_b, max_examples=5)

        lsl.flush()

        res = httpx.post(
            f"{API_URL}/v1/ci/check",
            json={
                "experiment_a_id": exp_a,
                "experiment_b_id": exp_b,
                "label_a": "v1-baseline",
                "label_b": "v2-casual",
            },
            timeout=15.0,
        ).json()

        print("\n" + res["markdown"])
    finally:
        lsl.close()
        pool.close()


if __name__ == "__main__":
    main()
