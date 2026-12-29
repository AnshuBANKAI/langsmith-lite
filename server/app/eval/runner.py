from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable

from psycopg.rows import dict_row
from psycopg.types.json import Json

from ..config import settings
from ..db import pool
from ..worker.pricing import PriceTable
from .scorers import DEFAULT_SCORERS, ScoreOutput

price_table = PriceTable(settings.price_table_path)


def run_experiment(
    experiment_id: str,
    target_fn: Callable[[dict[str, Any]], dict[str, Any]],
    model: str,
    scorers=DEFAULT_SCORERS,
    trial: int = 1,
    pacing_seconds: float = 4.2,  # safe default for 15 RPM free tier
) -> dict[str, int]:
    """
    target_fn(input_data) must return:
      {"text": str, "input_tokens": int, "output_tokens": int, "trace_id": str | None}
    """
    completed = 0
    skipped = 0

    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT dv.example_ids
                FROM experiments e
                JOIN dataset_versions dv ON dv.id = e.dataset_version_id
                WHERE e.id = %s
                """,
                (experiment_id,),
            )
            row = cur.fetchone()
            if not row:
                raise ValueError(f"Experiment {experiment_id} not found")
            example_ids = row["example_ids"]

            cur.execute(
                """
                SELECT example_id FROM experiment_runs
                WHERE experiment_id = %s AND trial = %s AND status = 'completed'
                """,
                (experiment_id, trial),
            )
            done_ids = {r["example_id"] for r in cur.fetchall()}

            cur.execute(
                """
                SELECT id, input_data, expected_output
                FROM dataset_examples
                WHERE id = ANY(%s)
                ORDER BY id ASC
                """,
                (example_ids,),
            )
            examples = cur.fetchall()

        for ex in examples:
            if ex["id"] in done_ids:
                skipped += 1
                continue

            t0 = time.perf_counter()
            out = target_fn(ex["input_data"])
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            in_tok = int(out.get("input_tokens", 0))
            out_tok = int(out.get("output_tokens", 0))
            cost, _ = price_table.compute_cost(
                model, in_tok, out_tok, at=datetime.now(timezone.utc)
            )

            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    INSERT INTO experiment_runs (
                        experiment_id, example_id, trial, trace_id,
                        output_data, latency_ms, cost_usd,
                        input_tokens, output_tokens, status
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'completed')
                    ON CONFLICT (experiment_id, example_id, trial) DO UPDATE SET
                        output_data = EXCLUDED.output_data,
                        latency_ms = EXCLUDED.latency_ms,
                        cost_usd = EXCLUDED.cost_usd,
                        status = 'completed'
                    RETURNING id
                    """,
                    (
                        experiment_id, ex["id"], trial, out.get("trace_id"),
                        Json({"text": out.get("text", "")}),
                        latency_ms, cost, in_tok, out_tok,
                    ),
                )
                run_id = cur.fetchone()["id"]

                for scorer in scorers:
                    s: ScoreOutput = scorer(out, ex["expected_output"])
                    cur.execute(
                        """
                        INSERT INTO scores (run_id, scorer_name, scorer_type, value, passed, reason)
                        VALUES (%s, %s, 'code', %s, %s, %s)
                        ON CONFLICT (run_id, scorer_name) DO UPDATE SET
                            value = EXCLUDED.value,
                            passed = EXCLUDED.passed,
                            reason = EXCLUDED.reason
                        """,
                        (run_id, s.scorer_name, s.value, s.passed, s.reason),
                    )
            conn.commit()
            completed += 1
            if pacing_seconds > 0:
                time.sleep(pacing_seconds)

        with conn.cursor() as cur:
            cur.execute("UPDATE experiments SET status = 'completed' WHERE id = %s", (experiment_id,))
        conn.commit()

    return {"completed": completed, "skipped": skipped}