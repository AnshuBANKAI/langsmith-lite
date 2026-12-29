import time
from datetime import datetime
from psycopg.types.json import Json

from ..config import settings
from ..db import pool
from .pricing import PriceTable
from sdk.langsmith_lite.redact import redact_value

price_table = PriceTable(settings.price_table_path)


def process_batch(limit: int = 25) -> int:
    processed = 0
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH claimed AS (
                    SELECT id FROM ingest_queue
                    WHERE status = 'pending' AND next_attempt_at <= NOW()
                    ORDER BY id
                    FOR UPDATE SKIP LOCKED
                    LIMIT %s
                )
                UPDATE ingest_queue q
                SET status = 'processing', attempts = attempts + 1
                FROM claimed
                WHERE q.id = claimed.id
                RETURNING q.id, q.project_id, q.payload, q.attempts
                """,
                (limit,),
            )
            rows = cur.fetchall()

        for row_id, project_id, payload, attempts in rows:
            try:
                spans = payload.get("spans", [])
                with conn.cursor() as cur:
                    for s in spans:
                        start_dt = datetime.fromisoformat(s["start_time"])
                        in_tok = int(s.get("gen_ai_usage_input_tokens", 0))
                        out_tok = int(s.get("gen_ai_usage_output_tokens", 0))
                        cache_tok = int(s.get("cached_input_tokens", 0))
                        reason_tok = int(s.get("reasoning_tokens", 0))
                        cost, pver = price_table.compute_cost(
                            s.get("gen_ai_request_model"),
                            in_tok, out_tok, cache_tok, reason_tok, at=start_dt,
                        )
                        cur.execute(
                            """
                            INSERT INTO spans (
                                span_id, trace_id, parent_span_id, project_id,
                                name, kind, status, start_time, end_time, latency_ms,
                                gen_ai_system, gen_ai_request_model,
                                gen_ai_usage_input_tokens, gen_ai_usage_output_tokens,
                                cached_input_tokens, reasoning_tokens,
                                billing_tier, cost_usd, price_table_version,
                                input_data, output_data, attributes, error_message,
                                experiment_id, dataset_example_id
                            ) VALUES (
                                %s,%s,%s,%s,%s,%s,%s,%s,%s,%s,
                                %s,%s,%s,%s,%s,%s,%s,%s,%s,
                                %s,%s,%s,%s,%s,%s
                            )
                            ON CONFLICT (span_id) DO NOTHING
                            """,
                            (
                                s["span_id"], s["trace_id"], s.get("parent_span_id"),
                                s.get("project_id", project_id),
                                s["name"], s.get("kind", "chain"), s.get("status", "ok"),
                                s["start_time"], s["end_time"], s["latency_ms"],
                                s.get("gen_ai_system"), s.get("gen_ai_request_model"),
                                in_tok, out_tok, cache_tok, reason_tok,
                                s.get("billing_tier", "free"), cost, pver,
                                Json(redact_value(s.get("input_data"))),
                                Json(redact_value(s.get("output_data"))),
                                Json(redact_value(s.get("attributes", {}))),
                                s.get("error_message"),
                                s.get("experiment_id"), s.get("dataset_example_id"),
                            ),
                        )
                    cur.execute(
                        "UPDATE ingest_queue SET status = 'done' WHERE id = %s",
                        (row_id,),
                    )
                conn.commit()
                processed += 1
            except Exception as exc:
                conn.rollback()
                new_status = "failed" if attempts >= 5 else "pending"
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE ingest_queue
                        SET status = %s, last_error = %s,
                            next_attempt_at = NOW() + (%s || ' seconds')::interval
                        WHERE id = %s
                        """,
                        (new_status, str(exc), 2 ** attempts, row_id),
                    )
                conn.commit()
    return processed


if __name__ == "__main__":
    pool.open()
    print("Span writer running...")
    while True:
        count = process_batch()
        if count == 0:
            time.sleep(0.5)