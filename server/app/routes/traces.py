from fastapi import APIRouter, HTTPException, Query
from psycopg.rows import dict_row

from ..db import pool

router = APIRouter(prefix="/v1/traces", tags=["traces"])


@router.get("")
def list_traces(
    project_id: str = "default",
    limit: int = Query(default=50, ge=1, le=200),
):
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT
                    trace_id,
                    MIN(start_time) AS start_time,
                    MAX(end_time) AS end_time,
                    COUNT(*) AS span_count,
                    SUM(gen_ai_usage_input_tokens) AS input_tokens,
                    SUM(gen_ai_usage_output_tokens) AS output_tokens,
                    COALESCE(SUM(cost_usd), 0) AS total_cost_usd,
                    BOOL_OR(status = 'error') AS has_error,
                    (ARRAY_AGG(name ORDER BY (parent_span_id IS NOT NULL), start_time))[1] AS root_name
                FROM spans
                WHERE project_id = %s
                GROUP BY trace_id
                ORDER BY MIN(start_time) DESC
                LIMIT %s
                """,
                (project_id, limit),
            )
            return {"traces": cur.fetchall()}


@router.get("/{trace_id}")
def get_trace(trace_id: str):
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT * FROM spans
                WHERE trace_id = %s
                ORDER BY start_time ASC
                """,
                (trace_id,),
            )
            spans = cur.fetchall()
    if not spans:
        raise HTTPException(status_code=404, detail="Trace not found")

    # Build nested tree in memory
    by_id = {s["span_id"]: {**s, "children": []} for s in spans}
    roots = []
    for node in by_id.values():
        parent_id = node["parent_span_id"]
        if parent_id and parent_id in by_id:
            by_id[parent_id]["children"].append(node)
        else:
            roots.append(node)
    return {"trace_id": trace_id, "span_count": len(spans), "roots": roots}