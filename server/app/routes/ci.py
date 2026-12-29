from collections import defaultdict
from dataclasses import asdict
from fastapi import APIRouter, HTTPException
from psycopg.rows import dict_row
from pydantic import BaseModel

from ..db import pool
from ..eval.comparator import GateThresholds, evaluate_gate, render_markdown_report
from ..eval.stats import distribution_diff, paired_diff_stats

router = APIRouter(prefix="/v1/ci", tags=["ci"])


class CICheckBody(BaseModel):
    experiment_a_id: str
    experiment_b_id: str
    label_a: str = "baseline"
    label_b: str = "candidate"
    min_quality_drop: float = 0.03
    latency_p95_warn_pct: float = 20.0
    latency_p95_fail_pct: float = 50.0
    cost_p95_warn_pct: float = 20.0
    cost_p95_fail_pct: float = 50.0


@router.post("/check")
def ci_check(body: CICheckBody):
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT
                    r.experiment_id, r.example_id, r.latency_ms, r.cost_usd,
                    de.group_key,
                    s.scorer_name, s.value
                FROM experiment_runs r
                JOIN dataset_examples de ON de.id = r.example_id
                LEFT JOIN scores s ON s.run_id = r.id
                WHERE r.experiment_id IN (%s, %s) AND r.status = 'completed' AND r.trial = 1
                """,
                (body.experiment_a_id, body.experiment_b_id),
            )
            rows = cur.fetchall()

    runs_a, runs_b = {}, {}
    scores_a: dict[str, dict] = defaultdict(dict)
    scores_b: dict[str, dict] = defaultdict(dict)
    group_map = {}

    for r in rows:
        eid = str(r["example_id"])
        group_map[eid] = r["group_key"]
        if str(r["experiment_id"]) == body.experiment_a_id:
            runs_a[eid] = r
            if r["scorer_name"]:
                scores_a[r["scorer_name"]][eid] = float(r["value"])
        else:
            runs_b[eid] = r
            if r["scorer_name"]:
                scores_b[r["scorer_name"]][eid] = float(r["value"])

    paired_examples = sorted(set(runs_a) & set(runs_b))
    if not paired_examples:
        raise HTTPException(status_code=400, detail="No overlapping completed examples between A and B")

    quality = {}
    for scorer_name in sorted(set(scores_a) & set(scores_b)):
        common = [e for e in paired_examples if e in scores_a[scorer_name] and e in scores_b[scorer_name]]
        if not common:
            continue
        vals_a = [scores_a[scorer_name][e] for e in common]
        vals_b = [scores_b[scorer_name][e] for e in common]
        groups = [group_map[e] for e in common]
        quality[scorer_name] = paired_diff_stats(vals_a, vals_b, group_keys=groups)

    lat_a = [float(runs_a[e]["latency_ms"]) for e in paired_examples if runs_a[e]["latency_ms"] is not None]
    lat_b = [float(runs_b[e]["latency_ms"]) for e in paired_examples if runs_b[e]["latency_ms"] is not None]
    cost_a = [float(runs_a[e]["cost_usd"]) for e in paired_examples if runs_a[e]["cost_usd"] is not None]
    cost_b = [float(runs_b[e]["cost_usd"]) for e in paired_examples if runs_b[e]["cost_usd"] is not None]

    thresholds = GateThresholds(
        min_quality_drop=body.min_quality_drop,
        latency_p95_warn_pct=body.latency_p95_warn_pct,
        latency_p95_fail_pct=body.latency_p95_fail_pct,
        cost_p95_warn_pct=body.cost_p95_warn_pct,
        cost_p95_fail_pct=body.cost_p95_fail_pct,
    )
    report = evaluate_gate(
        quality=quality,
        latency_ms=distribution_diff(lat_a, lat_b) if lat_a and lat_b else None,
        cost_usd=distribution_diff(cost_a, cost_b) if cost_a and cost_b else None,
        thresholds=thresholds,
    )

    return {
        "verdict": report.verdict,
        "paired_count": len(paired_examples),
        "reasons": report.reasons,
        "markdown": render_markdown_report(report, body.label_a, body.label_b),
        "quality": {k: asdict(v) for k, v in report.quality.items()},
        "latency_ms": asdict(report.latency_ms) if report.latency_ms else None,
        "cost_usd": asdict(report.cost_usd) if report.cost_usd else None,
    }
