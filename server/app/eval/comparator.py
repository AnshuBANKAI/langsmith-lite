from __future__ import annotations

from dataclasses import dataclass, field
from .stats import PairedDiffResult, PercentileDiffResult


@dataclass
class GateThresholds:
    # Quality: block if CI is entirely below 0 AND drop exceeds min_quality_drop
    min_quality_drop: float = 0.03
    # Latency / cost p95 percent increase limits
    latency_p95_warn_pct: float = 20.0
    latency_p95_fail_pct: float = 50.0
    cost_p95_warn_pct: float = 20.0
    cost_p95_fail_pct: float = 50.0


@dataclass
class ComparisonReport:
    verdict: str  # "pass" | "warn" | "fail"
    reasons: list[str] = field(default_factory=list)
    quality: dict[str, PairedDiffResult] = field(default_factory=dict)
    latency_ms: PercentileDiffResult | None = None
    cost_usd: PercentileDiffResult | None = None


def evaluate_gate(
    quality: dict[str, PairedDiffResult],
    latency_ms: PercentileDiffResult | None = None,
    cost_usd: PercentileDiffResult | None = None,
    thresholds: GateThresholds | None = None,
) -> ComparisonReport:
    t = thresholds or GateThresholds()
    verdict = "pass"
    reasons: list[str] = []

    def escalate(level: str, msg: str) -> None:
        nonlocal verdict
        reasons.append(f"[{level.upper()}] {msg}")
        if level == "fail" or (level == "warn" and verdict == "pass"):
            verdict = level

    for scorer, res in quality.items():
        if res.signal == "regression" and abs(res.mean_diff) >= t.min_quality_drop:
            escalate(
                "fail",
                f"{scorer} regressed by {res.mean_diff:+.4f} "
                f"(95% CI [{res.ci_low:+.4f}, {res.ci_high:+.4f}])",
            )
        elif res.signal == "regression":
            escalate("warn", f"{scorer} small regression {res.mean_diff:+.4f}")

    if latency_ms and latency_ms.p95_pct_change is not None:
        if latency_ms.p95_pct_change >= t.latency_p95_fail_pct:
            escalate("fail", f"latency p95 increased by {latency_ms.p95_pct_change:+.1f}%")
        elif latency_ms.p95_pct_change >= t.latency_p95_warn_pct:
            escalate("warn", f"latency p95 increased by {latency_ms.p95_pct_change:+.1f}%")

    if cost_usd and cost_usd.p95_pct_change is not None:
        if cost_usd.p95_pct_change >= t.cost_p95_fail_pct:
            escalate("fail", f"cost p95 increased by {cost_usd.p95_pct_change:+.1f}%")
        elif cost_usd.p95_pct_change >= t.cost_p95_warn_pct:
            escalate("warn", f"cost p95 increased by {cost_usd.p95_pct_change:+.1f}%")

    return ComparisonReport(
        verdict=verdict,
        reasons=reasons,
        quality=quality,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
    )


def render_markdown_report(report: ComparisonReport, label_a: str = "A", label_b: str = "B") -> str:
    badge = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}[report.verdict]
    lines = [
        f"### LangSmith Lite Eval Gate: **{badge}** ({label_a} vs {label_b})",
        "",
        "| Metric | A | B | Diff (B − A) | 95% CI / p95 Δ | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, q in report.quality.items():
        lines.append(
            f"| `{name}` | {q.mean_a:.3f} | {q.mean_b:.3f} | {q.mean_diff:+.3f} "
            f"| [{q.ci_low:+.3f}, {q.ci_high:+.3f}] | {q.signal} |"
        )
    if report.latency_ms:
        l = report.latency_ms
        pct = f"{l.p95_pct_change:+.1f}%" if l.p95_pct_change is not None else "n/a"
        lines.append(
            f"| latency p50 / p95 (ms) | {l.p50_a:.1f} / {l.p95_a:.1f} "
            f"| {l.p50_b:.1f} / {l.p95_b:.1f} | {l.p50_diff:+.1f} / {l.p95_diff:+.1f} "
            f"| p95 {pct} | — |"
        )
    if report.cost_usd:
        c = report.cost_usd
        pct = f"{c.p95_pct_change:+.1f}%" if c.p95_pct_change is not None else "n/a"
        lines.append(
            f"| cost p50 / p95 ($) | {c.p50_a:.5f} / {c.p95_a:.5f} "
            f"| {c.p50_b:.5f} / {c.p95_b:.5f} | {c.p50_diff:+.5f} / {c.p95_diff:+.5f} "
            f"| p95 {pct} | — |"
        )
    if report.reasons:
        lines.append("")
        lines.extend(f"- {r}" for r in report.reasons)
    return "\n".join(lines)