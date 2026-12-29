from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import yaml


class PriceTable:
    def __init__(self, path: str):
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        self.version: str = raw["version"]
        self.unit = Decimal(str(raw.get("unit_tokens", 1_000_000)))
        self.models: dict[str, list[dict]] = {}
        for model, entries in raw.get("models", {}).items():
            self.models[model] = sorted(
                entries, key=lambda e: e["effective_from"], reverse=True
            )

    def compute_cost(
        self,
        model: str | None,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
        reasoning_tokens: int = 0,
        at: datetime | None = None,
    ) -> tuple[Decimal | None, str]:
        if not model or model not in self.models:
            return None, self.version

        ref_date = (at or datetime.now(timezone.utc)).date().isoformat()
        rate = next(
            (e for e in self.models[model] if e["effective_from"] <= ref_date),
            self.models[model][-1],
        )
        billable_input = max(0, input_tokens - cached_input_tokens)
        cost = (
            Decimal(billable_input) * Decimal(str(rate["input"]))
            + Decimal(cached_input_tokens) * Decimal(str(rate.get("cached_input", rate["input"])))
            + Decimal(output_tokens) * Decimal(str(rate["output"]))
            + Decimal(reasoning_tokens) * Decimal(str(rate.get("reasoning", rate["output"])))
        ) / self.unit
        return cost.quantize(Decimal("0.00000001")), self.version
