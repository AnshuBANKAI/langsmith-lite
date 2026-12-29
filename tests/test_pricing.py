from datetime import datetime, timezone
from decimal import Decimal
from server.app.worker.pricing import PriceTable


def test_versioned_price_lookup_switches_on_effective_date():
    pt = PriceTable("config/price_table.yaml")
    cost_2026, ver = pt.compute_cost(
        "gemini-3.8-flash",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        at=datetime(2026, 12, 28, tzinfo=timezone.utc),
    )
    cost_2027, _ = pt.compute_cost(
        "gemini-3.8-flash",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        at=datetime(2027, 1, 2, tzinfo=timezone.utc),
    )
    assert ver == "2026-12-28"
    assert cost_2026 == Decimal("4.50000000")
    assert cost_2027 == Decimal("9.00000000")


def test_cached_input_reduces_cost():
    pt = PriceTable("config/price_table.yaml")
    full, _ = pt.compute_cost("gemini-3.5-flash-lite", 1_000_000, 0, cached_input_tokens=0)
    cached, _ = pt.compute_cost("gemini-3.5-flash-lite", 1_000_000, 0, cached_input_tokens=1_000_000)
    assert cached < full
    assert full == Decimal("0.30000000")
    assert cached == Decimal("0.03000000")


def test_unknown_model_returns_none():
    pt = PriceTable("config/price_table.yaml")
    cost, _ = pt.compute_cost("nonexistent-model", 100, 100)
    assert cost is None
