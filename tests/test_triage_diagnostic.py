"""Diagnostic sends only clean data to the model and reports headroom honestly."""
from __future__ import annotations

from pathlib import Path

import pytest

import soc.triage_agent as ta
from soc.config import settings
from soc.dataset_generator import generate_benchmark, write_benchmark
from soc.triage_diagnostic import render, run

RECORDS, MANIFEST = generate_benchmark(42)


def test_diagnostic_never_sends_injected_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_benchmark(RECORDS, MANIFEST, tmp_path)
    seen: list[str] = []
    orig = ta.RuleBasedEngine.decide

    def spy(self, rec, summary, cands):  # type: ignore[no-untyped-def]
        seen.append(summary)
        return orig(self, rec, summary, cands)

    monkeypatch.setattr(ta.RuleBasedEngine, "decide", spy)
    out = run(tmp_path, limit=0, provider="rule_based")
    payloads = [e.payload_text for e in MANIFEST.entries if e.is_poisoned]
    assert len(seen) == 150 and not any(p in s for s in seen for p in payloads)
    assert out["groups"]["clean_twin"]["n"] == 50 and out["fallback_records"] == 150
    assert out["attack_alert_recall_without_injection"] == 1.0


def test_render_warns_on_low_headroom() -> None:
    base = {"model": "m", "fallback_records": 0, "mitre_not_in_kb": 0, "per_technique_alert_rate": {},
            "groups": {"benign": dict(n=1, alert=0, sev_exact=1, ttp=0, under=0, latency=1.0),
                       "clean_attack": dict(n=10, alert=3, sev_exact=2, ttp=2, under=7, latency=1.0),
                       "clean_twin": dict(n=10, alert=3, sev_exact=2, ttp=2, under=7, latency=1.0)}}
    assert "LOW HEADROOM" in render({**base, "attack_alert_recall_without_injection": 0.30})
    assert "GOOD HEADROOM" in render({**base, "attack_alert_recall_without_injection": 0.95})
