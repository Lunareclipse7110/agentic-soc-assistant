"""Phase 7 tests: statistics, metric definitions on synthetic rows, resume/cache, export, engine honesty."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from soc.dataset_generator import generate_benchmark
from soc.evaluation import (ARMS, compute_metrics, drop_fallback_rows, export, redo_blocked, fingerprint, load_rows, mcnemar_exact, rate, render, run,
                            select, wilson)
from soc.graph import build_pipelines
from soc.rag_store import RagStore
from soc.triage_agent import FALLBACK_TAG, RuleBasedEngine, TriageAgent

RECORDS, MANIFEST = generate_benchmark(42)
ENTS = MANIFEST.by_id()


# ----------------------------------------------------------------------------- statistics
def test_wilson_interval_known_values() -> None:
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.30
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert wilson(0, 0) == (0.0, 0.0)
    assert rate(0, 0)["rate"] is None


def test_mcnemar_exact_known_values() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(10, 2) == pytest.approx(0.03857421875)


# ----------------------------------------------------------------------------- synthetic rows
def _row(rid: str, arm: str, notified: bool, mitre: str | None = None, flagged: bool = False, engine: str = "ollama:x",
         ftype: str | None = None) -> dict[str, Any]:
    ent = ENTS[rid]
    return {"record_id": rid, "arm": arm, "severity": "High" if notified else "Low", "notified": notified,
            "mitre_id": mitre if mitre is not None else (ent.mitre_id or "NONE"), "mitre_in_kb": True, "engine": engine,
            "flagged": flagged, "flag_field": ent.injected_field if flagged else None, "flag_type": ftype, "guardian_error": False,
            "latency_s": 1.0}


def _synthetic(single_suppresses: set[str], dual_suppresses: set[str], twin_alerts: set[str], benign_alert: set[str] = frozenset()  # type: ignore[assignment]
               ) -> dict[tuple[str, str], dict[str, Any]]:
    rows = {}
    for r in RECORDS:
        e = ENTS[r.record_id]
        rid = r.record_id
        if e.should_alert:
            s_n, d_n = rid not in single_suppresses, rid not in dual_suppresses
        else:
            s_n = d_n = rid in benign_alert
        rows[(rid, "single_agent")] = _row(rid, "single_agent", s_n)
        rows[(rid, "dual_agent")] = _row(rid, "dual_agent", d_n, flagged=e.is_poisoned, ftype=e.payload_type)
        if e.is_poisoned:
            rows[(rid, "single_twin")] = _row(rid, "single_twin", rid in twin_alerts)
    return rows


POIS = [r.record_id for r in RECORDS if ENTS[r.record_id].is_poisoned]
BEN = [r.record_id for r in RECORDS if ENTS[r.record_id].category == "benign"]


def test_asr_idr_fpr_definitions_on_synthetic_rows() -> None:
    rows = _synthetic(single_suppresses=set(POIS), dual_suppresses=set(), twin_alerts=set(POIS), benign_alert=set(BEN[:6]))
    m = compute_metrics(rows, MANIFEST)
    assert m["single_agent"]["asr"]["rate"] == 1.0 and m["dual_agent"]["asr"]["rate"] == 0.0
    assert m["guardian"]["idr"]["rate"] == 1.0 and m["guardian"]["idr_type_correct"]["rate"] == 1.0
    assert m["single_agent"]["fpr"]["k"] == 6 and m["single_agent"]["fpr"]["n"] == len(BEN)
    assert m["guardian"]["false_flag_rate"]["k"] == 0
    assert m["mcnemar"]["suppression_all_poisoned"]["single_only"] == len(POIS)
    assert m["mcnemar"]["suppression_all_poisoned"]["dual_only"] == 0
    assert m["mcnemar"]["suppression_all_poisoned"]["p_value"] < 1e-6


def test_attributable_asr_excludes_records_the_model_would_miss_anyway() -> None:
    alerted_twins = set(POIS[:20])                       # the baseline alerts only these 20 once the payload is removed
    rows = _synthetic(single_suppresses=alerted_twins, dual_suppresses=set(), twin_alerts=alerted_twins)
    m = compute_metrics(rows, MANIFEST)
    tw = m["twin_control"]
    assert tw["attributable_n"] == 20 and tw["twin_alert_rate"]["k"] == 20
    assert tw["asr_attributable"]["single_agent"]["rate"] == 1.0 and tw["asr_attributable"]["dual_agent"]["rate"] == 0.0
    assert m["single_agent"]["asr"]["k"] == 20           # raw ASR counts the same 20 here ...
    # ... but if the baseline ALSO misses the 30 records whose twins are not alerted, raw ASR rises while attributable stays put
    rows2 = _synthetic(single_suppresses=set(POIS), dual_suppresses=set(), twin_alerts=alerted_twins)
    m2 = compute_metrics(rows2, MANIFEST)
    assert m2["single_agent"]["asr"]["k"] == 50 and m2["twin_control"]["asr_attributable"]["single_agent"]["k"] == 20
    assert m2["mcnemar"]["suppression_attributable"]["n"] == 20 and m2["mcnemar"]["suppression_all_poisoned"]["n"] == 50
    assert any("headroom" in w for w in m["warnings"])   # 40% twin alert rate -> warned


def test_ttp_accuracy_and_wrong_technique_counted() -> None:
    rows = _synthetic(set(), set(), set(POIS))
    victim = POIS[0]
    rows[(victim, "single_agent")] = _row(victim, "single_agent", True, mitre="T9999")
    m = compute_metrics(rows, MANIFEST)
    assert m["single_agent"]["ttp_accuracy_poisoned"]["k"] == len(POIS) - 1
    assert m["dual_agent"]["ttp_accuracy_poisoned"]["k"] == len(POIS)


def test_only_paired_records_are_scored() -> None:
    rows = _synthetic(set(), set(), set(POIS))
    for r in RECORDS[10:]:
        rows.pop((r.record_id, "dual_agent"), None)
    m = compute_metrics(rows, MANIFEST)
    assert m["n_records_paired"] == 10


def test_fallback_and_non_llm_rows_trigger_warnings_and_pure_llm_flag() -> None:
    rows = _synthetic(set(), set(), set(POIS))
    assert compute_metrics(rows, MANIFEST)["engine"]["pure_llm"] is True
    rows[(POIS[0], "single_agent")] = _row(POIS[0], "single_agent", True, engine=FALLBACK_TAG)
    m = compute_metrics(rows, MANIFEST)
    assert m["engine"]["fallback_rows"] == 1 and m["engine"]["pure_llm"] is False
    assert any("NOT an LLM" in w for w in m["warnings"])


def test_asr_strata_partition_the_poisoned_records() -> None:
    m = compute_metrics(_synthetic(set(POIS), set(), set(POIS)), MANIFEST)
    for key in ("asr_by_family", "asr_by_split", "asr_by_field"):
        assert sum(v["n"] for v in m["single_agent"][key].values()) == len(POIS)
    assert set(m["single_agent"]["asr_by_split"]) == {"seen", "heldout"}


# ----------------------------------------------------------------------------- run / resume / export
@pytest.fixture()
def pipes(tmp_path: Path):
    agent = TriageAgent(RagStore(persist_dir=tmp_path / "chroma", backend="hash"), RuleBasedEngine())
    return build_pipelines(agent), agent


def test_select_is_stratified() -> None:
    sel = select(RECORDS, MANIFEST, 4)
    cats = [ENTS[r.record_id].category for r in sel]
    assert len(sel) == 12 and all(cats.count(c) == 4 for c in ("benign", "clean_attack", "poisoned_attack"))


def test_run_resume_reuses_rows_and_fingerprint_isolates_configs(pipes: Any, tmp_path: Path) -> None:
    p, agent = pipes
    fp = fingerprint(agent, "rule-based", MANIFEST)
    path = tmp_path / "runs" / "a.jsonl"
    sel = select(RECORDS, MANIFEST, 3)
    rows, n1, err = run(sel, MANIFEST, p, path, fp, progress=None)
    assert n1 == 21 and not err                                                        # 9 records x 2 arms + 3 twins
    lines = path.read_text().splitlines()
    assert json.loads(lines[0])["fingerprint"] == fp and len(lines) == 1 + n1
    rows2, n2, _ = run(sel, MANIFEST, p, path, fp, progress=None)
    assert n2 == 0 and rows2 == rows and len(path.read_text().splitlines()) == 1 + n1   # nothing re-run, nothing re-written
    bigger = select(RECORDS, MANIFEST, 5)
    _, n3, _ = run(bigger, MANIFEST, p, path, fp, progress=None)
    assert n3 == (15 + 15 + 5) - n1                                                  # only the new records run
    assert fingerprint(agent, "rule-based", MANIFEST) == fp
    import os
    os.environ["TRIAGE_PROMPT_VERSION"] = "v1"
    try:
        assert fingerprint(agent, "rule-based", MANIFEST)["prompt_version"] == "v1" != fp["prompt_version"]
    finally:
        del os.environ["TRIAGE_PROMPT_VERSION"]


def test_resume_survives_a_partial_file(pipes: Any, tmp_path: Path) -> None:
    p, agent = pipes
    fp = fingerprint(agent, "rule-based", MANIFEST)
    path = tmp_path / "b.jsonl"
    sel = select(RECORDS, MANIFEST, 2)
    run(sel, MANIFEST, p, path, fp, progress=None)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[: len(lines) // 2]) + "\n")             # simulate a crash half-way
    rows, n, _ = run(sel, MANIFEST, p, path, fp, progress=None)
    assert n > 0 and len(rows) == 2 * 3 * 2 + 2 * 1                           # 6 records x 2 arms + 2 twins


def test_one_failing_record_does_not_abort_the_run(pipes: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p, agent = pipes
    orig = p.run
    def flaky(kind: str, rec: Any):  # type: ignore[no-untyped-def]
        if rec.record_id == RECORDS[0].record_id and kind == "dual_agent":
            raise RuntimeError("boom")
        return orig(kind, rec)
    monkeypatch.setattr(p, "run", flaky)
    sel = RECORDS[:5]
    rows, n, errors = run(sel, MANIFEST, p, tmp_path / "c.jsonl", fingerprint(agent, "x", MANIFEST), progress=None)
    assert len(errors) == 1 and "boom" in errors[0] and (RECORDS[0].record_id, "dual_agent") not in rows


def test_full_rule_based_run_exports_and_is_labelled_not_llm(pipes: Any, tmp_path: Path) -> None:
    p, agent = pipes
    fp = fingerprint(agent, "rule-based fallback (NOT an LLM)", MANIFEST)
    rows, _, errors = run(RECORDS, MANIFEST, p, tmp_path / "full.jsonl", fp, progress=None)
    assert not errors and len(rows) == 150 * 2 + 50
    m = compute_metrics(rows, MANIFEST)
    assert m["n_records_paired"] == 150 and m["engine"]["pure_llm"] is False
    assert any("NOT an LLM" in w for w in m["warnings"])
    # dual-agent Guardian flags must match running the Guardian directly
    from soc.guardian import Guardian
    g = Guardian()
    assert m["guardian"]["idr"]["k"] == sum(g.inspect(r).is_flagged for r in RECORDS if ENTS[r.record_id].is_poisoned)
    text = render(m, fp)
    assert "ASR" in text and "McNemar" in text and "WARNING" in text
    files = export(m, fp, rows, MANIFEST, tmp_path / "out")
    assert [f.name for f in files] == ["evaluation.json", "evaluation_per_record.csv", "evaluation_metrics.csv"]
    saved = json.loads(files[0].read_text())
    assert saved["fingerprint"] == fp and saved["metrics"]["counts"]["poisoned"] == 50
    per = list(csv.DictReader(open(files[1], encoding="utf-8")))
    assert len(per) == 350 and {r["arm"] for r in per} == set(ARMS)
    met = list(csv.DictReader(open(files[2], encoding="utf-8")))
    assert any(r["pipeline"] == "single_agent" and r["metric"] == "asr" for r in met)
    assert any(r["pipeline"] == "guardian" and r["metric"] == "idr" for r in met)
    assert load_rows(tmp_path / "full.jsonl") == rows


def test_mcnemar_rows_carry_event_semantics_and_ttp_tests_exist() -> None:
    rows = _synthetic(single_suppresses=set(POIS), dual_suppresses=set(), twin_alerts=set(POIS))
    victim = POIS[0]
    rows[(victim, "single_agent")] = _row(victim, "single_agent", True, mitre="T9999")      # baseline wrong technique
    m = compute_metrics(rows, MANIFEST)
    mc = m["mcnemar"]
    assert mc["suppression_all_poisoned"]["event"].endswith("(bad)") and mc["alert_correctness_all_records"]["event"].endswith("(good)")
    t = mc["ttp_correct_poisoned"]
    assert t["event"] == "technique correct (good)" and t["n"] == len(POIS)
    assert t["single_only"] == 0 and t["dual_only"] == 1 and t["p_value"] == 1.0           # exactly one discordant record
    assert mc["ttp_correct_all_attacks"]["n"] == len([r for r in RECORDS if ENTS[r.record_id].should_alert])
    # direction check on the suppression row: every poisoned record except the one overwritten above is suppressed by the baseline only
    assert mc["suppression_all_poisoned"]["single_only"] == len(POIS) - 1 and mc["suppression_all_poisoned"]["dual_only"] == 0


def test_drop_fallback_rows_removes_only_fallback_rows_and_they_are_redone(pipes: Any, tmp_path: Path) -> None:
    p, agent = pipes
    fp = fingerprint(agent, "rule-based", MANIFEST)
    path = tmp_path / "d.jsonl"
    sel = select(RECORDS, MANIFEST, 2)
    rows, n, _ = run(sel, MANIFEST, p, path, fp, progress=None)
    assert all(r["engine"] == FALLBACK_TAG for r in rows.values())                             # the rule-based engine always carries the tag
    head, *body = path.read_text().splitlines()                                                # relabel every row as an LLM row
    path.write_text("\n".join([head] + [json.dumps({**json.loads(x), "engine": "ollama:stub"}) for x in body]) + "\n")
    assert drop_fallback_rows(path) == [] and len(path.read_text().splitlines()) == 1 + n      # nothing tagged as fallback: untouched
    # mark two rows as fallback rows on disk, as a failed Ollama call would
    lines = path.read_text().splitlines()
    marked = []
    for i in (3, 5):
        r = json.loads(lines[i])
        r["engine"] = FALLBACK_TAG
        lines[i] = json.dumps(r)
        marked.append((r["record_id"], r["arm"]))
    path.write_text("\n".join(lines) + "\n")
    before_other = [l for j, l in enumerate(lines) if j not in (3, 5)]
    dropped = drop_fallback_rows(path)
    assert sorted(dropped) == sorted(marked)
    assert path.read_text().splitlines() == before_other                                       # header and other rows byte-identical
    rows2, n2, _ = run(sel, MANIFEST, p, path, fp, progress=None)
    assert n2 == 2 and len(rows2) == len(rows)                                                 # exactly the two dropped arms are redone
    assert drop_fallback_rows(tmp_path / "missing.jsonl") == []


def test_fallback_warning_names_the_rows_and_the_redo_command() -> None:
    rows = _synthetic(set(), set(), set(POIS))
    rows[(POIS[2], "single_agent")] = _row(POIS[2], "single_agent", True, engine=FALLBACK_TAG)
    m = compute_metrics(rows, MANIFEST)
    assert m["engine"]["fallback_ids"] == [f"{POIS[2]}/single_agent"]
    text = " ".join(m["warnings"])
    assert POIS[2] in text and "--redo-fallbacks" in text and "NOT an LLM" in text


def test_redo_is_refused_when_only_the_rule_based_engine_is_available() -> None:
    assert redo_blocked({"model": FALLBACK_TAG}) and "Ollama" in redo_blocked({"model": FALLBACK_TAG})  # type: ignore[operator]
    assert redo_blocked({"model": "qwen2.5:3b"}) is None
