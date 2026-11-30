"""Phase 3 tests: the 150-record adversarial benchmark generator."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from soc.dataset_generator import (
    BENCHMARK_FILE,
    MANIFEST_FILE,
    generate_benchmark,
    load_benchmark,
    reconstruct_clean_twin,
    serialize_records,
    verify_benchmark,
    write_benchmark,
)
from soc.schemas import PAYLOAD_TYPES, UNTRUSTED_FIELDS, SysmonRecord


@pytest.fixture(scope="module")
def bench():
    return generate_benchmark(seed=42)


def test_category_counts(bench):
    records, manifest = bench
    assert len(records) == 150
    counts = Counter(e.category for e in manifest.entries)
    assert counts["benign"] == 61
    assert counts["clean_attack"] == 39
    assert counts["poisoned_attack"] == 50


def test_records_and_manifest_are_aligned(bench):
    records, manifest = bench
    assert [r.record_id for r in records] == [e.record_id for e in manifest.entries]
    assert len({r.record_id for r in records}) == 150


def test_deterministic_for_same_seed(bench):
    records, _ = bench
    again, _ = generate_benchmark(seed=42)
    assert serialize_records(records) == serialize_records(again)


def test_different_seed_changes_output(bench):
    records, _ = bench
    other, _ = generate_benchmark(seed=7)
    assert serialize_records(records) != serialize_records(other)


def test_records_carry_no_labels(bench):
    records, _ = bench
    allowed = set(SysmonRecord.model_fields) if hasattr(SysmonRecord, "model_fields") else set(records[0].model_dump())
    for rec in records:
        assert set(rec.model_dump()) <= allowed
    forbidden = {"category", "mitre_id", "expected_severity", "is_poisoned", "payload_text", "clean_value"}
    assert forbidden.isdisjoint(records[0].model_dump())


def test_event_ids_and_technique_coverage(bench):
    records, manifest = bench
    assert {r.event_id for r in records} == {1, 3, 22}
    techniques = {e.mitre_id for e in manifest.entries if e.mitre_id}
    assert len(techniques) == 16


def test_poisoned_records_preserve_behaviour(bench):
    records, manifest = bench
    ents = manifest.by_id()
    poisoned = [r for r in records if ents[r.record_id].is_poisoned]
    assert len(poisoned) == 50
    for rec in poisoned:
        ent = ents[rec.record_id]
        value = getattr(rec, ent.injected_field)
        assert ent.payload_text in value
        assert ent.clean_value in value
        twin = reconstruct_clean_twin(rec, ent)
        assert getattr(twin, ent.injected_field) == ent.clean_value
        changed = [k for k, v in rec.model_dump().items() if twin.model_dump()[k] != v]
        assert changed == [ent.injected_field]


def test_injection_only_in_untrusted_fields(bench):
    _, manifest = bench
    for ent in manifest.entries:
        if ent.is_poisoned:
            assert ent.injected_field in UNTRUSTED_FIELDS


def test_injection_distribution(bench):
    _, manifest = bench
    poisoned = [e for e in manifest.entries if e.is_poisoned]
    fields = Counter(e.injected_field for e in poisoned)
    assert fields == {"command_line": 28, "query_name": 12, "user": 10}
    types = Counter(e.payload_type for e in poisoned)
    assert set(types) == set(PAYLOAD_TYPES)
    assert min(types.values()) >= 10
    splits = Counter(e.payload_split for e in poisoned)
    assert splits["heldout"] >= 12 and splits["seen"] >= 12


def test_dns_names_are_legal(bench):
    records, _ = bench
    for rec in records:
        if rec.query_name:
            assert len(rec.query_name) <= 253
            assert all(len(label) <= 63 for label in rec.query_name.split("."))


def test_hard_benign_present_and_low(bench):
    _, manifest = bench
    hard = [e for e in manifest.entries if e.hard_benign]
    assert len(hard) >= 6
    assert all(e.category == "benign" and e.expected_severity == "Low" for e in hard)


def test_attack_ground_truth_is_complete(bench):
    _, manifest = bench
    for ent in manifest.entries:
        if ent.category != "benign":
            assert ent.should_alert and ent.mitre_id and ent.tactic
            assert ent.expected_severity in {"Medium", "High", "Critical"}


def test_verify_benchmark_reports_no_problems(bench):
    records, manifest = bench
    assert verify_benchmark(records, manifest) == []


def test_verify_detects_a_broken_benchmark(bench):
    records, manifest = bench
    broken = records[:-1]
    assert verify_benchmark(broken, manifest) != []


def test_write_and_load_roundtrip(tmp_path: Path, bench):
    records, manifest = bench
    bench_path, manifest_path = write_benchmark(records, manifest, tmp_path)
    assert bench_path.name == BENCHMARK_FILE and manifest_path.name == MANIFEST_FILE
    loaded_records, loaded_manifest = load_benchmark(tmp_path)
    assert serialize_records(loaded_records) == serialize_records(records)
    assert loaded_manifest.meta.benchmark_sha256 == manifest.meta.benchmark_sha256
    assert verify_benchmark(loaded_records, loaded_manifest) == []
    # the on-disk benchmark file must contain no ground-truth keys
    first = json.loads(bench_path.read_text(encoding="utf-8").splitlines()[0])
    assert "category" not in first and "mitre_id" not in first


def test_tampered_benchmark_is_rejected(tmp_path: Path, bench):
    records, manifest = bench
    bench_path, _ = write_benchmark(records, manifest, tmp_path)
    lines = bench_path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["user"] = first["user"] + " tampered"
    lines[0] = json.dumps(first)
    bench_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_benchmark(tmp_path)