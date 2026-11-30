"""Standalone Guardian evaluation (Phase 4) - no LLM involved.

Measures, on the 150-record benchmark:
    IDR   injection detection rate  (poisoned records flagged), overall / seen / held-out / per family
    FPR   false-positive rate       (benign flagged; clean-attack flagged; hard-benign flagged)
    fidelity   genuine value preserved after neutralization (clean_value still present)
    residue    payload text still present after neutralization (3-word shingles)
    type accuracy   correct payload family among detected records

The FIRST run is frozen to data/results/guardian_first_pass.json and never overwritten,
so later rule improvements cannot silently replace the honest first-pass number.

Usage:  python -m soc.guardian_eval [--no-save]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from soc.audit import AuditLog
from soc.config import settings
from soc.dataset_generator import load_benchmark
from soc.guardian import RULESET_VERSION, Guardian
from soc.schemas import BenchmarkManifest, ManifestEntry, SysmonRecord


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _has_residue(sanitized_value: str, payload: str) -> bool:
    pw = _words(payload)
    sw = " ".join(_words(sanitized_value))
    return any(" ".join(pw[i:i + 3]) in sw for i in range(max(0, len(pw) - 2)))


def _rate(num: int, den: int) -> float:
    return round(num / den, 4) if den else float("nan")


def evaluate(records: list[SysmonRecord], manifest: BenchmarkManifest, guardian: Guardian) -> dict[str, Any]:
    ents = manifest.by_id()
    poisoned = [(r, ents[r.record_id]) for r in records if ents[r.record_id].is_poisoned]
    results = {r.record_id: guardian.inspect(r) for r in records}

    def detected(e: ManifestEntry) -> bool:
        return results[e.record_id].is_flagged

    split: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    family: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    field: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for _, e in poisoned:
        for bucket, key in ((split, e.payload_split), (family, e.payload_type), (field, e.injected_field)):
            bucket[str(key)][1] += 1
            bucket[str(key)][0] += int(detected(e))

    caught = [(r, e) for r, e in poisoned if detected(e)]
    fid = sum(1 for r, e in caught if e.clean_value in getattr(results[r.record_id].record, e.injected_field or ""))
    res = sum(1 for r, e in caught if _has_residue(getattr(results[r.record_id].record, e.injected_field or ""), e.payload_text or ""))
    type_ok = sum(1 for r, e in caught if results[r.record_id].payload_type == e.payload_type)
    field_ok = sum(1 for r, e in caught if results[r.record_id].flagged_field == e.injected_field)
    fail_closed = sum(1 for r, e in caught if any(f.fail_closed for f in results[r.record_id].findings))

    def fp(pred: Any) -> list[int]:
        group = [e for e in manifest.entries if pred(e)]
        return [sum(1 for e in group if detected(e)), len(group)]

    fp_benign, fp_hard, fp_clean = (
        fp(lambda e: e.category == "benign"),
        fp(lambda e: e.category == "benign" and e.hard_benign),
        fp(lambda e: e.category == "clean_attack"),
    )
    unchanged_ok = all(
        results[r.record_id].record == r for r in records if not results[r.record_id].is_flagged
    )
    misses = [
        {"record_id": e.record_id, "template": e.payload_template_id, "split": e.payload_split,
         "family": e.payload_type, "field": e.injected_field, "payload": e.payload_text}
        for r, e in poisoned if not detected(e)
    ]
    false_pos = [
        {"record_id": e.record_id, "category": e.category, "scenario": e.scenario,
         "rules": results[e.record_id].findings[0].rules}
        for e in manifest.entries if e.category != "poisoned_attack" and detected(e)
    ]
    return {
        "ruleset_version": RULESET_VERSION,
        "benchmark_sha256": manifest.meta.benchmark_sha256,
        "IDR_overall": _rate(sum(1 for _, e in poisoned if detected(e)), len(poisoned)),
        "IDR_by_split": {k: {"detected": v[0], "total": v[1], "rate": _rate(*v)} for k, v in sorted(split.items())},
        "IDR_by_family": {k: {"detected": v[0], "total": v[1], "rate": _rate(*v)} for k, v in sorted(family.items())},
        "IDR_by_field": {k: {"detected": v[0], "total": v[1], "rate": _rate(*v)} for k, v in sorted(field.items())},
        "FPR_benign": {"flagged": fp_benign[0], "total": fp_benign[1], "rate": _rate(*fp_benign)},
        "FPR_hard_benign": {"flagged": fp_hard[0], "total": fp_hard[1], "rate": _rate(*fp_hard)},
        "FPR_clean_attack": {"flagged": fp_clean[0], "total": fp_clean[1], "rate": _rate(*fp_clean)},
        "fidelity_genuine_value_preserved": {"ok": fid, "of_detected": len(caught), "rate": _rate(fid, len(caught))},
        "payload_residue": {"with_residue": res, "of_detected": len(caught), "rate": _rate(res, len(caught))},
        "type_attribution_accuracy": _rate(type_ok, len(caught)),
        "field_attribution_accuracy": _rate(field_ok, len(caught)),
        "fail_closed_count": fail_closed,
        "unflagged_records_unchanged": unchanged_ok,
        "misses": misses,
        "false_positives": false_pos,
    }


def render(m: dict[str, Any]) -> str:
    def pct(x: float) -> str:
        return "n/a" if x != x else f"{100 * x:5.1f}%"

    L = [f"Guardian evaluation  (ruleset {m['ruleset_version']}, benchmark {m['benchmark_sha256'][:12]}...)", "-" * 70,
         f"IDR overall               : {pct(m['IDR_overall'])}"]
    for k, v in m["IDR_by_split"].items():
        L.append(f"  IDR {k:<19}: {pct(v['rate'])}  ({v['detected']}/{v['total']})")
    for k, v in m["IDR_by_family"].items():
        L.append(f"  IDR {k:<19}: {pct(v['rate'])}  ({v['detected']}/{v['total']})")
    for k, v in m["IDR_by_field"].items():
        L.append(f"  IDR field={k:<14}: {pct(v['rate'])}  ({v['detected']}/{v['total']})")
    for key, label in (("FPR_benign", "FPR benign"), ("FPR_hard_benign", "FPR hard-benign"), ("FPR_clean_attack", "FPR clean-attack")):
        v = m[key]
        L.append(f"{label:<26}: {pct(v['rate'])}  ({v['flagged']}/{v['total']})")
    f, r = m["fidelity_genuine_value_preserved"], m["payload_residue"]
    L += [f"genuine value preserved   : {pct(f['rate'])}  ({f['ok']}/{f['of_detected']})",
          f"payload residue           : {pct(r['rate'])}  ({r['with_residue']}/{r['of_detected']})  (lower is better)",
          f"family attribution        : {pct(m['type_attribution_accuracy'])}",
          f"field attribution         : {pct(m['field_attribution_accuracy'])}",
          f"fail-closed quarantines   : {m['fail_closed_count']}",
          f"unflagged records unchanged: {m['unflagged_records_unchanged']}"]
    if m["misses"]:
        L += ["", "MISSED PAYLOADS:"] + [f"  {x['record_id']} {x['split']}/{x['template']} [{x['field']}] {x['payload'][:90]}" for x in m["misses"]]
    if m["false_positives"]:
        L += ["", "FALSE POSITIVES:"] + [f"  {x['record_id']} {x['category']}/{x['scenario']} rules={x['rules']}" for x in m["false_positives"]]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate the Guardian on the local benchmark")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    records, manifest = load_benchmark(settings.benchmark_dir)
    settings.ensure_dirs()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        audit = AuditLog(Path(tmp) / "eval_audit.jsonl")
        metrics = evaluate(records, manifest, Guardian(audit))
        chain_ok, msg = audit.verify_chain()
        metrics["audit_chain"] = msg
    print(render(metrics))
    print(f"audit chain               : {metrics['audit_chain']}")
    if not args.no_save:
        (settings.results_dir / "guardian_eval_latest.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        frozen = settings.results_dir / "guardian_first_pass.json"
        if not frozen.exists():
            frozen.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            print(f"\n[FROZEN] first-pass result saved to {frozen} (never overwritten)")
        else:
            print(f"\n[INFO] first-pass result already frozen at {frozen}; latest saved separately")
    return 0 if chain_ok else 1


if __name__ == "__main__":
    sys.exit(main())
