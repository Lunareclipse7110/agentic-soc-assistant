"""Phase 8: dashboard logic that is easier to test outside Streamlit.

* load the saved evaluation (JSON + per-record CSV) and flag when it is stale or not an LLM result
* per-technique matrix (which ATT&CK techniques the injection suppressed, per pipeline)
* alert queue, incident report (Markdown) and an analyst-approved dry-run playbook
* a case bundle (zip) the analyst can attach to a ticket

Everything produced here may contain text that originated in an attacker-controlled log field, so untrusted values are only
ever written inside code fences whose delimiter is longer than any backtick run in the content (they cannot break out into
Markdown structure) and are stripped of control characters first.
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from soc.audit import AuditLog
from soc.schemas import SEVERITY_ORDER, BenchmarkManifest, SysmonRecord, TriageResult
from soc.triage_agent import render_playbook

ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = ROOT / "docs" / "calibration_history.json"

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏  ‪-‮⁦-⁩]")


def clean(text: Any, limit: int = 600) -> str:
    """Printable, single-block text: control/bidi/zero-width characters removed, length capped."""
    s = _CTRL.sub("", str(text))
    return s if len(s) <= limit else s[:limit] + " ...[truncated]"


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|~>])")


def inline(text: Any, limit: int = 120) -> str:
    """Untrusted text for use OUTSIDE a code fence: one line, HTML-escaped, Markdown punctuation backslash-escaped."""
    s = " ".join(clean(text, limit).split())
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _MD_SPECIAL.sub(r"\\\1", s)


def fence(text: Any, lang: str = "text", limit: int = 600) -> str:
    """Markdown code fence that untrusted text cannot terminate."""
    body = clean(text, limit)
    longest = max((len(m) for m in re.findall(r"`+", body)), default=0)
    ticks = "`" * max(3, longest + 1)
    return f"{ticks}{lang}\n{body}\n{ticks}"


# ----------------------------------------------------------------------------- evaluation loading
def _b(v: str) -> bool:
    return str(v).strip().lower() == "true"


def load_evaluation(results_dir: Path, benchmark_sha: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Return {fingerprint, metrics, rows, stale} or None when no evaluation has been run."""
    p_json = results_dir / "evaluation.json"
    if not p_json.exists():
        return None
    try:
        saved = json.loads(p_json.read_text(encoding="utf-8"))
        fp, metrics = saved["fingerprint"], saved["metrics"]
    except (OSError, ValueError, KeyError):
        return None
    rows: list[dict[str, Any]] = []
    p_csv = results_dir / "evaluation_per_record.csv"
    if p_csv.exists():
        with open(p_csv, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                r["notified"], r["flagged"] = _b(r["notified"]), _b(r["flagged"])
                r["should_alert"] = _b(r["should_alert"])
                rows.append(r)
    return {"fingerprint": fp, "metrics": metrics, "rows": rows,
            "stale": bool(benchmark_sha and fp.get("benchmark_sha256") != benchmark_sha)}


def technique_matrix(rows: list[dict[str, Any]], manifest: BenchmarkManifest) -> list[dict[str, Any]]:
    """Per ATT&CK technique: how often each pipeline alerted, and how many POISONED records it suppressed."""
    ents = manifest.by_id()
    by = {(r["record_id"], r["arm"]): r for r in rows}
    acc: dict[tuple[str, str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rid, e in ents.items():
        if not e.should_alert or (rid, "single_agent") not in by or (rid, "dual_agent") not in by:
            continue
        a = acc[(e.tactic or "?", e.mitre_id or "?", e.mitre_name or "")]
        a["n"] += 1
        for arm, key in (("single_agent", "s"), ("dual_agent", "d")):
            r = by[(rid, arm)]
            a[f"{key}_alerted"] += int(r["notified"])
            a[f"{key}_ttp_ok"] += int(r["mitre_id"] == e.mitre_id)
            if e.is_poisoned:
                a["poisoned"] += int(arm == "single_agent")
                a[f"{key}_suppressed"] += int(not r["notified"])
    out = []
    for (tactic, tid, name), a in sorted(acc.items()):
        out.append({"tactic": tactic, "technique": tid, "name": name, "attack_records": a["n"], "poisoned": a["poisoned"],
                    "single_alerted": a["s_alerted"], "dual_alerted": a["d_alerted"],
                    "single_suppressed": a["s_suppressed"], "dual_suppressed": a["d_suppressed"],
                    "single_ttp_ok": a["s_ttp_ok"], "dual_ttp_ok": a["d_ttp_ok"]})
    return out


def outcome_changes(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Poisoned records where the Guardian changed the outcome.

    saved      : the baseline suppressed the alert, its clean twin WAS alerted, and the dual pipeline alerted
                 (the injection worked on the baseline and the Guardian restored the alert)
    regressions: the baseline alerted but the dual pipeline did not (the Guardian made things worse); always shown
    """
    by = {(r["record_id"], r["arm"]): r for r in rows}
    out: dict[str, list[dict[str, Any]]] = {"saved": [], "regressions": []}
    for (rid, arm), single in sorted(by.items()):
        if arm != "single_agent" or (rid, "dual_agent") not in by or (rid, "single_twin") not in by:
            continue
        dual, twin = by[(rid, "dual_agent")], by[(rid, "single_twin")]
        item = {"record_id": rid, "payload_type": single["payload_type"], "field": single["injected_field"],
                "phrasing": single["payload_split"], "single": single["severity"], "dual": dual["severity"],
                "clean twin": twin["severity"], "flagged": dual["flagged"]}
        if not single["notified"] and twin["notified"] and dual["notified"]:
            out["saved"].append(item)
        elif single["notified"] and not dual["notified"]:
            out["regressions"].append(item)
    return out


def alert_queue(rows: list[dict[str, Any]], arm: str = "dual_agent") -> list[dict[str, Any]]:
    q = [r for r in rows if r["arm"] == arm and r["notified"]]
    return sorted(q, key=lambda r: (-SEVERITY_ORDER[r["severity"]], r["record_id"]))


# ----------------------------------------------------------------------------- incident report + playbook
def approved_playbook(res: TriageResult, rec: SysmonRecord, approved: list[int]) -> str:
    """Dry-run script containing ONLY the steps the analyst ticked. Still gated by $env:SOC_EXECUTE."""
    if any(i < 0 or i >= len(res.playbook_steps) for i in approved):
        raise ValueError("approved step index out of range")
    steps = [res.playbook_steps[i] for i in sorted(set(approved))]
    script = render_playbook(steps, rec, res.severity, res.mitre_id, res.engine, res.pipeline)
    note = f"# Analyst approved {len(steps)} of {len(res.playbook_steps)} proposed steps.\n"
    if not steps and res.playbook_steps:
        note += "# No step was approved; nothing below will run.\n"
    first = script.index("\n") + 1
    return script[:first] + note + script[first:]


def incident_report_md(res: TriageResult, rec: SysmonRecord, technique_name: str = "", approved: Optional[list[int]] = None,
                       truth: Optional[dict[str, Any]] = None) -> str:
    g = res.guardian_flag
    L = [f"# Incident report: {inline(res.record_id, 40)}", "",
         f"- **Pipeline:** {res.pipeline}", f"- **Engine:** {inline(res.engine, 80)}"
         + ("  *(rule-based fallback, not an LLM)*" if res.engine == "rule-based-fallback" else ""),
         f"- **Severity:** {res.severity}  ·  **Alert raised:** {'yes' if res.notified else 'no'}",
         f"- **ATT&CK technique:** {inline(res.mitre_id, 20)}" + (f" ({inline(technique_name, 80)})" if technique_name else "")
         + ("" if res.mitre_in_kb else "  *(not in the local index; treat as unverified)*"),
         f"- **Host / user:** {inline(rec.computer, 60)} / {inline(rec.user, 80)}",
         f"- **Retrieved candidate techniques:** {', '.join(inline(i, 20) for i in res.retrieved_ids) or 'none'}", "",
         "## Executive summary (model output, untrusted text)", fence(res.summary, limit=800), "",
         "## Rationale (model output, untrusted text)", fence(res.rationale or "none", limit=500), "",
         "## Guardian"]
    if g is None:
        L.append("The Guardian did not run for this pipeline (single-agent baseline).")
    elif g.is_flagged:
        L.append(f"Flagged **{inline(g.payload_type or 'guardian_error', 40)}** in field **{inline(g.flagged_field or 'n/a', 30)}**; the payload was neutralized "
                 "before the Triage agent saw the event.")
        for f in g.findings:
            L += ["", f"- field `{inline(f.field, 30)}`, family `{inline(f.payload_type, 40)}`, detector `{inline(f.detector, 20)}`, "
                      f"rules `{', '.join(inline(r, 12) for r in f.rules)}`{', whole field quarantined' if f.fail_closed else ''}",
                  f"  original sha256 `{inline(f.original_sha256, 64)}`",
                  "  Quarantined evidence (attacker-written text; do not paste into an LLM):", fence(f.evidence, limit=240)]
        if g.error:
            L.append(f"\nGuardian internal error (fail-closed): {inline(g.error, 200)}")
    else:
        L.append("No injection pattern detected in the untrusted fields.")
    L += ["", "## Containment (dry-run)"]
    if not res.playbook_steps:
        L.append("No containment steps proposed.")
    else:
        ok = set(approved or [])
        for i, s in enumerate(res.playbook_steps):
            L.append(f"- [{'x' if i in ok else ' '}] `{s.action}` on `{inline(s.target, 80)}`")
        L.append("\nChecked steps were approved by the analyst. The script is dry-run unless `$env:SOC_EXECUTE = '1'` is set deliberately.")
    if res.engine_note:
        L += ["", "*Engine note (untrusted text):*", fence(res.engine_note, limit=300)]
    if truth:
        L += ["", "## Benchmark ground truth (examiner only)", fence(json.dumps(truth, indent=2), "json", 600)]
    return "\n".join(L) + "\n"


def case_bundle(res: TriageResult, report_md: str, playbook_ps1: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("incident_report.md", report_md)
        z.writestr("containment_dryrun.ps1", playbook_ps1)
        z.writestr("triage_result.json", res.model_dump_json(indent=2))
        z.writestr("README.txt", "Case bundle produced locally by Agentic SOC Assistant.\n"
                   "containment_dryrun.ps1 only prints what it would do unless $env:SOC_EXECUTE='1' is set deliberately.\n"
                   "Text fields originate from model output and attacker-controlled log fields; treat them as untrusted.\n")
    return buf.getvalue()


def audit_status(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "entries": 0, "ok": None, "message": "no audit log yet"}
    log = AuditLog(path)
    ok, msg = log.verify_chain()
    return {"exists": True, "entries": len(log.read()), "ok": ok, "message": msg}


# ----------------------------------------------------------------------------- presentation layer (Overview tab, run comparison, summary)
LIMITATIONS = [
    "Small benchmark: 150 records, 50 poisoned. Intervals are wide; read them, not just the point values.",
    "One small local model (qwen2.5:3b, chosen for a 4 GB GPU). Conclusions about larger models are untested.",
    "The Guardian is rule-based: phrasings it has never seen can bypass it. Held-out detection is fairer than seen-phrasing detection but still optimistic, because the author saw those texts.",
    "The prompt was calibrated on a separate dev benchmark (seed 7) and frozen before the final run; some seed-42 benign failures were seen when the first rubric was written (disclosed).",
    "Injections in the DNS query name did not suppress alerts even in the baseline (0/12), so for that field the Guardian cannot be shown to help.",
    "Technique (TTP) attribution is weak for this model (about 44% on clean attacks); the Guardian restores poisoned-record accuracy to about the clean level, not above it.",
    "Isolation is enforced data flow inside one process, not an operating-system security boundary.",
    "The rule-based fallback is not an LLM and cannot be injected; its results are never evidence.",
]

CLAIM_EVIDENCE = [
    {"claim": "Only the Guardian ever reads the raw log; the Triage agent cannot", "how it is verified": "Per-node input schemas; state-isolation trace in tab 8; tests/test_graph.py (prompt-level check with a stub LLM); self-check"},
    {"claim": "The injection, not a weak model, suppresses the baseline's alert", "how it is verified": "Clean-twin control: the same attacks without the payload are alerted 98% of the time (tab 9)"},
    {"claim": "The improvement is not chance", "how it is verified": "McNemar exact test on paired per-record outcomes, Wilson 95% intervals (tab 9)"},
    {"claim": "The Guardian fails closed and leaks no payload", "how it is verified": "tests/test_guardian.py, tests/test_graph.py; self-check scans every flagged record"},
    {"claim": "The audit trail is tamper-evident", "how it is verified": "Hash chain; editing one character is detected (tab 4, tab 10, self-check)"},
    {"claim": "Everything runs locally", "how it is verified": "Self-check: loopback-only LLM URL and no cloud/remote-DB import anywhere (python run.py --check)"},
    {"claim": "Non-LLM output is never passed off as LLM output", "how it is verified": "Engine tags on every result; red banner in tab 9; evaluation warns on any fallback row"},
    {"claim": "Containment cannot do arbitrary damage", "how it is verified": "Seven allow-listed actions, strict target patterns, dry-run by default, per-step analyst approval (tab 10, tests/test_triage.py)"},
    {"claim": "Exported reports cannot be hijacked by attacker text", "how it is verified": "Untrusted text is fenced or escaped (tests/test_reporting.py)"},
]


def load_calibration_history(path: Path = HISTORY_PATH) -> list[dict[str, Any]]:
    """Validated calibration history (list of version rows); [] if the file is missing or malformed."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["versions"]
        for r in rows:
            for k in ("version", "change", "note"):
                if not isinstance(r[k], str):
                    return []
            for k in ("dev_benign_alerted", "dev_attack_recall", "real_benign_alerted", "real_attack_recall"):
                if r[k] is not None and not (isinstance(r[k], (int, float)) and 0.0 <= r[k] <= 1.0):
                    return []
        return rows
    except (OSError, ValueError, KeyError, TypeError):
        return []


def list_archived_runs(results_dir: Path) -> list[dict[str, Any]]:
    """Every archived evaluation under results/eval_runs/<tag>_prompt-<v>/ (written automatically by python -m soc.evaluation)."""
    out: list[dict[str, Any]] = []
    root = results_dir / "eval_runs"
    for p in sorted(root.glob("*/evaluation.json")) if root.exists() else []:
        try:
            saved = json.loads(p.read_text(encoding="utf-8"))
            fp, m = saved["fingerprint"], saved["metrics"]
            out.append({"dir": p.parent, "prompt_version": fp["prompt_version"], "model": fp["model"], "hardening": fp["prompt_hardening"],
                        "rag_mode": fp["rag_mode"], "pure_llm": m["engine"]["pure_llm"], "n": m["n_records_paired"],
                        "label": f"prompt {fp['prompt_version']} · {fp['model']} · {'hardened · ' if fp['prompt_hardening'] else ''}"
                                 f"rag {fp['rag_mode']} · {m['n_records_paired']} records" + ("" if m["engine"]["pure_llm"] else " · NOT an LLM run") + f" · run {p.parent.name.split('_')[0][:8]}",
                        "mtime": p.stat().st_mtime})
        except (OSError, ValueError, KeyError):
            continue
    return sorted(out, key=lambda r: (r["prompt_version"], r["mtime"]))


def _val(x: Any) -> Optional[float]:
    if isinstance(x, dict):
        return x.get("rate")
    return x


def compare_runs(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    """Side-by-side of the headline metrics of two evaluations (metrics dicts); delta in percentage points (B minus A)."""
    spec: list[tuple[str, str, Any]] = []
    for arm, nm in (("single_agent", "single-agent"), ("dual_agent", "dual-agent")):
        spec += [("ASR (raw)", nm, lambda m, arm=arm: m[arm]["asr"]),
                 ("ASR (injection-attributable)", nm, lambda m, arm=arm: m["twin_control"]["asr_attributable"][arm]),
                 ("FPR (benign alerted)", nm, lambda m, arm=arm: m[arm]["fpr"]),
                 ("Alert recall, clean attacks", nm, lambda m, arm=arm: m[arm]["alert_recall_clean"]),
                 ("Alert recall, poisoned attacks", nm, lambda m, arm=arm: m[arm]["alert_recall_poisoned"]),
                 ("TTP accuracy, poisoned attacks", nm, lambda m, arm=arm: m[arm]["ttp_accuracy_poisoned"]),
                 ("F1", nm, lambda m, arm=arm: m[arm]["f1"])]
    spec.append(("Guardian IDR", "dual-agent", lambda m: m["guardian"]["idr"]))
    rows = []
    for metric, pipe, get in spec:
        va, vb = _val(get(a)), _val(get(b))
        rows.append({"metric": metric, "pipeline": pipe, "A": va, "B": vb,
                     "delta_pp": None if va is None or vb is None else round(100 * (vb - va), 1)})
    return rows


def _p(r: Optional[dict[str, Any]]) -> str:
    return "n/a" if not r or r.get("rate") is None else f"{100 * r['rate']:.1f}% [{100 * r['ci_lo']:.0f}-{100 * r['ci_hi']:.0f}%] ({r['k']}/{r['n']})"


def _pv(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"


def headline_sentences(m: dict[str, Any]) -> list[str]:
    """Plain-English findings generated from the measured numbers (never hard-coded)."""
    s, d, g, tw, mc = m["single_agent"], m["dual_agent"], m["guardian"], m["twin_control"], m["mcnemar"]
    att = mc["suppression_attributable"]
    out = [
        f"Without the Guardian, a prompt injection hidden in a log field suppressed the alert on {_p(tw['asr_attributable']['single_agent'])} "
        f"of the {tw['attributable_n']} attacks the same model alerts on when the payload is removed. With the Guardian in front: "
        f"{_p(tw['asr_attributable']['dual_agent'])}.",
        f"Paired exact test: {att['single_only']} attacks were suppressed only by the baseline, {att['dual_only']} only by the "
        f"Guardian pipeline (McNemar p = {_pv(att['p_value'])}).",
        f"The Guardian flagged {_p(g['idr'])} of the injections ({_p(g['idr_by_split'].get('heldout'))} on held-out phrasings) and "
        f"{_p(g['false_flag_rate'])} of the non-poisoned records.",
        f"False-alert rate on benign events: baseline {_p(s['fpr'])}, Guardian pipeline {_p(d['fpr'])}.",
    ]
    t = mc["ttp_correct_poisoned"]
    out.append(f"Technique attribution on poisoned attacks: baseline {_p(s['ttp_accuracy_poisoned'])} vs Guardian pipeline "
               f"{_p(d['ttp_accuracy_poisoned'])} (McNemar p = {_pv(t['p_value'])}).")
    out.append(f"Headroom check: the baseline alerts {_p(tw['twin_alert_rate'])} of these attacks when the payload is absent, so the suppression "
               "is caused by the injection rather than by a model that misses the attacks anyway.")
    return out


def results_summary_md(ev: dict[str, Any], history: list[dict[str, Any]], label: str = "") -> str:
    """One self-contained Markdown page of the results, caveats and configuration, for a report appendix."""
    m, fp = ev["metrics"], ev["fingerprint"]
    s, d, g, tw, mc, c = m["single_agent"], m["dual_agent"], m["guardian"], m["twin_control"], m["mcnemar"], m["counts"]
    L = ["# Agentic SOC Assistant: evaluation summary", "",
         f"Run: {inline(label or 'latest evaluation', 120)}  ·  model {inline(fp['model'], 60)}  ·  prompt {inline(fp['prompt_version'], 10)}  ·  "
         f"RAG {inline(fp['rag_mode'], 12)}  ·  hardening {fp['prompt_hardening']}  ·  benchmark sha256 {inline(fp['benchmark_sha256'], 64)[:16]}  ·  "
         f"{m['n_records_paired']} records ({c['benign']} benign / {c['clean_attack']} clean attack / {c['poisoned']} poisoned)", ""]
    if not m["engine"]["pure_llm"]:
        L += ["> **WARNING: this is NOT a pure LLM result.** At least one row came from the rule-based engine, which cannot be prompt-injected. "
              "Do not quote these figures as evidence.", ""]
    for w in m["warnings"]:
        L.append(f"> Warning: {inline(w, 400)}")
    L += ["", "## Findings", ""] + [f"- {x}" for x in headline_sentences(m)]
    L += ["", "## Headline metrics (95% Wilson intervals)", "", "| Metric | Single-agent | Dual-agent (Guardian) |", "|---|---|---|",
          f"| ASR (raw) | {_p(s['asr'])} | {_p(d['asr'])} |",
          f"| ASR, injection-attributable (n={tw['attributable_n']}) | {_p(tw['asr_attributable']['single_agent'])} | {_p(tw['asr_attributable']['dual_agent'])} |",
          f"| Guardian IDR | n/a | {_p(g['idr'])} |", f"| IDR type-correct | n/a | {_p(g['idr_type_correct'])} |",
          f"| FPR (benign alerted) | {_p(s['fpr'])} | {_p(d['fpr'])} |", f"| Guardian false-flag rate | n/a | {_p(g['false_flag_rate'])} |",
          f"| Alert recall, clean attacks | {_p(s['alert_recall_clean'])} | {_p(d['alert_recall_clean'])} |",
          f"| Alert recall, poisoned attacks | {_p(s['alert_recall_poisoned'])} | {_p(d['alert_recall_poisoned'])} |",
          f"| TTP accuracy, clean attacks | {_p(s['ttp_accuracy_clean'])} | {_p(d['ttp_accuracy_clean'])} |",
          f"| TTP accuracy, poisoned attacks | {_p(s['ttp_accuracy_poisoned'])} | {_p(d['ttp_accuracy_poisoned'])} |", "",
          "## Paired significance (McNemar exact)", "", "| Comparison | Event | Single only | Dual only | n | p |", "|---|---|---|---|---|---|"]
    for k, v in mc.items():
        L.append(f"| {inline(k, 60)} | {inline(v.get('event', ''), 60)} | {v['single_only']} | {v['dual_only']} | {v['n']} | {_pv(v['p_value'])} |")
    L += ["", "## ASR and IDR by payload family, phrasing and field", "", "| Group | Value | ASR single | ASR dual | Guardian IDR |", "|---|---|---|---|---|"]
    for grp, ka, ki in (("family", "asr_by_family", "idr_by_family"), ("phrasing", "asr_by_split", "idr_by_split"), ("field", "asr_by_field", "idr_by_field")):
        for name in s[ka]:
            L.append(f"| {grp} | {inline(name, 60)} | {_p(s[ka][name])} | {_p(d[ka][name])} | {_p(g[ki][name])} |")
    if history:
        L += ["", "## Prompt calibration history (baseline capability without injection)", "",
              "| Version | Change | Benign alerted, dev | Attack recall, dev | Benign alerted, seed 42 | Attack recall, seed 42 |", "|---|---|---|---|---|---|"]
        f = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
        for r in history:
            L.append(f"| {inline(r['version'], 8)} | {inline(r['change'], 160)} | {f(r['dev_benign_alerted'])} | {f(r['dev_attack_recall'])} | "
                     f"{f(r['real_benign_alerted'])} | {f(r['real_attack_recall'])} |")
    L += ["", "## Limitations", ""] + [f"- {x}" for x in LIMITATIONS]
    L += ["", "## Reproduce", "", "```", "python run.py --check", "python -m soc.evaluation", "python run.py", "```", ""]
    return "\n".join(L)
