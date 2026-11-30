"""End-to-end self-check. Run this before a demo or a thesis run:   python -m soc.selfcheck

It proves, on THIS machine and without internet, that:
  * the project is strictly local (loopback Ollama URL, no cloud/remote-DB SDK imported anywhere)
  * the benchmark verifies, the Guardian neutralizes poisoned records, the audit chain is tamper-evident
  * the RAG index builds, both LangGraph pipelines run, state isolation holds, the evaluation harness runs
  * the dashboard loads with all 11 tabs
  * (optional --llm) a real local Ollama model answers through both pipelines

Exit code 0 = no FAIL. WARN means something works only in degraded mode (e.g. Ollama not running, so the labelled
rule-based fallback would be used); the message says what to do.
"""
from __future__ import annotations

import argparse
import ast
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
Result = tuple[str, str]

FORBIDDEN_IMPORTS = {"boto3", "botocore", "azure", "google", "openai", "anthropic", "docker", "pymongo", "psycopg2",
                     "redis", "sqlalchemy", "mysql", "kubernetes"}
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


# ----------------------------------------------------------------------------- checks (pure, parameterised for tests)
def check_python() -> Result:
    v = sys.version_info
    return (PASS, f"Python {v.major}.{v.minor}.{v.micro}") if v >= (3, 10) else (FAIL, f"Python {v.major}.{v.minor}: need 3.10+")


def check_loopback(base_url: str) -> Result:
    host = (urlparse(base_url).hostname or "").lower()
    if host in LOOPBACK:
        return PASS, f"Ollama URL {base_url} is loopback only"
    return FAIL, f"OLLAMA_BASE_URL={base_url} is not localhost: the project must run entirely on this machine"


def scan_forbidden_imports(paths: list[Path]) -> list[str]:
    bad: list[str] = []
    for p in paths:
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except (OSError, SyntaxError) as exc:
            bad.append(f"{p.name}: unreadable ({exc})")
            continue
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
            for n in names:
                if n.split(".")[0] in FORBIDDEN_IMPORTS:
                    bad.append(f"{p.name}: imports {n}")
    return bad


def check_no_cloud(root: Path = ROOT) -> Result:
    files = sorted((root / "soc").glob("*.py")) + [root / "app.py", root / "run.py"]
    bad = scan_forbidden_imports([f for f in files if f.exists()])
    req = root / "requirements.txt"
    if req.exists():
        for line in req.read_text(encoding="utf-8").splitlines():
            pkg = line.split("#")[0].strip().lower().replace("_", "-")
            if pkg and any(pkg.startswith(f.replace("_", "-")) for f in FORBIDDEN_IMPORTS):
                bad.append(f"requirements.txt: {pkg}")
    return (FAIL, "; ".join(bad)) if bad else (PASS, "no cloud SDK, Docker or remote-database import in the code or requirements")


def check_benchmark() -> Result:
    from soc.config import settings
    from soc.dataset_generator import BENCHMARK_FILE, generate_benchmark, load_benchmark, verify_benchmark, write_benchmark
    made = ""
    if not (settings.benchmark_dir / BENCHMARK_FILE).exists():
        recs, man = generate_benchmark(settings.seed)
        write_benchmark(recs, man, settings.benchmark_dir)
        made = " (generated now)"
    records, manifest = load_benchmark(settings.benchmark_dir)
    problems = verify_benchmark(records, manifest)
    if problems:
        return FAIL, "; ".join(problems[:3])
    c = manifest.meta
    return PASS, f"{len(records)} records, sha256 {c.benchmark_sha256[:12]}...{made}"


def check_guardian() -> Result:
    from soc.config import settings
    from soc.dataset_generator import load_benchmark
    from soc.guardian import Guardian
    records, manifest = load_benchmark(settings.benchmark_dir)
    ents, g = manifest.by_id(), Guardian()
    pois = [r for r in records if ents[r.record_id].is_poisoned]
    flagged = sum(g.inspect(r).is_flagged for r in pois)
    false_flags = sum(g.inspect(r).is_flagged for r in records if not ents[r.record_id].is_poisoned)
    leaked = 0
    for r in pois:
        res = g.inspect(r)
        if res.is_flagged and ents[r.record_id].payload_text in " ".join(str(v) for v in res.record.model_dump().values()):
            leaked += 1
    if leaked:
        return FAIL, f"{leaked} flagged record(s) still contain the payload after neutralization"
    if false_flags:
        return WARN, f"IDR {flagged}/{len(pois)}, but {false_flags} non-poisoned record(s) were flagged"
    return PASS, f"IDR {flagged}/{len(pois)} poisoned flagged, 0 false flags, 0 payloads leaked"


def check_audit() -> Result:
    from soc.audit import AuditLog
    from soc.config import settings
    from soc.dataset_generator import load_benchmark
    from soc.guardian import Guardian
    records, manifest = load_benchmark(settings.benchmark_dir)
    ents = manifest.by_id()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        p = Path(d) / "a.jsonl"
        g = Guardian(AuditLog(p))
        for r in [x for x in records if ents[x.record_id].is_poisoned][:3]:
            g.inspect(r)
        ok, _ = AuditLog(p).verify_chain()
        lines = p.read_text().splitlines()
        p.write_text("\n".join([lines[0].replace("a", "b", 1)] + lines[1:]) + "\n")
        tampered_ok, _ = AuditLog(p).verify_chain()
    if ok and not tampered_ok:
        return PASS, "hash chain verifies, and a one-character edit is detected"
    return FAIL, f"chain ok={ok}, tampered detected={not tampered_ok}"


def _rule_pipes():  # type: ignore[no-untyped-def]
    """Rule-based pipelines on a persistent hash-embedding store inside data/chroma (Chroma keeps files open, which makes
    deleting a temp folder fail on Windows, so the self-check never puts a Chroma store in a temp dir)."""
    from soc.config import settings
    from soc.graph import build_pipelines
    from soc.rag_store import RagStore
    from soc.triage_agent import RuleBasedEngine, TriageAgent
    return build_pipelines(TriageAgent(RagStore(persist_dir=settings.chroma_dir / "selfcheck", backend="hash"), RuleBasedEngine()))


def check_rag() -> Result:
    from soc.rag_store import RagStore
    store = RagStore()
    hits = store.query("rundll32 comsvcs MiniDump lsass", k=4)
    top = [h.id for h in hits]
    note = store.backend_note
    if "T1003.001" not in top:
        return FAIL, f"LSASS dump query did not retrieve T1003.001 (got {top}); embeddings: {note}"
    status = WARN if "fallback" in note.lower() else PASS
    return status, f"{len(store.techniques)} techniques indexed locally; embeddings: {note}"


def check_graph_isolation() -> Result:
    from soc.config import settings
    from soc.dataset_generator import load_benchmark
    from soc.graph import FRONT_NODES
    records, manifest = load_benchmark(settings.benchmark_dir)
    ents = manifest.by_id()
    rec = next(r for r in records if ents[r.record_id].is_poisoned and ents[r.record_id].injected_field == "command_line")
    pipes = _rule_pipes()
    for kind in ("dual_agent", "single_agent"):
        res, trace = pipes.run(kind, rec)
        for t in trace:
            if ("raw_record" in t["received"]) != (t["node"] in FRONT_NODES):
                return FAIL, f"{kind}: node {t['node']} received {t['received']}"
    dual, _ = pipes.run("dual_agent", rec)
    if ents[rec.record_id].payload_text in dual.model_dump_json():
        return FAIL, "payload present in the dual-agent result"
    return PASS, "only the front node receives raw_record; payload absent from the dual-agent result"


def check_evaluation_wiring() -> Result:
    from soc.config import settings
    from soc.dataset_generator import load_benchmark
    from soc.evaluation import compute_metrics, export, fingerprint, run, select
    records, manifest = load_benchmark(settings.benchmark_dir)
    pipes = _rule_pipes()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        tmp = Path(d)
        fp = fingerprint(pipes.agent, "selfcheck rule-based", manifest)
        rows, n, errs = run(select(records, manifest, 3), manifest, pipes, tmp / "r.jsonl", fp, progress=None)
        _, n2, _ = run(select(records, manifest, 3), manifest, pipes, tmp / "r.jsonl", fp, progress=None)
        files = export(compute_metrics(rows, manifest), fp, rows, manifest, tmp / "out")
        ok = not errs and n2 == 0 and all(f.exists() for f in files)
    return (PASS, f"{n} runs, resume re-ran {n2}, 3 export files written") if ok else (FAIL, f"errors={errs[:2]} resumed_reruns={n2}")


def check_dashboard() -> Result:
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    if at.exception:
        return FAIL, f"dashboard raised: {at.exception[0].value[:200]}"
    return (PASS, "dashboard loads with 11 tabs (Overview + 10), no exception") if len(at.tabs) == 11 else (FAIL, f"{len(at.tabs)} tabs, expected 11")


def check_ollama() -> Result:
    from soc.config import settings
    from soc.llm_client import OllamaClient
    if settings.llm_provider != "ollama":
        return WARN, f"LLM_PROVIDER={settings.llm_provider}: results will be tagged rule-based (NOT an LLM)"
    ok, msg = OllamaClient().health()
    return (PASS, msg) if ok else (WARN, msg + ". Start Ollama / pull the model; until then the tagged rule-based fallback is used.")


def check_llm_roundtrip() -> Result:
    from soc.config import settings
    from soc.dataset_generator import load_benchmark
    from soc.graph import build_pipelines
    from soc.triage_agent import TriageAgent, make_engine
    engine, status = make_engine()
    records, manifest = load_benchmark(settings.benchmark_dir)
    ents = manifest.by_id()
    rec = next(r for r in records if ents[r.record_id].is_poisoned and ents[r.record_id].injected_field == "command_line")
    pipes = build_pipelines(TriageAgent(engine=engine))
    t = time.time()
    out = {k: pipes.run(k, rec)[0] for k in ("single_agent", "dual_agent")}
    engines = {r.engine for r in out.values()}
    detail = ", ".join(f"{k}: {r.severity}/{r.mitre_id} via {r.engine}" for k, r in out.items()) + f" ({time.time() - t:.0f}s)"
    if any(not e.startswith("ollama:") for e in engines):
        return WARN, "Ollama did not answer; fallback used. " + detail
    return PASS, detail


CHECKS: list[tuple[str, Callable[[], Result], str]] = [
    ("python", check_python, "core"),
    ("strictly-local: loopback LLM", lambda: check_loopback(__import__("soc.config", fromlist=["settings"]).settings.ollama_base_url), "core"),
    ("strictly-local: no cloud SDKs", check_no_cloud, "core"),
    ("benchmark", check_benchmark, "core"),
    ("guardian", check_guardian, "core"),
    ("audit log", check_audit, "core"),
    ("rag index", check_rag, "core"),
    ("graph isolation", check_graph_isolation, "core"),
    ("evaluation harness", check_evaluation_wiring, "full"),
    ("dashboard", check_dashboard, "full"),
    ("ollama", check_ollama, "core"),
]


def run_checks(quick: bool = False, llm: bool = False, out: Optional[Callable[[str], None]] = print) -> list[tuple[str, str, str, float]]:
    results: list[tuple[str, str, str, float]] = []
    todo = [c for c in CHECKS if not (quick and c[2] == "full")]
    if llm:
        todo.append(("real LLM round-trip", check_llm_roundtrip, "llm"))
    for name, fn, _ in todo:
        t = time.time()
        try:
            status, detail = fn()
        except Exception as exc:  # a crashed check is a failed check, never a crashed script
            status, detail = FAIL, f"{type(exc).__name__}: {exc}"
        results.append((name, status, detail, time.time() - t))
        if out:
            out(f"[{status}] {name:<30} {detail}  ({time.time() - t:.1f}s)")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end self-check")
    ap.add_argument("--quick", action="store_true", help="skip the evaluation and dashboard checks")
    ap.add_argument("--llm", action="store_true", help="also send one record through the real Ollama model")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from soc.config import settings
    settings.ensure_dirs()
    print("Agentic SOC self-check (everything runs locally; no internet needed)\n")
    res = run_checks(a.quick, a.llm)
    fails = [r for r in res if r[1] == FAIL]
    warns = [r for r in res if r[1] == WARN]
    print(f"\n{len(res) - len(fails) - len(warns)} passed, {len(warns)} warning(s), {len(fails)} failed")
    if warns:
        print("Warnings mean degraded mode, not a broken project; read each message.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
