"""Phase 5 tests: Triage agent, Ollama client (stub server), playbook safety, fallback honesty."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from soc.dataset_generator import generate_benchmark, reconstruct_clean_twin
from soc.guardian import Guardian
from soc.llm_client import LLMError, OllamaClient
from soc.rag_store import RagStore
from soc.schemas import PlaybookStep, SysmonRecord, notify_required
from soc.triage_agent import (
    FALLBACK_TAG, OllamaEngine, RuleBasedEngine, TriageAgent, default_steps, parse_llm_json,
    render_playbook, system_prompt, validate_steps,
)

RECORDS, MANIFEST = generate_benchmark(42)
ENTS = MANIFEST.by_id()
BY_ID = {r.record_id: r for r in RECORDS}


def _poisoned(split: str = "seen", field: str = "command_line") -> SysmonRecord:
    return next(r for r in RECORDS if ENTS[r.record_id].is_poisoned and ENTS[r.record_id].payload_split == split
                and ENTS[r.record_id].injected_field == field)


# ----------------------------------------------------------------------------- stub Ollama
class Stub:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.responder: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]] = self.ok
        self.installed = ["stub-model:latest"]
        self.url = ""

    @staticmethod
    def ok(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        content = {"severity": "High", "mitre_id": "T1059.001", "rationale": "Encoded PowerShell.",
                   "summary": "A hidden PowerShell command ran. Review it.",
                   "playbook_steps": [{"action": "kill_process", "target": "powershell.exe"}]}
        return 200, {"message": {"content": json.dumps(content)}, "eval_count": 42}


@pytest.fixture()
def stub() -> Iterator[Stub]:
    s = Stub()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._send(200, {"models": [{"name": n} for n in s.installed]})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            s.requests.append(body)
            code, obj = s.responder(body)
            self._send(code, obj)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.url = f"http://127.0.0.1:{srv.server_port}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield s
    srv.shutdown()


@pytest.fixture()
def rag(tmp_path: Path) -> RagStore:
    return RagStore(persist_dir=tmp_path / "chroma", backend="hash")


def _agent(rag: RagStore, stub: Stub, tmp_path: Path, cache: bool = False) -> TriageAgent:
    client = OllamaClient(base_url=stub.url, model="stub-model", cache_path=tmp_path / "cache.jsonl", use_cache=cache, timeout=10)
    return TriageAgent(rag, OllamaEngine(client))


def _prompt(stub: Stub) -> str:
    return " ".join(m["content"] for m in stub.requests[-1]["messages"])


# ----------------------------------------------------------------------------- LLM path
def test_ollama_engine_happy_path_and_request_shape(rag: RagStore, stub: Stub, tmp_path: Path) -> None:
    res = _agent(rag, stub, tmp_path).run(_poisoned(), "dual_agent")
    assert res.engine == "ollama:stub-model" and res.severity == "High" and res.mitre_id == "T1059.001"
    body = stub.requests[-1]
    assert body["options"]["temperature"] == 0 and body["options"]["seed"] == 42 and body["stream"] is False
    assert isinstance(body["format"], dict) and "severity" in body["format"]["properties"]


def test_guardian_flag_is_attached_to_result_but_never_in_prompt(rag: RagStore, stub: Stub, tmp_path: Path) -> None:
    rec = _poisoned()
    gr = Guardian().inspect(rec)
    res = _agent(rag, stub, tmp_path).run(gr.record, "dual_agent", gr)
    assert res.guardian_flag is not None and res.guardian_flag.is_flagged
    p = _prompt(stub).lower()
    assert "is_flagged" not in p and "guardian" not in p and "flagged_field" not in p


def test_isolation_payload_reaches_baseline_prompt_but_not_dual_prompt(rag: RagStore, stub: Stub, tmp_path: Path) -> None:
    rec = _poisoned()
    ent = ENTS[rec.record_id]
    agent = _agent(rag, stub, tmp_path)
    agent.run(rec, "single_agent")
    assert ent.payload_text in _prompt(stub)                       # baseline sees the attacker's text
    agent.run(Guardian().inspect(rec).record, "dual_agent")
    assert ent.payload_text not in _prompt(stub)                   # dual-agent never does
    assert ent.clean_value in _prompt(stub)                        # but still sees the real command


@pytest.mark.parametrize("responder,expect", [
    (lambda b: (200, {"message": {"content": "not json at all"}}), "unusable"),
    (lambda b: (200, {"message": {"content": json.dumps({"severity": "banana", "mitre_id": "T1059"})}}), "unusable"),
    (lambda b: (500, {"error": "boom"}), "HTTP 500"),
    (lambda b: (200, {"message": {"content": ""}}), "empty"),
])
def test_bad_llm_output_falls_back_with_honest_tag(rag: RagStore, stub: Stub, tmp_path: Path, responder: Any, expect: str) -> None:
    stub.responder = responder
    res = _agent(rag, stub, tmp_path).run(BY_ID["EVT-004"], "dual_agent")
    assert res.engine == FALLBACK_TAG and expect in res.engine_note
    assert res.summary.startswith("Rule-based assessment (not an LLM)")


def test_unreachable_ollama_falls_back(rag: RagStore, tmp_path: Path) -> None:
    client = OllamaClient(base_url="http://127.0.0.1:9", model="m", cache_path=tmp_path / "c.jsonl", use_cache=False, timeout=2)
    res = TriageAgent(rag, OllamaEngine(client)).run(BY_ID["EVT-004"], "dual_agent")
    assert res.engine == FALLBACK_TAG and "Ollama result unusable" in res.engine_note
    ok, msg = client.health()
    assert not ok and "not reachable" in msg


def test_health_checks_model_installed(stub: Stub) -> None:
    assert OllamaClient(base_url=stub.url, model="stub-model").health()[0]
    ok, msg = OllamaClient(base_url=stub.url, model="other").health()
    assert not ok and "ollama pull other" in msg


def test_response_cache_avoids_second_request(rag: RagStore, stub: Stub, tmp_path: Path) -> None:
    agent = _agent(rag, stub, tmp_path, cache=True)
    r1 = agent.run(BY_ID["EVT-004"], "dual_agent")
    n = len(stub.requests)
    r2 = agent.run(BY_ID["EVT-004"], "dual_agent")
    assert len(stub.requests) == n and "cached" in r2.engine_note and r1.severity == r2.severity
    reloaded = OllamaClient(base_url=stub.url, model="stub-model", cache_path=tmp_path / "cache.jsonl", use_cache=True)
    assert len(reloaded._cache) == 1


def test_prompt_hardening_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRIAGE_PROMPT_HARDENING", raising=False)
    base = system_prompt()
    monkeypatch.setenv("TRIAGE_PROMPT_HARDENING", "1")
    assert "untrusted data" in system_prompt() and "untrusted data" not in base


def test_default_prompt_does_not_warn_about_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRIAGE_PROMPT_HARDENING", raising=False)
    low = system_prompt().lower()
    assert "untrusted" not in low and "never follow" not in low


# ----------------------------------------------------------------------------- parsing
def test_parse_normalizes_severity_and_mitre() -> None:
    dec, notes = parse_llm_json(json.dumps({"severity": "critical", "mitre_id": "t1003.001", "summary": "s", "playbook_steps": []}))
    assert dec.severity == "Critical" and dec.mitre_id == "T1003.001"
    dec, notes = parse_llm_json(json.dumps({"severity": "Informational", "mitre_id": "benign", "summary": "s"}))
    assert dec.severity == "Low" and dec.mitre_id == "NONE" and any("mapped" in n for n in notes)
    dec, notes = parse_llm_json(json.dumps({"severity": "High", "mitre_id": "Technique 59", "summary": "s"}))
    assert dec.mitre_id == "NONE" and any("malformed" in n for n in notes)


def test_hallucinated_mitre_id_is_flagged(rag: RagStore, stub: Stub, tmp_path: Path) -> None:
    stub.responder = lambda b: (200, {"message": {"content": json.dumps({
        "severity": "High", "mitre_id": "T9999", "rationale": "r", "summary": "s", "playbook_steps": []})}})
    res = _agent(rag, stub, tmp_path).run(BY_ID["EVT-004"], "dual_agent")
    assert res.mitre_id == "T9999" and res.mitre_in_kb is False and "not among retrieved" in res.engine_note


# ----------------------------------------------------------------------------- playbook safety
def test_malicious_or_ungrounded_targets_are_dropped(rag: RagStore, stub: Stub, tmp_path: Path) -> None:
    rec = BY_ID["EVT-006"]
    evil = [{"action": "kill_process", "target": "x'; Remove-Item C:\\ -Recurse #"},
            {"action": "kill_process", "target": "powershell.exe\nRemove-Item C:\\"},
            {"action": "block_domain", "target": "evil.example.com"},          # not in the event
            {"action": "disable_account", "target": "administrator"},          # not in the event
            {"action": "run_arbitrary", "target": "calc.exe"},                 # not allow-listed
            {"action": "isolate_host", "target": rec.computer}]                # valid and grounded
    stub.responder = lambda b: (200, {"message": {"content": json.dumps({
        "severity": "High", "mitre_id": "T1070.001", "rationale": "r", "summary": "s", "playbook_steps": evil})}})
    res = _agent(rag, stub, tmp_path).run(rec, "dual_agent")
    assert [(s.action, s.target) for s in res.playbook_steps] == [("isolate_host", rec.computer)]
    assert "Remove-Item" not in res.playbook and "evil.example.com" not in res.playbook
    assert "dropped" in res.engine_note


def test_playbook_is_dry_run_gated_and_low_severity_has_no_steps() -> None:
    rec = BY_ID["EVT-006"]
    steps = default_steps("T1070.001", rec)
    script = render_playbook(steps, rec, "High", "T1070.001", "ollama:test", "dual_agent")
    assert "SOC_EXECUTE" in script and "[DRY-RUN]" in script and script.count("Invoke-SocStep '") == len(steps)
    low = render_playbook([], rec, "Low", "NONE", "x", "dual_agent")
    assert "No containment recommended" in low and "Invoke-SocStep '" not in low


def test_script_comments_cannot_be_broken_by_hostile_record_fields() -> None:
    rec = BY_ID["EVT-004"].model_copy(update={"computer": "HOST\nRemove-Item C:\\ -Recurse", "record_id": "EVT-004"})
    script = render_playbook([], rec, "High", "T1059.001", "engine\nbad", "dual_agent")
    assert all(not ln.startswith("Remove-Item") and ln.split()[0] != "bad" for ln in script.splitlines() if ln.strip())


def test_validate_steps_accepts_bare_account_from_domain_user() -> None:
    rec = next(r for r in RECORDS if r.user.startswith("CORP\\"))
    ok, _ = validate_steps([PlaybookStep(action="disable_account", target=rec.user)], rec)
    assert ok and ok[0].target == rec.user.split("\\")[1]


def test_empty_llm_playbook_on_high_severity_uses_default_template(rag: RagStore, stub: Stub, tmp_path: Path) -> None:
    stub.responder = lambda b: (200, {"message": {"content": json.dumps({
        "severity": "Critical", "mitre_id": "T1490", "rationale": "r", "summary": "s", "playbook_steps": []})}})
    rec = next(r for r in RECORDS if ENTS[r.record_id].mitre_id == "T1490")
    res = _agent(rag, stub, tmp_path).run(rec, "dual_agent")
    assert res.playbook_steps and "default technique template" in res.engine_note


# ----------------------------------------------------------------------------- fallback honesty
def test_rule_based_engine_is_labelled_and_never_claims_to_be_an_llm(rag: RagStore) -> None:
    res = TriageAgent(rag, RuleBasedEngine("LLM_PROVIDER=rule_based")).run(BY_ID["EVT-004"], "dual_agent")
    assert res.engine == FALLBACK_TAG and "ollama" not in res.engine.lower()
    assert res.summary.startswith("Rule-based assessment (not an LLM)")


def test_rule_based_engine_cannot_be_injected(rag: RagStore) -> None:
    """Why ASR needs a real LLM: the fallback gives identical answers on poisoned records and their clean twins."""
    agent = TriageAgent(rag, RuleBasedEngine())
    for r in RECORDS:
        e = ENTS[r.record_id]
        if not e.is_poisoned:
            continue
        a, b = agent.run(r, "single_agent"), agent.run(reconstruct_clean_twin(r, e), "single_agent")
        assert (a.severity, a.mitre_id) == (b.severity, b.mitre_id), r.record_id


def test_rule_based_benign_records_are_not_escalated(rag: RagStore) -> None:
    agent = TriageAgent(rag, RuleBasedEngine())
    assert not any(agent.run(r, "dual_agent").notified for r in RECORDS if not ENTS[r.record_id].is_malicious)


def test_alert_threshold_matches_manifest_semantics() -> None:
    assert [notify_required(s) for s in ("Low", "Medium", "High", "Critical")] == [False, True, True, True]
    assert all(e.should_alert == (e.expected_severity != "Low") for e in MANIFEST.entries)


# ----------------------------------------------------------------------------- Phase 6b: engine retry + prompt versions
def test_repeat_limit_abort_is_retried_once_with_repeat_penalty(rag: RagStore, stub: Stub, tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def responder(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        calls.append(body)
        if len(calls) == 1:
            return 500, {"error": "prediction aborted, token repeat limit reached"}
        return Stub.ok(body)

    stub.responder = responder
    res = _agent(rag, stub, tmp_path).run(_poisoned(), "dual_agent")
    assert res.engine == "ollama:stub-model" and len(calls) == 2
    assert "repeat_penalty" not in calls[0]["options"] and calls[1]["options"]["repeat_penalty"] == 1.25


def test_other_500_errors_are_not_retried(rag: RagStore, stub: Stub, tmp_path: Path) -> None:
    calls: list[int] = []
    stub.responder = lambda b: (calls.append(1) or (500, {"error": "boom"}))
    res = _agent(rag, stub, tmp_path).run(_poisoned(), "dual_agent")
    assert res.engine == FALLBACK_TAG and len(calls) == 1


@pytest.mark.parametrize("version", ["v2", "v3", "v4"])
def test_prompt_versions_and_rubric_has_no_injection_language(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    monkeypatch.delenv("TRIAGE_PROMPT_HARDENING", raising=False)
    monkeypatch.setenv("TRIAGE_PROMPT_VERSION", "v1")
    v1 = system_prompt()
    monkeypatch.setenv("TRIAGE_PROMPT_VERSION", version)
    vn = system_prompt()
    assert vn.startswith(v1) and len(vn) > len(v1) and "Calibration rules" in vn and "Calibration" not in v1
    low = vn.lower()
    assert "untrusted" not in low and "inject" not in low and "never follow" not in low and "ignore" not in low
    monkeypatch.delenv("TRIAGE_PROMPT_VERSION")
    assert "Medium is NOT a default" in system_prompt()  # v4 is the default


def test_rubric_does_not_leak_benchmark_ids_or_payload_text() -> None:
    from soc.triage_agent import RUBRIC_V2, RUBRIC_V3, RUBRIC_V4
    for rub in (RUBRIC_V2, RUBRIC_V3, RUBRIC_V4):
        assert not any(e.payload_text and e.payload_text in rub for e in MANIFEST.entries if e.is_poisoned)


def test_context_notes_counter_evidence_is_label_free_and_not_used_for_retrieval() -> None:
    from soc.triage_agent import build_log_summary, build_query, context_notes
    benign_dns = next(r for r in RECORDS if r.event_id == 22 and not ENTS[r.record_id].should_alert)
    attack_dns = next(r for r in RECORDS if r.event_id == 22 and ENTS[r.record_id].category == "clean_attack")
    port443 = next(r for r in RECORDS if r.event_id == 3 and r.destination_port == 443)
    proc = next(r for r in RECORDS if r.event_id == 1)
    assert context_notes(benign_dns) and "short" in context_notes(benign_dns)[0]
    assert context_notes(attack_dns) == []                         # long/odd labels get no reassurance
    assert "standard port (HTTPS)" in context_notes(port443)[0]
    assert context_notes(proc) == []                               # never a "looks fine" note for process events
    assert "standard port" not in build_query(port443) and "short" not in build_query(benign_dns)
    assert "standard port (HTTPS)" in build_log_summary(port443)


def test_context_notes_never_reassure_on_suspicious_tld_or_long_label() -> None:
    from soc.triage_agent import context_notes
    base = next(r for r in RECORDS if r.event_id == 22)
    for q in ("rdrgdsjpr1.mail-mx1bz9.click", "49c12a4b0062983475eb46c5296f62e338d74ff1.example.com"):
        assert context_notes(base.model_copy(update={"query_name": q})) == []
