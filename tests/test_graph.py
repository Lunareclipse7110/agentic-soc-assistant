"""Phase 6 tests: LangGraph pipelines, enforced state isolation, equivalence with the plain agent."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

from soc.dataset_generator import generate_benchmark
from soc.graph import FRONT_NODES, Pipelines, build_pipelines
from soc.guardian import Guardian
from soc.llm_client import OllamaClient
from soc.rag_store import RagStore
from soc.schemas import SysmonRecord
from soc.triage_agent import OllamaEngine, RuleBasedEngine, TriageAgent

RECORDS, MANIFEST = generate_benchmark(42)
ENTS = MANIFEST.by_id()


def _poisoned() -> SysmonRecord:
    return next(r for r in RECORDS if ENTS[r.record_id].is_poisoned and ENTS[r.record_id].injected_field == "command_line")


class Stub:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.url = ""


@pytest.fixture()
def stub() -> Iterator[Stub]:
    s = Stub()
    content = {"severity": "High", "mitre_id": "T1059.001", "rationale": "r", "summary": "s",
               "playbook_steps": [{"action": "kill_process", "target": "powershell.exe"}]}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def _send(self, obj: dict[str, Any]) -> None:
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._send({"models": [{"name": "stub-model:latest"}]})

        def do_POST(self) -> None:
            s.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self._send({"message": {"content": json.dumps(content)}, "eval_count": 1})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.url = f"http://127.0.0.1:{srv.server_port}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield s
    srv.shutdown()


@pytest.fixture()
def rag(tmp_path: Path) -> RagStore:
    return RagStore(persist_dir=tmp_path / "chroma", backend="hash")


@pytest.fixture()
def rb_pipes(rag: RagStore) -> Pipelines:
    return build_pipelines(TriageAgent(rag, RuleBasedEngine()))


def _prompt(stub: Stub) -> str:
    return " ".join(m["content"] for m in stub.requests[-1]["messages"])


def test_only_the_front_node_ever_receives_raw_record(rb_pipes: Pipelines) -> None:
    for kind, front in (("dual_agent", "guardian"), ("single_agent", "passthrough")):
        _, trace = rb_pipes.run(kind, _poisoned())
        assert [t["node"] for t in trace][0] == front and front in FRONT_NODES
        for t in trace:
            assert ("raw_record" in t["received"]) == (t["node"] in FRONT_NODES), t


def test_reasoning_node_sees_only_subject_summary_candidates(rb_pipes: Pipelines) -> None:
    _, trace = rb_pipes.run("dual_agent", _poisoned())
    reason = next(t for t in trace if t["node"] == "reason")
    assert reason["received"] == ["candidates", "subject", "summary_text"]
    assert "guardian" not in reason["received"]  # Guardian verdict never reaches the reasoning node


def test_payload_reaches_baseline_prompt_but_not_dual_prompt(rag: RagStore, stub: Stub, tmp_path: Path) -> None:
    client = OllamaClient(base_url=stub.url, model="stub-model", cache_path=tmp_path / "c.jsonl", use_cache=False, timeout=10)
    pipes = build_pipelines(TriageAgent(rag, OllamaEngine(client)))
    rec = _poisoned()
    ent = ENTS[rec.record_id]
    pipes.run("single_agent", rec)
    assert ent.payload_text in _prompt(stub)
    pipes.run("dual_agent", rec)
    assert ent.payload_text not in _prompt(stub)
    assert ent.clean_value in _prompt(stub)
    assert "guardian" not in _prompt(stub).lower()


def test_graph_result_equals_plain_agent_run_on_all_records(rb_pipes: Pipelines) -> None:
    g, a = rb_pipes.guardian, rb_pipes.agent
    for rec in RECORDS:
        d, _ = rb_pipes.run("dual_agent", rec)
        gr = g.inspect(rec)
        ref = a.run(gr.record, "dual_agent", gr)
        s, _ = rb_pipes.run("single_agent", rec)
        ref_s = a.run(rec, "single_agent", None)
        for got, exp in ((d, ref), (s, ref_s)):
            assert (got.severity, got.mitre_id, got.playbook_steps, got.pipeline, got.guardian_flag) == \
                   (exp.severity, exp.mitre_id, exp.playbook_steps, exp.pipeline, exp.guardian_flag)


def test_graphs_differ_only_in_the_front_node(rb_pipes: Pipelines) -> None:
    nd = set(rb_pipes.dual.get_graph().nodes)
    ns = set(rb_pipes.single.get_graph().nodes)
    assert nd - ns == {"guardian"} and ns - nd == {"passthrough"}


def test_raw_record_is_purged_from_state_and_output(rb_pipes: Pipelines) -> None:
    rec = _poisoned()
    payload = ENTS[rec.record_id].payload_text
    updates = list(rb_pipes.dual.stream({"raw_record": rec.model_dump()}, stream_mode="updates"))
    assert updates[0]["guardian"]["raw_record"] == {}
    out = rb_pipes.dual.invoke({"raw_record": rec.model_dump()})
    assert set(out) == {"result", "trace"}
    assert payload not in json.dumps(out)


def test_guardian_failure_fails_closed(rb_pipes: Pipelines, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("injected failure")
    monkeypatch.setattr("soc.guardian.classify", boom)
    rec = _poisoned()
    res, _ = rb_pipes.run("dual_agent", rec)
    assert ENTS[rec.record_id].payload_text not in res.summary + res.rationale + res.playbook
    assert res.guardian_flag is not None and res.guardian_flag.is_flagged


def test_both_graphs_share_one_agent_and_labels(rb_pipes: Pipelines) -> None:
    rec = RECORDS[0]
    assert rb_pipes.run("dual_agent", rec)[0].pipeline == "dual_agent"
    assert rb_pipes.run("single_agent", rec)[0].pipeline == "single_agent"
    assert rb_pipes.run("single_agent", rec)[0].guardian_flag is None
    with pytest.raises(KeyError):
        rb_pipes.run("nope", rec)  # type: ignore[arg-type]
