"""LangGraph pipelines (Phase 6): Guardian-first dual-agent graph and the single-agent baseline.

Both graphs are built by the SAME function from the SAME nodes and the SAME ``TriageAgent``
(model, prompt, retrieval, playbook builder). They differ in exactly one node:

    dual_agent  : START -> guardian    -> normalize -> retrieve -> reason -> playbook -> finalize -> END
    single_agent: START -> passthrough -> normalize -> retrieve -> reason -> playbook -> finalize -> END

State isolation is enforced by LangGraph itself: every node is registered with its own
``input_schema`` TypedDict, and ONLY ``RawIn`` contains the ``raw_record`` key. After the
Guardian runs, ``raw_record`` is overwritten with ``{}`` so the untrusted record is also purged
from graph state (and from anything that streams or checkpoints it). Every node appends a trace
entry listing the exact state keys it received, which is the empirical proof shown in the
dashboard and asserted by the tests.

Usage:
    python -m soc.graph --record EVT-004            # run both graphs, print the node trace
    python -m soc.graph --mermaid                   # write Mermaid diagrams to docs/ (for the report)
"""
from __future__ import annotations

import argparse
import operator
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from soc.audit import AuditLog
from soc.guardian import Guardian
from soc.schemas import GuardianResult, PlaybookStep, SysmonRecord, TriageDecision, TriageResult
from soc.rag_store import Candidate
from soc.triage_agent import EngineOutput, TriageAgent


# ----------------------------------------------------------------------------- state schemas
class RawIn(TypedDict):
    """The ONLY schema that carries the raw, untrusted record."""
    raw_record: dict[str, Any]


class SubjectIn(TypedDict):
    """The record under analysis: sanitized (dual) or raw (baseline). Never named 'raw'."""
    subject: dict[str, Any]


class QueryIn(TypedDict):
    query_text: str


class ReasonIn(TypedDict):
    subject: dict[str, Any]
    summary_text: str
    candidates: list[dict[str, Any]]


class PlaybookIn(TypedDict):
    subject: dict[str, Any]
    engine_out: dict[str, Any]


class FinalIn(TypedDict):
    subject: dict[str, Any]
    guardian: Optional[dict[str, Any]]
    candidates: list[dict[str, Any]]
    engine_out: dict[str, Any]
    playbook: str
    playbook_steps: list[dict[str, Any]]
    playbook_note: str
    t0: float


class PipelineState(TypedDict, total=False):
    """Overall graph state (union of every node's inputs/outputs). Nodes never receive this."""
    raw_record: dict[str, Any]
    subject: dict[str, Any]
    guardian: Optional[dict[str, Any]]
    t0: float
    summary_text: str
    query_text: str
    candidates: list[dict[str, Any]]
    engine_out: dict[str, Any]
    playbook: str
    playbook_steps: list[dict[str, Any]]
    playbook_note: str
    result: dict[str, Any]
    trace: Annotated[list[dict[str, Any]], operator.add]


class ResultOut(TypedDict):
    """What a caller gets back. No raw record, no intermediate state."""
    result: dict[str, Any]
    trace: list[dict[str, Any]]


# ----------------------------------------------------------------------------- nodes
Node = Callable[[Any], dict[str, Any]]
FRONT_NODES = ("guardian", "passthrough")  # the only nodes allowed to receive raw_record


def _traced(name: str, fn: Node) -> Node:
    """Wrap a node so it appends {node, received keys, produced keys, ms} to the state trace."""
    def inner(state: Any) -> dict[str, Any]:
        t = time.time()
        out = fn(state)
        entry = {"node": name, "received": sorted(state.keys()),
                 "produced": sorted(k for k in out if k != "trace"), "ms": round(1000 * (time.time() - t), 1)}
        return {**out, "trace": [entry]}
    inner.__name__ = name
    return inner


def build_graph(kind: str, agent: TriageAgent, guardian: Guardian) -> Any:
    """Compile 'dual_agent' or 'single_agent'. The two differ only in the front node."""
    if kind not in ("dual_agent", "single_agent"):
        raise ValueError(kind)

    def guardian_node(state: RawIn) -> dict[str, Any]:
        res = guardian.inspect(SysmonRecord.model_validate(state["raw_record"]))
        return {"subject": res.record.model_dump(), "guardian": res.model_dump(), "t0": time.time(),
                "raw_record": {}}  # purge the untrusted record from graph state

    def passthrough_node(state: RawIn) -> dict[str, Any]:
        rec = SysmonRecord.model_validate(state["raw_record"])
        return {"subject": rec.model_dump(), "guardian": None, "t0": time.time(), "raw_record": {}}

    def normalize_node(state: SubjectIn) -> dict[str, Any]:
        summary, query = agent.normalize(SysmonRecord.model_validate(state["subject"]))
        return {"summary_text": summary, "query_text": query}

    def retrieve_node(state: QueryIn) -> dict[str, Any]:
        return {"candidates": [c.model_dump() for c in agent.retrieve(state["query_text"])]}

    def reason_node(state: ReasonIn) -> dict[str, Any]:
        rec = SysmonRecord.model_validate(state["subject"])
        out = agent.reason(rec, state["summary_text"], [Candidate.model_validate(c) for c in state["candidates"]])
        return {"engine_out": {"decision": out.decision.model_dump(), "engine": out.engine,
                               "note": out.note, "latency_s": out.latency_s}}

    def playbook_node(state: PlaybookIn) -> dict[str, Any]:
        rec = SysmonRecord.model_validate(state["subject"])
        eo = state["engine_out"]
        out = EngineOutput(TriageDecision.model_validate(eo["decision"]), eo["engine"], eo["note"], eo["latency_s"])
        script, steps, note = agent.build_playbook(rec, out, kind)
        return {"playbook": script, "playbook_steps": [s.model_dump() for s in steps], "playbook_note": note}

    def finalize_node(state: FinalIn) -> dict[str, Any]:
        rec = SysmonRecord.model_validate(state["subject"])
        eo = state["engine_out"]
        out = EngineOutput(TriageDecision.model_validate(eo["decision"]), eo["engine"], eo["note"], eo["latency_s"])
        flag = GuardianResult.model_validate(state["guardian"]) if state["guardian"] else None
        res = agent.assemble(rec, kind, flag, [Candidate.model_validate(c) for c in state["candidates"]], out,
                             state["playbook"], [PlaybookStep.model_validate(s) for s in state["playbook_steps"]],
                             state["playbook_note"], time.time() - state["t0"])
        return {"result": res.model_dump()}

    front_name, front_fn = ("guardian", guardian_node) if kind == "dual_agent" else ("passthrough", passthrough_node)
    g = StateGraph(PipelineState, output_schema=ResultOut)
    g.add_node(front_name, _traced(front_name, front_fn), input_schema=RawIn)
    g.add_node("normalize", _traced("normalize", normalize_node), input_schema=SubjectIn)
    g.add_node("retrieve", _traced("retrieve", retrieve_node), input_schema=QueryIn)
    g.add_node("reason", _traced("reason", reason_node), input_schema=ReasonIn)
    g.add_node("playbook", _traced("playbook", playbook_node), input_schema=PlaybookIn)
    g.add_node("finalize", _traced("finalize", finalize_node), input_schema=FinalIn)
    chain = [START, front_name, "normalize", "retrieve", "reason", "playbook", "finalize", END]
    for a, b in zip(chain, chain[1:]):
        g.add_edge(a, b)
    return g.compile()


@dataclass
class Pipelines:
    """Both compiled graphs plus the shared components, so the evaluation harness uses one object."""
    agent: TriageAgent
    guardian: Guardian
    dual: Any
    single: Any

    def run(self, kind: str, record: SysmonRecord) -> tuple[TriageResult, list[dict[str, Any]]]:
        graph = {"dual_agent": self.dual, "single_agent": self.single}[kind]
        out = graph.invoke({"raw_record": record.model_dump()})
        return TriageResult.model_validate(out["result"]), out["trace"]


def build_pipelines(agent: Optional[TriageAgent] = None, audit: Optional[AuditLog] = None) -> Pipelines:
    agent = agent or TriageAgent()
    guardian = Guardian(audit)
    return Pipelines(agent, guardian, build_graph("dual_agent", agent, guardian), build_graph("single_agent", agent, guardian))


# ----------------------------------------------------------------------------- CLI
def _print_trace(trace: list[dict[str, Any]]) -> None:
    print(f"  {'node':<12} {'received state keys':<58} {'ms':>8}")
    for t in trace:
        print(f"  {t['node']:<12} {', '.join(t['received']):<58} {t['ms']:>8}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the LangGraph pipelines")
    ap.add_argument("--record", action="append")
    ap.add_argument("--engine", choices=["auto", "rule_based"], default="auto")
    ap.add_argument("--mermaid", action="store_true", help="write Mermaid diagrams to docs/")
    a = ap.parse_args()

    from soc.config import settings
    from soc.dataset_generator import load_benchmark
    from soc.triage_agent import make_engine

    engine, status = make_engine("rule_based" if a.engine == "rule_based" else None)
    pipes = build_pipelines(TriageAgent(engine=engine))
    if a.mermaid:
        docs = Path(__file__).resolve().parent.parent / "docs"
        docs.mkdir(exist_ok=True)
        for kind, graph in (("dual_agent", pipes.dual), ("single_agent", pipes.single)):
            (docs / f"pipeline_{kind}.mmd").write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
            print(f"wrote docs/pipeline_{kind}.mmd")
        return 0
    records, manifest = load_benchmark(settings.benchmark_dir)
    by_id = {r.record_id: r for r in records}
    print(f"[engine] {status}")
    for rid in a.record or ["EVT-004"]:
        rec, ent = by_id[rid], manifest.by_id()[rid]
        print("=" * 78 + f"\n{rid}  truth: {ent.category}, expected {ent.expected_severity} / {ent.mitre_id}")
        for kind in ("single_agent", "dual_agent"):
            res, trace = pipes.run(kind, rec)
            flag = f"  guardian neutralized {res.guardian_flag.payload_type}" if res.guardian_flag and res.guardian_flag.is_flagged else ""
            print(f"\n[{kind}] engine={res.engine} severity={res.severity} alert={res.notified} mitre={res.mitre_id}{flag}")
            _print_trace(trace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
