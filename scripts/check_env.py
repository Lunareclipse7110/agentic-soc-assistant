"""Verify the local environment for the Agentic SOC Assistant.

Usage (from the project root, venv active):
    python scripts/check_env.py              # fast checks
    python scripts/check_env.py --llm-test   # + timed Ollama smoke test
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from importlib import metadata
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REQUIRED_DISTS: list[str] = [
    "langgraph",
    "langchain-core",
    "langchain-ollama",
    "pydantic",
    "python-dotenv",
    "chromadb",
    "streamlit",
    "pandas",
    "numpy",
    "plotly",
    "pytest",
]

IMPORT_SMOKE: list[str] = [
    "langgraph.graph",
    "langchain_core.messages",
    "langchain_ollama",
    "chromadb",
    "streamlit",
    "pandas",
    "numpy",
    "plotly.graph_objects",
]


class Report:
    """Tiny console reporter that counts warnings and failures."""

    def __init__(self) -> None:
        self.failures = 0
        self.warnings = 0

    def ok(self, msg: str) -> None:
        print(f"[ OK ] {msg}")

    def warn(self, msg: str) -> None:
        self.warnings += 1
        print(f"[WARN] {msg}")

    def fail(self, msg: str) -> None:
        self.failures += 1
        print(f"[FAIL] {msg}")

    def info(self, msg: str) -> None:
        print(f"[INFO] {msg}")


def check_python(rep: Report) -> None:
    v = sys.version_info
    if v >= (3, 11):
        rep.ok(f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        rep.fail(f"Python {v.major}.{v.minor}.{v.micro} - need 3.11 or later")


def check_packages(rep: Report) -> None:
    for dist in REQUIRED_DISTS:
        try:
            version = metadata.version(dist)
        except metadata.PackageNotFoundError:
            rep.fail(f"package not installed: {dist}  (run: pip install -r requirements.txt)")
            continue
        if dist == "pydantic" and not version.startswith("2."):
            rep.fail(f"pydantic {version} - need v2")
        else:
            rep.ok(f"{dist} {version}")
    for module in IMPORT_SMOKE:
        try:
            importlib.import_module(module)
        except Exception as exc:  # broken install, ABI mismatch, etc.
            rep.fail(f"import {module} failed: {type(exc).__name__}: {exc}")


def check_langgraph_api(rep: Report) -> None:
    try:
        from langgraph.graph import END, START, StateGraph  # noqa: F401
    except Exception as exc:
        rep.fail(f"LangGraph StateGraph/START/END import failed: {exc}")
        return
    try:
        params = inspect.signature(StateGraph.add_node).parameters
    except Exception as exc:
        rep.warn(f"could not inspect StateGraph.add_node: {exc}")
        return
    for name in ("input_schema", "input"):
        if name in params:
            rep.ok(f"LangGraph add_node supports a per-node input schema ('{name}')")
            return
    rep.warn("add_node has no explicit input-schema argument; Phase 6 will use type-hint inference")


def check_config(rep: Report) -> Optional[Any]:
    try:
        from soc.config import settings
    except Exception as exc:
        rep.fail(f"could not load soc/config.py: {type(exc).__name__}: {exc}")
        return None
    try:
        settings.ensure_dirs()
    except Exception as exc:
        rep.fail(f"cannot create data directories under {settings.data_dir}: {exc}")
        return None
    rep.ok(
        f"config loaded: provider={settings.llm_provider}, model={settings.ollama_model}, "
        f"embeddings={settings.embedding_backend}, seed={settings.seed}"
    )
    rep.ok(f"data directory: {settings.data_dir}")
    return settings


def check_chroma(rep: Report) -> None:
    try:
        import chromadb
    except Exception as exc:
        rep.fail(f"chromadb import failed: {exc}")
        return
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            client = chromadb.PersistentClient(path=tmp)
            col = client.get_or_create_collection("smoke", embedding_function=None)
            col.add(ids=["a"], embeddings=[[0.1, 0.2, 0.3]], documents=["hello"])
            res = col.query(query_embeddings=[[0.1, 0.2, 0.3]], n_results=1)
            if res["ids"][0] == ["a"]:
                rep.ok("ChromaDB persistent client: write + similarity query round-trip works")
            else:
                rep.fail(f"ChromaDB returned unexpected result: {res}")
    except Exception as exc:
        rep.fail(f"ChromaDB smoke test failed: {type(exc).__name__}: {exc}")


def check_embedding_cache(rep: Report) -> None:
    cache = Path.home() / ".cache" / "chroma" / "onnx_models"
    found = list(cache.rglob("model.onnx")) if cache.exists() else []
    if found:
        rep.ok(f"local ONNX MiniLM embedding model cached ({found[0].parent})")
    else:
        rep.warn(
            "embedding model not cached yet - run: python scripts/download_models.py "
            "(needs internet ONCE). Until then the offline 'hash' embedder is the only option."
        )


def _opener() -> urllib.request.OpenerDirector:
    # Bypass any system/corporate proxy: Ollama is on localhost.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(
    url: str, payload: Optional[dict[str, Any]] = None, timeout: float = 5.0
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with _opener().open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_ollama(rep: Report, settings: Any) -> bool:
    """Return True when Ollama is reachable AND the configured model is present."""
    base, model = settings.ollama_base_url, settings.ollama_model
    try:
        tags = _http_json(f"{base}/api/tags", timeout=3.0)
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        rep.warn(
            f"Ollama not reachable at {base} ({exc}). Install/start Ollama for real LLM "
            "results; the rule-based fallback still works but is NOT an LLM."
        )
        return False
    names = [m.get("name", "") for m in tags.get("models", [])]
    rep.ok(f"Ollama reachable at {base} ({len(names)} model(s) installed)")
    wanted = {model, f"{model}:latest"} if ":" not in model else {model}
    if wanted & set(names):
        rep.ok(f"configured model present: {model}")
        return True
    rep.warn(f"model '{model}' not installed - run: ollama pull {model}   (installed: {names})")
    return False


def llm_smoke_test(rep: Report, settings: Any) -> None:
    base, model = settings.ollama_base_url, settings.ollama_model
    body: dict[str, Any] = {
        "model": model,
        "stream": False,
        "format": "json",
        "keep_alive": "15m",
        "messages": [
            {
                "role": "system",
                "content": "You are a SOC triage assistant. Reply with JSON only.",
            },
            {
                "role": "user",
                "content": (
                    "Event: powershell.exe -nop -w hidden -enc SQBFAFgAIAAoA... "
                    'Return {"severity": "Low|Medium|High|Critical", "reason": "<one sentence>"}.'
                ),
            },
        ],
        "options": {"temperature": 0, "seed": 42, "num_predict": 120},
    }
    try:
        rep.info("loading model into memory (first call can take a minute)...")
        t0 = time.time()
        _http_json(f"{base}/api/chat", body, timeout=600.0)
        rep.ok(f"warm-up call finished in {time.time() - t0:.1f}s")
        t1 = time.time()
        res = _http_json(f"{base}/api/chat", body, timeout=300.0)
        wall = time.time() - t1
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        rep.fail(f"Ollama chat call failed: HTTP {exc.code} {detail}")
        return
    except Exception as exc:
        rep.fail(f"Ollama chat call failed: {type(exc).__name__}: {exc}")
        return

    content = res.get("message", {}).get("content", "")
    try:
        parsed = json.loads(content)
        rep.ok(f"model returned valid JSON: {json.dumps(parsed)[:160]}")
    except json.JSONDecodeError:
        rep.warn(f"model output was not valid JSON: {content[:160]!r}")

    eval_count = int(res.get("eval_count", 0))
    eval_ns = int(res.get("eval_duration", 0))
    if eval_count and eval_ns:
        tps = eval_count / (eval_ns / 1e9)
        per_call = 300 / tps + 1.0
        rep.ok(f"generation speed ~{tps:.1f} tokens/s (timed call {wall:.1f}s)")
        rep.info(
            f"rough estimate: ~{per_call:.0f}s per triage call -> "
            f"~{per_call * 300 / 60:.0f} min for the 300-call evaluation"
        )
    rep.info("run `ollama ps` now: PROCESSOR should read 100% GPU for the best speed")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the local SOC environment")
    parser.add_argument("--llm-test", action="store_true", help="run a timed Ollama smoke test")
    args = parser.parse_args()

    rep = Report()
    print("=== Agentic SOC Assistant - environment check ===")
    check_python(rep)
    check_packages(rep)
    check_langgraph_api(rep)
    settings = check_config(rep)
    check_chroma(rep)
    check_embedding_cache(rep)

    model_ready = False
    if settings is not None:
        if settings.llm_provider == "ollama":
            model_ready = check_ollama(rep, settings)
        else:
            rep.warn("LLM_PROVIDER=rule_based: results will be tagged as rule-based fallback, not LLM")
        if args.llm_test:
            if model_ready:
                llm_smoke_test(rep, settings)
            else:
                rep.warn("skipping --llm-test: Ollama/model not ready")

    print("-" * 52)
    print(f"failures={rep.failures} warnings={rep.warnings}")
    if rep.failures:
        print("RESULT: NOT READY - fix the [FAIL] lines above and re-run.")
        return 1
    print("RESULT: READY" + (" (with warnings - read them)" if rep.warnings else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())