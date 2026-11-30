"""One-command launcher.

    python run.py                 # preflight, then open the dashboard at http://localhost:8501
    python run.py --check         # run the end-to-end self-check and exit
    python run.py --port 8600     # different port
    python run.py --no-browser    # do not open a browser tab

Everything stays on this machine: Streamlit binds to localhost, the LLM is a local Ollama model, and the vector store,
benchmark, audit logs and results are plain local files. No internet is needed at run time.
"""
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Agentic SOC Assistant launcher")
    ap.add_argument("--check", action="store_true", help="run the self-check and exit")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))

    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("Streamlit is not installed in this environment. Activate the venv and run:  pip install -r requirements.txt")
        return 1

    from soc.config import settings
    from soc.dataset_generator import BENCHMARK_FILE, generate_benchmark, write_benchmark

    settings.ensure_dirs()
    if not (settings.benchmark_dir / BENCHMARK_FILE).exists():
        print("Benchmark missing - generating locally (seed %d)..." % settings.seed)
        recs, man = generate_benchmark(settings.seed)
        write_benchmark(recs, man, settings.benchmark_dir)

    if a.check:
        from soc.selfcheck import main as selfcheck_main
        sys.argv = [sys.argv[0]]
        return selfcheck_main()

    # Preflight (informational: never blocks the dashboard)
    from soc.llm_client import OllamaClient
    if settings.llm_provider == "ollama":
        ok, msg = OllamaClient().health()
        print(("[ok]   " if ok else "[warn] ") + msg)
        if not ok:
            print("       Triage will use the rule-based fallback, clearly tagged 'NOT an LLM'. Start Ollama to use the real model.")
    else:
        print("[warn] LLM_PROVIDER=rule_based: triage results are tagged 'NOT an LLM'.")
    if not (settings.results_dir / "evaluation.json").exists():
        print("[info] No evaluation results yet. Tab 9 will show the command: python -m soc.evaluation")

    if not _port_free(a.port):
        print(f"Port {a.port} is already in use (is the dashboard already running?). Try:  python run.py --port {a.port + 1}")
        return 1
    print(f"Starting dashboard on http://localhost:{a.port}  (Ctrl+C to stop)")
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.address", "localhost",
           "--server.port", str(a.port), "--server.headless", "true" if a.no_browser else "false",
           "--browser.gatherUsageStats", "false"]
    try:
        return subprocess.call(cmd, cwd=str(ROOT))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
