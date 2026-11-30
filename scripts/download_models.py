"""One-time download of the local embedding model (needs internet ONCE).

Downloads ChromaDB's bundled ONNX build of all-MiniLM-L6-v2 (~80 MB, no torch)
into the user cache. After this succeeds the RAG store works fully offline.

Usage:  python scripts/download_models.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soc.config  # noqa: F401,E402  (sets ANONYMIZED_TELEMETRY=False before chromadb loads)


def main() -> int:
    try:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    except Exception as exc:
        print(f"[FAIL] chromadb is not importable: {type(exc).__name__}: {exc}")
        print("       Activate the venv and run: pip install -r requirements.txt")
        return 1

    print("Preparing local embedding model (ONNX all-MiniLM-L6-v2)...")
    started = time.time()
    try:
        embed = DefaultEmbeddingFunction()
        vectors = embed(["powershell encoded command download cradle"])
    except Exception as exc:
        print(f"[FAIL] could not download/load the model: {type(exc).__name__}: {exc}")
        print("       This step needs internet once. Connect, then re-run this script.")
        print("       Not possible tonight? Set EMBEDDING_BACKEND=hash in .env (offline, lower quality).")
        return 1

    dimension = len(vectors[0])
    cache = Path.home() / ".cache" / "chroma" / "onnx_models"
    print(f"[ OK ] embedding model ready: dimension={dimension}, took {time.time() - started:.1f}s")
    print(f"       cache location: {cache}")
    print("       From now on this model runs fully offline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())