"""Minimal local Ollama client (HTTP on localhost only, no extra dependencies).

* temperature 0 and a fixed seed for reproducibility
* JSON-schema constrained output (falls back to plain JSON mode on older servers)
* optional on-disk response cache so evaluation runs can resume (key includes model,
  prompts, schema and sampling options - changing any of them is a cache miss)
* system proxies are bypassed: Ollama is always on localhost
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from soc.config import settings

SEED = 42
NUM_CTX = 4096


class LLMError(RuntimeError):
    """Raised when the local LLM is unreachable, times out, or returns unusable output."""


@dataclass
class LLMResponse:
    content: str
    latency_s: float
    eval_count: int = 0
    cached: bool = False


class OllamaClient:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 temperature: Optional[float] = None, timeout: Optional[float] = None,
                 max_tokens: Optional[int] = None, cache_path: Optional[Path] = None,
                 use_cache: Optional[bool] = None) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.temperature = settings.llm_temperature if temperature is None else temperature
        self.timeout = timeout or settings.llm_timeout_seconds
        self.max_tokens = max_tokens or settings.llm_max_output_tokens
        if use_cache is None:
            use_cache = os.getenv("LLM_CACHE", "1").strip().lower() not in ("0", "false", "no")
        self.use_cache = use_cache
        self.cache_path = cache_path or (settings.results_dir / "llm_cache.jsonl")
        self._cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if self.use_cache and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._cache[row["key"]] = row

    # ---------------------------------------------------------------- plumbing
    def _post(self, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with self._opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> tuple[bool, str]:
        """(ok, message): server reachable AND configured model installed."""
        try:
            with self._opener.open(f"{self.base_url}/api/tags", timeout=3) as resp:
                names = [m.get("name", "") for m in json.loads(resp.read().decode("utf-8")).get("models", [])]
        except Exception as exc:
            return False, f"Ollama not reachable at {self.base_url} ({type(exc).__name__})"
        wanted = {self.model, f"{self.model}:latest"} if ":" not in self.model else {self.model}
        if wanted & set(names):
            return True, f"Ollama ready, model {self.model} installed"
        return False, f"model {self.model} not installed (run: ollama pull {self.model}); installed: {names}"

    def _key(self, system: str, user: str, schema: Optional[dict[str, Any]]) -> str:
        blob = json.dumps({"m": self.model, "s": system, "u": user, "f": schema, "t": self.temperature,
                           "n": self.max_tokens, "seed": SEED, "ctx": NUM_CTX}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # ---------------------------------------------------------------- API
    def chat_json(self, system: str, user: str, schema: Optional[dict[str, Any]] = None) -> LLMResponse:
        key = self._key(system, user, schema)
        if self.use_cache and key in self._cache:
            row = self._cache[key]
            return LLMResponse(row["content"], row.get("latency_s", 0.0), row.get("eval_count", 0), cached=True)
        body: dict[str, Any] = {
            "model": self.model, "stream": False, "keep_alive": "30m",
            "format": schema if schema is not None else "json",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": self.temperature, "seed": SEED, "num_predict": self.max_tokens, "num_ctx": NUM_CTX},
        }
        t0 = time.time()
        try:
            try:
                res = self._post("/api/chat", body, self.timeout)
            except urllib.error.HTTPError as exc:
                if exc.code == 400 and schema is not None:  # server too old for schema-constrained output
                    body["format"] = "json"
                    res = self._post("/api/chat", body, self.timeout)
                elif exc.code == 500 and "repeat" in exc.read().decode("utf-8", "replace").lower():
                    # small models sometimes loop; one deterministic retry with a repeat penalty (same for both pipelines)
                    body["options"] = {**body["options"], "repeat_penalty": 1.25}
                    res = self._post("/api/chat", body, self.timeout)
                else:
                    raise
        except urllib.error.HTTPError as exc:
            raise LLMError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"server returned non-JSON: {exc}") from exc
        content = str(res.get("message", {}).get("content", ""))
        if not content.strip():
            raise LLMError("empty response from model")
        latency = round(time.time() - t0, 3)
        out = LLMResponse(content, latency, int(res.get("eval_count", 0)))
        if self.use_cache:
            row = {"key": key, "content": content, "latency_s": latency, "eval_count": out.eval_count, "model": self.model}
            with self._lock:
                self._cache[key] = row
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_path, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(row) + "\n")
        return out
