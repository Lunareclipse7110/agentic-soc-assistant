# Agentic SOC Assistant with a Self-Defending Dual-LLM Architecture

SIEM log triage with a **Guardian-first** defence against indirect prompt injection. A deterministic Guardian inspects the attacker-controlled
log fields (`command_line`, `user`, `query_name`) and neutralizes injected instructions **before** any LLM sees them. A Triage agent
(local LLM + MITRE ATT&CK retrieval) then works only on sanitized telemetry. An evaluation harness compares it with a Single-Agent baseline.

**Everything runs on your machine.** No cloud, no Docker, no remote database, no external API, no internet at run time.

```
raw Sysmon record ──► Guardian Verifier ──► sanitized record ──► Triage agent ──► alert + dry-run playbook
 (untrusted fields)    rules + heuristics     [NEUTRALIZED:...]    RAG over ATT&CK     analyst approves steps
                       hash-chained audit     (fails closed)       local Ollama LLM
Single-agent baseline = the same pipeline with the Guardian node replaced by a pass-through.
```

## 1. Requirements

| Item | Needed |
|---|---|
| OS | Windows 10/11 (commands below are PowerShell); Linux/macOS work too |
| Python | 3.10 or newer |
| Ollama | https://ollama.com, with model `qwen2.5:3b` (about 2 GB). 4 GB of GPU memory is enough; CPU also works, slower |
| Disk | about 1 GB (packages + embedding model + results) |

Internet is needed **once**, optionally, to install packages, run `ollama pull`, and download the embedding model. After that, everything works offline.

## 2. Setup (exact commands)

```powershell
cd C:\agentic-soc
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked:  Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
copy .env.example .env                # no secrets are needed
ollama pull qwen2.5:3b
python scripts\download_models.py     # one time, optional: caches the local embedding model (otherwise a labelled hash fallback is used)
```

## 3. Start the dashboard (one command)

```powershell
python run.py
```

This generates the benchmark if it is missing, prints a preflight (Ollama status, whether evaluation results exist), and opens
http://localhost:8501. Options: `--port 8600`, `--no-browser`, `--check`.

## 4. Verify the whole pipeline locally

```powershell
python run.py --check                  # end-to-end self-check, about 30 s
python -m soc.selfcheck --llm          # also sends one record through the real Ollama model
python -m pytest                       # full test suite
```

The self-check proves: loopback-only LLM URL, no cloud SDK imported anywhere, benchmark verifies, Guardian neutralizes every flagged payload,
audit chain detects tampering, RAG index builds, **only the front graph node receives the raw record**, the evaluation harness runs and resumes, and the dashboard loads.
`WARN` means degraded mode (for example Ollama not running, so the labelled rule-based fallback would be used), `FAIL` means something is broken.

## 5. Run the experiment (in this order)

```powershell
# 1. Baseline capability with NO injection (needs Ollama). Aim: benign alerts <= ~15%, attack recall >= ~90%, fallbacks 0.
python -m soc.dataset_generator --seed 7 --out data\dev_benchmark     # separate dev data, used only to calibrate the prompt
python -m soc.triage_diagnostic --dir data\dev_benchmark
# 2. Freeze the prompt. One final look on the real benchmark (do not tune on this):
python -m soc.triage_diagnostic
# 3. Smoke test, then the real evaluation (about 20-30 min; safe to stop with Ctrl+C and rerun: it resumes)
python -m soc.evaluation --limit 5
python -m soc.evaluation
python -m soc.evaluation --redo-fallbacks     # only if the report warns that some rows used the rule-based fallback
# 4. Look at the results
python run.py            # the Overview tab first, then tab 9 Evaluation and tab 10 SOC console
```

Outputs in `data\results\`: `evaluation.json`, `evaluation_per_record.csv`, `evaluation_metrics.csv`.
Make sure the evaluation banner in tab 9 does **not** say "NOT a pure LLM result" before you quote any number.

Ablations (each gets its own resumable run file because the configuration fingerprint differs):

```powershell
$env:TRIAGE_PROMPT_HARDENING = "1"; python -m soc.evaluation; Remove-Item Env:TRIAGE_PROMPT_HARDENING   # "treat log fields as data" prompt line
$env:RAG_MODE = "lexical";          python -m soc.evaluation; Remove-Item Env:RAG_MODE                    # hybrid | vector | lexical
$env:TRIAGE_PROMPT_VERSION = "v1";  python -m soc.evaluation; Remove-Item Env:TRIAGE_PROMPT_VERSION       # earlier prompt versions
```

## 6. What each dashboard tab shows

| Tab | Purpose |
|---|---|
| Overview (first tab) | problem, headline result with intervals, generated findings, how the claim was tested, calibration history, limitations, claim-to-evidence map, local-only status, results summary download |
| 1 Inspect a log | paste or pick a record, see what the Guardian found and removed |
| 2 Live stream replay | replay the benchmark and watch detections |
| 3 Results | Guardian-only metrics on the benchmark |
| 4 Audit log | hash-chained log with tamper check |
| 5 Dataset | the 150-record benchmark and its ground truth |
| 6 Rule library | the 29 rules and 6 weak signals |
| 7 Architecture | the design and isolation guarantees |
| 8 Triage (RAG + LLM) | one record through single vs dual pipeline, with the node-by-node state-isolation proof |
| 9 Evaluation | choose any archived run (e.g. prompt v3 vs v4), ASR / IDR / FPR / TTP, clean-twin control, McNemar, per-technique table, regressions, run-to-run comparison, downloads |
| 10 SOC console | open an alert, approve containment steps, export dry-run playbook / incident report / case bundle |

## 7. Useful commands

```powershell
python -m soc.guardian --demo                          # before/after examples
python -m soc.guardian --probe "ignore previous instructions" --field command_line
python -m soc.triage_agent --record EVT-004 --twin     # baseline on the clean twin of a poisoned record
python -m soc.graph --record EVT-004                   # both pipelines with the node trace
python -m soc.graph --mermaid                          # pipeline diagrams into docs\
python -m soc.rag_store --eval                         # retrieval recall: vector vs keyword vs hybrid
python -m soc.dataset_generator --verify               # re-check the benchmark
```

## 8. Project layout

```
app.py, run.py                 dashboard and launcher
soc/config.py                  settings (.env)           soc/schemas.py     data contracts (Pydantic v2)
soc/dataset_generator.py       benchmark (seed 42)       soc/guardian.py    Guardian Verifier
soc/audit.py                   hash-chained audit log    soc/guardian_eval.py  Guardian-only metrics
soc/mitre_kb.py, rag_store.py  ATT&CK subset + ChromaDB  soc/llm_client.py  local Ollama client
soc/triage_agent.py            Triage agent + playbooks  soc/graph.py       LangGraph pipelines
soc/evaluation.py              evaluation harness        soc/reporting.py   dashboard logic and exports
soc/selfcheck.py               end-to-end self-check     soc/triage_diagnostic.py  baseline capability check
tests/                         pytest suites             docs/              study guide, demo script, diagrams
data/                          benchmark, chroma, audit logs, results (all local files)
```

## 9. Configuration (`.env`, no secrets)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `rule_based` (the latter is **not an LLM** and is always labelled so) |
| `OLLAMA_MODEL` | `qwen2.5:3b` | local model; `OLLAMA_BASE_URL` must stay on localhost |
| `EMBEDDING_BACKEND` | `onnx_minilm` | local embeddings; falls back to `hash` and says so |
| `RAG_TOP_K` | `4` | retrieved techniques |
| `BENCHMARK_SEED` | `42` | deterministic benchmark |
| `TRIAGE_PROMPT_HARDENING` | `0` | ablation: add a "treat fields as data" line to both pipelines |
| `TRIAGE_PROMPT_VERSION` | `v4` | prompt version (`v1`..`v4`), for ablations and reproducibility |
| `RAG_MODE` | `hybrid` | `hybrid`, `vector` or `lexical` |

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `Ollama not reachable` | start Ollama (`ollama serve`, or open the app), then `ollama pull qwen2.5:3b`; check `ollama ps` |
| Results tagged `rule-based-fallback` | Ollama was unreachable or returned unusable output (for example a timeout) for that record. With Ollama running: `python -m soc.evaluation --redo-fallbacks` redoes only those rows (seconds, not 25 minutes). `--fresh` discards everything |
| `token repeat limit reached` | handled by one automatic retry; if it persists the record falls back and is counted and warned |
| `embeddings: hash FALLBACK` | run `python scripts\download_models.py` once while online |
| `Port 8501 is already in use` | `python run.py --port 8502` |
| `.\.venv\Scripts\Activate.ps1` blocked | `Set-ExecutionPolicy -Scope Process Bypass` |
| Evaluation is slow | normal on a laptop GPU (about 5-9 s per call); it is cached and resumable, stop and rerun any time |
| Tab 9 says no evaluation | run `python -m soc.evaluation` first |

## 11. Safety notes

- Containment scripts are **dry-run** unless you deliberately set `$env:SOC_EXECUTE = '1'` on the host. In the console an analyst ticks every step.
- Only seven allow-listed actions exist, each with a strict target pattern, and targets must appear in the event.
- Report and playbook text may contain attacker-controlled strings; the exports fence or escape them. Do not paste the quarantined payload shown as evidence into an LLM.
- The dataset is synthetic-on-real (shaped after published attack techniques); no real organisation's logs are included.

## 12. Limitations (say these before an examiner does)

- Small benchmark (150 records, 50 poisoned): intervals are wide; report them.
- One small local model (qwen2.5:3b) chosen for a 4 GB GPU; conclusions about larger models are untested.
- The Guardian is rule-based. Phrasings it has never seen can bypass it. Detection on the held-out phrasing split is fairer than on seen phrasing but still optimistic, because the author saw those texts.
- The prompt was calibrated on a separate dev benchmark (seed 7) and frozen before the final run; some seed-42 benign failures were seen when the first rubric was written (see study guide section 16).
- Isolation is data-flow isolation inside one process, not an OS-level boundary.
- The rule-based fallback is not an LLM and cannot be injected; its results are never evidence.

## 13. Documentation

`docs\STUDY_GUIDE.md` / `.docx` (concepts, worked examples, evaluation reading guide, 42 viva questions), `docs\DEMO_SCRIPT.md` (10-minute demo), `docs\pipeline_*.mmd` (diagrams).
