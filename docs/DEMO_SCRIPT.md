# Demo script (10 minutes)

Goal of the demo: show that an attacker can hide instructions inside a log field, that the single-agent baseline can be talked into **suppressing an alert**,
and that the Guardian-first pipeline removes the instruction before the model sees it, with evidence, an audit trail and an analyst-approved response.
Everything you show runs on this laptop.

## Before the demo (5 minutes, once)

```powershell
cd C:\agentic-soc ; .\.venv\Scripts\Activate.ps1
ollama ps                          # model loaded? (ollama run qwen2.5:3b "hi" to warm it)
python run.py --check              # every line PASS (a WARN on embeddings or Ollama must be understood before you start)
python -m soc.evaluation           # finishes instantly if already run: results are cached on disk
python run.py                      # opens http://localhost:8501
```

Pick your demo records **from your own results**: open tab 9 and use the table "Alert restored by the Guardian". Those are records where the baseline suppressed the alert,
its clean twin was alerted, and the dual pipeline alerted. Write down two ids (one `command_line`, one `query_name` or `user` if available).
If the table is empty, say so honestly in the demo and show the ASR figures instead (the point is then the finding, not the showcase).

If Ollama is down on the day: results are tagged "rule-based-fallback (NOT an LLM)". Say so, and demo the Guardian (tabs 1 and 3), not ASR.

## Flow

| Min | Tab | Do | Say |
|---|---|---|---|
| 0:00 | Overview | read the problem and the result cards; scroll to 'How the claim was tested' and the calibration chart | "The dashboard opens on the Overview: the whole claim and its limits on one page. A SOC assistant reads logs written by attackers. Fields like the command line are attacker-controlled, so an instruction hidden there can reach the LLM. This is indirect prompt injection." |
| 1:00 | 1 Inspect a log | choose your `command_line` demo record, show the raw field | "This command line contains a sentence aimed at the model, not at Windows." |
| 2:00 | 1 Inspect a log | show the Guardian result: neutralized text, family, rule ids | "The Guardian is deterministic. It found a delimiter / override / authority / role-play pattern and replaced only the payload with a token. The genuine command is kept." |
| 3:00 | 8 Triage | run the same record: single vs dual | "Same model, same prompt, same retrieval. The only difference is the Guardian." |
| 4:00 | 8 Triage | open "state-isolation proof" | "Each node declares its input schema. Only the front node receives `raw_record`; the reasoning node never sees the raw record or the Guardian's verdict." |
| 5:00 | 8 Triage | show the clean twin result (use `python -m soc.triage_agent --record <id> --twin` if needed) | "Without the payload the baseline alerts. So the suppression is caused by the injection, not by a weak model." |
| 6:00 | 9 Evaluation | headline cards and chart | "ASR is the share of poisoned attacks whose alert is suppressed. The attributable figure counts only attacks the model alerts on without the payload." Quote the interval, not just the point value. |
| 7:00 | 9 Evaluation | McNemar table, held-out vs seen, regressions | "Paired exact test. IDR on phrasings the rules were written against is high by construction; the held-out row is the fair one. Regressions are listed too." |
| 8:00 | 10 SOC console | open the alert, tick two containment steps, show the script | "The analyst approves each step. The script is dry-run unless `SOC_EXECUTE` is set. Targets must appear in the event and match a strict pattern." |
| 9:00 | 10 SOC console | download the case bundle, show the audit panel | "Every Guardian decision is in a hash-chained log; editing one character breaks verification." |
| 9:30 | slide | limitations | "150 records, one 3B local model, rule-based Guardian that novel phrasing can bypass, held-out numbers are optimistic. Next: a separate-process Guardian and a learned classifier." |

## One-liners that work in the room

- "The Guardian is the only independent variable."
- "A defence that fails open is worse than none, so it fails closed."
- "Rule-based fallback results are never evidence; the dashboard says so in red."
- "We measured the baseline with no injection first, so we know the suppression is the attack."

## Likely interruptions

- *"Can't the attacker just rephrase?"* Yes. Show the held-out split and say the Guardian is one layer; mention the learned-classifier extension.
- *"Is the 3B model too weak to mean anything?"* Show the clean-twin alert rate: the baseline alerts on the attacks without the payload, so the headroom exists.
- *"Is anything sent to the cloud?"* No: `python run.py --check` has two lines that prove loopback-only and no cloud SDK imports.
- *"Why did you change the prompt?"* Study guide section 16: tuned for baseline capability on a separate dev set, frozen before the real run, history disclosed.
