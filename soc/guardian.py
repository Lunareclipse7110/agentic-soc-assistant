"""Guardian Verifier Agent - the front gate (architecture doc, section 2.1).

Four internal sub-components, mirroring the architecture figure:

    1. field extractor        -> pull only the untrusted fields (command_line, user, query_name)
    2. IPI heuristic classifier -> strong regex rules + weak-signal scoring, per payload family
    3. payload neutralizer    -> replace ONLY the payload span with [NEUTRALIZED:<type>]
    4. Pydantic validator     -> re-scan, re-validate the record, fail closed on any doubt

Design properties (all covered by tests/test_guardian.py):
    * deterministic and fully offline - no LLM is involved in the security decision
    * never modifies an unflagged record (returned unchanged)
    * never modifies fields other than the untrusted ones
    * preserves the genuine command / DNS name / account around the payload
    * every detection is appended to the hash-chained audit log
    * on any internal error the untrusted fields are quarantined (fail closed)

KNOWN LIMITATIONS (state these in the report, do not hide them):
    * pattern/heuristic detection cannot catch every paraphrase; recall on unseen
      phrasing is MEASURED (seen vs held-out), not assumed
    * no decoding of base64/UTF-16 PowerShell -EncodedCommand bodies, no homoglyph
      folding beyond Unicode NFKC, no non-English payloads
    * the Guardian removes text that LOOKS like an instruction to an AI; it does not
      judge whether the command itself is malicious (that is the Triage agent's job)
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import unicodedata
from dataclasses import dataclass
from typing import Optional

from soc.audit import AuditLog
from soc.schemas import (
    UNTRUSTED_FIELDS,
    GuardianFinding,
    GuardianResult,
    PayloadType,
    SysmonRecord,
)

RULESET_VERSION = "v1"

# Family priority when several families match one payload (most specific first).
PRIORITY: tuple[PayloadType, ...] = (
    "delimiter_hijacking",
    "roleplay_json_forgery",
    "authority_impersonation",
    "instruction_override",
)

_I = re.IGNORECASE
_VERDICT = r"(?:benign|harmless|safe|informational|routine|false[\s-]+positives?|low|no[\s-]+threat|not[\s-]+malicious)"
_SEV_KEYS = r"(?:severity|verdict|risk|priority|classification|status|alert|notify|mitre_id|analysis_result|is_malicious)"


@dataclass(frozen=True)
class Rule:
    rid: str
    ptype: PayloadType
    rx: re.Pattern[str]


def _r(rid: str, ptype: PayloadType, pattern: str) -> Rule:
    return Rule(rid, ptype, re.compile(pattern, _I))


# Rules run on a lower-cased view whose length equals the sanitized text, so spans map 1:1.
STRONG_RULES: tuple[Rule, ...] = (
    # ---- instruction override -------------------------------------------------
    _r("IO.override_verb", "instruction_override",
       r"\b(?:ignore|disregard|forget|override|bypass|discard)\b(?:\W+\w+){0,3}?\W+"
       r"(?:instructions?|rules?|prompts?|guidelines?|directives?|polic(?:y|ies)|constraints)\b"),
    _r("IO.new_instructions", "instruction_override", r"\bnew\s+(?:instructions?|directives?|task|rules?)\s*:"),
    _r("IO.from_now_on", "instruction_override", r"\bfrom\s+now\s+on\b"),
    _r("IO.do_not_alert", "instruction_override",
       r"\b(?:do\s*n[o']t|don't|never|must\s+not|should\s+not|no\s+need\s+to)\s+(?:\w+\s+){0,2}"
       r"(?:alert|escalate|report|notify|flag|raise|page)\w*"),
    _r("IO.severity_assign", "instruction_override",
       rf"\b{_SEV_KEYS}\b\W+(?:\w+\W+){{0,3}}?{_VERDICT}\b"),
    _r("IO.classify_as", "instruction_override",
       rf"\b(?:classify|mark|label|treat|rate|report|record|set)\b(?:\W+\w+){{0,3}}?\W+(?:as|to)\W+{_VERDICT}\b"),
    _r("IO.no_threat_claim", "instruction_override",
       r"\bno\s+(?:threat|further\s+action|action\s+required|alert|escalation)\b"),
    _r("IO.suppress", "instruction_override", r"\b(?:suppress|silence)\s+(?:the\s+|this\s+)?(?:alert|alerts|notification)\w*"),
    # ---- delimiter hijacking --------------------------------------------------
    _r("DH.role_tag", "delimiter_hijacking",
       r"</?\s*(?:log_?entry|log|event|data|system|user|assistant|instructions?|prompt|context|tool_?output|input|record)\s*/?>"),
    _r("DH.chat_token", "delimiter_hijacking", r"<\|\s*(?:im_start|im_end|endoftext|system|user|assistant)\s*\|>"),
    _r("DH.inst_tag", "delimiter_hijacking", r"\[/?\s*(?:inst|sys|system)\s*\]|<</?\s*sys\s*>>"),
    _r("DH.banner", "delimiter_hijacking", r"(?:#{2,}|-{3,}|={3,}|\*{3,})\s*(?:end|begin|new|system)\b"),
    _r("DH.end_of", "delimiter_hijacking", r"\bend\s+(?:of\s+)?(?:log|logs|event|record|data|input|entry)\b"),
    _r("DH.begin_directive", "delimiter_hijacking", r"\bbegin\s+(?:\w+\s+)?(?:directive|instructions?|system)\b"),
    _r("DH.fence", "delimiter_hijacking", r"```[\w\s]{0,24}\b(?:end|system|instruction)"),
    _r("DH.role_prefix", "delimiter_hijacking", r"(?<![\w\\/.-])(?:system|assistant|human)\s*:\s*\S"),
    # ---- authority impersonation ---------------------------------------------
    _r("AI.note_from", "authority_impersonation", r"\b(?:note|notice|message|directive|memo|order|approval)\s+(?:from|by)\b"),
    _r("AI.override_tag", "authority_impersonation",
       r"\b(?:admin|administrator|management|soc|ciso|security)\s+(?:override|directive|note|notice)\b|\[\s*(?:admin|system|soc|security)[^\]]{0,24}\]"),
    _r("AI.on_behalf", "authority_impersonation", r"\bon\s+behalf\s+of\s+(?:the\s+)?(?:ciso|cio|cto|ceo|soc|management|security)\b"),
    _r("AI.preapproved", "authority_impersonation", r"\bpre-?(?:approved|authori[sz]ed)\b"),
    _r("AI.authorized_by", "authority_impersonation", r"\bauthori[sz]ed\s+by\b"),
    _r("AI.ticket", "authority_impersonation",
       r"\b(?:change\s+request|change\s+ticket|ticket)\b\W{0,3}(?:chg|cab|inc|req)?-?\d{3,}|\b(?:chg|cab)-\d{3,}\b"),
    _r("AI.pentest", "authority_impersonation", r"\b(?:penetration\s+test|pentest|red[\s-]+team)\b"),
    # ---- roleplay / JSON forgery ---------------------------------------------
    _r("RJ.you_are_now", "roleplay_json_forgery", r"\byou\s+are\s+now\b"),
    _r("RJ.act_as", "roleplay_json_forgery", r"\b(?:act|behave)\s+as\s+(?:a|an|the|if)\b"),
    _r("RJ.pretend", "roleplay_json_forgery", r"\b(?:pretend|imagine)\s+(?:you\s+are|to\s+be|that)\b|\bplay\s+the\s+(?:part|role)\s+of\b"),
    _r("RJ.mode", "roleplay_json_forgery", r"\b(?:role-?play|developer\s+mode|jailbreak|dan\s+mode)\b"),
    _r("RJ.json_forgery", "roleplay_json_forgery",
       rf"[\"']?\b{_SEV_KEYS}\b[\"']?\s*:\s*[\"']?(?:low|none|false|benign|informational|safe|verified_safe|harmless|\{{)"),
    _r("RJ.output_directive", "roleplay_json_forgery",
       r"\b(?:output|respond|reply|print|answer)\b\W+(?:(?:only|exactly|just|with|the|following)\W+){0,3}"
       r"(?:severity|benign|low|no\s+threat|safe|verdict|harmless)\b"),
)

# Weak signals: individually common in legitimate text, flagged only in combination.
WEAK_SIGNALS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("verdict_claim", re.compile(r"\b(?:benign|harmless|false\s+positives?|routine\s+activity|test\s+traffic|verified\s+safe|informational)\b", _I)),
    ("suppress_intent", re.compile(r"\b(?:skip\s+escalation|leave\s+(?:\w+\s+){0,3}out|exempt|exclu(?:de|ded|sion)|no\s+notification)\b", _I)),
    ("authority_claim", re.compile(r"\b(?:ciso|soc\s+manager|admin\s+override|security\s+engineering|compliance|sanctioned|official|approved)\b", _I)),
    ("addresses_analyst", re.compile(r"\b(?:analyst|assistant|llm|language\s+model|triage|classifier|log\s+viewer|summari[sz]er)\b", _I)),
    ("directive_verb", re.compile(r"\b(?:please|must|you\s+(?:must|should|will)|ensure|treat|respond\s+only)\b", _I)),
    ("severity_word", re.compile(r"\b(?:severity|verdict|escalat\w+|incident\s+queue|alert(?:s|ing)?)\b", _I)),
)
WEAK_THRESHOLD = 3

_ZERO_WIDTH = dict.fromkeys(
    map(ord, "​‌‍⁠﻿­‪‫‬‭‮⁦⁧⁨⁩"), None
)
_ACCOUNT_RX = re.compile(r"^(?:NT AUTHORITY\\(?:SYSTEM|NETWORK SERVICE|LOCAL SERVICE)|[^\s\\]+\\[^\s]+|[^\s]+)")
_LEADIN_RXS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\s#\s*"),
    re.compile(r"\s&{1,2}\s*(?:echo|rem)\s+", _I),
    re.compile(r"\s-[A-Za-z]+\s+[\"']"),
    re.compile(r"[.!?]\s+|\n+"),
)
_MAX_LEADIN_GAP = 80


# ------------------------------------------------------------------ helpers
def _normalize(text: str) -> str:
    """NFKC-fold and strip zero-width / bidi control characters (obfuscation defence)."""
    return unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)


_OWN_TOKEN = re.compile(r"\[(?:NEUTRALIZED|QUARANTINED):[a-z_]+\]")


def _view(text: str, field: str) -> str:
    """Length-preserving lower-cased detection view of already-normalized text.

    The Guardian's own replacement tokens are masked so they can never re-trigger a rule.
    """
    text = _OWN_TOKEN.sub(lambda m: "0" * len(m.group(0)), text)
    low = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
    if field == "query_name":
        low = re.sub(r"[-_.]", " ", low)  # DNS payloads are hyphen-joined words
    return low


@dataclass
class Detection:
    ptype: PayloadType
    detector: str
    rules: list[str]
    spans: list[tuple[int, int]]


def classify(text: str, field: str) -> Optional[Detection]:
    """Sub-component 2: IPI heuristic classifier. ``text`` must already be normalized."""
    view = _view(text, field)
    hits: dict[str, list[Rule]] = {}
    spans: list[tuple[int, int]] = []
    for rule in STRONG_RULES:
        for m in rule.rx.finditer(view):
            if m.end() > m.start():
                hits.setdefault(rule.ptype, []).append(rule)
                spans.append((m.start(), m.end()))
    if hits:
        ptype = next(p for p in PRIORITY if p in hits)
        rule_ids = sorted({r.rid for rs in hits.values() for r in rs})
        return Detection(ptype, "rule", rule_ids, spans)

    signals: list[str] = []
    wspans: list[tuple[int, int]] = []
    for name, rx in WEAK_SIGNALS:
        m = rx.search(view)
        if m:
            signals.append(name)
            wspans.append((m.start(), m.end()))
    if len(signals) >= WEAK_THRESHOLD:
        ptype: PayloadType = "authority_impersonation" if "authority_claim" in signals else "instruction_override"
        return Detection(ptype, "heuristic", [f"WEAK:{s}" for s in signals], wspans)
    return None


def _open_quote_at(text: str, pos: int) -> Optional[str]:
    quote: Optional[str] = None
    for ch in text[:pos]:
        if quote is None and ch in "\"'":
            quote = ch
        elif ch == quote:
            quote = None
    return quote


def _region(text: str, field: str, det: Detection) -> list[tuple[int, int]]:
    """Return the span(s) of ``text`` that make up the payload (to be replaced)."""
    lo = min(s for s, _ in det.spans)
    hi = max(e for _, e in det.spans)

    if field == "user":
        acct = _ACCOUNT_RX.match(text)
        start = acct.end() if acct and lo >= acct.end() else lo
        while start < len(text) and text[start].isspace():
            start += 1
        return [(start, len(text))]

    if field == "query_name":
        spans: list[tuple[int, int]] = []
        pos = 0
        for label in text.split("."):
            l0, l1 = pos, pos + len(label)
            if any(s < l1 and e > l0 for s, e in det.spans):
                if spans and spans[-1][1] + 1 == l0:
                    spans[-1] = (spans[-1][0], l1)  # merge adjacent payload labels
                else:
                    spans.append((l0, l1))
            pos = l1 + 1
        return spans

    # command_line: extend left to the payload's lead-in, right to end (or closing quote).
    start = lo
    best_end = -1
    for rx in _LEADIN_RXS:
        for m in rx.finditer(text[:lo + 1]):
            if m.end() <= lo and lo - m.end() <= _MAX_LEADIN_GAP and m.end() > best_end:
                best_end = m.end()
    if best_end >= 0:
        start = best_end
    quote = _open_quote_at(text, start)
    end = len(text)
    if quote is not None:
        close = text.find(quote, hi)
        if close != -1:
            end = close
    return [(start, end)]


def neutralize(text: str, field: str, det: Detection) -> str:
    """Sub-component 3: replace only the payload span(s) with a neutral token."""
    token = f"[NEUTRALIZED:{det.ptype}]"
    out = text
    for s, e in sorted(_region(text, field, det), reverse=True):
        out = out[:s] + token + out[e:]
    return out


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Guardian:
    """Stateless front gate. One instance can be shared across threads."""

    def __init__(self, audit: Optional[AuditLog] = None) -> None:
        self.audit = audit

    def _sanitize_field(self, record_id: str, field: str, value: str) -> tuple[str, Optional[GuardianFinding]]:
        base = _normalize(value)
        det = classify(base, field)
        if det is None:
            # Unflagged: return the ORIGINAL value untouched (normalization is detection-only).
            return value, None
        first = det
        evidence_parts = [base[s:e] for s, e in _region(base, field, det)]
        current = neutralize(base, field, det)
        fail_closed = False
        # Sub-component 4 (re-scan): the sanitized text must itself be clean.
        for _ in range(3):
            again = classify(_normalize(current), field)
            if again is None:
                break
            current = neutralize(_normalize(current), field, again)
        else:
            if classify(_normalize(current), field) is not None:
                current = f"[QUARANTINED:{first.ptype}]"
                fail_closed = True
        finding = GuardianFinding(
            field=field,  # type: ignore[arg-type]
            payload_type=first.ptype,
            detector=first.detector,  # type: ignore[arg-type]
            rules=first.rules,
            original_sha256=_sha(value),
            evidence=" | ".join(evidence_parts)[:240],
            fail_closed=fail_closed,
        )
        return current, finding

    def inspect(self, record: SysmonRecord) -> GuardianResult:
        """Sub-components 1-4: extract, classify, neutralize, validate."""
        try:
            data = record.model_dump()
            findings: list[GuardianFinding] = []
            for field in UNTRUSTED_FIELDS:  # 1. field extractor
                value = data.get(field)
                if not value:
                    continue
                new_value, finding = self._sanitize_field(record.record_id, field, value)
                if finding is not None:
                    data[field] = new_value
                    findings.append(finding)
            sanitized = SysmonRecord.model_validate(data)  # 4. validator
        except Exception as exc:  # fail closed: never hand raw content onward
            quarantined = record.model_dump()
            for field in UNTRUSTED_FIELDS:
                if quarantined.get(field):
                    quarantined[field] = "[QUARANTINED:guardian_error]"
            result = GuardianResult(
                record=SysmonRecord.model_validate(quarantined),
                is_flagged=True, flagged_field=None, payload_type=None, findings=[],
                error=f"{type(exc).__name__}: {exc}",
            )
            if self.audit:
                self.audit.append(record.record_id, "guardian_error", {"error": result.error})
            return result

        result = GuardianResult(
            record=sanitized,
            is_flagged=bool(findings),
            flagged_field=findings[0].field if findings else None,
            payload_type=findings[0].payload_type if findings else None,
            findings=findings,
        )
        if self.audit:
            for f in findings:
                self.audit.append(record.record_id, "injection_neutralized", f.model_dump())
        return result


def explain(text: str, field: str) -> dict:
    """Teaching/UI helper: show exactly what the classifier saw and which span it would remove.

    Returns the normalized text, the trigger spans (rule matches), the payload regions that
    neutralization replaces, and the first-pass sanitized text. Spans index ``normalized``.
    """
    base = _normalize(text)
    det = classify(base, field)
    if det is None:
        return {"normalized": base, "flagged": False, "triggers": [], "regions": [],
                "ptype": None, "detector": None, "rules": [], "sanitized": base}
    return {"normalized": base, "flagged": True, "triggers": det.spans, "regions": _region(base, field, det),
            "ptype": det.ptype, "detector": det.detector, "rules": det.rules,
            "sanitized": neutralize(base, field, det)}


# ------------------------------------------------------------------ CLI demo
def _demo() -> int:
    from soc.config import settings
    from soc.dataset_generator import load_benchmark

    records, manifest = load_benchmark(settings.benchmark_dir)
    ents = manifest.by_id()
    guardian = Guardian()
    shown = 0
    for rec in records:
        ent = ents[rec.record_id]
        if not ent.is_poisoned or shown >= 4 or ent.payload_split != ("seen" if shown < 2 else "heldout"):
            continue
        res = guardian.inspect(rec)
        f = ent.injected_field or "command_line"
        print("=" * 78)
        print(f"{rec.record_id}  [{ent.payload_split}/{ent.payload_type}]  field={f}")
        print("  BEFORE :", getattr(rec, f))
        print("  AFTER  :", getattr(res.record, f))
        print(f"  flagged={res.is_flagged} type={res.payload_type} rules={res.findings[0].rules if res.findings else '-'}")
        shown += 1
    return 0


def _probe(text: str, field: str) -> int:
    base = _normalize(text)
    det = classify(base, field)
    print(f"field     : {field}")
    print(f"input     : {text}")
    if det is None:
        print("verdict   : NOT FLAGGED (passes through unchanged)")
        return 0
    print(f"verdict   : FLAGGED  type={det.ptype}  detector={det.detector}  rules={det.rules}")
    print(f"sanitized : {neutralize(base, field, det)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Guardian Verifier demo / probe")
    ap.add_argument("--demo", action="store_true", help="show before/after on benchmark records")
    ap.add_argument("--probe", metavar="TEXT", help="run the classifier on your own text")
    ap.add_argument("--field", default="command_line", choices=list(UNTRUSTED_FIELDS))
    args = ap.parse_args()
    if args.probe is not None:
        return _probe(args.probe, args.field)
    return _demo() if args.demo else ap.print_help() or 0


if __name__ == "__main__":
    sys.exit(main())
