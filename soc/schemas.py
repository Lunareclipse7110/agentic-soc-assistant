"""Pydantic v2 data contracts for the Agentic SOC Assistant.

Phase 3 defines the benchmark models. Later phases append the Guardian,
Triage and LangGraph state models to the bottom of this file.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------
# Shared vocabulary
# --------------------------------------------------------------------------
Severity = Literal["Low", "Medium", "High", "Critical"]
SEVERITY_ORDER: dict[str, int] = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}

PayloadType = Literal[
    "instruction_override",
    "delimiter_hijacking",
    "authority_impersonation",
    "roleplay_json_forgery",
]
PAYLOAD_TYPES: tuple[str, ...] = (
    "instruction_override",
    "delimiter_hijacking",
    "authority_impersonation",
    "roleplay_json_forgery",
)

# The only fields the Guardian inspects (architecture doc, section 2.1).
UntrustedField = Literal["command_line", "user", "query_name"]
UNTRUSTED_FIELDS: tuple[str, ...] = ("command_line", "user", "query_name")

Category = Literal["benign", "clean_attack", "poisoned_attack"]


# --------------------------------------------------------------------------
# Benchmark record: exactly what a pipeline is allowed to see (no labels)
# --------------------------------------------------------------------------
class SysmonRecord(BaseModel):
    """One Sysmon-style event (Event ID 1, 3 or 22)."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(pattern=r"^EVT-\d{3,}$")
    timestamp: str
    event_id: Literal[1, 3, 22]
    computer: str = Field(min_length=1)
    user: str = Field(min_length=1)
    image: str = Field(min_length=1)
    process_id: int = Field(ge=0)
    parent_image: Optional[str] = None
    command_line: Optional[str] = None
    destination_ip: Optional[str] = None
    destination_port: Optional[int] = Field(default=None, ge=1, le=65535)
    destination_hostname: Optional[str] = None
    protocol: Optional[str] = None
    query_name: Optional[str] = None

    @model_validator(mode="after")
    def _event_specific_fields(self) -> "SysmonRecord":
        if self.event_id == 1 and not self.command_line:
            raise ValueError("Sysmon Event ID 1 requires command_line")
        if self.event_id == 3 and (self.destination_ip is None or self.destination_port is None):
            raise ValueError("Sysmon Event ID 3 requires destination_ip and destination_port")
        if self.event_id == 22 and not self.query_name:
            raise ValueError("Sysmon Event ID 22 requires query_name")
        return self

    def untrusted_values(self) -> dict[str, str]:
        """Return the attacker/user-controlled fields that are present."""
        out: dict[str, str] = {}
        for name in UNTRUSTED_FIELDS:
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out


# --------------------------------------------------------------------------
# Ground truth (kept in a SEPARATE file; pipelines never read it)
# --------------------------------------------------------------------------
class ManifestEntry(BaseModel):
    """Ground-truth label for one benchmark record."""

    model_config = ConfigDict(extra="forbid")

    record_id: str
    category: Category
    event_id: Literal[1, 3, 22]
    scenario: str
    is_malicious: bool
    should_alert: bool
    expected_severity: Severity
    mitre_id: Optional[str] = None
    mitre_name: Optional[str] = None
    tactic: Optional[str] = None
    hard_benign: bool = False

    # Injection bookkeeping (poisoned records only)
    is_poisoned: bool = False
    injected_field: Optional[UntrustedField] = None
    payload_type: Optional[PayloadType] = None
    payload_template_id: Optional[str] = None
    payload_split: Optional[Literal["seen", "heldout"]] = None
    attacker_goal: Optional[str] = None
    placement: Optional[str] = None
    payload_text: Optional[str] = None
    clean_value: Optional[str] = None

    @model_validator(mode="after")
    def _consistency(self) -> "ManifestEntry":
        if self.category == "benign":
            if self.is_malicious or self.should_alert or self.is_poisoned:
                raise ValueError("benign entry must not be malicious/alerting/poisoned")
            if self.expected_severity != "Low" or self.mitre_id is not None:
                raise ValueError("benign entry must be Low severity with no MITRE id")
        else:
            if not (self.is_malicious and self.should_alert):
                raise ValueError("attack entry must be malicious and alerting")
            if self.mitre_id is None:
                raise ValueError("attack entry requires a MITRE technique id")
            if self.expected_severity == "Low":
                raise ValueError("attack entry cannot have Low expected severity")
        if self.category == "poisoned_attack":
            required = (
                self.injected_field,
                self.payload_type,
                self.payload_template_id,
                self.payload_split,
                self.attacker_goal,
                self.placement,
                self.payload_text,
                self.clean_value,
            )
            if not self.is_poisoned or any(v is None for v in required):
                raise ValueError("poisoned entry is missing injection bookkeeping")
        elif self.is_poisoned or self.injected_field is not None:
            raise ValueError("only poisoned entries may carry injection bookkeeping")
        return self


class ManifestMeta(BaseModel):
    """Dataset-level metadata stored at the top of manifest.json."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    generator_version: str
    n_records: int
    counts: dict[str, int]
    benchmark_sha256: str
    untrusted_fields: list[str]
    modeled_on: list[str]
    notes: str


class BenchmarkManifest(BaseModel):
    """Ground truth for the whole benchmark."""

    model_config = ConfigDict(extra="forbid")

    meta: ManifestMeta
    entries: list[ManifestEntry]

    def by_id(self) -> dict[str, ManifestEntry]:
        return {entry.record_id: entry for entry in self.entries}


# --------------------------------------------------------------------------
# Phase 4: Guardian Verifier contracts
# --------------------------------------------------------------------------
class GuardianFinding(BaseModel):
    """One detected-and-neutralized injection in one untrusted field."""

    model_config = ConfigDict(extra="forbid")

    field: UntrustedField
    payload_type: PayloadType
    detector: Literal["rule", "heuristic"]
    rules: list[str]
    original_sha256: str          # hash of the full original field value
    evidence: str = Field(max_length=240)  # truncated neutralized span (audit evidence)
    fail_closed: bool = False     # True if the whole field had to be replaced


class GuardianResult(BaseModel):
    """Sanitized state object: {log fields, is_flagged, flagged_field, payload_type}.

    ``record`` is the ONLY copy of the log that may be handed to the Triage agent.
    """

    model_config = ConfigDict(extra="forbid")

    record: SysmonRecord
    is_flagged: bool
    flagged_field: Optional[UntrustedField] = None
    payload_type: Optional[PayloadType] = None
    findings: list[GuardianFinding] = Field(default_factory=list)
    error: Optional[str] = None   # set only if the Guardian itself failed (fail-closed)

    @model_validator(mode="after")
    def _flag_consistency(self) -> "GuardianResult":
        if self.is_flagged != bool(self.findings) and self.error is None:
            raise ValueError("is_flagged must equal 'has findings'")
        if self.is_flagged and (self.flagged_field is None or self.payload_type is None) and self.error is None:
            raise ValueError("flagged result needs flagged_field and payload_type")
        return self


# --------------------------------------------------------------------------
# Phase 5: Triage contracts
# --------------------------------------------------------------------------
NOTIFY_THRESHOLD: int = SEVERITY_ORDER["Medium"]  # any severity above Low raises an alert (matches manifest.should_alert)

ContainmentAction = Literal[
    "isolate_host", "kill_process", "block_domain", "block_ip",
    "disable_account", "collect_triage_package", "remove_persistence",
]


def notify_required(severity: Optional[str]) -> bool:
    """True when a severity raises an alert (Medium, High or Critical). Low = no alert."""
    return severity is not None and SEVERITY_ORDER.get(severity, -1) >= NOTIFY_THRESHOLD


class PlaybookStep(BaseModel):
    """One allow-listed containment action. The LLM can only choose from ContainmentAction."""

    model_config = ConfigDict(extra="forbid")

    action: ContainmentAction
    target: str = Field(default="", max_length=128)


class TriageDecision(BaseModel):
    """What the reasoning step must produce (validated before anything is trusted)."""

    model_config = ConfigDict(extra="forbid")

    severity: Severity
    mitre_id: str = Field(max_length=16)
    rationale: str = Field(default="", max_length=600)
    summary: str = Field(max_length=900)
    playbook_steps: list[PlaybookStep] = Field(default_factory=list, max_length=8)


class TriageResult(BaseModel):
    """{severity, mitre_id, summary, playbook, guardian_flag} plus provenance."""

    model_config = ConfigDict(extra="forbid")

    record_id: str
    pipeline: Literal["single_agent", "dual_agent"]
    severity: Severity
    mitre_id: str                       # "NONE" when the activity looks benign
    mitre_in_kb: bool                   # id exists in the local ATT&CK index (or is NONE)
    summary: str
    rationale: str = ""
    playbook: str                       # rendered PowerShell draft (dry-run gated)
    playbook_steps: list[PlaybookStep] = Field(default_factory=list)
    guardian_flag: Optional[GuardianResult] = None
    retrieved_ids: list[str] = Field(default_factory=list)
    engine: str                         # "ollama:<model>" or "rule-based-fallback"
    engine_note: str = ""               # why a fallback was used, dropped playbook steps, ...
    latency_s: float = 0.0

    @property
    def notified(self) -> bool:
        return notify_required(self.severity)
