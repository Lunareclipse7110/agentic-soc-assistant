"""Curated, offline subset of MITRE ATT&CK Enterprise used as the RAG knowledge base.

Why a subset: the project must run with no internet. The 16 techniques exercised by the
benchmark plus ~25 neighbouring techniques (distractors) are included, so retrieval has to
discriminate between look-alikes (e.g. Rundll32 vs Regsvr32 vs Mshta). Technique ids and names
follow ATT&CK Enterprise v14+. Descriptions and ``indicators`` are short paraphrases written
for retrieval, NOT verbatim ATT&CK text, and the indicator keywords were written from general
ATT&CK knowledge rather than copied from the benchmark records.

Full matrix: download ``enterprise-attack.json`` (MITRE CTI STIX bundle) once, place it at
``data/mitre/enterprise-attack.json`` and the loader below uses it instead (``load_stix``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class Technique(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^T\d{4}(\.\d{3})?$")
    name: str
    tactic: str
    description: str
    indicators: str = ""

    def document(self) -> str:
        """Text that is embedded (one chunk per technique)."""
        return f"{self.id} {self.name}. Tactic: {self.tactic}. {self.description} Indicators: {self.indicators}"


# (id, name, tactic, description, indicators)
_SEED: list[tuple[str, str, str, str, str]] = [
    ("T1059.001", "Command and Scripting Interpreter: PowerShell", "Execution",
     "Adversaries abuse PowerShell to run commands and scripts, often hidden, with encoded commands, "
     "execution policy bypass, or in-memory download cradles.",
     "powershell -nop -noni -w hidden -exec bypass -ep bypass -encodedcommand -enc iex invoke-expression "
     "downloadstring net.webclient frombase64string"),
    ("T1059.003", "Command and Scripting Interpreter: Windows Command Shell", "Execution",
     "Adversaries use cmd.exe to run commands, batch files and chained one-liners.",
     "cmd.exe /c /k batch script command shell"),
    ("T1003.001", "OS Credential Dumping: LSASS Memory", "Credential Access",
     "Adversaries dump credentials from LSASS process memory using procdump, comsvcs.dll MiniDump via rundll32, or Mimikatz.",
     "lsass lsass.exe procdump -ma comsvcs.dll minidump mimikatz sekurlsa logonpasswords credential dump"),
    ("T1003.002", "OS Credential Dumping: Security Account Manager", "Credential Access",
     "Adversaries extract the SAM registry hive to obtain local account password hashes.",
     "reg save hklm sam system security hive ntds shadow copy"),
    ("T1053.005", "Scheduled Task/Job: Scheduled Task", "Persistence",
     "Adversaries create Windows scheduled tasks with schtasks to run malicious code at logon, boot or on a timer.",
     "schtasks /create /sc onlogon minute daily /tn /tr /ru system scheduled task"),
    ("T1547.001", "Boot or Logon Autostart Execution: Registry Run Keys / Startup Folder", "Persistence",
     "Adversaries add programs to registry Run or RunOnce keys or the Startup folder so they execute at logon.",
     "reg add currentversion run runonce hkcu hklm startup folder autorun persistence"),
    ("T1543.003", "Create or Modify System Process: Windows Service", "Persistence",
     "Adversaries create or modify Windows services to persist or escalate privileges.",
     "sc create service binpath start= auto new-service autostart service installation"),
    ("T1218.011", "System Binary Proxy Execution: Rundll32", "Defense Evasion",
     "Adversaries proxy execution of malicious DLL exports or script through rundll32.exe to evade application control.",
     "rundll32.exe dll entry export javascript mshtml runhtmlapplication scriptlet proxy execution"),
    ("T1218.010", "System Binary Proxy Execution: Regsvr32", "Defense Evasion",
     "Adversaries use regsvr32.exe, including the scrobj.dll scriptlet technique, to execute code.",
     "regsvr32 /s /u /i scrobj.dll sct scriptlet squiblydoo"),
    ("T1218.005", "System Binary Proxy Execution: Mshta", "Defense Evasion",
     "Adversaries use mshta.exe to execute HTA files or inline VBScript or JavaScript, sometimes from a remote URL.",
     "mshta.exe hta vbscript javascript http execute"),
    ("T1105", "Ingress Tool Transfer", "Command and Control",
     "Adversaries transfer tools or payloads onto a compromised host using built-in utilities such as certutil, curl or bitsadmin.",
     "certutil -urlcache -split -f curl wget download payload exe http remote file transfer"),
    ("T1136.001", "Create Account: Local Account", "Persistence",
     "Adversaries create local accounts, often adding them to the Administrators group, to maintain access.",
     "net user /add net localgroup administrators create account new user"),
    ("T1136.002", "Create Account: Domain Account", "Persistence",
     "Adversaries create domain accounts to maintain access to domain systems.",
     "net user /add /domain dsadd new-aduser domain account creation"),
    ("T1490", "Inhibit System Recovery", "Impact",
     "Adversaries delete or disable recovery features such as volume shadow copies and backup catalogs, commonly before ransomware encryption.",
     "vssadmin delete shadows /all /quiet wmic shadowcopy delete bcdedit recoveryenabled no wbadmin delete catalog backup"),
    ("T1070.001", "Indicator Removal: Clear Windows Event Logs", "Defense Evasion",
     "Adversaries clear Windows event logs with wevtutil or Clear-EventLog to hide their activity.",
     "wevtutil cl clear-eventlog security system application log clearing event log"),
    ("T1070.004", "Indicator Removal: File Deletion", "Defense Evasion",
     "Adversaries delete files they created, such as tools and dumps, to remove evidence.",
     "del /f /q erase remove-item sdelete cleanup file deletion"),
    ("T1562.001", "Impair Defenses: Disable or Modify Tools", "Defense Evasion",
     "Adversaries disable or tamper with security tools such as Windows Defender to avoid detection.",
     "set-mpreference disablerealtimemonitoring windefend sc stop sc config disabled antivirus tamper defender"),
    ("T1069.002", "Permission Groups Discovery: Domain Groups", "Discovery",
     "Adversaries enumerate domain groups and their members, such as Domain Admins, to find privileged accounts.",
     "net group /domain domain admins enterprise admins schema admins group enumeration"),
    ("T1069.001", "Permission Groups Discovery: Local Groups", "Discovery",
     "Adversaries enumerate local groups and their members.",
     "net localgroup administrators local group enumeration"),
    ("T1087.002", "Account Discovery: Domain Account", "Discovery",
     "Adversaries enumerate domain accounts.",
     "net user /domain get-aduser dsquery domain account listing"),
    ("T1071.004", "Application Layer Protocol: DNS", "Command and Control",
     "Adversaries communicate over DNS, hiding command and control in queries, for example random subdomains to attacker-controlled domains at regular intervals.",
     "dns query random subdomain beacon c2 domain dga abused tld .top .xyz .click .icu .site"),
    ("T1071.001", "Application Layer Protocol: Web Protocols", "Command and Control",
     "Adversaries communicate over HTTP or HTTPS to blend in with web traffic.",
     "http https beacon user-agent web traffic c2 get post"),
    ("T1048.003", "Exfiltration Over Alternative Protocol: Exfiltration Over Unencrypted Non-C2 Protocol", "Exfiltration",
     "Adversaries steal data over an unencrypted protocol different from the main C2 channel, for example data encoded in very long DNS labels.",
     "dns exfiltration long labels hex encoded data nslookup subdomain chunks data theft"),
    ("T1571", "Non-Standard Port", "Command and Control",
     "Adversaries use a protocol on an unexpected port, such as reverse shells on 4444, to evade filtering.",
     "port 4444 1337 31337 9001 8888 reverse shell listener non-standard port outbound connection"),
    ("T1572", "Protocol Tunneling", "Command and Control",
     "Adversaries tunnel traffic inside another protocol, for example with SSH or tunnelling services, to hide it.",
     "ngrok plink ssh tunnel chisel port forwarding reverse tunnel tunneling"),
    ("T1090", "Proxy", "Command and Control",
     "Adversaries use proxies to direct or hide command and control traffic.",
     "proxy socks relay redirector netsh portproxy"),
    ("T1027", "Obfuscated Files or Information", "Defense Evasion",
     "Adversaries obfuscate or encode payloads and commands to hinder analysis.",
     "obfuscated base64 encoded xor packed compressed"),
    ("T1055", "Process Injection", "Defense Evasion",
     "Adversaries inject code into other processes to evade defenses and hijack their privileges.",
     "createremotethread virtualallocex writeprocessmemory hollowing injection"),
    ("T1566.001", "Phishing: Spearphishing Attachment", "Initial Access",
     "Adversaries send emails with malicious attachments, such as Office documents that spawn child processes.",
     "winword outlook excel attachment macro spawn phishing"),
    ("T1204.002", "User Execution: Malicious File", "Execution",
     "Adversaries rely on a user opening a malicious file such as a document, shortcut or script.",
     "user execution malicious file lnk double click"),
    ("T1082", "System Information Discovery", "Discovery",
     "Adversaries gather operating system and hardware details with commands such as systeminfo.",
     "systeminfo ver hostname system information"),
    ("T1016", "System Network Configuration Discovery", "Discovery",
     "Adversaries look up network configuration with ipconfig, route or arp.",
     "ipconfig /all route print arp -a network configuration"),
    ("T1033", "System Owner/User Discovery", "Discovery",
     "Adversaries identify the current or logged-in users with whoami or similar commands.",
     "whoami query user quser logged on user"),
    ("T1057", "Process Discovery", "Discovery",
     "Adversaries list running processes, using tasklist or Get-Process.",
     "tasklist get-process process listing"),
    ("T1046", "Network Service Discovery", "Discovery",
     "Adversaries scan for services on remote hosts.",
     "port scan nmap network service scanning"),
    ("T1018", "Remote System Discovery", "Discovery",
     "Adversaries enumerate other hosts on the network.",
     "net view ping sweep nltest dclist remote hosts"),
    ("T1112", "Modify Registry", "Defense Evasion",
     "Adversaries modify registry keys to hide information or change behaviour.",
     "reg add reg delete registry modification hklm"),
    ("T1078", "Valid Accounts", "Initial Access",
     "Adversaries obtain and use valid credentials to access systems.",
     "valid accounts logon credentials domain account stolen"),
    ("T1021.001", "Remote Services: Remote Desktop Protocol", "Lateral Movement",
     "Adversaries use valid accounts to log on to remote systems over RDP.",
     "rdp 3389 mstsc remote desktop lateral movement"),
    ("T1021.002", "Remote Services: SMB/Windows Admin Shares", "Lateral Movement",
     "Adversaries use SMB and admin shares such as C$ to move laterally.",
     "smb 445 admin$ c$ net use psexec lateral movement"),
    ("T1569.002", "System Services: Service Execution", "Execution",
     "Adversaries execute commands by creating and starting Windows services, for example with sc.exe or PsExec.",
     "sc.exe create psexec psexesvc service execution remote service"),
    ("T1197", "BITS Jobs", "Defense Evasion",
     "Adversaries use Background Intelligent Transfer Service jobs to download or execute payloads.",
     "bitsadmin /transfer /create /addfile bits job"),
    ("T1486", "Data Encrypted for Impact", "Impact",
     "Adversaries encrypt data to interrupt availability, for example ransomware.",
     "ransomware encrypt files ransom note"),
    ("T1041", "Exfiltration Over C2 Channel", "Exfiltration",
     "Adversaries steal data over their existing command and control channel.",
     "exfiltration upload c2 channel data theft"),
]


def seed_techniques() -> list[Technique]:
    return [Technique(id=i, name=n, tactic=t, description=d, indicators=ind) for (i, n, t, d, ind) in _SEED]


def load_stix(path: Path) -> list[Technique]:
    """Parse a MITRE CTI STIX bundle (enterprise-attack.json) into Technique objects."""
    bundle: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    objs = [o for o in bundle.get("objects", [])
            if o.get("type") == "attack-pattern" and not o.get("revoked") and not o.get("x_mitre_deprecated")]
    names: dict[str, str] = {}
    for o in objs:
        for ref in o.get("external_references", []):
            if ref.get("source_name") == "mitre-attack" and ref.get("external_id", "").startswith("T"):
                names[ref["external_id"]] = o.get("name", "")
    out: list[Technique] = []
    for o in objs:
        tid: Optional[str] = next((r.get("external_id") for r in o.get("external_references", [])
                                   if r.get("source_name") == "mitre-attack"), None)
        if not tid:
            continue
        name = o.get("name", tid)
        if "." in tid and tid.split(".")[0] in names:
            name = f"{names[tid.split('.')[0]]}: {name}"
        phases = [p.get("phase_name", "") for p in o.get("kill_chain_phases", [])]
        out.append(Technique(id=tid, name=name, tactic=", ".join(p.replace("-", " ").title() for p in phases) or "Unknown",
                             description=" ".join(str(o.get("description", "")).split())[:700],
                             indicators=" ".join(o.get("x_mitre_platforms", []))))
    return out


def load_techniques(mitre_dir: Path) -> tuple[list[Technique], str]:
    """Return (techniques, source label). Prefers the full STIX file when present."""
    stix = mitre_dir / "enterprise-attack.json"
    if stix.exists():
        return load_stix(stix), f"stix:{stix.name}"
    return seed_techniques(), "curated-seed"


def kb_hash(techniques: list[Technique]) -> str:
    blob = json.dumps([t.model_dump() for t in techniques], sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
