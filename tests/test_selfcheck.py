"""Phase 9 tests: the self-check must really detect violations of the strictly-local rules and never crash."""
from __future__ import annotations

from pathlib import Path

import pytest

import soc.selfcheck as sc


@pytest.mark.parametrize("url,expected", [("http://localhost:11434", sc.PASS), ("http://127.0.0.1:11434", sc.PASS),
                                          ("http://[::1]:11434", sc.PASS), ("https://api.example.com", sc.FAIL),
                                          ("http://192.168.1.20:11434", sc.FAIL), ("http://localhost.evil.com:11434", sc.FAIL)])
def test_loopback_guard(url: str, expected: str) -> None:
    assert sc.check_loopback(url)[0] == expected


def test_forbidden_import_scan_detects_cloud_sdks(tmp_path: Path) -> None:
    ok = tmp_path / "ok.py"
    ok.write_text("import json\nfrom pathlib import Path\nimport chromadb\nfrom langgraph.graph import StateGraph\n")
    assert sc.scan_forbidden_imports([ok]) == []
    for i, line in enumerate(["import boto3", "from google.cloud import storage", "import openai as o", "from azure.storage import blob",
                              "import docker", "from redis import Redis"]):
        p = tmp_path / f"bad{i}.py"
        p.write_text(line + "\n")
        assert sc.scan_forbidden_imports([p]), line
    broken = tmp_path / "broken.py"
    broken.write_text("def (:\n")
    assert "unreadable" in sc.scan_forbidden_imports([broken])[0]


def test_check_no_cloud_flags_requirements_and_code(tmp_path: Path) -> None:
    (tmp_path / "soc").mkdir()
    (tmp_path / "soc" / "x.py").write_text("import json\n")
    (tmp_path / "app.py").write_text("import streamlit\n")
    (tmp_path / "run.py").write_text("import subprocess\n")
    (tmp_path / "requirements.txt").write_text("streamlit>=1.36\nchromadb>=0.5\n")
    assert sc.check_no_cloud(tmp_path)[0] == sc.PASS
    (tmp_path / "requirements.txt").write_text("streamlit\nboto3>=1.0  # aws\n")
    status, msg = sc.check_no_cloud(tmp_path)
    assert status == sc.FAIL and "boto3" in msg
    (tmp_path / "requirements.txt").write_text("streamlit\n")
    (tmp_path / "soc" / "x.py").write_text("from google.cloud import storage\n")
    assert sc.check_no_cloud(tmp_path)[0] == sc.FAIL


def test_the_real_project_passes_the_locality_scan() -> None:
    assert sc.check_no_cloud()[0] == sc.PASS


def test_a_crashing_check_becomes_a_fail_not_an_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> sc.Result:
        raise RuntimeError("kaput")
    monkeypatch.setattr(sc, "CHECKS", [("boom", boom, "core"), ("fine", lambda: (sc.PASS, "ok"), "core")])
    res = sc.run_checks(out=None)
    assert [r[1] for r in res] == [sc.FAIL, sc.PASS] and "kaput" in res[0][2]


def test_quick_mode_skips_full_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc, "CHECKS", [("a", lambda: (sc.PASS, ""), "core"), ("b", lambda: (sc.PASS, ""), "full")])
    assert [r[0] for r in sc.run_checks(quick=True, out=None)] == ["a"]
    assert [r[0] for r in sc.run_checks(quick=False, out=None)] == ["a", "b"]


def test_real_quick_selfcheck_has_no_failures() -> None:
    res = sc.run_checks(quick=True, out=None)
    assert [r for r in res if r[1] == sc.FAIL] == []
    assert {"benchmark", "guardian", "audit log", "rag index", "graph isolation"} <= {r[0] for r in res}


def test_selfcheck_never_puts_a_chroma_store_in_a_temp_dir_and_tolerates_locked_files() -> None:
    """Windows regression guard: Chroma keeps files open, so deleting a temp folder holding a store raises WinError 32."""
    import re
    src = Path(sc.__file__).read_text(encoding="utf-8")
    for m in re.finditer(r"tempfile\.TemporaryDirectory\(([^)]*)\)", src):
        assert "ignore_cleanup_errors=True" in m.group(1), "TemporaryDirectory in selfcheck must ignore cleanup errors"
    assert "def _rule_pipes():" in src and "RagStore(persist_dir=tmp" not in src
