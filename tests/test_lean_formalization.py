"""Verification gate for the standalone Lean 4 + Mathlib4 formalization."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"
MODULE_PATH = LEAN_DIR / "PSDGeometricGBP" / "PSDConeGBP.lean"

FORBIDDEN_PATTERNS = [
    re.compile(r"\bsorry\b"),
    re.compile(r"\badmit\b"),
    re.compile(r"\bnative_decide\b"),
    re.compile(r"^\s*axiom\s+", re.MULTILINE),
    re.compile(r"^\s*unsafe\s+", re.MULTILINE),
]

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _strip_lean_comments(text: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def _extract_qualified_public_theorems(path: Path) -> list[str]:
    cleaned = _strip_lean_comments(path.read_text(encoding="utf-8"))
    ns_stack: list[str] = []
    names: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        m_ns = re.match(r"^namespace\s+([A-Za-z0-9_.]+)\b", line)
        if m_ns:
            ns_stack.append(m_ns.group(1))
            continue
        m_end = re.match(r"^end\s+([A-Za-z0-9_.]+)\b", line)
        if m_end and ns_stack and ns_stack[-1] == m_end.group(1):
            ns_stack.pop()
            continue
        if line.startswith("private "):
            continue
        m_thm = re.match(
            r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+)?(?:theorem|lemma)\s+([A-Za-z0-9_.']+)\b",
            line,
        )
        if m_thm:
            decl = m_thm.group(1)
            prefix = ".".join(ns_stack)
            names.append(f"{prefix}.{decl}" if prefix else decl)
    return names


def test_lean_module_sorry_free() -> None:
    assert MODULE_PATH.exists(), f"Missing Lean module: {MODULE_PATH}"
    cleaned = _strip_lean_comments(MODULE_PATH.read_text(encoding="utf-8"))
    for pat in FORBIDDEN_PATTERNS:
        assert pat.search(cleaned) is None, f"Forbidden token {pat.pattern} in {MODULE_PATH}"


def test_lean_build_and_standard_axioms_only() -> None:
    if shutil.which("lake") is None:
        pytest.skip("lake not on PATH")

    build_proc = subprocess.run(
        ["lake", "build"],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_proc.returncode == 0, f"lake build failed:\n{build_proc.stdout}\n{build_proc.stderr}"

    decls = _extract_qualified_public_theorems(MODULE_PATH)
    assert len(decls) >= 6, f"Expected >= 6 declarations, got {len(decls)}"

    probe_lines = ["import PSDGeometricGBP"] + [f"#print axioms {d}" for d in decls]
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(probe_lines) + "\n")
        probe_path = Path(tf.name)

    try:
        proc = subprocess.run(
            ["lake", "env", "lean", str(probe_path)],
            cwd=LEAN_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        probe_path.unlink(missing_ok=True)

    assert proc.returncode == 0, f"Axiom probe failed:\n{proc.stdout}\n{proc.stderr}"
    checked = 0
    for line in proc.stdout.splitlines():
        if "depends on axioms:" in line:
            checked += 1
            rhs = line.split("depends on axioms:", 1)[1].strip()
            axioms = {tok.strip() for tok in rhs.strip("[]").split(",") if tok.strip()}
            disallowed = axioms - ALLOWED_AXIOMS
            assert not disallowed, f"Disallowed axiom(s) {disallowed} in: {line}"
        elif "does not depend on any axioms" in line:
            checked += 1
    assert checked == len(decls), f"Expected {len(decls)} axiom reports, got {checked}"
