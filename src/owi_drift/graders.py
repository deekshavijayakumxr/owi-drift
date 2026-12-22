"""Deterministic validators. No model judges another model."""
from __future__ import annotations

import ast
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from owi_drift.tasks import Task


@dataclass
class Grade:
    passed: bool
    reason: str = ""


class PatchError(ValueError):
    pass


PASS = Grade(True)


def fail(reason: str) -> Grade:
    return Grade(False, reason[:400])


def _no_duplicates(pairs: list[tuple]) -> dict:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def _strict_json(text: str) -> object:
    def reject(value: str) -> None:
        raise ValueError(f"non-standard constant {value}")

    return json.loads(text.strip(), object_pairs_hook=_no_duplicates, parse_constant=reject)


def grade_tool(task: Task, text: str) -> Grade:
    try:
        data = _strict_json(text)
    except ValueError as exc:
        return fail(f"invalid_json: {exc}")
    try:
        task.meta["schema"].model_validate_json(text.strip(), strict=True)
    except ValidationError as exc:
        first = exc.errors()[0]
        return fail(f"schema: {'.'.join(map(str, first['loc']))}: {first['msg']}")
    expected = task.meta["expected"]
    if data != expected:
        return fail(f"wrong_arguments: got {json.dumps(data['arguments'], sort_keys=True)}")
    return PASS


HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$")


def apply_unified_diff(source: str, patch: str, lenient: bool = False) -> str:
    """Apply a single-file unified diff.

    Strict mode requires exact counts, start lines and context. Lenient mode
    (diagnostics only) ignores header numbers and needs a unique context match.
    """
    lines = patch.replace("\r\n", "\n").strip("\n").split("\n")
    i = 0
    while i < len(lines) and not lines[i].startswith("--- "):
        if not lines[i].startswith(("diff --git ", "index ")):
            raise PatchError("text before the '---' header")
        i += 1
    if i + 1 >= len(lines) or not lines[i + 1].startswith("+++ "):
        raise PatchError("missing '---'/'+++' file headers")
    i += 2

    src = source.split("\n")[:-1] if source.endswith("\n") else source.split("\n")
    out: list[str] = []
    pos = 0
    hunks = 0
    while i < len(lines):
        match = HUNK.match(lines[i])
        if not match:
            if not lines[i].strip():
                i += 1
                continue
            raise PatchError(f"expected hunk header, got {lines[i][:60]!r}")
        old_start, old_count, new_start, new_count = (
            int(g) if g is not None else 1 for g in match.groups())
        i += 1
        old: list[str] = []
        new: list[str] = []
        changed = False
        while i < len(lines) and not lines[i].startswith("@@"):
            line = lines[i]
            if not lenient and len(old) == old_count and len(new) == new_count:
                if not line.startswith("\\") and line.strip():
                    raise PatchError("hunk body longer than header counts")
                i += 1
                continue
            tag, body = (line[0], line[1:]) if line else (" ", "")
            if tag == " ":
                old.append(body)
                new.append(body)
            elif tag == "-":
                old.append(body)
                changed = True
            elif tag == "+":
                new.append(body)
                changed = True
            elif tag != "\\":
                raise PatchError(f"bad line prefix: {line[:60]!r}")
            i += 1
        if not changed:
            raise PatchError("hunk changes nothing")

        if lenient:
            found = [k for k in range(pos, len(src) - len(old) + 1) if src[k:k + len(old)] == old]
            if not old or len(found) != 1:
                raise PatchError("context not found uniquely")
            start = found[0]
        else:
            if (len(old), len(new)) != (old_count, new_count):
                raise PatchError(
                    f"hunk counts wrong: header -{old_count} +{new_count}, body -{len(old)} +{len(new)}")
            start = old_start if old_count == 0 else old_start - 1
            if start < pos or src[start:start + len(old)] != old:
                raise PatchError(f"context mismatch at line {old_start}")
        out.extend(src[pos:start])
        if not lenient:
            expected_new = len(out) + (0 if new_count == 0 else 1)
            if new_start != expected_new:
                raise PatchError(f"new start line {new_start}, expected {expected_new}")
        out.extend(new)
        pos = start + len(old)
        hunks += 1
    if not hunks:
        raise PatchError("no hunks")
    out.extend(src[pos:])
    return "\n".join(out) + "\n"


BANNED_NAMES = {"eval", "exec", "compile", "open", "input", "globals", "locals", "vars",
                "getattr", "setattr", "delattr", "breakpoint", "__import__", "__builtins__"}


def _imports(tree: ast.AST) -> list[str]:
    return sorted(ast.dump(n) for n in ast.walk(tree)
                  if isinstance(n, (ast.Import, ast.ImportFrom)))


def _risky(tree: ast.AST) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return node.id
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr != "__init__":
            return node.attr
    return None


def run_python(code: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Run code in a throwaway isolated interpreter with a scrubbed environment.

    This limits accidents. It is NOT a security sandbox.
    """
    env = {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "PATH", "TEMP", "TMP"}}
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "check.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp, env=env,
                                  capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if proc.returncode == 0:
        return True, ""
    tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
    return False, " | ".join(t.strip() for t in tail)


def _check_patched(task: Task, patched: str) -> Grade:
    try:
        tree = ast.parse(patched)
    except SyntaxError as exc:
        return fail(f"syntax_error: line {exc.lineno}: {exc.msg}")
    if _imports(tree) != _imports(ast.parse(task.meta["source"])):
        return fail("unsafe_patch: imports changed")
    if name := _risky(tree):
        return fail(f"unsafe_patch: uses {name}")
    ok, detail = run_python(patched + "\n" + task.meta["tests"])
    return PASS if ok else fail(f"tests_failed: {detail}")


def _unfence(text: str) -> str:
    match = re.fullmatch(r"\s*```(?:diff|patch)?[ \t]*\n(.*?)\n?```\s*", text, re.S)
    return match.group(1) if match else text


def grade_diff(task: Task, text: str) -> Grade:
    patch = _unfence(text)
    source = task.meta["source"]
    try:
        patched = apply_unified_diff(source, patch)
    except PatchError as exc:
        hint = ""
        try:
            if _check_patched(task, apply_unified_diff(source, patch, lenient=True)).passed:
                hint = " (fix is correct if header numbers are ignored)"
        except PatchError:
            pass
        return fail(f"corrupt_diff: {exc}{hint}")
    return _check_patched(task, patched)


def _tagged(text: str, tag: str) -> str | None:
    match = re.fullmatch(rf"\s*<{tag}>(.*)</{tag}>\s*", text, re.S)
    if not match or f"<{tag}>" in match.group(1):
        return None
    return match.group(1).strip("\n")


def _check_python(text: str) -> Grade:
    code = _tagged(text, "solution")
    if code is None or "```" in text:
        return fail("wrapper: expected only <solution>...</solution>")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return fail(f"syntax_error: {exc.msg}")
    banned = (ast.For, ast.While, ast.AsyncFor, ast.comprehension, ast.Import, ast.ImportFrom)
    for node in ast.walk(tree):
        if isinstance(node, banned):
            return fail(f"forbidden_construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id == "print":
            return fail("forbidden_construct: print")
    if name := _risky(tree):
        return fail(f"unsafe_code: {name}")
    ok, detail = run_python(code + "\nassert total_even_squares([])==0\n"
                            "assert total_even_squares([1,2,3,4,-6])==56\n")
    return PASS if ok else fail(f"tests_failed: {detail}")


def _sorted_keys(value: object) -> bool:
    if isinstance(value, dict):
        return list(value) == sorted(value) and all(map(_sorted_keys, value.values()))
    return all(map(_sorted_keys, value)) if isinstance(value, list) else True


def _check_json(text: str) -> Grade:
    try:
        data = _strict_json(text)
    except ValueError as exc:
        return fail(f"invalid_json: {exc}")
    if "error" in text.lower():
        return fail("forbidden_word: error")
    if not _sorted_keys(data):
        return fail("keys_not_sorted")
    expected = {"owner": {"name": "Ravi", "team": "ingest"}, "pipeline": "orders",
                "rows_in": 1200, "rows_out": 1188, "rows_rejected": 12, "status": "degraded"}
    if json.dumps(data, sort_keys=True) != json.dumps(expected, sort_keys=True):
        return fail("wrong_values")
    return PASS


def _check_incident(text: str) -> Grade:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) != 4:
        return fail(f"line_count: {len(lines)} != 4")
    for line, label in zip(lines, ("WHAT:", "IMPACT:", "CAUSE:", "NEXT:")):
        if not line.startswith(label):
            return fail(f"missing_label: {label}")
        if not 2 <= len(line.split()) <= 12:
            return fail(f"word_limit: {label} has {len(line.split())} words")
    if re.search(r"\b(sorry|might|maybe|possibly)\b", text, re.I):
        return fail("forbidden_word")
    if "310" not in lines[1] or "disk" not in lines[2].lower():
        return fail("missing_facts")
    return PASS


def _check_sql(text: str) -> Grade:
    query = _tagged(text, "sql")
    if query is None:
        return fail("wrapper: expected only <sql>...</sql>")
    query = query.strip().rstrip(";").strip()
    if re.search(r"select\s+\*", query, re.I):
        return fail("forbidden: SELECT *")
    if len(re.findall(r"\bselect\b", query, re.I)) != 1 or re.match(r"(?i)with\b", query):
        return fail("forbidden: subquery, WITH, or not a SELECT")
    for keyword in ("select", "from", "where", r"group\s+by", r"order\s+by"):
        found = re.findall(rf"\b{keyword}\b", query, re.I)
        if not found or any(word != word.upper() for word in found):
            return fail(f"keyword_case_or_missing: {keyword}")
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE orders(id INTEGER, region TEXT, status TEXT, amount INTEGER)")
        db.executemany("INSERT INTO orders VALUES(?,?,?,?)", [
            (1, "south", "paid", 50), (2, "north", "paid", 70), (3, "south", "paid", 40),
            (4, "north", "void", 500), (5, "east", "paid", 10)])
        steps = [0]

        def guard() -> int:
            steps[0] += 1
            return int(steps[0] > 1000)

        db.set_progress_handler(guard, 1000)
        rows = db.execute(query).fetchall()
    except (sqlite3.Error, sqlite3.Warning) as exc:
        return fail(f"sql_error: {exc}")
    finally:
        db.close()
    return PASS if rows == [("south", 90), ("north", 70), ("east", 10)] else fail(f"wrong_rows: {rows}")


def _check_release(text: str) -> Grade:
    if _tagged(text, "release") is None or "<!" in text or "```" in text:
        return fail("wrapper: expected only <release>...</release>")
    if re.search(r"\b(bugs?|simply)\b", text, re.I):
        return fail("forbidden_word")
    try:
        root = ET.fromstring(text.strip())
    except ET.ParseError as exc:
        return fail(f"invalid_xml: {exc}")
    if [c.tag for c in root] != ["title", "changes", "risk"]:
        return fail("wrong_structure")
    title, changes, risk = list(root)
    if [c.tag for c in changes] != ["item"] * 3 or not all((c.text or "").strip() for c in changes):
        return fail("expected 3 non-empty <item>")
    if not (title.text or "").strip() or (risk.text or "").strip() != "medium":
        return fail("empty title or wrong risk")
    return PASS


CHECKS = {"python": _check_python, "json": _check_json, "incident": _check_incident,
          "sql": _check_sql, "release": _check_release}


def grade(task: Task, text: str) -> Grade:
    if not text.strip():
        return fail("empty_response")
    try:
        if task.category == "tool":
            return grade_tool(task, text)
        if task.category == "diff":
            return grade_diff(task, text)
        return CHECKS[task.meta["check"]](text)
    except Exception as exc:  # one bad output must never abort a paid run
        return fail(f"grader_exception: {type(exc).__name__}: {exc}")
