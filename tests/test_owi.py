"""Offline tests: no network and no spend."""
import asyncio
import difflib
import json

import httpx
import pytest

from owi_drift.cli import CliError, parse_args, resolve_provider, run
from owi_drift.client import Endpoint, OpenRouterClient
from owi_drift.graders import PatchError, apply_unified_diff, grade
from owi_drift.tasks import TASKS

FIXES = {
    "diff_1": [("if discounted > 5000:", "if discounted >= 5000:")],
    "diff_2": [("last[1] = end", "last[1] = max(last[1], end)")],
    "diff_3": [('if record["created_at"] <= after[0]:', "if key <= after:")],
    "diff_4": [("future = asyncio.ensure_future(self._loader(key))",
                "future = asyncio.ensure_future(self._loader(key))\n        self._pending[key] = future")],
    "diff_5": [("if stamp >= cutoff:", "if stamp > cutoff:")],
}

TEXT = {
    "constraint_1": "<solution>\ndef total_even_squares(nums):\n"
                    "    return sum(map(lambda n: n*n, filter(lambda n: n % 2 == 0, nums)))\n</solution>",
    "constraint_2": '{"owner":{"name":"Ravi","team":"ingest"},"pipeline":"orders","rows_in":1200,'
                    '"rows_out":1188,"rows_rejected":12,"status":"degraded"}',
    "constraint_3": "WHAT: billing export stopped for 2 hours\nIMPACT: 310 invoices delayed\n"
                    "CAUSE: a disk filled\nNEXT: add disk usage alert",
    "constraint_4": "<sql>SELECT region, SUM(amount) AS total FROM orders WHERE status = 'paid' "
                    "GROUP BY region ORDER BY total DESC</sql>",
    "constraint_5": "<release><title>Update</title><changes><item>Fixed upload crash</item>"
                    "<item>CSV export</item><item>Driver upgrade</item></changes><risk>medium</risk></release>",
}


def make_diff(source, fixed):
    return "".join(difflib.unified_diff(source.splitlines(True), fixed.splitlines(True),
                                        "a/x.py", "b/x.py"))


def answer(task):
    if task.category == "tool":
        return json.dumps(task.meta["expected"])
    if task.category == "diff":
        fixed = task.meta["source"]
        for old, new in FIXES[task.id]:
            assert fixed.count(old) == 1
            fixed = fixed.replace(old, new)
        return make_diff(task.meta["source"], fixed)
    return TEXT[task.id]


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_reference_answer_passes_and_junk_fails(task):
    verdict = grade(task, answer(task))
    assert verdict.passed, verdict.reason
    assert not grade(task, "Sure! Here is the answer.").passed
    assert not grade(task, "").passed


@pytest.mark.parametrize("task", [t for t in TASKS if t.category == "diff"], ids=lambda t: t.id)
def test_unfixed_source_fails_its_assertions(task):
    noop = task.meta["source"].replace("\n", "  # touched\n", 1)
    verdict = grade(task, make_diff(task.meta["source"], noop))
    assert verdict.reason.startswith("tests_failed"), verdict.reason


def test_strict_diff_rejects_wrong_header():
    source = "a\nb\nc\n"
    good = make_diff(source, "a\nB\nc\n")
    assert apply_unified_diff(source, good) == "a\nB\nc\n"
    with pytest.raises(PatchError):
        apply_unified_diff(source, good.replace("@@ -1,3", "@@ -2,3"))


def test_task_mix():
    assert [sum(t.category == c for t in TASKS) for c in ("tool", "diff", "constraint")] == [5, 5, 5]


def sse(text, provider="Alpha"):
    events = [{"provider": provider, "choices": [{"delta": {"content": text[:5]}}]},
              {"choices": [{"delta": {"content": text[5:]}, "finish_reason": "stop"}]},
              {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001}}]
    body = ": OPENROUTER PROCESSING\n\n" + "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return httpx.Response(200, text=body + "data: [DONE]\n\n")


@pytest.mark.parametrize("status,attempts", [(429, 2), (502, 2), (503, 2), (500, 1), (400, 1)])
def test_retry_policy(status, attempts):
    seen = []

    def handler(request):
        seen.append(1)
        return httpx.Response(status, text="nope") if len(seen) == 1 else sse("hello world")

    async def go():
        async with OpenRouterClient("k", transport=httpx.MockTransport(handler),
                                    backoff_base=0) as client:
            return await client.complete("m", [], {})

    result = asyncio.run(go())
    assert result.attempts == attempts
    if attempts == 2:
        assert (result.text, result.cost_usd, result.error) == ("hello world", 0.001, None)
        assert result.ttft_ms is not None


def test_resolve_provider():
    endpoints = [Endpoint("Deep", "deep", "bf16", 0), Endpoint("Deep", "deep/turbo", "fp8", 0),
                 Endpoint("Off", "off", "fp8", -2)]
    spec, _ = resolve_provider("deep/turbo", endpoints)
    assert spec["route"] == {"order": ["deep/turbo"], "allow_fallbacks": False}
    assert resolve_provider("deep", endpoints)[0]["route"]["quantizations"] == ["bf16"]
    with pytest.raises(CliError):
        resolve_provider("off", endpoints)


@pytest.mark.parametrize("dry", [True, False])
def test_end_to_end(tmp_path, dry):
    by_messages = {json.dumps(t.messages): t for t in TASKS}

    def handler(request):
        if request.url.path.endswith("/endpoints"):
            return httpx.Response(200, json={"data": {"endpoints": [
                {"provider_name": "Alpha", "tag": "alpha", "quantization": "bf16", "status": 0},
                {"provider_name": "Beta", "tag": "beta", "quantization": "fp8", "status": 0}]}})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "openrouter/free"}]})
        payload = json.loads(request.content)
        assert (payload["temperature"], payload["seed"], payload["max_tokens"]) == (0, 42, 4096)
        route = payload["provider"]
        if dry:
            assert route == {"allow_fallbacks": True}
        else:
            assert route["allow_fallbacks"] is False and len(route["order"]) == 1
        name = "Beta" if route.get("order") == ["beta"] else "Alpha"
        task = by_messages[json.dumps(payload["messages"])]
        return sse("wrong answer" if name == "Beta" else answer(task), name)

    argv = ["--dry-run"] if dry else ["--providers", "alpha,beta"]
    args = parse_args([*argv, "--output-dir", str(tmp_path)])
    assert asyncio.run(run(args, "k", httpx.MockTransport(handler))) == 0
    data = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    rows = {r["provider"]: r for r in data["summary"]}
    if dry:
        assert rows["free-router"]["pass_rate"] == 100
    else:
        assert rows["alpha"]["pass_rate"] == 100 and rows["beta"]["pass_rate"] == 0
        assert rows["alpha"]["true_cost_per_pass_usd"] == pytest.approx(0.001)
        assert rows["beta"]["true_cost_per_pass_usd"] is None
    assert (tmp_path / "index.html").exists() and (tmp_path / "REPORT.md").exists()
