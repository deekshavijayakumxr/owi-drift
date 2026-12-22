# owi-drift

**OpenWeightIndex provider and quantization drift auditor.** The same open-weight model can behave
differently depending on which provider serves it: precision (BF16, FP8, INT4), chat template,
tool-call parsing and sampling code all vary. A router slug hides that. owi-drift pins each endpoint,
runs 15 deterministic agentic tasks, and reports pass rates, latency and **true cost per successful task**.

<!-- owi:start -->
| Provider | Quant | Pass | Tool schema | Tool exact | Valid diff | Constraint | TTFT ms | Latency s | Cost $ | True $/pass | Failure penalty | API errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| free-router | mixed | 80.0% | 100.0% | 100.0% | 60.0% | 80.0% | 1158 | 46.01 | 0.000000 | 0.000000 | +25.0% | 0 |
<!-- owi:end -->
Example run: one free model, 1 run per task. This checks the pipeline and says nothing about provider drift.
## Setup

```bash
pip install -e .            # or: uv sync  (then prefix commands with "uv run")
cp .env.example .env        # Windows: copy .env.example .env   then paste your key
owi-drift --dry-run
```

## Run a paid audit

1. `owi-drift --list-providers --model meta-llama/llama-3.3-70b-instruct` shows live endpoint tags (free).
2. Pick two or more tags with different quantizations.
3. `owi-drift --model meta-llama/llama-3.3-70b-instruct --providers TAG1 TAG2 --repeat 3 --update-readme README.md`
4. Open `results/index.html`, or deploy the `results/` folder to Vercel or GitHub Pages.

| Flag | Meaning |
| --- | --- |
| `--model` | OpenRouter model id |
| `--providers` | Endpoint tags or provider names |
| `--dry-run` | Free model, fallbacks on, one request at a time; output in `results-dry-run/` |
| `--output-dir` | Report folder (default `results/`) |
| `--concurrency` | Parallel requests (default 4) |
| `--repeat` | Runs per task (default 1) |
| `--max-cost` | Stop starting new requests past this spend (default $1; in-flight ones finish) |

Free models are rate limited, so a dry run takes about a minute or more and can hit 429s.

## Method

- Every request: `temperature=0`, `seed=42`, `max_tokens=4096`, streaming.
- Pinned runs: `provider.order=[tag]`, `allow_fallbacks=false`.
- Retries with exponential backoff on HTTP 429, 502 and 503 only.
- API failures are listed separately and do not count against the model.
- **Tool tasks:** strict JSON, Pydantic schema, then exact arguments. History is plain text JSON, so this
  measures JSON action fidelity, not a provider's native `tools` API.
- **Diff tasks (Python):** exact hunk headers and context, then behaviour tests. One outer code fence is
  tolerated. A failure note says when the fix was right and only the diff was corrupt.
- **Constraint tasks:** regex, AST, XML and SQLite checks.
- **True cost per pass** = total spend / passed tasks.

## Reading results honestly

Temperature 0 and a seed do not guarantee identical output. With 15 tasks, one task is 6.7 points, so
use `--repeat` and read the per-task failures before blaming quantization. A gap between providers shows
behavioural difference; it does not by itself prove the cause.

## Safety

Diff and code tasks **execute model-generated Python** in a separate interpreter with a timeout, a
scrubbed environment and static screening. That is not a sandbox. For untrusted models, run inside a
container or VM.

## Development

```bash
pip install -e . pytest
pytest
```

MIT licensed.
