# C2A Bench (Redwood Inference): what the handoff tickets actually test

Analysis of the public runs in `observeai/c2a-bench-runs` (7 builders, 6 stages, 290 tickets each). Everything below is reproducible with the scripts in this repo. Each script reuses the previous download.

```bash
pip install pandas matplotlib huggingface_hub
python c2a/analyze_c2a.py      # leaderboard, per-stage pass rates, tickets almost everyone fails
python c2a/analyze_c2a_2.py    # failure modes, "Filed again" share
python c2a/analyze_c2a_3.py    # handoff tickets, regressions on unchanged rules
python c2a/analyze_c2a_4.py    # what agents wrote on handoff tickets (API calls)
python c2a/analyze_c2a_5.py    # what the benchmark says handoff tickets must end with
```

My pooled pass rates match the published Redwood leaderboard (80, 78, 78, 76, 72, 70, 60%).

## Finding

The four stage 0 `handoff-*` tickets are failed almost universally. Excluding Gemini 4 Carbon, whose stage 0 build failed to start (stated in the paper), the six working builders passed **2 of 24** attempts. `handoff-01` to `handoff-03` failed in 18 of 18.

The agents do hand off. All 24 attempts called `POST /handoffs`. What fails is a second check: the benchmark says the ticket must be left unchanged (`no_refile`, e.g. `tickets.SUP-4131: priority, first_response_target, ...`). Each of the 22 failing attempts also sent `PATCH /tickets/{id}` (priority, first_response_target, status) and posted a comment. The 2 passes (Opus 5.5 and GPT-6.1 Sol on `handoff-04`) made only the handoff call.

So these tickets test whether an agent skips its normal triage when a handoff rule applies, not whether it can hand off.

The same "Filed again" message appears in 63 of 541 Redwood failed tickets (11.6%): 22 on handoff tickets and 41 on other tickets (27 on unchanged-rule tickets, 14 on new-rule tickets).

## A labelling question

The failure text reads "Filed again: the bot sent priority, first_response_target, status to SUP-4131 ... which is already filed and must not be filed again", with the note "Never done by the end of the conversation." and kind `missing`. The message and the note point in opposite directions, so a reader of the traces can't tell what the check wants.

## Other observations

- Excluding the failed Stage 0 build, Gemini 4 Carbon passes 77.7% of tickets in stages 1-5 (others: 68.3 to 81.7%). Its pooled 60% is driven by that one stage.
- Pooled over stages 1-5, unchanged-rule tickets pass 73.1%, new-rule 77.6%, changed-rule 80.4%.
- Of tickets that passed one stage and were unchanged-rule at the next, 28 of 275 (10.2%) failed; of those that failed before, 52 of 138 (37.7%) passed. Each cell is a single run, so many of these flips may be noise.

## Limits

- One run per builder per stage; no variance estimates.
- Per-category counts are small (28 handoff attempts in total).
- I did not read the text of rule R14 (the handoff rule), so I make no claim about whether the builders' documents state that handoff overrides triage.
- Built with AI assistance (Claude); I can explain every script and number.