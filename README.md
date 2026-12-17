# FeeTrap Scout

A bounty-screening agent traced with
[Sentry Agent Tracing](https://docs.sentry.io/product/agents/), built for the
[Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)
on DEV.

FeeTrap Scout screens contest/bounty listings for a user with one hard rule:
**free-pure** — no entry fees, deposits, stakes, or token buys, ever. The
baseline version recommended every fee trap in the test set while its tool
spans stayed green; Sentry traces showed why, and the fixed version cuts
estimated input tokens by 99.2% (12,277 → 97) across the same 20 screenings.

## Run it ($0, no API keys)

```bash
pip install -r requirements.txt   # only needed for live Sentry traces
python3 agent.py --mode both      # offline: writes results.json + spans.json
python3 -m unittest               # 5 offline tests
```

The default model is a deterministic local classifier, so the experiment is
fully reproducible for free. Token counts in that mode are chars/4 estimates
and are labelled as such. Point it at any OpenAI-compatible endpoint for
provider-reported usage instead:

```bash
MODEL_API_URL=https://... MODEL_API_KEY=... MODEL_NAME=... python3 agent.py
```

## Send traces to Sentry (free Developer plan)

1. Create a free account at sentry.io, create a **Python** project, copy the DSN.
2. Run:

```bash
SENTRY_DSN='https://...@...ingest.sentry.io/...' python3 agent.py --mode both
```

3. In Sentry, open **Explore → Agents** (Conversations / Traces / LLM Calls).
   Baseline and fixed runs appear as two conversations
   (`feetrap-baseline-…`, `feetrap-fixed-…`), each one
   `gen_ai.invoke_agent` tree with `gen_ai.execute_tool` and `gen_ai.chat`
   children carrying token usage.

Instrumentation is manual with `sentry-sdk==3.1.0`: `sentry.op` attribute,
`set_attribute`, and `sentry_sdk.ai.set_conversation_id`. Auto-instrumentation
is disabled so nothing double-counts the hand-traced calls.

## The experiment

Ten real listings screened in December 2026 (`listings.json`), screened twice
because in production this runs daily and re-sees the same listings. Four
listings carry a hidden cost: a $40 application fee, a "free mint" with a paid
claim step, a 1 USDC claim deposit, and a bonus gated behind a premium
account.

| | Baseline | Fixed |
|---|---|---|
| Model calls | 20 | 4 |
| Est. input tokens | 12,277 | 97 (−99.2%) |
| Tool calls | 40 | 20 |
| Cache hits | 0 | 10 |
| Fee traps recommended | 4 of 4 | 0 of 4 |

Fixes: a hard fee gate that fails closed *before* the model (with negation
handling, after "no entry fee" false-positived), compact per-listing context
instead of re-sending full history, and a result cache for daily re-runs.

Built with an AI coding assistant, disclosed per challenge rules.
