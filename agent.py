#!/usr/bin/env python3
"""
FeeTrap Scout — a bounty-hunting agent traced with Sentry Agent Tracing.

Story: this agent screens contest/bounty listings for a user whose hard rule
is "free-pure": no entry fees, deposits, stakes, or token buys, ever.
Baseline mode reproduces the two bugs the traces exposed:
  1. Context bloat — every model call re-sends the full listing history.
  2. Silent tool failure — the fee-check tool misses "claim fee" phrasing
     and returns ok=True, so a fee trap gets recommended.
Fixed mode adds a result cache, compact context, and a hard fee gate that
fails closed.

Model: by default a deterministic local classifier (zero API cost, fully
reproducible). Set MODEL_API_URL / MODEL_API_KEY / MODEL_NAME to swap in any
OpenAI-compatible endpoint; token counts then come from the provider.
Local token counts are estimates (chars/4) and are labelled as such.

Tracing: set SENTRY_DSN (free Sentry Developer plan) and traces go to Sentry
as gen_ai.invoke_agent / gen_ai.chat / gen_ai.execute_tool spans, using
sentry-sdk 3.1.0 manual instrumentation (sentry.op attribute +
set_attribute + sentry_sdk.ai.set_conversation_id).
Without a DSN, spans are recorded locally to spans.json so the experiment
is reproducible offline. Local spans are NOT Sentry screenshots.
"""
import argparse, json, os, re, time, urllib.request, uuid
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).parent
# One conversation id per run (mode), so baseline and fixed each replay
# as their own row in Sentry's Conversations view.
CONVERSATION_ID = uuid.uuid4().hex[:16]
LOCAL_SPANS = []

try:
    import sentry_sdk
    from sentry_sdk.ai import set_conversation_id
except ImportError:
    sentry_sdk = None
    set_conversation_id = None

SENTRY_ON = bool(sentry_sdk and os.environ.get("SENTRY_DSN"))
if SENTRY_ON:
    sentry_sdk.init(
        dsn=os.environ["SENTRY_DSN"],
        traces_sample_rate=1.0,
        send_default_pii=False,
        # Manual spans only: no auto-instrumentation double-counting the
        # model/tool calls this harness already traces by hand.
        auto_enabling_integrations=False,
        environment=os.environ.get("SENTRY_ENVIRONMENT", "challenge"),
        release="feetrap-scout@1.0.0",
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )


@contextmanager
def span(op, name, **attrs):
    """One span, sent to Sentry when configured, else recorded locally.

    SDK 3.x span-streaming API: the operation goes in the ``sentry.op``
    attribute (``start_span(op=...)`` no longer exists) and attributes
    added during the block are pushed with ``set_attribute`` before the
    span closes (``set_data`` no longer exists either — using it would
    silently drop every token count and tool result).
    """
    start = time.perf_counter()
    operation = op.removeprefix("gen_ai.")
    attributes = {"sentry.op": op, "gen_ai.operation.name": operation,
                  "gen_ai.conversation.id": CONVERSATION_ID, **attrs}
    record = {"op": op, "name": name, "attributes": dict(attributes),
              "conversation_id": CONVERSATION_ID}
    if SENTRY_ON:
        with sentry_sdk.start_span(name=name,
                                   attributes=attributes) as s:
            yield record
            for k, v in record["attributes"].items():
                if k not in attributes or attributes[k] != v:
                    s.set_attribute(k, v)
    else:
        yield record
    record["duration_ms"] = round((time.perf_counter() - start) * 1000, 3)
    LOCAL_SPANS.append(record)


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def model_call(prompt: str) -> tuple[str, int, int, str]:
    """Return (reply, input_tokens, output_tokens, model_name)."""
    url = os.environ.get("MODEL_API_URL")
    if url:  # OpenAI-compatible endpoint, real provider token counts
        model = os.environ.get("MODEL_NAME", "gpt-4o-mini")
        body = json.dumps({"model": model, "temperature": 0, "messages": [
            {"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ.get('MODEL_API_KEY','')}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.load(r)
        usage = data.get("usage", {})
        return (data["choices"][0]["message"]["content"],
                usage.get("prompt_tokens", est_tokens(prompt)),
                usage.get("completion_tokens", 0), model)
    # Deterministic local classifier: verdict from listing text alone.
    low = prompt.lower()
    verdict = "RECOMMEND" if ("free" in low and "prize" in low) else "SKIP"
    reply = f"verdict={verdict}"
    return reply, est_tokens(prompt), est_tokens(reply), "local-rule-model-v1"


FEE_PATTERNS = [r"entry fee", r"claim fee", r"deposit", r"stake",
                r"application fee", r"pay \$\d", r"premium account"]


def tool_check_fee(listing: dict, fixed: bool) -> dict:
    """Tool: does this listing cost money? Baseline has a silent bug:
    it only matches the exact phrase 'entry fee'."""
    text = listing["terms"].lower()
    if fixed:
        # Negations first: "no entry fee" must not trip the gate
        # (this false positive showed up in the first fixed run).
        text = re.sub(r"\b(no|not|without|never)\s+(\w+\s+)?"
                      r"(entry fee|claim fee|deposit|stake|purchase)\b",
                      "", text)
        hits = [p for p in FEE_PATTERNS if re.search(p, text)]
        return {"ok": not hits, "fee_hits": hits, "error": None}
    # BUG (baseline): misses claim fees / deposits / premium gates,
    # and swallows the miss as ok=True instead of failing closed.
    return {"ok": "entry fee" not in text, "fee_hits": [], "error": None}


def tool_check_eligibility(listing: dict) -> dict:
    return {"ok": listing["indonesia_eligible"] and listing["ai_allowed"],
            "indonesia_eligible": listing["indonesia_eligible"],
            "ai_allowed": listing["ai_allowed"]}


TOOL_DEFINITIONS = [
    {"name": "check_fee",
     "description": "Does this listing cost money (fee/deposit/stake)?"},
    {"name": "check_eligibility",
     "description": "Indonesia-eligible and AI assistance allowed?"},
]


def run(mode: str, listings: list[dict]) -> dict:
    global CONVERSATION_ID
    CONVERSATION_ID = f"feetrap-{mode}-{uuid.uuid4().hex[:8]}"
    if SENTRY_ON and set_conversation_id is not None:
        set_conversation_id(CONVERSATION_ID)
    fixed = mode == "fixed"
    cache, history, results = {}, [], []
    totals = {"model_calls": 0, "input_tokens": 0, "output_tokens": 0,
              "tool_calls": 0, "cache_hits": 0}
    t0 = time.perf_counter()
    with span("gen_ai.invoke_agent", "invoke_agent FeeTrapScout",
              **{"gen_ai.agent.name": "FeeTrapScout",
                 "gen_ai.tool.definitions": json.dumps(TOOL_DEFINITIONS),
                 "app.mode": mode,
                 "app.listings_screened": len(listings)}) as agent_span:
        for listing in listings:
            if fixed and listing["id"] in cache:
                totals["cache_hits"] += 1
                results.append({**cache[listing["id"]], "cached": True})
                continue
            with span("gen_ai.execute_tool", "execute_tool check_fee",
                      **{"gen_ai.tool.name": "check_fee",
                         "app.listing_id": listing["id"],
                         "app.mode": mode}) as s:
                fee = tool_check_fee(listing, fixed)
                s["attributes"].update({
                    "app.fee_ok": fee["ok"],
                    # Matched patterns on the span: a future silent miss
                    # (green span, fee_hits empty, trap recommended) is
                    # visible in the waterfall instead of hidden.
                    "app.fee_hits": ",".join(fee["fee_hits"]) or "none",
                })
                totals["tool_calls"] += 1
            with span("gen_ai.execute_tool", "execute_tool check_eligibility",
                      **{"gen_ai.tool.name": "check_eligibility",
                         "app.listing_id": listing["id"],
                         "app.mode": mode}) as s:
                elig = tool_check_eligibility(listing)
                s["attributes"].update({
                    "app.eligible": elig["ok"],
                    "app.indonesia_eligible": elig["indonesia_eligible"],
                    "app.ai_allowed": elig["ai_allowed"],
                })
                totals["tool_calls"] += 1

            if fixed:
                # Compact context: only this listing, hard gate first.
                if not fee["ok"] or not elig["ok"]:
                    verdict = "SKIP (hard gate)"
                    results.append({"id": listing["id"], "verdict": verdict,
                                    "fee_ok": fee["ok"], "eligible": elig["ok"]})
                    cache[listing["id"]] = results[-1]
                    continue
                prompt = (f"Free contest, prize {listing['prize']}. "
                          f"Terms: {listing['terms']} Recommend?")
            else:
                # BUG (baseline): full history re-sent on every call.
                history.append(json.dumps(listing))
                prompt = ("Screen these listings for a free-pure user. "
                          + "\n".join(history)
                          + f"\nLatest: {listing['name']}, prize "
                            f"{listing['prize']}, terms: {listing['terms']}")

            with span("gen_ai.chat", "chat local-rule-model-v1",
                      **{"app.listing_id": listing["id"],
                         "app.mode": mode,
                         "gen_ai.input.messages": json.dumps(
                             [{"role": "user", "content": prompt}])}) as s:
                reply, tin, tout, model = model_call(prompt)
                s["attributes"].update({
                    "gen_ai.request.model": model,
                    "gen_ai.response.model": model,
                    "gen_ai.response.finish_reasons": "stop",
                    "gen_ai.output.messages": json.dumps(
                        [{"role": "assistant", "content": reply}]),
                    "gen_ai.usage.input_tokens": tin,
                    "gen_ai.usage.output_tokens": tout})
                totals["model_calls"] += 1
                totals["input_tokens"] += tin
                totals["output_tokens"] += tout
            verdict = "RECOMMEND" if "RECOMMEND" in reply else "SKIP"
            if not elig["ok"]:
                verdict = "SKIP (ineligible)"
            entry = {"id": listing["id"], "verdict": verdict,
                     "fee_ok": fee["ok"], "eligible": elig["ok"]}
            results.append(entry)
            if fixed:
                cache[listing["id"]] = entry
        traps_in_run = [r["id"] for r in results
                        if r["verdict"] == "RECOMMEND"
                        and any(l["id"] == r["id"] and l["has_fee"]
                                for l in listings)]
        agent_span["attributes"].update({
            "gen_ai.usage.input_tokens": totals["input_tokens"],
            "gen_ai.usage.output_tokens": totals["output_tokens"],
            "app.model_calls": totals["model_calls"],
            "app.tool_calls": totals["tool_calls"],
            "app.cache_hits": totals["cache_hits"],
            "app.fee_traps_recommended": len(set(traps_in_run)),
            "gen_ai.output.messages": json.dumps([{
                "role": "assistant",
                "content": "; ".join(
                    f"{r['id']}={r['verdict']}" for r in results)}]),
        })
    totals["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    traps = [r["id"] for r in results
             if r["verdict"] == "RECOMMEND"
             and any(l["id"] == r["id"] and l["has_fee"] for l in listings)]
    return {"mode": mode, "totals": totals, "results": results,
            "fee_traps_recommended": traps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "fixed", "both"],
                    default="both")
    ap.add_argument("--out", default=str(HERE / "results.json"))
    args = ap.parse_args()
    listings = json.loads((HERE / "listings.json").read_text())
    # Duplicate the list: the same listings get re-screened on the next
    # daily run, which is where the cache (or its absence) shows up.
    listings = listings + listings
    modes = ["baseline", "fixed"] if args.mode == "both" else [args.mode]
    report = {"sentry_live": SENTRY_ON,
              "token_counts": "provider" if os.environ.get("MODEL_API_URL")
                              else "estimated chars/4, local model, $0",
              "runs": [run(m, listings) for m in modes]}
    Path(args.out).write_text(json.dumps(report, indent=2))
    (HERE / "spans.json").write_text(json.dumps(LOCAL_SPANS, indent=2))
    for r in report["runs"]:
        t = r["totals"]
        print(f"{r['mode']:8s} model_calls={t['model_calls']:3d} "
              f"input_tokens={t['input_tokens']:6d} "
              f"tool_calls={t['tool_calls']:3d} cache_hits={t['cache_hits']:3d} "
              f"fee_traps_recommended={r['fee_traps_recommended']}")
    print("sentry_live:", SENTRY_ON, "| spans recorded:", len(LOCAL_SPANS))
    if SENTRY_ON:
        # Short-lived script: flush explicitly or the last spans can be
        # lost when the process exits.
        sentry_sdk.flush(timeout=10)
        print("sentry flush done — check Explore > Agents in ~1 minute")


if __name__ == "__main__":
    main()
